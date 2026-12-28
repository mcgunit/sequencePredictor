# UnifiedLstmTcn.py
# Real fusion (not ensemble-averaging like the old Unified.py prototype): a
# BiLSTM branch and a TCN branch process the same embedded input window and
# get concatenated *before* the shared attention/output head, so the network
# learns from both representations jointly instead of blending two
# independently-trained models' outputs after the fact.
import os, sys, json
import pandas as pd
import numpy as np
import tensorflow as tf

from tensorflow.keras.models import load_model
from matplotlib import pyplot as plt
from keras import layers, regularizers, models, optimizers, losses
from keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, TerminateOnNaN
from keras.utils import to_categorical
from tcn import TCN

# Dynamically adjust the import path for Helpers
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, os.pardir))
src_dir = os.path.join(parent_dir, 'src')

if current_dir not in sys.path:
    sys.path.append(current_dir)
if src_dir not in sys.path:
    sys.path.append(src_dir)

from Helpers import Helpers
from SelectiveProgbarLogger import SelectiveProgbarLogger
from TimeBudget import TimeBudgetCallback
from LearningCheck import learning_check
from SpecialEraTargets import special_loss, special_head_labels, special_head_targets, special_learning_check
import ValidationSplit as validationSplit
import WeightsStamp as weightsStamp
from DrawEmbedding import DrawEmbedding, check_reader, value_tables, values_per_table

helpers = Helpers()

# The method the row's trainingRecord names (28 Dec 2026): a learned vector per drawn value, the state of the newest
# draw instead of the average, the numbers scored on the set games - what the Transformer and TCN rows read a draw with
# since 25 and 26 Dec. src/RowChance.METHOD_CHANGES tells a ticket of this code from an older one by it, and so does the
# weights' fingerprint; a later change of method moves the date there, here and in src/PlantedControl.ROW_CODE (with
# hyperopts.js PLANTED_CODE).
READER_METHOD = "2026-12-28"


class LearningRateWarmUp(tf.keras.callbacks.Callback):
    """
    Raises the learning rate from near nothing to the row's own over the first epochs (28 Dec 2026, both unified rows).
    Started at full rate, the wide fused states can fall into one output for every window and stay there: Keno's
    UnifiedLstmGruTcn Memorise (rate 0.001) gave back 10% of its training draws' values, what the most frequent numbers
    give, and all of them with this. ReduceLROnPlateau's own steps come after it.

    Only a fresh start rises: a run that continues from stored weights has that start behind it. Where the budget gives
    8 epochs a day, five slow ones every day held the row back (Pick3's 28% rule, UnifiedLstmTcn, four days in a row).
    The fresh challenger (Helpers.challenge_with_fresh_weights) trains such a model from its first weights and rises too.
    """
    def __init__(self, rate, epochs=5):
        super().__init__()
        self.rate, self.epochs, self.done, self.rises = float(rate), int(epochs), 0, True

    def on_train_begin(self, logs=None):
        self.rises = not getattr(self.model, "_loaded_weights_from", None) or bool(getattr(self.model, "_challenge", None))

    def on_train_batch_begin(self, batch, logs=None):
        steps = self.epochs * (self.params.get("steps") or 1)
        if self.rises and self.done < steps:
            self.done += 1
            self.model.optimizer.learning_rate.assign(self.rate * self.done / steps)


# ---------------------------
# Self-Attention block
# ---------------------------
class SelfAttentionBlock(layers.Layer):
    def __init__(self, num_heads=4, key_dim=32, ffn_factor=4, dropout=0.1):
        super().__init__()
        self.mha = layers.MultiHeadAttention(num_heads=num_heads, key_dim=key_dim, dropout=dropout)
        self.norm1 = layers.LayerNormalization(epsilon=1e-6)
        self.ffn_factor = ffn_factor
        self.dropout = layers.Dropout(dropout)
        self.norm2 = layers.LayerNormalization(epsilon=1e-6)
        self.ffn = None

    def build(self, input_shape):
        d_model = input_shape[-1]
        self.ffn = models.Sequential([
            layers.Dense(self.ffn_factor * d_model, activation="relu"),
            layers.Dense(d_model)
        ])

    def call(self, x, training=None):
        attn_out = self.mha(query=x, key=x, value=x, training=training)
        x = self.norm1(x + attn_out)
        ffn_out = self.ffn(x, training=training)
        return self.norm2(x + ffn_out)


# ---------------------------
# UnifiedLstmTcn Model Class
# ---------------------------
class UnifiedLstmTcnModel:
    def __init__(self):
        self.dataPath = ""
        self.modelPath = ""
        self.epochs = 1000
        self.batchSize = 16
        self.dropout = 0.3
        self.l2Regularization = 0.0005
        self.earlyStopPatience = 20
        self.reduceLearningRatePatience = 5
        self.reduceLearningRateFactor = 0.5
        self.learning_rate = 0.001
        self.window_size = 20
        self.predictionWindowSize = 20
        self.labelSmoothing = 0.05
        self.num_heads = 4
        self.key_dim = 32
        self.lstm_units = 64
        self.tcn_units = 64
        self.num_tcn_layers = 2
        self.loadModelWeights = True

    # ---------------------------
    # Setters
    # ---------------------------
    def setDataPath(self, dataPath): self.dataPath = dataPath
    def setModelPath(self, modelPath): self.modelPath = modelPath
    def setEpochs(self, epochs): self.epochs = epochs
    def setBatchSize(self, batchSize): self.batchSize = batchSize
    def setDropout(self, dropout): self.dropout = dropout
    def setL2Regularization(self, value): self.l2Regularization = value
    def setTrainSeconds(self, seconds):
        """
        Wall-clock budget for one training run, in seconds (None/0 =
        unlimited). Enforced by TimeBudgetCallback (src/TimeBudget.py): the
        run stops at the budget like an early stop and keeps the best weights
        reached, so the model still predicts. Set by Predictor.py from
        --dl-model-seconds; the tuner leaves it unset.
        """
        self.trainSeconds = float(seconds) if seconds and float(seconds) > 0 else None

    def _timeBudgetCallbacks(self, model_name=""):
        budget = getattr(self, "trainSeconds", None)
        return [TimeBudgetCallback(budget, label=model_name)] if budget else []

    def setEarlyStopPatience(self, value): self.earlyStopPatience = value
    def setValidationShare(self, value): self.validationShare = validationSplit.clamp_share(value)
    def setReduceLearningRatePatience(self, value): self.reduceLearningRatePatience = value
    def setReducedLearningRateFactor(self, value): self.reduceLearningRateFactor = value
    def setLearningRate(self, value): self.learning_rate = value
    def setWindowSize(self, value): self.window_size = value
    def setPredictionWindowSize(self, value): self.predictionWindowSize = value
    def setLabelSmoothing(self, value): self.labelSmoothing = value
    def setNumHeads(self, value): self.num_heads = value
    def setKeyDim(self, value): self.key_dim = value
    def setLoadModelWeights(self, value): self.loadModelWeights = value
    def setLstmUnits(self, value): self.lstm_units = value
    def setTcnUnits(self, value): self.tcn_units = value
    def setNumTcnLayers(self, value): self.num_tcn_layers = value

    # ---------------------------
    # Custom metrics
    # ---------------------------
    def digit_accuracy(self, y_true, y_pred):
        y_true_labels = tf.argmax(y_true, axis=-1)
        y_pred_labels = tf.argmax(y_pred, axis=-1)
        matches = tf.cast(tf.equal(y_true_labels, y_pred_labels), tf.float32)
        return tf.reduce_mean(matches)

    def any_digit_hit(self, y_true, y_pred):
        y_true_labels = tf.argmax(y_true, axis=-1)
        y_pred_labels = tf.argmax(y_pred, axis=-1)
        correct_any = tf.reduce_any(tf.equal(y_true_labels, y_pred_labels), axis=-1)
        return tf.reduce_mean(tf.cast(correct_any, tf.float32))

    def full_draw_accuracy(self, y_true, y_pred):
        y_true_labels = tf.argmax(y_true, axis=-1)
        y_pred_labels = tf.argmax(y_pred, axis=-1)
        correct_all = tf.reduce_all(tf.equal(y_true_labels, y_pred_labels), axis=-1)
        return tf.reduce_mean(tf.cast(correct_all, tf.float32))

    # ---------------------------
    # Model creation
    # ---------------------------
    def create_model(self, max_value, num_classes=50, model_path="", digitsPerDraw=3, specialColumnCount=0, specialNumClasses=0,
                     embeddingInputDim=None, positional=False):
        # How many values one table of the draw embedding holds: num_classes
        # unless the special column's codes exceed the main range (Joker+
        # zodiac 0..11 vs digits 0..9) - see run().
        embedding_input_dim = int(embeddingInputDim or max(num_classes, specialNumClasses))

        # Trailing specialColumnCount positions (stars/dream number/viking
        # number) have their own, smaller number range than the main
        # positions - see the second output head below.
        mainDigits = digitsPerDraw - specialColumnCount

        input_layer = layers.Input(shape=(self.window_size, digitsPerDraw))

        # A learned vector per drawn value, summed over the draw (28 Dec 2026,
        # src/DrawEmbedding.py), as wide as the BiLSTM branch's output. One
        # state per draw, so the branches below produce sequences of the same
        # length and can be concatenated along the feature axis. Until then a
        # vector of 8 per value stood in its sorted slot, and on a set game
        # the same number in another slot was another input.
        tables = value_tables(digitsPerDraw, specialColumnCount, positional)
        embedded = DrawEmbedding(embedding_input_dim, 2 * self.lstm_units, tables, name="draw_embedding")(input_layer)

        lstm_branch = layers.Bidirectional(
            layers.LSTM(self.lstm_units, return_sequences=True,
                        kernel_regularizer=regularizers.l2(self.l2Regularization))
        )(embedded)
        lstm_branch = layers.Dropout(self.dropout)(lstm_branch)

        tcn_branch = embedded
        for _ in range(self.num_tcn_layers):
            tcn_branch = TCN(
                nb_filters=self.tcn_units,
                kernel_size=3,
                return_sequences=True,
                dropout_rate=self.dropout
            )(tcn_branch)

        fused = layers.Concatenate(axis=-1)([lstm_branch, tcn_branch])

        # Attention blocks (over the fused representation)
        x = SelfAttentionBlock(num_heads=self.num_heads, key_dim=self.key_dim, dropout=self.dropout)(fused)
        x = SelfAttentionBlock(num_heads=self.num_heads, key_dim=self.key_dim, dropout=self.dropout)(x)

        # Readout: the state of the newest draw (28 Dec 2026). Every branch has
        # read the window up to it and the attention looks at all of it. Until
        # this day the average over the window's states was read, which thinned
        # the newest draw out (docs/changelog.md).
        x = x[:, -1, :]

        # Output head(s). Softmax was previously applied inside the Dense
        # layer before Reshape, which normalizes over the whole flattened
        # digitsPerDraw*num_classes vector instead of per position - fixed
        # here to Dense (linear) -> Reshape -> Softmax(axis=-1) so each
        # position's probabilities actually sum to 1 independently.
        main_logits = layers.Dense(mainDigits * num_classes,
                                    kernel_regularizer=regularizers.l2(self.l2Regularization))(x)
        main_logits = layers.Reshape((mainDigits, num_classes))(main_logits)
        if not positional:
            # On a set game a number may land in any of the sorted places, so
            # besides a score per place each number gets one score for the
            # whole ticket, added in every place (as in TCN.py and
            # TransformerModel.py): what is learned about a number is learned once.
            number_scores = layers.Dense(num_classes, kernel_regularizer=regularizers.l2(self.l2Regularization),
                                         name="number_scores")(x)
            main_logits = layers.Add()([main_logits, layers.Reshape((1, num_classes))(number_scores)])
        main_output = layers.Softmax(axis=-1, name="main_output")(main_logits)

        if specialColumnCount > 0:
            special_logits = layers.Dense(specialColumnCount * specialNumClasses,
                                           kernel_regularizer=regularizers.l2(self.l2Regularization))(x)
            special_logits = layers.Reshape((specialColumnCount, specialNumClasses))(special_logits)
            special_output = layers.Softmax(axis=-1, name="special_output")(special_logits)

            model = models.Model(inputs=input_layer, outputs=[main_output, special_output])
            loss = {
                "main_output": losses.CategoricalCrossentropy(label_smoothing=self.labelSmoothing),
                "special_output": special_loss(self.labelSmoothing),  # 21 Dec 2026: 0 on a masked window (src/SpecialEraTargets.py)
            }
            per_output_metrics = [
                "accuracy",
                tf.keras.metrics.TopKCategoricalAccuracy(k=3, name="top3"),
                self.digit_accuracy,
                self.any_digit_hit,
                self.full_draw_accuracy
            ]
            metrics = {"main_output": per_output_metrics, "special_output": per_output_metrics}
        else:
            model = models.Model(inputs=input_layer, outputs=main_output)
            loss = losses.CategoricalCrossentropy(label_smoothing=self.labelSmoothing)
            metrics = [
                "accuracy",
                tf.keras.metrics.TopKCategoricalAccuracy(k=3, name="top3"),
                self.digit_accuracy,
                self.any_digit_hit,
                self.full_draw_accuracy
            ]

        # clipnorm bounds the gradient's global L2 norm per update - the
        # standard defense against exploding gradients pushing loss to
        # inf/nan (seen in practice with some hyperopt-sampled learning
        # rate/dropout/l2 combos, especially on Keno's large 20-position,
        # 80-class output space).
        optimizer = optimizers.Adam(learning_rate=self.learning_rate, clipnorm=1.0)
        model.compile(loss=loss, optimizer=optimizer, metrics=metrics)

        # Architecture fingerprint: only the parameters that shape the
        # weights or the input/output dimensions. Saved next to the weights;
        # on load, a mismatch (e.g. hyperopt just tuned different
        # units/window) triggers a fresh retrain instead of crashing on a
        # shape mismatch or silently keeping the old architecture's weights -
        # previously new hyperopt parameters only took effect after manually
        # deleting the model files. Non-shape parameters (dropout rate,
        # learning rate, l2, ...) are deliberately excluded so warm-starting
        # keeps saving training time when only those change.
        self._weights_fingerprint = {
            "max_value": int(max_value),
            "num_classes": int(num_classes),
            "digitsPerDraw": int(digitsPerDraw),
            "specialColumnCount": int(specialColumnCount),
            "specialNumClasses": int(specialNumClasses),
            "lstm_units": int(self.lstm_units),
            "tcn_units": int(self.tcn_units),
            "num_tcn_layers": int(self.num_tcn_layers),
            "window_size": int(self.window_size),
            "num_heads": int(self.num_heads),
            "key_dim": int(self.key_dim),
            "embedding_input_dim": embedding_input_dim,
            "positional": bool(positional),
            "reader_method": READER_METHOD,
        }

        if self.loadModelWeights:
            helpers.load_weights_if_fingerprint_matches(model, model_path, self._weights_fingerprint)

        return model

    # ---------------------------
    # Training
    # ---------------------------
    def train_model(self, model, train_data, train_labels, val_data, val_labels, model_name):
        # the validation loss, or the training loss when no draw is held back (src/ValidationSplit.py, 15 Dec 2026)
        monitor = validationSplit.monitor(val_data)
        early_stopping = EarlyStopping(monitor=monitor, patience=self.earlyStopPatience, restore_best_weights=True)
        reduce_lr = ReduceLROnPlateau(monitor=monitor, factor=self.reduceLearningRateFactor, patience=self.reduceLearningRatePatience)
        checkpoint = ModelCheckpoint(os.path.join(self.modelPath, f"model_{model_name}_checkpoint.keras"), monitor=monitor, save_best_only=True)

        history = model.fit(train_data, train_labels,
                            validation_data=validationSplit.validation_pair(val_data, val_labels),
                            epochs=self.epochs,
                            batch_size=self.batchSize,
                            verbose=False,
                            callbacks=[LearningRateWarmUp(self.learning_rate), *helpers.val_loss_callbacks(self, early_stopping, reduce_lr), checkpoint, TerminateOnNaN(), *self._timeBudgetCallbacks(model_name), SelectiveProgbarLogger(verbose=1, epoch_interval=50)])
        return history

    # ---------------------------
    # Run Training + Prediction
    # ---------------------------
    @weightsStamp.stamped_run
    def run(self, name="pick3", skipLastColumns=0, maxRows=0, skipRows=0, years_back=None, strict_val=False, specialColumnCount=0):
        train_data, val_data, max_value, train_labels, val_labels, numbers, num_classes, unique_labels = helpers.load_data(
            self.dataPath, skipLastColumns, maxRows=maxRows, skipRows=skipRows, years_back=years_back
        )
        # the draw dates of `numbers`, for the special head's era (src/SpecialEraTargets.py, 21 Dec 2026)
        loaded_dates = list(helpers.last_loaded_dates)
        # The weights stamp (2026-12-22, src/WeightsStamp.py): a run whose newest draw is at or before the draw the
        # stored weights were fitted through (a rebuilt day) trains from fresh weights in a temporary folder and
        # leaves the stored ones as they are - self.modelPath is that folder until run() returns.
        weightsStamp.begin(self, name, loaded_dates, skipRows)

        # Trailing specialColumnCount positions (stars/dream number/viking
        # number) get their own num_classes/label range - see create_model's
        # second output head.
        mainDigits = numbers.shape[1] - specialColumnCount
        special_num_classes = 0
        special_unique_labels = None
        if specialColumnCount > 0:
            # today's special range (VikingLotto 1-5; src/SpecialEraTargets.py, 21 Dec 2026)
            special_unique_labels = special_head_labels(helpers, self.dataPath)
            special_num_classes = len(special_unique_labels)

        embedding_input_dim = values_per_table(num_classes, unique_labels, special_unique_labels)

        # Normalize labels to 0-based (Embedding requires indices in
        # [0, num_classes) - matches LSTM.py's normalization, needed here
        # because this model embeds its input).
        min_label = np.min(unique_labels)
        numbers = numbers - min_label

        os.makedirs(self.modelPath, exist_ok=True)
        model_path = os.path.join(self.modelPath, f"model_{name}.keras")
        checkpoint_path = os.path.join(self.modelPath, f"model_{name}_checkpoint.keras")

        n = len(numbers)
        split_idx = validationSplit.split_index(n, getattr(self, "validationShare", validationSplit.DEFAULT_SHARE),
                                               self.window_size, strict_val)

        # training windows before the split, validation windows after it - none when the row's validation share
        # is 0 (src/ValidationSplit.py, 15 Dec 2026)
        X, y, X_val, y_val = validationSplit.split_sequences(helpers.create_sequences, numbers, split_idx, self.window_size, strict_val)

        y_main = np.array([to_categorical(draw, num_classes=num_classes) for draw in y[:, :mainDigits]])
        y_val_main = np.array([to_categorical(draw, num_classes=num_classes) for draw in y_val[:, :mainDigits]])

        special_train_keep = special_val_keep = None
        if specialColumnCount > 0:
            # a window whose target draw predates the special era (or holds a special value outside today's classes)
            # gets an all-zero special target and zero special loss; the main head keeps it (21 Dec 2026)
            y_special, y_val_special, special_train_keep, special_val_keep = special_head_targets(
                helpers, self.dataPath, numbers, y, y_val, mainDigits, special_num_classes, self.window_size,
                loaded_dates, label=name)
            train_targets = {"main_output": y_main, "special_output": y_special}
            val_targets = {"main_output": y_val_main, "special_output": y_val_special}
        else:
            train_targets = y_main
            val_targets = y_val_main

        print("X shape: ", X.shape)
        print("y shape: ", y_main.shape)
        print("X_val shape: ", X_val.shape)
        print("y_val shape: ", y_val_main.shape)

        model = self.create_model(max_value, num_classes=num_classes, model_path=model_path, digitsPerDraw=X.shape[2],
                                   specialColumnCount=specialColumnCount, specialNumClasses=special_num_classes,
                                   embeddingInputDim=embedding_input_dim, positional=helpers.is_positional_game(name))
        # Warm-start guard (25 Oct 2026, Helpers.fit_with_warm_start_guard):
        # loaded weights that no epoch beats on val_loss are put back.
        # last_val_loss is the val_loss of the weights the model now holds -
        # the best epoch's (EarlyStopping uses restore_best_weights=True, so
        # not necessarily the last one's) or the loaded weights'. Read by
        # HyperoptDeepLearning.py as a hyperopt signal.
        history, self.last_val_loss = helpers.fit_with_warm_start_guard(
            model, lambda: self.train_model(model, X, train_targets, X_val, val_targets, model_name=name),
            X_val, val_targets, batch_size=self.batchSize, label=f"UnifiedLstmTcn {name}")

        # Exploding gradients (some hyperopt-sampled hyperparameter combos)
        # can leave the model's live weights NaN/Inf even after training -
        # if the very first epoch is already non-finite, EarlyStopping's
        # restore_best_weights has no earlier "best" epoch to fall back to.
        # Force the worst possible score and skip saving below so a
        # corrupted run doesn't get persisted and then reloaded (and
        # re-corrupted) by every subsequent retrain step.
        weights_are_finite = helpers.model_weights_are_finite(model)
        if not weights_are_finite:
            # ModelCheckpoint monitors val_loss with save_best_only, and NaN
            # epochs never rank as "best" - so if any epoch before the
            # blow-up was healthy, the checkpoint still holds finite weights.
            # (TerminateOnNaN stops training at the first NaN batch, but
            # EarlyStopping only restores best weights when IT is the one
            # that stops training, so the live weights are corrupt here.)
            if os.path.exists(checkpoint_path):
                try:
                    model.load_weights(checkpoint_path)
                    weights_are_finite = helpers.model_weights_are_finite(model)
                except Exception as e:
                    print(f"Could not restore best checkpoint after non-finite training: {e}")
            if weights_are_finite:
                print(f"Warning: {name} training went non-finite (NaN/Inf) - recovered the best earlier epoch from the checkpoint.")
        if not weights_are_finite:
            self.last_val_loss = float("inf")
            if os.path.exists(checkpoint_path):
                os.remove(checkpoint_path)
            # NaN from the very first batch: no healthy weights exist for this
            # run at all. A prediction from NaN weights is pure garbage
            # (np.argmax over an all-NaN row returns index 0 for every
            # position), so refuse to emit one - callers catch per-model and
            # skip this row for the day instead of recording noise.
            raise RuntimeError(
                f"{name}: training produced non-finite weights and no healthy "
                f"checkpoint exists - skipping this model's prediction")

        latest_raw_predictions = helpers.predict_numbers(model, numbers, window_size=self.predictionWindowSize)

        # The 'no better than the frequencies' label (src/LearningCheck.py,
        # 25 Oct 2026) - Predictor.py stores it on the row, nothing drops it.
        # Without validation windows it reads the training windows X and the served output (20 Dec 2026).
        self.last_learning_check = special_learning_check(model, X_val, y, y_val, mainDigits, special_train_keep,
                                                          special_val_keep, label=f"UnifiedLstmTcn {name}",
                                                          X_train=X, served=latest_raw_predictions, offset=int(min_label))

        if specialColumnCount > 0:
            main_prediction, special_prediction = latest_raw_predictions
            latest_raw_predictions, combined_labels = helpers.combine_special_prediction(
                main_prediction, special_prediction, unique_labels, special_unique_labels)
            unique_labels = combined_labels

        pd.DataFrame(history.history).plot(figsize=(8, 5))
        plt.savefig(os.path.join(self.modelPath, f"model_{name}_performance.png"))
        plt.close()

        if weights_are_finite:
            # with the stamp: the newest draw fitted on, the epochs since the last fresh start (2026-12-22)
            helpers.save_weights_with_fingerprint(
                model, model_path, getattr(self, "_weights_fingerprint", None), row=self, history=history)
            if isinstance(getattr(self, "last_training_record", None), dict):
                self.last_training_record["method"] = READER_METHOD   # src/RowChance.py reads it in the day file
            model.save(model_path)
        if os.path.exists(checkpoint_path):
            os.remove(checkpoint_path)

        # NOTE: must NOT re-sort here when specialColumnCount>0 - unique_labels
        # is combined_labels at that point, whose ordering (main labels then
        # special labels, each already sorted within their own segment) is
        # what makes each position's class index decode correctly. Sorting
        # the combined list globally would scramble that index->label mapping.
        unique_labels_sorted = unique_labels if specialColumnCount > 0 else sorted(int(v) for v in unique_labels)
        return latest_raw_predictions, unique_labels_sorted

    # ---------------------------
    # Prediction only
    # ---------------------------
    def doPrediction(self, modelPath, skipLastColumns, maxRows=0):
        numbers = helpers.load_prediction_data(self.dataPath, skipLastColumns, maxRows=maxRows)
        model = load_model(modelPath, compile=True)
        return helpers.predict_numbers(model, numbers, window_size=self.predictionWindowSize)


# ---------------------------
# Self-check: what the reader can tell apart (28 Dec 2026); no training
# ---------------------------
def _self_check():
    from types import SimpleNamespace

    def sizes(row):
        row.setLstmUnits(8), row.setTcnUnits(16), row.setNumTcnLayers(2), row.setNumHeads(2), row.setKeyDim(8)
    seen = check_reader(UnifiedLstmTcnModel, READER_METHOD, sizes)
    # the output is made from the state of the newest draw, not from the average or another draw's
    attention = [layer for layer in seen.model.layers if isinstance(layer, SelfAttentionBlock)][-1]
    state = np.asarray(models.Model(seen.model.input, attention.output)(seen.x))
    head = next(layer for layer in seen.model.layers if isinstance(layer, layers.Dense))
    read = lambda vector: np.asarray(tf.nn.softmax(tf.reshape(head(vector), (4, 3, 10)), axis=-1))
    assert np.allclose(seen.base, read(state[:, -1]), atol=1e-6), "the newest draw's state is read"
    assert not np.allclose(seen.base, read(state.mean(axis=1)), atol=1e-4) and not np.allclose(seen.base, read(state[:, 0]), atol=1e-4)
    # the training starts slowly: a rising rate over five epochs, the row's own after it, and then nobody touches it
    given = {}
    row = UnifiedLstmTcnModel()
    row.setLearningRate(0.01)
    row.train_model(SimpleNamespace(fit=lambda *_, **named: given.update(named)), [0], [0], [0], [0], "x")
    warm = given["callbacks"][0]
    assert isinstance(warm, LearningRateWarmUp)
    rate = tf.Variable(0.01)
    warm.set_model(SimpleNamespace(optimizer=SimpleNamespace(learning_rate=rate))), warm.set_params({"steps": 4})
    seen_rates = []
    for batch in range(20):
        warm.on_train_batch_begin(batch % 4)
        seen_rates.append(float(rate))
    assert np.allclose(seen_rates, 0.01 * np.arange(1, 21) / 20), seen_rates
    rate.assign(0.005)
    warm.on_train_batch_begin(0)
    assert abs(float(rate) - 0.005) < 1e-9, "a later reduction stays"
    # and only a fresh start does: stored weights go on at the row's rate, the fresh challenger of such a model rises again
    for started, first in (({}, 0.01 / 20), ({"_loaded_weights_from": "x"}, 0.01), ({"_loaded_weights_from": "x", "_challenge": {"kept": "stored"}}, 0.01 / 20)):
        rate = tf.Variable(0.01)
        warm = LearningRateWarmUp(0.01)
        warm.set_model(SimpleNamespace(optimizer=SimpleNamespace(learning_rate=rate), **started)), warm.set_params({"steps": 4})
        warm.on_train_begin(), warm.on_train_batch_begin(0)
        assert abs(float(rate) - first) < 1e-8, (started, float(rate))
    print("UnifiedLstmTcn self-check passed")


def _demo():
    model = UnifiedLstmTcnModel()

    name = "pick3"
    path = os.getcwd()
    dataPath = os.path.join(os.path.abspath(os.path.join(path, os.pardir)), "test", "trainingData", name)
    modelPath = os.path.join(os.path.abspath(os.path.join(path, os.pardir)), "test", "models", "unified_lstm_tcn_model")

    jsonDirPath = os.path.join(os.path.abspath(os.path.join(path, os.pardir)), "test", "database", name)
    sequenceToPredictFile = os.path.join(jsonDirPath, "2025-8-3.json")

    with open(sequenceToPredictFile, "r") as openfile:
        sequenceToPredict = json.load(openfile)

    model.setLoadModelWeights(False)
    model.setModelPath(modelPath)
    model.setDataPath(dataPath)
    model.setBatchSize(64)
    model.setEpochs(2000)
    model.setLearningRate(0.001)
    model.setDropout(0.3)
    model.setL2Regularization(0.0005)
    model.setEarlyStopPatience(300)
    model.setReduceLearningRatePatience(15)
    model.setReducedLearningRateFactor(0.5)
    model.setWindowSize(20)
    model.setPredictionWindowSize(20)
    model.setLabelSmoothing(0.05)
    model.setNumHeads(4)
    model.setKeyDim(32)
    model.setLstmUnits(32)
    model.setTcnUnits(32)
    model.setNumTcnLayers(2)

    latest_raw_predictions, unique_labels = model.run(name, years_back=20)

    latest_raw_predictions = latest_raw_predictions.tolist()
    predicted_digits = np.argmax(latest_raw_predictions, axis=-1)

    print("Prediction: ", predicted_digits.tolist())
    print("Real result: ", sequenceToPredict["realResult"])


# ---------------------------
# Main
# ---------------------------
if __name__ == "__main__":
    _demo() if "--demo" in sys.argv[1:] else _self_check()
