# Import necessary libraries
import os, sys, json
import pandas as pd
import numpy as np
import tensorflow as tf

from tensorflow.keras.models import load_model
from matplotlib import pyplot as plt
from keras import layers, regularizers, models, optimizers, losses
from keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, TerminateOnNaN
from keras.utils import to_categorical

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

helpers = Helpers()

# The method the row's trainingRecord names (25 Dec 2026): a learned vector per drawn value, the state of the newest
# draw instead of the average, the numbers scored on the set games. src/RowChance.METHOD_CHANGES tells a ticket of
# this code from an older one by it, and so does the weights' fingerprint; a later change of method moves the date
# there, here and in src/PlantedControl.ROW_CODE (with hyperopts.js PLANTED_CODE).
READER_METHOD = "2026-12-25"


# ---------------------------
# A draw as the sum of its values' vectors
# ---------------------------
class DrawEmbedding(layers.Layer):
    """
    (batch, window, columns) of 0-based values -> (batch, window, units): every value has a learned vector of its own
    and a draw is the sum of its columns' vectors (25 Dec 2026). Until that day one Dense layer read the raw values as
    quantities, so 9 and 0 were the two digits furthest apart and "the next digit is the previous one plus 1" was no
    straight line.

    tables: per column the table its values are read from. A positional game has one per column, as 7 in the first
    place is not 7 in the third. The main columns of a set game share one - the draw is a set, stored in ascending
    order - and each special column has its own.
    """
    def __init__(self, num_values, units, tables, **kwargs):
        super().__init__(**kwargs)
        self.num_values = int(num_values)
        self.units = int(units)
        self.tables = [int(t) for t in tables]
        self.embedding = layers.Embedding((max(self.tables) + 1) * self.num_values, self.units)

    def build(self, input_shape):
        self.embedding.build(input_shape)
        super().build(input_shape)

    def call(self, x):
        offsets = tf.constant([t * self.num_values for t in self.tables], dtype=tf.int32)
        return tf.reduce_sum(self.embedding(tf.cast(x, tf.int32) + offsets), axis=2)

    def compute_output_shape(self, input_shape):
        return (input_shape[0], input_shape[1], self.units)

    def get_config(self):
        config = super().get_config()
        config.update({"num_values": self.num_values, "units": self.units, "tables": self.tables})
        return config


def value_tables(columns, special_columns, positional):
    """Per column the table DrawEmbedding reads it from: its own, or one for all main columns of a set game."""
    if positional:
        return list(range(columns))
    main = columns - special_columns
    return [0] * main + [1 + i for i in range(special_columns)]


# ---------------------------
# Sinusoidal positional encoding
# ---------------------------
class SinusoidalPositionalEncoding(layers.Layer):
    # Sinusoidal (fixed) rather than learned: it carries no trainable
    # weights, so it never has to be fingerprinted separately - the saved
    # weights stay valid for any run whose window_size/d_model (already in
    # the fingerprint) match. Without SOME positional signal, self-attention
    # is order-blind: the state of the newest draw couldn't tell the draw
    # before it from the oldest one in the window.
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.pos_encoding = None

    def build(self, input_shape):
        seq_len = int(input_shape[1])
        d_model = int(input_shape[2])
        positions = np.arange(seq_len)[:, np.newaxis]
        # Even indices get sin, odd get cos, with the classic 10000^(2i/d)
        # geometric wavelength progression (Vaswani et al.).
        div_term = np.power(10000.0, (2 * (np.arange(d_model)[np.newaxis, :] // 2)) / np.float32(d_model))
        angles = positions / div_term
        encoding = np.zeros((seq_len, d_model), dtype=np.float32)
        encoding[:, 0::2] = np.sin(angles[:, 0::2])
        encoding[:, 1::2] = np.cos(angles[:, 1::2])
        self.pos_encoding = tf.constant(encoding[np.newaxis, :, :])

    def call(self, x):
        return x + self.pos_encoding


# ---------------------------
# Pre-LN Transformer encoder block
# ---------------------------
class TransformerEncoderBlock(layers.Layer):
    # Pre-LN (normalize BEFORE attention/FFN, residual around both) instead
    # of TCN.py SelfAttentionBlock's post-LN: pre-LN keeps gradient scale
    # stable without a warmup schedule, which matters here because training
    # runs with a plain Adam + ReduceLROnPlateau setup shared across games.
    def __init__(self, num_heads=4, key_dim=32, ffn_factor=4, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.num_heads = num_heads
        self.key_dim = key_dim
        self.ffn_factor = ffn_factor
        self.dropout_rate = dropout
        self.mha = layers.MultiHeadAttention(num_heads=num_heads, key_dim=key_dim, dropout=dropout)
        self.norm1 = layers.LayerNormalization(epsilon=1e-6)
        self.norm2 = layers.LayerNormalization(epsilon=1e-6)
        self.dropout1 = layers.Dropout(dropout)
        self.dropout2 = layers.Dropout(dropout)
        self.ffn = None

    def build(self, input_shape):
        d_model = input_shape[-1]
        self.ffn = models.Sequential([
            layers.Dense(self.ffn_factor * d_model, activation="relu"),
            layers.Dense(d_model)
        ])

    def call(self, x, training=None):
        attn_in = self.norm1(x)
        attn_out = self.mha(query=attn_in, key=attn_in, value=attn_in, training=training)
        x = x + self.dropout1(attn_out, training=training)
        ffn_out = self.ffn(self.norm2(x), training=training)
        return x + self.dropout2(ffn_out, training=training)

    def get_config(self):
        config = super().get_config()
        config.update({
            "num_heads": self.num_heads,
            "key_dim": self.key_dim,
            "ffn_factor": self.ffn_factor,
            "dropout": self.dropout_rate,
        })
        return config


# ---------------------------
# Transformer Model Class
# ---------------------------
class TransformerModel:
    # Pure self-attention encoder over the draw window. Rationale (see the
    # README research section): attention can weight ANY historical draw in
    # the window equally easily, so long-range temporal context isn't
    # squeezed through a recency-biased recurrence (LSTM) or a limited
    # receptive field (TCN). windowSize therefore defaults longer (30) than
    # TCN's 20 - the long-range view is the whole point of this model.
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
        self.window_size = 30
        self.predictionWindowSize = 30
        self.labelSmoothing = 0.05
        self.d_model = 64
        self.num_layers = 2
        self.num_heads = 4
        self.key_dim = 32
        self.ffn_factor = 4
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
    def setDModel(self, value): self.d_model = value
    def setNumLayers(self, value): self.num_layers = value
    def setNumHeads(self, value): self.num_heads = value
    def setKeyDim(self, value): self.key_dim = value
    def setFfnFactor(self, value): self.ffn_factor = value
    def setLoadModelWeights(self, value): self.loadModelWeights = value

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
    # Model Creation
    # ---------------------------
    def create_model(self, max_value, num_classes=50, model_path="", digitsPerDraw=3, specialColumnCount=0, specialNumClasses=0,
                     embeddingInputDim=None, positional=False):
        # Trailing specialColumnCount positions (stars/dream number/viking
        # number) have their own, smaller number range than the main
        # positions - see the second output head below (same dual-head split
        # as TCN.py/LSTM.py).
        mainDigits = digitsPerDraw - specialColumnCount

        input_layer = layers.Input(shape=(self.window_size, digitsPerDraw))

        # A learned vector per value, summed over the draw (25 Dec 2026,
        # DrawEmbedding). embeddingInputDim: how many values a table holds
        # (run(): Joker+'s zodiac codes go beyond the digit classes).
        tables = value_tables(digitsPerDraw, specialColumnCount, positional)
        x = DrawEmbedding(embeddingInputDim or max(num_classes, specialNumClasses), self.d_model, tables, name="draw_embedding")(input_layer)
        x = SinusoidalPositionalEncoding()(x)
        x = layers.Dropout(self.dropout)(x)

        # --- Pre-LN Transformer encoder stack ---
        for _ in range(self.num_layers):
            x = TransformerEncoderBlock(num_heads=self.num_heads, key_dim=self.key_dim,
                                        ffn_factor=self.ffn_factor, dropout=self.dropout)(x)

        # Pre-LN blocks leave the residual stream un-normalized on exit, so
        # close the stack with one final LayerNormalization (standard pre-LN
        # practice) before the readout.
        x = layers.LayerNormalization(epsilon=1e-6)(x)

        # --- Readout: the state of the newest draw (25 Dec 2026) ---
        # It has attended to every draw of the window by now. Until this day
        # the average over all draws' states was read, in which the newest
        # draw is one of 30. Each change on its own and both together, on
        # planted Pick3 histories: docs/models.md. Keeping the average beside
        # it gained nothing, not even on a digit favoured for 60 draws.
        x = x[:, -1, :]

        # --- Output head(s) ---
        # Dense (linear) -> Reshape -> Softmax(axis=-1), NOT softmax inside
        # the Dense: softmax before the Reshape normalizes over the whole
        # flattened digitsPerDraw*num_classes vector instead of per position
        # (the bug TCN.py's comment documents) - this way each position's
        # probabilities sum to 1 independently.
        main_logits = layers.Dense(mainDigits * num_classes,
                                    kernel_regularizer=regularizers.l2(self.l2Regularization))(x)
        main_logits = layers.Reshape((mainDigits, num_classes))(main_logits)
        if not positional:
            # On a set game a number may land in any of the sorted places, so
            # besides a score per place each number gets one score for the
            # whole ticket, added in every place (25 Dec 2026): what is
            # learned about a number is learned once, not once per place.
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
        # rate/dropout/l2 combos on other DL models in this repo).
        optimizer = optimizers.Adam(learning_rate=self.learning_rate, clipnorm=1.0)
        model.compile(loss=loss, optimizer=optimizer, metrics=metrics)

        # Architecture fingerprint: only the parameters that shape the
        # weights or the input/output dimensions. Saved next to the weights;
        # on load, a mismatch (e.g. hyperopt just tuned different
        # d_model/window) triggers a fresh retrain instead of crashing on a
        # shape mismatch or silently keeping the old architecture's weights.
        # Non-shape parameters (dropout rate, learning rate, l2, ...) are
        # deliberately excluded so warm-starting keeps saving training time
        # when only those change. The sinusoidal positional encoding is
        # fixed (no weights) and fully determined by window_size + d_model,
        # both already fingerprinted.
        self._weights_fingerprint = {
            "max_value": int(max_value),
            "num_classes": int(num_classes),
            "digitsPerDraw": int(digitsPerDraw),
            "specialColumnCount": int(specialColumnCount),
            "specialNumClasses": int(specialNumClasses),
            "d_model": int(self.d_model),
            "num_layers": int(self.num_layers),
            "num_heads": int(self.num_heads),
            "key_dim": int(self.key_dim),
            "ffn_factor": int(self.ffn_factor),
            "window_size": int(self.window_size),
            "embedding_input_dim": int(embeddingInputDim or max(num_classes, specialNumClasses)),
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
                            callbacks=[*helpers.val_loss_callbacks(self, early_stopping, reduce_lr), checkpoint, TerminateOnNaN(), *self._timeBudgetCallbacks(model_name), SelectiveProgbarLogger(verbose=1, epoch_interval=50)])
        return history

    # ---------------------------
    # Run Training + Prediction
    # ---------------------------
    @weightsStamp.stamped_run
    def run(self, name="pick3", skipLastColumns=0, maxRows=0, skipRows=0, years_back=None, strict_val=True, specialColumnCount=0):
        train_data, val_data, max_value, train_labels, val_labels, numbers, num_classes, unique_labels = helpers.load_data(
            self.dataPath, skipLastColumns, maxRows=maxRows, skipRows=skipRows, years_back=years_back
        )
        # the draw dates of `numbers`, for the special head's era (src/SpecialEraTargets.py, 21 Dec 2026)
        loaded_dates = list(helpers.last_loaded_dates)
        # The weights stamp (2026-12-22, src/WeightsStamp.py): a run whose newest draw is at or before the draw the
        # stored weights were fitted through (a rebuilt day) trains from fresh weights in a temporary folder and
        # leaves the stored ones as they are - self.modelPath is that folder until run() returns.
        weightsStamp.begin(self, name, loaded_dates, skipRows)

        # This model gets a brand-new weights folder (transformer_model), so
        # unlike the pre-existing model folders it won't exist on a fresh
        # checkout/prod deploy - without this, the very first ModelCheckpoint
        # save would crash the run.
        os.makedirs(self.modelPath, exist_ok=True)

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

        # How many values one table of the input embedding holds. The special
        # columns are read by the value minus the main range's minimum (the
        # normalization below) and must fit too: Joker+'s zodiac codes run
        # 0..11 against 10 digit classes (as in UnifiedLstmTcn.py).
        embedding_input_dim = num_classes
        if specialColumnCount > 0:
            embedding_input_dim = max(
                num_classes, int(np.max(special_unique_labels)) - int(np.min(unique_labels)) + 1)

        # Normalize labels to 0-based - without this, a raw value equal to
        # num_classes (e.g. Euromillions' 50 against a 50-class one-hot,
        # valid indices 0-49) crashes to_categorical with an out-of-bounds
        # index. Matches LSTM.py/TCN.py's normalization.
        min_label = np.min(unique_labels)
        numbers = numbers - min_label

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
            X_val, val_targets, batch_size=self.batchSize, label=f"Transformer {name}")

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
                                                          special_val_keep, label=f"Transformer {name}",
                                                          X_train=X, served=latest_raw_predictions, offset=int(min_label))

        if specialColumnCount > 0:
            main_prediction, special_prediction = latest_raw_predictions
            latest_raw_predictions, combined_labels = helpers.combine_special_prediction(
                main_prediction, special_prediction, unique_labels, special_unique_labels)
            unique_labels = combined_labels

        pd.DataFrame(history.history).plot(figsize=(8, 5))
        plt.savefig(os.path.join(self.modelPath, f"model_{name}_performance.png"))

        if weights_are_finite:
            # with the stamp: the newest draw fitted on, the epochs since the last fresh start (2026-12-22)
            helpers.save_weights_with_fingerprint(
                model, model_path, getattr(self, "_weights_fingerprint", None), row=self, history=history)
            if isinstance(getattr(self, "last_training_record", None), dict):
                self.last_training_record["method"] = READER_METHOD   # src/RowChance.py reads it in the day file
            model.save(model_path)
        if os.path.exists(checkpoint_path):
            os.remove(checkpoint_path)

        return latest_raw_predictions, unique_labels

    # ---------------------------
    # Prediction only
    # ---------------------------
    def doPrediction(self, modelPath, skipLastColumns, maxRows=0):
        numbers = helpers.load_prediction_data(self.dataPath, skipLastColumns, maxRows=maxRows)
        model = load_model(modelPath, compile=True)
        return helpers.predict_numbers(model, numbers, window_size=self.predictionWindowSize)


# ---------------------------
# Self-check: what the reader can tell apart (25 Dec 2026); no training
# ---------------------------
def _self_check():
    import tempfile
    assert value_tables(3, 0, True) == [0, 1, 2] and value_tables(7, 2, False) == [0, 0, 0, 0, 0, 1, 2]
    assert value_tables(7, 1, True) == [0, 1, 2, 3, 4, 5, 6]

    def built(**shape):
        tf.keras.utils.set_random_seed(3)
        row = TransformerModel()
        row.setWindowSize(6), row.setDModel(16), row.setNumLayers(1), row.setNumHeads(2), row.setKeyDim(8), row.setFfnFactor(2)
        row.setLoadModelWeights(False)
        return row, row.create_model(9, **shape)
    say = lambda model, x: [np.asarray(v) for v in (model(x) if isinstance(model(x), (list, tuple)) else [model(x)])]
    rng = np.random.default_rng(1)

    # a positional game: the place of a value counts, every value is a vector of its own, every draw is heard
    row, model = built(num_classes=10, digitsPerDraw=3, positional=True)
    x = rng.integers(0, 10, size=(4, 6, 3))
    x[:, -1] = [1, 2, 3]
    base = say(model, x)[0]
    assert base.shape == (4, 3, 10) and np.allclose(base.sum(axis=-1), 1, atol=1e-5)
    assert not np.allclose(base, say(model, x[:, :, ::-1])[0], atol=1e-6), "the place of a digit counts"
    for t in range(6):
        moved = x.copy()
        moved[:, t, 0] = (moved[:, t, 0] + 1) % 10
        assert not np.allclose(base, say(model, moved)[0], atol=1e-7), f"draw {t} of the window reaches the output"
    assert model.get_layer("draw_embedding").embedding.embeddings.shape == (30, 16)
    # the output is made from the state of the newest draw, not from the average or another draw's
    states = [layer for layer in model.layers if isinstance(layer, layers.LayerNormalization)][-1]
    state = np.asarray(models.Model(model.input, states.output)(x))
    head = next(layer for layer in model.layers if isinstance(layer, layers.Dense))
    read = lambda vector: np.asarray(tf.nn.softmax(tf.reshape(head(vector), (4, 3, 10)), axis=-1))
    assert np.allclose(base, read(state[:, -1]), atol=1e-6), "the newest draw's state is read"
    assert not np.allclose(base, read(state.mean(axis=1)), atol=1e-4) and not np.allclose(base, read(state[:, 0]), atol=1e-4)
    # the order of the older draws counts too: the state knows how far back a draw is
    assert not np.allclose(base, say(model, x[:, [1, 0, 2, 3, 4, 5]])[0], atol=1e-7), "two older draws change places"
    prints = row._weights_fingerprint
    assert prints["reader_method"] == READER_METHOD and prints["positional"] is True
    assert "number_scores" not in [layer.name for layer in model.layers]

    # a set game with two special columns: the order of the main numbers says nothing, a special number is no main one
    row, model = built(num_classes=50, digitsPerDraw=7, specialColumnCount=2, specialNumClasses=12, positional=False)
    x = np.stack([np.concatenate([rng.choice(50, 5, replace=False), [3, 8]]) for _ in range(12)]).reshape(2, 6, 7)
    main, special = say(model, x)
    assert main.shape == (2, 5, 50) and special.shape == (2, 2, 12)
    assert np.allclose(main, say(model, x[:, :, [4, 2, 0, 1, 3, 5, 6]])[0], atol=1e-5), "a set: the same draw in another order"
    assert not np.allclose(main, say(model, x[:, :, [0, 1, 2, 3, 4, 6, 5]])[0], atol=1e-7), "each special column has its own table"
    assert model.get_layer("draw_embedding").embedding.embeddings.shape == (150, 16)
    assert "number_scores" in [layer.name for layer in model.layers]

    # Joker+: a zodiac code beyond the digit classes has a vector (an index outside the table raises on the CPU)
    _, model = built(num_classes=10, digitsPerDraw=7, specialColumnCount=1, specialNumClasses=12, embeddingInputDim=12, positional=True)
    x = np.full((1, 6, 7), 9)
    x[..., 6] = 11
    assert say(model, x)[1].shape == (1, 1, 12)

    with tempfile.TemporaryDirectory() as folder:
        # a saved model reads back as it was
        row, model = built(num_classes=10, digitsPerDraw=3, positional=True)
        x = rng.integers(0, 10, size=(2, 6, 3))
        path = os.path.join(folder, "m.keras")
        model.save(path)
        again = load_model(path, compile=False, custom_objects={c.__name__: c for c in (DrawEmbedding, SinusoidalPositionalEncoding, TransformerEncoderBlock)})
        assert np.allclose(say(model, x)[0], say(again, x)[0], atol=1e-6)
        # weights of the reader before this day are not taken: the fingerprint is another one
        helpers.save_weights_with_fingerprint(model, path, row._weights_fingerprint)
        assert helpers.load_weights_if_fingerprint_matches(model, path, row._weights_fingerprint)
        for change in ({"reader_method": None}, {"reader_method": "2026-01-01"}):
            old = {k: v for k, v in {**row._weights_fingerprint, **change}.items() if v is not None}
            helpers.save_weights_with_fingerprint(model, path, old)
            assert not helpers.load_weights_if_fingerprint_matches(model, path, row._weights_fingerprint), change

    # run() hands the network what its game needs and marks the row (nothing is trained: the fit is a stand-in)
    import contextlib
    import datetime
    import io
    from types import SimpleNamespace
    for name, digits, table, scored in (
            ("jokerplus", True, 12, False), ("euromillions", False, 50, True)):
        with tempfile.TemporaryDirectory() as folder:
            days, rows = 90, []
            for d in range(days):
                main = [int(v) for v in rng.integers(0, 10, 6)] if digits else sorted(int(v) + 1 for v in rng.choice(50, 5, replace=False))
                stars = [d % 12] if digits else sorted(int(v) + 1 for v in rng.choice(12, 2, replace=False))
                rows.append((datetime.date(2026, 12, 1) - datetime.timedelta(days=d), main + stars))
            data = os.path.join(folder, name)
            os.makedirs(data)
            for year in sorted({day.year for day, _ in rows}):
                with open(os.path.join(data, f"{name}-gamedata-NL-{year}.csv"), "w") as handle:
                    handle.write("Datum;" + ";".join(f"Nummer {i + 1}" for i in range(len(rows[0][1]))) + "\n")
                    handle.writelines(f"{day.isoformat()};" + ";".join(str(v) for v in values) + "\n" for day, values in rows if day.year == year)
            row = TransformerModel()
            row.setDataPath(data), row.setModelPath(os.path.join(folder, "weights"))
            row.setWindowSize(6), row.setPredictionWindowSize(6), row.setDModel(16), row.setNumLayers(1), row.setNumHeads(2), row.setKeyDim(8)
            seen = {}

            def fitted(model, *_, **__):
                seen["model"] = model
                return SimpleNamespace(history={"loss": [1.0], "val_loss": [1.0]}, epoch=[0])
            row.train_model = fitted
            with contextlib.redirect_stdout(io.StringIO()):
                raw, _ = row.run(name, specialColumnCount=1 if digits else 2)
            assert np.isfinite(np.asarray(raw)).all()
            assert seen["model"].get_layer("draw_embedding").num_values == table, (name, seen["model"].get_layer("draw_embedding").num_values)
            assert ("number_scores" in [layer.name for layer in seen["model"].layers]) == scored, name
            assert row.last_training_record["method"] == READER_METHOD, "src/RowChance.METHOD_CHANGES reads it in the day file"
    print("TransformerModel self-check passed")


def _demo():
    transformer_model = TransformerModel()

    name = "pick3"
    path = os.getcwd()
    dataPath = os.path.join(os.path.abspath(os.path.join(path, os.pardir)), "test", "trainingData", name)
    modelPath = os.path.join(os.path.abspath(os.path.join(path, os.pardir)), "test", "models", "transformer_model")

    jsonDirPath = os.path.join(os.path.abspath(os.path.join(path, os.pardir)), "test", "database", name)
    sequenceToPredictFile = os.path.join(jsonDirPath, "2025-8-3.json")

    with open(sequenceToPredictFile, "r") as openfile:
        sequenceToPredict = json.load(openfile)

    transformer_model.setLoadModelWeights(False)
    transformer_model.setModelPath(modelPath)
    transformer_model.setDataPath(dataPath)
    transformer_model.setBatchSize(16)
    transformer_model.setEpochs(1000)
    transformer_model.setLearningRate(0.001)
    transformer_model.setDropout(0.3)
    transformer_model.setL2Regularization(0.0005)
    transformer_model.setEarlyStopPatience(20)
    transformer_model.setReduceLearningRatePatience(5)
    transformer_model.setReducedLearningRateFactor(0.5)
    transformer_model.setWindowSize(30)
    transformer_model.setPredictionWindowSize(30)
    transformer_model.setLabelSmoothing(0.05)
    transformer_model.setDModel(64)
    transformer_model.setNumLayers(2)
    transformer_model.setNumHeads(4)
    transformer_model.setKeyDim(32)
    transformer_model.setFfnFactor(4)

    latest_raw_predictions, unique_labels = transformer_model.run(name, years_back=20, strict_val=True)
    num_classes = len(unique_labels)

    latest_raw_predictions = latest_raw_predictions.tolist()
    predicted_digits = np.argmax(latest_raw_predictions, axis=-1)
    top3_indices = np.argsort(latest_raw_predictions, axis=-1)[:, -3:][:, ::-1]

    print(f"Top prediction per digit: {top3_indices[0].tolist()}")

    print("Prediction: ", predicted_digits.tolist())
    print("Real result: ", sequenceToPredict["realResult"])


# ---------------------------
# Main
# ---------------------------
if __name__ == "__main__":
    _demo() if "--demo" in sys.argv[1:] else _self_check()
