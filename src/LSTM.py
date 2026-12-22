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

# Ensure Helpers can be imported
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

helpers = Helpers()

class SelfAttentionBlock(layers.Layer):
    def __init__(self, num_heads=4, key_dim=32, ffn_factor=4, dropout=0.0):
        super().__init__()
        self.mha = layers.MultiHeadAttention(num_heads=num_heads, key_dim=key_dim, dropout=dropout)
        self.norm1 = layers.LayerNormalization(epsilon=1e-6)
        self.ffn_factor = ffn_factor
        self.dropout = layers.Dropout(dropout)
        self.norm2 = layers.LayerNormalization(epsilon=1e-6)

    def build(self, input_shape):
        d_model = input_shape[-1]  # dynamically match input dim (e.g. 128)
        self.ffn = tf.keras.Sequential([
            layers.Dense(self.ffn_factor * d_model, activation='relu'),
            layers.Dense(d_model),   # project back to same dim
        ])

    def call(self, x, training=None):
        attn_out = self.mha(query=x, key=x, value=x, training=training)
        x = self.norm1(x + attn_out)
        ffn_out = self.ffn(x, training=training)
        x = self.norm2(x + ffn_out)
        return x


class LSTMModel:
    def __init__(self):
        self.dataPath = ""
        self.modelPath = ""
        self.epochs = 1000
        self.batchSize = 4
        self.num_lstm_layers = 1
        self.num_bidirectional_layers = 1
        self.lstm_units = 16
        self.bidirectional_lstm_units = 16
        self.dropout = 0.2
        self.l2Regularization = 0.0001
        self.earlyStopPatience = 20
        self.reduceLearningRatePatience = 5
        self.reduceLearningRateFactor = 0.9
        self.useFinalLSTMLayer = True
        self.outputActivation = "softmax"
        self.optimizer_type = 'adam'
        self.learning_rate = 0.005
        self.loadModelWeights = True
        self.window_size = 10
        self.predictionWindowSize = 20
        self.labelSmoothing = 0.1
        # Whether the loss applies labelSmoothing (25 Oct 2026). Off for the
        # LSTM Base Model: commit 49bcb2f5 (3 Feb 2026) dropped it from the
        # loss, so that row trains on plain cross-entropy and it stays
        # that way (decided 25 Oct 2026). On for its twin, the LSTM Smoothed Model (Predictor.py
        # LSTM_ROWS): the same network and tuned keys with labelSmoothing in
        # the loss, so the two rows show what smoothing does to one model.
        self.applyLabelSmoothing = False
        self.num_heads = 2
        self.key_dim = 16

    """
        Setters
    """

    def setDataPath(self, dataPath):
        self.dataPath = dataPath

    def setModelPath(self, modelPath):
        self.modelPath = modelPath

    def setEpochs(self, epochs):
        self.epochs = epochs

    def setBatchSize(self, batchSize):
        self.batchSize = batchSize

    def setNumberOfLSTMLayers(self, nLayers):
        self.num_lstm_layers = nLayers

    def setNumberOfBidrectionalLayers(self, nLayers):
        self.num_bidirectional_layers = nLayers

    def setNumberOfLstmUnits(self, units):
        self.lstm_units = units
    
    def setNumberOfBidirectionalLstmUnits(self, units):
        self.bidirectional_lstm_units = units

    def setDropout(self, dropout):
        self.dropout = dropout
    
    def setL2Regularization(self, value):
        self.l2Regularization = value
    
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

    def setValidationShare(self, value):
        self.validationShare = validationSplit.clamp_share(value)

    def setEarlyStopPatience(self, value):
        self.earlyStopPatience = value
    
    def setReduceLearningRatePAience(self, value):
        self.reduceLearningRatePatience = value
    
    def setReducedLearningRateFactor(self, value):
        self.reduceLearningRateFactor = value
    
    def setUseFinalLSTMLayer(self, value):
        self.useFinalLSTMLayer = value


    def setOutpuActivation(self, value):
        self.outputActivation = value

    def setOptimizer(self, optimizer): 
        self.optimizer_type = optimizer.lower()

    def setLearningRate(self, value):
        self.learning_rate = value

    def setLoadModelWeights(self, value):
        self.loadModelWeights = value

    def setWindowSize(self, value):
        self.window_size = value
    
    def setPredictionWindowSize(self, value):
        self.predictionWindowSize = value

    def setLabelSmoothing(self, value):
        self.labelSmoothing = value

    def setApplyLabelSmoothing(self, value):
        self.applyLabelSmoothing = bool(value)

    def _loss(self):
        # LSTM Base Model keeps the exact loss it has had since 49bcb2f5;
        # only the smoothed twin passes labelSmoothing (both heads, like the
        # TCN/unified/research rows do).
        if self.applyLabelSmoothing:
            return losses.CategoricalCrossentropy(label_smoothing=float(self.labelSmoothing))
        return losses.CategoricalCrossentropy()

    def _rowLabel(self, name):
        # names the row in the guard's and the learning check's log lines
        return f"LSTM Smoothed {name}" if self.applyLabelSmoothing else f"LSTM {name}"

    def setNumHeads(self, value):
        self.num_heads = value

    def setKeyDim(self, value):
        self.key_dim = value


    """
        Custom Metric functions
    """

    # 1. Per-digit accuracy
    # on average % of digits guessed correctly.
    def digit_accuracy(self, y_true, y_pred):
        # y_true, y_pred: (batch, 3, 10)
        y_true_labels = tf.argmax(y_true, axis=-1)   # (batch, 3)
        y_pred_labels = tf.argmax(y_pred, axis=-1)   # (batch, 3)
        matches = tf.cast(tf.equal(y_true_labels, y_pred_labels), tf.float32)
        return tf.reduce_mean(matches)  # average over digits and batch

    # 2. Any-digit hit rate
    # in % of draws, it guessed at least one digit right.
    def any_digit_hit(self, y_true, y_pred):
        y_true_labels = tf.argmax(y_true, axis=-1)   # (batch, 3)
        y_pred_labels = tf.argmax(y_pred, axis=-1)   # (batch, 3)
        # For each draw, check if ANY of the 3 digits are correct
        correct_any = tf.reduce_any(tf.equal(y_true_labels, y_pred_labels), axis=-1)
        return tf.reduce_mean(tf.cast(correct_any, tf.float32))  # average over batch

    # 3. Full-draw accuracy (redundant with categorical_accuracy, but explicit)
    # got the exact 3-digit combo % of the time (better than random 0.1%).
    def full_draw_accuracy(self, y_true, y_pred):
        y_true_labels = tf.argmax(y_true, axis=-1)
        y_pred_labels = tf.argmax(y_pred, axis=-1)
        correct_all = tf.reduce_all(tf.equal(y_true_labels, y_pred_labels), axis=-1)
        return tf.reduce_mean(tf.cast(correct_all, tf.float32))
    


    def create_model(self, max_value, num_classes=10, model_path="", digitsPerDraw=3, specialColumnCount=0, specialNumClasses=0,
                     embeddingInputDim=None):
        # --- Parameters ---
        # A smaller embedding dim is usually fine for 10 digits
        embedding_dim = 8
        # Rows of the input embedding table: num_classes unless the special
        # column's codes exceed the main range (Joker+ zodiac 0..11 vs digits
        # 0..9) - see run(), which computes the value that covers both.
        embedding_input_dim = int(embeddingInputDim) if embeddingInputDim else int(num_classes)
        lstm_units = self.lstm_units     # Enough capacity without massive overfitting
        dropout = self.dropout       # Higher dropout due to noisy data
        learning_rate = self.learning_rate

        # Trailing specialColumnCount positions (Euromillions stars, EuroDreams
        # dream number, VikingLotto viking number) have their own, smaller
        # number range than the main positions - see the second output head
        # below. mainDigits stays digitsPerDraw for games without a special
        # column (specialColumnCount=0), so that path is unchanged.
        mainDigits = digitsPerDraw - specialColumnCount

        # --- Architecture ---
        # Input Shape: (Window_Size, 3 Digits)
        input_layer = layers.Input(shape=(self.window_size, digitsPerDraw))

        # 1. Flatten to treating the stream as a single sequence of symbols
        #    If window is 5 and digits is 3, we flatten to a sequence of length 15.
        #    This often helps the LSTM see the relationship between Digit 1 and Digit 2
        #    within the same draw, not just across time.
        x = layers.Reshape((self.window_size * digitsPerDraw,))(input_layer)

        # 2. Embedding Layer
        #    Converts integer 0-9 into a vector of size 16.
        #    This removes the "magnitude" bias.
        x = layers.Embedding(input_dim=embedding_input_dim, output_dim=embedding_dim)(x)

        # 3. Bidirectional LSTM
        #    We use one strong layer. 'return_sequences=False' because we only
        #    care about the final prediction after seeing the whole window.
        x = layers.Bidirectional(layers.LSTM(lstm_units, return_sequences=False))(x)
        x = layers.Dropout(dropout)(x)

        # 4. Dense Intermediary (Optional "Thinking" layer)
        x = layers.Dense(lstm_units, activation='relu')(x)

        # 5. Output Head(s) - Linear projection -> Reshape -> Independent Softmax.
        #    Main numbers always get their own head; special columns (if any)
        #    get a second, independently-classed head off the same backbone -
        #    so the model isn't forced to predict e.g. a star number (1-12)
        #    from a 50-class softmax built for the main numbers.
        main_logits = layers.Dense(mainDigits * num_classes)(x)
        main_logits = layers.Reshape((mainDigits, num_classes))(main_logits)
        main_output = layers.Softmax(axis=-1, name="main_output")(main_logits)

        if specialColumnCount > 0:
            special_logits = layers.Dense(specialColumnCount * specialNumClasses)(x)
            special_logits = layers.Reshape((specialColumnCount, specialNumClasses))(special_logits)
            special_output = layers.Softmax(axis=-1, name="special_output")(special_logits)

            model = models.Model(inputs=input_layer, outputs=[main_output, special_output])
            loss = {
                "main_output": self._loss(),
                "special_output": special_loss(self.labelSmoothing if self.applyLabelSmoothing else 0.0),  # 21 Dec 2026: 0 on a masked window
            }
            metrics = {
                "main_output": ['accuracy', self.digit_accuracy, self.any_digit_hit],
                "special_output": ['accuracy', self.digit_accuracy, self.any_digit_hit],
            }
        else:
            model = models.Model(inputs=input_layer, outputs=main_output)
            loss = self._loss() # from_logits=False is default, which matches Softmax output
            metrics = [
                'accuracy',
                # We can keep your custom metrics here
                self.digit_accuracy,
                self.any_digit_hit
            ]

        # --- Compilation ---
        # clipnorm bounds the gradient's global L2 norm per update - the
        # standard defense against exploding gradients pushing loss to
        # inf/nan (seen in practice with some hyperopt-sampled learning
        # rate/dropout/l2 combos, especially on Keno's large 20-position,
        # 80-class output space).
        optimizer = optimizers.Adam(learning_rate=learning_rate, clipnorm=1.0)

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
            # Only recorded when it differs from num_classes (Joker+): the
            # embedding table's row count is a weight shape, but adding the
            # key unconditionally would invalidate every other game's saved
            # weights for no change in their architecture.
            **({"embedding_input_dim": int(embedding_input_dim)} if embedding_input_dim != num_classes else {}),
            "num_lstm_layers": int(self.num_lstm_layers),
            "num_bidirectional_layers": int(self.num_bidirectional_layers),
            "lstm_units": int(self.lstm_units),
            "bidirectional_lstm_units": int(self.bidirectional_lstm_units),
            "useFinalLSTMLayer": bool(self.useFinalLSTMLayer),
            "window_size": int(self.window_size),
            "num_heads": int(self.num_heads),
            "key_dim": int(self.key_dim),
            # Only on the smoothed twin, like embedding_input_dim above: the
            # loss shapes no weight, but weights trained under the other loss
            # must never warm-start this row should a weights folder be
            # copied across - and LSTM Base's fingerprint stays as it was.
            **({"labelSmoothedLoss": True} if self.applyLabelSmoothing else {}),
        }

        if self.loadModelWeights:
            helpers.load_weights_if_fingerprint_matches(model, model_path, self._weights_fingerprint)

        return model
    
    def train_model(self, model, train_data, train_labels, val_data, val_labels, model_name):
        # the validation loss, or the training loss when no draw is held back (src/ValidationSplit.py, 15 Dec 2026)
        monitor = validationSplit.monitor(val_data)
        early_stopping = EarlyStopping(monitor=monitor, patience=self.earlyStopPatience, restore_best_weights=True)
        reduce_lr = ReduceLROnPlateau(monitor=monitor, factor=self.reduceLearningRateFactor, patience=self.reduceLearningRatePatience)
        checkpoint = ModelCheckpoint(os.path.join(self.modelPath, f"model_{model_name}_checkpoint.keras"), monitor=monitor, save_best_only=True)

        history = model.fit(train_data, train_labels, validation_data=validationSplit.validation_pair(val_data, val_labels),
                            epochs=self.epochs, batch_size=self.batchSize, verbose=False, callbacks=[*helpers.val_loss_callbacks(self, early_stopping, reduce_lr), checkpoint, TerminateOnNaN(), *self._timeBudgetCallbacks(model_name), SelectiveProgbarLogger(verbose=1, epoch_interval=int(50))])
        return history

    def run(self, name='pick3', skipLastColumns=0, maxRows=0, skipRows=0, years_back=None, strict_val=False, specialColumnCount=0):
        # Load and preprocess data
        train_data, val_data, max_value, train_labels, val_labels, numbers, num_classes, unique_labels = helpers.load_data(
            self.dataPath, skipLastColumns, maxRows=maxRows, skipRows=skipRows, years_back=years_back
        )
        # the draw dates of `numbers`, for the special head's era (src/SpecialEraTargets.py, 21 Dec 2026)
        loaded_dates = list(helpers.last_loaded_dates)

        print("Numclasses: ", num_classes)

        # Trailing specialColumnCount positions (stars/dream number/viking
        # number) get their own num_classes/label range, distinct from the
        # main numbers - see create_model's second output head.
        mainDigits = numbers.shape[1] - specialColumnCount
        special_num_classes = 0
        special_unique_labels = None
        if specialColumnCount > 0:
            # today's special range (VikingLotto 1-5; src/SpecialEraTargets.py, 21 Dec 2026)
            special_unique_labels = special_head_labels(helpers, self.dataPath)
            special_num_classes = len(special_unique_labels)

        # Width of the shared input Embedding table. The window feeds main
        # AND special values through one table, indexed by the value minus
        # the main range's minimum (the normalization below), so it must
        # cover the special codes too. For Euromillions/EuroDreams/
        # VikingLotto the specials sit inside the main range and num_classes
        # is already enough; Joker+'s zodiac codes run 0..11 against 10
        # digit classes, so without this every window holding code 10 or 11
        # raised an out-of-range embedding lookup.
        embedding_input_dim = num_classes
        if specialColumnCount > 0:
            embedding_input_dim = max(
                num_classes, int(np.max(special_unique_labels)) - int(np.min(unique_labels)) + 1)

        # -------------------------------------------------------
        # Normalize labels to 0-based (works for lotto + pick3)
        # -------------------------------------------------------
        min_label = np.min(unique_labels)       # pick3 => 0, lotto => 1
        numbers = numbers - min_label           # normalize
        # Now everything is 0..num_classes-1 internally
        # -------------------------------------------------------

        # Like UnifiedLstmTcn/GNN: the smoothed twin's weights folder
        # (data/models/lstm_smoothed_model, 25 Oct 2026) does not exist until
        # its first run, and the checkpoint/savefig/save calls below need it.
        os.makedirs(self.modelPath, exist_ok=True)
        model_path = os.path.join(self.modelPath, f"model_{name}.keras")
        checkpoint_path = os.path.join(self.modelPath, f"model_{name}_checkpoint.keras")

        # -------- TIME-BASED SPLIT --------
        n = len(numbers)
        split_idx = validationSplit.split_index(n, getattr(self, "validationShare", validationSplit.DEFAULT_SHARE),
                                               self.window_size, strict_val)

        # Strict validation (no training history inside val windows)
        # training windows before the split, validation windows after it - none when the row's validation share
        # is 0 (src/ValidationSplit.py, 15 Dec 2026)
        X, y, X_val, y_val = validationSplit.split_sequences(helpers.create_sequences, numbers, split_idx, self.window_size, strict_val)

        # One-hot labels to shape (batch, digitsPerDraw, num_classes) - main
        # and special positions are one-hot encoded separately (different
        # num_classes) and trained as two heads off the same backbone.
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

        # Build & train
        model = self.create_model(max_value, num_classes=num_classes, model_path=model_path, digitsPerDraw=X.shape[2],
                                   specialColumnCount=specialColumnCount, specialNumClasses=special_num_classes,
                                   embeddingInputDim=embedding_input_dim)
        # Warm-start guard (25 Oct 2026, Helpers.fit_with_warm_start_guard):
        # loaded weights that no epoch beats on val_loss are put back.
        # last_val_loss is the val_loss of the weights the model now holds -
        # the best epoch's (EarlyStopping uses restore_best_weights=True, so
        # not necessarily the last one's) or the loaded weights'. Read by
        # HyperoptDeepLearning.py as a hyperopt signal.
        history, self.last_val_loss = helpers.fit_with_warm_start_guard(
            model, lambda: self.train_model(model, X, train_targets, X_val, val_targets, model_name=name),
            X_val, val_targets, batch_size=self.batchSize, label=self._rowLabel(name))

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

        # Predict next draw using all history available
        latest_raw_predictions = helpers.predict_numbers(model, numbers, window_size=self.predictionWindowSize)

        # The 'no better than the frequencies' label (src/LearningCheck.py,
        # 25 Oct 2026) - Predictor.py stores it on the row, nothing drops it.
        # Without validation windows it reads the training windows X and the served output (20 Dec 2026).
        self.last_learning_check = special_learning_check(model, X_val, y, y_val, mainDigits, special_train_keep,
                                                          special_val_keep, label=self._rowLabel(name),
                                                          X_train=X, served=latest_raw_predictions, offset=int(min_label))

        if specialColumnCount > 0:
            main_prediction, special_prediction = latest_raw_predictions
            latest_raw_predictions, combined_labels = helpers.combine_special_prediction(
                main_prediction, special_prediction, unique_labels, special_unique_labels)

        # latest_raw_predictions shape: (digits, num_classes) - argmax'd by
        # the caller (deepLearningMethod) against unique_labels_sorted to
        # decode indices back to real numbers.
        if specialColumnCount > 0:
            unique_labels_sorted = combined_labels
        else:
            unique_labels_sorted = sorted(unique_labels)
            unique_labels_sorted = [int(v) for v in unique_labels_sorted]

        # Plot, save, cleanup
        pd.DataFrame(history.history).plot(figsize=(8, 5))
        plt.savefig(os.path.join(self.modelPath, f'model_{name}_performance.png'))

        if weights_are_finite:
            helpers.save_weights_with_fingerprint(
                model, model_path, getattr(self, "_weights_fingerprint", None))
            model.save(model_path)
        if os.path.exists(checkpoint_path):
            os.remove(checkpoint_path)

        # Return normalized predictions + the actual labels map
        return latest_raw_predictions, unique_labels_sorted


    def doPrediction(self, modelPath, skipLastColumns, maxRows=0):
        """
        Do only a prediction. modelPath is the absolute path to the model
        """
        numbers = helpers.load_prediction_data(self.dataPath, skipLastColumns, maxRows=maxRows)

        model = load_model(modelPath, compile=True)

        # Predict numbers
        latest_raw_predictions = helpers.predict_numbers(model, numbers, window_size=self.predictionWindowSize)

        return latest_raw_predictions


# Run main function if this script is run directly (not imported as a module)
if __name__ == "__main__":

    lstm_model = LSTMModel()

    name = 'pick3'
    path = os.getcwd()
    dataPath = os.path.join(os.path.abspath(os.path.join(path, os.pardir)), "test", "trainingData", name)
    modelPath = os.path.join(os.path.abspath(os.path.join(path, os.pardir)), "test", "models", "lstm_model")

    jsonDirPath = os.path.join(os.path.abspath(os.path.join(path, os.pardir)), "test", "database", name)
    sequenceToPredictFile = os.path.join(jsonDirPath, "2025-08-02.json")

    # Opening JSON file
    with open(sequenceToPredictFile, 'r') as openfile:
        sequenceToPredict = json.load(openfile)

    numbersLength = len(sequenceToPredict["realResult"])

    lstm_model.setLoadModelWeights(False)
    lstm_model.setModelPath(modelPath)
    lstm_model.setDataPath(dataPath)
    lstm_model.setBatchSize(4)
    lstm_model.setEpochs(500)
    lstm_model.setNumberOfLSTMLayers(1)
    lstm_model.setNumberOfLstmUnits(32)
    lstm_model.setNumberOfBidrectionalLayers(1)
    lstm_model.setNumberOfBidirectionalLstmUnits(16)
    lstm_model.setOptimizer("adagrad")
    lstm_model.setLearningRate(0.0005)
    lstm_model.setDropout(0.5) # 0.2 - 0.5
    lstm_model.setL2Regularization(0.001) #0.001 - 0.00005
    lstm_model.setUseFinalLSTMLayer(False)
    lstm_model.setEarlyStopPatience(1000)
    lstm_model.setReduceLearningRatePAience(30)
    lstm_model.setReducedLearningRateFactor(0.9)
    lstm_model.setWindowSize(7)
    lstm_model.setPredictionWindowSize(lstm_model.window_size)
    lstm_model.setLabelSmoothing(0.01)
    lstm_model.setNumHeads(2)
    lstm_model.setKeyDim(64)

    latest_raw_predictions, unique_labels = lstm_model.run(name, years_back=10, strict_val=False)
    num_classes = len(unique_labels)

    #print("Labels: ", unique_labels)
    latest_raw_predictions = latest_raw_predictions.tolist()

    predicted_indices = np.argmax(latest_raw_predictions, axis=-1)
    predicted_digits = [int(unique_labels[i]) for i in predicted_indices]

    # top7_indices = np.argsort(latest_raw_predictions, axis=-1)[:, -numbersLength:][:, ::-1]
    # top7_labels = [[int(unique_labels[i]) for i in row] for row in top7_indices]
    # #print(f"Position top prediction: {top7_labels[0]}")

    matches = set(predicted_digits) & set(sequenceToPredict["realResult"])


    print("Prediction: ", predicted_digits)
    print("Real result: ", sequenceToPredict["realResult"])
    print("Numbers that matches: ", matches)


    

