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

# The method the row's trainingRecord names (25 Dec 2026): each number keeps its own path beside its neighbourhood, the
# graph holds deviations from chance, the numbers are scored against the window. src/RowChance.METHOD_CHANGES tells a
# ticket of this code from an older one by it; a later change of method moves the date there and here.
GRAPH_METHOD = "2026-12-25"


# ---------------------------
# The graph: pairs drawn together more or less often than chance
# ---------------------------
def expected_pairs(degree, steps=60):
    """
    How often each pair of numbers is expected in one draw together, from how often each number is drawn (degree, the
    row sums of the pair counts) and nothing else: u_i * u_j off the diagonal, with u fitted until the rows add up to
    the degrees. The plain product of the degrees would count each number with itself and be a few percent low.
    """
    u = degree / np.sqrt(max(float(degree.sum()), 1e-12))
    for _ in range(steps):
        u = np.sqrt(np.maximum(u, 1e-12) * degree / np.maximum(u.sum() - u, 1e-12))
    expected = np.outer(u, u)
    np.fill_diagonal(expected, 0.0)
    return expected


def deviation_graph(pairs, unit):
    """
    The graph the model reads (25 Dec 2026): observed against expected pair counts in standard errors, positive for a
    pair drawn together more often than its numbers' frequencies explain, negative for less often. `unit` is the
    variance one counted pair stands for (sum w^2 / sum w of the recency weights; 1 without them).

    A row is divided by its length, and by sqrt(K - 1) at least - the length a row of pure noise has. So the neighbours
    together weigh about as much as the number itself (which has its own path in the layer, weight 1), and never more.
    Until this day the graph was the raw counts plus 1 on the diagonal: hundreds to thousands against 1 on a graph where
    nearly every pair has occurred, so each number's vector became the average of all numbers' - 11% of the difference
    between two numbers was left on pick3 after one layer, 1.6% on keno - and the counts carried the numbers'
    frequencies, not what is drawn together more often than chance.
    """
    expected = expected_pairs(pairs.sum(axis=1))
    z = np.where(expected > 1e-9, (pairs - expected) / np.sqrt(np.maximum(expected * unit, 1e-12)), 0.0)
    length = np.sqrt((z ** 2).sum(axis=1, keepdims=True))
    return z / np.maximum(length, np.sqrt(max(len(z) - 1.0, 1.0)))


# ---------------------------
# Graph readout layer (graph stack + window gather)
# ---------------------------
@tf.keras.utils.register_keras_serializable(package="gnn")
class GraphWindowReadout(layers.Layer):
    # One layer owns the whole "graph side" of the model: the graph stack over
    # the co-occurrence graph plus the gather that conditions on the recent
    # window. The adjacency is DATA, not weights - it is recomputed in numpy
    # on every run() from the training draws and baked in here as a
    # tf.constant. Baking them into the graph (rather than
    # making them a second model input) is deliberate: helpers.predict_numbers
    # feeds the model exactly one input, the (1, window_size, digitsPerDraw)
    # window tensor, so a single-input model keeps the shared prediction path
    # working unchanged for this model too.
    #
    # own_path (25 Dec 2026): each number keeps its own vector beside what its neighbours say (H' = relu(H W_own +
    # A H W + b), as GraphSAGE does), a set game's draw is read against the average number, and the layer hands out
    # the numbers' vectors as well, for the scoring head. False - every model saved before that day, whose config has
    # no such key - is the layer as it was: the neighbourhood only, the plain mean, two outputs.
    def __init__(self, adjacency=None, node_features=None, main_digits=3,
                 gcn_units=32, num_gcn_layers=2, embedding_dim=16,
                 special_num_classes=0, l2=0.0005, positional=False, own_path=False, **kwargs):
        super().__init__(**kwargs)
        # Constants, not add_weight: they must never train and never end up
        # in the fingerprint - only their SHAPE (num_classes, feature count)
        # shapes the trainable weights below, and those dims are
        # fingerprinted by create_model.
        self.adjacency = None if adjacency is None else tf.constant(np.asarray(adjacency), dtype=tf.float32)
        self.node_features = None if node_features is None else tf.constant(np.asarray(node_features), dtype=tf.float32)
        self.main_digits = main_digits
        self.gcn_units = gcn_units
        self.num_gcn_layers = num_gcn_layers
        self.embedding_dim = embedding_dim
        self.special_num_classes = special_num_classes
        self.l2 = l2
        # positional games keep the slot of each value (21 Dec 2026, see call); False - the set games, and every
        # model saved before that day (its config has no such key) - pools the draw as a set
        self.positional = bool(positional)
        self.own_path = bool(own_path)

    def build(self, input_shape):
        num_classes = int(self.adjacency.shape[0])
        static_feature_count = 0 if self.node_features is None else int(self.node_features.shape[1])

        # Trainable per-number embedding: the number's starting vector. The
        # models saved before 25 Dec 2026 put four static features beside it.
        self.node_embedding = self.add_weight(
            name="node_embedding",
            shape=(num_classes, self.embedding_dim),
            initializer="glorot_uniform",
            regularizer=regularizers.l2(self.l2))

        # Graph kernels, stacked: H' = relu(H @ W_own + A @ H @ W + b). A
        # number's representation takes in its community (numbers drawn
        # together more often than chance), which is the whole point of this
        # model vs the purely sequential ones, and stays that number's.
        in_dim = static_feature_count + self.embedding_dim
        self.own_kernels = []
        self.gcn_kernels = []
        self.gcn_biases = []
        for i in range(self.num_gcn_layers):
            if self.own_path:
                self.own_kernels.append(self.add_weight(
                    name=f"own_kernel_{i}",
                    shape=(in_dim, self.gcn_units),
                    initializer="glorot_uniform",
                    regularizer=regularizers.l2(self.l2)))
            self.gcn_kernels.append(self.add_weight(
                name=f"gcn_kernel_{i}",
                shape=(in_dim, self.gcn_units),
                initializer="glorot_uniform",
                regularizer=regularizers.l2(self.l2)))
            self.gcn_biases.append(self.add_weight(
                name=f"gcn_bias_{i}",
                shape=(self.gcn_units,),
                initializer="zeros"))
            in_dim = self.gcn_units

    def node_vectors(self):
        """What the graph stack makes of every number: (num_classes, gcn_units). Batch-independent, so it runs once
        per forward pass - cheap even for Keno (70x70 matmuls), regardless of batch size."""
        h = self.node_embedding if self.node_features is None else tf.concat([self.node_features, self.node_embedding], axis=-1)
        for i, (kernel, bias) in enumerate(zip(self.gcn_kernels, self.gcn_biases)):
            message = tf.matmul(self.adjacency, tf.matmul(h, kernel)) + bias
            h = tf.nn.relu(message + tf.matmul(h, self.own_kernels[i]) if self.own_path else message)
        return h

    def call(self, window):
        h = self.node_vectors()

        # Readout conditioning on the recent window: look up the graph
        # vector of every MAIN number in every draw of the window and
        # pool them per timestep. Only the main columns index the node table -
        # the trailing special columns (stars/dream/viking number) live in
        # their own smaller label space, so their 0-based indices would
        # collide with main numbers 0..specialNumClasses-1.
        idx = tf.cast(window[:, :, :self.main_digits], tf.int32)
        gathered = tf.gather(h, idx)                       # (batch, T, mainDigits, units)
        if self.positional:
            # Positional games (pick3, Joker+, the market games; Helpers.is_positional_game) keep the slot
            # (21 Dec 2026): the slots' embeddings side by side, (batch, T, mainDigits * units), so (1,2,3) and
            # (3,2,1) differ and a per-position dependency reaches the GRU. The mean made them one step.
            step_embeddings = tf.reshape(
                gathered, [-1, int(window.shape[1]), self.main_digits * int(gathered.shape[-1])])
        else:
            # set games: the draw is a set of numbers, its order carries nothing
            step_embeddings = tf.reduce_mean(gathered, axis=2)  # (batch, T, units)
            if self.own_path:
                # The mean of 20 of keno's 70 vectors is nearly the same in every draw: what the draw says is the
                # small difference from the average number, sqrt(n) times smaller than one number's. Read as that
                # difference and put back on one number's scale (25 Dec 2026) - with the plain mean the row was
                # blind on keno's shape to a planted dependency of rho 0.5, with or without the graph.
                step_embeddings = (step_embeddings - tf.reduce_mean(h, axis=0)) * float(self.main_digits) ** 0.5

        # Special-column games: append the (scaled) raw special history to
        # each timestep so the special head isn't predicting blind from main
        # -number context alone. Kept raw (no own graph) - with only 1-2
        # special digits per draw there is barely any co-occurrence structure
        # to convolve over.
        if self.main_digits < window.shape[-1]:
            special_scale = float(max(self.special_num_classes, 1))
            step_embeddings = tf.concat(
                [step_embeddings, window[:, :, self.main_digits:] / special_scale], axis=-1)

        # Global mean node embedding, tiled per batch so it can be concatenated
        # after the GRU. The same on every window of a run: a learned bias.
        global_embedding = tf.reduce_mean(h, axis=0)
        global_embedding = tf.tile(global_embedding[None, :], [tf.shape(window)[0], 1])

        if self.own_path:
            return step_embeddings, global_embedding, tf.tile(h[None, :, :], [tf.shape(window)[0], 1, 1])
        return step_embeddings, global_embedding

    def get_config(self):
        # Keras 3 refuses to serialize a layer whose __init__ took
        # non-serializable args (the checkpoint callback saves the full
        # .keras model every best epoch, so this runs during training, not
        # just at the final model.save). The graph constants are shipped as
        # plain nested lists - a few KB for most games, ~100KB for Keno's
        # 80x80 adjacency, both fine inside the zipped .keras archive.
        config = super().get_config()
        config.update({
            "adjacency": None if self.adjacency is None else self.adjacency.numpy().tolist(),
            "node_features": None if self.node_features is None else self.node_features.numpy().tolist(),
            "main_digits": self.main_digits,
            "gcn_units": self.gcn_units,
            "num_gcn_layers": self.num_gcn_layers,
            "embedding_dim": self.embedding_dim,
            "special_num_classes": self.special_num_classes,
            "l2": self.l2,
            "positional": self.positional,
            "own_path": self.own_path,
        })
        return config


# ---------------------------
# GNN Model Class
# ---------------------------
class GNNModel:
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
        self.gcn_units = 32
        self.num_gcn_layers = 2
        self.embedding_dim = 16
        # Exponential recency weight for the co-occurrence adjacency: a pair
        # seen `age` draws ago contributes decay^age. 0.999 keeps years of
        # history relevant (half-life ~690 draws) while still letting the
        # graph drift with the recent regime.
        self.decay = 0.999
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
    def setGcnUnits(self, value): self.gcn_units = value
    def setNumGcnLayers(self, value): self.num_gcn_layers = value
    def setEmbeddingDim(self, value): self.embedding_dim = value
    def setDecay(self, value): self.decay = value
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
    # Graph construction (numpy, per run)
    # ---------------------------
    def build_graph_inputs(self, main_draws, num_classes):
        """
        The graph of one run: (num_classes, num_classes), see deviation_graph. DATA, not weights: recomputed from the
        TRAINING portion of the (0-based, oldest first) draw history and handed to create_model as a constant. From the
        training portion only, so the graph never encodes the validation draws the model is scored against - which
        also means the served row reads a graph that ends where its validation draws begin, like its weights.

        Until 25 Dec 2026 four static features per number went with it: the long-run frequency, the frequency and the
        draws since last seen at the end of the training split, the degree. They were the same on every window of a
        run - a feature of the training split's end, not of the window that was being read, and years old on the
        served one - so they told the model nothing its trainable vector per number cannot hold. No leak (a constant
        says nothing about a window), no use: without them the planted control read the same or more.
        """
        # Pair counts with exponential recency weighting: every pair of
        # numbers in the same draw counts, recent draws more.
        weights = self.decay ** np.arange(len(main_draws) - 1, -1, -1, dtype=np.float64)
        pairs = np.zeros((num_classes, num_classes), dtype=np.float64)
        for draw, w in zip(main_draws, weights):
            rows, cols = np.meshgrid(draw, draw)
            # np.add.at instead of fancy-index += : repeated digits inside
            # one draw (possible for pick3) would otherwise be silently
            # collapsed by numpy's buffered assignment.
            np.add.at(pairs, (rows.ravel(), cols.ravel()), w)
        # A number co-occurring with itself carries no pair information.
        np.fill_diagonal(pairs, 0.0)
        unit = float((weights ** 2).sum() / weights.sum()) if len(weights) else 1.0
        return deviation_graph(pairs, unit).astype(np.float32)

    # ---------------------------
    # Model Creation
    # ---------------------------
    def create_model(self, max_value, num_classes=50, model_path="", digitsPerDraw=3,
                     specialColumnCount=0, specialNumClasses=0, adjacency=None, positional=False):
        # Trailing specialColumnCount positions (stars/dream number/viking
        # number) have their own, smaller number range than the main
        # positions - see the second output head below.
        mainDigits = digitsPerDraw - specialColumnCount

        window_input = layers.Input(shape=(self.window_size, digitsPerDraw))

        # The co-occurrence graph + gather of the window's numbers - see
        # GraphWindowReadout for why the graph is baked in as a constant.
        step_embeddings, global_embedding, node_vectors = GraphWindowReadout(
            adjacency=adjacency,
            main_digits=mainDigits,
            gcn_units=self.gcn_units,
            num_gcn_layers=self.num_gcn_layers,
            embedding_dim=self.embedding_dim,
            special_num_classes=specialNumClasses,
            l2=self.l2Regularization,
            positional=positional,
            own_path=True)(window_input)

        # Small GRU over the per-timestep node embeddings (pooled on the set
        # games, side by side per slot on the positional ones): this is
        # what turns the static graph into a predictor - the trajectory of
        # "which communities have been firing lately" instead of a single
        # snapshot. Kept at gcn_units (32 by default) so even Keno's
        # 20-digit/80-class windows stay cheap on the 6GB prod GPU.
        x = layers.GRU(self.gcn_units)(step_embeddings)
        x = layers.Concatenate()([x, global_embedding])
        x = layers.Dense(2 * self.gcn_units, activation="relu",
                         kernel_regularizer=regularizers.l2(self.l2Regularization))(x)
        x = layers.Dropout(self.dropout)(x)

        # --- Output head(s) ---
        # Dense (linear) -> Reshape -> Softmax(axis=-1), NOT softmax inside
        # the Dense: softmax before the reshape would normalize over the
        # whole flattened digitsPerDraw*num_classes vector instead of per
        # position (the bug TCN.py's head comment documents).
        main_logits = layers.Dense(mainDigits * num_classes,
                                   kernel_regularizer=regularizers.l2(self.l2Regularization))(x)
        main_logits = layers.Reshape((mainDigits, num_classes))(main_logits)
        if not positional:
            # Set games: beside it the numbers themselves are scored (25 Dec 2026) - per position a query from the
            # window, held against every number's vector. A number the window points at gains because of what its vector
            # is, instead of through a weight of its own per position that has to be learned from its own draws: on
            # keno's shape, at the default settings, a planted number -> number + 1 at rho 0.5 was read in 3 of 3 seeds
            # with it, in none without (an arbitrary successor per number instead of the next one: 4 of 6, in review). Not on the positional games: ten classes per slot gained nothing by it (same day).
            queries = layers.Dense(mainDigits * self.gcn_units,
                                   kernel_regularizer=regularizers.l2(self.l2Regularization))(x)
            queries = layers.Reshape((mainDigits, self.gcn_units))(queries)
            main_logits = layers.Add()([main_logits, layers.Dot(axes=(2, 2))([queries, node_vectors])])
        main_output = layers.Softmax(axis=-1, name="main_output")(main_logits)

        if specialColumnCount > 0:
            special_logits = layers.Dense(specialColumnCount * specialNumClasses,
                                          kernel_regularizer=regularizers.l2(self.l2Regularization))(x)
            special_logits = layers.Reshape((specialColumnCount, specialNumClasses))(special_logits)
            special_output = layers.Softmax(axis=-1, name="special_output")(special_logits)

            model = models.Model(inputs=window_input, outputs=[main_output, special_output])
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
            model = models.Model(inputs=window_input, outputs=main_output)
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
        # inf/nan (seen in practice with some hyperopt-sampled parameter
        # combos, especially on Keno's large 20-position, 80-class output).
        optimizer = optimizers.Adam(learning_rate=self.learning_rate, clipnorm=1.0)
        model.compile(loss=loss, optimizer=optimizer, metrics=metrics)

        # Architecture fingerprint: ONLY the parameters that shape the
        # weights or input/output dimensions - a mismatch triggers a fresh
        # retrain instead of a shape-mismatch crash or silently stale
        # architecture (see load_weights_if_fingerprint_matches). The
        # adjacency VALUES are deliberately excluded: they change with every
        # new draw, but never change any weight shape - only num_classes
        # does, and that is here. What the graph MEANS is here (GRAPH_METHOD).
        # Non-shape parameters (dropout, learning rate, l2, decay) are also
        # excluded so warm-starting keeps saving training time when only
        # those change.
        self._weights_fingerprint = {
            "num_classes": int(num_classes),
            "digitsPerDraw": int(digitsPerDraw),
            "specialColumnCount": int(specialColumnCount),
            "specialNumClasses": int(specialNumClasses),
            "gcn_units": int(self.gcn_units),
            "num_gcn_layers": int(self.num_gcn_layers),
            "embedding_dim": int(self.embedding_dim),
            "window_size": int(self.window_size),
            # the own path, the graph of deviations and the scoring head: weights of the raw-count graph start fresh
            "graph_method": GRAPH_METHOD,
        }
        # the slot-keeping readout of the positional games (21 Dec 2026) has a wider GRU input than the pooled one
        if positional:
            self._weights_fingerprint["positional_readout"] = True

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
        # Like TransformerModel/AutoencoderAnomaly: the weights folder (e.g.
        # data/models/gnn_model) doesn't exist on a fresh checkout, and the
        # ModelCheckpoint/savefig calls below would fail without it.
        os.makedirs(self.modelPath, exist_ok=True)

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

        # Normalize labels to 0-based - without this, a raw value equal to
        # num_classes (e.g. Euromillions' 50 against a 50-class one-hot,
        # valid indices 0-49) crashes to_categorical with an out-of-bounds
        # index. Also required here for the graph: the 0-based values double
        # as node indices into the adjacency/embedding tables.
        min_label = np.min(unique_labels)
        numbers = numbers - min_label

        model_path = os.path.join(self.modelPath, f"model_{name}.keras")
        checkpoint_path = os.path.join(self.modelPath, f"model_{name}_checkpoint.keras")

        n = len(numbers)
        split_idx = validationSplit.split_index(n, getattr(self, "validationShare", validationSplit.DEFAULT_SHARE),
                                               self.window_size, strict_val)

        # Graph built from the training portion only (both strict_val
        # branches train on numbers[:split_idx]) so validation draws never
        # leak into the adjacency the model conditions on.
        graph = self.build_graph_inputs(numbers[:split_idx, :mainDigits], num_classes)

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
                                  adjacency=graph,
                                  positional=helpers.is_positional_game(name))
        # Warm-start guard (25 Oct 2026, Helpers.fit_with_warm_start_guard):
        # loaded weights that no epoch beats on val_loss are put back.
        # last_val_loss is the val_loss of the weights the model now holds -
        # the best epoch's (EarlyStopping uses restore_best_weights=True, so
        # not necessarily the last one's) or the loaded weights'. Read by
        # HyperoptDeepLearning.py as a hyperopt signal.
        history, self.last_val_loss = helpers.fit_with_warm_start_guard(
            model, lambda: self.train_model(model, X, train_targets, X_val, val_targets, model_name=name),
            X_val, val_targets, batch_size=self.batchSize, label=f"GNN {name}")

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
                                                          special_val_keep, label=f"GNN {name}",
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
                self.last_training_record["method"] = GRAPH_METHOD   # src/RowChance.py reads it in the day file
            model.save(model_path)
        if os.path.exists(checkpoint_path):
            os.remove(checkpoint_path)

        return latest_raw_predictions, unique_labels


# ---------------------------
# Self-check: the numbers stay apart on the way to the GRU (25 Dec 2026), the readout keeps the slot (21 Dec 2026)
# ---------------------------
def _spread(vectors):
    """How far the rows of (n, d) lie from their mean, root mean square."""
    return float(np.sqrt(((vectors - vectors.mean(axis=0)) ** 2).sum(axis=1).mean()))


def _raw_count_graph(draws, num_classes):
    """The graph until 25 Dec 2026, for the comparison: pair counts plus 1 on the diagonal, D^-1/2 (A+I) D^-1/2."""
    pairs = np.zeros((num_classes, num_classes))
    for draw in draws:
        np.add.at(pairs, tuple(m.ravel() for m in np.meshgrid(draw, draw)), 1.0)
    np.fill_diagonal(pairs, 1.0)
    scale = 1.0 / np.sqrt(pairs.sum(axis=1))
    return (pairs * scale[:, None] * scale[None, :]).astype(np.float32)


def identity_left(graph, draws, layers_used, positional, own_path, seed=5):
    """
    (between numbers, between draws): how much of the difference between the numbers' starting vectors is left in the
    vectors the graph stack hands on, and in what one step of the GRU says about the draw (per slot on a positional
    game). Untrained weights; 1 is the starting vectors' own spread, 0 is 'cannot tell which number was drawn'.
    """
    tf.keras.utils.set_random_seed(seed)
    layer = GraphWindowReadout(adjacency=graph, main_digits=draws.shape[1], gcn_units=32, num_gcn_layers=layers_used,
                               embedding_dim=16, positional=positional, own_path=own_path)
    steps = np.asarray(layer(tf.constant(draws[:400][:, None, :].astype(np.float32)))[0])[:, 0, :]
    start = _spread(np.asarray(layer.node_embedding))
    slots = draws.shape[1] if positional else 1
    return _spread(np.asarray(layer.node_vectors())) / start, _spread(steps) / slots ** 0.5 / start


# at least this much of the identity must reach the GRU, whatever the number of layers; the construction until
# 25 Dec 2026 must read below it
IDENTITY_FLOOR = 0.3


def _self_check():
    """python3 -m src.GNN - no data, no training, no stored files."""
    rng = np.random.default_rng(3)
    row = GNNModel()

    # the graph: on fair draws no pair stands out and a row's edges together weigh about 1, the own path's weight; a
    # number drawn more often than the others gets no edges for that; pairs drawn together more often do, and those
    # that make room for them less often
    def fair(n, K, k, weights=None):
        score = rng.gumbel(size=(n, K)) + (0.0 if weights is None else np.log(weights))
        return np.argsort(-score, axis=1)[:, :k]
    row.setDecay(1.0)
    keno = fair(3000, 70, 20)
    pick3 = rng.integers(0, 10, size=(3000, 3))
    for draws, K in ((keno, 70), (pick3, 10)):
        graph = row.build_graph_inputs(draws, K)
        length = np.sqrt((graph ** 2).sum(axis=1))
        assert graph.shape == (K, K) and np.all(np.diag(graph) == 0) and np.all(length < 1.001) and 0.6 < length.mean(), (K, length)
    degree = rng.integers(200, 900, size=30).astype(float)
    assert np.allclose(expected_pairs(degree).sum(axis=1), degree, rtol=1e-6), "the expected pairs add up to the degrees"
    skewed = fair(3000, 45, 6, weights=np.where(np.arange(45) < 9, 3.0, 1.0))
    graph = row.build_graph_inputs(skewed, 45)
    raw = _raw_count_graph(skewed, 45)
    assert abs(graph[:9, :9][~np.eye(9, dtype=bool)].mean()) < 0.06, "drawn often is not drawn together"
    assert raw[:9, :9].mean() > 2 * raw[9:, 9:].mean(), "the raw counts read the frequencies as edges"
    favourite = np.where((np.arange(45) // 9)[None, :] == rng.integers(0, 5, size=(3000, 1)), np.log(3.0), 0.0)
    together = np.argsort(-(rng.gumbel(size=(3000, 45)) + favourite), axis=1)[:, :6]
    graph = row.build_graph_inputs(together, 45)
    same = (np.arange(45)[:, None] // 9 == np.arange(45)[None, :] // 9) & ~np.eye(45, dtype=bool)
    assert (graph[same] > 0).mean() > 0.95 and graph[~same & ~np.eye(45, dtype=bool)].mean() < 0, "a community is a block of positive edges"
    unseen = row.build_graph_inputs(np.array([[0, 1, 2], [1, 2, 3]] * 30), 6)
    assert np.all(np.isfinite(unseen)) and np.all(unseen[4:] == 0) and np.all(unseen[:, 4:] == 0), "a number never drawn has no edges"
    row.setDecay(0.99)
    decayed = row.build_graph_inputs(keno, 70)
    assert 0.6 < np.sqrt((decayed ** 2).sum(axis=1)).mean() < 1.001, "the recency weights are in the standard error"

    # the numbers stay apart: what the graph stack and one GRU step keep of the difference between two numbers, on a
    # dense set game and on pick3, with one, two and three layers - and the old construction fails the same floor
    lines = []
    for name, draws, K, positional in (("keno", keno, 70, False), ("pick3", pick3, 10, True)):
        graph, raw = row.build_graph_inputs(draws, K), _raw_count_graph(draws, K)
        for depth in (1, 2, 3):
            now = identity_left(graph, draws, depth, positional, own_path=True)
            old = identity_left(raw, draws, depth, positional, own_path=False)
            lines.append(f"{name} {depth} layer{'s' if depth > 1 else ''} {now[0]:.0%}/{now[1]:.0%} (was {old[0]:.1%}/{old[1]:.1%})")
            assert min(now) >= IDENTITY_FLOOR, f"the numbers are averaged away: {lines[-1]}"
            assert max(old) < IDENTITY_FLOOR / 2, f"the check must fail the construction until 25 Dec 2026: {lines[-1]}"

    # 21 Dec 2026: two windows that differ only by the order of the slots in every draw read differently on a
    # positional game and the same on a set game
    K, T, units = 10, 5, 8
    graph = row.build_graph_inputs(pick3, K)
    window = rng.integers(0, K, size=(4, T, 3)).astype(np.float32)
    while np.all(window == window[:, :, ::-1]):
        window = rng.integers(0, K, size=(4, T, 3)).astype(np.float32)
    swapped = window[:, :, ::-1].copy()   # the same values in every draw, the slots reversed

    def readout(positional):
        layer = GraphWindowReadout(adjacency=graph, main_digits=3, gcn_units=units, num_gcn_layers=2, embedding_dim=4,
                                   positional=positional, own_path=True)
        a, _, nodes = layer(tf.constant(window))
        assert tuple(nodes.shape) == (4, K, units), nodes.shape
        return layer, np.asarray(a), np.asarray(layer(tf.constant(swapped))[0])

    layer, a, b = readout(True)
    assert a.shape == (4, T, 3 * units) and not np.allclose(a, b), "positional: the slot order must reach the GRU"
    pooled, c, d = readout(False)
    assert c.shape == (4, T, units) and np.allclose(c, d, atol=1e-5), "set game: the order of a draw carries nothing"

    # the saved config: the flags round-trip; a config of an older model (no 'own_path', none of 'positional' before
    # 21 Dec 2026; static features beside the counts) is the layer it was saved as, with its weights' shapes
    again = GraphWindowReadout.from_config(layer.get_config())
    assert again.positional is True and again.own_path is True and again.node_features is None
    old = GraphWindowReadout(adjacency=_raw_count_graph(pick3, K), node_features=rng.random((K, 4)), main_digits=3,
                             gcn_units=units, num_gcn_layers=2, embedding_dim=4, positional=True).get_config()
    old.pop("own_path")
    legacy = GraphWindowReadout.from_config(old)
    assert legacy.own_path is False and len(legacy(tf.constant(window))) == 2
    assert [tuple(w.shape) for w in legacy.weights] == [(K, 4), (8, units), (units,), (units, units), (units,)], legacy.weights
    old.pop("positional")
    assert GraphWindowReadout.from_config(old).positional is False

    # the whole model, untrained weights: the positional row's output moves with the slot order, the set row's not; a
    # saved model loads and predicts the same; weights of the raw-count graph are never warm-started
    import tempfile
    row.setLoadModelWeights(False)
    row.setWindowSize(T)
    row.setGcnUnits(units)
    row.setEmbeddingDim(4)
    outputs, prints = {}, {}
    for positional in (True, False):
        for depth in (3, 1):
            row.setNumGcnLayers(depth)
            model = row.create_model(K, num_classes=K, digitsPerDraw=3, adjacency=graph, positional=positional)
        outputs[positional] = (np.asarray(model(window, training=False)), np.asarray(model(swapped, training=False)))
        prints[positional] = dict(row._weights_fingerprint)
        with tempfile.TemporaryDirectory() as folder:
            model.save(os.path.join(folder, "model_x.keras"))
            loaded = load_model(os.path.join(folder, "model_x.keras"), compile=False)
            assert np.allclose(np.asarray(loaded(window, training=False)), outputs[positional][0], atol=1e-6)
    assert outputs[True][0].shape == (4, 3, K) and np.allclose(outputs[True][0].sum(axis=-1), 1.0, atol=1e-5)
    assert not np.allclose(*outputs[True]), "positional model: the slot order changes the prediction"
    assert np.allclose(*outputs[False], atol=1e-5), "set model: the slot order changes nothing"
    assert prints[True].get("positional_readout") is True and "positional_readout" not in prints[False]
    assert {k: v for k, v in prints[True].items() if k != "positional_readout"} == prints[False]
    assert prints[False]["graph_method"] == GRAPH_METHOD and "node_feature_count" not in prints[False]

    # Joker+-like: six slots and the special column appended raw, a head of its own for it
    joker = rng.integers(0, K, size=(2, T, 7)).astype(np.float32)
    joker[:, :, 6] = rng.integers(0, 12, size=(2, T))
    special = GraphWindowReadout(adjacency=graph, main_digits=6, gcn_units=units, num_gcn_layers=2, embedding_dim=4,
                                 special_num_classes=12, positional=True, own_path=True)
    steps = special(tf.constant(joker))[0]
    assert tuple(steps.shape) == (2, T, 6 * units + 1), steps.shape
    model = row.create_model(12, num_classes=K, digitsPerDraw=7, specialColumnCount=1, specialNumClasses=12, adjacency=graph, positional=True)
    assert [tuple(o.shape) for o in model(joker, training=False)] == [(2, 6, K), (2, 1, 12)]

    assert helpers.is_positional_game("pick3") and helpers.is_positional_game("sharesmonth")
    assert not helpers.is_positional_game("lotto") and not helpers.is_positional_game("keno")
    print("GNN self-check OK. Identity left between the numbers / between the draws: " + "; ".join(lines)
          + ". The graph holds deviations from chance, positional games keep the slot, older saved models load as they were")


# ---------------------------
# Main
# ---------------------------
if __name__ == "__main__":
    if "--demo" not in sys.argv:
        # python3 -m src.GNN: the self-check (25 Dec 2026); --demo trains on the test data as this block always did
        _self_check()
        sys.exit(0)
    gnn_model = GNNModel()

    name = "pick3"
    path = os.getcwd()
    dataPath = os.path.join(os.path.abspath(os.path.join(path, os.pardir)), "test", "trainingData", name)
    modelPath = os.path.join(os.path.abspath(os.path.join(path, os.pardir)), "test", "models", "gnn_model")

    jsonDirPath = os.path.join(os.path.abspath(os.path.join(path, os.pardir)), "test", "database", name)
    sequenceToPredictFile = os.path.join(jsonDirPath, "2025-8-3.json")

    with open(sequenceToPredictFile, "r") as openfile:
        sequenceToPredict = json.load(openfile)

    gnn_model.setLoadModelWeights(False)
    gnn_model.setModelPath(modelPath)
    gnn_model.setDataPath(dataPath)
    gnn_model.setBatchSize(16)
    gnn_model.setEpochs(2000)
    gnn_model.setLearningRate(0.001)
    gnn_model.setDropout(0.3)
    gnn_model.setL2Regularization(0.0005)
    gnn_model.setEarlyStopPatience(300)
    gnn_model.setReduceLearningRatePatience(15)
    gnn_model.setReducedLearningRateFactor(0.5)
    gnn_model.setWindowSize(20)
    gnn_model.setPredictionWindowSize(20)
    gnn_model.setLabelSmoothing(0.05)
    gnn_model.setGcnUnits(32)
    gnn_model.setNumGcnLayers(2)
    gnn_model.setEmbeddingDim(16)
    gnn_model.setDecay(0.999)

    latest_raw_predictions, unique_labels = gnn_model.run(name, years_back=20, strict_val=True)
    num_classes = len(unique_labels)

    latest_raw_predictions = latest_raw_predictions.tolist()
    predicted_digits = np.argmax(latest_raw_predictions, axis=-1)
    top3_indices = np.argsort(latest_raw_predictions, axis=-1)[:, -3:][:, ::-1]

    print(f"Top prediction per digit: {top3_indices[0].tolist()}")

    print("Prediction: ", predicted_digits.tolist())
    print("Real result: ", sequenceToPredict["realResult"])
