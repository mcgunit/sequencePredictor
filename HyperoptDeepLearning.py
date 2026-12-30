import os, argparse, json, signal, sys

# Must be set before TensorFlow is imported (the src imports below pull it in):
# without it TF's first process grabs virtually the whole GPU at startup, so
# any second TF process - or a big trial on the 6GB card - dies with cuDNN
# RESOURCE_EXHAUSTED even when the card is otherwise idle. Allow-growth makes
# TF allocate only what it actually uses.
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
import gc
import time
import optuna
import numpy as np

from art import text2art
from datetime import datetime, timezone
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor, TimeoutError as FuturesTimeoutError


from src.TCN import TCNModel
from src.LSTM import LSTMModel
from src.UnifiedLstmTcn import UnifiedLstmTcnModel
from src.UnifiedLstmGruTcn import UnifiedLstmGruTcnModel
from src.TransformerModel import TransformerModel
from src.GNN import GNNModel
from src.AutoencoderAnomaly import AutoencoderAnomaly
from src.Markov import Markov
from src.MarkovBayesian import MarkovBayesian
from src.MarkovBayesianEnhanched import MarkovBayesianEnhanced
from src.PoissonMonteCarlo import PoissonMonteCarlo
from src.PoissonMarkov import PoissonMarkov
from src.LaplaceMonteCarlo import LaplaceMonteCarlo
from src.HybridStatisticalModel import HybridStatisticalModel
from src.XGBoost import XGBoostKenoPredictor
from src.Command import Command
from src.Helpers import Helpers
from src.DataFetcher import DataFetcher, tuner_fetch
from src.HyperoptRunner import (fail_stale_running_trials, fail_waiting_trials, design_points, design_signature,
                                stored_trials_fit)
from src.TuningGate import challenge, make_defaults
from src.TuningScore import attrs_for_trial
from src import TuningResult as tres
from src import DeepLearningTuning as dlt
from src import BacktestBook as backtestBook
from src import SearchRanges as sranges
from src import StudyArchive as sarchive
from src import DeepLearningDecode as dlDecode
from src import PlantedControl as planted



def cap_gpu_memory():
    """
    The GPU worker's cap (10 Nov 2026): with SP_GPU_MEMORY_MB set (the worker sets it), TensorFlow gets one logical
    GPU of that many MB, so the shared card keeps the rest for the other services on the machine. Runs at import, in
    the parent and in every spawned training child, before TensorFlow touches the GPU. Unset: no change (production).
    """
    mb = os.environ.get("SP_GPU_MEMORY_MB")
    if not mb:
        return
    import tensorflow as tf
    try:
        for gpu in tf.config.list_physical_devices("GPU"):
            tf.config.set_logical_device_configuration(gpu, [tf.config.LogicalDeviceConfiguration(memory_limit=int(mb))])
    except RuntimeError as e:   # the GPU was initialised already: the cap cannot be set any more
        print(f"GPU memory cap of {mb} MB not set: {e}")


cap_gpu_memory()

tcn = TCNModel()
lstm = LSTMModel()
unifiedLstmTcn = UnifiedLstmTcnModel()
unifiedLstmGruTcn = UnifiedLstmGruTcnModel()
transformer = TransformerModel()
gnn = GNNModel()
autoencoderAnomaly = AutoencoderAnomaly()
markov = Markov()
markovBayesian = MarkovBayesian()
markovBayesianEnhanced = MarkovBayesianEnhanced()
poissonMonteCarlo = PoissonMonteCarlo()
laplaceMonteCarlo = LaplaceMonteCarlo()
hybridStatisticalModel = HybridStatisticalModel()
poissonMarkov = PoissonMarkov()
xgboostPredictor = XGBoostKenoPredictor()
command = Command()
helpers = Helpers()
dataFetcher = DataFetcher()

LOCK_FILE = os.path.join(os.getcwd(), "process.lock")

# Module level (not just in the __main__ block): runPredictInChild's spawned
# children re-import this file as __mp_main__, which skips __main__ - but
# predict()/deepLearningMethod() read this global, so without it every trial
# dies in the child with NameError before any training happens.
path = os.getcwd()

# Prefix used for each new model's Optuna param names / bestParams_<game>.json
# keys - Predictor.py's runUnifiedDeepLearningModels() reads these same
# prefixed keys. Without a prefix, two independent per-model_type Optuna
# studies writing e.g. a bare "batchSize" would silently clobber each other
# (and LSTM's own already-tuned bare "batchSize") in bestParams_<game>.json -
# same reasoning as HyperoptBoost.suggest_boosting_params' per-model prefixes
# (BOOSTING_PARAM_SUFFIXES in src/BoostingBase.py).
MODEL_PARAM_PREFIX = {
    "tcn_model": "tcn",
    "unified_lstm_tcn_model": "unifiedLstmTcn",
    "unified_lstm_gru_tcn_model": "unifiedLstmGruTcn",
    "transformer_model": "transformer",
    "gnn_model": "gnn",
    "autoencoder_model": "autoencoder",
}

MODEL_DISPLAY_NAMES = {
    "lstm_model": "LSTM Base Model",
    "tcn_model": "TCN Base Model",
    "unified_lstm_tcn_model": "UnifiedLstmTcn Model",
    "unified_lstm_gru_tcn_model": "UnifiedLstmGruTcn Model",
    "transformer_model": "Transformer Model",
    "gnn_model": "GNN Model",
    "autoencoder_model": "Autoencoder Model",
}

# Trailing special/bonus column(s): Euromillions (2 star columns),
# EuroDreams (1 dream number), VikingLotto (1 super viking), Joker+ (1
# zodiac sign, stored as its 0..11 code - see Helpers.encode_zodiac) get
# modeled via a second output head (see LSTM.py/TCN.py/UnifiedLstmTcn.py/
# UnifiedLstmGruTcn.py create_model) instead of being lumped into the
# main numbers' output. Lotto's bonus number isn't modeled at all - it's
# simply dropped via skip_last_columns. Module level (was in __main__)
# because process_single_history_entry needs it to
# score matches per pool, and spawned children re-import this file as
# __mp_main__, which skips __main__. Mirrors Predictor.py / Helpers.
SPECIAL_COLUMN_COUNTS = {"euromillions": 2, "eurodreams": 1, "vikinglotto": 1, "jokerplus": 1}


def matchingSplitArgs(name, realResult):
    """
    (specialColumnCount, realMainCount) for find_best_matching_prediction, so
    matches are scored per pool (mains against mains, specials against
    specials) instead of one pooled set intersection - mirrors Predictor.py's
    helper of the same name. Lotto follows the real
    game's tiers: 6 played numbers score against the 6 drawn mains, and the
    7th (bonus) value only supplements a partial match - "5 (1)" is a high
    tier, "6 (0)" the jackpot - so lotto passes realMainCount=6 and
    find_best_matching_prediction matches the trailing bonus against the
    ticket itself into the special count ("vikinglotto" contains "lotto" but
    its viking is a dedicated special column, hence the exclusion).
    Keno/pick3 fall through with (0, None) - no split needed. Joker+ gets
    (1, None): its 7th value is the zodiac code; callers also pass game=name
    to find_best_matching_prediction so its rows are scored by the
    leading/trailing digit runs the game pays on instead of set hits.
    """
    specialColumnCount = next(
        (count for game, count in SPECIAL_COLUMN_COUNTS.items() if game in name), 0)
    realMainCount = None
    if "lotto" in name and "vikinglotto" not in name:
        realMainCount = len(realResult) - 1
    return specialColumnCount, realMainCount


def configure_lstm(model, modelParams):
    model.setBatchSize(modelParams["batchSize"])
    model.setEpochs(modelParams["epochs"])
    model.setNumberOfLSTMLayers(modelParams["num_lstm_layers"])
    model.setNumberOfLstmUnits(modelParams["lstm_units"])
    model.setNumberOfBidrectionalLayers(modelParams["num_bidirectional_layers"])
    # bidirectional_lstm_units, l2Regularization and optimizer_type are not set (2026-12-22): src/LSTM.py reads none
    # of them, and the search space lists each with one value only (suggest_lstm_params)
    model.setDropout(modelParams["dropout"])
    model.setEarlyStopPatience(modelParams["earlyStopPatience"])
    model.setReduceLearningRatePAience(modelParams["reduceLearningRatePatience"])
    model.setReducedLearningRateFactor(modelParams["reduceLearningRateFactor"])
    model.setUseFinalLSTMLayer(modelParams["useFinalLSTMLayer"])
    model.setOutpuActivation(modelParams["outputActivation"])
    model.setLearningRate(modelParams["learningRate"])
    model.setWindowSize(modelParams["windowSize"])
    model.setPredictionWindowSize(modelParams["windowSize"])
    model.setLabelSmoothing(modelParams["labelSmoothing"])


def configure_tcn(model, modelParams):
    model.setBatchSize(modelParams["batchSize"])
    model.setEpochs(modelParams["epochs"])
    model.setTcnUnits(modelParams["tcnUnits"])
    model.setNumTcnLayers(modelParams["numTcnLayers"])
    model.setDropout(modelParams["dropout"])
    model.setL2Regularization(modelParams["l2Regularization"])
    model.setEarlyStopPatience(modelParams["earlyStopPatience"])
    model.setReduceLearningRatePatience(modelParams["reduceLearningRatePatience"])
    model.setReducedLearningRateFactor(modelParams["reduceLearningRateFactor"])
    model.setLearningRate(modelParams["learningRate"])
    model.setWindowSize(modelParams["windowSize"])
    model.setPredictionWindowSize(modelParams["windowSize"])
    model.setLabelSmoothing(modelParams["labelSmoothing"])
    model.setNumHeads(modelParams["numHeads"])
    model.setKeyDim(modelParams["keyDim"])


def configure_unified_lstm_tcn(model, modelParams):
    model.setBatchSize(modelParams["batchSize"])
    model.setEpochs(modelParams["epochs"])
    model.setLstmUnits(modelParams["lstmUnits"])
    model.setTcnUnits(modelParams["tcnUnits"])
    model.setNumTcnLayers(modelParams["numTcnLayers"])
    model.setDropout(modelParams["dropout"])
    model.setL2Regularization(modelParams["l2Regularization"])
    model.setEarlyStopPatience(modelParams["earlyStopPatience"])
    model.setReduceLearningRatePatience(modelParams["reduceLearningRatePatience"])
    model.setReducedLearningRateFactor(modelParams["reduceLearningRateFactor"])
    model.setLearningRate(modelParams["learningRate"])
    model.setWindowSize(modelParams["windowSize"])
    model.setPredictionWindowSize(modelParams["windowSize"])
    model.setLabelSmoothing(modelParams["labelSmoothing"])
    model.setNumHeads(modelParams["numHeads"])
    model.setKeyDim(modelParams["keyDim"])


def configure_unified_lstm_gru_tcn(model, modelParams):
    configure_unified_lstm_tcn(model, modelParams)
    model.setGruUnits(modelParams["gruUnits"])


def configure_transformer(model, modelParams):
    model.setBatchSize(modelParams["batchSize"])
    model.setEpochs(modelParams["epochs"])
    model.setDModel(modelParams["dModel"])
    model.setNumLayers(modelParams["numLayers"])
    model.setNumHeads(modelParams["numHeads"])
    model.setKeyDim(modelParams["keyDim"])
    model.setFfnFactor(modelParams["ffnFactor"])
    model.setDropout(modelParams["dropout"])
    model.setL2Regularization(modelParams["l2Regularization"])
    model.setEarlyStopPatience(modelParams["earlyStopPatience"])
    model.setReduceLearningRatePatience(modelParams["reduceLearningRatePatience"])
    model.setReducedLearningRateFactor(modelParams["reduceLearningRateFactor"])
    model.setLearningRate(modelParams["learningRate"])
    model.setWindowSize(modelParams["windowSize"])
    model.setPredictionWindowSize(modelParams["windowSize"])
    model.setLabelSmoothing(modelParams["labelSmoothing"])


def configure_gnn(model, modelParams):
    # No setNumHeads/setKeyDim here - GNNModel has no attention block, its
    # architecture knobs are the GCN stack + co-occurrence graph decay.
    model.setBatchSize(modelParams["batchSize"])
    model.setEpochs(modelParams["epochs"])
    model.setGcnUnits(modelParams["gcnUnits"])
    model.setNumGcnLayers(modelParams["numGcnLayers"])
    model.setEmbeddingDim(modelParams["embeddingDim"])
    model.setDecay(modelParams["decay"])
    model.setDropout(modelParams["dropout"])
    model.setL2Regularization(modelParams["l2Regularization"])
    model.setEarlyStopPatience(modelParams["earlyStopPatience"])
    model.setReduceLearningRatePatience(modelParams["reduceLearningRatePatience"])
    model.setReducedLearningRateFactor(modelParams["reduceLearningRateFactor"])
    model.setLearningRate(modelParams["learningRate"])
    model.setWindowSize(modelParams["windowSize"])
    model.setPredictionWindowSize(modelParams["windowSize"])
    model.setLabelSmoothing(modelParams["labelSmoothing"])


def configure_autoencoder(model, modelParams):
    # No setNumHeads/setKeyDim here either - the autoencoder is a pure
    # Conv1D encoder / Dense decoder around the latent bottleneck.
    model.setBatchSize(modelParams["batchSize"])
    model.setEpochs(modelParams["epochs"])
    model.setLatentDim(modelParams["latentDim"])
    model.setEncoderUnits(modelParams["encoderUnits"])
    model.setNumEncoderLayers(modelParams["numEncoderLayers"])
    model.setDropout(modelParams["dropout"])
    model.setL2Regularization(modelParams["l2Regularization"])
    model.setEarlyStopPatience(modelParams["earlyStopPatience"])
    model.setReduceLearningRatePatience(modelParams["reduceLearningRatePatience"])
    model.setReducedLearningRateFactor(modelParams["reduceLearningRateFactor"])
    model.setLearningRate(modelParams["learningRate"])
    model.setWindowSize(modelParams["windowSize"])
    model.setPredictionWindowSize(modelParams["windowSize"])
    model.setLabelSmoothing(modelParams["labelSmoothing"])


# Maps model_type -> (module-level instance, its own configure(model,
# modelParams) function). Replaces the old `modelToUse = tcn if "lstm_model"
# not in model_type else lstm` + a single hardcoded LSTM-shaped setter block
# that would crash immediately on any non-LSTM model_type (TCNModel has no
# setNumberOfLSTMLayers etc.) - every dataset entry happened to be
# "lstm_model" so this never actually fired, but adding new model types
# safely needs each one calling only the setters it actually has.
MODEL_REGISTRY = {
    "lstm_model": {"instance": lstm, "configure": configure_lstm},
    "tcn_model": {"instance": tcn, "configure": configure_tcn},
    "unified_lstm_tcn_model": {"instance": unifiedLstmTcn, "configure": configure_unified_lstm_tcn},
    "unified_lstm_gru_tcn_model": {"instance": unifiedLstmGruTcn, "configure": configure_unified_lstm_gru_tcn},
    "transformer_model": {"instance": transformer, "configure": configure_transformer},
    "gnn_model": {"instance": gnn, "configure": configure_gnn},
    "autoencoder_model": {"instance": autoencoderAnomaly, "configure": configure_autoencoder},
}


# --- The search space (the default search of 2026-12-22; src/DeepLearningTuning.py holds the numbers and why) ---
# Each row searches the training knobs every row has (suggest_shared_params) and ONE size knob, on three values; its
# other size knobs are fixed (FIXED_SIZES) at values the planted control (src/PlantedControl.py) passes with on the
# pick3 shape. A fixed knob is still a suggest call - a one-value range or a one-value list - so its key is written
# with the study's result and the gate scores the served value of it, never a code default the predictor does not
# serve. FIXED_PARAMS lists them under their bestParams names for the one-time reset tool (src/ResetServedParams.py).
SIZE_KNOB = {
    "lstm_model": "lstm_units", "tcn_model": "tcnUnits", "unified_lstm_tcn_model": "lstmUnits",
    "unified_lstm_gru_tcn_model": "lstmUnits", "transformer_model": "dModel", "gnn_model": "gcnUnits",
    "autoencoder_model": "encoderUnits",
}
SIZE_CHOICES = {
    "lstm_units": [16, 32, 64], "tcnUnits": [16, 32, 64], "lstmUnits": [16, 32, 64], "dModel": [32, 64, 128],
    "gcnUnits": [16, 32, 64], "encoderUnits": [16, 32, 64],
}
FIXED_SIZES = {
    "tcn_model": {"numTcnLayers": 2, "numHeads": 2, "keyDim": 16},
    "unified_lstm_tcn_model": {"tcnUnits": 32, "numTcnLayers": 2, "numHeads": 2, "keyDim": 16},
    "unified_lstm_gru_tcn_model": {"tcnUnits": 32, "gruUnits": 32, "numTcnLayers": 2, "numHeads": 2, "keyDim": 16},
    "transformer_model": {"numLayers": 2, "numHeads": 4, "keyDim": 32, "ffnFactor": 4},
    # one graph layer (2026-12-23): with two the planted control read the GNN as blind at every setting tried - the
    # near-uniform co-occurrence graph of a dense game averages the numbers' embeddings into one vector. No longer so
    # since 25 Dec 2026 (src/GNN.py keeps each number's own path); one stays, as more gained nothing on pick3
    "gnn_model": {"numGcnLayers": 1, "embeddingDim": 16},
    "autoencoder_model": {"latentDim": 16, "numEncoderLayers": 2},
}
# knobs suggested as a whole number (a one-value range); the other fixed sizes are one-value lists, as they were lists
_INT_SIZES = ("numTcnLayers", "numLayers", "numGcnLayers", "numEncoderLayers")


def _fixed_params():
    """{bestParams key: value} of the settings this change fixes, for src/ResetServedParams.py (2026-12-22)."""
    out = {"reduceLearningRateFactor": dlt.REDUCE_FACTOR, "labelSmoothing": dlt.predictor_defaults(None, {})["labelSmoothing"]}
    for model_type, prefix in MODEL_PARAM_PREFIX.items():
        out[f"{prefix}_reduceLearningRateFactor"] = dlt.REDUCE_FACTOR
        for name, value in FIXED_SIZES.get(model_type, {}).items():
            out[f"{prefix}_{name}"] = value
    return out


FIXED_PARAMS = _fixed_params()


def suggest_shared_params(trial, key, game, aim, smoothing, window=dlt.WINDOW, lstm=False):
    """
    The knobs every row has, searched the same way on every row. key(name) gives the bestParams name ("<prefix>_<name>",
    bare for the LSTM rows). smoothing: the row's own label smoothing, fixed under the skill aim (a one-value range)
    and searched under the variety aim; None for a row that pins it itself (the Autoencoder). The LSTM rows read no
    L2 penalty (src/LSTM.py builds no regulariser), so they are not given one to search.
    """
    params = {
        "batchSize": trial.suggest_categorical(key("batchSize"), dlt.batch_sizes(game, lstm)),
        "epochs": trial.suggest_categorical(key("epochs"), [1000]),
        "dropout": trial.suggest_float(key("dropout"), 0.1, 0.5, step=0.2),
        "learningRate": trial.suggest_float(key("learningRate"), *dlt.LEARNING_RATE, log=True),
        "earlyStopPatience": trial.suggest_int(key("earlyStopPatience"), 10, 40, step=10),
        "reduceLearningRatePatience": trial.suggest_int(key("reduceLearningRatePatience"), 5, 20, step=5),
        "reduceLearningRateFactor": trial.suggest_float(key("reduceLearningRateFactor"), dlt.REDUCE_FACTOR, dlt.REDUCE_FACTOR),
        "windowSize": trial.suggest_int(key("windowSize"), window[0], window[1], step=window[2]),
        "yearsOfHistory": trial.suggest_categorical(key("yearsOfHistory"), [10]),
    }
    if not lstm:
        params["l2Regularization"] = trial.suggest_float(key("l2Regularization"), *dlt.L2, log=True)
    if smoothing is not None:
        params["labelSmoothing"] = (trial.suggest_float(key("labelSmoothing"), 0.01, 0.1, step=0.01) if aim == "variety"
                                    else trial.suggest_float(key("labelSmoothing"), smoothing, smoothing))
    return params


def suggest_size_params(trial, key, model_type):
    """The row's one searched size (SIZE_KNOB on SIZE_CHOICES) and its fixed sizes (FIXED_SIZES)."""
    knob = SIZE_KNOB[model_type]
    params = {knob: trial.suggest_categorical(key(knob), SIZE_CHOICES[knob])}
    for name, value in FIXED_SIZES.get(model_type, {}).items():
        params[name] = (trial.suggest_int(key(name), value, value) if name in _INT_SIZES
                        else trial.suggest_categorical(key(name), [value]))
    return params


def suggest_prefixed_params(trial, model_type, game=None, aim=None):
    """
    The search space of a row with prefixed keys (every row but the LSTM): every suggest name is prefixed (see
    MODEL_PARAM_PREFIX) so each model type's tuned values land under their own bestParams_<game>.json keys - the keys
    Predictor.py's runUnifiedDeepLearningModels reads - instead of clobbering the LSTM's or each other's.
    """
    prefix = MODEL_PARAM_PREFIX[model_type]
    key = lambda name: f"{prefix}_{name}"
    defaults = dlt.predictor_defaults(prefix, {})
    autoencoder = model_type == "autoencoder_model"
    # The Transformer searches longer windows than the other rows: self-attention can weight any draw in the window
    # equally easily, so long-range context is its whole point (TransformerModel.py's class comment). The TCN
    # searches shorter ones (2026-12-23): its network until 26 Dec 2026 was blind to a dependency on the newest draw at
    # window 12 (src/DeepLearningTuning.WINDOW_TCN).
    window = dlt.window_for(prefix)
    params = suggest_shared_params(trial, key, game, aim, None if autoencoder else defaults[key("labelSmoothing")], window)
    params.update(suggest_size_params(trial, key, model_type))
    if model_type == "gnn_model":
        # Recency weight of the co-occurrence adjacency (a pair seen `age` draws ago contributes decay^age): 0.99
        # keeps roughly the last ~70 draws relevant (half-life), 0.9999 makes the graph near-static over years of
        # history - the interesting regimes live between those. Not part of the 2026-12-22 review: searched as before.
        params["decay"] = trial.suggest_float(key("decay"), 0.99, 0.9999)
    if autoencoder:
        # Pinned to 0.0, NOT searched: the autoencoder's reconstruction NLL doubles as the anomaly signal (see
        # AutoencoderAnomaly.py's computeAnomalyScores) and label smoothing puts a floor under every class
        # probability, which would bias that NLL floor and mask predictability spikes. Kept as a suggest so the key
        # still lands in bestParams_<game>.json for Predictor.py to read.
        params["labelSmoothing"] = trial.suggest_categorical(key("labelSmoothing"), [0.0])
    return params


# The one value each of the three settings the LSTM rows never read is listed with (suggest_lstm_params): what the
# network does anyway (Adam, no L2 penalty to speak of, the layer sized by lstm_units)
UNREAD_LSTM = {"optimizer_type": "adam", "l2Regularization": 0.0001, "bidirectional_lstm_units": 16}


def suggest_lstm_params(trial, game=None, aim=None):
    """
    The LSTM's search space. Unprefixed - matches Predictor.py's existing LSTM setter block, which reads these same
    bare keys. Don't add a prefix here, it would break that.

    optimizer_type, l2Regularization and bidirectional_lstm_units are not searched since 2026-12-22 (audit finding
    dl-core-and-fixes-5): src/LSTM.py always builds one Bidirectional(LSTM(lstm_units)) trained with Adam and no
    regulariser, so the three were searched (4 x 5 x 100 values) without any of them changing the network. They are
    one-value lists now (2026-12-23), like num_lstm_layers, num_bidirectional_layers, useFinalLSTMLayer,
    outputActivation and useTopPrediction, which the row does not read either: still asked for, so the gate's
    references and a backtest's "Run again" of a run from before (RunBacktest.replay_mismatch compares the settings a
    trial was asked for) keep naming them, and never set on the model (configure_lstm). Admin > Parameters lists
    them as stored but not read.
    """
    key = lambda name: name
    params = suggest_shared_params(trial, key, game, aim, None, lstm=True)
    params.update(suggest_size_params(trial, key, "lstm_model"))
    # labelSmoothing is fixed under both aims: the row this study trains (LSTM Base) has no smoothing in its loss, so
    # the knob cannot move its score; the value written is what LSTM Smoothed serves, and that is its code default.
    smoothing = dlt.predictor_defaults(None, {})["labelSmoothing"]
    params.update({
        "labelSmoothing": trial.suggest_float("labelSmoothing", smoothing, smoothing),
        "num_lstm_layers": trial.suggest_categorical("num_lstm_layers", [1]),
        "num_bidirectional_layers": trial.suggest_categorical("num_bidirectional_layers", [1]),
        "bidirectional_lstm_units": trial.suggest_categorical("bidirectional_lstm_units", [UNREAD_LSTM["bidirectional_lstm_units"]]),
        "l2Regularization": trial.suggest_categorical("l2Regularization", [UNREAD_LSTM["l2Regularization"]]),
        "optimizer_type": trial.suggest_categorical("optimizer_type", [UNREAD_LSTM["optimizer_type"]]),
        "useFinalLSTMLayer": trial.suggest_categorical("useFinalLSTMLayer", [False]),
        "outputActivation": trial.suggest_categorical("outputActivation", ["softmax"]),  # keep fixed unless needed
        "useTopPrediction": trial.suggest_categorical("useTopPrediction", [False]),
    })
    return params


SPACE_GAMES = ("euromillions", "lotto", "eurodreams", "jokerplus", "keno", "pick3", "vikinglotto")


def row_space(model_type, game, aim=None, ranges=None):
    """The knobs a row searches on a game (src/SearchRanges.probe), under the run's own --ranges / --choices if any."""
    aim = aim or dlt.AIM
    return sranges.probe(lambda trial: suggest_model_params(
        sranges.RangedTrial(trial, ranges) if ranges else trial, model_type, game, aim))


def search_spaces():
    """{model type: {game: [knob]}}: each model's search space under the default aim (src/SearchRanges.probe). The
    batch sizes differ by game since 2026-12-22; under the skill aim the label smoothing is one value."""
    return {model_type: {game: row_space(model_type, game) for game in SPACE_GAMES} for model_type in MODEL_DISPLAY_NAMES}


def suggest_model_params(trial, model_type, game=None, aim=None):
    """
    The settings one trial trains `model_type` with (moved out of the objective on 10 Nov 2026, so RunBacktest.py's
    deep-learning backtests ask for exactly the tuner's settings, answered with the served values). game and aim
    (2026-12-22): the batch sizes depend on the game and the label smoothing is searched under the variety aim only;
    a caller that names neither (a backtest, whose trial answers with the served values whatever the range) gets the
    skill aim's space.
    """
    if model_type == "lstm_model":
        return suggest_lstm_params(trial, game, aim)
    return suggest_prefixed_params(trial, model_type, game, aim)


def design_for(model_type, game, count, aim=None, ranges=None):
    """
    (points, distributions) of the row's fixed design on a game (src/HyperoptRunner.design_points): `count` points
    over what the row's search asks a trial for - under the run's own --ranges / --choices if any - the same on every
    call. The design is named by the row's study without a tag, so a run with changed ranges moves the points inside
    the new ranges rather than drawing other ones.
    """
    aim = aim or dlt.AIM
    return design_points(lambda trial: suggest_model_params(sranges.RangedTrial(trial, ranges) if ranges else trial,
                                                            model_type, game, aim),
                         count, key=dlt.study_name(game, model_type, aim), with_distributions=True)


def enqueue_design(study, points, key, known=()):
    """
    Queues the design's points as the study's next trials (Optuna hands a waiting trial out before it samples one),
    each marked with its place in the design (the user attribute src/HyperoptRunner.enqueue_design writes). Points a
    stopped run left waiting are cleared first, and a point this run already finished (complete or pruned; `known`
    are the trial numbers from before the run) is not queued again - so the same command after a stop runs only the
    points it still lacks. Returns how many were queued.
    """
    signature = design_signature(points)
    done = set()
    for t in study.get_trials(deepcopy=False):
        mark = t.user_attrs.get("design") or {}
        if t.number not in set(known or ()) and t.state.name in ("COMPLETE", "PRUNED") and mark.get("signature") == signature:
            done.add(mark.get("point"))
    fail_waiting_trials(study)
    queued = 0
    for index, point in enumerate(points):
        if index in done:
            continue
        study.enqueue_trial(dict(point), user_attrs={"design": {"key": key, "point": index, "of": len(points), "signature": signature}})
        queued += 1
    return queued


def is_running():
    """
    Checks if another instance is running based on the lock file.

    The PID written into the lock is verified to still be alive: a lock whose
    owner is gone is stale - left behind by a crashed or killed run (a hung
    2026-08-17 run held the lock for two days and silently blocked every cron
    start after it). A stale lock is removed and treated as not running.
    """
    if not os.path.exists(LOCK_FILE):
        return False
    try:
        with open(LOCK_FILE, "r") as f:
            pid = int(f.read().strip())
        os.kill(pid, 0)  # signal 0 = existence check only, nothing is sent
        return True
    except (ValueError, ProcessLookupError):
        print("Removing stale lock file (owner process no longer exists)")
        remove_lock()
        return False
    except PermissionError:
        # Process exists but belongs to another user - definitely running.
        return True

def create_lock():
    """Creates the lock file."""
    try:
        with open(LOCK_FILE, "x") as f:  # "x" mode creates the file, failing if it exists
            f.write(str(os.getpid()))  # Write the PID to the lock file (optional, but helpful for debugging)
        return True
    except FileExistsError:
        return False

def remove_lock():
    """Removes the lock file."""
    try:
        os.remove(LOCK_FILE)
    except FileNotFoundError:
        pass  # It's okay if the lock file doesn't exist


def tuned_keno_subset_sizes(name):
    """
    The hyperopt-tuned use_5..use_10 subset choice for this game, matching
    Predictor.getKenoSubsetSizes - so the profit signal this script optimises
    against is measured on the subset sizes that will actually be played,
    instead of the hardcoded all-six range it used before.

    Falls back to all six sizes when the game has no tuned flags yet (a game
    whose statistical hyperopt hasn't run): returning nothing there would leave
    the DL profit signal permanently zero, which is worse than measuring on
    sizes that may later be disabled.
    """
    bestParams = {}
    bestParamsPath = os.path.join(os.getcwd(), f"bestParams_{name}.json")
    if os.path.exists(bestParamsPath):
        try:
            with open(bestParamsPath, "r") as infile:
                bestParams = json.load(infile)
        except Exception as e:
            print(f"Failed to read {bestParamsPath}, using all Keno subset sizes: ", e)

    if not any(f"use_{size}" in bestParams for size in (5, 6, 7, 8, 9, 10)):
        return list(range(5, 11))

    return [size for size in (5, 6, 7, 8, 9, 10) if bestParams.get(f"use_{size}")]


def print_intro():
    # Generate ASCII art with the text "LSTM"
    ascii_art = text2art("Predictor Hyperopt")
    # Print the introduction and ASCII art
    print("============================================================")
    print("Predictor Hyperopt")
    print("Licence : MIT License")
    print(ascii_art)
    print("Find best parameters for Predictor")

def process_single_history_entry(args):
    (historyIndex, historyEntry, historyData, name, model_type, dataPath, modelPath,
        skipLastColumns, years_back, previousJsonFilePath, path, modelParams, specialColumnCount, trainSeconds) = args

    modelToUse = MODEL_REGISTRY[model_type]["instance"]
    historyDate, historyResult = historyEntry
    jsonFileName = f"{historyDate.year}-{historyDate.month}-{historyDate.day}.json"
    jsonFilePath = os.path.join(path, "data", "hyperOptCache", name, jsonFileName)

    current_json_object = {
        "currentPredictionRaw": [],
        "currentPrediction": [],
        "realResult": historyResult,
        "newPrediction": [],
        "newPredictionRaw": [],
        "matchingNumbers": {},
        "labels": [],
        "numberFrequency": helpers.count_number_frequencies(dataPath)
    }

    if previousJsonFilePath and os.path.exists(previousJsonFilePath):
        with open(previousJsonFilePath, 'r') as openfile:
            previous_json_object = json.load(openfile)
        current_json_object["currentPredictionRaw"] = previous_json_object["newPredictionRaw"]
        current_json_object["currentPrediction"] = previous_json_object["newPrediction"]

    matchSpecialCount, matchRealMainCount = matchingSplitArgs(name, current_json_object["realResult"])
    best_matching_prediction = helpers.find_best_matching_prediction(
        current_json_object["realResult"], current_json_object["currentPrediction"],
        specialColumnCount=matchSpecialCount, realMainCount=matchRealMainCount, game=name)
    current_json_object["matchingNumbers"] = best_matching_prediction

    listOfDecodedPredictions = []
    unique_labels = []


    # Every rebuilt day builds a fresh Keras model; without clearing the
    # session first, the abandoned graphs of all previous days (and trials)
    # stay resident and RSS ratchets up until the 16GB memory cgroup
    # OOM-kills the whole study (observed 2026-08-28 at 16.0GB anon-rss,
    # trial 10 of a transformer study - the same disease Predictor.py's
    # runDeepLearningStepInChild exists for). Safe here: models warm-start
    # from the fingerprinted weights on disk, not from live objects.
    import tensorflow as tf
    tf.keras.backend.clear_session()
    gc.collect()

    modelToUse.setDataPath(dataPath)
    modelToUse.setModelPath(modelPath)
    modelToUse.setLoadModelWeights(True)
    MODEL_REGISTRY[model_type]["configure"](modelToUse, modelParams)
    # The validation share (src/ValidationSplit.py, 15 Dec 2026): a tuner trial names none and holds 20% back, as it
    # always did - its score is read on the validation windows. A backtest passes the row's own (RunBacktest.py).
    if hasattr(modelToUse, "setValidationShare"):
        modelToUse.setValidationShare(modelParams.get("validationShare", 0.2))
    # Production's budget per training run (6 Nov 2026, src/DeepLearningTuning.py E): the daily predictor trains
    # every DL row for --dl-model-seconds; None/0 trains unlimited, as before
    if hasattr(modelToUse, "setTrainSeconds"):
        modelToUse.setTrainSeconds(trainSeconds or None)

    # The day's tuner value is this run's learning check (src/LearningCheck.py excessLoss, 7 Nov 2026); never the
    # previous day's when this one has none
    modelToUse.last_learning_check = None

    # Perform training. The entry's own draw stays hidden: its ticket is the forecast of that draw, and the loss,
    # the learning check and the tickets' total (src/BacktestBook.py) are all read against it. Deliberately not
    # src/RebuildWindow.skip_rows, which is for a day file's ticket for the NEXT draw. The validation windows are the
    # row's own, the ones it is served on (2026-12-28, src/ValidationSplit.py: one rule for every row).
    latest_raw_predictions, unique_labels = modelToUse.run(
        name, skipLastColumns, skipRows=len(historyData)-historyIndex, years_back=years_back,
        specialColumnCount=specialColumnCount)

    # Set by run() on every model in MODEL_REGISTRY: the best val_loss across epochs (on the record only - it
    # carries the label smoothing and the L2 penalty, both tuned knobs) and the learning check, whose
    # smoothing-free excess loss over the training frequencies is the score (src/DeepLearningTuning.day_score).
    val_loss = getattr(modelToUse, "last_val_loss", float("inf"))
    check = getattr(modelToUse, "last_learning_check", None)

    predictedSequence = latest_raw_predictions.tolist()
    # TCN/Transformer/GNN/Autoencoder return unique_labels as the raw numpy
    # array from load_data (only LSTM/Unified* convert to a plain list
    # themselves) and json.dump below can't serialize ndarray - every such
    # trial would fail before scoring. Convert WITHOUT sorting: load_data's
    # ordering is the one-hot encoder's category order, i.e. the class-index
    # -> label decode mapping deepLearningMethod indexes into.
    if isinstance(unique_labels, np.ndarray):
        unique_labels = unique_labels.tolist()
    current_json_object["newPredictionRaw"] = predictedSequence
    listOfDecodedPredictions = deepLearningMethod(
        listOfDecodedPredictions, predictedSequence, unique_labels, 1, name, historyResult, jsonFilePath, modelParams,
        modelDisplayName=MODEL_DISPLAY_NAMES.get(model_type, "LSTM Base Model"))


    with open(jsonFilePath, "w+") as outfile:
        json.dump(current_json_object, outfile)


    current_json_object["newPrediction"] = listOfDecodedPredictions
    current_json_object["labels"] = unique_labels

    with open(jsonFilePath, "w+") as outfile:
        json.dump(current_json_object, outfile)

    return jsonFilePath, val_loss, check



# --- The planted positive control of a study's result (2026-12-22, src/PlantedControl.py) ---
# The decision (audit findings dl-core-and-fixes-1 and -2): a tuner that minimises the validation loss on a draw
# without signal picks the most regularised settings, and those can be blind - pick3's UnifiedLstmTcn at its tuned
# settings could not learn a planted dependency of 0.63 nats per position. So every study's result is trained on
# planted histories before it is recorded: the settings the gate would write, or - when the gate keeps what is
# served - this run's best trial (what "Apply this run's best" would write). The gate's record carries the verdict
# ("planted_control": passed / blind, the weakest strength seen, the settings it ran at - of the gate's write; a
# best trial the gate did not write is "planted_challenger", see planted_fields); nothing is blocked on it.
# Cost: the ladder is 3 seeds x 2 warm-started days per strength, each run capped at 60 epochs and the run's
# --train-seconds - at most 6 trainings when the strongest plant fails, 18 when all three strengths pass (on this
# server's CPU, 22 Dec 2026: about 6 minutes a strength for UnifiedLstmTcn with the three seeds side by side).
PLANTED_MODE = "ladder"
# runs side by side on the CPU (one per seed); on a GPU the runs go one after the other
PLANTED_JOBS = 3


def planted_target(outcome, challenger_params):
    """(params, of) the control trains: the gate's write when there is one ("gate"), else this run's best trial
    ("challenger"), else (None, None) - a study without a scored trial has nothing to check."""
    if outcome.get("params"):
        return dict(outcome["params"]), "gate"
    if challenger_params:
        return dict(challenger_params), "challenger"
    return None, None


def planted_control_of(model_type, game, served, target, of, mode, train_seconds=None, log=print, run=None):
    """
    The control's record for the gate's record (src/PlantedControl.brief, with "of" and "game"), or None when it is
    off or there is nothing to check. A row that is another network on the set games is checked there on the game's own
    shape (2026-12-28, src/PlantedControl.shape_for; none was run for it until then). `served` is the game's bestParams and `target` the values laid over it: the
    control trains the row as it would be served with them. A run with a smaller --train-seconds than production's gives
    the control production's (2026-12-23): under a few seconds every row reads blind, whatever its settings. It never
    raises: a control that could not be run is a record that says so ("status": "error"), and the study's result
    stands either way.
    """
    if mode == "off" or not target:
        return None
    try:
        merged = dict(served or {})
        merged.update(target)
        params, defaulted = planted.row_params(model_type, merged)
        device = "cpu" if os.environ.get("CUDA_VISIBLE_DEVICES") == "-1" else "gpu"
        record = (run or planted.run_control)(
            model_type, params, shape=planted.shape_for(game, model_type), mode=mode,
            train_seconds=max(int(train_seconds), dlt.TRAIN_SECONDS) if train_seconds else None,
            device=device, jobs=PLANTED_JOBS if device == "cpu" else 1, at_default=defaulted, log=log,
            special=planted.special_shape(game))     # mode full: the plant in the special numbers too (2026-12-29)
        out = planted.brief(record)
    except Exception as e:
        log(f"Planted control of {model_type} on {game} could not be run: {e}")
        out = {"version": planted.VERSION, "model": model_type, "status": "error", "passed": None, "blind": None,
               "weakest": None, "label": None, "error": str(e)[:300]}
    out["of"] = of
    out["game"] = game
    return out


def planted_fields(record, of, previous, served):
    """
    What the gate's record keeps of the controls (2026-12-23). "planted_control" is always of what the row is served
    with once this record is written: the control of the gate's write, or - when the gate keeps what is served - the
    control the row's record already carried, as long as it still describes the served settings
    (src/PlantedControl.is_current; one that does not is dropped, never shown for other settings). The control of
    this run's best trial, which the gate did not write, is kept beside it as "planted_challenger": Apply on the
    Hyperopts page makes it the record's control when that trial is applied by hand.
    """
    out = {}
    if record is not None and of == "gate":
        out["planted_control"] = record
        return out
    carried = previous.get("planted_control") if isinstance(previous, dict) else None
    if isinstance(carried, dict) and carried.get("status") in ("passed", "blind") and planted.is_current(carried, served):
        out["planted_control"] = carried
    if record is not None:
        out["planted_challenger"] = record
    return out


# Wall-clock budget per trial (CLI --trial-timeout; module level so the
# spawned children, which re-import this file, see a value too).
TRIAL_TIMEOUT_SECONDS = 7200
# How often the parent looks for a finished day while the child trains
PROGRESS_POLL_SECONDS = 15
# The run's aim and loss tolerance (src/DeepLearningTuning.AIMS; 14 Nov 2026), set by main() from --aim and
# --loss-tolerance: the parent's running score - what the pruner sees - follows them. "skill" here, so a backtest
# (RunBacktest.py, which runs its draws through runPredictInChild) prints the excess loss as before.
SCORE_AIM = "skill"
LOSS_TOLERANCE = dlt.LOSS_TOLERANCE


def runPredictInChild(trial, progressPath, *args, onDay=None, **kwargs):
    """
    Runs one trial's predict() (the daysToRebuild training loop) in a
    one-shot spawned child process, for the same two hard-learned reasons as
    Predictor.py's runDeepLearningStepInChild:

    - Containment: the memory-cgroup OOM killer SIGKILLs the process when it
      outgrows the container's 16GB. In-process, that kills the WHOLE study
      mid-run (observed 2026-08-28: a pick3 transformer study died at 16GB
      anon-rss in trial 10, ~80 accumulated day-models in). In a child, the
      kill surfaces as BrokenProcessPool, which study.optimize's
      catch=(Exception,) records as one FAILED trial before moving on.
    - Memory hygiene: a fresh child per trial releases every TF allocation
      back to the OS at trial end, so RSS can't ratchet across trials.

    Costs one TF import + CUDA init per trial (~15-30s) - noise next to the
    minutes of training a trial performs.

    While the child trains, the parent reads each finished day's excess loss
    over the counts (7 Nov 2026; the validation loss until then) from progressPath (6 Nov 2026, src/DeepLearningTuning.py C, D): one
    progress line per day, and the running score reported to Optuna, whose
    pruner may stop the trial - the child is then killed and the trial
    recorded as pruned. trial may be a FixedTrial (the gate's references:
    never pruned) or None. onDay(days done), when given, is called at the start
    and after each finished day (the Hyperopts page's progress within a trial,
    11 Nov 2026); it must not raise.
    """
    try:
        os.remove(progressPath)
    except OSError:
        pass
    global CURRENT_EXECUTOR
    executor = ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn"))
    CURRENT_EXECUTOR = executor

    def killChild():
        for child in list(executor._processes.values()):
            child.kill()

    reported = 0
    started = time.time()
    if onDay:
        onDay(0)
    try:
        future = executor.submit(predict, *args, progressPath=progressPath, **kwargs)
        while True:
            result, done = None, False
            try:
                result, done = future.result(timeout=PROGRESS_POLL_SECONDS), True
            except FuturesTimeoutError:
                pass
            losses = dlt.read_progress(progressPath)
            while reported < len(losses):
                value = dlt.running_value(losses[:reported + 1], SCORE_AIM, LOSS_TOLERANCE)
                loss, same = dlt.progress_day(losses[reported])
                print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] day {reported + 1}/{kwargs.get('daysToRebuild')}: "
                      + (f"the same ticket on {'n/a' if same is None else f'{same:.1%}'} of the validation windows, "
                         if SCORE_AIM == "variety" else "")
                      + f"excess loss over the counts {'n/a' if loss is None else f'{loss:+.4f}'}, running score {value:+.4f} "
                      f"({(time.time() - started) / 60:.1f} min)")
                if trial is not None:
                    trial.report(value, reported)
                    if not done and trial.should_prune():
                        killChild()
                        print(f"Pruned after day {reported + 1}: below the median of the earlier trials at this day")
                        raise optuna.TrialPruned()
                reported += 1
                if onDay:
                    onDay(reported)
            if done:
                # a trial that finished between two looks is scored in full, not pruned on its last day
                return result
            if time.time() - started > TRIAL_TIMEOUT_SECONDS:
                # A hung or runaway trial (a healthy-looking study was once killed by
                # hand after hours of silence) must not block the study: kill the
                # child - the pool has exactly this one process - and record the
                # trial as pruned, not as a score.
                killChild()
                print(f"Trial exceeded the {TRIAL_TIMEOUT_SECONDS}s budget - child killed, trial pruned")
                raise optuna.TrialPruned()
    finally:
        CURRENT_EXECUTOR = None
        executor.shutdown(wait=True, cancel_futures=True)


def runTrialInEmptyModelFolder(modelPath, trial, progressPath, *args, **kwargs):
    """
    runPredictInChild with the study's model folder emptied before the trial and after it, however it ends (21 Dec
    2026). The folder used to be cleared only after a trial that returned: a trial pruned by the median pruner or at
    TRIAL_TIMEOUT_SECONDS left its day-k weights there, and the next trial - or a gate reference, which runs through
    the same objective - loaded them on its day 1 whenever the architecture fingerprint matched (learning rate,
    dropout, smoothing, L2 and yearsOfHistory are not in it). Its score then carried the pruned trial's training,
    trained up to about one draw past its own first split, and the order of the trials mattered. Every trial and
    reference now starts from an empty folder.
    """
    clearFolder(modelPath)
    try:
        return runPredictInChild(trial, progressPath, *args, **kwargs)
    finally:
        clearFolder(modelPath)


class ReferenceTrial(optuna.trial.FixedTrial):
    """
    The gate's references (the served parameters, Predictor.py's defaults) run through the objective like a trial.
    A served or default value outside a categorical's choices - LSTMModel's useFinalLSTMLayer True against the
    search space's [False] - makes a FixedTrial raise; here it is used as is, since scoring what is served is the
    point (TuningGate.evaluate_reference does the same for numeric ranges, which only warn).
    """
    def suggest_categorical(self, name, choices):
        if name in self._params and self._params[name] not in choices:
            return self._params[name]
        return super().suggest_categorical(name, choices)


# The training child's pool while a trial runs, for the interrupt handler below
CURRENT_EXECUTOR = None


def onInterrupt(signum, frame):
    """
    Ctrl+C or kill: the training child dies with the run (runPredictInChild's finally would otherwise wait for it),
    the lock goes, and the run's marker stays on disk - the same command resumes (src/DeepLearningTuning.py A).
    """
    if CURRENT_EXECUTOR is not None:
        for child in list(CURRENT_EXECUTOR._processes.values()):
            try:
                child.kill()
            except Exception:
                pass
    remove_lock()
    print("\nInterrupted - the finished trials are in db.sqlite3; run the same command again to resume this run "
          "(--fresh archives and removes the studies' trials and starts over)")
    sys.exit(130)


# --- History (2026-12-22, src/StudyArchive.py): continue the studies, or start them fresh ---
# The decision: the tuner's old --fresh (a new run counter on the same study) and the page's "new, empty study" are one
# switch now, the one every tuner has - a study started fresh has its trials archived and removed before the run. The
# run's marker follows: the stamps its studies are started fresh for are part of its settings, so a fresh start is a
# new run, and the same command after a stop still resumes it.
STORAGE = "sqlite:///db.sqlite3"


def history_stamps(history, root, games, models, aim, tag, name_of):
    """{study key: stamp} for the studies of this run that are started fresh unless they already carry the stamp:
    the run's own --fresh / --history-from, the row's mark of the Hyperopts page (config/hyperoptFresh.json) and the
    search space's own stamp (space_history)."""
    history = history or {}
    stamps = {name_of(game, model): sarchive.latest(history.get(""), history.get(model), dlt.SPACE_STAMP,
                                                    sarchive.mark_for(root, "deeplearning", model, game, aim, tag))
              for game in games for model in models}
    return {key: stamp for key, stamp in stamps.items() if stamp}


def space_history(history):
    """
    The run's fresh start for src/StudyArchive.ensure with the search space's own stamp in it (2026-12-22): a study
    whose trials were made before src/DeepLearningTuning.SPACE_STAMP holds the learning rate and the L2 penalty on
    linear scales and size lists with other choices, which Optuna refuses beside the new ones - so it is archived and
    started fresh once, whatever the run asked for. A study started fresh at or after the stamp continues.
    """
    history = dict(history or {})
    history[""] = sarchive.latest(history.get(""), dlt.SPACE_STAMP)
    return history


def with_history(settings, stamps):
    """The run's settings with its fresh starts: another stamp is another run (src/DeepLearningTuning.open_run)."""
    return dict(settings, historyFrom=dict(stamps)) if stamps else settings


def forget_removed_trials(marker, key, numbers):
    """
    A resumed run whose study was removed since it first opened it (src/StudyArchive.py by hand): the trial numbers
    the marker holds as "before this run" are no longer the study's, and the new trials - numbered from 0 again -
    would be taken for them and never counted. True when the marker's entry was dropped: the study's trials count
    from now.
    """
    known = marker.get("known", {}).get(key)
    if known is None or set(known) <= set(numbers):
        return False
    marker["known"].pop(key, None)
    return True


def clearFolder(folderPath):
    print("Clearing Folder: ", folderPath)
    try:
        for filename in os.listdir(folderPath):
            file_path = os.path.join(folderPath, filename)
        
            if os.path.isfile(file_path):
                os.remove(file_path)  
                #print(f"Deleted file: {filename}")
    except Exception as e:
        pass

def predict(name, model_type ,dataPath, modelPath, file, skipLastColumns=0, maxRows=0, years_back=None, daysToRebuild=31, modelParams={}, specialColumnCount=0,
            trainSeconds=None, progressPath=None):
    """
        Predicts the next sequence of numbers for a given dataset or rebuild the prediction for the last n months

        @param name: The name of the dataset
        @param model_type: The type of model to use
        @param dataPath: The path to the data
        @param modelPath: The path to the model
        @param file: The file to download
        @param skipLastColumns: The number of columns to skip
        @param maxRows: The maximum number of rows to use
        @param years_back: The number of years to go back
        @param daysToRebuild: The number of days to rebuild
        @param ai: To use ai tech to do predictions
        @param trainSeconds: the wall-clock budget of each training run (None = unlimited)
        @param progressPath: where each rebuilt day's excess loss over the counts is written as it is trained, for
            the parent's progress lines and pruning (src/DeepLearningTuning.py C, D)

        Returns (profit, avg_val_loss, dayExcess, dayLosses, verdicts, dayVariety), one entry per rebuilt day in the
        lists: the learning check's excessLoss (None without one), the val_loss (None for a non-finite one) and the
        learning check's verdict (None without one); dayVariety {"sameTickets": the check's sameTicket per day,
        "tickets": each day's newPrediction} (11 Nov 2026: the gate's variety rule, src/DeepLearningTuning.variety),
        with "dates" (the rebuilt draws' dates) and "hitsPairing" (what profit sets against what: each ticket on
        its own draw, src/BacktestBook.PAIRING) since 17 Dec 2026.
    """

    modelToUse = MODEL_REGISTRY[model_type]["instance"]
    modelToUse.setDataPath(dataPath)

    # Get the latest result out of the latest data so we can use it to check the previous prediction
    latestEntry, previousEntry = helpers.getLatestPrediction(dataPath)
    if latestEntry is not None:
        latestDate, latestResult = latestEntry

        folderPath = os.path.join(path, "data", "hyperOptCache", name)

        jsonFileName = f"{latestDate.year}-{latestDate.month}-{latestDate.day}.json"
        #print(jsonFileName, ":", latestResult)
        jsonFilePath = os.path.join(folderPath, jsonFileName)

        # Check if folder exists
        if not os.path.exists(folderPath):
            os.makedirs(folderPath, exist_ok=True)
        else:
            # Clear the hyperOptCache
            clearFolder(folderPath)


        # Compare the latest result with the previous new prediction
        if not os.path.exists(jsonFilePath):

            print(f"Hyperopt -> Recreating {daysToRebuild} days of history")

            # Check if there is not a gap or so
            historyData = helpers.getLatestPrediction(dataPath, dateRange=daysToRebuild)
            print("History data: ", historyData)

            dateOffset = 0 # index of list entry

            print("Date to start from: ", historyData[dateOffset])

            previousJsonFilePath = ""

            # Search for existing history
            for index, historyEntry in enumerate(historyData):
                entryDate = historyEntry[0]
                entryResult = historyEntry[1]
                jsonFileName = f"{entryDate.year}-{entryDate.month}-{entryDate.day}.json"
                #print(jsonFileName, ":", entryResult)
                jsonFilePath = os.path.join(path, "data", "hyperOptCache", name, jsonFileName)
                #print("Does file exist: ", os.path.exists(jsonFilePath))
                if os.path.exists(jsonFilePath):
                    dateOffset = index
                    previousJsonFilePath = jsonFilePath
                    break
            
            # Remove all elements starting from dateOffset index
            #print("Date offset: ", dateOffset)
            historyData = historyData[dateOffset:]  # Keep elements after dateOffset because newer elements comes after the dateOffset index                
            #print("History to rebuild: ", historyData)

            argsList = [
                (historyIndex, historyEntry, historyData, name, model_type, dataPath,
                modelPath, skipLastColumns, years_back, previousJsonFilePath, path, modelParams, specialColumnCount,
                trainSeconds)
                for historyIndex, historyEntry in enumerate(historyData)
            ]


            val_losses = []
            dayLosses = []
            dayExcess = []
            verdicts = []
            sameTickets = []
            dayWindows = []   # each day's validation window count (src/DeepLearningTuning.day_windows, 21 Dec 2026)
            readings = []     # each day's second reading on a set game (dlt.day_reading, 2026-12-28)
            specialReadings = []   # ... and that of the special numbers, on the games that have them (2026-12-29)
            tickets = []
            for args in argsList:
                dayFile, val_loss, check = process_single_history_entry(args)
                if np.isfinite(val_loss):
                    val_losses.append(val_loss)
                dayLosses.append(float(val_loss) if np.isfinite(val_loss) else None)
                dayExcess.append(dlt.day_excess(check))
                verdicts.append(dlt.day_verdict(check))
                # the validation sameTicket only: a check on the training draws (validation share 0, 20 Dec 2026)
                # keeps its in-sample numbers under "training", out of the variety score
                sameTickets.append(check.get("sameTicket") if isinstance(check, dict) else None)
                dayWindows.append(dlt.day_windows(check, modelParams.get("validationShare", 0.2)))
                readings.append(dlt.day_reading(check))
                specialReadings.append(dlt.day_reading(check, "specialReading"))
                try:
                    with open(dayFile) as dayHandle:
                        tickets.append(json.load(dayHandle).get("newPrediction"))
                except Exception:   # the variety record only: a day file that cannot be read counts as no ticket
                    tickets.append(None)
                dlt.write_progress(progressPath, dayExcess, sameTickets)

            print("Finished rebuild of history entries.")

            # The tickets' total, each retrain's ticket against the draw it was made for (17 Dec 2026,
            # src/BacktestBook.py): the retrain of entry i is fitted on the draws before it, so its ticket is
            # its forecast of entry i's draw. In Helpers.calculate_profit's unit - euro on keno (its subsets),
            # pick3 (straight/box/pairs) and Joker+ (runs and sign), main-pool hits on the games without a
            # payout table. Until that day each day file's ticket was linked into the NEXT day's file first
            # (as the pipeline's day files are), which set every ticket against the draw after its own: one
            # draw late, and one ticket fewer than draws. On the record only, never in the score.
            profit = backtestBook.unit_total(name, tickets, [entry[1] for entry in historyData], helpers)

            # avg_val_loss: the mean of the retrains' validation losses. Returned for the record; the score is
            # the excess loss (objective(), src/DeepLearningTuning.day_score).
            avg_val_loss = sum(val_losses) / len(val_losses) if val_losses else float("inf")

            # hitsPairing: the pairing of this very total, said by the code that made it - the parent that stamps
            # the record may have been loaded from an older file (a run that pulls, a deploy during a run)
            # dates: the draws these lists are about, for a caller that read the history itself (RunBacktest).
            return profit, avg_val_loss, dayExcess, dayLosses, verdicts, {"sameTickets": sameTickets, "tickets": tickets, "windows": dayWindows, "readings": readings, "specialReadings": specialReadings,
                                                                          "dates": [str(entry[0])[:10] for entry in historyData],
                                                                          "hitsPairing": backtestBook.PAIRING}
        else:
            print("Prediction already made")
    else:
        print("Did not found entries")


def deepLearningMethod(listOfDecodedPredictions, newPredictionRaw, labels, nOfPredictions, name, historyResult, jsonFilePath, modelParams, modelDisplayName="LSTM Base Model"):

    jsonDirPath = os.path.join(path, "data", "hyperOptCache", name)
    num_classes = len(labels)
    numbersLength = len(historyResult)

    nthPredictions = {
        "name": modelDisplayName,
        "predictions": []
    }
    # The ticket - src/DeepLearningDecode.py, the decode Predictor.deepLearningMethod serves (21 Dec 2026): the
    # per-position argmax, the main block of a set game made distinct and refilled from the row's inclusion ranking
    predicted_digits = dlDecode.decode_ticket(newPredictionRaw, labels, name)

    print("Prediction: ", predicted_digits)
    nthPredictions["predictions"].append(predicted_digits)

    # Keno is the only game with playable sub-selections (5-10 numbers out of
    # the game's range) - without this, the keno profit (which
    # only scores predictions of length 5-10, see
    # Helpers.keno_ticket_profit) never had anything to score for the DL
    # models, so their Keno hyperopt profit signal was always zero. Mirrors
    # the statistical models' score_numbers() + generate_best_subset, using
    # the DL prediction's per-number softmax probability as the score.
    if "keno" in name:
        try:
            number_scores = helpers.score_numbers_from_prediction(newPredictionRaw, labels)
            # the global top-k by inclusion, as served (the top-k within the argmax ticket until 21 Dec 2026)
            nthPredictions["predictions"].extend(dlDecode.keno_subsets(
                number_scores, tuned_keno_subset_sizes(name), helpers.generate_subset_from_scores))
        except Exception as e:
            print("Failed to generate keno subsets: ", e)

    # useTopPrediction (an LSTM knob) adds no ticket since 21 Dec 2026: its branch appended the class indices of the
    # first position's top three (indices, not labels) as an extra prediction the tuner scored and Predictor never
    # served. It was dead: the search space offers only False, every stored bestParams holds False and Admin >
    # Parameters refuses to override it. The key stays in the search space and in bestParams; it is read nowhere.

    listOfDecodedPredictions.append(nthPredictions)

    return listOfDecodedPredictions


def _self_check():
    """
    python3 -c "import HyperoptDeepLearning; HyperoptDeepLearning._self_check()" (21 Dec 2026): the tuner's
    decode is the served one (distinct mains on a set game, keno subsets the global top-k by inclusion), and a
    pruned trial leaves no weights for the next trial or gate reference. Writes only to a temporary folder.
    """
    import inspect
    import shutil
    import tempfile
    import Predictor
    from src.DeepLearningDecode import _peaked, argmax_ticket, inclusion_scores, ranked_numbers

    global runPredictInChild, tuned_keno_subset_sizes
    realRun, realSizes = runPredictInChild, tuned_keno_subset_sizes
    folder = tempfile.mkdtemp(prefix="dl-tuner-check-")
    try:
        # the model folder: emptied before a trial and after it, a pruned one included
        stale = os.path.join(folder, "model_lstm_model.weights.h5")
        with open(stale, "w") as handle:
            handle.write("a pruned trial's weights")
        seen = []

        def prunedRun(trial, progressPath, *args, **kwargs):
            seen.append(sorted(os.listdir(folder)))
            with open(os.path.join(folder, "model_lstm_model.weights.h5"), "w") as handle:
                handle.write("day-k weights")
            raise optuna.TrialPruned()

        def finishedRun(trial, progressPath, *args, **kwargs):
            seen.append(sorted(os.listdir(folder)))
            with open(os.path.join(folder, "model_lstm_model.weights.h5"), "w") as handle:
                handle.write("weights")
            return "result"

        runPredictInChild = prunedRun
        try:
            runTrialInEmptyModelFolder(folder, None, os.path.join(folder, "progress.json"), "lotto")
            raise AssertionError("the pruned trial must raise TrialPruned")
        except optuna.TrialPruned:
            pass
        assert seen == [[]], seen                       # the stale weights were gone before the trial
        assert os.listdir(folder) == [], os.listdir(folder)
        runPredictInChild = finishedRun
        assert runTrialInEmptyModelFolder(folder, None, os.path.join(folder, "progress.json"), "lotto") == "result"
        assert seen == [[], []] and os.listdir(folder) == []

        # the study's objective trains through it: runPredictInChild is called nowhere else in this file
        source = inspect.getsource(sys.modules[__name__]).replace(inspect.getsource(_self_check), "")
        assert source.count("result = runTrialInEmptyModelFolder(modelPath, trial, progressPath,") == 1
        assert source.count("runPredictInChild(") == 2      # its def and the call in runTrialInEmptyModelFolder

        # the decode: the tuner's ticket and keno subsets are the served ones
        tuned_keno_subset_sizes = lambda name: list(range(5, 11))
        labels = list(range(1, 46))
        raw = _peaked(7, 45, [22, 22, 11, 9, 37, 6, 11], extra={40: 0.2})
        assert len(set(argmax_ticket(raw, labels)[:6])) == 5
        tuned = deepLearningMethod([], raw.tolist(), labels, 1, "lotto", [], "", {})[0]["predictions"][0]
        served = Predictor.deepLearningMethod([], raw.tolist(), labels, gameName="lotto")[0]["predictions"][0]
        assert len(set(tuned[:6])) == 6 and 41 in tuned[:6], tuned
        assert sorted(tuned[:6]) == sorted(served[:6]) and tuned[6:] == served[6:], (tuned, served)

        klabels = list(range(1, 71))
        kraw = _peaked(20, 70, [0, 0] + [3 * i for i in range(1, 19)], extra={69: 0.25})
        globalTop = ranked_numbers(inclusion_scores(kraw, klabels, "keno"))
        tuned = deepLearningMethod([], kraw.tolist(), klabels, 1, "keno", [], "", {})[0]["predictions"]
        served = Predictor.deepLearningMethod([], kraw.tolist(), klabels, gameName="keno",
                                              kenoSubsetSizes=range(5, 11))[0]["predictions"]
        assert len(tuned) == len(served) == 7, (tuned, served)
        assert len(set(tuned[0])) == 20 and sorted(tuned[0]) == sorted(served[0])
        for k, mine, theirs in zip(range(5, 11), tuned[1:], served[1:]):
            assert sorted(mine) == sorted(theirs) == sorted(globalTop[:k]), (k, mine, theirs)

        # positional: unchanged
        praw = _peaked(3, 10, [5, 5, 5])
        assert deepLearningMethod([], praw.tolist(), list(range(10)), 1, "pick3", [], "", {})[0]["predictions"][0] == [5, 5, 5]
    finally:
        runPredictInChild, tuned_keno_subset_sizes = realRun, realSizes
        shutil.rmtree(folder, ignore_errors=True)

    # History (2026-12-22): a fresh start is part of the run's settings - the same stamp resumes, another one is a
    # new run - and a marker whose study was removed forgets the trial numbers it held
    root = tempfile.mkdtemp(prefix="dl-tuner-history-")
    try:
        nameOf = lambda game, model: f"{game}-{model}-variety"
        # the search space's own stamp (2026-12-23) is every study's fresh start until a later one is asked for
        assert history_stamps(None, root, ["pick3"], ["lstm_model"], "variety", None, nameOf) == {"pick3-lstm_model-variety": dlt.SPACE_STAMP}
        assert history_stamps({"": "20261201T000000Z"}, root, ["pick3"], ["lstm_model"], "variety", None, nameOf) == {"pick3-lstm_model-variety": dlt.SPACE_STAMP}, \
            "a fresh start asked for before the space changed does not undo the space's own"
        asked = {"": "20270102T101500Z", "gnn_model": "20270103T000000Z"}
        stamps = history_stamps(asked, root, ["pick3"], ["lstm_model", "gnn_model"], "variety", None, nameOf)
        assert stamps == {"pick3-lstm_model-variety": "20270102T101500Z", "pick3-gnn_model-variety": "20270103T000000Z"}, stamps
        os.makedirs(os.path.join(root, "config"))
        with open(os.path.join(root, sarchive.MARKS_FILE), "w") as f:
            json.dump({sarchive.mark_key("deeplearning", "lstm_model", "pick3", "variety"): {"at": "20270104T000000Z"},
                       sarchive.mark_key("deeplearning", "lstm_model", "pick3", "skill"): {"at": "20270105T000000Z"}}, f)
        assert history_stamps(None, root, ["pick3"], ["lstm_model", "gnn_model"], "variety", None, nameOf) == {
            "pick3-lstm_model-variety": "20270104T000000Z", "pick3-gnn_model-variety": dlt.SPACE_STAMP}
        assert space_history(None) == {"": dlt.SPACE_STAMP} and space_history({"": "20270102T101500Z", "gnn_model": "20261201T000000Z"}) == {
            "": "20270102T101500Z", "gnn_model": "20261201T000000Z"}
        settings = dlt.run_settings(["pick3"], ["lstm_model"], 15, 3, 240, True, "variety", 0.025)
        assert with_history(settings, {}) == settings and "historyFrom" not in settings
        fresh = with_history(settings, {"pick3-lstm_model-variety": "20261222T101500Z"})
        assert fresh["historyFrom"] == {"pick3-lstm_model-variety": "20261222T101500Z"} and fresh != settings
        runs = os.path.join(root, "runs")
        quiet = lambda *a, **k: None
        first, resumed = dlt.open_run(runs, fresh, log=quiet)
        assert not resumed
        dlt.known_trials(runs, first, "pick3-lstm_model-variety", [])
        again, resumed = dlt.open_run(runs, fresh, log=quiet)
        assert resumed, "the same fresh start, asked again after a stop, resumes the run"
        other, resumed = dlt.open_run(runs, with_history(settings, {"pick3-lstm_model-variety": "20261226T000000Z"}), log=quiet)
        assert not resumed, "a later fresh start is a new run"
        plain, resumed = dlt.open_run(runs, settings, log=quiet)
        assert not resumed
        marker = {"known": {"a": [0, 1, 2], "b": [0, 1]}, "done": []}
        assert not forget_removed_trials(marker, "b", [0, 1, 2, 3]) and marker["known"]["b"] == [0, 1]
        assert not forget_removed_trials(marker, "c", [])
        assert forget_removed_trials(marker, "a", [0]) and "a" not in marker["known"]
        assert dlt.remaining_trials([(0, "COMPLETE")], dlt.known_trials(runs, dict(marker, known=dict(marker["known"])), "a", []), 2) == 1, \
            "the new trial 0 of a removed study counts toward the run"
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print("HyperoptDeepLearning self-check passed")


def _self_check_search():
    """
    python3 -c "import HyperoptDeepLearning; HyperoptDeepLearning._self_check_search()" (2026-12-23): the default
    search of 22 Dec 2026 - the scales, steps, fixed settings and batch sizes each row searches, the fixed design
    (the same points every run, queued, a resumed run only the ones it lacks), the fresh start of a study from before
    the space changed, the gate's references on values the new lists do not hold, and the planted control's place
    in the record. Trains nothing; the studies are in memory.
    """
    games = ("pick3", "lotto")
    knobs = lambda model, game, aim="skill", ranges=None: {k["key"]: k for k in row_space(model, game, aim, ranges)}
    for model_type in MODEL_DISPLAY_NAMES:
        prefix = MODEL_PARAM_PREFIX.get(model_type)
        key = (lambda name, prefix=prefix: f"{prefix}_{name}" if prefix else name)
        for game in games:
            space = knobs(model_type, game)
            rate = space[key("learningRate")]
            assert rate["log"] is True and (rate["low"], rate["high"]) == dlt.LEARNING_RATE and not rate.get("step"), rate
            patience, reduce = space[key("earlyStopPatience")], space[key("reduceLearningRatePatience")]
            assert (patience["low"], patience["high"], patience["step"]) == (10, 40, 10), patience
            assert (reduce["low"], reduce["high"], reduce["step"]) == (5, 20, 5), reduce
            factor = space[key("reduceLearningRateFactor")]
            assert factor["low"] == factor["high"] == dlt.REDUCE_FACTOR, "a fixed setting is a one-value range, still asked for"
            window = space[key("windowSize")]
            wanted = {"transformer_model": (10, 40, 10), "tcn_model": (2, 8, 2)}.get(model_type, (4, 20, 8))
            assert (window["low"], window["high"], window["step"]) == wanted == dlt.window_for(prefix), (model_type, window)
            dropout = space[key("dropout")]
            assert (dropout["low"], dropout["high"], dropout["step"]) == (0.1, 0.5, 0.2), dropout
            batch = space[key("batchSize")]["choices"]
            assert batch == ([16, 32, 64] if game == "pick3" else [4] if model_type == "lstm_model" else [4, 8, 16]), (model_type, game, batch)
            if model_type == "lstm_model":
                # audit finding dl-core-and-fixes-5: the three settings src/LSTM.py never reads are not searched -
                # each is one value, still asked for (a run from before can be run again, the references name them)
                for name, value in UNREAD_LSTM.items():
                    assert space[name].get("choices") == [value], (name, space[name])
            else:
                penalty = space[key("l2Regularization")]
                assert penalty["log"] is True and (penalty["low"], penalty["high"]) == dlt.L2 and not penalty.get("step"), penalty
            # one size is searched, on three values; every other size is one value
            size = space[key(SIZE_KNOB[model_type])]
            assert size["choices"] == SIZE_CHOICES[SIZE_KNOB[model_type]] and len(size["choices"]) == 3, size
            for name, value in FIXED_SIZES.get(model_type, {}).items():
                knob = space[key(name)]
                assert knob.get("choices") == [value] or knob.get("low") == knob.get("high") == value, (model_type, name, knob)
                assert FIXED_PARAMS[key(name)] == value
                assert dlt.predictor_defaults(prefix, {})[key(name)] == value, f"{key(name)} is fixed at the value the predictor serves without it"
            # the label smoothing: one value under the skill aim, searched under the variety aim (the Autoencoder pins
            # 0.0, and the LSTM study trains the row that has no smoothing in its loss)
            smooth, varied = space[key("labelSmoothing")], knobs(model_type, game, "variety")[key("labelSmoothing")]
            if model_type == "autoencoder_model":
                assert smooth.get("choices") == [0.0] and varied.get("choices") == [0.0]
            else:
                default = dlt.predictor_defaults(prefix, {})[key("labelSmoothing")]
                assert smooth["low"] == smooth["high"] == default, smooth
                if model_type == "lstm_model":
                    assert varied["low"] == varied["high"] == default
                else:
                    assert (varied["low"], varied["high"], varied["step"]) == (0.01, 0.1, 0.01), varied
            free = [k for k in space.values() if (len(k["choices"]) > 1 if k.get("choices") else k["low"] != k["high"])]
            # the review's column: seven training settings and one size (the LSTM no L2; the GNN its decay besides)
            assert len(free) <= (9 if model_type == "gnn_model" else 8), f"{model_type} on {game}: {len(free)} free settings"
    assert FIXED_PARAMS["reduceLearningRateFactor"] == FIXED_PARAMS["gnn_reduceLearningRateFactor"] == dlt.REDUCE_FACTOR
    assert FIXED_PARAMS["gnn_numGcnLayers"] == 1, "one graph layer, not searched: two washed a number's identity out in the network until 25 Dec 2026, and more than one gained nothing on pick3 in the network since"
    assert search_spaces()["tcn_model"]["pick3"] == row_space("tcn_model", "pick3", dlt.AIM)

    # the run's own --ranges / --choices still lay over the space, and the design moves inside them
    held = sranges.parse("tcn_learningRate,0.001,0.002", "tcn_tcnUnits,2,16,32")
    narrowed = knobs("tcn_model", "pick3", "skill", held)
    assert (narrowed["tcn_learningRate"]["low"], narrowed["tcn_learningRate"]["high"]) == (0.001, 0.002) and narrowed["tcn_tcnUnits"]["choices"] == [16, 32]
    points, _ = design_for("tcn_model", "pick3", 12, "skill", held)
    assert all(0.001 <= p["tcn_learningRate"] <= 0.002 and p["tcn_tcnUnits"] in (16, 32) for p in points), points

    # the fixed design: the same points on every call, inside the ranges, another row another design
    for model_type in MODEL_DISPLAY_NAMES:
        points, distributions = design_for(model_type, "pick3", dlt.TRIALS, "skill")
        again, _ = design_for(model_type, "pick3", dlt.TRIALS, "skill")
        assert points == again and len(points) == dlt.TRIALS, (model_type, len(points))
        space = knobs(model_type, "pick3")
        assert set(points[0]) == set(space) == set(distributions), set(points[0]) ^ set(space)
        for point in points:
            for name, value in point.items():
                knob = space[name]
                assert (value in knob["choices"]) if knob.get("choices") else (knob["low"] - 1e-12 <= value <= knob["high"] + 1e-12), (name, value)
        rates = sorted({p[(MODEL_PARAM_PREFIX[model_type] + "_" if model_type in MODEL_PARAM_PREFIX else "") + "learningRate"] for p in points})
        assert len(rates) >= dlt.TRIALS - 1 and rates[0] < 3e-4 and rates[-1] > 1e-3, f"the learning rates are spread over the log scale: {rates}"
    assert design_for("tcn_model", "pick3", 12, "skill")[0] != [
        {k.replace("unifiedLstmTcn_", "tcn_"): v for k, v in p.items()} for p in design_for("unified_lstm_tcn_model", "pick3", 12, "skill")[0]]
    assert len(design_for("tcn_model", "pick3", 5, "skill")[0]) == 5, "-t names another number of points"

    # queued, not sampled: the study's trials are the design's points, in order; a resumed run queues what it lacks
    verbosity = optuna.logging.get_verbosity()
    optuna.logging.set_verbosity(optuna.logging.ERROR)

    class Stopped(Exception):
        """The run is stopped in its fifth trial."""
    points, distributions = design_for("gnn_model", "pick3", 6, "skill")
    study = optuna.create_study(direction="maximize")
    seen = []

    def objective(trial, stop_after=None):
        params = suggest_model_params(trial, "gnn_model", "pick3", "skill")
        seen.append({f"gnn_{k}": v for k, v in params.items()})
        if stop_after is not None and len(seen) > stop_after:
            raise Stopped()
        return -params["learningRate"]
    assert stored_trials_fit(study, distributions) is None
    assert enqueue_design(study, points, "pick3-gnn_model-skill", known=()) == 6
    try:
        study.optimize(lambda trial: objective(trial, 4), n_trials=6)
    except Stopped:
        pass
    assert seen[:4] == points[:4], "the trials are the design's points, in the design's order"
    assert [t.state.name for t in study.trials][:4] == ["COMPLETE"] * 4
    fail_stale_running_trials(study)
    assert enqueue_design(study, points, "pick3-gnn_model-skill", known=()) == 2, "the same run after a stop queues only the points it lacks"
    del seen[:]
    study.optimize(objective, n_trials=2)
    assert seen == points[4:], seen
    marks = [t.user_attrs["design"] for t in study.trials if t.state.name == "COMPLETE"]
    assert sorted(m["point"] for m in marks) == list(range(6)) and {m["of"] for m in marks} == {6} and len({m["signature"] for m in marks}) == 1
    # the next run (its trials of before are `known`) runs every point again: the same configurations on new draws
    known = [t.number for t in study.trials]
    assert enqueue_design(study, points, "pick3-gnn_model-skill", known=known) == 6

    # a study from before the space changed (a linear learning rate, another size list) cannot sit beside it
    old = optuna.create_study(direction="maximize")
    old.optimize(lambda trial: trial.suggest_float("gnn_learningRate", 0.00001, 0.001, step=0.00001), n_trials=1)
    assert "gnn_learningRate" in (stored_trials_fit(old, distributions) or ""), "linear to log: the study is started fresh"
    lists = optuna.create_study(direction="maximize")
    lists.optimize(lambda trial: float(trial.suggest_categorical("gnn_gcnUnits", [16, 32, 64, 128])), n_trials=1)
    assert "gnn_gcnUnits" in (stored_trials_fit(lists, distributions) or "")

    # the gate's references: what is served may lie outside the new lists and ranges and is scored as it is
    served = {"tcn_batchSize": 8, "tcn_keyDim": 64, "tcn_numTcnLayers": 3, "tcn_learningRate": 0.00001, "tcn_l2Regularization": 0.0093,
              "tcn_reduceLearningRateFactor": 0.9, "tcn_labelSmoothing": 0.09, "tcn_earlyStopPatience": 90, "tcn_windowSize": 10}
    reference = {**design_for("tcn_model", "pick3", 1, "skill")[0][0], **served}
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = suggest_model_params(ReferenceTrial(reference), "tcn_model", "pick3", "skill")
    assert all(got[name[4:]] == value for name, value in served.items()), got
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lstm_served = {**design_for("lstm_model", "lotto", 1, "skill")[0][0], "batchSize": 8, "useFinalLSTMLayer": True, "optimizer_type": "adagrad"}
        lstm_got = suggest_model_params(ReferenceTrial(lstm_served), "lstm_model", "lotto", "skill")
    assert lstm_got["batchSize"] == 8 and lstm_got["useFinalLSTMLayer"] is True and lstm_got["optimizer_type"] == "adagrad"
    # ... and the three unread settings are never set on the model, whatever a trial holds
    class Lstm:
        def __init__(self):
            self.calls = []

        def __getattr__(self, name):
            if not name.startswith("set"):
                raise AttributeError(name)
            return lambda *args: self.calls.append(name)
    row = Lstm()
    configure_lstm(row, dict(lstm_got, optimizer_type="rmsprop", l2Regularization=0.01, bidirectional_lstm_units=256))
    assert not {"setOptimizer", "setL2Regularization", "setNumberOfBidirectionalLstmUnits"} & set(row.calls), row.calls
    assert {"setNumberOfLstmUnits", "setWindowSize", "setLearningRate", "setDropout", "setBatchSize"} <= set(row.calls), row.calls

    # the code defaults (2026-12-23): what Predictor.py configures a row with on an empty file is what the gate scores
    # as "the defaults" (src/DeepLearningTuning.predictor_defaults) - the two tables are one
    import Predictor

    class Stub:
        def __init__(self):
            self.got = {}
            self.window_size = None

        def __getattr__(self, name):
            if not name.startswith("set"):
                raise AttributeError(name)

            def setter(value, name=name):
                self.got[name] = value
                if name == "setWindowSize":
                    self.window_size = value
            return setter
    setters = dict(planted.SETTERS, windowSize=("setWindowSize",), epochs=("setEpochs",))
    seen_prefixes = []
    for _, prefix, displayName, model_folder, modelDefaults in Predictor.UNIFIED_DL_MODELS:
        seen_prefixes.append(prefix)
        assert MODEL_PARAM_PREFIX[model_folder] == prefix and MODEL_DISPLAY_NAMES[model_folder] == displayName
        table = dict(Predictor.UNIFIED_DL_DEFAULTS, **{k: v for k, v in modelDefaults.items() if k != "requiresFullAi"})
        mirror = dlt.predictor_defaults(prefix, {})
        assert {f"{prefix}_{k}": v for k, v in table.items()} == {k: v for k, v in mirror.items() if k != f"{prefix}_yearsOfHistory"}, \
            f"{displayName}: src/DeepLearningTuning's defaults are not Predictor.py's"
        stub = Stub()
        Predictor.configureUnifiedModel(stub, prefix, modelDefaults, {})
        for name, value in table.items():
            assert stub.got[setters[name][0]] == value, f"{displayName}: {name} is configured as {stub.got[setters[name][0]]}, the table says {value}"
        tuned = Stub()
        Predictor.configureUnifiedModel(tuned, prefix, modelDefaults, {f"{prefix}_windowSize": 7, f"{prefix}_learningRate": 0.002})
        assert tuned.got["setWindowSize"] == 7 and tuned.got["setLearningRate"] == 0.002, "a served key wins over the default"
    assert sorted(seen_prefixes) == sorted(MODEL_PARAM_PREFIX.values())
    # the blind settings of before are no default any more: the shared window 20 / learning rate 0.001 / 64 units,
    # the GNN's two graph layers
    assert Predictor.UNIFIED_DL_DEFAULTS["windowSize"] == 12 and Predictor.UNIFIED_DL_DEFAULTS["learningRate"] == 0.0003
    assert Predictor.UNIFIED_DL_DEFAULTS["lstmUnits"] == Predictor.UNIFIED_DL_DEFAULTS["tcnUnits"] == 32 and Predictor.UNIFIED_DL_DEFAULTS["numGcnLayers"] == 1

    # trials and days: the run's -t / -d, else the code's own
    assert dlt.trials_for("gnn_model", "pick3") == dlt.TRIALS == 12 and dlt.trials_for("gnn_model", "pick3", 4) == 4
    assert dlt.days_for("skill", "pick3") == 3 and dlt.days_for("variety", "pick3") == 5 and dlt.days_for("variety", "pick3", 2) == 2

    # the planted control of a study's result: of the gate's write, else of this run's best trial; never raises
    assert planted_target({"params": {"gnn_windowSize": 4}}, {"gnn_windowSize": 12}) == ({"gnn_windowSize": 4}, "gate")
    assert planted_target({"params": None}, {"gnn_windowSize": 12}) == ({"gnn_windowSize": 12}, "challenger")
    assert planted_target({"params": None}, None) == (None, None)
    calls = []

    def control(model_type, params, **kwargs):
        calls.append((model_type, dict(params), kwargs))
        return {"version": planted.VERSION, "model": model_type, "status": "blind", "passed": False, "blind": True, "weakest": None,
                "strongest": 0.5, "label": planted.BLIND_LABEL, "settings": planted.served_keys(model_type, params),
                "settingsKey": planted.settings_key(model_type, params), "atDefault": kwargs.get("at_default"), "cells": [], "mode": kwargs["mode"]}
    quiet = lambda message: None
    record = planted_control_of("gnn_model", "pick3", {"gnn_windowSize": 20, "gnn_dropout": 0.5, "markovAlpha": 1}, {"gnn_windowSize": 4},
                                "gate", "ladder", 240, log=quiet, run=control)
    assert record["blind"] is True and record["of"] == "gate" and record["game"] == "pick3" and record["label"] == planted.BLIND_LABEL
    model_type, params, kwargs = calls[0]
    assert params["windowSize"] == 4 and params["dropout"] == 0.5, "the target laid over what is served"
    assert params["learningRate"] == dlt.predictor_defaults("gnn", {})["gnn_learningRate"] and "learningRate" in kwargs["at_default"]
    assert kwargs["mode"] == "ladder" and kwargs["train_seconds"] == 240 and kwargs["shape"] == "pick3"
    assert record["settings"]["gnn_windowSize"] == 4 and "markovAlpha" not in record["settings"]
    for asked, capped in ((10, dlt.TRAIN_SECONDS), (600, 600), (0, None), (None, None)):
        planted_control_of("gnn_model", "pick3", {}, {"gnn_windowSize": 4}, "gate", "ladder", asked, log=quiet, run=control)
        assert calls.pop()[2]["train_seconds"] == capped, "a quick try's budget would make any row read blind"
    assert planted_control_of("gnn_model", "pick3", {}, {"gnn_windowSize": 4}, "gate", "off", run=control) is None
    assert planted_control_of("gnn_model", "pick3", {}, None, None, "ladder", run=control) is None and len(calls) == 1
    # a row that is another network on the set games is checked there on the game's own shape (2026-12-28; it got no
    # control until then); the other rows, and that row on a positional or market game, as before
    for row in planted.SET_NETWORK:
        assert planted_control_of(row, "lotto", {}, {"x": 1}, "gate", "ladder", log=quiet, run=control) and calls.pop()[2]["shape"] == "lotto", row
    assert planted_control_of("lstm_model", "lotto", {}, {"x": 1}, "gate", "ladder", log=quiet, run=control) and calls.pop()[2]["shape"] == "pick3"
    assert planted_control_of("tcn_model", "crypto", {}, {"x": 1}, "gate", "ladder", log=quiet, run=control) and calls.pop()[2]["shape"] == "pick3"
    # the game's own special numbers for the plant in those alone, for every row (2026-12-29)
    for game, special in (("euromillions", "euromillions"), ("jokerplus", "jokerplus"), ("lotto", None)):
        assert planted_control_of("lstm_model", game, {}, {"x": 1}, "gate", "full", log=quiet, run=control) and calls.pop()[2]["special"] == special

    # on the gate's record: the control of what is served once the record is written
    of_gate = dict(record, of="gate")
    assert planted_fields(of_gate, "gate", {"planted_control": {"status": "passed"}}, {}) == {"planted_control": of_gate}
    served_now = {"gnn_windowSize": 4, "gnn_dropout": 0.5}
    earlier = dict(record)                       # ran at window 4, dropout 0.5, the rest at the code defaults
    of_best = dict(record, of="challenger", settings=dict(record["settings"], gnn_windowSize=12))
    kept = planted_fields(of_best, "challenger", {"planted_control": earlier, "decision": "replaced"}, served_now)
    assert kept == {"planted_control": earlier, "planted_challenger": of_best}, "kept: the served settings' own control stays, the best trial's beside it"
    moved = planted_fields(of_best, "challenger", {"planted_control": earlier}, dict(served_now, gnn_windowSize=20))
    assert moved == {"planted_challenger": of_best}, "a control of other settings than the served ones is dropped"
    assert planted_fields(None, None, {"planted_control": earlier}, served_now) == {"planted_control": earlier}, "--planted-control off keeps what is there"
    assert planted_fields(None, None, None, served_now) == {} and planted_fields(of_best, "challenger", {"planted_control": {"status": "error"}}, served_now) == {"planted_challenger": of_best}

    def broken(*args, **kwargs):
        raise RuntimeError("no TensorFlow here")
    failed = planted_control_of("gnn_model", "pick3", {}, {"gnn_windowSize": 4}, "challenger", "ladder", log=quiet, run=broken)
    assert failed["status"] == "error" and failed["blind"] is None and failed["of"] == "challenger" and "no TensorFlow" in failed["error"]
    optuna.logging.set_verbosity(verbosity)
    print("HyperoptDeepLearning search self-check passed")


def _self_check_top_prediction():
    """
    python3 -c "import HyperoptDeepLearning; HyperoptDeepLearning._self_check_top_prediction()" (21 Dec 2026): a
    trial with useTopPrediction True scores the same row as one without it - the ticket (and keno's subsets) only,
    no extra list of the first position's class indices. Nothing is trained or written.
    """
    from src.DeepLearningDecode import _peaked
    labels = list(range(1, 46))
    raw = _peaked(6, 45, [3, 17, 21, 30, 38, 44]).tolist()
    plain = deepLearningMethod([], raw, labels, 1, "lotto", [], "", {})[0]["predictions"]
    top = deepLearningMethod([], raw, labels, 1, "lotto", [], "", {"useTopPrediction": True})[0]["predictions"]
    assert top == plain and len(top) == 1, (plain, top)
    assert all(n in labels for n in top[0]), top
    print("HyperoptDeepLearning useTopPrediction check passed: no extra ticket")


if __name__ == "__main__":

    if is_running():
        print("Another instance is already running. Exiting.")
        sys.exit(1)

    if not create_lock():
        print("Failed to create lock file. Exiting.")
        sys.exit(1)

    try:
        helpers.git_pull()
    except Exception as e:
        print("Failed to get latest changes")

    parser = argparse.ArgumentParser(
        prog='Sequence Predictor',
        description='Tries to predict a sequence of numbers',
        epilog='Check it out'
    )

    parser.add_argument('-r', '--rebuild_history', type=helpers.str2bool, default=False)
    parser.add_argument('-d', '--days', type=int, default=None,
                        help='Rebuilt days per trial. Default (2026-12-22): %d under the skill aim, %d under the '
                             'variety aim (src/DeepLearningTuning.days_for; the warm-started days barely differ, so '
                             'more days mostly cost time)' % (dlt.DAYS_BY_AIM["skill"], dlt.DAYS_BY_AIM["variety"]))
    parser.add_argument('-t', '--trials', type=int, default=None,
                        help='Trials per study in this run; a resumed run runs only the ones a study still lacks. '
                             'Default (2026-12-22): %d, the points of the row\'s fixed design '
                             '(src/DeepLearningTuning.trials_for, design_points)' % dlt.TRIALS)
    parser.add_argument(
        '--planted-control', type=str, default=PLANTED_MODE, choices=("off",) + planted.MODES,
        help='The planted positive control of each study\'s result (2026-12-22, src/PlantedControl.py): the settings '
             'the gate would write - or, when it keeps what is served, this run\'s best trial - are trained on '
             'histories with a known dependency, and the record says whether they can see it. strongest: the strong '
             'plant only (%d seeds x %d days); ladder: on to the weaker strengths while it passes; full: the '
             'cross-position plant, the one from five draws back, a fair history and the plant in the special numbers '
             'as well, where the game has them; off: no control. Default %%(default)s.'
             % (len(planted.SEEDS), planted.DAYS))
    parser.add_argument(
        '--trial-timeout', type=int, default=7200,
        help='Wall-clock budget in seconds per trial (the spawned training child is killed and the '
             'trial recorded as pruned). Default 2 hours - the unified LSTM/TCN trials are the long ones.')
    parser.add_argument('-s', '--save', type=helpers.str2bool, default=True,
                        help='Commit and push each study\'s bestParams when it ends, and the rest at the end of the run')
    parser.add_argument(
        '--train-seconds', type=int, default=dlt.TRAIN_SECONDS,
        help='Wall-clock budget of every training run, in seconds - Predictor.py\'s --dl-model-seconds, so the '
             'tuner scores parameters the way production trains them (6 Nov 2026). 0 = unlimited (up to 1,000 '
             'epochs, as before).')
    parser.add_argument(
        '--prune-after-days', type=int, default=dlt.PRUNE_AFTER_DAYS,
        help='Stop a trial whose running score after this many rebuilt days is below the median of the earlier '
             'trials at that day (Optuna MedianPruner; the first %d trials of a study are never pruned). '
             '0 = no pruning.' % dlt.PRUNE_STARTUP_TRIALS)
    parser.add_argument(
        '--gate', type=helpers.str2bool, default=True,
        help='Champion/challenger (src/TuningGate.py): this run\'s best trial is written only if it beats the '
             'served parameters and Predictor.py\'s defaults, re-scored on the same days. false = write it anyway.')
    parser.add_argument(
        '--gate-se-margin', type=float, default=dlt.GATE_SE_MARGIN,
        help='How many standard errors of its own score the challenger must win by (default %(default)s).')
    parser.add_argument(
        '--result-file', type=str, default=None,
        help='Also write each study\'s progress and the gate\'s verdict - with the parameters it would write and '
             'this run\'s best trial - to this JSON file (src/DeepLearningTuning.write_result). The Hyperopts page '
             'runs the tuner this way on the GPU worker with -s false: it shows the file and Apply writes on the '
             'main server (11 Nov 2026).')
    parser.add_argument(
        '--variety-line', type=float, default=None,
        help='The variety rule\'s line (12 Nov 2026): a candidate giving the same ticket on this share of its '
             'validation windows or more, on at least half of its draws, is input-blind - neither written nor served '
             'back. 0.5-1.0 (or 50-100); default the setting in config/tuning.json, else %g.' % dlt.INPUT_BLIND_SHARE)
    parser.add_argument(
        '--aim', type=str, default=dlt.AIM, choices=sorted(dlt.AIMS),
        help='What a trial is scored on (14 Nov 2026). variety: how much the tickets follow the input - 1 '
             'minus the share of a draw\'s validation windows on the most common ticket - among candidates within '
             '--loss-tolerance of the counts\' loss (every tolerance\'s worth above it costs one full point). '
             'skill: minus the excess loss over the counts (the score until then). Each aim has its own Optuna '
             'studies. Default %(default)s.')
    parser.add_argument(
        '--loss-tolerance', type=float, default=dlt.LOSS_TOLERANCE,
        help='The variety aim\'s tolerance: nats of mean excess validation loss over the counts a candidate may '
             'carry for free (%g-%g, default %%(default)s).' % dlt.LOSS_TOLERANCE_RANGE)
    parser.add_argument(
        '--ranges', type=str, default='',
        help='Other search ranges for this run (1 Dec 2026, src/SearchRanges.py): key,minimum,maximum for every '
             'key. The kind, step and choices stay the tuner\'s own; the gate still scores what is served and the '
             'defaults as they are.')
    parser.add_argument(
        '--choices', type=str, default='',
        help='List knobs held to some of their values for this run (6 Dec 2026, src/SearchRanges.py): key,how many,'
             'values for every key, e.g. lstm_units,2,16,32. With --study-tag, like --ranges.')
    parser.add_argument(
        '--study-tag', type=str, default='',
        help='Run the studies as <game>-<model>-<aim>-<tag> (letters and digits): studies of their own, so the '
             'trials of another search box do not steer this one.')
    # History (2026-12-22): --fresh / --history-from, every tuner's two arguments. --fresh was "a new run counter
    # on the same study" until then; it now starts the studies themselves fresh, which starts a new run as well.
    sarchive.add_arguments(parser)
    parser.add_argument(
        '-g', '--games',
        type=str,
        default="euromillions,lotto,eurodreams,jokerplus,keno,pick3,vikinglotto",
        help='Comma-separated list of games, e.g. "euromillions,lotto,..."'
    )
    parser.add_argument(
        '-m', '--models',
        type=str,
        default=",".join(MODEL_REGISTRY),
        help='Comma-separated list of model types to tune, e.g. '
             '"transformer_model,gnn_model". Valid: ' + ", ".join(MODEL_REGISTRY) + '. '
             'The legacy lstm/tcn/unified_* types are the expensive ones (heavy '
             'trainings, hours per study) - the transformer/gnn/autoencoder types '
             'are an order of magnitude cheaper and can be tuned on their own '
             'without paying for the heavy studies.'
    )
    args = parser.parse_args()

    print_intro()

    current_year = datetime.now().year
    print("Current Year:", current_year)

    # -d / -t named: every study of the run; else each study its own (src/DeepLearningTuning.days_for / trials_for)
    askedDays = None if args.days is None else int(args.days)
    askedTrials = None if args.trials is None else int(args.trials)
    rebuildHistory = bool(args.rebuild_history)
    plantedMode = args.planted_control
    TRIAL_TIMEOUT_SECONDS = int(args.trial_timeout)
    pushToGit = bool(args.save)
    trainSeconds = max(0, int(args.train_seconds))
    pruneAfterDays = max(0, int(args.prune_after_days))
    gateEnabled = bool(args.gate)
    gateSeMargin = float(args.gate_se_margin)
    resultFile = args.result_file or None
    varietyLine = (tres.clamp_line(args.variety_line) if args.variety_line is not None
                   else tres.load_variety_line(path))
    print(f"Variety line: {tres.line_text(varietyLine)} of the validation windows (input-blind at or above it on half the draws)")
    SCORE_AIM = args.aim
    searchRanges = sranges.parse(args.ranges, args.choices)
    studyTag = args.study_tag or None
    studyNameOf = lambda game, model: sranges.study_name(dlt.study_name(game, model, scoreAim), studyTag)
    history = sarchive.asked(args)
    if searchRanges:
        print(f"Search ranges of this run: {sranges.describe(searchRanges)}")
    if studyTag:
        print(f"Studies of their own: -{studyTag} added to their names")
    LOSS_TOLERANCE = dlt.clamp_tolerance(args.loss_tolerance)
    scoreAim, lossTolerance = SCORE_AIM, LOSS_TOLERANCE
    print("Aim: " + (f"variety - how much the tickets follow the input, within {lossTolerance:g} nats of the counts' loss"
                     if scoreAim == "variety" else "skill - minus the excess loss over the counts"))

    print("Push to git: ", pushToGit)
    print("Running", askedTrials if askedTrials is not None else f"{dlt.TRIALS} (the fixed design's points)", "trials a study,",
          askedDays if askedDays is not None else dlt.days_for(scoreAim, None), "rebuilt days a trial")
    print(f"Planted control of each study's result: {plantedMode}")
    print(f"Training budget: {trainSeconds or 'unlimited'} s per training run, pruning "
          f"{f'after day {pruneAfterDays}' if pruneAfterDays else 'off'}, gate "
          f"{f'on ({gateSeMargin:g} SE)' if gateEnabled else 'OFF'}")
    print(f"Lockbox: {dlt.LOCKBOX_NOTE}")

    # Convert the comma-separated string into a clean list
    games = [g.strip() for g in args.games.split(',') if g.strip()]

    print("Selected games:", games)


    # Every game gets its own independent study per model type, so
    # UnifiedLstmTcn Model / UnifiedLstmGruTcn Model / Transformer Model /
    # GNN Model / Autoencoder Model get tuned (and tracked) separately from
    # LSTM Base Model rather than sharing one set of params - same reasoning
    # as MODEL_PARAM_PREFIX above. Which types actually run comes from
    # --models (default: all of them).
    dl_model_types = [m.strip() for m in args.models.split(',') if m.strip()]
    unknown_model_types = [m for m in dl_model_types if m not in MODEL_REGISTRY]
    if unknown_model_types:
        print(f"Unknown model type(s) in --models: {', '.join(unknown_model_types)}")
        print(f"Valid model types: {', '.join(MODEL_REGISTRY)}")
        # The lock was already taken above - leaving it behind on this early
        # exit would block every later (cron) run until the stale-lock check
        # kicks in.
        remove_lock()
        sys.exit(1)
    # SPECIAL_COLUMN_COUNTS moved to module level (see the definition near
    # MODEL_DISPLAY_NAMES) so the match-scoring helpers can use it too. Lotto's
    # bonus number isn't modeled at all - it's simply dropped via
    # skip_last_columns (was incorrectly 0 here at one point, unlike
    # Predictor.py's own dataset list, which already drops it).
    datasets = [
        # (dataset_name, model_type, skip_last_columns, special_column_count)
        (dataset_name, model_type, skip_last_columns, SPECIAL_COLUMN_COUNTS.get(dataset_name, 0))
        for dataset_name, skip_last_columns in [
            ("euromillions", 0),
            ("lotto", 1),
            ("eurodreams", 0),
            # skip 0, not 1: the trailing zodiac column is Joker+'s special
            # column (SPECIAL_COLUMN_COUNTS) and must stay present so the DL
            # models' special head can model it - dropping it would turn the
            # game into six plain digits with no sign to predict.
            ("jokerplus", 0),
            ("keno", 0),
            ("pick3", 0),
            ("vikinglotto", 0),
        ]
        for model_type in dl_model_types
    ]

    # The run's marker (src/DeepLearningTuning.py A): the same command after a kill resumes it
    runFolder = os.path.join(path, "data", "hyperOptCache")
    # a study from before the search space's stamp starts fresh once, whatever the run asked for (2026-12-23)
    history = space_history(history)
    historyStamps = history_stamps(history, path, games, dl_model_types, scoreAim, studyTag, studyNameOf)
    runMarker, resumed = dlt.open_run(runFolder, with_history(dlt.run_settings(
        games, dl_model_types, askedTrials, askedDays,
        trainSeconds, gateEnabled, scoreAim, lossTolerance, searchRanges, studyTag), historyStamps), fresh=args.fresh)
    studyKeys = [studyNameOf(d[0], d[1]) for d in datasets if d[0] in games]
    signal.signal(signal.SIGINT, onInterrupt)
    signal.signal(signal.SIGTERM, onInterrupt)

    for dataset_name, model_type, skip_last_columns, special_column_count in datasets:
        if dataset_name in games:
            try:
                print(f"\n{dataset_name.capitalize()}")
                # the score's own studies (src/DeepLearningTuning.STUDY_SUFFIX, 7 Nov 2026): the old ones hold
                # minus-val_loss values, whose scale would mislead the sampler and the pruner's median
                studyKey = studyNameOf(dataset_name, model_type)
                if studyKey in runMarker["done"]:
                    print(f"{studyKey}: finished earlier in this run - skipped")
                    continue
                # this study's trials and rebuilt days: the run's -t / -d, else the code's own (2026-12-22)
                n_trials = dlt.trials_for(model_type, dataset_name, askedTrials)
                daysToRebuild = dlt.days_for(scoreAim, dataset_name, askedDays)
                progressPath = os.path.join(runFolder, f"progress-{studyKey}.json")
                dlt.write_result(resultFile, studyKey, game=dataset_name, model=model_type,
                                 row=MODEL_DISPLAY_NAMES[model_type], status="running", wanted=n_trials,
                                 days=daysToRebuild, trainSeconds=trainSeconds or None, gate=gateEnabled,
                                 tuner="deeplearning", varietyLine=varietyLine,
                                 startedAt=datetime.now(timezone.utc).isoformat(timespec="seconds"))
                modelPath = os.path.join(path, "data", "hyperOptCache", "models", model_type)
                dataPath = os.path.join(path, "data", "trainingData", dataset_name)
                file = f"{dataset_name}-gamedata-NL-{current_year}.csv"

                # The new model types' hyperOptCache/models folders don't
                # exist on a fresh checkout, and GNNModel.run (unlike the
                # Transformer/Autoencoder run()s) doesn't create its own -
                # ModelCheckpoint's first save mid-training would crash the
                # trial otherwise.
                os.makedirs(modelPath, exist_ok=True)

                # To prevent the hyperopt failing for loading an old model
                clearFolder(os.path.join(path, "data", "hyperOptCache", "models", model_type))

                kwargs_wget = {
                    "folder": dataPath,
                    "file": file
                }

                # The game's new draws; a failed fetch must not cost the model-type study, the CSV on disk is at worst
                # one draw behind. The block is src/DataFetcher.tuner_fetch since 20 Dec 2026, under the chain's
                # self-check; contained=False: anything else than a failed fetch raises into the per-dataset except,
                # as it did here.
                tuner_fetch(dataFetcher, dataset_name, dataPath, contained=False)
                #command.run("wget -P {folder} https://prdlnboppreportsst.blob.core.windows.net/legal-reports/{file}".format(**kwargs_wget), verbose=False)


                # The page's progress within a trial (11 Nov 2026): which trial or gate reference trains now, and how
                # many of its days are done. Only with --result-file; a failed write never stops the study.
                currentRun = {"role": "trial"}

                def onDay(daysDone, trial):
                    if not resultFile:
                        return
                    try:
                        dlt.write_result(resultFile, studyKey, current={
                            "role": currentRun["role"],
                            "trial": trial.number if currentRun["role"] == "trial" else None,
                            "day": daysDone, "days": daysToRebuild,
                            "at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
                    except Exception as e:
                        print(f"{studyKey}: could not write the result file ({e})")

                def objective(trial):
                    numOfRepeats = 1 # To average out the rusults before continueing to the next result
                    totalProfit = 0
                    results = [] # Intermediate results

                    # the run's own search ranges (--ranges) over the model's suggest calls
                    modelParams = suggest_model_params(sranges.RangedTrial(trial, searchRanges) if searchRanges else trial, model_type,
                                                       dataset_name, scoreAim)

                    # Optuna only logs when a trial FINISHES, and a healthy
                    # trial can be silent for minutes at a stretch (XLA
                    # recompiles each rebuilt day's first epoch in the fresh
                    # child, and SelectiveProgbarLogger prints only every 50
                    # epochs) - without a start line, a slow trial is
                    # indistinguishable from a hang (a healthy 2026-08-30
                    # study was manually killed for exactly that reason).
                    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Trial {trial.number} started "
                          f"({dataset_name}-{model_type}) - long quiet stretches are normal, "
                          f"progress prints every 50 epochs per rebuilt day")

                    for _ in range(numOfRepeats):
                        # an empty model folder before and after, a pruned or timed-out trial included (21 Dec 2026)
                        result = runTrialInEmptyModelFolder(modelPath, trial, progressPath, f"{dataset_name}", model_type, dataPath, modelPath, file, skipLastColumns=skip_last_columns, years_back=modelParams["yearsOfHistory"], daysToRebuild=daysToRebuild, modelParams=modelParams, specialColumnCount=special_column_count, trainSeconds=trainSeconds,
                                                   onDay=lambda n, trial=trial: onDay(n, trial))
                        if result is not None:
                            results.append(result)

                    if not results:
                        # No prediction could be made this trial (e.g. no new
                        # history to rebuild) - fail the trial rather than
                        # silently scoring it as a tie with real trials.
                        return -float("inf")

                    # The score (src/DeepLearningTuning.day_score, 7 Nov 2026): minus the mean over the
                    # rebuilt days of the learning check's excess loss - the row's plain cross-entropy on its
                    # validation windows above the training frequencies', with no label smoothing and no L2
                    # on either, so the tuned smoothing/L2 can no longer move the yardstick. 0 = as good as
                    # serving the counts. The hits (the tickets' total, each on its own draw) are on the record only:
                    # 0.05 a hit was ~100 standard errors of the old score (the 6 Nov lotto run).
                    profit, _, dayExcess, dayLosses, verdicts, dayVariety = results[0]
                    tuning = dlt.day_score(dayExcess, hits=profit, val_losses=dayLosses, verdicts=verdicts,
                                           same_tickets=dayVariety["sameTickets"], tickets=dayVariety["tickets"],
                                           line=varietyLine, aim=scoreAim, tolerance=lossTolerance,
                                           windows=dayVariety.get("windows"), dates=dayVariety.get("dates"))
                    if tuning.get("reason"):
                        # no day scored, every check under 20 validation windows (21 Dec 2026): said, not a silent -inf
                        print(f"{dataset_name}-{model_type} trial {getattr(trial, 'number', 'reference')}: {tuning['reason']} - scored -inf")
                    tuning["hits_pairing"] = dayVariety.get("hitsPairing")
                    dlt.with_readings(tuning, dayVariety.get("readings"), dayVariety.get("specialReadings"))   # on the record only (2026-12-28)
                    trial.set_user_attr("tuning", attrs_for_trial(tuning))
                    return tuning["score"]

                # Write best params to json
                jsonBestParamsFilePath = os.path.join(path, f"bestParams_{dataset_name}.json")
                existingData = {}
                if os.path.exists(jsonBestParamsFilePath):
                    with open(jsonBestParamsFilePath, "r") as infile:
                        existingData = json.load(infile)

                # Create an Optuna study object. The pruner (D) is not stored with
                # the study: every run sets it.
                # History (2026-12-22): a run asked to start fresh - or a row marked so on the Hyperopts page
                # since this study's trials - has the study archived and removed before it is opened
                # - and a study from before the search space's stamp always is (space_history, in `history` above)
                sarchive.ensure(studyKey, STORAGE, history, tuner="deeplearning", game=dataset_name, row=model_type,
                                aim=scoreAim, tag=studyTag, result_file=resultFile)
                study = optuna.create_study(
                    direction='maximize',
                    storage=STORAGE,
                    study_name=studyKey,
                    load_if_exists=True,
                    pruner=(optuna.pruners.MedianPruner(n_startup_trials=dlt.PRUNE_STARTUP_TRIALS,
                                                        n_warmup_steps=pruneAfterDays - 1)
                            if pruneAfterDays else optuna.pruners.NopPruner())
                )
                # The row's fixed design on this game, and whether the study's stored trials can sit beside it: a
                # setting whose scale or list changed since they were made (a study the stamp above did not catch -
                # one with a tag, or a later change of the space) would fail every trial, so the study is archived
                # and started fresh here as well (2026-12-22, src/HyperoptRunner.stored_trials_fit).
                designPoints, designDistributions = design_for(model_type, dataset_name, n_trials, scoreAim, searchRanges)
                misfit = stored_trials_fit(study, designDistributions)
                if misfit:
                    print(f"{studyKey}: its stored trials cannot take this search ({misfit}) - starting the study fresh")
                    sarchive.ensure(studyKey, STORAGE, {"": sarchive.stamp_now()}, tuner="deeplearning", game=dataset_name,
                                    row=model_type, aim=scoreAim, tag=studyTag, result_file=resultFile)
                    study = optuna.create_study(direction='maximize', storage=STORAGE, study_name=studyKey,
                                                load_if_exists=True, pruner=study.pruner)
                # Trials left RUNNING by a killed run (Ctrl+C, OOM, reboot).
                fail_stale_running_trials(study)

                # A (resume): the trials the study had before this run, recorded
                # the first time the run opened it, and how many it still needs.
                if forget_removed_trials(runMarker, studyKey, [t.number for t in study.get_trials(deepcopy=False)]):
                    print(f"{studyKey}: the study was removed since this run began - its trials are counted from now")
                known = dlt.known_trials(runFolder, runMarker, studyKey,
                                         [t.number for t in study.get_trials(deepcopy=False)])
                remaining = dlt.remaining_trials(
                    [(t.number, t.state.name) for t in study.get_trials(deepcopy=False)], known, n_trials)
                print(f"{studyKey}: {n_trials - remaining} of {n_trials} trials done in this run, {remaining} to go")

                # Run the automatic tuning process. catch: a single failed
                # trial (e.g. a GPU-OOM on an oversized lstmUnits/tcnUnits
                # combination - observed 2026-08-19 on pick3, where trial 0
                # OOMing killed the entire study) is recorded as a FAILED
                # trial and the study moves on to the next suggestion instead
                # of aborting the whole game.
                def reportTrial(study, trial, studyKey=studyKey, known=known):
                    try:
                        dlt.write_result(resultFile, studyKey, progress=dlt.trial_progress(
                            study.get_trials(deepcopy=False), known))
                    except Exception as e:  # the page's view only: never stops the study
                        print(f"{studyKey}: could not write the result file ({e})")

                if resultFile:
                    reportTrial(study, None)
                if remaining:
                    # The fixed design (2026-12-22): this run's trials are the same points every run, queued instead
                    # of sampled - a configuration is scored on new draws run after run. A resumed run queues only
                    # the points it has not finished.
                    queued = enqueue_design(study, designPoints, dlt.study_name(dataset_name, model_type, scoreAim), known)
                    print(f"{studyKey}: {queued} of the fixed design's {len(designPoints)} points queued")
                    if queued:
                        study.optimize(objective, n_trials=queued, catch=(Exception,),
                                       callbacks=[reportTrial] if resultFile else None)
                if resultFile:
                    dlt.write_result(resultFile, studyKey, status="gate" if gateEnabled else "writing", current=None)

                # Champion/challenger (src/TuningGate.py, 6 Nov 2026): this run's
                # best completed trial is written only if it beats the served
                # parameters and Predictor.py's defaults - both trained and scored
                # here on the same days with the same budget - by gateSeMargin of
                # its own standard errors; the defaults are served back when they
                # score above the served ones. Never study.best_params: older
                # trials (other budgets, other days) are sampler history only.
                displayName = MODEL_DISPLAY_NAMES[model_type]

                def evaluateReference(params, role, objective=objective, studyKey=studyKey):
                    print(f"{studyKey}: scoring the {role} (a full trial, never pruned)")
                    currentRun["role"] = role
                    reference = ReferenceTrial(dict(params))
                    try:
                        value = objective(reference)
                    except optuna.TrialPruned:
                        print(f"{studyKey}: the {role} timed out - it cannot block")
                        return None, None
                    except Exception as e:
                        print(f"{studyKey}: the {role} could not be scored ({e}) - it cannot block")
                        return None, None
                    return value, reference.user_attrs.get("tuning")

                outcome = challenge(
                    study, known, objective, existingData,
                    make_defaults(dlt.predictor_defaults(MODEL_PARAM_PREFIX.get(model_type), existingData), existingData),
                    timeout_seconds=TRIAL_TIMEOUT_SECONDS, label=studyKey, enabled=gateEnabled,
                    window_days=daysToRebuild, evaluate=evaluateReference, se_margin=gateSeMargin,
                    revert_margin=dlt.GATE_REVERT_MARGIN, variety=True,
                    variety_rule=tres.variety_rule(varietyLine, "windows"),
                    # 2026-12-23: the margin's selection term counts the fixed design's points - what this run's
                    # best trial was picked from - and the record is found under the row's own name
                    n_trials=len(designPoints), row=displayName)
                # every trial this run unscored for too few validation windows (21 Dec 2026): the gate's 'kept'
                # says why (src/DeepLearningTuning.study_few_windows_reason)
                fewWindows = dlt.study_few_windows_reason(study.get_trials(deepcopy=False), known)
                if fewWindows and outcome["params"] is None and outcome.get("trial") is None:
                    outcome["reason"] = outcome["record"]["reason"] = f"{fewWindows}: no trial could be scored"
                    outcome["summary"] = f"  {studyKey}: {outcome['reason']} - parameters kept"
                print(outcome["summary"])
                outcome["record"]["lockbox"] = dlt.LOCKBOX_NOTE
                outcome["record"]["train_seconds"] = trainSeconds or None
                outcome["record"]["aim"] = scoreAim
                outcome["record"]["loss_tolerance"] = lossTolerance if scoreAim == "variety" else None
                challengerParams = None
                if outcome.get("trial") is not None:
                    try:
                        challengerParams = dict(study.trials[outcome["trial"]].params)
                    except Exception:
                        challengerParams = None
                # The planted positive control (2026-12-22): can the settings this study would write see a planted
                # signal at all? On the record, and on the result file for the Hyperopts page; it blocks nothing.
                plantedTarget, plantedOf = planted_target(outcome, challengerParams)
                if plantedMode != "off" and plantedTarget:
                    currentRun["role"] = "planted control"
                    plantedWhat = "the gate's result" if plantedOf == "gate" else "this run's best trial"
                    print(f"{studyKey}: the planted control of {plantedWhat} ({plantedMode})")
                plantedRecord = planted_control_of(model_type, dataset_name, existingData, plantedTarget, plantedOf,
                                                   plantedMode, trainSeconds)
                outcome["record"].update(planted_fields(
                    plantedRecord, plantedOf, (existingData.get("tuningGate") or {}).get(displayName), existingData))
                if plantedRecord is not None:
                    print(f"  {studyKey}: planted control - {plantedRecord.get('label') or plantedRecord.get('status')}")
                existingData.setdefault("tuningGate", {})[displayName] = outcome["record"]
                if outcome["params"] is not None:
                    existingData.update(outcome["params"])
                if resultFile:
                    dlt.write_result(resultFile, studyKey, status="done", current=None, decision=outcome["decision"],
                                     reason=outcome["reason"], params=outcome["params"], challengerParams=challengerParams,
                                     planted=plantedRecord,
                                     record=outcome["record"], summary=outcome["summary"],
                                     progress=dlt.trial_progress(study.get_trials(deepcopy=False), known),
                                     finishedAt=datetime.now(timezone.utc).isoformat(timespec="seconds"))

                # B: written and committed now, not at the end of the run
                with open(jsonBestParamsFilePath, "w+") as outfile:
                    json.dump(existingData, outfile, indent=4)
                dlt.mark_done(runFolder, runMarker, studyKey)
                if pushToGit:
                    try:
                        helpers.git_push(commit_message=f"Deep learning hyperopt: {studyKey} {outcome['decision']}")
                    except Exception as e:
                        print(f"Could not commit {studyKey}: {e} - the file is written, the end of the run tries again")

                clearFolder(os.path.join(path, "data", "hyperOptCache", f"{dataset_name}"))
                clearFolder(os.path.join(path, "data", "hyperOptCache", "models", model_type))

            except Exception as e:
                print(f"Failed to Hyperopt {dataset_name.capitalize()}: {e}")
                try:
                    dlt.write_result(resultFile, studyNameOf(dataset_name, model_type), status="failed", current=None, error=str(e)[:500])
                except Exception:
                    pass

    try:
        for filename in os.listdir(os.getcwd()):
            if 'wget' in filename:
                file_path = os.path.join(os.getcwd(), filename)
                if os.path.isfile(file_path):
                    os.remove(file_path)
                    print(f"Deleted: {file_path}")
    except Exception as e:
        print("Failed to cleanup folder")

    if all(key in runMarker["done"] for key in studyKeys):
        dlt.finish_run(runFolder, runMarker)
    else:
        print("Studies not finished (see the errors above): "
              + ", ".join(key for key in studyKeys if key not in runMarker["done"])
              + " - the same command runs only those")

    try:
        if pushToGit:
            helpers.git_push(commit_message="Saving latest deep learning hyperopt")
    except Exception as e:
        print("Failed to push latest predictions:", e)
    finally:
        remove_lock()  # Ensure the lock is removed even if an error occurs
    

    
