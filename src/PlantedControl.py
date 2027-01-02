"""
The planted positive control of the deep-learning rows (2026-12-22, audit findings dl-core-and-fixes-1 and -2).

Why. Every deep-learning row reads 'counts-only' on the real draws, and that label cannot tell 'nothing to learn'
from 'cannot learn at these settings': pick3's UnifiedLstmTcn at its served settings (window 60) and the TCN and the
two unified rows at the code defaults (window 20) read a history with a strong planted dependency - each position's
next digit is the previous one plus 1 with probability 0.5 - exactly as they read the real draws: counts-only, one
ticket on every validation window. The same row at window 10 learns it in under 30 epochs. A tuner that minimises
the validation loss on a draw without signal picks the most regularised, most input-blind settings, and nothing
checked that the chosen row could still see a signal.

What this is. A reusable instrument:

  planted_history()  seeded histories with a KNOWN dependency, in the shape of a game:
      lag1   next value at a position = the previous value at that position + 1 (wrapping), with probability rho,
             else uniform (set shapes: each number of the previous draw is carried as number + 1 with probability rho)
      cross  next value at position p = the previous value at position p + 1 (the neighbouring column), with
             probability rho, else uniform (positional shapes only)
      lag5   next value at a position = the value five draws back at that position + 1, with probability rho, else
             uniform (positional shapes only; 25 Dec 2026)
      special  the main numbers fair, each special number = one of the previous draw's + 1 (wrapping) with probability
             rho, else fair (the games with special numbers only, SPECIAL_SHAPES; 2026-12-29)
      null   fair: independent uniform draws - the row must NOT read 'learns' on it
  run_control()      trains a row class at one configuration on those histories the way the daily run does - a fresh
      start, then warm-started days with a fresh optimiser, each run capped at the schedule's epochs (and seconds) -
      through the row's own run(), and reads the row's own learning check (src/LearningCheck.py) on the last day.
      Each (plant, strength, seed) is one child process, so nothing of TensorFlow stays in the caller.
  summary() / label()  pass or fail per strength, the weakest strength seen, and the words the pages show:
      'blind at these settings' when the strongest plant fails.
  write_history()    a history as the game's year files, for anything that reads a folder the way the pipeline does
      (2 Jan 2027): the folder's own year files go first, every column of the game is there (fair bonus and special
      numbers behind main numbers that come alone), and `upto` cuts a history at an origin without moving a date.
      The control's own runs keep the files they always had (control_folder).

The rule (decided 2026-12-22). A cell - one plant at one strength - passes when the learning check reads 'learns' on
the last day in at least two thirds of the seeds (2 of 3). The ladder runs the lag-1 plant at rho 0.5, then 0.2,
then 0.1, and stops at the first strength that fails: the weakest strength seen is the last one that passed. A
configuration that fails the strongest plant is blind: its 'counts-only' on the real draws is no evidence about the
draws. A configuration that passes says only that it can see a dependency of that kind and size; the real draws may
hold another kind (mode full also plants cross, lag5 and special, each reported on its own: none decides 'blind'), and a
pass at rho 0.1 (0.037 nats per position on ten classes) is still far above anything a
lottery draw could hold.

On the set games (2026-12-28) the learning check's loss does not show what a row reads: rows trained on made-up Keno and
Lotto draws with a strong rule all read 'counts-only'. A seed there sees the plant when the check reads 'learns' OR its
second reading passes (src/LearningCheck.py inputReading: the numbers the row leans towards are the ones drawn, z above
3), and `learns` in a cell counts those seeds; `byReading` says how many of them only the second reading saw. A row whose
network on the set games is another one than on the positional ones is checked there on the game's own shape - its own
number of balls and draws - and no longer left out. Which rows those are is read from their code: a module that carries
a reader mark (READER_METHOD, or the GNN's GRAPH_METHOD) reads a set game's draw as a set of numbers. The LSTM rows carry none:
one network on every game, checked on the Pick3 shape as before.

The special numbers (2026-12-29). EuroMillions' stars, EuroDreams' dream number, VikingLotto's viking and Joker+'s sign have
their own output head, and no plant above reaches it: a control that passes says nothing of a rule there. The plant
'special' does, on the game's own shape with its own special pool, for every row - the LSTM rows too, whose other plants
run on the Pick3 shape. The row is configured as Predictor.py does (the special column count, the head's own classes, and on
VikingLotto the special era: the draws of before 9 June 2021 carry no special target). A seed sees it when the check of the
special head passes (src/LearningCheck.py specialReading) or the verdict is 'learns'. Mode full runs it last; --plant
special runs it alone.

The reader's words (25 Dec 2026). Beside rho every record says what the row was shown to see as a share of the draws:
the planted value comes with chance rho + (1 - rho) / K, against 1 / K without a plant - 'sees a digit that follows the
previous one 28% of the time instead of 10%, not 19%'. The first number is the weakest strength that passed, the last
the strongest that failed. 'follows' is one kind of pattern; the words say nothing about another kind. On a set shape: how
often a number comes that is one higher than one of the draw before (follow_share).

The schedule, and what stands in for the 240 s budget. Production trains every row for 240 s on its GPU, which is a
median 51 epochs on pick3 and 67 on Joker+ (the predictor logs, 22 Dec 2026). The control runs on the CPU here, where
240 s buys a different number of epochs, so its verdict would depend on the machine. It caps each run at EPOCHS (60)
epochs instead - the same on every machine - and takes the seconds as a second, optional cap (the tuner on the GPU
worker passes its own --train-seconds, since it trains there as its trials do). What ended each run is on the record
(epochs per day).

The validation share. The control always holds back 20% of the planted draws: the learning check can only say
'learns' on held-out windows. A row served with validation share 0 is therefore checked at 0.2, and the record says so.

    python3 -m src.PlantedControl                 self-check (no TensorFlow, in npm test)
    python3 -m src.PlantedControl --train-check   trains two small rows on a planted and a fair history (CPU, ~2 min)
    python3 -m src.PlantedControl --game pick3 --model unified_lstm_tcn_model [--set windowSize=10 ...]
                                                  (or --row "UnifiedLstmTcn Model", the row's name on the pages; a
                                                  boosting row's name runs its own control, src/BoostingBase.py)
                                                  the control on the served settings of a row (bestParams with the
                                                  manual overrides in place), printed; --out writes the record to a file;
                                                  --record keeps the verdict for the pages (config/plantedControls.json)
    python3 -m src.PlantedControl --game eurodreams --plant special [--model ...] [--record]
                                                  the plant in the special numbers alone; --record adds it to the row's
                                                  hand-run control when that is current, and else keeps nothing
    python3 -m src.PlantedControl --game pick3 --record [--budget 7200] [--mode full]
                                                  every deep-learning row the game serves, one after the other (--all
                                                  says the same); a row whose control is still current for the served
                                                  settings is skipped, and no new row starts after --budget seconds. The
                                                  rows with a recurrent layer run last (RUN_LAST): on the CPU an LSTM
                                                  row took about two hours on pick3, a whole budget before any quicker
                                                  row had started
"""
import argparse
import contextlib
import datetime
import hashlib
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time

VERSION = 1
# the lag-1 plant's strengths, strongest first (the ladder's order)
STRENGTHS = (0.5, 0.2, 0.1)
SEEDS = (1, 2, 3)
# a cell passes when this share of its seeds reads 'learns' on the last day (2 of 3)
PASS_SHARE = 2.0 / 3.0
# the schedule: a fresh day and one warm-started day, each capped at EPOCHS epochs (see the module text)
DAYS = 2
EPOCHS = 60
VALIDATION_SHARE = 0.2
MODES = ("strongest", "ladder", "full")
BLIND_LABEL = "blind at these settings"
# the lag5 plant's distance in draws, and the plants reported on their own in mode full (in the order they run)
FAR = 5
OWN_PLANTS = ("cross", "lag5")
# the plant in the special numbers alone (2026-12-29), reported on its own as well; it has its own shapes (SPECIAL_SHAPES)
SPECIAL = "special"

# The version of a row's CODE, for the rows whose network changed since the first controls (25 Dec 2026). The settings
# alone do not say that: a control made with the old network would stay current under the new one. A record carries the
# version it ran at among its settings (served_keys, key CODE_KEY) and one with another version, or without the one
# named here, is not current. A row that is not listed has not changed since; a change to a row's network, loss or
# training that can move what it sees gets the day's date here and in hyperopts.js PLANTED_CODE.
# The version is the mark the row's own module carries (module_mark, 2026-12-28): one place to change, not two.
MARKS = ("READER_METHOD", "GRAPH_METHOD")
CODE_KEY = "codeVersion"

# The shapes a history is planted in. positional: `positions` columns, each drawn from `classes` values starting at
# `first` (pick3; joker6 is Joker+'s six digits without its sign column). set: `positions` distinct numbers of
# `classes`, stored ascending as the lottery's year files are (lotto without its bonus). draws: ten years of the game.
SHAPES = {
    "pick3": {"kind": "positional", "positions": 3, "classes": 10, "first": 0, "draws": 3607, "every": 1, "name": "pick3"},
    "joker6": {"kind": "positional", "positions": 6, "classes": 10, "first": 0, "draws": 3607, "every": 1, "name": "pick3"},
    "lotto6": {"kind": "set", "positions": 6, "classes": 45, "first": 1, "draws": 1040, "every": 3.5, "name": "lotto"},
    # the set games at their own size (2026-12-28): the main numbers, and the draws a row reads at ten years of history -
    # EuroDreams and Vikinglotto have fewer, and so few validation windows
    "keno": {"kind": "set", "positions": 20, "classes": 70, "first": 1, "draws": 3600, "every": 1, "name": "keno"},
    "lotto": {"kind": "set", "positions": 6, "classes": 45, "first": 1, "draws": 1040, "every": 3.5, "name": "lotto"},
    "euromillions": {"kind": "set", "positions": 5, "classes": 50, "first": 1, "draws": 1040, "every": 3.5, "name": "euromillions"},
    "eurodreams": {"kind": "set", "positions": 6, "classes": 40, "first": 1, "draws": 328, "every": 3.5, "name": "eurodreams"},
    "vikinglotto": {"kind": "set", "positions": 6, "classes": 48, "first": 1, "draws": 318, "every": 7, "name": "vikinglotto"},
}
SET_GAMES = ("lotto", "euromillions", "eurodreams", "vikinglotto", "keno")
# The games with special numbers, for the plant in those alone (2026-12-29): the game's own main numbers and history with the
# special column(s) behind them - how many, of how many values, the first value, their names in the year file's header and
# what a reader calls one (Helpers.SPECIAL_COLUMN_COUNTS and special_rule_labels; the self-check holds the numbers against
# them). Joker+'s sign is written as its code 0-11, which the loader takes as it takes the name.
SPECIAL_SHAPES = {
    "euromillions": {**SHAPES["euromillions"], "specials": 2, "specialClasses": 12, "specialFirst": 1, "columns": ("Ster 1", "Ster 2"), "special": "star"},
    "eurodreams": {**SHAPES["eurodreams"], "specials": 1, "specialClasses": 5, "specialFirst": 1, "columns": ("DreamNumber",), "special": "dream number"},
    "vikinglotto": {**SHAPES["vikinglotto"], "specials": 1, "specialClasses": 5, "specialFirst": 1, "columns": ("Viking",), "special": "Viking number"},
    "jokerplus": {**SHAPES["joker6"], "name": "jokerplus", "specials": 1, "specialClasses": 12, "specialFirst": 0, "columns": ("Sterrenbeeld",), "special": "zodiac sign"},
}

# model type -> (module, class, display name, bestParams prefix or None for the LSTM's bare keys, smoothed twin)
ROWS = {
    "lstm_model": ("LSTM", "LSTMModel", "LSTM Base Model", None, False),
    "lstm_smoothed_model": ("LSTM", "LSTMModel", "LSTM Smoothed Model", None, True),
    "tcn_model": ("TCN", "TCNModel", "TCN Base Model", "tcn", False),
    "unified_lstm_tcn_model": ("UnifiedLstmTcn", "UnifiedLstmTcnModel", "UnifiedLstmTcn Model", "unifiedLstmTcn", False),
    "unified_lstm_gru_tcn_model": ("UnifiedLstmGruTcn", "UnifiedLstmGruTcnModel", "UnifiedLstmGruTcn Model", "unifiedLstmGruTcn", False),
    "transformer_model": ("TransformerModel", "TransformerModel", "Transformer Model", "transformer", False),
    "gnn_model": ("GNN", "GNNModel", "GNN Model", "gnn", False),
    "autoencoder_model": ("AutoencoderAnomaly", "AutoencoderAnomaly", "Autoencoder Model", "autoencoder", False),
}
DISPLAY = {model_type: row[2] for model_type, row in ROWS.items()}


def module_mark(module):
    """The date of a row module's way of reading a draw (MARKS, a line of its source), or None. Read from the text: the
    module itself would load TensorFlow."""
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{module}.py")) as handle:
        for line in handle:
            name, _, value = line.partition(" = ")
            if name in MARKS:
                return value.strip().strip("\"'")
    return None


ROW_CODE = {model_type: mark for model_type, mark in ((m, module_mark(row[0])) for m, row in ROWS.items()) if mark}
# Rows whose network on the set games is another one than on the positional shapes: the ones with a mark (2026-12-28). It
# reads all main numbers through one table and scores the numbers themselves (src/DrawEmbedding.py, src/GNN.py), so a
# control on Pick3-shaped draws does not speak for it there: it is checked on the game's own shape. hyperopts.js
# PLANTED_SET_NETWORK says the same to the pages
SET_NETWORK = tuple(ROW_CODE)

# The shape a game's rows are checked on (shape_for). Only shapes on which row classes were shown to learn the strong
# plant are listed - a 'blind' on a shape no row can pass would say nothing. pick3: all eight rows pass at some
# settings. joker6 (2026-12-23): all seven classes pass there at a setting that passes on pick3 (3 of 3 seeds each;
# the Autoencoder at window 4, it is blind there at window 12). The set games have their own shape for the rows that are
# another network there (SET_NETWORK, 2026-12-28); until then none was listed, since on a Lotto shape the learning check's
# margin (0.09 to 0.16 nats) is wider than what the rows gain on the plant (0.07 at most) and nothing read 'learns' -
# the second reading shows it. Every other row of a game without a shape is checked on the pick3 shape: that
# still says whether these settings (learning rate, regularisation, window, sizes) can see a positional dependency.
GAME_SHAPES = {"pick3": "pick3", "jokerplus": "joker6"}


def shape_for(game, model_type=None):
    if model_type in SET_NETWORK and game in SET_GAMES:
        return game
    return GAME_SHAPES.get(game, "pick3")

# tuner parameter name (the unprefixed names of HyperoptDeepLearning's suggest_*_params) -> the row classes' setters;
# a setter a class does not have is passed over, as Predictor.configureUnifiedModel does
SETTERS = {
    "batchSize": ("setBatchSize",), "dropout": ("setDropout",), "l2Regularization": ("setL2Regularization",),
    "earlyStopPatience": ("setEarlyStopPatience",),
    "reduceLearningRatePatience": ("setReduceLearningRatePatience", "setReduceLearningRatePAience"),
    "reduceLearningRateFactor": ("setReducedLearningRateFactor",), "learningRate": ("setLearningRate",),
    "labelSmoothing": ("setLabelSmoothing",), "lstmUnits": ("setLstmUnits",), "tcnUnits": ("setTcnUnits",),
    "numTcnLayers": ("setNumTcnLayers",), "gruUnits": ("setGruUnits",), "dModel": ("setDModel",),
    "numLayers": ("setNumLayers",), "ffnFactor": ("setFfnFactor",), "gcnUnits": ("setGcnUnits",),
    "numGcnLayers": ("setNumGcnLayers",), "embeddingDim": ("setEmbeddingDim",), "decay": ("setDecay",),
    "latentDim": ("setLatentDim",), "encoderUnits": ("setEncoderUnits",), "numEncoderLayers": ("setNumEncoderLayers",),
    "numHeads": ("setNumHeads",), "keyDim": ("setKeyDim",), "lstm_units": ("setNumberOfLstmUnits",),
}
# what the control sets itself, whatever the configuration says
_OWN = ("epochs", "yearsOfHistory", "validationShare", "windowSize")


# --- the planted histories ---------------------------------------------------------------------------------------

def achievable_gain(classes, rho):
    """Nats per position by which the true conditional distribution of the lag-1 (or cross) plant beats the uniform
    counts on a positional shape: log K minus the entropy of {successor: rho + (1 - rho) / K, the others
    (1 - rho) / K}. 0.626 at rho 0.5, 0.128 at 0.2 and 0.037 at 0.1 on ten classes."""
    k = int(classes)
    rho = float(rho)
    if rho <= 0:
        return 0.0
    top = rho + (1.0 - rho) / k
    rest = (1.0 - rho) / k
    entropy = -top * math.log(top) - ((k - 1) * rest * math.log(rest) if rest > 0 else 0.0)
    return math.log(k) - entropy


def planted_history(shape, plant="lag1", rho=0.5, seed=1, draws=None):
    """
    The draws of one planted history, oldest first: an int array (draws, positions). `shape` is a SHAPES name or a
    dict of its fields. The same (shape, plant, rho, seed) always gives the same history. Plant special (2026-12-29): a
    SPECIAL_SHAPES shape, the special columns behind the main ones; its main numbers are the null's of the same seed.
    """
    import numpy as np
    if plant == SPECIAL:
        return _special_history(shape, rho, seed, draws)
    s = dict(SHAPES[shape]) if isinstance(shape, str) else dict(shape)
    n = int(draws or s["draws"])
    positions, classes, first = int(s["positions"]), int(s["classes"]), int(s["first"])
    if plant not in ("lag1", "cross", "null", "lag5"):
        raise ValueError(f"unknown plant {plant!r}")
    rho = 0.0 if plant == "null" else float(rho)
    rng = np.random.default_rng([int(seed), {"lag1": 1, "cross": 2, "null": 3, "lag5": 4}[plant], int(round(rho * 1000)), positions, classes])
    out = np.zeros((n, positions), dtype=int)
    if s["kind"] == "set":
        if plant in OWN_PLANTS:
            raise ValueError(f"the {plant} plant is defined on positional shapes only")
        previous = np.sort(rng.choice(classes, size=positions, replace=False))
        out[0] = previous
        for t in range(1, n):
            carried = {int((v + 1) % classes) for v in previous if rng.random() < rho}
            free = [v for v in rng.permutation(classes) if int(v) not in carried]
            draw = sorted(list(carried) + [int(v) for v in free[:positions - len(carried)]])
            previous = np.array(draw)
            out[t] = previous
        return out + first
    out[0] = rng.integers(0, classes, size=positions)
    for t in range(1, n):
        follow = rng.random(positions) < rho
        fair = rng.integers(0, classes, size=positions)
        if plant == "cross":
            planted = np.roll(out[t - 1], -1)          # position p reads the previous draw's position p + 1
        elif plant == "lag5":
            planted = (out[t - FAR] + 1) % classes if t >= FAR else fair     # the first five draws have nothing to follow
        else:
            planted = (out[t - 1] + 1) % classes
        out[t] = np.where(follow, planted, fair)
    return out + first


def _carry(rng, previous, classes, rho):
    """The next set of distinct values: each of `previous` comes back one higher (wrapping) with probability rho, the
    places left are filled fairly from the other values."""
    carried = {int((v + 1) % classes) for v in previous if rng.random() < rho}
    free = [int(v) for v in rng.permutation(classes) if int(v) not in carried]
    return sorted(list(carried) + free[:len(previous) - len(carried)])


def _special_history(shape, rho, seed, draws=None):
    """planted_history's plant special (2026-12-29): fair main numbers, the rule in the special ones."""
    import numpy as np
    s = dict(SPECIAL_SHAPES[shape]) if isinstance(shape, str) else dict(shape)
    if not s.get("specials"):
        raise ValueError(f"the {SPECIAL} plant needs a shape with special numbers ({', '.join(SPECIAL_SHAPES)})")
    main = planted_history(s, "null", 0.0, seed, draws)
    count, classes = int(s["specials"]), int(s["specialClasses"])
    rng = np.random.default_rng([int(seed), 5, int(round(float(rho) * 1000)), count, classes])
    rows = [sorted(int(v) for v in rng.choice(classes, size=count, replace=False))]
    while len(rows) < len(main):
        rows.append(_carry(rng, rows[-1], classes, float(rho)))
    return np.concatenate([main, np.array(rows, dtype=int) + int(s["specialFirst"])], axis=1)


def chance_of(rho, classes):
    """How often the planted value comes at strength rho: rho + (1 - rho) / K; 1 / K without a plant (rho 0)."""
    return float(rho) + (1.0 - float(rho)) / int(classes)


def follow_share(shape, rho):
    """The same in the words of a shape (2026-12-28). On a set: how often a number comes that is one higher than one of
    the draw before - carried with probability rho, else drawn with the others for the places the carried ones leave."""
    s = SHAPES[shape] if isinstance(shape, str) else shape
    if s["kind"] == "positional":
        return chance_of(rho, s["classes"])
    k, n, rho = int(s["positions"]), int(s["classes"]), float(rho)
    others = sum(math.comb(k - 1, c) * rho ** c * (1.0 - rho) ** (k - 1 - c) * (k - c) / (n - c) for c in range(k))
    return rho + (1.0 - rho) * others


def special_part(shape):
    """The special numbers of a SPECIAL_SHAPES shape as a shape of their own: what follow_share reads."""
    s = SPECIAL_SHAPES[shape] if isinstance(shape, str) else shape
    return {"kind": "set", "positions": int(s["specials"]), "classes": int(s["specialClasses"])}


def special_shape(game):
    """The shape a game's rows are checked on with the plant in the special numbers, None for a game without them."""
    return game if game in SPECIAL_SHAPES else None


def successor(shape, plant, last):
    """The planted successor per position of the draw `last` it follows - the newest one, for lag5 the one five draws
    before the draw to come (positional shapes; None for a set shape or the null)."""
    s = dict(SHAPES[shape]) if isinstance(shape, str) else dict(shape)
    if s["kind"] != "positional" or plant not in ("lag1", "cross", "lag5"):
        return None
    values = [int(v) - int(s["first"]) for v in last]
    if plant == "cross":
        return [values[(p + 1) % len(values)] + int(s["first"]) for p in range(len(values))]
    return [(v + 1) % int(s["classes"]) + int(s["first"]) for v in values]


# The last draw of a history written without `end`
LAST_DAY = datetime.date(2026, 12, 21)
# The trailing column a game's year files carry that is no special number: Lotto's bonus, drawn from the numbers left
# after the six and cut off again by the game's own column cut (GAME_CONFIG skip_last_columns) (2 Jan 2027)
BONUS_COLUMNS = {"lotto": ("Bonus",)}


def game_columns(game):
    """(the main numbers of a draw, the names of the columns behind them) in the year files of a lottery game, None
    for a name that is no game's (2 Jan 2027). Read from the shapes, so there is one table; the self-check holds it
    against the tuner's GAME_CONFIG and the real files' headers."""
    if game in SPECIAL_SHAPES:
        return int(SPECIAL_SHAPES[game]["positions"]), tuple(SPECIAL_SHAPES[game]["columns"])
    if game in SHAPES and SHAPES[game].get("name") == game:
        return int(SHAPES[game]["positions"]), tuple(BONUS_COLUMNS.get(game, ()))
    return None


def history_days(count, shape, end=None):
    """The dates of a history of `count` draws in a shape, oldest first, the last one `end` (2 Jan 2027: taken out of
    write_history, which dates its files with it as before). A replay reads the date of an origin here: draw t of a
    history written whole is history_days(len(history), shape)[t], also in a file cut with `upto`."""
    s = dict(SHAPES[shape]) if isinstance(shape, str) else dict(shape)
    end = end or LAST_DAY
    return [end - datetime.timedelta(days=int(round((count - 1 - t) * float(s.get("every", 1))))) for t in range(count)]


def _fair_trailing(game, mains, seed=None):
    """
    The fair columns behind the main numbers of `mains` (oldest first), one list per draw: the bonus and the special
    numbers under the game's rules of today, drawn by the controls' own generator (src/ControlHistories.synthetic_extra,
    with its ranges - trailing_ranges: today's special range on every date, as the synthetic control has it). One
    generator per history, drawn draw after draw from the oldest on, so the first N draws of a history get the same
    columns whether the history is written whole or cut. Without `seed` it is taken from the first draw: a history
    then always gets the same columns, and two histories only share them when they start with the same draw (give
    the history's own seed when that matters).
    """
    import numpy as np
    try:
        from src import ControlHistories as fair        # loaded only here: it brings the loader and the tuner's table
    except ImportError:  # run from src/
        import ControlHistories as fair
    cfg = fair.GAME_CONFIG[game]
    skip_last, special_count = int(cfg["skip_last_columns"]), int(cfg["special_column_count"])
    trailing = fair.trailing_ranges(game, [], cfg)
    rng = np.random.default_rng([20270102, skip_last, special_count] + ([int(seed)] if seed is not None else [int(v) for v in mains[0]]))
    return [fair.synthetic_extra(rng, cfg, [int(v) for v in main], trailing, special_count, skip_last) for main in mains]


def write_history(folder, draws, shape, end=None, complete=True, upto=None, seed=None):
    """
    The history as the game's year files (Datum;Nummer 1;..., newest first), the last draw dated `end`.

    The folder's year files of this game are removed first (2 Jan 2027): '<name>-gamedata-NL-*.csv' and nothing
    else. Until then a file of a year the new history does not reach stayed, and the loader - which reads every
    .csv of the folder - gave a history cut at an origin the draws after that origin (900 draws, then their first
    500: 855 loaded, 355 of them later than the origin) and a fair history the years of the planted one before it.

    complete (2 Jan 2027, the default): every column the game's own files have. Main numbers alone get the
    missing columns behind them, fair under today's rules (_fair_trailing: Lotto's bonus, the stars, the dream
    number, the viking, Joker+'s sign as its code; `seed` is theirs). The pipeline reads a game with the game's own
    column cut: on files of main numbers alone that cut took the LAST MAIN NUMBER(S) without a word - the highest
    one on Lotto, digit six on Joker+ (read as the sign), the last two on EuroMillions and the last one on
    EuroDreams and Vikinglotto, where the load of the special numbers then raised. A history that already carries
    the columns (the plant 'special') is written as it is; Pick3 and Keno have no such column and come out as
    before, byte for byte. A width that is neither is refused, and so is a shape that is not the game's own (joker6
    under Pick3's name). A refused call leaves the folder as it was.
    complete=False writes the draws as given, as every history was written until then. The control's own runs ask
    for it: they read the folder without the game's cut (_child), and their records must not move.

    upto: only the first `upto` draws, dated as in the whole history. The way to cut a history at an origin: given
    a shorter list instead, the last draw kept is dated `end` (or 21 Dec 2026), every origin gets the same newest
    date, and on a shape with half days between draws (3.5) an odd cut moves older draws by a day.
    """
    s = dict(SHAPES[shape]) if isinstance(shape, str) else dict(shape)
    name = s.get("name", "pick3")
    n = len(draws)
    kept = n if upto is None else int(upto)
    if not 1 <= kept <= n:
        raise ValueError(f"upto {upto} is not a draw count of a history of {n}")
    days = history_days(n, s, end)
    width = len(draws[0])
    added = None
    if complete:
        columns = game_columns(name)
        if columns is None or columns[0] != int(s["positions"]):
            raise ValueError(f"{name} with {s['positions']} main numbers is not a game's own shape: complete=False writes the draws as given")
        main, special = columns
        if width == main and special:
            added = _fair_trailing(name, [draws[t] for t in range(kept)], seed)
        elif width != main + len(special):
            raise ValueError(f"{width} columns are neither the {main} main numbers of {name} nor its {main + len(special)} columns")
    else:
        # the special columns behind the main ones, named as in the game's own files (2026-12-29)
        special = tuple(s["columns"]) if width == int(s["positions"]) + int(s.get("specials") or 0) and s.get("specials") else ()
        main = width - len(special)
    os.makedirs(folder, exist_ok=True)
    for stale in os.listdir(folder):
        if stale.startswith(f"{name}-gamedata-NL-") and stale.endswith(".csv"):
            os.remove(os.path.join(folder, stale))
    rows = {}
    for t in range(kept):
        rows.setdefault(days[t].year, []).append((days[t], list(draws[t]) + (added[t] if added else [])))
    header = "Datum;" + ";".join([f"Nummer {i + 1}" for i in range(main)] + list(special))
    for year, entries in rows.items():
        with open(os.path.join(folder, f"{name}-gamedata-NL-{year}.csv"), "w") as handle:
            handle.write(header + "\n")
            for day, values in reversed(entries):
                handle.write(f"{day.isoformat()};" + ";".join(str(int(v)) for v in values) + "\n")
    return folder


def control_folder(work, draws, shape):
    """
    The year files a control run trains on, under `work`. The folder carries the game's name: the loader reads the
    label range by it (Helpers.get_unique_labels). The draws are written as given (2 Jan 2027, complete=False): the
    row reads the folder without the game's column cut (_child: run(name, 0)), so the files hold the plant's own
    columns and nothing else - as in every control recorded so far, whose verdicts must not move. The self-check
    holds these files against the writer of before, byte for byte, on every shape.
    """
    s = dict(SHAPES[shape]) if isinstance(shape, str) else dict(shape)
    return write_history(os.path.join(work, s.get("name", "pick3")), draws, s, complete=False)


# --- the configuration ----------------------------------------------------------------------------------------------

def row_params(model_type, served, defaults=None):
    """
    The settings a row trains with, in the tuner's unprefixed names, from the served parameters (bestParams with the
    manual overrides in place): the row's own keys ("<prefix>_<name>", the LSTM rows' bare keys), the code default
    (src/DeepLearningTuning.predictor_defaults) for a key the file does not hold. Returns (params, the names that came
    from the code defaults).
    """
    try:
        from src import DeepLearningTuning as dlt
    except ImportError:  # run from src/
        import DeepLearningTuning as dlt
    served = served if isinstance(served, dict) else {}
    prefix = ROWS[model_type][3]
    table = defaults if defaults is not None else dlt.predictor_defaults(prefix, served)
    params, defaulted = {}, []
    for key, default in table.items():
        name = key[len(prefix) + 1:] if prefix else key
        if key in served:
            params[name] = served[key]
        else:
            params[name] = default
            if name in ROW_PARAMS[model_type]:      # only what the row reads: the shared table names every row's sizes
                defaulted.append(name)
    return params, sorted(defaulted)


# the settings each row class reads (its create_model / train_model), in the tuner's unprefixed names: what the control
# trains with, what its record keeps and what settings_key stamps. The LSTM rows read no l2Regularization, optimizer_type
# or bidirectional_lstm_units (src/LSTM.py, audit finding dl-core-and-fixes-5), and labelSmoothing only on LSTM Smoothed.
# epochs (2026-12-23): the control's own cap is EPOCHS, but a row served with fewer epochs (a manual value) is checked at
# those, and a control made before such a change goes stale.
_COMMON = ("epochs", "batchSize", "dropout", "l2Regularization", "earlyStopPatience", "reduceLearningRatePatience",
           "reduceLearningRateFactor", "learningRate", "windowSize", "labelSmoothing")
_LSTM_READ = ("epochs", "batchSize", "dropout", "earlyStopPatience", "reduceLearningRatePatience", "reduceLearningRateFactor",
              "learningRate", "windowSize", "lstm_units")
ROW_PARAMS = {
    "lstm_model": _LSTM_READ,
    "lstm_smoothed_model": _LSTM_READ + ("labelSmoothing",),
    "tcn_model": _COMMON + ("tcnUnits", "numTcnLayers", "numHeads", "keyDim"),
    "unified_lstm_tcn_model": _COMMON + ("lstmUnits", "tcnUnits", "numTcnLayers", "numHeads", "keyDim"),
    "unified_lstm_gru_tcn_model": _COMMON + ("lstmUnits", "gruUnits", "tcnUnits", "numTcnLayers", "numHeads", "keyDim"),
    "transformer_model": _COMMON + ("dModel", "numLayers", "numHeads", "keyDim", "ffnFactor"),
    "gnn_model": _COMMON + ("gcnUnits", "numGcnLayers", "embeddingDim", "decay"),
    "autoencoder_model": _COMMON + ("latentDim", "encoderUnits", "numEncoderLayers"),
}


def trained_settings(model_type, params):
    """The settings the control trains the row with: the ones the row class reads (ROW_PARAMS), nothing of the
    control's own (history, validation share). This is what the record keeps and what settings_key hashes."""
    return {name: params[name] for name in sorted(ROW_PARAMS[model_type]) if name in (params or {})}


def settings_key(model_type, params):
    """A short stamp of (row, trained settings, and the code version of a row that has one): two controls of the same
    row at the same settings share it."""
    code = [ROW_CODE[model_type]] if model_type in ROW_CODE else []
    text = json.dumps([model_type, trained_settings(model_type, params)] + code, sort_keys=True, default=str)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def served_keys(model_type, params):
    """The trained settings under their bestParams names ("<prefix>_<name>", bare for the LSTM rows): what a page
    compares with the served file to know whether the control still describes what is served. With them the version of
    the row's code, for a row that has one (ROW_CODE, 25 Dec 2026): it is what the control ran at as much as a setting."""
    prefix = ROWS[model_type][3]
    out = {(f"{prefix}_{name}" if prefix else name): value for name, value in trained_settings(model_type, params).items()}
    if model_type in ROW_CODE:
        out[CODE_KEY] = ROW_CODE[model_type]
    return out


def configure(model, model_type, params):
    """Sets the row's own settings on a row object; a parameter no setter exists for on this class is passed over."""
    for name, value in (params or {}).items():
        if name in _OWN and name != "windowSize":
            continue
        if name == "windowSize":
            model.setWindowSize(int(value))
            model.setPredictionWindowSize(int(value))
            continue
        for setter in SETTERS.get(name, ()):
            if hasattr(model, setter):
                getattr(model, setter)(value)
                break
    if ROWS[model_type][4]:
        model.setApplyLabelSmoothing(True)


# --- one run (the child) --------------------------------------------------------------------------------------------

def _child(spec_path):
    """Trains one (row, configuration, plant, strength, seed) over the schedule's days and writes the result file."""
    with open(spec_path) as handle:
        spec = json.load(handle)
    started = time.time()
    result = {"plant": spec["plant"], "rho": spec["rho"], "seed": spec["seed"], "days": [], "error": None}
    try:
        import importlib
        import numpy as np
        import tensorflow as tf
        threads = int(spec.get("threads") or 0)
        if threads > 0:
            tf.config.threading.set_inter_op_parallelism_threads(1)
            tf.config.threading.set_intra_op_parallelism_threads(threads)
        tf.keras.utils.set_random_seed(int(spec["seed"]))
        megabytes = os.environ.get("SP_GPU_MEMORY_MB")
        if megabytes and os.environ.get("CUDA_VISIBLE_DEVICES") != "-1":
            # the GPU worker's cap, as HyperoptDeepLearning.cap_gpu_memory sets it for its training children
            try:
                for gpu in tf.config.list_physical_devices("GPU"):
                    tf.config.set_logical_device_configuration(gpu, [tf.config.LogicalDeviceConfiguration(memory_limit=int(megabytes))])
            except RuntimeError:
                pass
        module_name, class_name = ROWS[spec["model"]][0], ROWS[spec["model"]][1]
        try:
            module = importlib.import_module(f"src.{module_name}")
        except ImportError:
            module = importlib.import_module(module_name)
        model = getattr(module, class_name)()
        shape = spec["shape"]
        s = dict(SHAPES[shape]) if isinstance(shape, str) else dict(shape)
        draws = planted_history(s, spec["plant"], spec["rho"], spec["seed"], spec.get("draws"))
        data = control_folder(spec["work"], draws, s)
        weights = os.path.join(spec["work"], "weights")
        os.makedirs(weights, exist_ok=True)
        model.setDataPath(data)
        model.setModelPath(weights)
        model.setLoadModelWeights(True)        # an empty folder on day 1, yesterday's weights after it: the daily run
        configure(model, spec["model"], trained_settings(spec["model"], spec["params"]))
        model.setEpochs(int(spec["epochs"]))
        model.setValidationShare(VALIDATION_SHARE)
        if hasattr(model, "setTrainSeconds"):
            model.setTrainSeconds(spec.get("trainSeconds") or None)
        epochs = []
        fit = model.train_model

        def counted(*args, **kwargs):
            history = fit(*args, **kwargs)
            epochs.append(len(history.history.get("loss", [])))
            return history
        model.train_model = counted
        # the special columns are modelled apart, as Predictor.py asks for them (2026-12-29)
        special = {"specialColumnCount": int(s["specials"])} if spec["plant"] == SPECIAL else {}
        days = int(spec["days"])
        raw = None
        for day in range(days):
            day_started = time.time()
            model.last_learning_check = None
            tf.keras.backend.clear_session()
            raw, _labels = model.run(s.get("name", "pick3"), 0, skipRows=days - 1 - day, **special)
            check = getattr(model, "last_learning_check", None) or {}
            result["days"].append({
                "verdict": check.get("verdict"), "excessLoss": check.get("excessLoss"), "valLoss": check.get("valLoss"),
                "baselineLoss": check.get("baselineLoss"), "margin": check.get("margin"),
                "sameTicket": check.get("sameTicket"), "windows": check.get("windows"), "spread": check.get("spread"),
                "inputReading": check.get("inputReading"), "specialReading": check.get("specialReading"),
                "epochs": epochs[-1] if len(epochs) > day else None, "seconds": round(time.time() - day_started, 1)})
        target = successor(s, spec["plant"], draws[-FAR] if spec["plant"] == "lag5" else draws[-1])
        if target is not None and raw is not None:
            raw = np.asarray(raw)
            first = int(s["first"])
            result["pSuccessor"] = round(float(np.mean([raw[p, target[p] - first] for p in range(len(target))])), 4)
            result["servedSuccessor"] = bool([int(v) + first for v in np.argmax(raw, axis=-1)] == target)
    except Exception as e:   # the control must never cost its caller: a failed run is a result that says so
        result["error"] = f"{type(e).__name__}: {e}"[:400]
    result["seconds"] = round(time.time() - started, 1)
    tmp = spec["result"] + ".tmp"
    with open(tmp, "w") as handle:
        json.dump(result, handle)
    os.replace(tmp, spec["result"])


def _spawn(spec, device, root, timeout):
    """One child process for one run; returns (Popen, spec). CPU: the child never sees a GPU."""
    os.makedirs(spec["work"], exist_ok=True)
    spec_path = os.path.join(spec["work"], "spec.json")
    with open(spec_path, "w") as handle:
        json.dump(spec, handle)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", TF_CPP_MIN_LOG_LEVEL="3", MPLBACKEND="Agg")
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    else:
        env.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
    log = open(os.path.join(spec["work"], "run.log"), "w")
    process = subprocess.Popen([sys.executable, "-m", "src.PlantedControl", "--child", spec_path], cwd=root, env=env,
                               stdout=log, stderr=subprocess.STDOUT)
    process._log = log
    process._deadline = time.time() + timeout
    return process


def run_cell(specs, device="cpu", jobs=1, root=None, timeout=3600):
    """Runs the specs (one per seed) `jobs` at a time and returns their results, in the specs' order."""
    root = root or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results = [None] * len(specs)
    waiting = list(enumerate(specs))
    running = []
    while waiting or running:
        while waiting and len(running) < max(1, int(jobs)):
            index, spec = waiting.pop(0)
            running.append((index, spec, _spawn(spec, device, root, timeout)))
        time.sleep(0.5)
        still = []
        for index, spec, process in running:
            code = process.poll()
            if code is None and time.time() > process._deadline:
                process.kill()
                process.wait()
                code = -9
            if code is None:
                still.append((index, spec, process))
                continue
            process._log.close()
            try:
                with open(spec["result"]) as handle:
                    results[index] = json.load(handle)
            except (OSError, ValueError):
                results[index] = {"plant": spec["plant"], "rho": spec["rho"], "seed": spec["seed"], "days": [],
                                  "error": f"the run ended without a result (exit {code}; {os.path.join(spec['work'], 'run.log')})"}
        running = still
    return results


# --- the verdicts ----------------------------------------------------------------------------------------------------

def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def needed(seeds):
    """How many of `seeds` seeds must see the plant for a cell to pass (2 of 3, 4 of 5, 1 of 1)."""
    return max(1, int(math.ceil(PASS_SHARE * int(seeds) - 1e-9)))


def cell_verdict(plant, rho, runs, classes=None, positional=True):
    """
    One cell from its runs (one per seed): how many seeds saw the plant on the last day - the learning check read 'learns',
    or on a set shape its second reading passed (2026-12-28), for the plant special the reading of the special head
    (2026-12-29) and never the main numbers' - whether that passes, and the learning check's numbers. recovered: the share of the plant's achievable gain the row got on its validation
    windows (minus the mean excess loss over the achievable nats; positional shapes), None when it cannot be said.
    """
    runs = [r for r in (runs or []) if isinstance(r, dict)]
    last = [(r.get("days") or [{}])[-1] if not r.get("error") and r.get("days") else {} for r in runs]
    key = "specialReading" if plant == SPECIAL else "inputReading"
    reading = [d.get(key) if isinstance(d.get(key), dict) else {} for d in last]
    only_read = sum(1 for d, r in zip(last, reading) if r.get("reads") is True and d.get("verdict") != "learns")
    learns = sum(1 for d in last if d.get("verdict") == "learns") + only_read
    excess = [d.get("excessLoss") for d in last]
    finite = [float(v) for v in excess if _finite(v)]
    gain = achievable_gain(classes, rho) if (classes and positional and plant in ("lag1", "cross", "lag5")) else None
    out = {
        "plant": plant, "rho": float(rho), "seeds": len(runs), "learns": learns,
        "passed": bool(runs) and learns >= needed(len(runs)),
        "excessLoss": [round(float(v), 5) if _finite(v) else None for v in excess],
        "sameTicket": [d.get("sameTicket") for d in last],
        "epochs": [[d.get("epochs") for d in (r.get("days") or [])] for r in runs],
        "pSuccessor": [r.get("pSuccessor") for r in runs],
        "errors": [r.get("error") for r in runs if r.get("error")],
        "seconds": round(sum(float(r.get("seconds") or 0) for r in runs), 1),
    }
    if not positional or plant == SPECIAL:
        out["byReading"] = only_read
        out["readingZ"] = [r.get("z") for r in reading]
    if gain:
        out["achievable"] = round(gain, 4)
        out["chance"] = round(chance_of(rho, classes), 4)
        out["recovered"] = round(-sum(finite) / len(finite) / gain, 3) if finite else None
    if plant == "null":
        # on a fair history the row must not learn: a seed that does is a false alarm of the instrument; a seed that
        # could not be run is none (2026-12-23) - no reading then
        out["passed"] = False if learns else True if runs and not out["errors"] else None
    return out


def undecided(cell):
    """
    Whether the runs that failed to run could have changed a cell's verdict (2026-12-23): it did not pass, and with
    those seeds counted as learning it would have. An out-of-memory or timed-out child is no evidence that the row
    cannot see a signal, so such a cell is 'error', never 'blind'.
    """
    return bool(cell["errors"]) and not cell["passed"] and cell["learns"] + len(cell["errors"]) >= needed(cell["seeds"])


def summary(cells, mode="ladder"):
    """
    The control's verdict from its cells. passed: the strongest lag-1 plant passed; blind: it was run and failed;
    weakest: the smallest lag-1 strength that passed with every stronger one (None when blind or not run);
    cross / lag5 / special / null: those cells' pass (None when not run or not decided); none of them decides passed or blind.
    failedAt: the strongest lag-1 strength that failed, None when none did or its failed runs leave it open. status
    'error' when so many seeds of the strongest cell could not be run that they would decide it (undecided) - no
    verdict then, never 'blind'.
    """
    lag = sorted((c for c in cells if c["plant"] == "lag1"), key=lambda c: -c["rho"])
    out = {"mode": mode, "passed": None, "blind": None, "weakest": None, "strongest": lag[0]["rho"] if lag else None,
           "failedAt": None, "cross": None, "lag5": None, "special": None, "null": None, "status": "not run"}
    if lag:
        top = lag[0]
        if undecided(top):
            out["status"] = "error"
            return out
        out["passed"] = bool(top["passed"])
        out["blind"] = not top["passed"]
        out["status"] = "passed" if top["passed"] else "blind"
        for cell in lag:
            if not cell["passed"]:
                out["failedAt"] = None if undecided(cell) else cell["rho"]
                break
            out["weakest"] = cell["rho"]
    for plant in ("cross", "lag5", SPECIAL, "null"):
        cell = next((c for c in cells if c["plant"] == plant), None)
        if cell is not None:
            out[plant] = None if cell["passed"] is None or (plant != "null" and undecided(cell)) else bool(cell["passed"])
    return out


def label(record):
    """The words a page shows for a control record (None without a verdict)."""
    if not isinstance(record, dict):
        return None
    if record.get("blind") is True:
        return BLIND_LABEL
    if record.get("passed") is True:
        weakest = record.get("weakest")
        text = f"sees a planted signal down to rho {weakest:g}" if _finite(weakest) else "sees a planted signal"
        if record.get("null") is False:
            text += " (but also read 'learns' on a fair history)"
        return text
    return None


def _share(value):
    """A share as the pages write it: 28%, 14.5% (hyperopts.js plantedShare)."""
    return f"{math.floor(1000.0 * value + 0.5) / 10:g}%"


def reader_words(record, classes=None):
    """
    What a control showed in the reader's terms (25 Dec 2026), or None without a verdict or a known shape: how often
    the planted value came at the weakest strength that passed, against its share without a plant, and at the strongest
    that failed. classes: the values per position (the record's shape by default). The pages derive the same words from
    a record made before they were kept (hyperopts.js plantedWords).
    """
    if not isinstance(record, dict) or record.get("status") not in ("passed", "blind"):
        return None
    shape = SHAPES.get(record.get("shape"))
    if classes is not None:
        shape = {"kind": "positional", "classes": classes}
    if not shape:
        return None
    fair = _share(follow_share(shape, 0.0))
    at = lambda rho: _share(follow_share(shape, rho))
    what = "a digit that follows the previous one" if shape["kind"] == "positional" else "a number that follows one of the previous draw"
    if record["status"] == "blind":
        strongest = record.get("strongest")
        return f"does not see {what}, even {at(strongest)} of the time instead of {fair}" if _finite(strongest) else None
    weakest = record.get("weakest")
    if not _finite(weakest):
        return None
    lag = [c for c in record.get("cells") or [] if c.get("plant") == "lag1"]
    failed = record["failedAt"] if "failedAt" in record else next((c["rho"] for c in lag if not c.get("passed")), None)
    text = f"sees {what} {at(weakest)} of the time instead of {fair}"
    if _finite(failed):
        text += f", not {at(failed)}"
    elif any(not c.get("passed") for c in lag):
        text += " (weaker: no reading, runs failed)"
    else:
        text += " (nothing weaker was tried)"
    if record.get("null") is False:
        text += "; it also read 'learns' on fair draws, so this is no proof"
    return text


def lag5_words(record, classes, window=None):
    """What the lag5 plant showed, in the same terms, or None when it was not run or not decided. window: the draws the
    row reads; under five it cannot reach the draw that is followed, and the words say so."""
    cell = next((c for c in record.get("cells") or [] if c.get("plant") == "lag5"), None)
    if cell is None or not isinstance(record.get("lag5"), bool):
        return None
    how = f"a digit that follows the one {FAR} draws back {_share(chance_of(cell['rho'], classes))} of the time instead of {_share(1.0 / classes)}"
    if record["lag5"]:
        return f"sees {how}"
    return f"does not see {how}" + (f": it reads only the last {int(window)} draws" if _finite(window) and window < FAR else "")


def special_words(record):
    """What the plant in the special numbers showed (2026-12-29), in the same terms: how often a special number comes that is
    one higher than one of the draw before (follow_share), or None when it was not run or not decided."""
    cell = next((c for c in record.get("cells") or [] if c.get("plant") == SPECIAL), None)
    shape = SPECIAL_SHAPES.get(record.get("specialShape"))
    if cell is None or shape is None or not isinstance(record.get("special"), bool):
        return None
    part = special_part(shape)
    whom = "the previous one" if part["positions"] == 1 else "one of the previous draw"
    return (f"{'sees' if record['special'] else 'does not see'} a {shape['special']} that follows {whom} "
            f"{_share(follow_share(part, cell['rho']))} of the time instead of {_share(follow_share(part, 0.0))}")


def brief(record):
    """What the gate's record and the pages keep of a control: the verdict, what it was run on, and per cell the
    seeds that learned - without the per-seed numbers."""
    if not isinstance(record, dict):
        return None
    keep = ("version", "at", "model", "row", "shape", "mode", "status", "passed", "blind", "weakest", "failedAt", "strongest", "cross",
            "lag5", "special", "null", "words", "lag5Words", "specialWords", "specialShape", "seedCount", "days", "epochs", "trainSeconds", "device", "seconds", "settingsKey", "settings", "atDefault",
            "of", "label", "validationShare", "note", "tilt", "testDraws")     # the last two: a boosting row's own (src/BoostingBase.py)
    out = {k: record[k] for k in keep if k in record}
    out["cells"] = [{k: c.get(k) for k in ("plant", "rho", "learns", "seeds", "passed", "byReading", "recovered", "achievable", "chance", "edge", "edgeSe", "z") if k in c}
                    for c in record.get("cells") or []]
    return out


def run_control(model_type, params, shape="pick3", mode="ladder", seeds=SEEDS, days=DAYS, epochs=EPOCHS,
                train_seconds=None, device="cpu", jobs=1, threads=4, work=None, draws=None, strengths=STRENGTHS,
                cross_rho=None, root=None, log=print, runner=None, at_default=None, timeout=None, special=None, plant=None):
    """
    The planted control of one row at one configuration (the tuner's unprefixed parameter names). mode:
      strongest  the lag-1 plant at the strongest strength only: the 'blind' test (seeds x days runs)
      ladder     the lag-1 plant down the strengths, stopping at the first that fails
      full       the ladder, then - when the strongest passed - the cross-position plant and the plant five draws back
                 at the strongest strength (positional shapes), the fair null and, with `special` (a SPECIAL_SHAPES
                 name, special_shape), the plant in the special numbers alone at that strength (2026-12-29)
    plant "special" runs that last one only, whatever the mode: no verdict on the row then, only the special fields.
    Returns the record: summary()'s fields, the cells, the schedule and the settings it ran at. runner(specs) may
    stand in for the child processes (the self-check). Never raises for a failed run: the cell carries the errors.
    """
    if model_type not in ROWS:
        raise ValueError(f"{model_type} is not a deep-learning row the control knows")
    if mode not in MODES:
        raise ValueError(f"mode is one of {', '.join(MODES)}")
    if plant not in (None, SPECIAL) or (plant == SPECIAL and special is None):
        raise ValueError(f"the only plant run by itself is {SPECIAL}, on a game with special numbers ({', '.join(SPECIAL_SHAPES)})")
    s = dict(SHAPES[shape]) if isinstance(shape, str) else dict(shape)
    seeds = [int(v) for v in seeds]
    strengths = sorted((float(v) for v in strengths), reverse=True)
    own_work = work is None
    work = work or tempfile.mkdtemp(prefix="planted-control-")
    started = time.time()
    timeout = timeout or run_timeout(days, train_seconds)
    run = runner or (lambda specs: run_cell(specs, device=device, jobs=jobs, root=root, timeout=timeout))
    positional = s["kind"] == "positional"
    served_epochs = (params or {}).get("epochs")
    epochs = min(int(epochs), max(1, int(served_epochs))) if _finite(served_epochs) else int(epochs)
    cells = []

    def cell(plant, rho):
        own = dict(SPECIAL_SHAPES[special]) if plant == SPECIAL else s
        by_reading = plant == SPECIAL or not positional
        specs = []
        for seed in seeds:
            folder = os.path.join(work, f"{plant}-{int(round(rho * 100)):03d}-s{seed}")
            specs.append({"model": model_type, "params": dict(params or {}), "shape": own, "plant": plant, "rho": float(rho),
                          "seed": seed, "days": int(days), "epochs": int(epochs), "trainSeconds": train_seconds or None,
                          "threads": int(threads or 0), "draws": draws, "work": folder,
                          "result": os.path.join(folder, "result.json")})
        verdict = cell_verdict(plant, rho, run(specs), s["classes"], positional)
        if by_reading:
            verdict["chance"] = round(follow_share(special_part(own) if plant == SPECIAL else s, rho), 4)
        cells.append(verdict)
        said = "passed" if verdict["passed"] else "failed"
        if plant == "null":
            said = "clean" if verdict["passed"] else "no reading" if verdict["passed"] is None else "FALSE ALARM"
        log(f"Planted control ({DISPLAY[model_type]}, {plant} rho {rho:g}): {'seen' if by_reading else 'learns'!r} in {verdict['learns']} of "
            f"{verdict['seeds']} seeds - {said}"
            + (f", z of the {'special numbers' if plant == SPECIAL else 'second'} reading {verdict['readingZ']}" if by_reading else "")
            + (f", {verdict['recovered']:.0%} of the achievable {verdict['achievable']:.3f} nats" if verdict.get("recovered") is not None else "")
            + (f" [{'; '.join(verdict['errors'][:2])}]" if verdict["errors"] else "")
            + f" ({verdict['seconds']:.0f} s of training)")
        return verdict

    try:
        if plant == SPECIAL:
            cell(SPECIAL, strengths[0])
        else:
            top = cell("lag1", strengths[0])
            if top["passed"] and mode in ("ladder", "full"):
                for rho in strengths[1:]:
                    if not cell("lag1", rho)["passed"]:
                        break
            if top["passed"] and mode == "full":
                if positional:
                    cell("cross", cross_rho if cross_rho is not None else strengths[0])
                    cell("lag5", strengths[0])
                cell("null", 0.0)
                if special is not None:
                    cell(SPECIAL, strengths[0])
    finally:
        if own_work:
            shutil.rmtree(work, ignore_errors=True)
    record = {"version": VERSION, "at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
              "model": model_type, "row": DISPLAY[model_type],
              "shape": shape if isinstance(shape, str) else "custom", "draws": int(draws or s["draws"]),
              "seedCount": len(seeds), "seedList": seeds, "days": int(days), "epochs": int(epochs),
              "trainSeconds": train_seconds or None, "device": device, "validationShare": VALIDATION_SHARE,
              "settings": served_keys(model_type, params), "settingsKey": settings_key(model_type, params),
              "atDefault": sorted(at_default or []), "cells": cells, "seconds": round(time.time() - started, 1)}
    record.update(summary(cells, plant or mode))
    record["specialShape"] = special if any(c["plant"] == SPECIAL for c in cells) else None
    record["label"] = label(record)
    record["words"] = reader_words(record, s["classes"] if positional else None)
    record["lag5Words"] = lag5_words(record, s["classes"], (params or {}).get("windowSize")) if positional else None
    record["specialWords"] = special_words(record)
    return record


def is_current(record, served, defaults=None):
    """
    Whether a control record still describes what is served: every setting it ran at equals the served value, or -
    for a key the file does not hold - the code default of today (src/DeepLearningTuning.predictor_defaults; `defaults`
    stands in for it in the self-check), and the version of the row's code is today's (ROW_CODE, 25 Dec 2026; a record
    without one is of the code before the first version). So a control made at the code defaults of before goes stale when a default
    changes; "atDefault" on the record is information only. The pages make the same comparison (hyperopts.js
    plantedCurrent).
    """
    if not isinstance(record, dict) or not isinstance(record.get("settings"), dict) or record.get("model") not in ROWS:
        return False
    if record["settings"].get(CODE_KEY) != ROW_CODE.get(record["model"]):
        return False
    served = served if isinstance(served, dict) else {}
    if defaults is None:
        try:
            from src import DeepLearningTuning as dlt
        except ImportError:  # run from src/
            import DeepLearningTuning as dlt
        defaults = dlt.predictor_defaults(ROWS[record["model"]][3], served)

    def same(a, b):
        if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
            return json.dumps(a) == json.dumps(b)
        return abs(float(a) - float(b)) <= 1e-12 * max(1.0, abs(float(a)), abs(float(b)))
    for key, value in record["settings"].items():
        if key == CODE_KEY:
            continue
        if key not in served and key not in defaults:
            return False
        if not same(served[key] if key in served else defaults[key], value):
            return False
    return True


# --- the controls run by hand ------------------------------------------------------------------------------------
# A tuner's study carries its control on the gate's record (bestParams_<game>.json, "tuningGate" > row >
# "planted_control"). A manual override on Admin > Parameters changes what is served without a study, so a control of
# the served settings can also be run by hand (--game ... --model ... --record) and is kept here, gitignored like
# every file under config/: {"version", "controls": {"<game>/<model type>": brief record}}. The pages read both and
# show the newest one that still describes what is served (hyperopts.js plantedRows). Decided 2026-12-23.
STORE = os.path.join("config", "plantedControls.json")


def store_key(game, model_type):
    return f"{game}/{model_type}"


def load_records(root):
    """{"<game>/<model type>": record} of the controls run by hand; {} without a readable file."""
    try:
        with open(os.path.join(root, STORE)) as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return {}
    controls = data.get("controls") if isinstance(data, dict) else None
    return controls if isinstance(controls, dict) else {}


def save_record(root, game, record):
    """Keeps a control's brief record as the game's hand-run control of its row; returns the file's path."""
    path = os.path.join(root, STORE)
    controls = load_records(root)
    kept = brief(record)
    kept["of"] = "served"
    kept["game"] = game
    controls[store_key(game, record["model"])] = kept
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as handle:
        json.dump({"version": VERSION, "controls": controls}, handle, indent=1, sort_keys=True)
    os.replace(path + ".tmp", path)
    return path


def add_special(root, game, record, served):
    """
    Puts the special fields of a control that ran the plant special alone on the row's hand-run control (2026-12-29), and
    returns the file's path. None, and nothing is written, when the row has no hand-run control that is current for
    `served`: the plant alone gives no verdict on the row, so there is nothing to keep it on.
    """
    kept = load_records(root).get(store_key(game, record["model"]))
    if not is_current(kept, served) or record.get("special") is None:
        return None
    own = brief(record)
    kept = dict(kept, **{k: own[k] for k in ("special", "specialWords", "specialShape")})
    kept["cells"] = [c for c in kept.get("cells") or [] if c.get("plant") != SPECIAL] + own["cells"]
    return save_record(root, game, kept)


def served_settings(root, game):
    """bestParams_<game>.json with the manual overrides in place; a game no tuner has written for yet (the month
    games) has no file and is served the code defaults, as Predictor.py does (2026-12-23)."""
    try:
        from src import ParamOverrides as overrides
    except ImportError:
        import ParamOverrides as overrides
    path = os.path.join(root, f"bestParams_{game}.json")
    stored = {}
    if os.path.exists(path):
        with open(path) as handle:
            stored = json.load(handle)
    return overrides.apply_for_game(root, game, stored)[0]


def short_schedule(game, shape, seeds, days, epochs, train_seconds, model_type=None):
    """
    Why a hand run is less than the control the pages' words stand for, or None (2026-12-23). A row trained for a few
    epochs or seconds, or checked on a shape no row passes, reads blind whatever its settings are, and the pages would
    show 'blind at these settings' for it.
    """
    try:
        from src import DeepLearningTuning as dlt
    except ImportError:  # run from src/
        import DeepLearningTuning as dlt
    if shape != shape_for(game, model_type):
        return f"{game} is checked on the {shape_for(game, model_type)} shape"
    if len(set(seeds)) < len(SEEDS) or days < DAYS or epochs < EPOCHS:
        return f"at least {len(SEEDS)} seeds, {DAYS} days and {EPOCHS} epochs"
    if train_seconds and train_seconds < dlt.TRAIN_SECONDS:
        return f"no seconds cap under the served {dlt.TRAIN_SECONDS} s"
    return None


# --- every row of a game (25 Dec 2026) -----------------------------------------------------------------------------------
# the parameter that switches a row off for a game (Predictor.LSTM_ROWS and UNIFIED_DL_MODELS: absent = on)
USE_KEYS = {"lstm_model": "useLstm", "lstm_smoothed_model": "useLstmSmoothed",
            **{model_type: "use" + row[3][0].upper() + row[3][1:] for model_type, row in ROWS.items() if row[3]}}


def served_rows(served):
    """The deep-learning rows a game serves: all of them but those its parameters switch off."""
    served = served if isinstance(served, dict) else {}
    return [model_type for model_type in ROWS if served.get(USE_KEYS[model_type], True)]


# The rows run_game trains after all others, in this order (25 Dec 2026): the ones with a recurrent layer, the slowest
# at pick3's served settings last. On the CPU a run of LSTM Base took about 20 minutes there and the row about two hours,
# so first in line it used up a budget of 7200 s and no other row was checked; an epoch of UnifiedLstmGruTcn (batch 4,
# 128 units) took more than three times as long as one of LSTM Base. The order of ROWS and served_rows stays: it is the
# pages' (hyperopts.js PLANTED_ROWS).
RUN_LAST = ("unified_lstm_tcn_model", "lstm_model", "lstm_smoothed_model", "unified_lstm_gru_tcn_model")
# How long one run may take before it counts as hung, per day of the schedule: with a cap on the training seconds
# 20 minutes above it, without one two hours (25 Dec 2026; 20 minutes before, too short for UnifiedLstmGruTcn's 60
# epochs at pick3's served settings - it would have ended without a verdict every time)
RUN_SPARE, RUN_UNCAPPED = 1200, 7200


def run_timeout(days, train_seconds):
    """The seconds after which a run is stopped as hung."""
    return max(1800, int(days) * (int(train_seconds) + RUN_SPARE if train_seconds else RUN_UNCAPPED))


def run_order(model_types):
    """The rows in the order run_game trains them: as given, those of RUN_LAST at the end."""
    model_types = list(model_types)
    return [m for m in model_types if m not in RUN_LAST] + [m for m in RUN_LAST if m in model_types]


def other_network(game, model_type, shape):
    """Whether the game's row is another network than the one a control on `shape` trains (SET_NETWORK): only when a
    positional shape is asked for by hand, since its own is the game's (shape_for)."""
    return model_type in SET_NETWORK and game in SET_GAMES and SHAPES[shape]["kind"] == "positional"


def covers(record, mode, shape, special=None):
    """Whether a control answers what a run in `mode` on `shape` would: a blind one does (every mode stops there), else
    it ran the same mode or a longer one; for full it holds the lag5 plant too, which full lacked until 25 Dec 2026 (and
    which a set shape does not have) and, on a game with special numbers (`special`), the plant in those, which full lacked
    until 2026-12-29. A full control of before stays current on the pages; a new run in mode full makes it again."""
    if record.get("status") not in ("passed", "blind") or record.get("shape") != shape:
        return False
    if record["status"] == "blind":
        return True
    if record.get("mode") not in MODES or MODES.index(record["mode"]) < MODES.index(mode):
        return False
    ran = {c.get("plant") for c in record.get("cells") or []}
    return mode != "full" or ((SHAPES[shape]["kind"] == "set" or "lag5" in ran) and (special is None or SPECIAL in ran))


def current_control(root, game, model_type, served, mode, shape):
    """The game's newest control of a row that is current for the served settings and covers `mode`, or None: a hand-run
    one (STORE) or the one on the tuner's record of the row."""
    gate = served.get("tuningGate") if isinstance(served.get("tuningGate"), dict) else {}
    of_row = gate.get(DISPLAY[model_type])
    found = [load_records(root).get(store_key(game, model_type)), of_row.get("planted_control") if isinstance(of_row, dict) else None]
    found = [r for r in found if isinstance(r, dict) and r.get("model") == model_type and covers(r, mode, shape, special_shape(game)) and is_current(r, served)]
    return max(found, key=lambda r: str(r.get("at") or "")) if found else None


def run_game(root, game, mode="ladder", shape=None, budget=0, record=False, run=None, log=print, clock=time.monotonic, plant=None, **schedule):
    """
    The controls of every deep-learning row the game serves, one after the other: {model type: record, or "current" /
    "budget" / "error" / "network" (SET_NETWORK)}. With `record` a row whose control is current is skipped and a verdict is kept (STORE) as soon as
    its row is done, so a run that is stopped keeps what it finished. After `budget` seconds (0: none) no new row starts;
    the one running is finished. The served settings are read again before each row: a row whose parameters change
    during the run is checked at the new ones. One row's failure never costs the others. The slow rows come last
    (run_order), so a budget that ends early still leaves the quick rows checked. plant "special" runs the plant in the
    special numbers alone for every row (2026-12-29); with `record` it is added to the row's hand-run control (add_special),
    and a row that has it there already is "current".
    """
    asked, started, done = shape, clock(), {}
    for model_type in run_order(served_rows(served_settings(root, game))):
        with contextlib.redirect_stdout(io.StringIO()):     # its line per manual override was printed once above
            served = served_settings(root, game)
        name = DISPLAY[model_type]
        shape = asked or shape_for(game, model_type)
        if plant is None and other_network(game, model_type, shape):
            log(f"{name}: not run, on {game} it is a different network than on {shape}-shaped draws")
            done[model_type] = "network"
            continue
        kept = current_control(root, game, model_type, served, mode, shape) if record and plant is None else None
        if record and plant == SPECIAL:
            stored = load_records(root).get(store_key(game, model_type))
            kept = stored if is_current(stored, served) and stored.get("special") is not None else None
        if kept is not None:
            log(f"{name}: current, {str(kept.get('at') or '')[:10]} - {(kept.get('specialWords') if plant else None) or kept.get('words') or kept.get('label')}")
            done[model_type] = "current"
            continue
        if budget and clock() - started >= budget:
            log(f"{name}: not started, the budget of {budget:g} s is used")
            done[model_type] = "budget"
            continue
        params, defaulted = row_params(model_type, served)
        try:
            result = (run or run_control)(model_type, params, shape=shape, mode=mode, at_default=defaulted, log=log, special=special_shape(game),
                                            **({"plant": plant} if plant else {}), **schedule)
            if record and plant == SPECIAL:
                stored = add_special(root, game, result, served)
            elif record and result["status"] in ("passed", "blind"):
                stored = save_record(root, game, result)
            else:
                stored = None
        except Exception as e:
            log(f"{name}: could not be run ({type(e).__name__}: {e})")
            done[model_type] = "error"
            continue
        done[model_type] = result
        if plant is None:
            log(f"{name}: {result.get('words') or result.get('label') or 'no verdict (' + result['status'] + ')'}"
                + "".join(f"; {result[k]}" for k in ("lag5Words", "specialWords") if result.get(k)) + (" - recorded" if stored else ""))
        else:
            log(f"{name}: {result.get('specialWords') or 'no reading, runs failed'}" + (" - recorded" if stored else " - not recorded, no current hand-run control to add it to" if record and result.get("special") is not None else ""))
    return done


# --- the self-checks ---------------------------------------------------------------------------------------------

def _self_check():
    import numpy as np
    # the plants are what they say, and seeded
    for rho in STRENGTHS:
        a = planted_history("pick3", "lag1", rho, seed=4)
        assert a.shape == (3607, 3) and a.min() == 0 and a.max() == 9
        assert np.array_equal(a, planted_history("pick3", "lag1", rho, seed=4)), "the same seed gives the same history"
        assert not np.array_equal(a, planted_history("pick3", "lag1", rho, seed=5))
        follows = float(np.mean(a[1:] == (a[:-1] + 1) % 10))
        assert abs(follows - (rho + (1 - rho) / 10)) < 0.02, (rho, follows)
        c = planted_history("pick3", "cross", rho, seed=4)
        assert abs(float(np.mean(c[1:] == np.roll(c[:-1], -1, axis=1))) - (rho + (1 - rho) / 10)) < 0.02
        assert abs(float(np.mean(c[1:] == (c[:-1] + 1) % 10)) - 0.1) < 0.02, "the cross plant carries no lag-1 successor"
        f = planted_history("pick3", "lag5", rho, seed=4)
        assert abs(float(np.mean(f[5:] == (f[:-5] + 1) % 10)) - (rho + (1 - rho) / 10)) < 0.02
        assert all(abs(float(np.mean(f[k:] == (f[:-k] + 1) % 10)) - 0.1) < 0.02 for k in (1, 2, 3, 4)), "the lag5 plant shows at no nearer draw"
    fair = planted_history("pick3", "null", 0.5, seed=4)
    assert abs(float(np.mean(fair[1:] == (fair[:-1] + 1) % 10)) - 0.1) < 0.02
    assert np.array_equal(fair, planted_history("pick3", "null", 0.1, seed=4)), "the null does not depend on rho"
    six = planted_history("joker6", "lag1", 0.5, seed=1, draws=500)
    assert six.shape == (500, 6)
    lotto = planted_history("lotto6", "lag1", 0.5, seed=1)
    assert lotto.shape == (1040, 6) and lotto.min() >= 1 and lotto.max() <= 45
    assert all(len(set(row)) == 6 and list(row) == sorted(row) for row in lotto), "a set shape: six distinct numbers, ascending"
    carried = float(np.mean([len({(v % 45) + 1 for v in lotto[t - 1]} & set(lotto[t])) for t in range(1, len(lotto))])) / 6
    fair_set = planted_history("lotto6", "null", 0, seed=1)
    carried_fair = float(np.mean([len({(v % 45) + 1 for v in fair_set[t - 1]} & set(fair_set[t])) for t in range(1, len(fair_set))])) / 6
    assert carried > 0.5 and carried_fair < 0.2, (carried, carried_fair)
    # how often a number follows one of the draw before, as counted on the histories (2026-12-28)
    for game, rho in (("keno", 0.5), ("keno", 0.2), ("lotto", 0.5), ("lotto", 0.0)):
        h = planted_history(game, "lag1" if rho else "null", rho, seed=1)
        n = SHAPES[game]["classes"]
        counted = float(np.mean([len({(v % n) + 1 for v in h[t - 1]} & set(h[t])) for t in range(1, len(h))])) / h.shape[1]
        assert abs(counted - follow_share(game, rho)) < 0.015, (game, rho, counted, follow_share(game, rho))
    assert follow_share("pick3", 0.2) == chance_of(0.2, 10) and abs(follow_share("keno", 0) - 20 / 70) < 1e-12
    # the special numbers (2026-12-29): the main ones are the null's, fair whatever the strength, and each special number
    # follows as often as the words say; two stars stay two; the pools are the loader's own (read from its source: the
    # module itself would load the scientific libraries)
    for game, s in SPECIAL_SHAPES.items():
        main, count, first = int(s["positions"]), s["specials"], s["specialFirst"]
        for rho in (0.5, 0.0):
            h = np.concatenate([planted_history(game, SPECIAL, rho, seed, draws=3000) for seed in (1, 2)])
            stars = h[:, main:]
            assert h.shape == (6000, main + count) and stars.min() == first and stars.max() == first + s["specialClasses"] - 1, game
            assert np.array_equal(h[:3000, :main], planted_history(dict(s), "null", 0.0, 1, draws=3000)) and all(len(set(r)) == count and list(r) == sorted(r) for r in stars)
            counted = float(np.mean([len({(v - first + 1) % s["specialClasses"] + first for v in stars[t - 1]} & set(stars[t])) for t in range(1, len(h))])) / count
            assert abs(counted - follow_share(special_part(s), rho)) < 0.02, (game, rho, counted)
        assert np.array_equal(planted_history(game, SPECIAL, 0.5, 3), planted_history(dict(s), SPECIAL, 0.5, 3)) and not np.array_equal(
            planted_history(game, SPECIAL, 0.5, 3), planted_history(game, SPECIAL, 0.5, 4))
        assert len(planted_history(game, SPECIAL, 0.5, 1)) == SHAPES["joker6" if game == "jokerplus" else game]["draws"]
        with tempfile.TemporaryDirectory() as folder:
            write_history(folder, planted_history(game, SPECIAL, 0.5, 1, draws=30), s)
            with open(os.path.join(folder, f"{game}-gamedata-NL-2026.csv")) as handle:
                lines = handle.read().splitlines()
            assert lines[0] == "Datum;" + ";".join([f"Nummer {i + 1}" for i in range(main)] + list(s["columns"])) and len(lines[1].split(";")) == 1 + main + count, lines[:2]
            write_history(folder, planted_history(dict(s), "null", 0.0, 1, draws=30), s, complete=False)       # without its special columns, as given: as before
            with open(os.path.join(folder, f"{game}-gamedata-NL-2026.csv")) as handle:
                assert handle.readline() == "Datum;" + ";".join(f"Nummer {i + 1}" for i in range(main)) + "\n"
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "Helpers.py")) as handle:
        helpers = handle.read()
    assert "SPECIAL_COLUMN_COUNTS = {" + ", ".join(f'"{g}": {s["specials"]}' for g, s in SPECIAL_SHAPES.items()) + "}" in helpers, "Helpers.SPECIAL_COLUMN_COUNTS"
    for game, s in SPECIAL_SHAPES.items():
        last = s["specialFirst"] + s["specialClasses"]
        own = f'SPECIAL_ERA_LABELS = {{"{game}": np.arange({s["specialFirst"]}, {last})}}' if game == "vikinglotto" else f'"{game}": np.arange({s["specialFirst"]}, {last})'
        assert own in helpers, f"today's special range of {game} in Helpers"
    assert abs(follow_share(special_part("euromillions"), 0.0) - 2 / 12) < 1e-12 and abs(follow_share(special_part("eurodreams"), 0.5) - 0.6) < 1e-12
    # ... two stars at 0.5, by hand: carried itself, or drawn for one of the places the other star leaves
    assert abs(follow_share(special_part("euromillions"), 0.5) - (0.5 + 0.5 * (0.5 * 2 / 12 + 0.5 * 1 / 11))) < 1e-12
    assert special_shape("jokerplus") == "jokerplus" and special_shape("lotto") is None and special_shape(None) is None and set(SPECIAL_SHAPES).isdisjoint({"keno", "pick3"})
    for shape in ("lotto6", "pick3"):
        try:
            planted_history(dict(SHAPES[shape]), SPECIAL, 0.5)
            raise AssertionError("the special plant needs a shape with special numbers")
        except ValueError:
            pass
    for plant in OWN_PLANTS:
        try:
            planted_history("lotto6", plant, 0.5)
            raise AssertionError(f"the {plant} plant on a set shape must be refused")
        except ValueError:
            pass
    assert successor("pick3", "lag1", [9, 0, 4]) == [0, 1, 5] and successor("pick3", "cross", [9, 0, 4]) == [0, 4, 9]
    assert successor("pick3", "lag5", [9, 0, 4]) == [0, 1, 5]
    assert abs(chance_of(0.2, 10) - 0.28) < 1e-9 and chance_of(0, 10) == 0.1 and [_share(v) for v in (0.28, 0.145, 0.1, 1)] == ["28%", "14.5%", "10%", "100%"]
    assert successor("lotto6", "lag1", [1, 2, 3, 4, 5, 6]) is None and successor("pick3", "null", [1, 2, 3]) is None
    assert abs(achievable_gain(10, 0.5) - 0.626) < 0.001 and abs(achievable_gain(10, 0.2) - 0.128) < 0.001
    assert abs(achievable_gain(10, 0.1) - 0.0365) < 0.001 and achievable_gain(10, 0) == 0.0

    # the year files read back as the draws, through the pipeline's own loader
    with tempfile.TemporaryDirectory() as folder:
        short = planted_history("pick3", "lag1", 0.5, seed=2, draws=800)
        write_history(os.path.join(folder, "data"), short, "pick3")
        names = sorted(os.listdir(os.path.join(folder, "data")))
        assert names[-1] == "pick3-gamedata-NL-2026.csv" and len(names) == 3, names
        with open(os.path.join(folder, "data", names[-1])) as handle:
            lines = handle.read().splitlines()
        assert lines[0] == "Datum;Nummer 1;Nummer 2;Nummer 3" and lines[1] == "2026-12-21;" + ";".join(str(v) for v in short[-1])

    # the settings: served keys with the code default for what the file lacks; the stamp follows what is trained
    served = {"unifiedLstmTcn_windowSize": 60, "unifiedLstmTcn_learningRate": 0.0003, "windowSize": 12, "lstm_units": 32,
              "optimizer_type": "adagrad", "yearsOfHistory": 10}
    try:
        from src import DeepLearningTuning as dlt
    except ImportError:  # run from src/
        import DeepLearningTuning as dlt
    row_defaults = dlt.predictor_defaults("unifiedLstmTcn", served)
    params, defaulted = row_params("unified_lstm_tcn_model", served)
    assert params["windowSize"] == 60 and params["learningRate"] == 0.0003 and "windowSize" not in defaulted
    assert "dropout" in defaulted and params["dropout"] == row_defaults["unifiedLstmTcn_dropout"]
    assert params["batchSize"] == row_defaults["unifiedLstmTcn_batchSize"] and "batchSize" in defaulted
    assert "gcnUnits" not in defaulted and "dModel" not in defaulted, "only the settings the row reads are named as defaulted"
    keys = served_keys("unified_lstm_tcn_model", params)
    assert keys["unifiedLstmTcn_windowSize"] == 60 and keys["unifiedLstmTcn_epochs"] == 1000 and "unifiedLstmTcn_yearsOfHistory" not in keys
    lstm, lstm_default = row_params("lstm_model", served)
    assert lstm["windowSize"] == 12 and lstm["lstm_units"] == 32 and "learningRate" in lstm_default
    lstm_keys = served_keys("lstm_model", lstm)
    assert "optimizer_type" not in lstm_keys and "l2Regularization" not in lstm_keys and "bidirectional_lstm_units" not in lstm_keys, \
        "the keys the LSTM rows do not read are no part of what the control ran at"
    assert "labelSmoothing" not in lstm_keys and "labelSmoothing" in served_keys("lstm_smoothed_model", lstm)
    assert settings_key("lstm_model", lstm) == settings_key("lstm_model", dict(lstm, optimizer_type="nadam", l2Regularization=0.5))
    assert settings_key("lstm_model", lstm) != settings_key("lstm_model", dict(lstm, windowSize=4))
    assert settings_key("lstm_model", lstm) != settings_key("lstm_smoothed_model", lstm)

    class Row:
        def __init__(self):
            self.calls = {}

        def __getattr__(self, name):
            if name.startswith("set") and name in ("setWindowSize", "setPredictionWindowSize", "setLearningRate", "setBatchSize",
                                                   "setLstmUnits", "setApplyLabelSmoothing", "setReduceLearningRatePAience"):
                return lambda value: self.calls.__setitem__(name, value)
            raise AttributeError(name)
    row = Row()
    configure(row, "lstm_smoothed_model", {"windowSize": 10, "learningRate": 0.001, "batchSize": 32, "lstmUnits": 8,
                                           "reduceLearningRatePatience": 5, "gcnUnits": 3, "epochs": 1000, "validationShare": 0})
    assert row.calls == {"setWindowSize": 10, "setPredictionWindowSize": 10, "setLearningRate": 0.001, "setBatchSize": 32,
                         "setLstmUnits": 8, "setReduceLearningRatePAience": 5, "setApplyLabelSmoothing": True}, row.calls

    # the verdicts, with the child processes replaced by given results
    def day(verdict, excess, same=0.1, epochs=40):
        return {"verdict": verdict, "excessLoss": excess, "sameTicket": same, "epochs": epochs, "seconds": 1.0}

    def runner(learns_at):
        calls = []

        def run(specs):
            calls.append((specs[0]["plant"], specs[0]["rho"], [s["seed"] for s in specs]))
            out = []
            for spec in specs:
                ok = (spec["plant"], spec["rho"], spec["seed"]) in learns_at or (spec["plant"], spec["rho"]) in learns_at
                out.append({"plant": spec["plant"], "rho": spec["rho"], "seed": spec["seed"], "seconds": 2.0, "error": None,
                            "days": [day("counts-only", 0.001, 1.0), day("learns" if ok else "counts-only", -0.3 if ok else 0.002, 0.05 if ok else 1.0)],
                            "pSuccessor": 0.5 if ok else 0.1})
            return out
        return run, calls
    quiet = lambda message: None
    with tempfile.TemporaryDirectory() as work:
        # blind: the strongest plant fails (1 of 3 seeds) - the ladder stops there, nothing weaker is run
        run, calls = runner({("lag1", 0.5, 1)})
        blind = run_control("unified_lstm_tcn_model", params, work=work, runner=run, log=quiet, at_default=defaulted)
        assert blind["blind"] is True and blind["passed"] is False and blind["weakest"] is None and blind["status"] == "blind"
        assert blind["label"] == BLIND_LABEL and len(calls) == 1 and calls[0] == ("lag1", 0.5, [1, 2, 3]), calls
        assert blind["cells"][0]["learns"] == 1 and blind["cells"][0]["seeds"] == 3 and blind["settingsKey"] == settings_key("unified_lstm_tcn_model", params)
        assert blind["settings"]["unifiedLstmTcn_windowSize"] == 60 and "dropout" in blind["atDefault"]
        # 2 of 3 seeds pass a cell; the ladder goes on until a strength fails: the weakest seen is the last that passed
        run, calls = runner({("lag1", 0.5, 1), ("lag1", 0.5, 3), ("lag1", 0.2)})
        seen = run_control("unified_lstm_tcn_model", params, work=work, runner=run, log=quiet)
        assert seen["passed"] is True and seen["blind"] is False and seen["weakest"] == 0.2 and [c[1] for c in calls] == [0.5, 0.2, 0.1]
        assert seen["label"] == "sees a planted signal down to rho 0.2" and seen["cross"] is None and seen["null"] is None
        assert seen["words"] == "sees a digit that follows the previous one 28% of the time instead of 10%, not 19%" and seen["failedAt"] == 0.1
        assert seen["lag5"] is None and seen["lag5Words"] is None and [c["chance"] for c in seen["cells"]] == [0.55, 0.28, 0.19]
        assert blind["words"] == "does not see a digit that follows the previous one, even 55% of the time instead of 10%" and blind["failedAt"] == 0.5
        # a record from before the words: read from its cells, the same words
        old = {k: v for k, v in brief(seen).items() if k not in ("words", "lag5", "lag5Words", "failedAt")}
        old["cells"] = [{k: v for k, v in c.items() if k != "chance"} for c in old["cells"]]
        assert reader_words(old) == seen["words"] and reader_words({k: v for k, v in brief(blind).items() if k != "failedAt"}) == blind["words"]
        assert reader_words(dict(old, shape="lotto6")) == "sees a number that follows one of the previous draw 29.1% of the time instead of 13.3%, not 21.1%"
        assert reader_words(dict(old, shape="custom")) is None and reader_words(dict(old, status="error")) is None and reader_words(None) is None
        assert seen["cells"][0]["recovered"] == round(0.3 * 2 / 3 / achievable_gain(10, 0.5) - 0.002 / 3 / achievable_gain(10, 0.5), 3)
        # strongest only: one cell whatever it says
        run, calls = runner({("lag1", 0.5), ("lag1", 0.2), ("lag1", 0.1)})
        only = run_control("tcn_model", params, mode="strongest", work=work, runner=run, log=quiet)
        assert only["passed"] is True and only["weakest"] == 0.5 and len(calls) == 1
        # full: the ladder, the cross plant and the null; a row that 'learns' a fair history is a false alarm
        run, calls = runner({("lag1", 0.5), ("lag1", 0.2), ("lag1", 0.1), ("cross", 0.5)})
        full = run_control("tcn_model", params, mode="full", work=work, runner=run, log=quiet)
        assert [c[0] for c in calls] == ["lag1", "lag1", "lag1", "cross", "lag5", "null"] and full["weakest"] == 0.1 and full["failedAt"] is None
        # five draws back is reported on its own (25 Dec 2026): failing it makes no row blind and leaves the label alone
        assert full["lag5"] is False and full["blind"] is False and full["passed"] is True and calls[4][1] == 0.5
        assert full["words"] == "sees a digit that follows the previous one 19% of the time instead of 10% (nothing weaker was tried)"
        assert full["lag5Words"] == "does not see a digit that follows the one 5 draws back 55% of the time instead of 10%"
        run, calls = runner({("lag1", 0.5), ("lag5", 0.5)})
        far = run_control("tcn_model", params, mode="full", work=work, runner=run, log=quiet)
        assert far["lag5"] is True and far["cross"] is False and far["lag5Words"] == "sees a digit that follows the one 5 draws back 55% of the time instead of 10%"
        run, calls = runner({("lag1", 0.5)})
        near = run_control("tcn_model", dict(params, windowSize=4), mode="full", work=work, runner=run, log=quiet)
        assert near["lag5"] is False and near["lag5Words"].endswith("10%: it reads only the last 4 draws")
        assert full["cross"] is True and full["null"] is True and full["label"] == "sees a planted signal down to rho 0.1"
        run, calls = runner({("lag1", 0.5), ("null", 0.0, 2)})
        alarm = run_control("tcn_model", params, mode="full", work=work, runner=run, log=quiet)
        assert alarm["null"] is False and alarm["cross"] is False and "fair history" in alarm["label"]
        assert alarm["words"].endswith("not 28%; it also read 'learns' on fair draws, so this is no proof")
        # a set shape has no cross plant
        run, calls = runner({("lag1", 0.5)})
        set_game = run_control("gnn_model", params, shape="lotto6", mode="full", work=work, runner=run, log=quiet)
        assert [c[0] for c in calls] == ["lag1", "lag1", "null"] and set_game["cross"] is None and "achievable" not in set_game["cells"][0]
        assert set_game["words"] == "sees a number that follows one of the previous draw 54.1% of the time instead of 13.3%, not 29.1%", set_game["words"]
        assert set_game["lag5"] is None and set_game["lag5Words"] is None and set_game["cells"][0]["chance"] == round(follow_share("lotto6", 0.5), 4)

        # the second reading (2026-12-28): on a set shape a seed whose loss reads counts-only sees the plant when its
        # reading passes; the same day on a positional shape does not, and a passed reading on fair draws is a false alarm
        def read_runner(passing):
            return lambda specs: [{"plant": s["plant"], "rho": s["rho"], "seed": s["seed"], "seconds": 1.0, "error": None,
                                   "days": [dict(day("counts-only", 0.02), inputReading={"z": 9.0 if s["rho"] >= passing else 0.4, "reads": s["rho"] >= passing})]}
                                  for s in specs]
        by_reading = run_control("gnn_model", params, shape="keno", mode="full", work=work, runner=read_runner(0.2), log=quiet)
        assert by_reading["passed"] is True and by_reading["weakest"] == 0.2 and by_reading["failedAt"] == 0.1 and by_reading["null"] is True, by_reading
        assert [(c["learns"], c["byReading"]) for c in by_reading["cells"]] == [(3, 3), (3, 3), (0, 0), (0, 0)] and by_reading["cells"][0]["readingZ"] == [9.0] * 3
        assert by_reading["words"] == "sees a number that follows one of the previous draw 39.5% of the time instead of 28.6%, not 33.9%", by_reading["words"]
        fooled = run_control("gnn_model", params, shape="keno", mode="full", work=work, runner=read_runner(0.0), log=quiet)
        assert fooled["null"] is False and fooled["words"].endswith("so this is no proof")
        digits = run_control("gnn_model", params, shape="pick3", mode="strongest", work=work, log=quiet,
                             runner=lambda specs: [dict(r, days=[dict(r["days"][0], inputReading=None)]) for r in read_runner(0.2)(specs)])
        assert digits["blind"] is True and "byReading" not in digits["cells"][0]
        assert "readingZ" not in brief(by_reading)["cells"][0] and brief(by_reading)["cells"][0]["byReading"] == 3
        assert covers(brief(by_reading), "full", "keno") and not covers(brief(by_reading), "full", "lotto")
        # the plant in the special numbers (2026-12-29): last in mode full, on the game's own special shape also for a row
        # whose other plants run on the Pick3 shape; seen by the special head's reading or by the loss, never by the main
        # numbers' reading; it decides nothing
        def special_runner(z, main_z=9.0, verdict="counts-only", asked=None):
            def run(specs):
                if asked is not None:
                    asked.append((specs[0]["plant"], specs[0]["shape"]["name"], specs[0]["shape"].get("specials"), specs[0]["rho"]))
                return [{"plant": s["plant"], "rho": s["rho"], "seed": s["seed"], "seconds": 1.0, "error": None, "days": [dict(
                    day(verdict if s["plant"] == SPECIAL else "learns" if s["rho"] == 0.5 else "counts-only", 0.01),
                    inputReading={"z": main_z, "reads": main_z > 3} if s["plant"] == SPECIAL else None, specialReading={"z": z, "reads": z > 3})]} for s in specs]
            return run
        asked = []
        stars = run_control("lstm_model", lstm, shape="pick3", mode="full", work=work, log=quiet, special="euromillions", runner=special_runner(5.0, asked=asked))
        assert [a[0] for a in asked] == ["lag1", "lag1", "cross", "lag5", "null", SPECIAL] and asked[-1] == (SPECIAL, "euromillions", 2, 0.5) and asked[0][1:3] == ("pick3", None), asked
        assert stars["special"] is True and stars["specialShape"] == "euromillions" and stars["shape"] == "pick3" and stars["weakest"] == 0.5
        assert stars["specialWords"] == "sees a star that follows one of the previous draw 56.4% of the time instead of 16.7%", stars["specialWords"]
        assert stars["cells"][-1]["byReading"] == 3 and stars["cells"][-1]["readingZ"] == [5.0] * 3 and "recovered" not in stars["cells"][-1]
        assert {k: brief(stars)[k] for k in ("special", "specialWords", "specialShape")} == {k: stars[k] for k in ("special", "specialWords", "specialShape")}
        unseen = run_control("tcn_model", params, shape="eurodreams", mode="full", work=work, log=quiet, special="eurodreams", runner=special_runner(0.4))
        assert unseen["special"] is False and unseen["passed"] is True and unseen["blind"] is False and unseen["label"].startswith("sees a planted signal")
        assert unseen["specialWords"] == "does not see a dream number that follows the previous one 60% of the time instead of 20%", unseen["specialWords"]
        by_loss = run_control("gnn_model", params, shape="joker6", mode="full", work=work, log=quiet, special="jokerplus", runner=special_runner(0.4, verdict="learns"))
        assert by_loss["special"] is True and by_loss["cells"][-1]["byReading"] == 0 and by_loss["specialWords"].startswith("sees a zodiac sign that follows the previous one 54.2% of the time instead of 8.3%")
        # by itself: that cell only and no verdict on the row; a game without special numbers has none
        alone = run_control("tcn_model", params, shape="vikinglotto", work=work, log=quiet, special="vikinglotto", plant=SPECIAL, runner=special_runner(5.0))
        assert [c["plant"] for c in alone["cells"]] == [SPECIAL] and alone["special"] is True and alone["passed"] is None and alone["status"] == "not run" and alone["label"] is None and alone["mode"] == SPECIAL
        for wrong in ({"plant": SPECIAL}, {"plant": "lag5", "special": "eurodreams"}):
            try:
                run_control("tcn_model", params, work=work, log=quiet, runner=special_runner(0.0), **wrong)
                raise AssertionError(f"{wrong} must be refused")
            except ValueError:
                pass
        assert full["special"] is None and full["specialWords"] is None and full["specialShape"] is None, "a game without special numbers"
        lost = run_control("tcn_model", params, shape="eurodreams", work=work, log=quiet, special="eurodreams", plant=SPECIAL,
                           runner=lambda specs: [{"plant": s["plant"], "rho": s["rho"], "seed": s["seed"], "days": [], "error": "killed"} for s in specs])
        assert lost["special"] is None and lost["specialWords"] is None, "runs that failed say nothing about the row"
        assert covers(brief(stars), "full", "pick3", "euromillions") and not covers(brief(full), "full", "pick3", "euromillions") and covers(brief(full), "full", "pick3")
        # with --record it goes on the row's hand-run control, when that is current; else nothing is kept
        with tempfile.TemporaryDirectory() as root:
            assert add_special(root, "vikinglotto", alone, served) is None and load_records(root) == {}
            save_record(root, "vikinglotto", only)
            assert add_special(root, "vikinglotto", alone, dict(served, tcn_windowSize=99)) is None
            assert add_special(root, "vikinglotto", alone, {f"tcn_{k}": v for k, v in params.items()}) and add_special(root, "vikinglotto", alone, {f"tcn_{k}": v for k, v in params.items()})
            both = load_records(root)["vikinglotto/tcn_model"]
            assert both["special"] is True and both["specialWords"].startswith("sees a Viking number") and both["at"] == only["at"] and both["words"] == only["words"]
            assert [c["plant"] for c in both["cells"]] == ["lag1", SPECIAL] and both["status"] == "passed" and both["settings"] == only["settings"]
        # every run of the strongest cell failed to run: no verdict, never 'blind'
        broken = run_control("tcn_model", params, work=work, log=quiet,
                             runner=lambda specs: [{"plant": s["plant"], "rho": s["rho"], "seed": s["seed"], "days": [], "error": "boom"} for s in specs])
        assert broken["status"] == "error" and broken["blind"] is None and broken["passed"] is None and broken["label"] is None

        # some seeds failed to run (2026-12-23: out of memory, a timeout): 'blind' only when they could not have changed it
        def partly(learning, failing, plant="lag1"):
            run, _ = runner({("lag1", 0.5), ("cross", 0.5)} if plant != "lag1" else {("lag1", 0.5, seed) for seed in learning})

            def some(specs):
                return [{"plant": s["plant"], "rho": s["rho"], "seed": s["seed"], "days": [], "error": "killed"}
                        if s["plant"] == plant and s["seed"] in failing else result for s, result in zip(specs, run(specs))]
            return run_control("tcn_model", params, mode="full" if plant != "lag1" else "strongest", work=work, log=quiet, runner=some)
        for learning, failing, status in (((1,), (2,), "error"), ((), (1, 2), "error"), ((), (3,), "blind"), ((1, 2), (3,), "passed")):
            assert partly(learning, failing)["status"] == status, (learning, failing, status, partly(learning, failing))
        assert partly((1,), (2,))["label"] is None and partly((1,), (2,))["blind"] is None
        fair = partly((), (2,), "null")
        assert fair["null"] is None and fair["passed"] is True and "fair history" not in fair["label"], \
            "a fair run that could not be run is no false alarm of the row"
        assert partly((), (1, 2), "cross")["cross"] is None and partly((), (1,), "cross")["cross"] is True
        # a weaker strength whose runs failed is no strength the row was shown not to see
        run, _ = runner({("lag1", 0.5)})
        open_end = run_control("tcn_model", params, work=work, log=quiet, runner=lambda specs: run(specs) if specs[0]["rho"] == 0.5 else [
            {"plant": s["plant"], "rho": s["rho"], "seed": s["seed"], "days": [], "error": "killed"} for s in specs])
        assert open_end["weakest"] == 0.5 and open_end["failedAt"] is None and open_end["words"].endswith("(weaker: no reading, runs failed)")
    assert needed(3) == 2 and needed(5) == 4 and needed(1) == 1 and needed(2) == 2
    # the shape a game is checked on: its own where rows were shown to pass on it, else pick3's (2026-12-23)
    assert (shape_for("pick3"), shape_for("jokerplus"), shape_for("lotto"), shape_for(None)) == ("pick3", "joker6", "pick3", "pick3")
    assert shape_for("keno", "gnn_model") == "keno" and shape_for("keno", "lstm_model") == "pick3" and shape_for("jokerplus", "gnn_model") == "joker6"
    assert shape_for("crypto", "tcn_model") == "pick3" and all(SHAPES[g]["kind"] == "set" for g in SET_GAMES)
    assert all(shape in SHAPES for shape in GAME_SHAPES.values())
    short = brief(seen)
    assert short["weakest"] == 0.2 and short["cells"][0] == {"plant": "lag1", "rho": 0.5, "learns": 2, "seeds": 3, "passed": True,
                                                              "recovered": seen["cells"][0]["recovered"], "achievable": 0.6257, "chance": 0.55}
    assert short["words"] == seen["words"] and short["failedAt"] == 0.1 and short["lag5"] is None
    assert "excessLoss" not in short["cells"][0] and brief(None) is None and label(None) is None
    # a row served with fewer epochs than the schedule's is trained for those, and its control is of those (2026-12-23)
    with tempfile.TemporaryDirectory() as work:
        asked = []

        def spy(specs):
            asked.extend(spec["epochs"] for spec in specs)
            return [{"seed": spec["seed"], "error": None, "days": [day("counts-only", 0.0)]} for spec in specs]
        few = run_control("unified_lstm_tcn_model", dict(params, epochs=5), mode="strongest", work=work, runner=spy, log=quiet)
        run_control("unified_lstm_tcn_model", params, mode="strongest", work=work, runner=spy, log=quiet)
    assert asked == [5] * 3 + [EPOCHS] * 3 and few["epochs"] == 5, asked
    assert not is_current(few, served) and is_current(few, dict(served, unifiedLstmTcn_epochs=5))
    assert not is_current(blind, dict(served, unifiedLstmTcn_epochs=5)), "a manual epochs value makes the control stale"
    # whether a record still describes what is served
    assert is_current(blind, served), "the settings it ran at are the served ones (the rest at the code default)"
    assert not is_current(blind, dict(served, unifiedLstmTcn_windowSize=10)), "another served window: the control is stale"
    assert not is_current(blind, dict(served, unifiedLstmTcn_dropout=0.5)), "a key now in the file with another value"
    assert is_current(blind, dict(served, unifiedLstmTcn_dropout=0.3)), "... or with the value the control ran at"
    assert is_current(dict(blind, atDefault=[]), served), "atDefault is information only: the code default of today decides"
    moved = dict(row_defaults, unifiedLstmTcn_dropout=0.1)
    assert not is_current(blind, served, moved), "a code default that changed since the control: stale"
    assert is_current(blind, dict(served, unifiedLstmTcn_dropout=blind["settings"]["unifiedLstmTcn_dropout"]), moved)
    assert is_current(dict(blind, settings=dict(blind["settings"], unifiedLstmTcn_windowSize=60.0)), served), "60 and 60.0 are one value"
    assert not is_current(None, served) and not is_current({"settings": None}, served) and not is_current(dict(blind, model="x"), served)
    # the version of a row's code (25 Dec 2026): a control of another version, or from before the first, is stale
    gnn, _ = row_params("gnn_model", {})
    of_gnn = {"model": "gnn_model", "settings": served_keys("gnn_model", gnn)}
    assert ROW_CODE["gnn_model"] and of_gnn["settings"][CODE_KEY] == ROW_CODE["gnn_model"] and is_current(of_gnn, {})
    for code in ({}, {CODE_KEY: "2026-01-01"}):
        before = dict({k: v for k, v in of_gnn["settings"].items() if k != CODE_KEY}, **code)
        assert not is_current(dict(of_gnn, settings=before), {}), "the settings are the served ones, the code is not"
    # the Transformer's the same (its reader of 25 Dec 2026): each row by its own version, a control of before is stale
    transformer, _ = row_params("transformer_model", {})
    of_transformer = {"model": "transformer_model", "settings": served_keys("transformer_model", transformer)}
    assert of_transformer["settings"][CODE_KEY] == ROW_CODE["transformer_model"] and is_current(of_transformer, {})
    assert not is_current(dict(of_transformer, settings={k: v for k, v in of_transformer["settings"].items() if k != CODE_KEY}), {})
    # the versions are the marks in the rows' own modules (2026-12-28): a row without one - the LSTM - has none and is one
    # network on every game; a row with one is checked on a set game's own shape
    assert {"gnn_model", "transformer_model", "tcn_model"} <= set(ROW_CODE) and not {"lstm_model", "lstm_smoothed_model"} & set(ROW_CODE)
    assert all(len(mark) == 10 and mark[4] == mark[7] == "-" for mark in ROW_CODE.values()), ROW_CODE
    assert SET_NETWORK == tuple(m for m in ROWS if m in ROW_CODE) and module_mark("LSTM") is None
    # ... and a row without a mark has none: a control that claims one is not of it
    of_lstm = {"model": "lstm_model", "settings": lstm_keys}
    assert CODE_KEY not in lstm_keys and is_current(of_lstm, served) and not is_current(dict(of_lstm, settings=dict(lstm_keys, codeVersion="2026-12-25")), served)
    assert set(ROW_CODE) <= set(ROWS) and CODE_KEY not in trained_settings("gnn_model", dict(gnn, codeVersion="x")), "no setting of the network"
    # a control run by hand is kept per game and row, the newest in place of the one before (2026-12-23)
    with tempfile.TemporaryDirectory() as root:
        assert load_records(root) == {}
        path = save_record(root, "pick3", blind)
        assert path == os.path.join(root, STORE) and load_records(root)["pick3/unified_lstm_tcn_model"]["blind"] is True
        save_record(root, "pick3", dict(seen, model="unified_lstm_tcn_model"))
        save_record(root, "lotto", only)
        kept = load_records(root)
        assert sorted(kept) == ["lotto/tcn_model", "pick3/unified_lstm_tcn_model"], sorted(kept)
        assert kept["pick3/unified_lstm_tcn_model"]["weakest"] == 0.2 and kept["pick3/unified_lstm_tcn_model"]["of"] == "served"
        assert kept["lotto/tcn_model"]["game"] == "lotto" and "excessLoss" not in kept["lotto/tcn_model"]["cells"][0]
        with open(path, "w") as handle:
            handle.write("{not json")
        assert load_records(root) == {}, "an unreadable file holds no control"
    # by hand: a game without a parameter file is checked at the code defaults; a shortened run is never recorded
    with tempfile.TemporaryDirectory() as root:
        assert served_settings(root, "cryptomonth") == {}
        with open(os.path.join(root, "bestParams_lotto.json"), "w") as handle:
            json.dump({"gnn_windowSize": 6}, handle)
        assert served_settings(root, "lotto") == {"gnn_windowSize": 6}
    assert short_schedule("lotto", "pick3", list(SEEDS), DAYS, EPOCHS, 0) is None
    assert short_schedule("lotto", "pick3", list(SEEDS), DAYS, EPOCHS, dlt.TRAIN_SECONDS) is None
    assert short_schedule("lotto", "lotto", list(SEEDS), DAYS, EPOCHS, 0, "gnn_model") is None and short_schedule("lotto", "pick3", list(SEEDS), DAYS, EPOCHS, 0, "gnn_model")
    for case in (("lotto", "lotto6", list(SEEDS), DAYS, EPOCHS, 0), ("pick3", "pick3", [1], DAYS, EPOCHS, 0), ("pick3", "pick3", [1, 1, 1], DAYS, EPOCHS, 0),
                 ("pick3", "pick3", list(SEEDS), 1, EPOCHS, 0), ("pick3", "pick3", list(SEEDS), DAYS, 5, 0), ("pick3", "pick3", list(SEEDS), DAYS, EPOCHS, 10)):
        assert short_schedule(*case), case
    _self_check_writer()
    _self_check_game()
    _self_check_boosting_row()
    print("PlantedControl self-check OK")


def _write_history_before(folder, draws, shape, end=None):
    """write_history as it stood until 2 Jan 2027, statement for statement, for the self-check alone: what the new one must
    still write byte for byte where nothing was wrong, and the behaviour its pins have to fail on."""
    s = dict(SHAPES[shape]) if isinstance(shape, str) else dict(shape)
    os.makedirs(folder, exist_ok=True)
    end = end or datetime.date(2026, 12, 21)
    n = len(draws)
    rows = {}
    for t in range(n):
        day = end - datetime.timedelta(days=int(round((n - 1 - t) * float(s.get("every", 1)))))
        rows.setdefault(day.year, []).append((day, draws[t]))
    special = tuple(s["columns"]) if len(draws[0]) == int(s["positions"]) + int(s.get("specials") or 0) and s.get("specials") else ()
    header = "Datum;" + ";".join([f"Nummer {i + 1}" for i in range(len(draws[0]) - len(special))] + list(special))
    for year, entries in rows.items():
        with open(os.path.join(folder, f"{s.get('name', 'pick3')}-gamedata-NL-{year}.csv"), "w") as handle:
            handle.write(header + "\n")
            for day, values in reversed(entries):
                handle.write(f"{day.isoformat()};" + ";".join(str(int(v)) for v in values) + "\n")
    return folder


def _self_check_writer():
    """
    The writer of the year files (2 Jan 2027), read back through the pipeline's own loader (Helpers.load_data, with
    the column cut the tuners, the controls and the Backtester give it). The loader and the tuner's table are loaded
    here, inside the check: no TensorFlow comes with them.
      - the folder's own year files go before a history is written: a history cut at an origin, and a shorter fair
        history after a planted one, load as exactly what was written (the writer of before loads 855 and 1,380 draws)
      - a cut with `upto` keeps every draw on the date it has in the whole history
      - Pick3 and Keno come out byte for byte as before; written as given (the control's own runs) every shape does
      - each of the seven lottery games loads with its own number of main numbers, legal under the game's rules,
        a fair history with counts a fair draw gives (chi-square inside the 0.1%-99.9% band, ControlHistories
        FAIR_TAIL); the files of before lose the last main number on five of them
    """
    import numpy as np
    try:
        from src import ControlHistories as fair
        from src.Helpers import Helpers
    except ImportError:  # run from src/
        import ControlHistories as fair
        from Helpers import Helpers
    loader = Helpers()

    def loaded(folder, cut=0, special=0):
        """(the dates, the numbers) the loader gives for a folder, oldest first; its own prints are not this check's"""
        with contextlib.redirect_stdout(io.StringIO()):
            numbers = loader.load_data(folder, skipLastColumns=cut, specialColumnCount=special)[5]
        return [day.date() for day in loader.last_loaded_dates], np.asarray(numbers)

    def files(folder):
        found = {}
        for name in sorted(os.listdir(folder)):
            with open(os.path.join(folder, name), "rb") as handle:
                found[name] = handle.read()
        return found

    def refused(call):
        try:
            call()
        except ValueError:
            return True
        return False

    # one table for the columns of a game's files: the tuner's own counts, and the headers of the real year files
    headers = {"lotto": "Datum;Nummer 1;Nummer 2;Nummer 3;Nummer 4;Nummer 5;Nummer 6;Bonus",
               "euromillions": "Datum;Nummer 1;Nummer 2;Nummer 3;Nummer 4;Nummer 5;Ster 1;Ster 2",
               "eurodreams": "Datum;Nummer 1;Nummer 2;Nummer 3;Nummer 4;Nummer 5;Nummer 6;DreamNumber",
               "vikinglotto": "Datum;Nummer 1;Nummer 2;Nummer 3;Nummer 4;Nummer 5;Nummer 6;Viking",
               "keno": "Datum;" + ";".join(f"Nummer {i + 1}" for i in range(20)), "pick3": "Datum;Nummer 1;Nummer 2;Nummer 3",
               "jokerplus": "Datum;Nummer 1;Nummer 2;Nummer 3;Nummer 4;Nummer 5;Nummer 6;Sterrenbeeld"}
    assert set(headers) == set(fair.LOTTERY_GAMES)
    for game in fair.LOTTERY_GAMES:
        cfg = fair.GAME_CONFIG[game]
        main, behind = game_columns(game)
        assert main == cfg["draw_size"] and len(behind) == cfg["skip_last_columns"] + cfg["special_column_count"], game
        assert "Datum;" + ";".join([f"Nummer {i + 1}" for i in range(main)] + list(behind)) == headers[game], game
    assert game_columns("joker6") is None and game_columns("lotto6") is None and game_columns("crypto") is None

    with tempfile.TemporaryDirectory() as tmp:
        # --- the folder is emptied of the game's own year files, and of nothing else ---
        folder = os.path.join(tmp, "stale", "pick3")
        before = os.path.join(tmp, "before", "pick3")
        full = planted_history("pick3", "lag1", 0.5, seed=900002, draws=900)
        origin = LAST_DAY - datetime.timedelta(days=400)
        for write, target in ((write_history, folder), (_write_history_before, before)):
            write(target, full, "pick3")
            write(target, full[:500], "pick3", end=origin)
        dates, numbers = loaded(folder)
        assert np.array_equal(numbers, full[:500]) and dates[-1] == origin and len(dates) == 500, (len(dates), dates[-1])
        assert sorted(os.listdir(folder)) == ["pick3-gamedata-NL-2024.csv", "pick3-gamedata-NL-2025.csv"], sorted(os.listdir(folder))
        # ... the writer of before left the 2026 file of the whole history: the draws the origin is scored on
        dates, numbers = loaded(before)
        assert len(dates) == 855 and dates[-1] == LAST_DAY and sum(day > origin for day in dates) == 355, (len(dates), dates[-1])
        assert "pick3-gamedata-NL-2026.csv" in os.listdir(before) and np.array_equal(numbers[500:], full[-355:])
        # a planted history, then a shorter fair one: the fair one and nothing of the planted years
        planted, null = planted_history("pick3", "lag1", 0.5, seed=900002, draws=1500), planted_history("pick3", "null", 0.0, seed=900003, draws=600)
        for write, target in ((write_history, folder), (_write_history_before, before)):
            write(target, planted, "pick3")
            write(target, null, "pick3")
        dates, numbers = loaded(folder)
        assert np.array_equal(numbers, null) and dates == history_days(600, "pick3"), len(dates)
        assert len(loaded(before)[0]) == 1380, "the writer of before: the fair history with 780 planted draws under it"
        # nothing else goes: another game's files, a file of another kind, a folder beside them
        for name in ("keno-gamedata-NL-2019.csv", "vikinglotto-gamedata-NL-2019.csv", "pick3-returns.tsv", "pick3-gamedata-NL-2019.csv.bak"):
            with open(os.path.join(folder, name), "w") as handle:
                handle.write("kept\n")
        os.makedirs(os.path.join(folder, "weights"))
        write_history(folder, full[:30], "pick3")
        assert sorted(os.listdir(folder)) == ["keno-gamedata-NL-2019.csv", "pick3-gamedata-NL-2019.csv.bak", "pick3-gamedata-NL-2026.csv", "pick3-returns.tsv",
                                              "vikinglotto-gamedata-NL-2019.csv", "weights"], sorted(os.listdir(folder))
        lotto_folder = os.path.join(tmp, "stale", "lotto")
        for name in ("vikinglotto-gamedata-NL-2019.csv", "lotto-gamedata-NL-2019.csv"):
            os.makedirs(lotto_folder, exist_ok=True)
            with open(os.path.join(lotto_folder, name), "w") as handle:
                handle.write("stale\n")
        write_history(lotto_folder, planted_history("lotto", "null", 0.0, 1, draws=20), "lotto")
        assert sorted(os.listdir(lotto_folder)) == ["lotto-gamedata-NL-2026.csv", "vikinglotto-gamedata-NL-2019.csv"], "Lotto's files go, Vikinglotto's are another game's"

        # --- a history cut at an origin keeps its calendar (upto) ---
        days = history_days(900, "pick3")
        assert days[-1] == LAST_DAY and days[499] == origin and history_days(3, "pick3", end=origin)[-1] == origin
        cut = os.path.join(tmp, "cut", "pick3")
        write_history(cut, full, "pick3", upto=500)
        dates, numbers = loaded(cut)
        assert dates == days[:500] and np.array_equal(numbers, full[:500]), dates[-1]
        write_history(cut, full[:500], "pick3")                  # a shorter list without `end`: re-dated to the last day
        assert loaded(cut)[0][-1] == LAST_DAY and loaded(cut)[0] != days[:500]
        # on a shape with half days between draws a shorter list moves older draws by a day even with the right
        # `end`, whenever an odd number of draws is cut off; upto does not
        whole = history_days(1040, "lotto")
        assert history_days(500, "lotto", end=whole[499]) == whole[:500]
        moved = sum(a != b for a, b in zip(history_days(501, "lotto", end=whole[500]), whole[:501]))
        assert moved == 250, moved
        lotto = planted_history("lotto", "lag1", 0.5, seed=3)
        cut = os.path.join(tmp, "cut", "lotto")
        write_history(cut, lotto, "lotto")
        whole_dates, whole_rows = loaded(cut)
        assert whole_dates == whole and whole_rows.shape == (1040, 7)
        write_history(cut, lotto, "lotto", upto=501)
        dates, rows = loaded(cut)
        assert dates == whole[:501] and np.array_equal(rows, whole_rows[:501]), "the first draws of a cut history are the whole history's, bonus and date included"
        assert np.array_equal(loaded(cut, cut=1)[1], lotto[:501])
        write_history(cut, lotto[:501], "lotto", end=whole[500])
        assert np.array_equal(loaded(cut)[1], whole_rows[:501]) and loaded(cut)[0] != whole[:501], "the same draws and bonus, on other dates"
        kept_files = files(cut)
        assert refused(lambda: write_history(cut, lotto, "lotto", upto=0)) and refused(lambda: write_history(cut, lotto, "lotto", upto=1041))
        assert refused(lambda: write_history(cut, lotto[:, :5], "lotto")) and files(cut) == kept_files, "a refused call leaves the folder as it was"

        # --- byte for byte as before: Pick3 and Keno always, every shape when written as given ---
        a, b = os.path.join(tmp, "same", "new"), os.path.join(tmp, "same", "old")
        compared = 0
        for shape, plant, rho, seed, count, end in (("pick3", "lag1", 0.5, 1, None, None), ("pick3", "null", 0.0, 2, 800, None), ("pick3", "cross", 0.2, 3, None, None),
                                                    ("pick3", "lag5", 0.5, 4, 1200, datetime.date(2025, 3, 2)), ("keno", "lag1", 0.5, 1, None, None),
                                                    ("keno", "null", 0.0, 7, 900, datetime.date(2024, 2, 29)), ("keno", "lag1", 0.2, 3, 400, None)):
            history = planted_history(shape, plant, rho, seed, count)
            for given in ({}, {"complete": False}):
                shutil.rmtree(os.path.join(tmp, "same"), ignore_errors=True)
                write_history(a, history, shape, end=end, **given)
                _write_history_before(b, history, shape, end=end)
                assert files(a) == files(b) and len(files(a)) >= 2, (shape, plant, seed, given)
                compared += 1
        # ... the control's own runs (control_folder, what _child trains on): every shape they are run on
        import inspect
        assert "control_folder(" in inspect.getsource(_child) and "write_history(" not in inspect.getsource(_child), "the control's child writes through control_folder"
        for shape in SHAPES:
            for plant in ("lag1", "null"):
                shutil.rmtree(os.path.join(tmp, "same"), ignore_errors=True)
                history = planted_history(shape, plant, 0.5, 2, 300)
                written = control_folder(a, history, shape)
                assert written == os.path.join(a, SHAPES[shape]["name"])
                _write_history_before(b, history, shape)
                assert files(written) == files(b), (shape, plant)
                compared += 1
        for game, s in SPECIAL_SHAPES.items():
            for history in (planted_history(game, SPECIAL, 0.5, 1, 300), planted_history(dict(s), "null", 0.0, 1, 300)):
                shutil.rmtree(os.path.join(tmp, "same"), ignore_errors=True)
                written = control_folder(a, history, dict(s))
                _write_history_before(b, history, s)
                assert files(written) == files(b) and written == os.path.join(a, game), game
                compared += 1
            # a history that carries its special columns is complete already: the same files either way
            shutil.rmtree(os.path.join(tmp, "same"), ignore_errors=True)
            write_history(a, planted_history(game, SPECIAL, 0.5, 1, 300), s)
            _write_history_before(b, planted_history(game, SPECIAL, 0.5, 1, 300), s)
            assert files(a) == files(b), game
        assert compared == 14 + 2 * len(SHAPES) + 2 * len(SPECIAL_SHAPES)
        # not a game's own shape, or a width that is neither the main numbers nor the whole row: refused, not guessed
        assert refused(lambda: write_history(a, planted_history("joker6", "null", 0.0, 1, 50), "joker6"))
        assert refused(lambda: write_history(a, planted_history("lotto", "null", 0.0, 1, 50)[:, :5], "lotto"))
        assert refused(lambda: write_history(a, planted_history("pick3", "null", 0.0, 1, 50), {**SHAPES["pick3"], "name": "crypto"}))

        # --- the seven games through the loader, with each game's own column cut ---
        for game in fair.LOTTERY_GAMES:
            cfg = fair.GAME_CONFIG[game]
            size, skip_last, special_count = cfg["draw_size"], cfg["skip_last_columns"], cfg["special_column_count"]
            main_cut = special_count if special_count > 0 else skip_last          # the main-number load of the Backtester
            behind = skip_last + special_count
            shape = dict(SPECIAL_SHAPES[game]) if game in SPECIAL_SHAPES else dict(SHAPES[game])
            folder = os.path.join(tmp, "games", game)
            # a fair history at the shape's own size, a planted one at 600 draws at most (the loader parses every date)
            for plant, rho, seed, count in (("null", 0.0, 11, shape["draws"]), ("lag1", 0.5, 12, min(600, shape["draws"]))):
                history = planted_history(shape, plant, rho, seed, count)
                write_history(folder, history, shape)
                with open(os.path.join(folder, f"{game}-gamedata-NL-2026.csv")) as handle:
                    assert handle.readline().rstrip("\n") == headers[game], game
                read = {}

                def through(cut):
                    if cut not in read:
                        read[cut] = loaded(folder, cut=cut)
                    return read[cut]
                dates, mains = through(main_cut)
                assert mains.shape == (count, size) and np.array_equal(mains, history), (game, plant, mains.shape)
                assert dates == history_days(count, shape), game
                rows = through(skip_last)[1]                                         # the row the Backtester scores
                assert rows.shape == (count, size + special_count) and np.array_equal(rows[:, :size], history), (game, rows.shape)
                whole_rows = through(0)[1]
                assert whole_rows.shape[1] == size + behind and fair.rule_faults(game, whole_rows) == [], (game, fair.rule_faults(game, whole_rows)[:3])
                if special_count:
                    # the special-only load: today's special era and range (the viking's draws of before 9 June 2021 stay out)
                    since = loader.special_era_start(game)
                    kept = [day for day in dates if since is None or day >= since.date()]
                    special_dates, special = loaded(folder, special=special_count)
                    assert special_dates == kept and special.shape == (len(kept), special_count), (game, special.shape)
                    assert (len(kept) < count) == (game == "vikinglotto") and len(kept) >= 0.9 * count, (game, len(kept))
                    assert set(special.ravel().tolist()) <= set(int(v) for v in loader.special_rule_labels(game)), game
                    assert np.array_equal(special, whole_rows[count - len(kept):, -special_count:]), game
                if plant != "null":
                    continue
                # a fair history: the counts of the main numbers, and of the columns written behind them, are a fair draw's
                assert fair.unfair_counts(game, whole_rows) == {}, (game, fair.unfair_counts(game, whole_rows))
                assert set(fair.frequency_reading(game, whole_rows)) == {"main"} | ({"bonus"} if skip_last else set()) | ({"special"} if special_count else set()), game
                # the columns behind the main numbers: the same for the same history, others with a seed of their own
                # and for another history (on the first 200 draws)
                part = os.path.join(tmp, "part", game)
                write_history(part, history[:200], shape)
                first_files = files(part)
                _, first_rows = loaded(part)
                assert np.array_equal(first_rows, whole_rows[:200]), "drawn draw after draw: the first draws get what they get in the whole history"
                write_history(part, history[:200], shape)
                assert files(part) == first_files, "the same history, the same files"
                if behind:
                    write_history(part, history[:200], shape, seed=5)
                    seeded = loaded(part)[1]
                    assert np.array_equal(seeded[:, :size], history[:200]) and not np.array_equal(seeded[:, size:], first_rows[:, size:]), game
                    write_history(part, planted_history(shape, "null", 0.0, 13, 200), shape)
                    assert not np.array_equal(loaded(part)[1][:, size:], first_rows[:, size:]), "another history draws its own"
                # the files of before - the main numbers alone - under the same cut: five games lose their last main
                # number(s) without a word, and the pin above (the game's own number of main numbers) fails on them
                bare_folder = os.path.join(tmp, "bare", game)
                old = history if game == "lotto" else history[:200]
                _write_history_before(bare_folder, old, shape)
                _, bare = loaded(bare_folder, cut=main_cut)
                assert bare.shape == (len(old), size - behind) and np.array_equal(bare, old[:, :size - behind]), (game, bare.shape)
                assert (bare.shape[1] == size) == (game in ("pick3", "keno")), game
                if game == "lotto":
                    # ... on Lotto the number cut is the highest of each draw: the top third of the numbers is left with
                    # under 0.6 of the draws of the bottom third, in a history with nothing in it
                    counts = np.bincount(bare.ravel(), minlength=46)[1:]
                    assert counts[30:].sum() < 0.6 * counts[:15].sum(), (counts[:15].sum(), counts[30:].sum())
                if game == "jokerplus":
                    # ... and Joker+'s sixth digit is read as the sign
                    _, as_sign = loaded(bare_folder, special=1)
                    assert np.array_equal(as_sign[:, 0], old[:, 5]), "the files of before: digit six in the sign's place"


def _self_check_boosting_row():
    """--row with a boosting row's name (2026-12-28): its own module's control, loaded only then, kept like the others; a
    clear message when it is not there. The module is stood in for, so no boosting library is loaded here."""
    import types
    source = os.path.join(os.path.dirname(os.path.abspath(__file__)), "BoostingBase.py")
    with open(source) as handle:
        assert "def boosting_row_control(game, row, served=None, mode=" in handle.read(), "src/BoostingBase.py: the entry point --row calls"
    names = [f"{package}BoostingBase" for package in ("src.", "")]
    held = {name: sys.modules.get(name) for name in names}
    package = sys.modules.get("src")
    held_attribute = getattr(package, "BoostingBase", None) if package else None
    calls = []

    def control(game, row, served=None, mode="full", seeds=SEEDS):
        if row != "XGBoost Model":
            raise ValueError(f"{row} is not a boosting row")
        calls.append((game, row, mode, list(seeds)))
        return {"model": "xgBoost", "row": row, "shape": game, "status": "blind", "blind": True, "label": BLIND_LABEL, "seconds": 1.0,
                "words": "does not see it", "tilt": True, "cells": [{"plant": "lag1", "rho": 0.5, "learns": 0, "seeds": 3, "passed": False, "edge": 0.05, "edgeSe": 0.01}]}

    def run(argv, module):
        for name in names:
            sys.modules[name] = module
        if package:
            package.BoostingBase = module
        out, err, code = io.StringIO(), io.StringIO(), 0
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = _main(argv)
            except SystemExit as stop:
                code = stop.code
        return code, out.getvalue(), err.getvalue()
    global save_record
    real, kept = save_record, []
    try:
        save_record = lambda root, game, record: kept.append((game, brief(record))) or "the store"
        there, absent = types.SimpleNamespace(boosting_row_control=control), types.SimpleNamespace()
        code, out, _ = run(["--row", "XGBoost Model", "--game", "lotto", "--record"], there)
        assert code == 0 and calls == [("lotto", "XGBoost Model", "ladder", [1, 2, 3])] and "does not see it" in out and "Recorded" in out, (code, out)
        assert kept[0][1]["tilt"] is True and kept[0][1]["cells"][0]["edge"] == 0.05 and kept[0][1]["model"] == "xgBoost"
        for argv, module, said in ((["--row", "XGBoost Model", "--game", "lotto"], absent, "boosting rows' control is not there"),
                                   (["--row", "Nonsense", "--game", "lotto"], there, "is not a boosting row"),
                                   (["--row", "XGBoost Model"], there, "needs --game"),
                                   (["--row", "XGBoost Model", "--game", "lotto", "--set", "x=1"], there, "belong to the deep-learning rows"),
                                   (["--row", "TCN Base Model", "--model", "tcn_model"], there, "give one")):
            code, _, err = run(argv, module)
            assert code == 2 and said in err, (argv, code, err)
    finally:
        save_record = real
        for name in names:
            if held[name] is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = held[name]
        if package:
            if held_attribute is None:
                del package.BoostingBase
            else:
                package.BoostingBase = held_attribute


def _self_check_game():
    """Every row of a game in one command (25 Dec 2026), the trainings replaced by given verdicts."""
    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Predictor.py")) as handle:
        predictor = handle.read()
    assert all(f'"{USE_KEYS[m]}", "{DISPLAY[m]}"' in predictor for m in ("lstm_model", "lstm_smoothed_model")), "Predictor.LSTM_ROWS"
    assert all(f'"{row[3]}", "{row[2]}", "{m}"' in predictor for m, row in ROWS.items() if row[3]), "Predictor.UNIFIED_DL_MODELS"
    assert USE_KEYS["unified_lstm_tcn_model"] == "useUnifiedLstmTcn" and served_rows({}) == list(ROWS)
    # the slow rows last, the others as they stand in ROWS; a row a game does not serve is not added
    assert set(RUN_LAST) < set(ROWS) and run_order(ROWS) == [m for m in ROWS if m not in RUN_LAST] + list(RUN_LAST)
    assert all(m in RUN_LAST for m in ROWS if "lstm" in m) and not set(RUN_LAST) & {"transformer_model", "gnn_model", "autoencoder_model", "tcn_model"}, "a recurrent row waits"
    assert run_timeout(2, 240) == 2880 and run_timeout(2, None) == 14400 and run_timeout(1, 0) == 7200 and run_timeout(1, 240) == 1800
    assert run_order(["lstm_smoothed_model", "lstm_model", "gnn_model"]) == ["gnn_model", "lstm_model", "lstm_smoothed_model"] and run_order(["lstm_smoothed_model", "tcn_model"]) == ["tcn_model", "lstm_smoothed_model"]
    with tempfile.TemporaryDirectory() as root:
        params_file = os.path.join(root, "bestParams_pick3.json")

        def serve(values):
            with open(params_file, "w") as handle:
                json.dump(values, handle)
        serve({"useLstm": False, "useLstmSmoothed": False, "useTcn": False, "useUnifiedLstmTcn": False, "useUnifiedLstmGruTcn": False, "gnn_windowSize": 6})
        now, asked, said, broken = [0.0], [], [], ["transformer_model"]

        def run(model_type, params, shape, mode, at_default, log, **schedule):
            asked.append((model_type, params["windowSize"], shape, mode))
            now[0] += 100
            if model_type in broken:
                broken.remove(model_type)
                raise RuntimeError("no memory")
            learns = lambda specs: [{"plant": s["plant"], "rho": s["rho"], "seed": s["seed"], "error": None, "seconds": 1.0,
                                     "days": [{"verdict": "learns" if s["rho"] >= 0.5 else "counts-only", "excessLoss": -0.1}]} for s in specs]
            return run_control(model_type, params, shape=shape, mode=mode, at_default=at_default, runner=learns, log=lambda m: None, work=root)
        go = lambda **more: run_game(root, "pick3", run=run, log=said.append, clock=lambda: now[0], record=True, **more)
        first = go(budget=150)      # the Transformer fails (100 s), the GNN starts at 100 s, nothing starts at 200 s
        assert [a[0] for a in asked] == ["transformer_model", "gnn_model"] and asked[1][1:] == (6, "pick3", "ladder"), asked
        assert first["transformer_model"] == "error" and first["gnn_model"]["weakest"] == 0.5 and first["autoencoder_model"] == "budget", first
        assert sorted(load_records(root)) == ["pick3/gnn_model"], "a verdict is kept as soon as its row is done"
        asked.clear()
        second = go()               # the GNN's control is current: only the two others run
        assert [a[0] for a in asked] == ["transformer_model", "autoencoder_model"] and second["gnn_model"] == "current", (asked, second)
        assert any("GNN Model: current" in line and "55% of the time" in line for line in said)
        asked.clear()
        assert set(go().values()) == {"current"} and not asked
        # another served window, or another version of the code: that row alone runs again
        serve({"useLstm": False, "useLstmSmoothed": False, "useTcn": False, "useUnifiedLstmTcn": False, "useUnifiedLstmGruTcn": False, "gnn_windowSize": 8})
        go()
        assert [a[:2] for a in asked] == [("gnn_model", 8)], asked
        asked.clear()
        kept = ROW_CODE.get("autoencoder_model")
        ROW_CODE["autoencoder_model"] = "2030-01-01"
        try:
            go()
        finally:
            if kept is None:
                del ROW_CODE["autoencoder_model"]
            else:
                ROW_CODE["autoencoder_model"] = kept
        assert [a[0] for a in asked] == ["autoencoder_model"], asked
        # a longer mode is another question; a ladder is answered by a full control, and full holds the lag5 plant
        asked.clear()
        go(mode="full")
        assert len(asked) == 3 and load_records(root)["pick3/gnn_model"]["lag5"] is True
        asked.clear()
        go(mode="full"), go(), go(mode="strongest")
        assert not asked, asked
        full = load_records(root)["pick3/gnn_model"]
        assert not covers(dict(full, cells=[c for c in full["cells"] if c["plant"] != "lag5"]), "full", "pick3"), "a full control of before 25 Dec 2026"
        assert covers({"status": "blind", "shape": "pick3", "mode": "strongest"}, "full", "pick3") and not covers(full, "full", "joker6")
        # the tuner's control on the gate's record counts too; without --record every row runs and nothing is kept
        os.remove(os.path.join(root, STORE))
        with open(params_file) as handle:
            values = json.load(handle)
        serve(dict(values, tuningGate={"GNN Model": {"planted_control": full}, "Autoencoder Model": {"decision": "kept"}}))
        assert go(mode="full")["gnn_model"] == "current" and [a[0] for a in asked] == ["transformer_model", "autoencoder_model"], asked
        os.remove(os.path.join(root, STORE))
        asked.clear()
        run_game(root, "pick3", run=run, log=said.append)
        assert len(asked) == 3 and load_records(root) == {}
        # every row on, a budget that ends after three rows (100 s each): the quick rows were checked, the recurrent rows wait
        serve({})
        asked.clear()
        short = run_game(root, "pick3", run=run, log=said.append, clock=lambda: now[0], budget=250)
        assert [a[0] for a in asked] == ["tcn_model", "transformer_model", "gnn_model"], asked
        assert list(short)[-4:] == list(RUN_LAST) and short["lstm_model"] == short["autoencoder_model"] == "budget", short
        asked.clear()
        run_game(root, "pick3", run=run, log=said.append, clock=lambda: now[0])
        assert [a[0] for a in asked] == run_order(ROWS), asked
        # a set game: the rows that are another network there are checked on its own shape, the others on Pick3's; a
        # Pick3 shape asked for by hand does not speak for them
        with open(os.path.join(root, "bestParams_keno.json"), "w") as handle:
            json.dump({}, handle)
        asked.clear()
        keno = run_game(root, "keno", run=run, log=said.append, record=True)
        assert [a[0] for a in asked] == run_order(ROWS) and {a[0]: a[2] for a in asked} == {m: "keno" if m in SET_NETWORK else "pick3" for m in ROWS}, asked
        assert keno["gnn_model"]["words"].startswith("sees a number that follows one of the previous draw")
        asked.clear()
        assert set(run_game(root, "keno", run=run, log=said.append, record=True).values()) == {"current"} and not asked
        # the plant in the special numbers alone (2026-12-29): every row, each on its hand-run control when there is one
        with open(os.path.join(root, "bestParams_eurodreams.json"), "w") as handle:
            json.dump({}, handle)

        def alone(model_type, params, shape, mode, at_default, log, special=None, plant=None, **schedule):
            asked.append((model_type, special, plant))
            reads = lambda specs: [{"plant": s["plant"], "rho": s["rho"], "seed": s["seed"], "error": None, "seconds": 1.0,
                                    "days": [{"verdict": "learns" if s["plant"] == "lag1" else "counts-only", "specialReading": {"z": 5.0, "reads": True}}]} for s in specs]
            return run_control(model_type, params, shape=shape, mode=mode, at_default=at_default, runner=reads, log=lambda m: None, work=root, special=special, plant=plant)
        asked.clear()
        run_game(root, "eurodreams", run=alone, log=said.append, record=True, plant=SPECIAL)
        assert [a[0] for a in asked] == run_order(ROWS) and {a[1:] for a in asked} == {("eurodreams", SPECIAL)} and not any(k.startswith("eurodreams") for k in load_records(root)), asked
        assert "not recorded" in said[-1]
        run_game(root, "eurodreams", run=alone, log=said.append, record=True, mode="strongest")
        run_game(root, "eurodreams", run=alone, log=said.append, record=True, plant=SPECIAL)
        kept = {k: v for k, v in load_records(root).items() if k.startswith("eurodreams/")}
        assert len(kept) == len(ROWS) and all(r["special"] is True and r["weakest"] is not None for r in kept.values()), kept
        asked.clear()
        assert set(run_game(root, "eurodreams", run=alone, log=said.append, record=True, plant=SPECIAL).values()) == {"current"} and not asked
        # runs that failed are not recorded for that reason, not for want of a hand-run control (which every row has here)
        for key, r in load_records(root).items():
            if key.startswith("eurodreams/"):
                save_record(root, "eurodreams", dict(r, special=None))
        lost = lambda *a, **k: run_control(*a, **dict(k, log=lambda m: None, runner=lambda specs: [{"seed": s["seed"], "days": [], "error": "killed"} for s in specs]))
        run_game(root, "eurodreams", run=lost, log=said.append, record=True, plant=SPECIAL)
        assert said[-1].endswith("no reading, runs failed"), said[-1]
        by_hand = run_game(root, "keno", shape="pick3", run=run, log=said.append)
        assert {m for m, r in by_hand.items() if r == "network"} == set(SET_NETWORK), by_hand
    assert other_network("keno", "gnn_model", "pick3") and other_network("lotto", "gnn_model", "pick3")
    assert not other_network("keno", "lstm_model", "pick3") and other_network("keno", "tcn_model", "pick3") and not other_network("pick3", "tcn_model", "pick3") and not other_network("pick3", "gnn_model", "pick3")
    assert not other_network("keno", "gnn_model", "keno")
    assert other_network("euromillions", "transformer_model", "pick3") and not other_network("pick3", "transformer_model", "pick3")
    assert not other_network("jokerplus", "transformer_model", "joker6") and not other_network("shares", "transformer_model", "pick3")
    assert not other_network("cryptoweek", "gnn_model", "pick3") and not other_network("lotto", "gnn_model", "lotto6")


def _train_check():
    """
    Trains the Transformer and the LSTM at small settings on a short pick3-shaped history (CPU): each must read
    'learns' on the strong lag-1 plant and must not on the fair one. Proves the instrument end to end - the child
    process, the row's own run() and learning check - in about two minutes.
    """
    started = time.time()
    settings = {
        "transformer_model": {"windowSize": 10, "learningRate": 0.001, "dropout": 0.1, "l2Regularization": 0.0001,
                              "batchSize": 32, "dModel": 32, "numLayers": 1, "numHeads": 2, "keyDim": 16, "ffnFactor": 2,
                              "earlyStopPatience": 10, "reduceLearningRatePatience": 5, "reduceLearningRateFactor": 0.5,
                              "labelSmoothing": 0.0},
        "lstm_model": {"windowSize": 4, "learningRate": 0.003, "dropout": 0.1, "batchSize": 32, "lstm_units": 32,
                       "earlyStopPatience": 10, "reduceLearningRatePatience": 5, "reduceLearningRateFactor": 0.5},
    }
    for model_type, params in settings.items():
        record = run_control(model_type, params, mode="full", seeds=(1,), days=2, epochs=25, draws=1500, jobs=1,
                             strengths=(0.5,), threads=4)
        assert record["passed"] is True and record["blind"] is False and record["weakest"] == 0.5, record
        assert record["null"] is True, f"{model_type} read 'learns' on a fair history: {record['cells']}"
        assert record["cells"][0]["recovered"] > 0.2, record["cells"][0]
    print(f"PlantedControl train check OK ({time.time() - started:.0f} s)")


def _boosting_row(parser, args):
    """
    --row with a boosting row's name (2026-12-28): the control those rows keep in their own module
    (src/BoostingBase.boosting_row_control), loaded only here, since it brings the boosting libraries. Its record has
    this module's form; --record keeps it beside the others.
    """
    if not args.game:
        parser.error("--row of a boosting row needs --game: its control has the game's own shape")
    if args.set or args.shape or args.plant or args.days != DAYS or args.epochs != EPOCHS or args.train_seconds or args.device != "cpu":
        parser.error("--set, --shape, --plant, --days, --epochs, --train-seconds and --device belong to the deep-learning rows")
    try:
        try:
            from src import BoostingBase as boosting
        except ImportError:  # run from src/
            import BoostingBase as boosting
        control = boosting.boosting_row_control
    except (ImportError, AttributeError) as error:
        parser.error(f"{args.row!r} is no deep-learning row, and the boosting rows' control is not there "
                     f"(src/BoostingBase.boosting_row_control: {error})")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if args.record and len(set(seeds)) < len(SEEDS):
        parser.error(f"--record keeps a verdict of the full schedule only (at least {len(SEEDS)} seeds)")
    try:
        record = control(args.game, args.row, served=served_settings(root, args.game), mode=args.mode, seeds=seeds)
    except ValueError as error:
        parser.error(str(error))
    print(f"Verdict: {record.get('label') or record.get('status')} ({record.get('seconds') or 0:.0f} s)")
    if record.get("words"):
        print(f"  {record.get('row') or args.row} {record['words']}")
    if args.out:
        with open(args.out, "w") as handle:
            json.dump(record, handle, indent=1)
    if args.record:
        if record.get("status") in ("passed", "blind"):
            print(f"Recorded as the control of {args.game}'s {record.get('row') or args.row}: {save_record(root, args.game, record)}")
        else:
            print(f"Not recorded: the control gave no verdict ({record.get('status')})")
    return 0


def _main(argv=None):
    parser = argparse.ArgumentParser(description="The planted positive control of a deep-learning row")
    parser.add_argument("--child", help=argparse.SUPPRESS)
    parser.add_argument("--train-check", action="store_true", help="train two small rows on a planted and a fair history")
    parser.add_argument("--game", help="read the served settings of this game (bestParams_<game>.json with the manual overrides)")
    parser.add_argument("--model", choices=sorted(ROWS), help="the row (default: every deep-learning row the game serves)")
    parser.add_argument("--row", help="the row by its name on the pages, e.g. \"TCN Base Model\"; a boosting row's name runs the "
                                      "boosting rows' own control (src/BoostingBase.py) and needs --game")
    parser.add_argument("--all", action="store_true", help="every deep-learning row the --game serves (the same as leaving --model out)")
    parser.add_argument("--budget", type=float, default=0, help="every row of a game: start no new row after this many seconds (0: none)")
    parser.add_argument("--shape", default=None, choices=sorted(SHAPES), help="the planted shape (default: the game's, shape_for)")
    parser.add_argument("--mode", default="ladder", choices=MODES)
    parser.add_argument("--plant", choices=(SPECIAL,), help="this plant alone, at the strongest strength: the special numbers "
                                                             f"of {', '.join(SPECIAL_SHAPES)} (needs --game)")
    parser.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    parser.add_argument("--days", type=int, default=DAYS)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--train-seconds", type=int, default=0, help="a second cap per training run, in seconds (0: none)")
    parser.add_argument("--device", default="cpu", choices=("cpu", "gpu"))
    parser.add_argument("--jobs", type=int, default=1, help="runs at a time (one per seed)")
    parser.add_argument("--threads", type=int, default=4, help="TensorFlow threads per run")
    parser.add_argument("--set", action="append", default=[], metavar="name=value",
                        help="a setting to run at instead of the served one (the tuner's unprefixed name), e.g. windowSize=10")
    parser.add_argument("--out", help="write the full record to this file")
    parser.add_argument("--record", action="store_true",
                        help="keep the verdict as this game's hand-run control of the row (config/plantedControls.json): "
                             "the pages show it while the served settings are the ones it ran at. Needs --game, no --set")
    args = parser.parse_args(argv)
    if args.child:
        return _child(args.child)
    if args.train_check:
        return _train_check()
    if args.row:
        if args.model:
            parser.error("--row and --model name the same thing: give one")
        args.model = next((m for m, name in DISPLAY.items() if args.row in (name, m)), None)
        if args.model is None:
            return _boosting_row(parser, args)
    if args.plant and (special_shape(args.game) is None or args.shape or args.mode != "ladder"):
        parser.error(f"--plant {SPECIAL} is for a --game with special numbers ({', '.join(SPECIAL_SHAPES)}), on its own shape and without --mode")
    if args.all and (args.model or not args.game):
        parser.error("--all runs every row of one game: name --game and leave --model out")
    if not args.model and not args.game:
        return _self_check()
    if args.budget < 0 or (args.budget and args.model):
        parser.error("--budget is a number of seconds for every row of a game: not negative, and not with --model")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if args.record and (not args.game or args.set):
        parser.error("--record keeps a control of the SERVED settings: name --game and leave --set out")
    shape = args.shape or (shape_for(args.game, args.model) if args.model else None)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    # every row of a game: each on its own shape (shape_for), so only a shape asked for by hand is one to refuse
    short = short_schedule(args.game, shape or shape_for(args.game), seeds, args.days, args.epochs, args.train_seconds, args.model)
    if args.record and short:
        parser.error(f"--record keeps a verdict of the full schedule only ({short})")
    if not args.model:
        if args.set:
            parser.error("--set is a setting of one row: name --model")
        done = run_game(root, args.game, mode=args.mode, shape=shape, budget=args.budget, record=args.record, seeds=seeds, days=args.days,
                        epochs=args.epochs, train_seconds=args.train_seconds or None, device=args.device, jobs=args.jobs, threads=args.threads, plant=args.plant)
        if args.out:
            with open(args.out, "w") as handle:
                json.dump(done, handle, indent=1)
        kind = lambda r: r if isinstance(r, str) else "run" if (r.get("special") is not None if args.plant else r.get("status") in ("passed", "blind")) else "none"
        said = lambda word: [DISPLAY[m] for m, r in done.items() if kind(r) == word]
        print(f"{args.game}: {len(said('run'))} rows run, {len(said('current'))} still current"
              + "".join(f", {what}: {', '.join(said(word))}" for word, what in (("none", "no verdict"), ("network", "another network on this game"), ("budget", "left for the next run"), ("error", "failed")) if said(word)))
        return 0
    served = served_settings(root, args.game) if args.game else {}
    params, defaulted = row_params(args.model, served)
    for item in args.set:
        name, _, text = item.partition("=")
        try:
            params[name] = json.loads(text)
        except ValueError:
            params[name] = text
        defaulted = [d for d in defaulted if d != name]
    print(f"Planted control of {DISPLAY[args.model]} on {f'the special numbers of {args.game}' if args.plant else f'the {shape} shape'} at {json.dumps(trained_settings(args.model, params), sort_keys=True)}")
    record = run_control(args.model, params, shape=shape, mode=args.mode, seeds=seeds,
                         days=args.days, epochs=args.epochs, train_seconds=args.train_seconds or None, device=args.device,
                         jobs=args.jobs, threads=args.threads, at_default=defaulted, special=special_shape(args.game), plant=args.plant)
    print(f"Verdict: {record['label'] or (f'the {SPECIAL} plant only' if args.plant else record['status'])} ({record['seconds']:.0f} s)")
    for words in (record["words"], record["lag5Words"], record["specialWords"]):
        if words:
            print(f"  {DISPLAY[args.model]} {words}")
    if args.out:
        with open(args.out, "w") as handle:
            json.dump(record, handle, indent=1)
    else:
        print(json.dumps(brief(record), indent=1))
    if args.record and args.plant:
        stored = add_special(root, args.game, record, served)
        print(f"Added to the hand-run control of {args.game}'s {DISPLAY[args.model]}: {stored}" if stored else
              "Not recorded: runs failed, so there is no reading" if record["special"] is None else
              "Not recorded: the row has no hand-run control that is current for the served settings (run it with --record first)")
    elif args.record:
        if record["status"] in ("passed", "blind"):
            print(f"Recorded as the control of {args.game}'s {DISPLAY[args.model]}: {save_record(root, args.game, record)}")
        else:
            print(f"Not recorded: the control gave no verdict ({record['status']})")
    return 0


if __name__ == "__main__":
    _main()
