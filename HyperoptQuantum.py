import os, argparse, json, sys, time, functools, math, copy, inspect
# Pin the BLAS pools before numpy is imported: with trials running in parallel
# processes (HyperoptRunner) each would otherwise spin up a 16-thread OpenBLAS
# pool; the statevector batches are small, one thread per trial is the fast
# configuration, and the Backtester workers of collect_score_table need it too.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
from multiprocessing import cpu_count
import numpy as np
from art import text2art

from sklearn.metrics import roc_auc_score

from src.Backtester import Backtester
from src.DataLoader import DataLoader
from src.Helpers import Helpers
from src.HyperoptRunner import open_study, fail_stale_running_trials, optimize_study, install_sigterm_handler
from src.ModelFactory import BASE_MODEL_NAMES, build_models, expected_model_names, prepare_foundation_scores
from src.QuantumModels import (fit_quantum_kernel, fit_quantum_vqc, fit_classical_svm, ranking_scores,
                               ENCODING_SCALE_DEFAULT, SVM_GAMMA_DEFAULT)
from src.Lockbox import load as load_lockbox, split_rows as lockbox_split, describe as describe_lockbox
from src.TuningGate import challenge, make_defaults, evaluate_reference
from src import TuningResult as tres
from src import SearchRanges as sranges
from src import StudyArchive as sarchive
from src.TuningScore import score_bets_by_day, attrs_for_trial, day_series

# Reuse the per-game min/max/draw_size/skip_last_columns/special_column_count
# table and the (day, number) -> [scores, label] table builder instead of
# redefining them - TrainMetaLearner.py trains the quantum artifacts on
# exactly these, so tuning against a private copy could silently drift. The
# same goes for the positional games' (Pick3, Joker+) positional table,
# per-position fit and argmax-ticket scoring: the trial classifier must be
# fitted and played exactly the way the persisted artifact will be.
from HyperoptStatistics import GAME_CONFIG
from src.MarketData import PERIOD_MARKETS
# The fixed design and the seed average (2026-12-22) are the RL tuner's: one implementation for the two tuners whose
# trials are seed-averaged (run_history: every study of a run starts fresh; its DESIGN_STAMP: a study from before the
# default search starts fresh even in a run that continues).
from HyperoptRLTicket import (design_points, drop_waiting, enqueue_design, requeue_stopped, run_history,
                              run_ranges, seed_average)
from TrainMetaLearner import (
    build_training_table, load_meta_score_table, save_meta_score_table, meta_table_kind, meta_table_start_index,
    history_draw_digests,
    build_positional_training_table, fit_position_models, evaluate_positional_holdout, positional_profit,
    positional_positions, POSITIONAL_CLASSES,
)

helpers = Helpers()

LOCK_FILE = os.path.join(os.getcwd(), "process.lock")

# A game needs at least this many collected backtest days before the day
# split leaves a holdout worth scoring - below that the mean-per-day
# objective is mostly draw luck.
MIN_EVALUATION_DAYS = 10

# The day split (21 Dec 2026), over the score table left after the lockbox:
# each trial's classifier is fitted on the days before TRAIN_DAY_FRACTION and
# scored on the days from there up to TRAINER_REPORT_FRACTION; the days from
# TRAINER_REPORT_FRACTION on are never fitted or scored here. They are the
# held-out days TrainMetaLearner.fit_meta_model and fit_positional_meta_model
# report the quantum, VQC and SVM rows on (their chronological 80/20 split of
# the same table), so those reports are not read on days the parameters were
# selected on. Until 21 Dec 2026 the tuner fitted on the first 75% and scored
# the last 25%, which held the trainer's whole report window. The holdout
# keeps its 25% share: a tuner RANKS trials by this number, so it needs a
# steadier signal than the trainer's printed check. _self_check_split holds
# the two splits against each other on one table.
TRAIN_DAY_FRACTION = 0.55
TRAINER_REPORT_FRACTION = 0.8


def tuning_day_bounds(n_days):
    """(end of the fitted days, end of the scored days) for a table of n_days, the scored days [first, second)."""
    return int(n_days * TRAIN_DAY_FRACTION), int(n_days * TRAINER_REPORT_FRACTION)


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
            f.write(str(os.getpid()))
        return True
    except FileExistsError:
        return False

def remove_lock():
    """Removes the lock file."""
    try:
        os.remove(LOCK_FILE)
    except FileNotFoundError:
        pass

def print_intro():
    ascii_art = text2art("Quantum Hyperopt")
    print("============================================================")
    print("Quantum Hyperopt")
    print("Licence : MIT License")
    print(ascii_art)
    print("Find best parameters for the quantum meta-learner models and their classical SVM control")


# --- The default search (2026-12-22, decided on the review of 61,788 past trials) -----------------------------------
# What the old box found (4,365 trials, 216 gated row-weeks, and a grid check of 1,450 fits under the ranking of
# 21 Dec): the parameters explain nothing (out-of-bag R2 0.003 / -0.025 / -0.041), one fit moves 0.60-1.15 SE with
# its seed while seed-averaged configurations differ by 0.00-0.73 SE, and a study's top decile came 80-87% from two
# weeks. So a study is no longer a box a sampler walks through:
#
# - A FIXED DESIGN: one searched knob per row on four values (row_design), the same points every run, enqueued
#   instead of sampled - a configuration is then scored on new draws run after run, the one way a weak effect can
#   add up. The encoding scale is 0.1-0.75 by 0.05 on every game since 28 Dec 2026, the points 0.1, 0.2, 0.4 and
#   0.75, around the decided 0.2; the RBF gamma 0.01-1 (log), the points 0.01, 0.05, 0.2 and 0.5, around 0.05. Until
#   then the scale was 0.5-2.0 on the five set games and spread over 0.1-2.0 elsewhere (0.1, 0.75, 1.35, 2.0), the
#   gamma 0.01-10 (0.1, 0.25, 1, 3): from scale 1.0 up the kernel recovers about 0.4 of a planted signal or less
#   and from gamma 1 up the control 0.6 or less, and the best region was never tried by the kernel ("The kernel
#   width" in src/QuantumModels.py). The choice came from real holdouts ("0.25 read lowest on lotto and keno"), and
#   those cannot tell a width: without a signal every width scores the same but for luck, and one that would show a
#   weak signal does not beat the gate's margin. The planted self-check of src/QuantumModels.py is what holds the
#   widths now, not this search. -t above the design's size adds sampled trials behind it, -t below takes its first
#   points; a point outside this run's own --ranges is left out.
# - FIXED_PARAMS: the knobs no longer searched, each a one-value range in its suggest call (never a removed call:
#   Predictor would go on serving the stale key while the gate scored the code default). The two lists (the kernel
#   rows' maxTrainSamples, the VQC's batch size) keep their values in the call and are held to one through the
#   --choices path (HELD): 12 served list values differ from the fixed ones, and a served value outside a list
#   narrowed in code raises in the gate's FixedTrial - the incumbent then "could not be scored" and blocks nothing.
#   src/ResetServedParams.py reads FIXED_PARAMS to reset what is served; --ranges / --choices widen a knob again
#   for one run. quantumVqc_epochs is fixed at 60 (30-120 read within +-0.04 z; 120 at batch 64 cost 270 s against
#   87) while the untuned default the gate reverts to stays the model's own 80 (QUANTUM_DEFAULTS).
# - SEEDS: a trial is the mean of SEEDS fits (seeded_models), and so are the gate's references - they go through
#   the same objective. The first seed is the factories' own (0, what TrainMetaLearner fits the artifact with). The
#   record's standard error holds the seed spread and its per-day series is the seeds' mean per day (seed_average).
#   --trial-timeout is the budget of one fit's worth: a trial and a reference get it once per seed, so a served
#   parameter set that fitted inside the budget before is still scored.
# - Four trials per study (trials_for), -d 300 as before; -t and -d override them for a run.
# - A fresh history (run_history): every study of a run starts fresh, its earlier trials archived and removed
#   first (src/StudyArchive.ensure) - after 21 Dec they are on another ranking and window anyway, and a fixed
#   design reads none. --continue-history keeps them, except in a study from before QUANTUM_DESIGN_STAMP: the held
#   lists cannot continue in a stored study (Optuna refuses a changed list), and trials of the old widths would steer
#   the sampled ones back to them (28 Dec 2026).
ENCODING_SCALE_RANGE = (0.1, 0.75, 0.05)      # low, high, step
SVM_GAMMA_RANGE = (0.01, 1.0)                 # log
ENCODING_SCALE_DESIGN = (0.1, 0.2, 0.4, 0.75)
SVM_GAMMA_DESIGN = (0.01, 0.05, 0.2, 0.5)
DESIGN_SIZE = 4
QUANTUM_DESIGN_STAMP = "20261228T105449Z"
SEEDS = (0, 1, 2)
FIXED_PARAMS = {
    "quantumKernel_encodingLayers": 2, "quantumKernel_C": 1.0, "quantumKernel_maxTrainSamples": 2000,
    "quantumVqc_numLayers": 2, "quantumVqc_learningRate": 0.05, "quantumVqc_epochs": 60, "quantumVqc_batchSize": 128,
    "classicalSvm_C": 1.0, "classicalSvm_maxTrainSamples": 2000,
}
HELD = {key: sranges.Choices((str(FIXED_PARAMS[key]),)) for key in
        ("quantumKernel_maxTrainSamples", "quantumVqc_batchSize", "classicalSvm_maxTrainSamples")}
# the one knob each row still searches
DESIGN_KEYS = {"quantum_kernel": "quantumKernel_encodingScale", "quantum_vqc": "quantumVqc_encodingScale",
               "classical_svm": "classicalSvm_gamma"}


def quantum_history(asked, continue_history=False, now=None):
    """run_history for these studies: --continue-history keeps no trial from before QUANTUM_DESIGN_STAMP."""
    history = run_history(asked, continue_history, now)
    history[""] = sarchive.latest(history[""], QUANTUM_DESIGN_STAMP)
    return history


def row_design(variant_name, game):
    """
    The fixed design of a row: [{key: value}] over its one searched knob (DESIGN_KEYS), the encoding scale of the two
    quantum rows and the gamma of the RBF control. The same list on every call and, since 28 Dec 2026, on every game.
    """
    values = SVM_GAMMA_DESIGN if variant_name == "classical_svm" else ENCODING_SCALE_DESIGN
    return [{DESIGN_KEYS[variant_name]: value} for value in values]


def trials_for(variant_name, game, asked=None):
    """The trials of a row's study: -t when given, else its design's size."""
    return int(asked) if asked is not None else len(row_design(variant_name, game))


def _one(trial, kind, name, **kwargs):
    """A fixed knob as a one-value range of its kind (FIXED_PARAMS): suggested, so it is recorded, served and gated."""
    value = FIXED_PARAMS[name]
    return getattr(trial, f"suggest_{kind}")(name, value, value, **kwargs)


def suggest_quantum_kernel(trial, game=None):
    """
    Search space for QuantumKernelClassifier on `game`. The suggest names ARE
    the bestParams keys fit_quantum_kernel reads (see src/QuantumModels.py), so
    study.best_params can be merged into bestParams_<game>.json verbatim.
    nQubits stays a single-value categorical: 4 qubits (16 amplitudes) is the
    README quantum track's deliberate starting width, but routing it through
    Optuna anyway makes the tuned value land in the json for TrainMetaLearner
    to read and turns a future widening into a one-list change here.

    Since 2026-12-22 (the default search's comment above) the encoding scale
    (the kernel bandwidth, see README) is the one searched knob -
    ENCODING_SCALE_RANGE on every game since 28 Dec 2026 - and layers, C and
    the sample cap are fixed: C and layers read within 0.008-0.06 hits across their levels on all five set
    games, the sample cap showed no direction and 4000 costs 2.5x. The cap's
    list keeps its three values here; a trial is held to 2000 (HELD).
    """
    low, high, step = ENCODING_SCALE_RANGE
    return {
        "quantumKernel_nQubits": trial.suggest_categorical("quantumKernel_nQubits", [4]),
        "quantumKernel_encodingLayers": _one(trial, "int", "quantumKernel_encodingLayers"),
        "quantumKernel_encodingScale": trial.suggest_float("quantumKernel_encodingScale", low, high, step=step),
        "quantumKernel_C": _one(trial, "float", "quantumKernel_C", log=True),
        "quantumKernel_maxTrainSamples": trial.suggest_categorical("quantumKernel_maxTrainSamples", [1000, 2000, 4000]),
    }


def suggest_quantum_vqc(trial, game=None):
    """
    Search space for VariationalQuantumClassifier on `game` - same key-name
    contract as suggest_quantum_kernel. Since 2026-12-22 the encoding scale is
    the one searched knob (as the kernel's); learning rate (rank correlation
    -0.06 with the score), layers (z 0.01 / -0.10 / 0.04 / 0.03 at 16 / 36 /
    64 / 101 s a fit), epochs (z within 0.04) and batch size (64 is 3-5x
    slower for nothing) are fixed. epochs keeps its step of 30 and the batch
    size its list of three (held to 128, HELD), for a run that widens them.
    """
    low, high, step = ENCODING_SCALE_RANGE
    return {
        "quantumVqc_nQubits": trial.suggest_categorical("quantumVqc_nQubits", [4]),
        "quantumVqc_numLayers": _one(trial, "int", "quantumVqc_numLayers"),
        "quantumVqc_encodingScale": trial.suggest_float("quantumVqc_encodingScale", low, high, step=step),
        "quantumVqc_learningRate": _one(trial, "float", "quantumVqc_learningRate", log=True),
        "quantumVqc_epochs": _one(trial, "int", "quantumVqc_epochs", step=30),
        "quantumVqc_batchSize": trial.suggest_categorical("quantumVqc_batchSize", [64, 128, 256]),
    }


def suggest_classical_svm(trial, game=None):
    """
    Search space for the quantum kernel's classical control
    (RbfKernelClassifier), same key-name contract. nFeatures mirrors the
    quantum rows' nQubits and stays 4 so the two rows keep reducing to the
    same width; gamma is the RBF width. Since 2026-12-22 gamma is the one
    searched knob, on the design's four values (SVM_GAMMA_DESIGN), and since
    28 Dec 2026 its range ends at 1 instead of 10: above it the row recovers
    about half of a planted signal or less;
    C (within 0.013-0.054 hits across its levels) and the sample cap (no
    direction; 0.6 / 1.6 / 5.3 s) are fixed, the same on every game.
    """
    return {
        "classicalSvm_nFeatures": trial.suggest_categorical("classicalSvm_nFeatures", [4]),
        "classicalSvm_gamma": trial.suggest_float("classicalSvm_gamma", *SVM_GAMMA_RANGE, log=True),
        "classicalSvm_C": _one(trial, "float", "classicalSvm_C", log=True),
        "classicalSvm_maxTrainSamples": trial.suggest_categorical("classicalSvm_maxTrainSamples", [1000, 2000, 4000]),
    }


def row_suggest(suggest_func, game, ranges=None):
    """A row's suggest function on a game as a run sees it: the lists held by default (HELD), then the run's own
    --ranges / --choices. A gate reference (a FixedTrial) is scored as it is, whatever the range or the list."""
    return sranges.with_ranges(functools.partial(suggest_func, game=game), run_ranges(HELD, ranges))


# The champion/challenger gate (src/TuningGate.py, since 14 Oct 2026 for these
# studies too - the last tuner that wrote its run's best trial ungated): a
# run's best trial is written only if it beats the served parameters AND the
# untuned defaults, both re-scored on this run's holdout with this objective;
# the defaults are served back when they beat both. QUANTUM_DEFAULTS is what
# fit_quantum_kernel / fit_quantum_vqc / fit_classical_svm serve when
# bestParams_<game>.json has none of their keys (src/QuantumModels.py), the
# "default" reference. The three widths are decided values (28 Dec 2026, "The
# kernel width" in src/QuantumModels.py). Until then the scales were 1.0, and a
# revert served that back; classicalSvm_gamma was sklearn's "scale", for which
# 0.25 stood in here because a FixedTrial holds no text for a float parameter.
# quantumVqc_epochs 80 is off the study's 30-step grid; FixedTrial uses it as
# it is.
QUANTUM_DEFAULTS = {
    "quantum_kernel": {"quantumKernel_nQubits": 4, "quantumKernel_encodingLayers": 2, "quantumKernel_encodingScale": ENCODING_SCALE_DEFAULT,
                       "quantumKernel_C": 1.0, "quantumKernel_maxTrainSamples": 2000},
    "quantum_vqc": {"quantumVqc_nQubits": 4, "quantumVqc_numLayers": 2, "quantumVqc_encodingScale": ENCODING_SCALE_DEFAULT,
                    "quantumVqc_learningRate": 0.05, "quantumVqc_epochs": 80, "quantumVqc_batchSize": 128},
    "classical_svm": {"classicalSvm_nFeatures": 4, "classicalSvm_gamma": SVM_GAMMA_DEFAULT, "classicalSvm_C": 1.0,
                      "classicalSvm_maxTrainSamples": 2000},
}
# the served rows the gate's records are written under (bestParams["tuningGate"][row])
VARIANT_ROWS = {"quantum_kernel": "QuantumMetaLearner Model", "quantum_vqc": "QuantumVQC Model",
                "classical_svm": "ClassicalSVM Model"}
GATE_ENABLED = True
GATE_MARGIN = 0.0
# The challenger must also win by GATE_SE_MARGIN standard errors of its own
# score (TuningGate.challenge se_margin, as the boosting tuner since 13 Oct
# 2026): a run's best of n trials sits above a single reference by selection
# alone. Both objectives carry a standard error since 14 Oct 2026 - the
# positional score through TuningScore, the hits score as the standard
# error of the per-day hits.
# 2.5 since 27 Oct 2026 (1 until then): a quantum score is one fit, and a
# fit is mostly its seed - the training subsample (always active: 5,310-
# 12,390 table rows against maxTrainSamples of 1,000-4,000) and, for the
# VQC, its initial angles and batch order. One configuration refitted with
# other seeds on production's 25 Oct tables moved by a median 0.88 SE
# (kernel), 0.97 (SVM) and 0.84 (VQC), while seed-averaged configurations
# differed by 0-0.59 SE; the defaults moved 1.28 SE from one week to the
# next. So at one SE the gate replaced on seed luck: 34-46% of the rows a
# week in a simulation on fair-game data, and the 15 replacements of 18 Oct
# lost a median 1.41 SE when re-scored on 25 Oct (the three that had won by
# 2 SE or more, 3.44 - lotto QuantumMetaLearner from +2.36 SE to -5.21).
# At 2.5 SE the same simulation replaces 2-5% per row-week - still seed luck
# when it happens (no configuration predicts a fair draw), but rarely. The
# revert keeps the challenger's margin (revert_margin None): a margin-free
# revert here would compare two single fits, a coin flip on the seed.
GATE_SE_MARGIN = 2.5

# The variety rule (12 Nov 2026: the same gate everywhere, the weekly chain included). A trial's holdout
# prediction IS a ticket per holdout day - the top draw_size numbers of the day's ranking (the ticket Predictor plays
# from a meta-learner, sorted: a set of numbers) on the per-number games, the argmax ticket (in slot order) on Pick3
# and Joker+ - so the draws measure applies: a parameter set whose classifier gave the same ticket on VARIETY_LINE or
# more of the holdout days is input-blind (src/TuningResult.variety_of_tickets), neither written nor served back, and
# it blocks nothing (TuningGate.challenge(variety=True)). A classifier that ignores the base models' scores ranks the
# numbers the same way every day, which is exactly what this catches. Not on the market games (crypto, shares): their
# argmax "ticket" is a bin per instrument, a position that may rightly stay the same through a trend - their records
# carry no input_blind and the rule changes nothing there. main() sets the line (--variety-line, else
# config/tuning.json, else 0.95); tune_game(variety_line=None) leaves it off.
VARIETY_LINE = tres.DEFAULT_VARIETY_LINE
# This run's own search ranges and study tag (--ranges, --study-tag; src/SearchRanges.py, 1 Dec 2026). Module
# globals like VARIETY_LINE: the trial processes inherit them through the fork.
RANGES = {}
STUDY_TAG = None
# History (2026-12-22, src/StudyArchive.py): what StudyArchive.ensure is given for this run's studies - main() sets
# run_history (every study starts fresh unless --continue-history); None (a caller of tune_game that sets nothing)
# continues the studies
HISTORY = None
# What the trial processes and the gate's reference children report as "current" in the result file (12 Nov 2026):
# set in the parent before a reference is forked (the child inherits it), "trial" otherwise. A quantum fit takes
# seconds to minutes on a fixed table, so "current" is per trial / per reference, without a draw (day/days None);
# the score table's backtest, before the studies, reports its days as role "table".
CURRENT_ROLE = "trial"
RESULT_THROTTLE_SECONDS = 5.0

# (study suffix, factory bound to that variant's bestParams keys, search space)
VARIANTS = [
    ("quantum_kernel", fit_quantum_kernel, suggest_quantum_kernel),
    ("quantum_vqc", fit_quantum_vqc, suggest_quantum_vqc),
    # the classical control is tuned by the same objective on the same split,
    # so its row is not handicapped against tuned quantum rows
    ("classical_svm", fit_classical_svm, suggest_classical_svm),
]


def collect_score_table(dataset_name, game_cfg, path, days_back, lockbox=None, progress=None):
    """
    Same data-collection pass as TrainMetaLearner.train_meta_learner: backtest
    the 8 base models with collect_scores=True over the last days_back draws.
    Run ONCE per game and cached across the three studies - the backtest is
    the expensive part (XGBoost genuinely trains per day) while the tunables
    only affect the quantum classifier fitted on top, so re-collecting per
    trial or per study would multiply minutes of work for identical tables.
    Returns (results, model_names, main_actual_key, lockbox_withheld, dates)
    or None when the game has no usable data; lockbox_withheld is how many
    table days the lockbox took out (0 without one), for the gate's records;
    dates is the history's date per row index (2026-12-22: the gate's per-day
    series are dated from it, holdout_days).

    The positional games (Pick3, Joker+ - Helpers.is_positional_game) collect
    the POSITIONAL table instead (positional base models, game=<name> so the
    Backtester stores each model's per-slot "_position_scores" next to
    "actual_ordered"), cached under their own meta_position_table_<game>.joblib
    so it can never be confused with a flat per-number table; the label key
    is "actual_ordered".

    progress (12 Nov 2026, the Hyperopts page): a callable (day, days) called as the backtest completes its days -
    the Backtester's progress_callback; nothing is called for a cached table.
    """
    is_positional = helpers.is_positional_game(dataset_name)
    table_kind = meta_table_kind(dataset_name)

    dataPath = os.path.join(path, "data", "trainingData", dataset_name)
    bestParamsPath = os.path.join(path, f"bestParams_{dataset_name}.json")
    bestParams = {}
    if os.path.exists(bestParamsPath):
        with open(bestParamsPath, "r") as infile:
            bestParams = json.load(infile)

    loader = DataLoader()
    loader.setDataPath(dataPath)
    loader.setGameRange(game_cfg["min"], game_cfg["max"])
    loader.setDrawSize(game_cfg["draw_size"])

    numbers, _, _ = loader.load_numbers(skipLastColumns=game_cfg["skip_last_columns"])
    total_rows = len(numbers)
    if total_rows == 0:
        print(f"No data found for {dataset_name}, skipping.")
        return None
    # the history's dates, for the cached table (20 Dec 2026: stored with it and held against it on reuse)
    dates = list(getattr(loader, "dates", []))

    # the trainer's history floor (13 Oct 2026): without it a 300-day table of a 306-draw game started at row 6
    start_index = meta_table_start_index(total_rows, days_back)

    # Shared with TrainMetaLearner.py (same cache helpers): whichever script
    # collects first persists the table, the other reuses it - see the cache
    # validity rules next to load_meta_score_table.
    # which draws these are (2027-01-02): stored with a table this script collects and held against a cached one, as
    # the trainer does - a table of another history on the same dates is collected again, not reused
    draws = history_draw_digests(dataPath, total_rows)
    cached = load_meta_score_table(path, dataset_name, days_back, total_rows, bestParams, table_kind,
                                   model_names=expected_model_names(dataPath, bestParams, is_positional=is_positional, game=dataset_name),
                                   dates=dates, draws=draws)
    if cached is not None:
        results, model_names = cached
    else:
        models = build_models(dataPath, bestParams, is_positional=is_positional, game=dataset_name)
        model_names = [name for name in BASE_MODEL_NAMES if name in models]

        # Foundation models cannot run inside the Backtester's forked pool
        # (see ModelFactory.prepare_foundation_scores): every day is
        # forecast here, once, before the fork.
        prepare_foundation_scores(
            models, start_index, total_rows,
            skipLastColumns=game_cfg["skip_last_columns"],
            specialColumnCount=game_cfg["special_column_count"],
            label=f"{dataset_name}: ")

        backtester = Backtester(loader)
        for name, model in models.items():
            backtester.add_model(name, model)

        print(f"\n{dataset_name}: backtesting {total_rows - start_index} days with {len(models)} base models to collect training data...")
        results = backtester.backtest(
            start_index=start_index,
            end_index=total_rows,
            skipLastColumns=game_cfg["skip_last_columns"],
            special_column_count=game_cfg["special_column_count"],
            include_baselines=False,
            collect_scores=True,
            verbose=True,
            game=dataset_name if is_positional else None,
            progress_callback=(None if progress is None else
                               (lambda day, _rows, days=total_rows - start_index: progress(day, days)))
        )
        if results:
            save_meta_score_table(path, dataset_name, results, model_names, days_back, total_rows, bestParams, table_kind,
                                  dates=dates, draws=draws)

    if not results:
        print(f"No backtest rows produced for {dataset_name}, skipping.")
        return None

    # The lockbox (src/Lockbox.py): its days are never tuned on. They leave
    # the table here, before either day split - the flat one below and
    # the positional one of Pick3 and Joker+, which returns early.
    locked = []
    if lockbox:
        results, locked = lockbox_split(results, dates, lockbox)
        print(f"{dataset_name}: {describe_lockbox(lockbox)} - {len(locked)} table day(s) withheld from tuning, "
              f"{len(results)} remain")
        if not results:
            print(f"No backtest rows remain for {dataset_name} outside the lockbox, skipping.")
            return None

    if is_positional:
        return results, model_names, "actual_ordered", len(locked), dates

    # Tune on the MAIN-number table only, labeled with the same actual_main
    # key subtlety TrainMetaLearner relies on: for special-column games the
    # sorted "actual" merges main and special values whose ranges overlap
    # (e.g. Euromillions main 1-50 and star 1-12 both contain 9), which would
    # mislabel special-only numbers as drawn mains. The special-column table
    # is deliberately NOT scored here: bestParams holds one quantum parameter
    # set per game (TrainMetaLearner fits both the main and special artifacts
    # from it), the main table carries far more days x numbers of signal, and
    # the ticket-level hits metric below only exists for the main draw.
    main_actual_key = "actual_main" if game_cfg["special_column_count"] > 0 else "actual"
    return results, model_names, main_actual_key, len(locked), dates


def build_day_split(results, model_names, game_cfg, main_actual_key):
    """
    Honest chronological split for tuning, per the README's walk-forward rule
    (results must hold up when training only ever precedes scoring). The split
    is over DAYS, not flattened table rows: every Backtester row is one
    backtest day (order preserved - Backtester uses pool.imap, not
    imap_unordered, the same guarantee fit_meta_model's own holdout leans on),
    and each day expands to (max - min + 1) table rows, so splitting the
    flattened table instead could cut a day in half and leak part of the
    holdout's draw into training. The trial classifier is fitted on the early
    portion only - scaler/PCA included, since QuantumModels refits them inside
    fit() on exactly the data it is given - and never refitted on the full
    window here; the full-window refit is TrainMetaLearner's job once the
    tuned params are persisted. The holdout ends where TrainMetaLearner's
    report window starts (tuning_day_bounds, 21 Dec 2026): the newest days
    are neither fitted nor scored here.
    """
    split_index, scored_end = tuning_day_bounds(len(results))
    train_days, test_days = results[:split_index], results[split_index:scored_end]

    X_train, y_train = build_training_table(
        train_days, model_names, game_cfg["min"], game_cfg["max"],
        scores_suffix="_scores", actual_key=main_actual_key)
    X_test, y_test = build_training_table(
        test_days, model_names, game_cfg["min"], game_cfg["max"],
        scores_suffix="_scores", actual_key=main_actual_key)

    return X_train, y_train, X_test, y_test, len(test_days)


def build_positional_day_split(results, model_names, positions):
    """
    The positional games' version of build_day_split: the same chronological
    TRAIN_DAY_FRACTION split over whole DAYS, on the positional table. Each
    day is a fixed block of positions x 10 rows there (Pick3 3 x 10 = 30,
    Joker+ 6 x 10 = 60, see build_positional_training_table), so splitting
    the Backtester rows first and building the two tables from them keeps
    every holdout day's slots together - a flat-row split could put one slot
    of a draw in training and its others in the holdout. The holdout days'
    drawn-order results come back alongside, because the objective scores the
    argmax ticket with the real payout table against the actual draw, not
    against 0/1 labels. The same tuning_day_bounds as build_day_split: the
    trainer's report days (its newest 20%) are left out (21 Dec 2026).
    """
    split_index, scored_end = tuning_day_bounds(len(results))
    train_days, test_days = results[:split_index], results[split_index:scored_end]

    X_train, y_train = build_positional_training_table(train_days, model_names, positions, POSITIONAL_CLASSES)
    X_test, y_test = build_positional_training_table(test_days, model_names, positions, POSITIONAL_CLASSES)
    test_actual_ordered = [row["actual_ordered"] for row in test_days]

    return X_train, y_train, X_test, y_test, test_actual_ordered


def score_holdout(model, X_test, y_test, n_test_days, draw_size):
    """
    Mean per-day hits of the top-draw_size ranked numbers is the primary
    score because that IS the ticket Predictor actually plays from a
    meta-learner: rankByModel sorts the number range by the model's ranking
    score (QuantumModels.ranking_scores: the kernel SVM rows' decision
    function and the VQC's logit since 21 Dec 2026, when libsvm's CV Platt
    probability was found flat or inverted on these tables; the AUC below is
    of the same score) and the ticket is rankedNumbers[:draw_size], so a
    hyperparameter set only
    deserves a better score if it puts more actually-drawn numbers into that
    played ticket. AUC alone would happily reward a model that orders the
    mid-field well while misordering the handful of top slots the ticket is
    built from. AUC still enters as a +0.01*auc tie-breaker: per-day hits are
    integers, so the mean is quantized to 1/n_test_days steps and small
    holdouts produce many exact ties - the tiny AUC term breaks those ties
    toward the better-calibrated model without ever outweighing a single real
    hit (0.01*auc <= 0.01 < 1/n_test_days for any holdout under 100 days).

    Returns (value, mean_hits, auc, per-day hits, per-day tickets) - the tickets (12 Nov 2026, the variety rule) as
    sorted indices into the number range, one per holdout day.
    """
    proba = ranking_scores(model, X_test)

    # build_training_table emits exactly (max - min + 1) rows per day, in day
    # order, so the flat holdout reshapes cleanly into per-day blocks
    numbers_per_day = len(y_test) // n_test_days
    day_proba = proba.reshape(n_test_days, numbers_per_day)
    day_labels = y_test.reshape(n_test_days, numbers_per_day)

    hits, tickets = [], []
    for day in range(n_test_days):
        top = np.argsort(day_proba[day])[::-1][:draw_size]
        hits.append(day_labels[day, top].sum())
        # the day's ticket as positions in the number range (min_number + index is the number), sorted: a set
        tickets.append(sorted(int(i) for i in top))
    mean_hits = float(np.mean(hits))

    # a single-class holdout has no defined AUC; 0.5 keeps the tie-breaker
    # neutral instead of erroring the whole trial
    auc = roc_auc_score(y_test, proba) if len(set(y_test.tolist())) > 1 else 0.5

    return mean_hits + 0.01 * auc, mean_hits, auc, [float(h) for h in hits], tickets


def hits_standard_error(hits):
    """The standard error of the per-day hits (sample std / sqrt(days)), as TuningScore reports score_se; None under two days."""
    if len(hits) < 2:
        return None
    return float(np.std(np.asarray(hits, dtype=float), ddof=1) / math.sqrt(len(hits)))


def report_trial_start(trial, result_file, study_key):
    """The result file's "current" (12 Nov 2026): this trial, or the gate reference CURRENT_ROLE names - no draw."""
    if result_file:
        tres.safe_write_result(result_file, study_key, current=tres.current(CURRENT_ROLE, None, None, trial=trial.number))


def seeded_models(fit, X, y, seeds):
    """
    [(seed, fitted model)] of `fit(X, y)` for every seed (2026-12-22: a trial is the mean of its seeds). The first
    model is the factory's own fit, with the random_state it builds its model with (0 for the three quantum
    factories - what TrainMetaLearner fits the artifact with); every other seed is a copy of that model with
    random_state set, fitted again on the same rows - fit() rebuilds everything from the constructor's fields
    (the scaler and PCA, the training subsample, the VQC's initial angles and batch order), so the copy is the model
    the class would give with that random_state (_self_check_design holds the two against each other).
    A model without a random_state (a stand-in of the self-checks) is its own only fit: [(None, model)].
    """
    base = fit(X, y)
    own = getattr(base, "random_state", None)
    if not isinstance(own, int) or isinstance(own, bool) or not callable(getattr(base, "fit", None)):
        return [(None, base)]
    models = []
    for seed in seeds:
        if int(seed) == own:
            models.append((int(seed), base))
            continue
        twin = copy.copy(base)
        twin.random_state = int(seed)
        models.append((int(seed), twin.fit(X, y)))
    return models


def _seeds_text(tuning):
    """' | 3 seeds: +0.9000, +1.0000, +1.1000' for a seed-averaged record's log line, '' for a one-fit record."""
    if not tuning.get("seeds"):
        return ""
    return f" | {tuning['seeds']} seeds: " + ", ".join("-" if v is None else f"{v:+.4f}" for v in tuning["seed_scores"])


def objective_quantum(trial, suggest_func, fit_func, study_label,
                      X_train, y_train, X_test, y_test, n_test_days, draw_size, variety_line=None, result_file=None,
                      seeds=None, days=None):
    """
    One trial: fit the variant on the early-day table with the suggested
    params, once per seed (`seeds`, default SEEDS; 2026-12-22 - until then one
    fit on the classes' fixed random_state, and a fit is mostly its seed:
    0.60-1.15 SE between seeds of one configuration), and score the late-day
    holdout with each. The trial value is the mean of the seeds' scores
    (seed_average: the record's standard error holds the seed spread, its
    per-day series is the seeds' mean hits per day). The seeds are fixed, so
    identical params always produce identical scores - trial differences come
    from the hyperparameters, not sampling luck. The gate's references run
    through this function too, so they are seed-averaged the same way.
    Per-trial elapsed is printed because these fits are the budget: a study
    must stay at seconds-to-minutes per trial to fit runHyperopt.sh's weekly
    window, and the timing makes a runaway configuration visible in the log.

    variety_line (12 Nov 2026): the record also carries the draws variety fields of the holdout tickets (VARIETY_LINE's
    comment) - of the seed with the least variety; result_file: "current" is written at the trial's start
    (study_label is the result file's key); days: (keys, dates) of the holdout days (holdout_days) for the per-day
    series the gate pairs day by day (src/TuningGate.py, 2026-12-22) - None: positions 0..n-1, no dates.
    """
    trialStart = time.time()
    report_trial_start(trial, result_file, study_label)

    params = suggest_func(trial)
    keys, dates = days if days is not None else (list(range(n_test_days)), None)
    records = []
    for _seed, model in seeded_models(functools.partial(fit_func, params=params), X_train, y_train,
                                      SEEDS if seeds is None else seeds):
        value, mean_hits, auc, hits, tickets = score_holdout(model, X_test, y_test, n_test_days, draw_size)
        # what the score was made of, for the gate's record (TuningGate.challenge reads "tuning"), and the standard
        # error of the per-day hits - the unit of the gate's margin (GATE_SE_MARGIN)
        record = {"score": float(value), "kind": "holdout_hits", "days": int(n_test_days),
                  "hits_mean": float(mean_hits), "auc": float(auc), "score_se": hits_standard_error(hits)}
        record.update(day_series(keys, hits, dates))
        if variety_line is not None:
            record.update(tres.variety_of_tickets(tickets, variety_line))
        records.append(record)
    tuning = seed_average(records)
    trial.set_user_attr("tuning", attrs_for_trial(tuning))
    value = tuning["score"]

    print(f"{study_label} trial {trial.number}: hits/day={tuning['hits_mean']:.3f} "
          f"auc={tuning['auc']:.4f} value={value:.4f}{_seeds_text(tuning)} ({time.time() - trialStart:.1f}s)")
    return value


def objective_quantum_positional(trial, suggest_func, fit_func, study_label,
                                 X_train, y_train, X_test, test_actual_ordered, positions, game, slot_bound=True,
                                 variety_line=None, result_file=None, seeds=None, days=None):
    """
    Positional-game trial: fit one classifier per position on the early days
    (the suggested params bound with functools.partial, the same way
    TrainMetaLearner binds them for the persisted artifact) and play the
    argmax ticket on every holdout day - once per seed (2026-12-22, as
    objective_quantum: every position's classifier is fitted with each of
    `seeds`, the ticket of seed k is played by the positions' k-th fits, and
    the trial value is the mean of the seeds' scores, seed_average).

    Pick3 and Joker+ (slot_bound=True, since 14 Oct 2026) are scored with
    the statistical tuner's positional objective (src/TuningScore.
    score_bets_by_day, positional=True): the lower confidence bound over the
    holdout days of the ticket's hits - Pick3's digits in the right slot,
    Joker+'s paid runs (Helpers.jokerplus_runs, L + R, the Backtester's own
    count for the game) - plus POSITIONAL_PROFIT_WEIGHT x the bound of the
    ticket's capped real payout (TrainMetaLearner.positional_profit:
    Helpers.pick3_ticket_profit, Helpers.jokerplus_ticket_profit) as the
    tie-breaker. Until then the objective was the mean raw payout per day
    (+0.01 x top-1 accuracy): the payout sits at -stake on almost every day
    with rare spikes (+46 for a Pick3 pair, +676 or +756 for a straight -
    every bet of the ticket pays), so one lucky ticket in a 15-75 day
    holdout decided a study - and, once gated, the gate. The raw payout per
    day and the top-1 accuracy stay on the record; the score's standard
    error is the gate's margin unit.

    The market games (crypto, shares; slot_bound=False) keep their
    objective: the mean per day of the fixed rule's P&L in bin space
    (Helpers.market_ticket_profit, bounded by a day's move - no lucky-strike
    problem) + 0.01 x top-1 accuracy, now with the standard error of the
    per-day P&L on the record for the gate's margin. Their studies keep
    their names.

    Joker+ is scored DIGITS-ONLY here: the positional table has the 6 digit
    slots and no sign, so the argmax ticket is a 6-int ticket and
    jokerplus_ticket_profit treats the sign as unknown (no 1.50 EUR sign
    refund, no 200,000 EUR jackpot tier). The zodiac special_model is not
    tuned by this study - like the other special-column games, bestParams
    holds one quantum parameter set per game and TrainMetaLearner fits both
    the positional and the special artifact from it.

    variety_line (12 Nov 2026): Pick3 and Joker+ records also carry the draws variety fields of the holdout's argmax
    tickets (never a market's: tune_game passes none there); result_file: "current" at the trial's start; days:
    (keys, dates) of the holdout days for the per-day series (slot hits, or a market's P&L), as objective_quantum.
    """
    trialStart = time.time()
    report_trial_start(trial, result_file, study_label)

    params = suggest_func(trial)
    fit = functools.partial(fit_func, params=params)
    use = SEEDS if seeds is None else seeds
    # per position, its fit for every seed; seed k's ticket is played by the positions' k-th fits
    by_position = fit_position_models(X_train, y_train, lambda X, y: seeded_models(fit, X, y, use),
                                      positions, POSITIONAL_CLASSES)
    keys, dates = days if days is not None else (list(range(len(test_actual_ordered))), None)
    actual = [[int(digit) for digit in day[:positions]] for day in test_actual_ordered]
    records = []
    for k in range(min(len(models) for models in by_position)):
        position_models = [models[k][1] for models in by_position]
        mean_profit, accuracies, tickets = evaluate_positional_holdout(
            position_models, X_test, test_actual_ordered, positions, POSITIONAL_CLASSES, game)
        mean_accuracy = float(np.mean(accuracies))
        played = [[int(digit) for digit in ticket] for ticket in tickets]
        profits = [positional_profit(game, ticket, day) for ticket, day in zip(played, actual)]
        if not slot_bound:
            record = {"score": float(mean_profit) + 0.01 * mean_accuracy, "kind": "holdout_profit", "days": len(profits),
                      "profit_per_day": float(mean_profit), "top1_accuracy": mean_accuracy,
                      "score_se": hits_standard_error(profits)}
            record.update(day_series(keys, profits, dates))
        else:
            if helpers.is_jokerplus(game):
                hits_by_day = [sum(helpers.jokerplus_runs(ticket, day)) for ticket, day in zip(played, actual)]
            else:
                hits_by_day = [sum(1 for t, a in zip(ticket, day) if t == a) for ticket, day in zip(played, actual)]
            record = score_bets_by_day([[profit] for profit in profits], hits_by_day, payout=False, positional=True,
                                       keys={"bets": keys, "hits": keys},
                                       dates=dates if isinstance(dates, dict) else (dict(zip(keys, dates)) if dates else None))
            record.update({"profit_per_day": float(mean_profit), "top1_accuracy": mean_accuracy})
            if variety_line is not None:
                record.update(tres.variety_of_tickets(played, variety_line))
        records.append(record)
    tuning = seed_average(records)
    trial.set_user_attr("tuning", attrs_for_trial(tuning))
    value = tuning["score"]

    accuracy = tuning.get("top1_accuracy")
    accuracy_text = f"{accuracy:.4f}" if accuracy is not None else "-"
    profit_text = f"{tuning['profit_per_day']:.3f}" if tuning.get("profit_per_day") is not None else "-"
    if not slot_bound:
        print(f"{study_label} trial {trial.number}: profit/day={profit_text} top1 acc (mean over positions)={accuracy_text} "
              f"value={value:.4f}{_seeds_text(tuning)} ({time.time() - trialStart:.1f}s)")
        return value
    hits_text = f"{tuning['hits_mean']:.3f}" if tuning.get("hits_mean") is not None else "-"
    print(f"{study_label} trial {trial.number}: {'paid runs' if helpers.is_jokerplus(game) else 'slot hits'}/day={hits_text} "
          f"(bound {value:.4f}) profit/day={profit_text} top1 acc (mean over positions)={accuracy_text}"
          f"{_seeds_text(tuning)} ({time.time() - trialStart:.1f}s)")
    return value


def holdout_days(results, dates=None):
    """
    (keys, dates) of the holdout days of a score table - the days build_day_split / build_positional_day_split score
    (tuning_day_bounds) - for the per-day series the gate pairs and counts out-of-sample days by (2026-12-22): the
    key is the Backtester row's "index" (its place in the history; the position in the holdout for a row without
    one), the date the history's date at that index where `dates` (the loader's list) has one.
    """
    split_index, scored_end = tuning_day_bounds(len(results))
    rows = results[split_index:scored_end]
    indexes = [row.get("index") for row in rows]
    if not all(isinstance(i, int) and not isinstance(i, bool) for i in indexes) or len(set(indexes)) != len(indexes):
        return list(range(len(rows))), None
    dated = {i: dates[i] for i in indexes if 0 <= i < len(dates)} if dates is not None else {}
    return indexes, (dated if len(dated) == len(indexes) else None)


def study_name(dataset_name, variant_name):
    """A variant's Optuna study, which is also its key in the result file (the Pick3 and Joker+ studies started afresh
    on 14 Oct 2026: their earlier trials are raw payouts, which would guide the sampler on another scale than the hit
    bound)."""
    slot_bound = helpers.is_positional_game(dataset_name) and not helpers.is_market_game(dataset_name)
    return sranges.study_name(f"{dataset_name}-{variant_name}{'_slot_bound' if slot_bound else ''}", STUDY_TAG)


def search_spaces():
    """
    {row: {game: [knob]}}: each variant's search space on each game as a run without --ranges / --choices searches it
    (a fixed knob is a one-value range, a held list shows the value it is held to), and under '' (all three rows) the three together.
    """
    rows = {name: {game: sranges.probe(row_suggest(suggest, game)) for game in GAME_CONFIG} for name, _, suggest in VARIANTS}
    rows[""] = {game: [knob for name, _, _ in VARIANTS for knob in rows[name][game]] for game in GAME_CONFIG}
    return rows


def _optimize(studyName, optunaDatabase, objective, n_trials, parallel, trialTimeout, on_trial_done):
    """optimize_study, with the result file's per-trial hook when this checkout's HyperoptRunner offers one."""
    kwargs = {}
    if on_trial_done is not None and "on_trial_done" in inspect.signature(optimize_study).parameters:
        kwargs["on_trial_done"] = on_trial_done
    optimize_study(studyName, optunaDatabase, objective, n_trials, parallel=parallel,
                   expected_trial_gb=0.5, trial_timeout_seconds=trialTimeout, **kwargs)


def tune_game(dataset_name, game_cfg, path, days_back, n_trials, parallel, trialTimeout, optunaDatabase, lockbox=None,
              variants=None, variety_line=None, result_file=None):
    """
    One game: collect (or reuse) its score table, split it by day, run the
    three studies and put each through the gate. Extracted from __main__ on
    14 Oct 2026 so a scratch root can exercise it; __main__ only parses the
    arguments and loops over the games.

    n_trials None (2026-12-22): each row's own count, its fixed design's size (trials_for).

    12 Nov 2026 (the Hyperopts page): `variants` the variant names to tune (None: all three - quantum_kernel,
    quantum_vqc, classical_svm); `variety_line` the variety rule's line (None: off; main() always passes one; never
    applied on a market game); `result_file` the page's JSON file (None: nothing written). Each selected variant's
    study is "running" from the start of the game (the score table's backtest is part of its work: "current" role
    "table" with its days), "skipped" with the reason when the game cannot be tuned, then per study the trials'
    progress, "gate", "done" with what the decision wrote, or "failed".
    """
    print(f"\n{dataset_name.capitalize()}")
    # Positional games (Pick3, Joker+) are tuned on the positional
    # table (one classifier per slot = draw_size slots,
    # argmax-ticket profit objective) instead of the per-number
    # ranking every other game uses.
    is_positional = helpers.is_positional_game(dataset_name)
    positions = positional_positions(game_cfg) if is_positional else None
    # Pick3 and Joker+ are scored by the hit bound (objective_quantum_positional); the market games, positional
    # too (an instrument per slot), keep their P&L objective - the switch of 14 Oct 2026 was about lucky payouts
    slot_bound = is_positional and not helpers.is_market_game(dataset_name)
    # variety: never on a market game (VARIETY_LINE's comment)
    varietyLine = None if helpers.is_market_game(dataset_name) else variety_line
    selected = [v for v in VARIANTS if variants is None or v[0] in variants]
    studyKeys = {v[0]: study_name(dataset_name, v[0]) for v in selected}

    def write_all(**fields):
        for key in studyKeys.values():
            tres.safe_write_result(result_file, key, **fields)

    def skip(reason):
        print(f"Skipping {dataset_name}: {reason}")
        write_all(status="skipped", current=None, decision=None, reason=reason, finishedAt=tres.now_iso())

    if result_file:
        for variant_name, _, _ in selected:
            tres.safe_write_result(result_file, studyKeys[variant_name], tuner="quantum", game=dataset_name,
                                   row=VARIANT_ROWS[variant_name], variant=variant_name, status="running",
                                   wanted=trials_for(variant_name, dataset_name, n_trials), days=int(days_back),
                                   gate=bool(GATE_ENABLED),
                                   varietyLine=varietyLine, startedAt=tres.now_iso(), current=None)
    tableWritten = [0.0]

    def table_progress(day, days):
        now = time.time()
        if now - tableWritten[0] >= RESULT_THROTTLE_SECONDS or day >= days:
            tableWritten[0] = now
            write_all(current=tres.current("table", day, days))

    try:
        collected = collect_score_table(dataset_name, game_cfg, path, days_back, lockbox=lockbox,
                                        progress=table_progress if result_file else None)
    except Exception as e:
        write_all(status="failed", current=None, error=str(e)[:500])
        raise
    if collected is None:
        skip("no usable data or no backtest rows (outside the lockbox)")
        return
    results, model_names, main_actual_key, lockboxWithheld = collected[:4]
    tableDates = collected[4] if len(collected) > 4 else None

    if len(results) < MIN_EVALUATION_DAYS:
        skip(f"only {len(results)} backtest days collected "
             f"(need at least {MIN_EVALUATION_DAYS} for a meaningful day split)")
        return

    test_actual_ordered = None
    if is_positional:
        X_train, y_train, X_test, y_test, test_actual_ordered = build_positional_day_split(
            results, model_names, positions)
        n_test_days = len(test_actual_ordered)
    else:
        X_train, y_train, X_test, y_test, n_test_days = build_day_split(
            results, model_names, game_cfg, main_actual_key)

    if len(set(y_train.tolist())) < 2 or len(set(y_test.tolist())) < 2:
        # can't fit (or rank) a binary classifier on one class -
        # only plausible with a degenerate/truncated data file
        skip("train or holdout labels contain a single class")
        return

    # the holdout days by name (row index) and date: the per-day series the gate pairs (2026-12-22)
    holdoutDays = holdout_days(results, tableDates)
    trainDays = tuning_day_bounds(len(results))[0]
    print(f"Tuning on {trainDays} train days / {n_test_days} holdout days, the newest "
          f"{len(results) - trainDays - n_test_days} left to TrainMetaLearner's report "
          f"({len(X_train)} / {len(X_test)} table rows)")
    write_all(current=None, holdoutDays=int(n_test_days), trainDays=int(trainDays))

    jsonBestParamsFilePath = os.path.join(path, f"bestParams_{dataset_name}.json")
    existingData = {}
    if os.path.exists(jsonBestParamsFilePath):
        with open(jsonBestParamsFilePath, "r") as infile:
            existingData = json.load(infile)

    for variant_name, fit_func, suggest_func in selected:
        studyName = studyKeys[variant_name]
        try:
            tune_variant(dataset_name, variant_name, fit_func, suggest_func, studyName, existingData,
                         jsonBestParamsFilePath, is_positional, slot_bound, positions, X_train, y_train, X_test, y_test,
                         n_test_days, test_actual_ordered, game_cfg, lockboxWithheld,
                         trials_for(variant_name, dataset_name, n_trials), parallel, trialTimeout,
                         optunaDatabase, varietyLine, result_file, holdoutDays)
        except Exception as e:
            tres.safe_write_result(result_file, studyName, status="failed", current=None, error=str(e)[:500])
            raise


def tune_variant(dataset_name, variant_name, fit_func, suggest_func, studyName, existingData, jsonBestParamsFilePath,
                 is_positional, slot_bound, positions, X_train, y_train, X_test, y_test, n_test_days,
                 test_actual_ordered, game_cfg, lockboxWithheld, n_trials, parallel, trialTimeout, optunaDatabase,
                 varietyLine, result_file, holdoutDays=None):
    """One variant's study, its gate and the write (tune_game's loop body until 12 Nov 2026)."""
    global CURRENT_ROLE
    # the row's suggest calls on this game, under the lists held by default and the run's own --ranges / --choices
    suggest_func = row_suggest(suggest_func, dataset_name, RANGES)
    # A trial fits every seed, and so does a gate reference: --trial-timeout is one fit's worth of budget
    # (2026-12-22). At one fit's budget a slow served parameter set, scored on three seeds, timed out - "could not
    # be scored" - and blocked nothing.
    trialBudget = trialTimeout * len(SEEDS)
    # History (2026-12-22): a run asked to start fresh - or a row marked so on the Hyperopts page since this
    # study's trials - has the study archived and removed before it is opened
    sarchive.ensure(studyName, optunaDatabase, HISTORY, tuner="quantum", game=dataset_name, row=variant_name,
                    tag=STUDY_TAG, result_file=result_file)
    study = open_study(studyName, optunaDatabase, parallel=parallel)
    fail_stale_running_trials(study)
    drop_waiting(study)
    # the trials that existed before this run: the gate judges only this run's (TuningGate.run_trials)
    known_trials = {t.number for t in study.get_trials(deepcopy=False)}
    # the fixed design (2026-12-22): the same points every run, enqueued - the study's next trials are these
    enqueue_design(study, design_points(row_design(variant_name, dataset_name), n_trials, RANGES))
    # what this study's decision changes, for the result file (TuningResult.writes_between)
    servedBefore = copy.deepcopy(existingData)

    if is_positional:
        objective = lambda trial, suggest_func=suggest_func, fit_func=fit_func, studyName=studyName: \
            objective_quantum_positional(
                trial, suggest_func, fit_func, studyName,
                X_train, y_train, X_test, test_actual_ordered, positions, dataset_name, slot_bound=slot_bound,
                variety_line=varietyLine, result_file=result_file, days=holdoutDays
            )
    else:
        objective = lambda trial, suggest_func=suggest_func, fit_func=fit_func, studyName=studyName: \
            objective_quantum(
                trial, suggest_func, fit_func, studyName,
                X_train, y_train, X_test, y_test, n_test_days, game_cfg["draw_size"],
                variety_line=varietyLine, result_file=result_file, days=holdoutDays
            )

    def report_progress():
        progressStudy = open_study(studyName, optunaDatabase, parallel=parallel, quiet=True)
        tres.safe_write_result(result_file, studyName, progress=tres.trial_progress(
            progressStudy.get_trials(deepcopy=False), known_trials))

    if result_file:
        report_progress()
    studyStart = time.time()
    # The score table above is inherited by every trial
    # process through the fork - collected once, fitted many
    # times in parallel.
    CURRENT_ROLE = "trial"

    def after_trial():
        # a design point the runner stopped under memory pressure is this run's next trial again, not a sampled
        # one (HyperoptRLTicket.requeue_stopped, 2026-12-23); then the page's progress
        requeue_stopped(studyName, optunaDatabase, known_trials, parallel)
        if result_file:
            report_progress()

    _optimize(studyName, optunaDatabase, objective, n_trials, parallel, trialBudget, after_trial)
    print(f"Study {studyName} finished in {time.time() - studyStart:.1f}s")
    study = open_study(studyName, optunaDatabase, parallel=parallel, quiet=True)

    gateEvaluate = None
    if result_file:
        tres.safe_write_result(result_file, studyName, status="gate", current=None,
                               progress=tres.trial_progress(study.get_trials(deepcopy=False), known_trials))

        def gateEvaluate(params, role):
            # TuningGate's own default (evaluate_reference in a forked child): the child inherits CURRENT_ROLE, and its
            # objective writes it as "current"
            global CURRENT_ROLE
            CURRENT_ROLE = role
            try:
                return evaluate_reference(objective, params, trialBudget + 60, f"{studyName} {role}")
            finally:
                CURRENT_ROLE = "trial"

    # The gate (src/TuningGate.py): this run's best trial - never
    # study.best_params, whose trials were scored on other weeks'
    # holdout windows - against the served parameters and the untuned
    # defaults, both re-scored on this run's holdout by this objective.
    # Until 14 Oct 2026 this run's best trial was written as it was.
    # The margin is GATE_SE_MARGIN (2.5 SE since 27 Oct 2026), and the
    # revert takes the same one (revert_margin None, see GATE_SE_MARGIN).
    # The variety rule (12 Nov 2026, VARIETY_LINE) on the lottery games.
    outcome = challenge(study, known_trials, objective, existingData,
                        make_defaults(QUANTUM_DEFAULTS[variant_name], existingData),
                        timeout_seconds=trialBudget + 60, label=studyName,
                        margin=GATE_MARGIN, enabled=GATE_ENABLED, window_days=n_test_days, se_margin=GATE_SE_MARGIN,
                        lockbox_withheld=lockboxWithheld, revert_margin=None, evaluate=gateEvaluate,
                        variety=varietyLine is not None,
                        variety_rule=tres.variety_rule(varietyLine, "draws") if varietyLine is not None else None,
                        row=VARIANT_ROWS[variant_name])
    print(outcome["summary"])
    # The lockbox days left the score table before the day split (collect_score_table, 26 Oct 2026), so the
    # count is the table's: the holdout - window_days - is cut from the days left and holds none of them, unlike
    # a row tuner's window, which the withheld days are counted out of. The record says which.
    outcome["record"]["lockbox_withheld_from"] = "table"
    existingData.setdefault("tuningGate", {})[VARIANT_ROWS[variant_name]] = outcome["record"]
    if outcome["params"] is not None:
        existingData.update(outcome["params"])

    # Written after EACH study (not once per game) so a crash
    # in the second study can't throw away the first's result.
    with open(jsonBestParamsFilePath, "w+") as outfile:
        json.dump(existingData, outfile, indent=4)

    if result_file:
        # "Apply this run's best": the challenger trial's parameters - the suggest names ARE the bestParams keys and
        # nothing is derived from them. None when the gate wrote it itself, or no trial that is not input-blind scored.
        challengerParams = None
        if outcome.get("trial") is not None and outcome["decision"] != "replaced":
            try:
                challengerParams = dict(study.trials[outcome["trial"]].params)
            except Exception:
                challengerParams = None
        writes = tres.writes_between(servedBefore, existingData, rows=[VARIANT_ROWS[variant_name]])
        tres.safe_write_result(result_file, studyName, status="done", current=None, decision=outcome["decision"],
                               reason=outcome["reason"], summary=outcome["summary"], record=outcome["record"],
                               challengerParams=challengerParams,
                               progress=tres.trial_progress(study.get_trials(deepcopy=False), known_trials),
                               finishedAt=tres.now_iso(), **writes)


def _self_check_table():
    """
    The tuner hands the loader's dates to the cached score table, to the writer and to the reader (20 Dec 2026):
    python3 -c 'import HyperoptQuantum; HyperoptQuantum._self_check_table()'
    Real year files and a real table in a temporary folder; only the base models and the backtest are stand-ins. The
    table's own rules are TrainMetaLearner._self_check.
    """
    import contextlib
    import io
    import tempfile
    import joblib
    from datetime import datetime
    from src.Lockbox import parse as parse_lockbox, iso_day
    from TrainMetaLearner import _check_history, _check_write_history, meta_table_cache_path

    module = globals()
    calls = []

    class Backtest:
        def __init__(self, loader):
            pass

        def add_model(self, name, model):
            pass

        def backtest(self, start_index, end_index, **_):
            calls.append((start_index, end_index))
            return [{"index": i, "actual_ordered": [i % 10] * 3} for i in range(start_index, end_index)]

    cfg = GAME_CONFIG["pick3"]
    history = _check_history(datetime(2026, 6, 3), 12)                 # 3 Jun ... 11 Jul 2026, rows 6-11 in the table
    box = parse_lockbox({"from": "2026-07-01", "to": "2026-07-05"})    # the draws of 1 and 4 July
    saved = {key: module[key] for key in ("build_models", "prepare_foundation_scores", "Backtester")}
    try:
        module.update(build_models=lambda dataPath, bestParams, **k: dict.fromkeys(expected_model_names(dataPath, bestParams, **k)),
                      prepare_foundation_scores=lambda *a, **k: None, Backtester=Backtest)
        with tempfile.TemporaryDirectory() as root:
            _check_write_history(root, "pick3", history, 3)
            with contextlib.redirect_stdout(io.StringIO()):
                rows, _names, key, withheld, tableDates = collect_score_table("pick3", cfg, root, 6, lockbox=box)
            # the history's dates travel with the table (2026-12-22): the gate's per-day series are dated from them
            assert [iso_day(d) for d in tableDates] == [iso_day(d) for d in history], tableDates
            assert holdout_days(rows, tableDates) == ([10], {10: tableDates[10]}), holdout_days(rows, tableDates)
            path = meta_table_cache_path(root, "pick3", "position")
            assert calls == [(6, 12)] and joblib.load(path)["history_dates"] == [iso_day(d) for d in history], calls
            assert key == "actual_ordered" and withheld == 2 and [r["index"] for r in rows] == [6, 7, 10, 11], rows
            with contextlib.redirect_stdout(io.StringIO()):
                again = collect_score_table("pick3", cfg, root, 6, lockbox=box)
            assert calls == [(6, 12)] and again[0] == rows, "the same history: the table is reused"
            # a lockbox on the newest table row (20 Dec 2026): split on a date list without the newest draw, it stayed in
            with contextlib.redirect_stdout(io.StringIO()):
                newest = collect_score_table("pick3", cfg, root, 6, lockbox=parse_lockbox({"from": "2026-07-10", "to": "2026-07-12"}))
            assert calls == [(6, 12)] and newest[3] == 1 and [r["index"] for r in newest[0]] == [6, 7, 8, 9, 10], newest
            # the same count with another date (13 June re-dated 14 June): counted alone it passed, dated it is recollected
            _check_write_history(root, "pick3", [d if iso_day(d) != "2026-06-13" else datetime(2026, 6, 14) for d in history], 3)
            said = io.StringIO()
            with contextlib.redirect_stdout(said):
                collect_score_table("pick3", cfg, root, 6, lockbox=box)
            assert calls == [(6, 12), (6, 12)] and "collected on another history of the same 12 draws" in said.getvalue(), said.getvalue()
            assert joblib.load(path)["history_dates"][3] == "2026-06-14"
        # the draws (2027-01-02): the table this tuner writes says which draws it was collected on, and another history
        # on the same twelve dates is collected itself - until that day it got the first history's table
        with tempfile.TemporaryDirectory() as root:
            del calls[:]
            folder = _check_write_history(root, "pick3", history, 3)
            with contextlib.redirect_stdout(io.StringIO()):
                first = collect_score_table("pick3", cfg, root, 6, lockbox=box)
                collect_score_table("pick3", cfg, root, 6, lockbox=box)
            path = meta_table_cache_path(root, "pick3", "position")
            assert calls == [(6, 12)] and joblib.load(path)["history_draws"] == history_draw_digests(folder, 12), "the same draws: collected once"
            _check_write_history(root, "pick3", history, 3, shift=1)
            said = io.StringIO()
            with contextlib.redirect_stdout(said):
                second = collect_score_table("pick3", cfg, root, 6, lockbox=box)
            assert calls == [(6, 12)] * 2 and "collected on other draws than the data file holds" in said.getvalue(), (calls, said.getvalue())
            assert [iso_day(d) for d in second[4]] == [iso_day(d) for d in first[4]], "the two histories share their calendar"
            assert joblib.load(path)["history_draws"] == history_draw_digests(folder, 12)
            with contextlib.redirect_stdout(io.StringIO()):
                collect_score_table("pick3", cfg, root, 6, lockbox=box)
            assert calls == [(6, 12)] * 2, "and its own table is reused"
    finally:
        module.update(saved)
    print("HyperoptQuantum table self-check OK: the cached score table is written with the history's dates and recollected "
          "when the history is another one of the same length; it says which draws it was collected on, and another "
          "history on the same dates is collected itself")


def _self_check_split():
    """
    The tuner's scored days and the trainer's report days (21 Dec 2026):
    python3 -c 'import HyperoptQuantum; HyperoptQuantum._self_check_split()'
    On one score table (after the lockbox, as both scripts cut it), the days
    TrainMetaLearner.fit_meta_model and fit_positional_meta_model score their
    held-out report on are read from the trainer's own code (a spy classifier
    records the days it is asked to score; the positional holdout records the
    draws it is scored against), and must not overlap the days this tuner
    fits or scores: fitted days, then scored days, then the trainer's report
    days, in that order, without a gap. Until 21 Dec 2026 the tuner's last
    25% held the trainer's whole last 20%.
    Also the ranking (meta-1): score_holdout ranks by ranking_scores, so a
    model whose probabilities are one constant (keno's quantum artifact of
    20 Dec 2026) is scored on its decision order, not on the highest numbers.
    """
    import contextlib
    import io
    import TrainMetaLearner as trainer

    cfg = GAME_CONFIG["lotto"]
    names = ["A Model", "B Model"]
    width = cfg["max"] - cfg["min"] + 1
    rng = np.random.RandomState(11)

    def flat_table(days):
        # feature A carries the day's index, so any table row says which day it came from
        return [{"A Model_scores": {n: float(day) for n in range(cfg["min"], cfg["max"] + 1)},
                 "B Model_scores": {n: float(rng.rand()) for n in range(cfg["min"], cfg["max"] + 1)},
                 "actual": sorted(int(n) for n in rng.choice(np.arange(cfg["min"], cfg["max"] + 1), cfg["draw_size"], replace=False))}
                for day in range(days)]

    class Spy:
        scored = []

        def predict_proba(self, X):
            Spy.scored.append(sorted({int(v) for v in np.asarray(X)[:, 0]}))
            p = 1.0 / (1.0 + np.exp(-np.asarray(X)[:, 1]))
            return np.column_stack([1 - p, p])

        def predict(self, X):
            return np.zeros(len(X), dtype=int)

    for days in (10, 37, 61, 75, 299, 300):
        rows = flat_table(days)
        Spy.scored = []
        with contextlib.redirect_stdout(io.StringIO()):
            trainer.fit_meta_model(rows, names, cfg["min"], cfg["max"], "_scores", "actual", "check",
                                   lambda X, y: Spy(), draw_size=cfg["draw_size"])
        assert len(Spy.scored) == 1, Spy.scored
        report = set(Spy.scored[0])
        X_train, _, X_test, _, n_test = build_day_split(rows, names, cfg, "actual")
        fitted = sorted({int(v) for v in X_train[:, 0]})
        scored = sorted({int(v) for v in X_test[:, 0]})
        assert not report & set(scored) and not report & set(fitted), (days, report, scored)
        assert fitted + scored + sorted(report) == list(range(days)) and len(scored) == n_test >= 2, (days, fitted, scored, report)

    # the positional games: the trainer's report is scored against its holdout days' drawn order
    positions = 3
    for days in (10, 37, 300):
        rows = [{"index": day, "actual_ordered": [day % 10, (day // 10) % 10, (day // 100) % 10],
                 **{f"{name}_position_scores": [{d: float(rng.rand()) for d in range(10)} for _ in range(positions)]
                    for name in names}}
                for day in range(days)]
        day_of = {tuple(row["actual_ordered"]): row["index"] for row in rows}
        reported = []
        saved = trainer.evaluate_positional_holdout
        try:
            def spy_holdout(models, X_test, actual_ordered, *args, **kwargs):
                reported.extend(day_of[tuple(day)] for day in actual_ordered)
                return saved(models, X_test, actual_ordered, *args, **kwargs)
            trainer.evaluate_positional_holdout = spy_holdout
            with contextlib.redirect_stdout(io.StringIO()):
                trainer.fit_positional_meta_model(rows, names, "check", lambda X, y: Spy(), positions=positions, game="pick3")
        finally:
            trainer.evaluate_positional_holdout = saved
        X_train, _, X_test, _, test_actual = build_positional_day_split(rows, names, positions)
        scored = [day_of[tuple(day)] for day in test_actual]
        fitted = list(range(len(X_train) // (positions * POSITIONAL_CLASSES)))
        assert reported and not set(reported) & set(scored) and not set(reported) & set(fitted), (days, reported, scored)
        assert fitted + scored + reported == list(range(days)), (days, fitted, scored, reported)

    # meta-1: the holdout is ranked by ranking_scores
    class Flat:
        def predict_proba(self, X):
            return np.full((len(X), 2), 0.5)

        def rank_scores(self, X):
            return -np.tile(np.arange(width), len(X) // width).astype(float)   # prefers the lowest numbers

    _, _, X_test, y_test, n_test = build_day_split(flat_table(40), names, cfg, "actual")
    _, _, auc, _, tickets = score_holdout(Flat(), X_test, y_test, n_test, cfg["draw_size"])
    assert all(ticket == list(range(cfg["draw_size"])) for ticket in tickets), tickets[:2]
    print("HyperoptQuantum split self-check OK: the tuner fits and scores days before TrainMetaLearner's report days "
          "(flat and positional tables, no overlap, no gap); the holdout is ranked by the model's ranking score")


def _self_check():
    """
    The variety rule and the result file (12 Nov 2026), on a hand-made score table (no backtest, no quantum fit):
    python3 -c 'import HyperoptQuantum; HyperoptQuantum._self_check()'
    - score_holdout / objective_quantum: a classifier that ranks the numbers the same way every day is input-blind,
      one that follows the base models' scores is not, and without a line there are no variety fields;
    - tune_game on a scratch root with a result file (collect_score_table and VARIANTS replaced by hand-made ones, two
      trials, one at a time): running -> done with the record, the rows and what the decision wrote; with the stuck
      classifier every trial is blind and the decision is "kept"; a table too short is "skipped".
    It starts with _self_check_table (20 Dec 2026): the cached score table and the history's dates, and
    _self_check_split (21 Dec 2026): the tuner's scored days against the trainer's report days, and the ranking score.
    """
    import contextlib
    import io
    import tempfile
    import optuna

    _self_check_table()
    _self_check_split()
    module = globals()
    cfg = GAME_CONFIG["lotto"]
    rng = np.random.RandomState(5)
    names = ["A Model", "B Model"]

    def table(days):
        rows = []
        for _ in range(days):
            drawn = sorted(int(n) for n in rng.choice(np.arange(cfg["min"], cfg["max"] + 1), cfg["draw_size"], replace=False))
            rows.append({**{f"{name}_scores": {n: float(rng.rand()) for n in range(cfg["min"], cfg["max"] + 1)} for name in names},
                         "actual": drawn})
        return rows

    class Fixed:
        """predict_proba from the first feature (seeing) or from the number's place in the range only (stuck)."""
        def __init__(self, stuck):
            self.stuck = stuck

        def predict_proba(self, X):
            width = cfg["max"] - cfg["min"] + 1
            p = np.tile(np.linspace(0.1, 0.9, width), len(X) // width) if self.stuck else 1 / (1 + np.exp(-X[:, 0]))
            return np.column_stack([1 - p, p])

    def fit_of(stuck):
        return lambda X, y, params=None: Fixed(stuck)

    X_train, y_train, X_test, y_test, n_test = build_day_split(table(40), names, cfg, "actual")
    for stuck in (True, False):
        trial = optuna.trial.FixedTrial(QUANTUM_DEFAULTS["classical_svm"])
        with contextlib.redirect_stdout(io.StringIO()):
            objective_quantum(trial, suggest_classical_svm, fit_of(stuck), "self-check", X_train, y_train, X_test, y_test,
                              n_test, cfg["draw_size"], variety_line=0.95)
        tuning = trial.user_attrs["tuning"]
        assert tuning["input_blind"] is stuck and tuning["tickets"] == n_test and tuning["kind"] == "holdout_hits", tuning
    trial = optuna.trial.FixedTrial(QUANTUM_DEFAULTS["classical_svm"])
    with contextlib.redirect_stdout(io.StringIO()):
        objective_quantum(trial, suggest_classical_svm, fit_of(True), "self-check", X_train, y_train, X_test, y_test,
                          n_test, cfg["draw_size"])
    assert "input_blind" not in trial.user_attrs["tuning"], "no line, no variety fields"

    saved = (module["collect_score_table"], module["VARIANTS"])
    try:
        for kind, days in (("stuck", 40), ("seeing", 40), ("short", 6)):
            rows = table(days)
            module["collect_score_table"] = lambda *a, rows=rows, **k: (rows, names, "actual", 0)
            module["VARIANTS"] = [("classical_svm", fit_of(kind == "stuck"), suggest_classical_svm)]
            with tempfile.TemporaryDirectory() as root:
                resultPath = os.path.join(root, "results", "run.json")
                with contextlib.redirect_stdout(io.StringIO()):
                    tune_game("lotto", cfg, root, 300, 2, 1, 60, f"sqlite:///{os.path.join(root, 'db.sqlite3')}",
                              variants=["classical_svm"], variety_line=0.95, result_file=resultPath)
                with open(resultPath) as handle:
                    entry = json.load(handle)["studies"][study_name("lotto", "classical_svm")]
                assert entry["tuner"] == "quantum" and entry["row"] == "ClassicalSVM Model" and entry["varietyLine"] == 0.95, entry
                if kind == "short":
                    assert entry["status"] == "skipped" and "backtest days" in entry["reason"], entry
                    continue
                with open(os.path.join(root, "bestParams_lotto.json")) as handle:
                    written = json.load(handle)
                assert entry["status"] == "done" and entry["current"] is None and entry["wanted"] == 2, entry
                assert entry["record"] == written["tuningGate"]["ClassicalSVM Model"] and "ClassicalSVM Model" in entry["rows"]
                assert entry["progress"]["done"] == 2 and entry["finishedAt"], entry["progress"]
                if kind == "stuck":
                    assert entry["decision"] == "kept" and "input-blind" in entry["reason"], entry["reason"]
                    assert entry["record"]["variety"]["blind_trials"] and entry["challengerParams"] is None, entry
                    assert entry["params"] == {}, entry["params"]
                else:
                    assert entry["record"]["variety"]["blind_trials"] == [], entry["record"]["variety"]
                    if entry["decision"] != "replaced":
                        assert set(entry["challengerParams"]) == set(QUANTUM_DEFAULTS["classical_svm"]), entry["challengerParams"]
    finally:
        module["collect_score_table"], module["VARIANTS"] = saved
    _self_check_design()
    print("HyperoptQuantum self-check OK: a classifier stuck on one ranking is input-blind and never written; the result "
          "file goes running -> done with what the decision wrote, or skipped with the reason; the default search is a "
          "fixed design - the same four points of one knob per row on every run, a trial the mean of three seeded fits "
          "with the seed spread in its standard error, a served value outside a held list or a one-value range still "
          "scored by the gate on every seed, a study from before the design archived and started fresh once")


def _self_check_design():
    """
    The default search of 2026-12-22 (FIXED_PARAMS' comment), no backtest:
    python3 -c 'import HyperoptQuantum; HyperoptQuantum._self_check_design()'
    - the tables: the encoding scale 0.1-0.75 by 0.05 and gamma 0.01-1 (log) on every game (28 Dec 2026), every other
      knob one value; four design points per row, the same list on every call; -t over the count; a run's own
      --ranges / --choices open a knob again;
    - the decided widths (28 Dec 2026): each is a design point, the gate's default reference, what the fits of
      src/QuantumModels.py take without parameters and what TrainMetaLearner fits an untuned game's artifact with;
    - seeded_models on the three real classifiers (small tables): the copy fitted with seed k is the model the class
      gives with random_state k, the first fit stays the factory's own, and the seeds do differ;
    - a trial is the mean of its seeds (a stand-in with a random_state): the seeds' scores, the seed-averaged days
      and a standard error of sqrt(day part^2 + seed spread^2 / seeds); one seed is the record of before - the
      value the old objective gave, on the real RBF classifier; the positional objectives the same (Pick3's slot
      bound, a market's P&L);
    - the gate's reference: what is served outside a held list (a sample cap of 4000), a one-value range (C 37,
      120 epochs) or the narrowed scale (1.3) is fitted as it is, on every seed - in the code, a narrowed list
      raises in the gate's FixedTrial;
    - two runs of tune_game on a scratch root: a study from before the design (a trial on the old list) is archived
      and started fresh even when asked to continue; the default run starts fresh again and scores the same four
      points to the same values; a trial's budget is one fit's worth per seed; the gate counts the four trials it
      chose among and pairs them with the references by day.
    """
    import contextlib
    import glob
    import io
    import tempfile
    import warnings
    import optuna
    from src.QuantumModels import QuantumKernelClassifier, VariationalQuantumClassifier, RbfKernelClassifier

    # 1. the tables and the design
    spaces = search_spaces()
    knob = lambda row, game, key: next(k for k in spaces[row][game] if k["key"] == key)
    for game in GAME_CONFIG:
        wanted = {"low": 0.1, "high": 0.75, "step": 0.05}
        for row, key in (("quantum_kernel", "quantumKernel_encodingScale"), ("quantum_vqc", "quantumVqc_encodingScale")):
            found = knob(row, game, key)
            assert {k: found[k] for k in wanted} == wanted and found["kind"] == "float" and not found.get("log"), (game, found)
            points = [p[key] for p in row_design(row, game)]
            assert points == [0.1, 0.2, 0.4, 0.75], (game, points)
            # every point is on the range's own grid: a stored trial of it is one the sampler could have drawn
            assert all(abs((p - found["low"]) / found["step"] - round((p - found["low"]) / found["step"])) < 1e-9 for p in points)
        gamma = knob("classical_svm", game, "classicalSvm_gamma")
        assert (gamma["kind"], gamma["low"], gamma["high"], gamma.get("log"), gamma.get("step")) == ("float", 0.01, 1.0, True, None), gamma
        assert [p["classicalSvm_gamma"] for p in row_design("classical_svm", game)] == [0.01, 0.05, 0.2, 0.5]
        for row in DESIGN_KEYS:
            assert row_design(row, game) == row_design(row, game) and trials_for(row, game) == 4 == DESIGN_SIZE \
                and trials_for(row, game, 9) == 9, "the same points on every call; -t overrides the count"
            for found in spaces[row][game]:
                if found["key"] in FIXED_PARAMS:
                    fixed = FIXED_PARAMS[found["key"]]
                    assert found.get("choices") == [fixed] or found.get("low") == found.get("high") == fixed, found
                else:
                    assert found["key"] == DESIGN_KEYS[row] or found.get("choices") == [4], found
        assert spaces[""][game] == [k for row, _, _ in VARIANTS for k in spaces[row][game]]
    assert set(HELD) <= set(FIXED_PARAMS) and all(len(HELD[key]) == 1 and HELD[key].has(FIXED_PARAMS[key]) for key in HELD)
    # fixed at what an untuned row serves - but the VQC's epochs, fixed at 60 while the model's own default stays 80
    defaults = {key: value for row in QUANTUM_DEFAULTS.values() for key, value in row.items()}
    assert {key for key in FIXED_PARAMS if FIXED_PARAMS[key] != defaults[key]} == {"quantumVqc_epochs"}, FIXED_PARAMS
    assert design_points(row_design("classical_svm", "lotto"), 2) == [{"classicalSvm_gamma": 0.01}, {"classicalSvm_gamma": 0.05}]
    assert design_points(row_design("quantum_kernel", "lotto"), 9, {"quantumKernel_encodingScale": (0.15, 0.5)}) == \
        [{"quantumKernel_encodingScale": 0.2}, {"quantumKernel_encodingScale": 0.4}], "a run's own range leaves the points outside it out"
    # the decided widths (28 Dec 2026) wherever a row is fitted without a tuned one
    from TrainMetaLearner import meta_learner_variants
    decided = {"quantumKernel_encodingScale": 0.2, "quantumVqc_encodingScale": 0.2, "classicalSvm_gamma": 0.05}
    rng = np.random.RandomState(4)
    X, y = rng.rand(60, 5), np.arange(60) % 3 == 0
    trained = {variant[4]: variant[3] for variant in meta_learner_variants("lotto", {})}
    for row, fit in (("quantum_kernel", fit_quantum_kernel), ("quantum_vqc", fit_quantum_vqc), ("classical_svm", fit_classical_svm)):
        key = DESIGN_KEYS[row]
        value = decided[key]
        model = fit(X, y, {"quantumVqc_epochs": 1})
        assert (model.gamma if row == "classical_svm" else model.encoding_scale) == value == QUANTUM_DEFAULTS[row][key], (row, key)
        assert {key: value} in row_design(row, "lotto"), (row, key)
        assert trained[row][key] == value, f"TrainMetaLearner fits an untuned game with {key} {trained[row][key]}, not the decided {value}"
    # a run's own --ranges / --choices open a fixed knob and a held list again
    opened = {k["key"]: k for k in sranges.probe(row_suggest(suggest_classical_svm, "lotto", sranges.parse(
        "classicalSvm_C,0.1,100", "classicalSvm_maxTrainSamples,2,1000,4000")))}
    assert (opened["classicalSvm_C"]["low"], opened["classicalSvm_C"]["high"]) == (0.1, 100.0) \
        and opened["classicalSvm_maxTrainSamples"]["choices"] == [1000, 4000], opened
    assert HISTORY is None and SEEDS == (0, 1, 2) and GATE_SE_MARGIN == 2.5, "the margin's number is not this change's"

    # 2. seeded_models on the real classifiers: 300 rows, a sample cap of 80 so that the seed picks the subsample
    rng = np.random.RandomState(3)
    X = rng.rand(300, 6)
    y = (rng.rand(300) < 0.25).astype(int)
    small = {"quantumKernel_maxTrainSamples": 80, "classicalSvm_maxTrainSamples": 80, "quantumVqc_epochs": 2, "quantumVqc_batchSize": 64}
    made = {fit_quantum_kernel: lambda seed: QuantumKernelClassifier(max_train_samples=80, random_state=seed),
            fit_classical_svm: lambda seed: RbfKernelClassifier(max_train_samples=80, random_state=seed),
            fit_quantum_vqc: lambda seed: VariationalQuantumClassifier(epochs=2, batch_size=64, random_state=seed)}
    for fit_func, by_class in made.items():
        fit = functools.partial(fit_func, params=small)
        models = seeded_models(fit, X, y, SEEDS)
        assert [seed for seed, _ in models] == [0, 1, 2] and len({id(model) for _, model in models}) == 3, fit_func.__name__
        ranks = [ranking_scores(model, X) for _, model in models]
        for seed, rank in zip(SEEDS, ranks):
            assert np.allclose(rank, ranking_scores(by_class(seed).fit(X, y), X)), (fit_func.__name__, seed)
        assert np.allclose(ranks[0], ranking_scores(fit(X, y), X)), "the first seed is the factory's own fit, untouched by the copies"
        assert not np.allclose(ranks[0], ranks[1]) and not np.allclose(ranks[1], ranks[2]), (fit_func.__name__, "the seeds give other models")
    # a stand-in without a random_state is its own only fit
    plain = object()
    assert seeded_models(lambda X, y: plain, X, y, SEEDS) == [(None, plain)]

    # 3. a trial is the mean of its seeds
    cfg = GAME_CONFIG["lotto"]
    names = ["A Model", "B Model"]
    numbers = list(range(cfg["min"], cfg["max"] + 1))

    def table(days, seed=5):
        draw = np.random.RandomState(seed)
        rows = []
        for index in range(days):
            drawn = sorted(int(n) for n in draw.choice(numbers, cfg["draw_size"], replace=False))
            # A Model's score is the label (a perfect ranking for whoever reads it), B Model's a draw
            rows.append({"index": 100 + index, "A Model_scores": {n: float(n in drawn) for n in numbers},
                         "B Model_scores": {n: float(draw.rand()) for n in numbers}, "actual": drawn})
        return rows

    class Seeded:
        """
        A stand-in with a random_state. It ranks by a draw of its seed and its row's searched knob - or, at a
        sample cap of 4000 (a value no trial is given: the held list), by the label A Model's score holds.
        """
        fits = []

        def __init__(self, params, random_state=0):
            self.params, self.random_state = dict(params or {}), int(random_state)

        def fit(self, X, y):
            Seeded.fits.append((self.random_state, dict(self.params)))
            return self

        def rank_scores(self, X):
            X = np.asarray(X, dtype=float)
            if 4000 in (self.params.get("classicalSvm_maxTrainSamples"), self.params.get("quantumKernel_maxTrainSamples")):
                return X[:, 0]
            searched = next(float(self.params[key]) for key in DESIGN_KEYS.values() if key in self.params)
            return np.random.RandomState(1000 * self.random_state + int(round(searched * 100))).rand(len(X))

        def predict_proba(self, X):
            score = self.rank_scores(X)
            return np.column_stack([1.0 - score, score])

    def seeded_fit(X, y, params=None):
        return Seeded(params).fit(X, y)

    def se_of(values):
        return float(np.std(np.asarray(values, dtype=float), ddof=1) / math.sqrt(len(values)))

    rows = table(60)
    X_train, y_train, X_test, y_test, n_test = build_day_split(rows, names, cfg, "actual")
    days = holdout_days(rows)
    assert n_test == 15 and days == ([100 + i for i in range(33, 48)], None), days

    def score(params, suggest=suggest_classical_svm, fit=seeded_fit, game="lotto", **kwargs):
        Seeded.fits = []
        trial = optuna.trial.FixedTrial(dict(params))
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            value = objective_quantum(trial, row_suggest(suggest, game), fit, "self-check", X_train, y_train, X_test, y_test,
                                      n_test, cfg["draw_size"], days=days, **kwargs)
        return value, trial.user_attrs["tuning"], list(Seeded.fits)

    value, tuning, fits = score(QUANTUM_DEFAULTS["classical_svm"])
    per_seed = [score_holdout(Seeded(QUANTUM_DEFAULTS["classical_svm"], seed), X_test, y_test, n_test, cfg["draw_size"]) for seed in SEEDS]
    seed_scores = [float(s[0]) for s in per_seed]
    by_day = [sum(s[3][d] for s in per_seed) / 3 for d in range(n_test)]
    seed_sd = float(np.std(seed_scores, ddof=1))
    assert [seed for seed, _ in fits] == [0, 1, 2] and tuning["seeds"] == 3 and tuning["seed_scores"] == seed_scores, tuning
    assert abs(value - sum(seed_scores) / 3) < 1e-12 and value == tuning["score"] and len(set(seed_scores)) > 1 and seed_sd > 0, tuning
    assert tuning["day_keys"] == days[0] and max(abs(a - b) for a, b in zip(tuning["day_values"], by_day)) < 1e-6, tuning
    assert abs(tuning["day_se"] - se_of(by_day)) < 1e-9 and abs(tuning["seed_sd"] - seed_sd) < 1e-12 \
        and abs(tuning["score_se"] - math.sqrt(se_of(by_day) ** 2 + seed_sd ** 2 / 3)) < 1e-9, tuning
    assert abs(tuning["hits_mean"] - sum(s[1] for s in per_seed) / 3) < 1e-12 and tuning["kind"] == "holdout_hits" and tuning["days"] == 15
    # one seed: the record of before - its standard error is the days' alone, another number than the three seeds'
    value, single, fits = score(QUANTUM_DEFAULTS["classical_svm"], seeds=(0,))
    assert value == seed_scores[0] and "seeds" not in single and len(fits) == 1 \
        and abs(single["score_se"] - se_of(per_seed[0][3])) < 1e-12 and single["score_se"] != tuning["score_se"], single
    # ... and on the real RBF classifier the one-seed value is the old objective's: one fit of the factory, scored
    params = dict(QUANTUM_DEFAULTS["classical_svm"])
    value, real, _ = score(params, fit=fit_classical_svm, seeds=(0,))
    assert value == score_holdout(fit_classical_svm(X_train, y_train, params), X_test, y_test, n_test, cfg["draw_size"])[0], value
    value, real, _ = score(params, fit=fit_classical_svm)
    assert real["seeds"] == 3 and abs(value - sum(real["seed_scores"]) / 3) < 1e-12, real
    # the variety fields are those of the seed with the least variety
    value, varied, _ = score(QUANTUM_DEFAULTS["classical_svm"], variety_line=0.95)
    assert varied["input_blind"] is False and varied["tickets"] == 15 and abs(varied["score"] - tuning["score"]) < 1e-12, varied

    # the positional objectives: Pick3's slot bound and a market's P&L, seed-averaged the same way
    def positional(game, positions, days_count=40):
        draw = np.random.RandomState(7)
        table_rows = [{"index": day, "actual_ordered": [int(d) for d in draw.randint(0, 10, positions)],
                       **{f"{name}_position_scores": [{d: float(draw.rand()) for d in range(10)} for _ in range(positions)]
                          for name in names}} for day in range(days_count)]
        Xp, yp, Xt, yt, actual = build_positional_day_split(table_rows, names, positions)
        out = []
        for seeds in (None, (0,)):
            trial = optuna.trial.FixedTrial(dict(QUANTUM_DEFAULTS["classical_svm"]))
            with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                value = objective_quantum_positional(
                    trial, row_suggest(suggest_classical_svm, game), seeded_fit, "self-check", Xp, yp, Xt, actual, positions, game,
                    slot_bound=not helpers.is_market_game(game), seeds=seeds, days=holdout_days(table_rows))
            out.append((value, trial.user_attrs["tuning"]))
        return out, len(actual)

    for game, positions in (("pick3", 3), ("crypto", 5)):
        ((value, three), (one_value, one)), scored = positional(game, positions)
        assert three["seeds"] == 3 and abs(value - sum(three["seed_scores"]) / 3) < 1e-12 and three["seed_scores"][0] == one_value, (game, three)
        assert "seeds" not in one and three["kind"] == one["kind"] and len(three["day_values"]) == scored == len(one["day_values"]) \
            and three["day_keys"] == one["day_keys"], (game, three)
        assert abs(three["score_se"] - math.sqrt(three["day_se"] ** 2 + three["seed_sd"] ** 2 / 3)) < 1e-9 and three["seed_sd"] > 0, (game, three)
        assert abs(three["day_se"] - se_of(three["day_values"])) < 1e-5, (game, three)

    # 4. the gate's reference: what is served, outside a held list, a one-value range and the narrowed scale
    served_svm = {"classicalSvm_nFeatures": 4, "classicalSvm_gamma": 0.011, "classicalSvm_C": 37.0, "classicalSvm_maxTrainSamples": 4000}
    value, tuning, fits = score(served_svm)
    assert [seed for seed, _ in fits] == [0, 1, 2] and all(params == served_svm for _, params in fits), fits
    assert tuning["hits_mean"] == cfg["draw_size"] and tuning["seeds"] == 3 and abs(value - (cfg["draw_size"] + 0.01)) < 1e-9, tuning
    served_vqc = {"quantumVqc_nQubits": 4, "quantumVqc_numLayers": 4, "quantumVqc_encodingScale": 1.3,
                  "quantumVqc_learningRate": 0.007, "quantumVqc_epochs": 120, "quantumVqc_batchSize": 64}
    _, _, fits = score(served_vqc, suggest=suggest_quantum_vqc)
    assert len(fits) == 3 and all(params == served_vqc for _, params in fits), fits
    for name, held in (("classicalSvm_maxTrainSamples", 4000), ("quantumVqc_batchSize", 64)):
        try:
            optuna.trial.FixedTrial({name: held}).suggest_categorical(name, [FIXED_PARAMS[name]])
            raise AssertionError("a list narrowed in the code scores a served value outside it?")
        except ValueError:
            pass   # why the lists keep their values in the suggest call and are held through the --choices path
    # a trial is given the fixed knobs around its design point, whatever the sampler
    verbosity = optuna.logging.get_verbosity()
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    study = optuna.create_study(direction="maximize")
    with contextlib.redirect_stdout(io.StringIO()):
        enqueue_design(study, design_points(row_design("quantum_vqc", "keno"), 1))
    study.optimize(lambda t: float(len(row_suggest(suggest_quantum_vqc, "keno")(t))), n_trials=1)
    assert study.trials[0].params == {"quantumVqc_nQubits": 4, "quantumVqc_numLayers": 2, "quantumVqc_encodingScale": 0.1,
                                      "quantumVqc_learningRate": 0.05, "quantumVqc_epochs": 60, "quantumVqc_batchSize": 128}, study.trials[0].params

    # 5. two runs of tune_game on a scratch root
    module = globals()
    saved = (module["collect_score_table"], module["VARIANTS"], module["HISTORY"], module["_optimize"])
    budgets = []

    def spy_optimize(studyName, optunaDatabase, objective, n_trials, parallel, trialTimeout, on_trial_done):
        budgets.append((studyName, n_trials, trialTimeout))
        return saved[3](studyName, optunaDatabase, objective, n_trials, parallel, trialTimeout, on_trial_done)

    try:
        module["collect_score_table"] = lambda *a, **k: (rows, names, "actual", 0)
        module["VARIANTS"] = [("quantum_kernel", seeded_fit, suggest_quantum_kernel), ("classical_svm", seeded_fit, suggest_classical_svm)]
        module["_optimize"] = spy_optimize
        with tempfile.TemporaryDirectory() as root, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            served = {**served_svm, "quantumKernel_nQubits": 4, "quantumKernel_encodingLayers": 3, "quantumKernel_encodingScale": 0.45,
                      "quantumKernel_C": 37.0, "quantumKernel_maxTrainSamples": 4000}
            with open(os.path.join(root, "bestParams_lotto.json"), "w") as handle:
                json.dump(served, handle)
            url = f"sqlite:///{os.path.join(root, 'db.sqlite3')}"
            svm, kernel = study_name("lotto", "classical_svm"), study_name("lotto", "quantum_kernel")
            # a study from before the design: its trial is on the old list, and it refuses the list held to one value
            before = open_study(svm, url, quiet=True)
            before.optimize(lambda t: float(t.suggest_categorical("classicalSvm_maxTrainSamples", [1000, 2000, 4000])), n_trials=1)
            try:
                before.optimize(lambda t: float(t.suggest_categorical("classicalSvm_maxTrainSamples", [2000])), n_trials=1)
                raise AssertionError("a stored study takes a narrowed list?")
            except ValueError:
                pass
            del before

            def run(resultName, history, n_trials=None):
                module["HISTORY"] = history
                resultPath = os.path.join(root, "results", resultName)
                with contextlib.redirect_stdout(io.StringIO()):
                    tune_game("lotto", cfg, root, 300, n_trials, 2, 60, url, variants=["quantum_kernel", "classical_svm"],
                              variety_line=0.95, result_file=resultPath)
                with open(resultPath) as handle:
                    entries = json.load(handle)["studies"]
                trials = {name: sorted(open_study(name, url, quiet=True).get_trials(deepcopy=False), key=lambda t: t.number)
                          for name in (kernel, svm)}
                return entries, trials

            archived = lambda name: sorted(glob.glob(os.path.join(root, "data", "hyperoptArchive", f"{name}-*.json.gz")))
            # the first run is asked to continue (--continue-history): the study from before the design is archived
            # and started fresh all the same
            assert run_history(None, True)[""] < QUANTUM_DESIGN_STAMP, "a study of the search of 22 Dec would continue on the old widths"
            entries, trials = run("first.json", quantum_history(None, True))
            assert len(archived(svm)) == 1 and sarchive.read_archive(archived(svm)[0])["trialCount"] == 2 and not archived(kernel), archived(svm)
            assert entries[svm]["history"]["archivedTrials"] == 2 and entries[svm]["history"]["from"] == QUANTUM_DESIGN_STAMP, entries[svm].get("history")
            assert open_study(svm, url, quiet=True).user_attrs.get(sarchive.ATTR) == QUANTUM_DESIGN_STAMP
            assert budgets == [(kernel, 4, 180), (svm, 4, 180)], f"four trials, one fit's budget per seed: {budgets}"
            first = {}
            for name, key, points in ((kernel, "quantumKernel_encodingScale", [0.1, 0.2, 0.4, 0.75]), (svm, "classicalSvm_gamma", [0.01, 0.05, 0.2, 0.5])):
                entry, mine = entries[name], trials[name]
                assert entry["status"] == "done" and entry["wanted"] == 4 and entry["days"] == 300 and entry["holdoutDays"] == 15, entry
                assert [t.state.name for t in mine] == ["COMPLETE"] * 4 and [t.params[key] for t in mine] == points, [t.params for t in mine]
                assert all({k: v for k, v in t.params.items() if k in FIXED_PARAMS} == {k: FIXED_PARAMS[k] for k in t.params if k in FIXED_PARAMS}
                           and len(t.params) == len(QUANTUM_DEFAULTS[name.split("-", 1)[1]]) for t in mine), [t.params for t in mine]
                assert all(t.user_attrs["tuning"]["seeds"] == 3 and len(t.user_attrs["tuning"]["day_values"]) == 15 for t in mine)
                assert [t.user_attrs["design"] for t in mine] == [{"point": i, "of": 4} for i in range(4)]
                # the gate scored what is served (a cap of 4000: the stand-in's perfect ranking) on every seed, and
                # it stays; the challenger is the best of the four points the gate counted, paired by day
                record = entry["record"]
                assert record["decision"] == "kept" and abs(record["incumbent"] - (cfg["draw_size"] + 0.01)) < 1e-9 \
                    and record["incumbent_tuning"]["seeds"] == 3 and record["default_tuning"]["seeds"] == 3, record
                assert record["n_trials"] == 4 and record["run_trials"] == 4 and record["margin_se"] == 2.5 \
                    and record["margins"]["incumbent"]["basis"] == "paired" and record["margins"]["incumbent"]["days"] == 15 \
                    and "day_values" not in record["challenger_tuning"], record
                first[name] = [(t.params, t.value) for t in mine]
            with open(os.path.join(root, "bestParams_lotto.json")) as handle:
                assert {k: v for k, v in json.load(handle).items() if k != "tuningGate"} == served, "what is served stays"

            # the second run, the default: fresh again - the first run's trials are archived, the same four points
            # are scored, and on the same table they score the same
            later = quantum_history(None)
            assert later[""] > QUANTUM_DESIGN_STAMP
            entries, trials = run("second.json", later)
            for name in (kernel, svm):
                assert len(archived(name)) == (2 if name == svm else 1) and entries[name]["history"]["archivedTrials"] == 4, entries[name].get("history")
                assert [(t.params, t.value) for t in trials[name]] == first[name], "the same four points on every run, scored the same on the same days"
    finally:
        module["collect_score_table"], module["VARIANTS"], module["HISTORY"], module["_optimize"] = saved
        optuna.logging.set_verbosity(verbosity)
    print("HyperoptQuantum design self-check OK: one searched knob per row on four fixed points, every other knob one value "
          "or a list held to one; a trial is the mean of three seeded fits and its standard error holds their spread; the "
          "gate scores what is served as it is; a run starts its studies fresh")


if __name__ == "__main__":
    if is_running():
        print("Another instance is already running. Exiting.")
        sys.exit(1)

    if not create_lock():
        print("Failed to create lock file. Exiting.")
        sys.exit(1)

    install_sigterm_handler()

    try:
        try:
            helpers.git_pull()
        except Exception as e:
            print("Failed to get latest changes")

        parser = argparse.ArgumentParser(
            prog='Sequence Predictor',
            description='Tries to predict a sequence of numbers',
            epilog='Check it out'
        )

        # 150 days: enough holdout days (~37) that the hits-per-day mean is
        # not owned by a couple of lucky draws, while the one-off score
        # collection stays well under TrainMetaLearner's 300-day pass.
        # Default matches TrainMetaLearner's 300-day window on purpose: this
        # script runs first in runHyperopt.sh and persists its collected score
        # table, so collecting the full window here means the meta-learner
        # retrain minutes later reuses it instead of redoing the pipeline's
        # most expensive stage (the doubled collection cost was flagged in
        # review). Bonus: tuning holdout grows from ~37 to ~75 days.
        parser.add_argument('-d', '--days', type=int, default=300)
        parser.add_argument('-t', '--trials', type=int, default=None,
                            help='Trials per study for this run. Default (22 Dec 2026; 15 until then): the row\'s fixed '
                                 'design, four values of its one searched knob, each trial the mean of three seeded '
                                 'fits. More than the design adds sampled trials behind it; fewer takes its first points.')
        parser.add_argument(
            '--parallel-trials', type=int, default=0,
            help='Upper bound on trials evaluated at the same time, each in its own process. 0 '
                 '(default) = auto: one per core (a quantum fit is single-threaded numpy), launched '
                 'only while the memory gate allows (see HyperoptRunner.optimize_study). 1 = off.')
        parser.add_argument(
            '--trial-timeout', type=int, default=1800,
            help='Wall-clock budget in seconds for one fit\'s worth of a trial: a trial fits every seed (3), so it '
                 'is killed and recorded as pruned after this many seconds per seed. Fits are seconds to minutes, '
                 'this catches a runaway qubit/sample count.')
        parser.add_argument('-s', '--save', type=helpers.str2bool, default=True)
        parser.add_argument(
            '--gate-margin', type=float, default=0.0,
            help="How much a run's best trial must beat the served parameters and the untuned defaults by, "
                 "re-scored on this run's holdout, before it is written (src/TuningGate.py)")
        parser.add_argument('--no-gate', action='store_true', help="Write each study's best trial of this run without the comparison")
        parser.add_argument(
            '--gate-se-margin', type=float, default=GATE_SE_MARGIN,
            help="The margin in standard errors of the day-by-day difference with what it is compared to, on top of the "
                 "allowance for being the best of the run's trials (src/TuningGate.py, 22 Dec 2026); the larger of this and --gate-margin "
                 "applies. 2.5 since 27 Oct 2026 (1 until then): a single fit moves about 0.9 SE with its seed alone")
        parser.add_argument(
            '-v', '--variants', type=str, default=",".join(v[0] for v in VARIANTS),
            help='Comma-separated variants (studies) to tune: ' + ", ".join(
                f"{v[0]} ({VARIANT_ROWS[v[0]]})" for v in VARIANTS) + '. Default: all three.')
        parser.add_argument(
            '--result-file', type=str, default=None,
            help="Also write each study's progress and the gate's verdict - with what it would write - to this JSON "
                 "file (src/TuningResult). The Hyperopts page runs the tuner this way with -s false (12 Nov 2026).")
        parser.add_argument(
            '--variety-line', type=float, default=None,
            help="The variety rule's line (12 Nov 2026): a parameter set whose classifier gives the same ticket "
                 "on this share of the holdout days or more is input-blind - neither written nor served back (lottery "
                 "games only). 0.5-1.0 (or 50-100); default the setting in config/tuning.json, else 0.95.")
        parser.add_argument(
            '-g', '--games',
            type=str,
            # The week games (cryptoweek, sharesweek) are left out by default: three
            # studies per game on a chain step that already takes seven hours, for
            # rows with a few hundred weeks of history. Name them with -g to tune them.
            default=",".join(g for g in GAME_CONFIG if g not in PERIOD_MARKETS),
            help='Comma-separated list of games, e.g. "keno,lotto"'
        )

        parser.add_argument(
            '--ranges', type=str, default='',
            help='Other search ranges for this run (1 Dec 2026, src/SearchRanges.py): key,minimum,maximum for every '
                 'key. The kind, step and log scale stay the tuner\'s own; the gate still scores what is served and '
                 'the defaults as they are.')
        parser.add_argument(
            '--choices', type=str, default='',
            help='List knobs held to some of their values for this run (6 Dec 2026, src/SearchRanges.py): key,how many,'
                 'values for every key, e.g. lstm_units,2,16,32. With --study-tag, like --ranges.')
        parser.add_argument(
            '--study-tag', type=str, default='',
            help='Run the studies under their name with -<tag> added (letters and digits): studies of their own, so '
                 'the trials of another search box do not steer this one.')
        sarchive.add_arguments(parser)   # --fresh / --history-from (2026-12-22)
        parser.add_argument(
            '--continue-history', action='store_true',
            help='Keep the studies\' earlier trials. Default (22 Dec 2026): every study of a run starts fresh - its '
                 'trials are archived (data/hyperoptArchive/) and removed first; a run scores a fixed design, so '
                 'nothing reads them. A study from before the 28 Dec 2026 search starts fresh even with this.')
        args = parser.parse_args()

        print_intro()
        RANGES = sranges.parse(args.ranges, args.choices)
        STUDY_TAG = args.study_tag or None
        # every study of a run starts fresh unless --continue-history (quantum_history)
        ASKED_HISTORY = sarchive.asked(args)
        HISTORY = quantum_history(ASKED_HISTORY, args.continue_history)
        print("History: the earlier trials are kept (--continue-history), except in a study from before the "
              f"28 Dec 2026 search ({QUANTUM_DESIGN_STAMP})" if args.continue_history
              else "History: every study of this run starts fresh - its earlier trials are archived and removed first")
        sranges.study_name("check", STUDY_TAG)
        if RANGES:
            print(f"Search ranges of this run: {sranges.describe(RANGES)}")
        if STUDY_TAG:
            print(f"Studies of their own: -{STUDY_TAG} added to their names")

        days_back = int(args.days)
        # None: each row's own count, its fixed design's size (trials_for)
        n_trials = None if args.trials is None else int(args.trials)
        pushToGit = bool(args.save)
        cores = max(1, cpu_count() - 1)
        parallel = cores if int(args.parallel_trials) <= 0 else max(1, min(int(args.parallel_trials), cores))
        trialTimeout = int(args.trial_timeout)
        GATE_ENABLED = not args.no_gate
        GATE_MARGIN = float(args.gate_margin)
        GATE_SE_MARGIN = float(args.gate_se_margin)
        resultFile = args.result_file or None
        VARIETY_LINE = (tres.clamp_line(args.variety_line) if args.variety_line is not None
                        else tres.load_variety_line(os.getcwd()))
        print(f"Variety line: {tres.line_text(VARIETY_LINE)} of the holdout days on one ticket = input-blind "
              f"(lottery games)")
        variants = [v.strip() for v in args.variants.split(',') if v.strip()]
        unknown_variants = [v for v in variants if v not in VARIANT_ROWS]
        if unknown_variants:
            print(f"Unknown variant(s), ignoring: {unknown_variants}")
        variants = [v for v in variants if v in VARIANT_ROWS]
        print("Selected variants:", variants)

        print("Push to git: ", pushToGit)
        print("Running ", "the fixed design's" if n_trials is None else n_trials, "trials,", len(SEEDS), "seeds per trial")

        games = [g.strip() for g in args.games.split(',') if g.strip()]
        unknown_games = [g for g in games if g not in GAME_CONFIG]
        if unknown_games:
            print(f"Unknown game(s), ignoring: {unknown_games}")
        print("Selected games:", games)

        path = os.getcwd()
        # A malformed lockbox.json must stop the run here, before any backtest
        # is spent - not fail every game inside its own try and exit 0.
        try:
            lockbox = load_lockbox(path)
        except ValueError as e:
            print(f"LOCKBOX ERROR: {e}")
            sys.exit(1)
        if lockbox:
            print(f"Tuning under the {describe_lockbox(lockbox)}: its days are withheld from every table")
        optunaDatabase = "sqlite:///db.sqlite3"

        for dataset_name, game_cfg in GAME_CONFIG.items():
            if dataset_name not in games:
                continue
            try:
                tune_game(dataset_name, game_cfg, path, days_back, n_trials, parallel, trialTimeout, optunaDatabase, lockbox,
                          variants=variants, variety_line=VARIETY_LINE, result_file=resultFile)
            except Exception as e:
                print(f"Failed to Hyperopt {dataset_name.capitalize()}: {e}")

        try:
            if pushToGit:
                helpers.git_push(commit_message="Saving latest quantum hyperopt")
        except Exception as e:
            print("Failed to push latest predictions:", e)
    finally:
        remove_lock()
