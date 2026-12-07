import os, argparse, json, sys, math, copy
# Pin the BLAS/OpenMP thread pools before numpy (via optuna) is imported: every
# Backtester worker otherwise inherits a 16-thread OpenBLAS pool whose
# spin-waiting was measured at ~10 cores of pure overhead per single-threaded
# CatBoost fit (load average 45 on 16 cores, 3x slower trials). The boosting
# libraries get their thread count explicitly (setNumThreads) and CatBoost uses
# its own pool, so this only removes waste.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import optuna
import numpy as np
import time
from multiprocessing import cpu_count

from art import text2art
from datetime import datetime

from src.Backtester import Backtester, BacktestTimeout
from src.DataLoader import DataLoader
from src.XGBoost import XGBoostPredictor, XGBoostMultiLabelPredictor
from src.LightGBM import LightGBMPredictor, LightGBMMultiLabelPredictor
from src.CatBoost import CatBoostPredictor, CatBoostMultiLabelPredictor
from src.BoostingBase import apply_boosting_params, BOOSTING_PARAM_SUFFIXES
from src.TuningScore import score_rows, attrs_for_trial, describe
from src.TuningGate import challenge, make_defaults, prune_keno_flags, evaluate_reference
import src.TuningResult as tres
import src.SearchRanges as sranges
from src.Lockbox import (load_or_warn as load_lockbox, split_rows as lockbox_split, window_counts as lockbox_window,
                         describe as describe_lockbox, describe_withheld as describe_lockbox_withheld)
from src.Command import Command
from src.Helpers import Helpers
from src.DataFetcher import DataFetcher
from src.HyperoptRunner import (open_study, fail_stale_running_trials, has_completed_trials, optimize_study,
                                mark_trial_skipped, install_sigterm_handler, total_memory_gb)

command = Command()
helpers = Helpers()
dataFetcher = DataFetcher()

LOCK_FILE = os.path.join(os.getcwd(), "process.lock")

# Same per-game configuration HyperoptStatistics.py uses - the Backtester's
# DataLoader needs the real number range/draw size instead of falling back to
# a default, and skip_last_columns/special_column_count decide how the trailing
# bonus/special column(s) are handled (Lotto's bonus number is dropped; the
# Euromillions stars / EuroDreams dream number / VikingLotto super viking are
# modeled independently - see Helpers.run_model_with_special_column).
GAME_CONFIG = {
    "euromillions": {"min": 1, "max": 50, "draw_size": 5, "skip_last_columns": 0, "special_column_count": 2},
    "lotto":        {"min": 1, "max": 45, "draw_size": 6, "skip_last_columns": 1, "special_column_count": 0},
    "eurodreams":   {"min": 1, "max": 40, "draw_size": 6, "skip_last_columns": 0, "special_column_count": 1},
    # Keno: 20 of 1-70 since March 2008 - the same entry as HyperoptStatistics.GAME_CONFIG (corrected from 1-80 on 5 Oct 2026).
    "keno":         {"min": 1, "max": 70, "draw_size": 20, "skip_last_columns": 0, "special_column_count": 0},
    "pick3":        {"min": 0, "max": 9, "draw_size": 3, "skip_last_columns": 0, "special_column_count": 0},
    "vikinglotto":  {"min": 1, "max": 48, "draw_size": 6, "skip_last_columns": 0, "special_column_count": 1},
    # Joker+: six digits 0-9 in drawn order (positional like pick3, see
    # Helpers.is_positional_game) plus the zodiac sign as a 12-class special
    # column (codes 0..11, Helpers.encode_zodiac) - same entry as
    # HyperoptStatistics.GAME_CONFIG.
    "jokerplus":    {"min": 0, "max": 9, "draw_size": 6, "skip_last_columns": 0, "special_column_count": 1},
}

KENO_SUBSET_VALUES = [5, 6, 7, 8, 9, 10]

# Games with a real payout table - the Backtester computes profit rows for
# them and the objective is built on capped profit per bet (src/TuningScore.py;
# mirrors HyperoptStatistics.PAYOUT_GAMES).
PAYOUT_GAMES = ("keno", "pick3", "jokerplus")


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
    ascii_art = text2art("Predictor Hyperopt")
    print("============================================================")
    print("Predictor Hyperopt - Boosting")
    print("Licence : MIT License")
    print(ascii_art)
    print("Find best boosting parameters for Predictor")


# The game's served Keno subset sizes, set per game in __main__ from
# bestParams_<game>.json (None = every playable size, what Predictor's own
# template serves). Module global so the objectives - which run in forked
# trial processes and in the gate's reference children - inherit it.
SERVED_KENO_SUBSETS = None


def keno_subsets_served(bestParams):
    """
    The Keno subset sizes the game serves: the global use_<n> flags, a
    missing flag read as served (Predictor's statisticalMethod and boosting
    templates default them to True; its vote-ensemble rows read a missing
    flag as not played - the file has carried all six keys for years).
    """
    return [size for size in KENO_SUBSET_VALUES if bestParams.get(f"use_{size}", True)]


def served_keno_subsets(model_name):
    """
    The Keno subset sizes a trial (and a gate reference) bets on: the sizes
    the game serves. Until September 2026 this was suggest_keno_subset, a
    searched per-model inclusion mask written as "<model>_use_<n>" keys -
    which Predictor never read (getKenoSubsetSizes uses the global flags), so
    a trial's value depended on ticket sizes that never reached production
    and the gate would have compared unlike tickets. Returns None when the
    game serves no playable size (the caller treats the trial as invalid).
    The stale per-model keys in older files are simply ignored.
    """
    sizes = list(KENO_SUBSET_VALUES) if SERVED_KENO_SUBSETS is None else list(SERVED_KENO_SUBSETS)
    return sizes or None


# The lockbox (src/Lockbox.py, lockbox.json), set in __main__; a module global like SERVED_KENO_SUBSETS so the trial
# processes and the gate's reference children inherit it. Its days are backtested - each refit block is fitted on
# all history before it, as the daily predictor fits on everything - but never scored: the trials, the pruner's
# partial scores, the gate's re-scores of the served parameters and the defaults and the standard error behind its
# margin are all on the window's other days (26 Oct 2026; until then this tuner only warned - 22 of the 90 tuning
# draws of euromillions, lotto and eurodreams were lockbox draws, 12 of vikinglotto's).
LOCKBOX = None

# The Hyperopts page (12 Nov 2026; HyperoptDeepLearning.py is the reference, src/TuningResult.py the shared
# helpers) - the same wiring as HyperoptStatistics.py. With --result-file a run also writes each study's state there:
# running / gate / done / failed, the trials done, what is being scored right now (a trial or a gate reference, and
# its day) and the gate's verdict with what it writes and what "Apply this run's best" would write. Without it (the
# weekly chain) nothing of this is written. Module globals like LOCKBOX: the trial processes and the gate's reference
# children inherit what the parent set before the fork. Parallel trials (parallel_trials_for) each write their own
# "current" under TuningResult's lock - the field shows whichever trial wrote last, at most every
# CURRENT_EVERY_SECONDS per trial process.
RESULT_FILE = None
RESULT_KEY = None
CURRENT_ROLE = "trial"      # "trial", or "incumbent"/"default" while the gate re-scores a reference
CURRENT_TRIAL = None        # the trial number being scored (set by trial_objective in the trial's own process)
CURRENT_EVERY_SECONDS = 5.0
_last_current_write = [0.0]
# The variety rule (11-12 Nov 2026): a candidate that gives the same ticket on VARIETY_LINE or more of its scored
# backtest draws is input-blind - neither written nor served back, and it blocks nothing (TuningGate.challenge
# variety=True). Every game of this tuner is a lottery game. Set in __main__ from --variety-line or
# config/tuning.json; RunBacktest.py, which imports this module, scores with the default line.
VARIETY_LINE = tres.DEFAULT_VARIETY_LINE


def variety_applies(dataset_name):
    """The lottery games only - as HyperoptStatistics.variety_applies (a market game's bins may well repeat)."""
    return not helpers.is_market_game(dataset_name)


def describe_variety(tuning):
    """The log line's variety note: only an input-blind candidate is called out (12 Nov 2026)."""
    if not (isinstance(tuning, dict) and tuning.get("input_blind") is True):
        return ""
    share = tuning.get("same_ticket_mean")
    share_text = f"{share * 100:.0f}%" if isinstance(share, (int, float)) else "?"
    return f" | INPUT-BLIND: the same ticket on {share_text} of {tuning.get('tickets')} draws"


def report_current(day, days):
    """The result file's "current" (role, trial, day): throttled per process, the window's last day always written."""
    if not RESULT_FILE or not RESULT_KEY:
        return
    now = time.time()
    if (days is None or day < days) and now - _last_current_write[0] < CURRENT_EVERY_SECONDS:
        return
    _last_current_write[0] = now
    tres.safe_write_result(RESULT_FILE, RESULT_KEY, current=tres.current(CURRENT_ROLE, day, days, trial=CURRENT_TRIAL))


def trial_objective(objective):
    """The study's objective, recording which trial is scored (for "current") in the process that scores it."""
    def run(trial):
        global CURRENT_TRIAL
        CURRENT_TRIAL = getattr(trial, "number", None)
        return objective(trial)
    return run


def gate_evaluate(objective, timeout_seconds, label, days):
    """TuningGate's default reference scoring, with the role set in the parent before the fork (see report_current)."""
    def evaluate(params, role):
        global CURRENT_ROLE
        CURRENT_ROLE = role
        _last_current_write[0] = 0.0
        report_current(0, days)
        try:
            return evaluate_reference(objective, params, timeout_seconds, f"{label} {role}")
        finally:
            CURRENT_ROLE = "trial"
    return evaluate


def study_progress(study_name, storage_url, known_trials):
    """The result file's "progress" for one study: this run's trials (TuningResult.trial_progress)."""
    study = open_study(study_name, storage_url, quiet=True)
    return tres.trial_progress(study.get_trials(deepcopy=False), known_trials)


def trial_params(study, number):
    """A trial's parameters by its number (None: not found)."""
    if number is None:
        return None
    for t in study.get_trials(deepcopy=False):
        if t.number == number:
            return dict(t.params)
    return None


def withhold_lockbox(results, dates):
    """The Backtester rows outside LOCKBOX (all of them without one); `dates` are the loader's, row "index" order."""
    return lockbox_split(results, list(dates or []), LOCKBOX)[0]


def lockbox_days(dataPath, game_cfg, days_to_rebuild, years_back=None):
    """(withheld, scored): the days of this history's tuning window run_backtest withholds under LOCKBOX, and the rest."""
    if not LOCKBOX:
        return 0, None
    probe = DataLoader()
    probe.setDataPath(dataPath)
    probe.setGameRange(game_cfg["min"], game_cfg["max"])
    probe.setDrawSize(game_cfg["draw_size"])
    probe.load_numbers(skipLastColumns=game_cfg["skip_last_columns"], years_back=years_back)
    return lockbox_window(getattr(probe, "dates", []), days_to_rebuild, LOCKBOX)


def run_backtest(model_name, model, dataset_name, dataPath, game_cfg, subsets, days_to_rebuild, years_back,
                 max_seconds=None, refit_every=1, num_workers=None, trial=None):
    """
    Same Backtester-driven evaluation HyperoptStatistics.py uses (rolling
    walk-forward over the last `days_to_rebuild` draws, each day retrained on
    only the data before it), returning that model's compact summary dict
    with the tuning objective attached under "tuning" (src/TuningScore.py: a
    lower confidence bound over the days, jackpots capped - see there for why
    raw profit per bet was replaced). Backtester reseeds numpy/random per
    (day, model), so a given set of hyperparameters scores deterministically;
    a repeat would return the same number, which is why the objective works
    on the spread over the days instead.
    """
    loader = DataLoader()
    loader.setDataPath(dataPath)
    loader.setGameRange(game_cfg["min"], game_cfg["max"])
    loader.setDrawSize(game_cfg["draw_size"])

    numbers, _, _ = loader.load_numbers(skipLastColumns=game_cfg["skip_last_columns"], years_back=years_back)
    total_rows = len(numbers)

    if total_rows == 0:
        return {}

    start_index = max(0, total_rows - days_to_rebuild)

    backtester = Backtester(loader)
    backtester.add_model(model_name, model)

    # Only Keno/Pick3/Joker+ have a real payout model to score profit with
    # (see Helpers.keno_ticket_profit/pick3_ticket_profit/
    # jokerplus_ticket_profit) - other games fall back to avg hits as the
    # tuning objective.
    # as in HyperoptStatistics.run_backtest: a positional game without a
    # payout table must still be named, or its tickets come back sorted
    has_payout = dataset_name in PAYOUT_GAMES
    game_param = dataset_name if (has_payout or helpers.is_positional_game(dataset_name)) else None

    # Streaming pruning: after every completed day the partial summary is
    # scored with the SAME function the final value uses and reported to
    # Optuna; PercentilePruner (boost_pruner) then stops a trial that sits in
    # the bottom quartile after half the window. Pruned trials are recorded
    # as PRUNED - never as a bad score - so the ranking of finished trials is
    # untouched. Pruning decides which trials finish, so it sees only the
    # scored days too: the step is the number of days outside the lockbox
    # completed so far, and a lockbox day reports nothing (26 Oct 2026; with
    # no lockbox in the window the step is the day count, as before).
    positional = helpers.is_positional_game(dataset_name)
    progress_callback = None
    window = total_rows - start_index
    if trial is not None:
        reported = [0]

        def progress_callback(iteration, rows):
            report_current(iteration, window)   # the Hyperopts page's "current" (no-op without --result-file)
            scored = withhold_lockbox(rows, getattr(loader, "dates", []))
            if len(scored) <= reported[0]:
                return
            reported[0] = len(scored)
            partial = score_rows(scored, model_name, payout=has_payout, positional=positional, game=dataset_name)
            trial.report(partial["score"], step=len(scored))
            if trial.should_prune():
                raise optuna.TrialPruned()
    elif RESULT_FILE:
        # no pruning (--prune-percentile 0): the page's "current" only - without --result-file no callback, as before
        def progress_callback(iteration, rows):
            report_current(iteration, window)

    results = backtester.backtest(
        max_seconds=max_seconds,
        chunksize=max(1, int(refit_every)),
        num_workers=num_workers,
        progress_callback=progress_callback,
        start_index=start_index,
        end_index=total_rows,
        generate_subsets=subsets,
        skipLastColumns=game_cfg["skip_last_columns"],
        years_back=years_back,
        include_baselines=False,
        verbose=False,
        game=game_param,
        special_column_count=game_cfg["special_column_count"]
    )

    # The lockbox days were backtested but are not scored (see LOCKBOX). The loader's dates are read after the
    # backtest - it reloaded the history it ran on.
    results = withhold_lockbox(results, getattr(loader, "dates", []))
    summary = backtester.summarize(results)
    model_summary = dict(summary.get("models", {}).get(model_name, {}))
    # the variety rule's fields (12 Nov 2026) on the same scored days: one ticket per draw, "<model>_prediction". The
    # pruner's partial scores above go without them - they only rank a trial against its peers at a checkpoint.
    model_summary["tuning"] = score_rows(results, model_name, payout=has_payout, positional=positional,
                                         game=dataset_name,
                                         variety_line=VARIETY_LINE if variety_applies(dataset_name) else None)
    return model_summary


def score_from_summary(model_summary):
    """
    Optuna objective value: the "tuning" score run_backtest attached
    (src/TuningScore.py - a lower confidence bound over the window's days,
    capped profit per bet where this game has a payout model, slot hits for
    the positional games, hits otherwise). A summary without it (an older
    caller) falls back to the pre-September-2026 value, raw profit_per_bet
    or avg hits - the number one jackpot-tier payout in the window could
    decide (see Backtester.summarize()'s "lucky_strikes").
    """
    if not model_summary:
        return float("-inf")

    tuning = model_summary.get("tuning")
    if tuning is not None:
        return tuning["score"]

    profit_per_bet = model_summary.get("profit_per_bet")
    if profit_per_bet is not None:
        return profit_per_bet

    hits = model_summary.get("hits_avg")
    return hits if hits is not None else float("-inf")


def suggest_boosting_params(trial, prefix):
    """
    One shared search space for every boosting model, with each key prefixed
    (see BOOSTING_PARAM_SUFFIXES in src/BoostingBase.py) so the six models'
    tuned values land under their own bestParams_<game>.json keys instead of
    clobbering each other - the same reasoning as
    HyperoptDeepLearning.MODEL_PARAM_PREFIX.

    Shared deliberately: the point of running three libraries over two
    formulations is to compare them, which only means anything if each was
    given the same search space rather than one being handed a luckier range.

    Includes the regularisation knobs (subsample / colsample /
    min_child_weight / reg_lambda) that were previously left at library
    defaults - a boosted ensemble on a few hundred draws overfits trivially,
    so those are the most consequential part of the space.
    """
    return {
        f"{prefix}Estimators": trial.suggest_int(f'{prefix}Estimators', 10, 300, step=10),
        f"{prefix}LearningRate": trial.suggest_float(f'{prefix}LearningRate', 0.01, 1.0, log=True),
        # CatBoost grows symmetric (oblivious) trees - every tree is full, so
        # cost scales with 2^depth. Measured on this box across all CatBoost
        # trials: median minutes per trial by depth 1-6: 1-4, 7: 9, 8: 24,
        # 9: 61, 10: 64 (single trials up to 12 hours), while the other two
        # libraries stay at minutes for the whole 1-10 range. The deep trials
        # won studies no more often than chance on a 31-day hits objective.
        f"{prefix}Maxdepth": trial.suggest_int(f'{prefix}Maxdepth', 1, 7 if prefix.startswith("catBoost") else 10),
        f"{prefix}PreviousDraws": trial.suggest_int(f'{prefix}PreviousDraws', 1, 50, step=1),
        f"{prefix}TopK": trial.suggest_int(f'{prefix}TopK', 1, 30),
        f"{prefix}ForceNested": trial.suggest_categorical(f'{prefix}ForceNested', [True, False]),
        f"{prefix}Subsample": trial.suggest_float(f'{prefix}Subsample', 0.5, 1.0),
        f"{prefix}ColsampleByTree": trial.suggest_float(f'{prefix}ColsampleByTree', 0.5, 1.0),
        f"{prefix}MinChildWeight": trial.suggest_float(f'{prefix}MinChildWeight', 1.0, 10.0),
        f"{prefix}RegLambda": trial.suggest_float(f'{prefix}RegLambda', 0.1, 10.0, log=True),
        f"{prefix}SubsetMode": trial.suggest_categorical(f'{prefix}SubsetMode', ["top", "softmax"]),
        f"{prefix}SubsetTemperature": trial.suggest_float(f'{prefix}SubsetTemperature', 0.05, 2.0),
    }


# Wall-clock budget per tuning trial and the CatBoost border count, set from
# the CLI in __main__ (module globals so the shared objective can read them).
# A trial over budget is recorded as PRUNED - see make_boosting_objective.
TRIAL_TIMEOUT_SECONDS = 1200
CATBOOST_BORDER_COUNT = 254
# Refit cadence (days per fit) for the walk-forward evaluation and the pruning
# percentile (0 disables pruning) - set from the CLI in __main__.
REFIT_EVERY = 7
REFIT_BLOCKS = 5  # the block count the budget, threads and parallelism were calibrated for
# Optuna's PercentilePruner(p) KEEPS the top p percent: on a maximising study it
# compares a trial's best partial score with the (100 - p)th percentile of the
# completed trials at that step and prunes below it (optuna 4.3.0,
# pruners/_percentile.py). 75 keeps the top three quarters - it stops the
# bottom quartile, which is what this tuner always meant. Until 26 Oct 2026 the
# value was 25: it kept only the top quarter, so of the 24 Oct run's 540
# evaluated trials (36 studies x 15; the cost gate's 14 skips not counted) 224
# were stopped by the pruner against 314 completed (7 of the 36 studies
# finished 3 or fewer), and the gate chose among far fewer finished trials than
# --trials promised. Replayed on that run's own intermediate values, 75 prunes
# 59 of those 224 at the step they were stopped.
PRUNE_PERCENTILE = 75.0
# Pruning only after half the window has been scored and only once this many
# trials have COMPLETED, so a good configuration with an unlucky first week is
# never judged against too little evidence.
PRUNE_MIN_COMPLETED_TRIALS = 5
# Upper bound on threads handed to one CatBoost fit (scaling flattens beyond a
# handful of threads on ~2000-row problems); workers x threads never exceeds
# the machine.
CATBOOST_MAX_THREADS = 8
# Trial-level parallelism (src.HyperoptRunner.optimize_study): how many trials
# of one study run at the same time, each in its own process with its own
# Backtester worker pool. 0 = auto: the cores the per-trial workers leave idle
# (cores // workers, i.e. 3 on a 16-core box with the default 5 refit blocks);
# an explicit N is an upper bound on that. CatBoost strategies always run one
# trial at a time - they use the idle cores as fit threads instead (measured
# to scale, see make_boosting_objective), and their fits are the memory-hungry
# ones.
PARALLEL_TRIALS = 0
# Memory gate for concurrent launches (HyperoptRunner.optimize_study): a
# further trial starts only if the machine keeps at least this much available
# after it. Set from the CLI in __main__.
MEMORY_RESERVE_GB = 2.0
# Stamped on every trial (user_attrs): the cost gate in make_boosting_objective
# only trusts timeouts recorded under the same tag - same machine, window,
# cadence and budget - so a faster box or a larger --trial-timeout starts from
# a clean slate. Set in __main__.
BUDGET_TAG = ""
# Champion/challenger gate (src/TuningGate.py), set from the CLI in __main__:
# this run's best trial replaces the served parameters only if it beats them
# and the untuned defaults, re-scored on the same window, by GATE_MARGIN.
GATE_ENABLED = True
GATE_MARGIN = 0.0
# The challenger must also win by GATE_SE_MARGIN standard errors of its own score (src/TuningGate.challenge
# se_margin, 13 Oct 2026): outside keno (whose scores moved to the fair-ticket scale on 7 Oct) the boosting rows replaced
# on 3 Oct lost 0.07 on average when re-scored a week later -
# their fits move with every new draw through the refit blocks - and 11 of the 20 replacements outside keno on
# 10 Oct had won by less than that. A win inside one standard error is not a win.
GATE_SE_MARGIN = 1.0


def fit_cost(prefix, params):
    """
    Monotone proxy for how long one fit of this configuration takes, only ever
    compared within ONE study (same game, formulation and library). Histogram
    boosting pays roughly rows x features per tree, so the drivers are
    estimators x window (features are window x draw size). Depth is a minor
    factor for XGBoost/LightGBM (keno XGBoost, measured: depth-1 trials at
    5200 timed out, depth-10 trials at 880 finished) but the dominant one for
    CatBoost's symmetric trees (2^depth leaves, see suggest_boosting_params).
    """
    estimators = params[f"{prefix}Estimators"]
    window = params[f"{prefix}PreviousDraws"]
    depth = params[f"{prefix}Maxdepth"]
    if prefix.startswith("catBoost"):
        return float(estimators * window * (2 ** depth))
    return float(estimators * window * (1 + 0.1 * depth))


def known_timeout_cost_floor(study, tag):
    """
    Cheapest configuration of this study that actually hit the trial budget
    under the same budget tag, or None. Only real timeouts count - trials the
    gate itself skipped are predictions, not evidence.
    """
    floor = None
    for t in study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.PRUNED,)):
        attrs = t.user_attrs
        if attrs.get("timeout") and attrs.get("budget_tag") == tag and "fit_cost" in attrs:
            floor = attrs["fit_cost"] if floor is None else min(floor, attrs["fit_cost"])
    return floor


def plan_workers(days_to_rebuild):
    """(cores, refit blocks, workers per trial): one worker per block, capped by cores."""
    blocks = max(1, -(-days_to_rebuild // max(1, REFIT_EVERY)))
    cores = max(1, cpu_count() - 1)
    return cores, blocks, max(1, min(cores, blocks))


def parallel_trials_for(prefix, days_to_rebuild):
    """Concurrent trials for one strategy - see PARALLEL_TRIALS."""
    if prefix.startswith("catBoost"):
        return 1
    cores, _, workers = plan_workers(days_to_rebuild)
    auto = max(1, cores // workers)
    return auto if PARALLEL_TRIALS <= 0 else max(1, min(PARALLEL_TRIALS, auto))


def make_boosting_objective(model_class, prefix, backtest_name):
    """
    Builds the Optuna objective for one boosting model. All six differ only in
    which class gets instantiated and which key prefix its params are stored
    under, so they share one objective body - no per-model copies to keep in
    sync.
    """
    def objective(trial, dataset_name, dataPath, game_cfg, days_to_rebuild, years_back):
        params = suggest_boosting_params(trial, prefix)
        model = model_class()
        apply_boosting_params(model, params, prefix)
        model.setDataPath(dataPath)

        # Cost gate. The first ~10 trials of a study are random (TPE start-up)
        # and on the big games about half the search space cannot finish one
        # refit block inside the budget (keno LightGBM: 6 of the first 7
        # trials timed out, 20 min each, every one with a larger estimators x
        # window than the one that finished). A configuration at least as
        # expensive as one that already hit the budget on this machine is
        # recorded as pruned immediately instead of burning the budget again;
        # optimize_study doesn't count it toward --trials, so the study still
        # evaluates the requested number of real configurations.
        cost = fit_cost(prefix, params)
        trial.set_user_attr("fit_cost", cost)
        trial.set_user_attr("budget_tag", BUDGET_TAG)
        # A FixedTrial (a TuningGate reference: the served parameters being
        # re-scored) has no study and gets no cost gate - it is what Predictor
        # serves and refits every day, so it is evaluated once regardless.
        study = getattr(trial, "study", None)
        floor = known_timeout_cost_floor(study, BUDGET_TAG) if study is not None else None
        if floor is not None and cost >= floor:
            reason = (f"fit cost {cost:.0f} >= {floor:.0f} of a trial that hit the "
                      f"{TRIAL_TIMEOUT_SECONDS}s budget")
            trial.set_user_attr("skipped", reason)
            mark_trial_skipped()
            print(f"Trial {trial.number} skipped (predicted timeout): {reason}")
            raise optuna.TrialPruned()

        # Positional games (Pick3: digit order decides straight/box/pair
        # payouts; Joker+: leading/trailing runs of six digits) keep their
        # digits in drawn order instead of being sorted/deduplicated - see
        # Helpers.is_positional_game.
        model.setSortedPrediction(not helpers.is_positional_game(dataset_name))

        # Refit cadence (BoostingBase.setRefitEvery): one fit per block of
        # REFIT_EVERY consecutive days instead of one per day; a block's days
        # share a fit so they run on one worker (the Backtester's chunksize),
        # one worker per block. Library threads stay at ONE: giving XGBoost
        # the spare cores instead was measured to make a 3-trial study 5x
        # SLOWER (2.5 -> 12.5 min) - its OpenMP pool spins up to all cores
        # per worker and thrashes the box on these tiny fits, the same
        # pathology as the serve-path fix in Predictor.py. The cadence's
        # saving is the fewer fits, not per-fit parallelism.
        model.setRefitEvery(REFIT_EVERY)
        cores, blocks, num_workers = plan_workers(days_to_rebuild)
        # CatBoost genuinely scales with threads on this data (one fit: 4
        # threads = 3.1x faster) and is the slow library, so with fewer
        # workers than cores it gets the spare ones (CATBOOST_THREADS cap);
        # XGBoost/LightGBM get 1 - see the measured slowdown above.
        if prefix.startswith("catBoost"):
            model.setNumThreads(max(1, min(CATBOOST_MAX_THREADS, cores // num_workers)))
        else:
            model.setNumThreads(1)
        # Never persist during tuning: many workers would race on the same
        # path, and a tuning-trial fit isn't worth keeping anyway.
        model.setSaveModels(False)
        if prefix.startswith("catBoost"):
            # Not a tuned knob - a run-level speed setting (see
            # BOOSTING_PARAM_SUFFIXES "BorderCount"), also written into
            # bestParams below so Predictor serves the same value.
            model.setBorderCount(CATBOOST_BORDER_COUNT)

        subsets = []
        if "keno" in dataset_name:
            subsets = served_keno_subsets(backtest_name)
            if subsets is None:
                return float("-inf")

        started = time.time()
        try:
            summary = run_backtest(
                backtest_name, model, dataset_name, dataPath, game_cfg, subsets, days_to_rebuild, years_back,
                max_seconds=TRIAL_TIMEOUT_SECONDS, refit_every=REFIT_EVERY, num_workers=num_workers,
                trial=trial if PRUNE_PERCENTILE > 0 else None)
        except BacktestTimeout as e:
            # One pathological combination must not cost the study hours -
            # Optuna records the trial as PRUNED and moves on. The timeout is
            # stamped on the trial so the cost gate above skips anything at
            # least as expensive from now on.
            trial.set_user_attr("timeout", True)
            trial.set_user_attr("seconds", round(time.time() - started, 1))
            print(f"Trial {trial.number} pruned: {e}")
            raise optuna.TrialPruned()
        trial.set_user_attr("seconds", round(time.time() - started, 1))
        # The raw profit per bet and the lucky strikes travel with the trial,
        # so a look at the study shows what a value was made of.
        tuning = summary.get("tuning") if summary else None
        trial.set_user_attr("tuning", attrs_for_trial(tuning))
        print(f"Trial {trial.number}: {describe(tuning)}{describe_variety(tuning)}")
        return score_from_summary(summary)

    objective.prefix = prefix  # optimize_study sizes the parallelism per library
    objective.backtest_name = backtest_name  # the row's name in the Backtester (Keno subsets, logs)
    return objective


# Maps a -s/--strategies CLI name to its objective + the "use<X>" flag
# Predictor.py reads from bestParams_<game>.json to decide whether to run that
# model live - same structure as HyperoptStatistics.STRATEGIES.
#
# Three libraries x two formulations (per-position multiclass vs multi-label
# set membership), each tracked as its own row in Predictor.py. Prefixes match
# Predictor.BOOSTING_MODELS exactly; "xgBoost"/"useBoost" are kept as-is
# because they already exist in every bestParams_<game>.json.
#
# An optional "games" tuple restricts a strategy to the games it applies to
# (same convention as HyperoptStatistics.STRATEGIES); omitted means every game.
# The multi-label models exclude the positional games (Pick3, Joker+ -
# Helpers.is_positional_game) - they model set membership, which can't
# represent digit order or repeated digits. The old name stays as an alias.
NON_POSITIONAL_GAMES = tuple(g for g in GAME_CONFIG if not helpers.is_positional_game(g))
NON_PICK3_GAMES = NON_POSITIONAL_GAMES

STRATEGIES = {
    "XGBoost": {
        "objective": make_boosting_objective(XGBoostPredictor, "xgBoost", "xgboost"),
        "use_key": "useBoost"},
    "XGBoostMultiLabel": {
        "objective": make_boosting_objective(XGBoostMultiLabelPredictor, "xgBoostMl", "xgboost_ml"),
        "use_key": "useXgBoostMultiLabel", "games": NON_POSITIONAL_GAMES},
    "LightGBM": {
        "objective": make_boosting_objective(LightGBMPredictor, "lightGbm", "lightgbm"),
        "use_key": "useLightGbm"},
    "LightGBMMultiLabel": {
        "objective": make_boosting_objective(LightGBMMultiLabelPredictor, "lightGbmMl", "lightgbm_ml"),
        "use_key": "useLightGbmMultiLabel", "games": NON_POSITIONAL_GAMES},
    "CatBoost": {
        "objective": make_boosting_objective(CatBoostPredictor, "catBoost", "catboost"),
        "use_key": "useCatBoost"},
    "CatBoostMultiLabel": {
        "objective": make_boosting_objective(CatBoostMultiLabelPredictor, "catBoostMl", "catboost_ml"),
        "use_key": "useCatBoostMultiLabel", "games": NON_POSITIONAL_GAMES},
}

def search_spaces():
    """
    {strategy: {game: [knob]}}: the one shared search space under each model's prefix, on every game the model is
    tuned on (src/SearchRanges.probe over suggest_boosting_params - nothing is read or fitted).
    """
    return {name: {game: sranges.probe(lambda trial: suggest_boosting_params(trial, strategy["objective"].prefix))
                   for game in GAME_CONFIG if not strategy.get("games") or game in strategy["games"]}
            for name, strategy in STRATEGIES.items()}


# Maps a STRATEGIES key to the exact "name" Predictor.py gives that model's
# prediction entry, so the backtest score saved here is looked up directly by
# Helpers.count_number_frequencies_from_new_prediction when weighting
# WeightedEnsemble Model's vote.
STRATEGY_DISPLAY_NAMES = {
    "XGBoost": "XGBoost Model",
    "XGBoostMultiLabel": "XGBoostMultiLabel Model",
    "LightGBM": "LightGBM Model",
    "LightGBMMultiLabel": "LightGBMMultiLabel Model",
    "CatBoost": "CatBoost Model",
    "CatBoostMultiLabel": "CatBoostMultiLabel Model",
}


class CheckpointPruner(optuna.pruners.BasePruner):
    """
    Bottom-quartile pruning judged only at fixed checkpoints and only against
    this run's own completed trials (30 Oct 2026). Optuna's PercentilePruner
    compares a trial's BEST partial score so far with the trials of the whole
    study: a trial whose first scored days were lucky kept that peak after it
    faded, and the study is reused every weekend (load_if_exists), so last
    weeks' trials - fitted on another window - set the bar. Here a trial is
    judged by its partial score AT the checkpoint (half and three quarters of
    the scored days), against the completed trials numbered from `first_trial`
    (this run's first) at the same step, and pruned when below the
    (100 - percentile)th percentile of them; nothing is judged before
    `min_completed` of them exist.
    """

    def __init__(self, percentile, min_completed, checkpoints, first_trial=0):
        self.percentile = float(percentile)
        self.min_completed = int(min_completed)
        self.checkpoints = sorted({int(c) for c in checkpoints if int(c) >= 1})
        self.first_trial = int(first_trial)

    def prune(self, study, trial):
        step = trial.last_step
        if step is None or step not in self.checkpoints:
            return False
        value = trial.intermediate_values.get(step)
        if value is None or not math.isfinite(value):
            return False
        peers = [t.intermediate_values[step] for t in study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))
                 if t.number >= self.first_trial and step in t.intermediate_values
                 and math.isfinite(t.intermediate_values[step])]
        if len(peers) < self.min_completed:
            return False
        return value < float(np.percentile(peers, 100.0 - self.percentile))


def boost_pruner(scored_days, first_trial=0):
    """
    Conservative by construction - bottom quartile only (PRUNE_PERCENTILE 75
    keeps the top 75%), judged at half and three quarters of the window only,
    once PRUNE_MIN_COMPLETED_TRIALS of THIS run's trials (numbered from
    first_trial) completed (CheckpointPruner). `scored_days` is the window the
    steps count: its days outside the lockbox (run_backtest's
    progress_callback), so "half the window" is half of what is scored.
    Built per process (trial processes included), never persisted.
    """
    if PRUNE_PERCENTILE <= 0:
        return optuna.pruners.NopPruner()
    return CheckpointPruner(PRUNE_PERCENTILE, PRUNE_MIN_COMPLETED_TRIALS,
                            (max(1, scored_days // 2), max(1, (3 * scored_days) // 4)), first_trial=first_trial)


def _self_check():
    """
    The pruner's direction and the lockbox wiring, without a fit or a database (in-memory studies, a stub Backtester
    and DataLoader):  python3 -c 'import HyperoptBoost; HyperoptBoost._self_check()'
    """
    import warnings
    from datetime import timedelta
    from src.Lockbox import parse

    verbosity = optuna.logging.get_verbosity()
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    module = globals()
    saved = {key: module[key] for key in ("Backtester", "DataLoader", "LOCKBOX", "PRUNE_PERCENTILE")}
    try:
        # 1. the checkpoint pruner (30 Oct 2026) keeps the top p%: eight completed trials of this run at 0.1..0.8 on the
        #    checkpoint, a partial score of 0.2 is the bottom quartile (pruned), 0.3 and 0.5 are not; it judges the
        #    trial's value AT the checkpoint (a lucky early peak does not save it), never between checkpoints, and
        #    only against this run's trials (older weeks' trials numbered below first_trial do not count)
        def pruned_at(percentile, partial, history=None, step=5, first=0, old=None):
            module["PRUNE_PERCENTILE"] = percentile
            study = optuna.create_study(direction="maximize", pruner=boost_pruner(10, first))
            for value in (old or []):
                study.add_trial(optuna.trial.create_trial(value=value, intermediate_values={5: value, 7: value}))
            for k in range(8):
                v = 0.1 * (k + 1)
                study.add_trial(optuna.trial.create_trial(value=v, intermediate_values={5: v, 6: v, 7: v}))
            trial = study.ask()
            for s_, v in (history or []):
                trial.report(v, step=s_)
            trial.report(partial, step=step)
            return trial.should_prune()
        assert saved["PRUNE_PERCENTILE"] == 75.0, saved["PRUNE_PERCENTILE"]
        assert pruned_at(75.0, 0.2) and not pruned_at(75.0, 0.3) and not pruned_at(75.0, 0.5)
        assert pruned_at(25.0, 0.5) and not pruned_at(25.0, 0.7), "the percentile is the share KEPT on a maximising study"
        assert pruned_at(75.0, 0.2, history=[(1, 0.9), (2, 0.9)]), "a lucky early peak does not save a trial at the checkpoint"
        assert not pruned_at(75.0, 0.05, step=6), "no judgement between checkpoints (10 scored days: steps 5 and 7)"
        assert pruned_at(75.0, 0.2, step=7), "the second checkpoint at three quarters"
        assert pruned_at(75.0, 0.3, first=0, old=[2.0] * 8) and not pruned_at(75.0, 0.3, first=8, old=[2.0] * 8), \
            "older weeks' trials (numbered below first_trial) are no peers: counted, their 2.0s would prune 0.3"
        assert boost_pruner(68).checkpoints == [34, 51], "the checkpoints are half and three quarters of the scored days"
        module["PRUNE_PERCENTILE"] = saved["PRUNE_PERCENTILE"]

        # 2. the lockbox: 100 dated draws, a 90-day window with 22 lockbox days (rows 20..41), each a perfect day
        dates = [datetime(2026, 1, 1) + timedelta(days=i) for i in range(100)]
        box = parse({"from": "2026-01-21", "to": "2026-02-11"})
        locked = {i for i, when in enumerate(dates) if box["from"] <= when.date() <= box["to"]}

        class StubLoader:
            def setDataPath(self, path): pass
            def setGameRange(self, low, high): pass
            def setDrawSize(self, size): pass
            def load_numbers(self, **kwargs):
                self.dates = list(dates)
                return [[1, 2, 3, 4, 5]] * len(dates), None, None

        class StubBacktester:
            def __init__(self, loader):
                self.loader = loader
            def add_model(self, name, model):
                self.name = name
            def backtest(self, start_index=0, end_index=None, progress_callback=None, **kwargs):
                self.loader.load_numbers()
                rows = []
                for i in range(start_index, end_index):
                    rows.append({"index": i, "actual": [1, 2, 3, 4, 5], f"{self.name}_hits": 5 if i in locked else 1})
                    if progress_callback is not None:
                        progress_callback(len(rows), rows)
                return rows
            def summarize(self, results):
                return {"models": {self.name: {"days": len(results)}}}

        class StepTrial:
            """Records what the pruner would be told; never prunes."""
            def __init__(self):
                self.steps = []
            def report(self, value, step):
                self.steps.append(step)
            def should_prune(self):
                return False

        module["Backtester"], module["DataLoader"] = StubBacktester, StubLoader
        cfg = GAME_CONFIG["euromillions"]
        module["LOCKBOX"] = None
        steps = StepTrial()
        whole = run_backtest("xgboost", None, "euromillions", "/nonexistent", cfg, [], 90, None, trial=steps)["tuning"]
        assert whole["days"] == 90 and whole["hits_mean"] > 1.0 and steps.steps == list(range(1, 91)), (whole, steps.steps[:5])
        module["LOCKBOX"] = box
        assert lockbox_days("/nonexistent", cfg, 90) == (22, 68)
        steps = StepTrial()
        tuning = run_backtest("xgboost", None, "euromillions", "/nonexistent", cfg, [], 90, None, trial=steps)["tuning"]
        assert tuning["days"] == 68 and tuning["hits_mean"] == 1.0 and tuning["score_se"] == 0.0, tuning
        # the pruner hears one step per scored day, numbered by scored days - a lockbox day reports nothing
        assert steps.steps == list(range(1, 69)), steps.steps
        # a gate reference (FixedTrial: no study, so no cost gate, and a pruner that never prunes) scores the same days
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fixed = optuna.trial.FixedTrial({f"xgBoost{suffix}": default for suffix, _, default in BOOSTING_PARAM_SUFFIXES})
            assert STRATEGIES["XGBoost"]["objective"](fixed, "euromillions", "/nonexistent", cfg, 90, None) == tuning["score"]
            assert fixed.user_attrs["tuning"]["days"] == 68
    finally:
        for key, value in saved.items():
            module[key] = value
        optuna.logging.set_verbosity(verbosity)
    _self_check_page()
    print("HyperoptBoost self-check OK: the pruner stops the bottom quartile (75 keeps the top 75%; 25 kept only the top "
          "quarter) at half and three quarters of the scored days, on the value there, against this run's trials only; the lockbox days are backtested but never scored - not by a trial, not by the pruner's steps, not "
          "by a gate reference; a candidate stuck on one ticket is flagged input-blind and the gate passes it over; the "
          "result file goes running -> progress per trial -> current (trial, then the gate's references) -> done with "
          "the decision's writes and challengerParams (with the row's use flag), or failed")


def _self_check_page():
    """
    The Hyperopts page's wiring (12 Nov 2026) on a stub Backtester and DataLoader, a throwaway sqlite study and a temp
    result file - the sequence __main__ runs per strategy, without its argparse entry point: the variety rule (a stuck
    candidate is input_blind and passed over by the gate), progress after every trial, "current" from the trial
    processes (through the pruner's callback and without pruning) and from the gate's reference children, the done
    entry with writes_between and challengerParams, and nothing at all without a result file.
    """
    import tempfile
    import warnings

    stuck = [False]

    class StubLoader:
        def setDataPath(self, path): pass
        def setGameRange(self, low, high): pass
        def setDrawSize(self, size): pass
        def load_numbers(self, **kwargs):
            self.dates = []
            return [[1, 2, 3, 4, 5]] * 40, None, None

    class StubBacktester:
        def __init__(self, loader):
            self.loader = loader
        def add_model(self, name, model):
            self.name = name
        def backtest(self, start_index=0, end_index=None, progress_callback=None, **kwargs):
            self.loader.load_numbers()
            rows = []
            for i in range(start_index, end_index):
                rows.append({"index": i, "actual": [1, 2, 3, 4, 5], f"{self.name}_hits": 1 + i % 2,
                             f"{self.name}_prediction": [1, 2, 3, 4, 5] if stuck[0] else [i % 40 + 1, 46, 47, 48, 49]})
                if progress_callback is not None:
                    progress_callback(len(rows), rows)
            return rows
        def summarize(self, results):
            return {"models": {self.name: {"days": len(results)}}}

    module = globals()
    keys = ("Backtester", "DataLoader", "LOCKBOX", "RESULT_FILE", "RESULT_KEY", "CURRENT_ROLE", "CURRENT_TRIAL",
            "VARIETY_LINE")
    saved = {key: module[key] for key in keys}
    module["Backtester"], module["DataLoader"], module["LOCKBOX"] = StubBacktester, StubLoader, None
    module["VARIETY_LINE"] = 0.95
    verbosity = optuna.logging.get_verbosity()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    cfg = GAME_CONFIG["euromillions"]
    use_key = STRATEGIES["XGBoost"]["use_key"]
    try:
        def objective(trial):
            knob = trial.suggest_float("xgBoostLearningRate", 0.01, 1.0)
            stuck[0] = knob > 0.9
            summary = run_backtest("xgboost", None, "euromillions", "/nonexistent", cfg, [], 30, None, trial=trial)
            trial.set_user_attr("tuning", attrs_for_trial(summary["tuning"]))
            return score_from_summary(summary)

        with tempfile.TemporaryDirectory() as scratch:
            assert report_current(1, 30) is None and not os.listdir(scratch), "no result file: nothing written"
            result = os.path.join(scratch, "run.json")
            storage = f"sqlite:///{os.path.join(scratch, 'db.sqlite3')}"
            name = "euromillions_XGBoost"
            module["RESULT_FILE"], module["RESULT_KEY"] = result, name
            module["CURRENT_ROLE"], module["CURRENT_TRIAL"] = "trial", None
            served = {"xgBoostLearningRate": 0.5, use_key: False}
            before = copy.deepcopy(served)
            tres.write_result(result, name, tuner="boost", game="euromillions", row="XGBoost Model", status="running",
                              wanted=2, days=30, gate=True, varietyLine=0.95, startedAt=tres.now_iso())
            study = open_study(name, storage, quiet=True)
            known = {t.number for t in study.get_trials(deepcopy=False)}
            study.enqueue_trial({"xgBoostLearningRate": 0.95})   # stuck: input-blind
            study.enqueue_trial({"xgBoostLearningRate": 0.2})
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                optimize_study(name, storage, trial_objective(objective), 2, parallel=1, ramp_seconds=0,
                               on_trial_done=lambda: tres.write_result(
                                   result, name, progress=study_progress(name, storage, known)))
            entry = json.load(open(result))["studies"][name]
            assert entry["progress"]["done"] == 2 and entry["progress"]["states"] == {"COMPLETE": 2}, entry["progress"]
            assert entry["current"]["role"] == "trial" and entry["current"]["trial"] == 1 \
                and entry["current"]["day"] == entry["current"]["days"] == 30, entry["current"]
            study = open_study(name, storage, quiet=True)
            assert study.trials[0].user_attrs["tuning"]["input_blind"] is True
            assert study.trials[1].user_attrs["tuning"]["input_blind"] is False

            tres.write_result(result, name, status="gate", current=None)
            seen = []
            evaluate = gate_evaluate(objective, 60, name, 30)

            def watched(params, role):
                out = evaluate(params, role)
                seen.append(json.load(open(result))["studies"][name]["current"]["role"])
                return out

            outcome = challenge(study, known, objective, served, make_defaults({"xgBoostLearningRate": 0.3}, served),
                                60, name, variety=True, variety_rule=tres.variety_rule(0.95, "draws"), evaluate=watched)
            assert seen == ["incumbent", "default"] and module["CURRENT_ROLE"] == "trial", seen
            assert outcome["record"]["variety"]["blind_trials"] == [0] and outcome["trial"] == 1, outcome["record"]
            served.setdefault("tuningGate", {})["XGBoost Model"] = outcome["record"]
            if outcome["params"] is not None:
                served.update(outcome["params"])
            served[use_key] = True
            writes = tres.writes_between(before, served, rows=["XGBoost Model"])
            assert writes["params"].get(use_key) is True and "XGBoost Model" in writes["rows"], writes
            challenger = None
            if outcome["decision"] != "replaced":
                challenger = {**trial_params(study, outcome["trial"]), use_key: True}
                assert challenger == {"xgBoostLearningRate": 0.2, use_key: True}, challenger
            tres.write_result(result, name, status="done", current=None, decision=outcome["decision"],
                              reason=outcome["reason"], record=outcome["record"], challengerParams=challenger,
                              finishedAt=tres.now_iso(), **writes)
            entry = json.load(open(result))["studies"][name]
            assert entry["status"] == "done" and entry["current"] is None and entry["rows"]["XGBoost Model"]["variety"]

            # without pruning (--prune-percentile 0: no trial handed down) "current" still comes from the backtest
            module["CURRENT_ROLE"], module["CURRENT_TRIAL"] = "trial", 7
            run_backtest("xgboost", None, "euromillions", "/nonexistent", cfg, [], 30, None, trial=None)
            current = json.load(open(result))["studies"][name]["current"]
            assert current["trial"] == 7 and current["day"] == 30, current
    finally:
        for key, value in saved.items():
            module[key] = value
        stuck[0] = False
        optuna.logging.set_verbosity(verbosity)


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

        parser.add_argument(
            '-d', '--days', type=int, default=90,
            help='Backtest window in draws, for every trial and for the gate\'s references. Was 31 '
                 'until September 2026, when the objective turned out to be decided by whether one '
                 'jackpot fell inside the window (README "Hyperopt & backtesting").')
        parser.add_argument(
            '--gate-margin', type=float, default=0.0,
            help='How much this run\'s best trial must beat the served parameters AND the untuned '
                 'defaults by - both re-scored on the same window - before it replaces them '
                 '(src/TuningGate.py). 0 = any improvement beyond --gate-se-margin standard errors (the larger of the two margins '
                 'applies; both 0 = any improvement).')
        parser.add_argument(
            '--gate-se-margin', type=float, default=GATE_SE_MARGIN,
            help='The challenger must also win by this many standard errors of its own score (its trial\'s '
                 'score_se); the larger of the two margins applies. Default 1 (13 Oct 2026); 0 = off.')
        parser.add_argument(
            '--no-gate', action='store_true',
            help='Write this run\'s best trial without comparing it to what is served. Never the '
                 'study\'s all-time best any more: that is how one lucky window locked itself in.')
        parser.add_argument(
            '-t', '--trials', type=int, default=15,
            help='Evaluated trials per study and run (studies persist in db.sqlite3, so runs add up). '
                 'Trials the cost gate skips as a predicted timeout are not counted.')
        parser.add_argument(
            '--trial-timeout', type=int, default=1200,
            help='Wall-clock budget in seconds per tuning trial; a trial over budget is '
                 'pruned (recorded, not scored), and every later configuration at least as '
                 'expensive (fit_cost: estimators x window, x 2^depth for CatBoost) is skipped '
                 'immediately as a predicted timeout - but only against timeouts recorded on this '
                 'machine with the same window, cadence and budget. Default 20 minutes - the '
                 'study medians are minutes, the outliers were hours.')
        parser.add_argument(
            '--refit-every', type=int, default=None,
            help='Refit cadence for the walk-forward evaluation: one boosted fit per block of N '
                 'consecutive days (block-aligned, never leaky - see BoostingBase.setRefitEvery). '
                 'Default: the window over five blocks (7 at -d 31, 18 at the -d 90 default), so a '
                 'trial keeps the shape the 20-minute budget, the CatBoost thread count and the trial '
                 'parallelism were calibrated for at any window of 29 days or more (the cadence never '
                 'drops below 7, so a shorter window has fewer blocks). 1 = refit every day '
                 '(production behavior, slowest); 7 measured ~7x faster than 1 on the CatBoost '
                 'strategies (eurodreams CatBoostMultiLabel, 2 trials x 21 days: 7.5 min -> 66 s); '
                 'equal to --days = one fit per trial. Same cadence for every trial and for the '
                 'gate\'s references, so the ranking is unaffected.')
        parser.add_argument(
            '--prune-percentile', type=float, default=PRUNE_PERCENTILE,
            help='Pruning percentile: the share of trials KEPT. At half and at three quarters of the scored '
                 'window a trial whose partial score at that day is below the top N%% of this run\'s completed '
                 'trials\' scores at that day is stopped (needs 5 of them first; CheckpointPruner, 30 Oct 2026). '
                 'Default 75 = the bottom quartile is stopped (until 26 Oct 2026 the default was 25, which stopped '
                 'all but the top quarter). 0 disables pruning.')
        parser.add_argument(
            '--catboost-border-count', type=int, default=254,
            help='CatBoost border_count (split candidates per feature), CatBoost\'s own default '
                 '254. Experimentation knob only - measured no speed or ranking difference on '
                 'this data (multi-hot features have a single split candidate anyway). Written '
                 'to bestParams_<game>.json as catBoost*BorderCount so Predictor serves the '
                 'same value.')
        parser.add_argument(
            '--parallel-trials', type=int, default=0,
            help='Upper bound on trials of one study evaluated at the same time, each in its own '
                 'process with its own worker pool. 0 (default) = auto: the cores the per-trial '
                 'workers leave idle (cores // workers; 3 on this box), so XGBoost/LightGBM studies '
                 'that ran on 5 of 15 cores fill the machine. CatBoost strategies always run one '
                 'trial at a time and use the idle cores as fit threads instead. 1 = off. A second '
                 'trial only starts while the memory gate allows (see --memory-reserve-gb).')
        parser.add_argument(
            '--memory-reserve-gb', type=float, default=2.0,
            help='Memory that must stay available after launching one more concurrent trial (its '
                 'footprint is measured on the running trials); below 1 GB available the youngest '
                 'concurrent trial is stopped and recorded as pruned instead of risking the OOM killer.')
        parser.add_argument(
            '-s', '--strategies',
            type=str,
            default=",".join(STRATEGIES.keys()),
            help='Comma-separated list of strategies, e.g. "XGBoost"'
        )
        parser.add_argument(
            '-g', '--games',
            type=str,
            default=",".join(GAME_CONFIG.keys()),
            help='Comma-separated list of games, e.g. "keno,pick3,jokerplus"'
        )
        # The Hyperopts page (12 Nov 2026). -s is --strategies here, so the save flag is --save only.
        parser.add_argument(
            '--save', type=helpers.str2bool, default=True,
            help='Commit and push bestParams at the end (helpers.git_push). The Hyperopts page runs this tuner with '
                 '--save false --result-file ... on a worker copy and writes on the main server only on Apply.')
        parser.add_argument(
            '--result-file', type=str, default=None,
            help='Also write each study\'s progress, what is being scored now and the gate\'s verdict - with what it '
                 'writes and what "Apply this run\'s best" would write - to this JSON file (src/TuningResult.py). '
                 'Without it nothing of this is written (the weekly chain).')
        parser.add_argument(
            '--variety-line', type=float, default=None,
            help='The variety rule\'s line (12 Nov 2026): a candidate giving the same ticket on this share of '
                 'its scored backtest draws or more is input-blind - neither written nor served back. 0.5-1.0 (or '
                 '50-100); default the setting in config/tuning.json, else %g.' % tres.DEFAULT_VARIETY_LINE)

        parser.add_argument(
            '--ranges', type=str, default='',
            help='Other search ranges for this run (1 Dec 2026, src/SearchRanges.py): key,minimum,maximum for every '
                 'key, e.g. "xgBoostEstimators,50,150,xgBoostMaxdepth,2,5". The kind, step and log scale stay the tuner\'s own; '
                 'the gate still scores what is served and the defaults as they are.')
        parser.add_argument(
            '--choices', type=str, default='',
            help='List knobs held to some of their values for this run (6 Dec 2026, src/SearchRanges.py): key,how many,'
                 'values for every key, e.g. lstm_units,2,16,32. With --study-tag, like --ranges.')
        parser.add_argument(
            '--study-tag', type=str, default='',
            help='Run the studies as <game>_<strategy>-<tag> (letters and digits): a study of its own, so the trials '
                 'of another search box do not steer this one. The Hyperopts page passes one with changed ranges.')

        args = parser.parse_args()

        print_intro()

        current_year = datetime.now().year
        print("Current Year:", current_year)

        daysToRebuild = int(args.days)
        n_trials = int(args.trials)
        TRIAL_TIMEOUT_SECONDS = int(args.trial_timeout)
        CATBOOST_BORDER_COUNT = int(args.catboost_border_count)
        REFIT_EVERY = max(1, int(args.refit_every)) if args.refit_every is not None \
            else max(7, -(-daysToRebuild // REFIT_BLOCKS))
        PRUNE_PERCENTILE = max(0.0, float(args.prune_percentile))
        PARALLEL_TRIALS = max(0, int(args.parallel_trials))
        MEMORY_RESERVE_GB = max(0.0, float(args.memory_reserve_gb))
        GATE_ENABLED = not args.no_gate
        GATE_MARGIN = float(args.gate_margin)
        GATE_SE_MARGIN = float(args.gate_se_margin)
        BUDGET_TAG = (f"{cpu_count()}c-{total_memory_gb():.0f}g-d{daysToRebuild}"
                      f"-r{REFIT_EVERY}-t{TRIAL_TIMEOUT_SECONDS}")
        try:
            # Logs are read with tail -f while a run is redirected to a file.
            sys.stdout.reconfigure(line_buffering=True)
        except (AttributeError, ValueError):
            pass
        years_back = None  # None = all available data
        pushToGit = bool(args.save)
        RESULT_FILE = args.result_file or None
        VARIETY_LINE = (tres.clamp_line(args.variety_line) if args.variety_line is not None
                        else tres.load_variety_line(os.getcwd()))
        print(f"Variety line: {tres.line_text(VARIETY_LINE)} of the scored backtest draws (input-blind at or above it)")
        RANGES = sranges.parse(args.ranges, args.choices)
        STUDY_TAG = args.study_tag or None
        sranges.study_name("check", STUDY_TAG)
        if RANGES:
            print(f"Search ranges of this run: {sranges.describe(RANGES)}")
        if STUDY_TAG:
            print(f"Studies of their own: <game>_<strategy>-{STUDY_TAG}")
        print("Push to git: ", pushToGit)
        if RESULT_FILE:
            print(f"Result file: {RESULT_FILE}")

        strategies = [s.strip() for s in args.strategies.split(',') if s.strip()]
        print("Selected strategies:", strategies)

        games = [g.strip() for g in args.games.split(',') if g.strip()]
        unknown_games = [g for g in games if g not in GAME_CONFIG]
        if unknown_games:
            print(f"Unknown game(s), ignoring: {unknown_games}")
        print("Selected games:", games)

        path = os.getcwd()
        optunaDatabase = "sqlite:///db.sqlite3"
        # The lockbox's days are withheld from every score (LOCKBOX). A
        # malformed declaration is a warning, said once - the run then is not
        # lockbox-safe and the warning says so - not a per-game failure.
        LOCKBOX = load_lockbox(path)
        if LOCKBOX:
            print(f"Tuning under the {describe_lockbox(LOCKBOX)}: its days are backtested but never scored")

        for dataset_name, game_cfg in GAME_CONFIG.items():
            if dataset_name not in games:
                continue
            try:
                print(f"\n{dataset_name.capitalize()}")
                dataPath = os.path.join(path, "data", "trainingData", dataset_name)
                file = f"{dataset_name}-gamedata-NL-{current_year}.csv"

                try:
                    if os.path.exists(os.path.join(dataPath, file)):
                        print("Starting data fetcher")
                        filePath = os.path.join(dataPath, file)
                        dataFetcher.startDate = dataFetcher.calculate_start_date(filePath)
                        gameName = {
                            "euromillions": "Euro+Millions",
                            "lotto": "Lotto",
                            "eurodreams": "EuroDreams",
                            "keno": "Keno",
                            "pick3": "Pick3",
                            "vikinglotto": "Viking+Lotto",
                            "jokerplus": "Joker%2B",
                        }.get(dataset_name, "")
                        # A failed/stalled fetch must not abort this game's
                        # tuning - the CSV on disk is at worst one draw behind.
                        try:
                            dataFetcher.getLatestData(gameName, filePath)
                        except Exception as e:
                            print(f"Data fetch failed for {dataset_name} - continuing with the existing CSV: {e}")
                except Exception as e:
                    print("Failed to fetch data: ", e)

                jsonBestParamsFilePath = os.path.join(path, f"bestParams_{dataset_name}.json")
                existingData = {}
                if os.path.exists(jsonBestParamsFilePath):
                    with open(jsonBestParamsFilePath, "r") as infile:
                        existingData = json.load(infile)

                # Trials and gate references bet the sizes Predictor serves.
                SERVED_KENO_SUBSETS = keno_subsets_served(existingData) if "keno" in dataset_name else None
                if "keno" in dataset_name:
                    print(f"Keno subset sizes served (use_<n>): {SERVED_KENO_SUBSETS}")

                # The lockbox (src/Lockbox.py): how many of the window's days
                # the objective withholds, for the log, the gate records and
                # the pruner's warm-up (half the SCORED days). The window is
                # not lengthened to make up for them - fewer scored days and a
                # wider standard error until the overlap ages out (26 Oct
                # 2026). A game left with no day to score is skipped.
                lockboxWithheld, scoredDays = lockbox_days(dataPath, game_cfg, daysToRebuild, years_back)
                if LOCKBOX:
                    print(describe_lockbox_withheld(dataset_name, LOCKBOX, lockboxWithheld, scoredDays))
                    if lockboxWithheld and not scoredDays:
                        print(f"Skipping {dataset_name}: every day of the {daysToRebuild}-day window falls inside the lockbox")
                        continue
                pruneDays = scoredDays if scoredDays else daysToRebuild

                profits = {}

                for strategy_name in strategies:
                    if strategy_name not in STRATEGIES:
                        print(f"Unknown strategy '{strategy_name}', skipping")
                        continue

                    strategy = STRATEGIES[strategy_name]

                    applicable_games = strategy.get("games")
                    if applicable_games and dataset_name not in applicable_games:
                        print(f"Skipping {strategy_name} for {dataset_name} - only applies to: {', '.join(applicable_games)}")
                        continue

                    studyName = sranges.study_name(f"{dataset_name}_{strategy_name}", STUDY_TAG)
                    display_name = STRATEGY_DISPLAY_NAMES.get(strategy_name, strategy_name)
                    # the Hyperopts page's result file (12 Nov 2026): this study's entry, and bestParams as it was
                    # before the study - what its decision changed is written as the difference (writes_between)
                    RESULT_KEY = studyName
                    CURRENT_ROLE, CURRENT_TRIAL = "trial", None
                    paramsBefore = copy.deepcopy(existingData) if RESULT_FILE else None
                    varietyRows = variety_applies(dataset_name)
                    tres.safe_write_result(RESULT_FILE, studyName, tuner="boost", game=dataset_name, row=display_name,
                                           strategy=strategy_name, status="running", wanted=n_trials, days=daysToRebuild,
                                           gate=GATE_ENABLED, varietyLine=VARIETY_LINE if varietyRows else None,
                                           current=None, error=None, startedAt=tres.now_iso())
                    try:
                        parallel = parallel_trials_for(strategy["objective"].prefix, daysToRebuild)
                        study = open_study(studyName, optunaDatabase, parallel=parallel)
                        fail_stale_running_trials(study)
                        # Trials that exist before this run - the gate compares
                        # only what this run adds (TuningGate.run_trials), and so
                        # does the pruner (CheckpointPruner's first_trial).
                        known_trials = {t.number for t in study.get_trials(deepcopy=False)}
                        first_trial = max(known_trials) + 1 if known_trials else 0
                        pruner_factory = lambda days=pruneDays, first=first_trial: boost_pruner(days, first)

                        # the run's own search ranges (--ranges), laid over the objective's suggest calls
                        objective = lambda trial, strategy=strategy, dataset_name=dataset_name, dataPath=dataPath, \
                                           game_cfg=game_cfg: sranges.with_ranges(strategy["objective"], RANGES)(
                            trial, dataset_name, dataPath, game_cfg, daysToRebuild, years_back)

                        # the page's progress after every finished trial (HyperoptRunner's on_trial_done, coordinator)
                        def reportTrials(studyName=studyName, known_trials=known_trials):
                            tres.safe_write_result(RESULT_FILE, studyName,
                                                   progress=study_progress(studyName, optunaDatabase, known_trials))

                        if RESULT_FILE:
                            reportTrials()
                        optimize_study(studyName, optunaDatabase,
                                       trial_objective(objective) if RESULT_FILE else objective, n_trials,
                                       parallel=parallel,
                                       pruner_factory=pruner_factory,
                                       expected_trial_gb=0.3 + 0.5 * plan_workers(daysToRebuild)[2],
                                       memory_reserve_gb=MEMORY_RESERVE_GB,
                                       on_trial_done=reportTrials if RESULT_FILE else None)

                        # Fresh handle: the trials were written by the trial processes.
                        study = open_study(studyName, optunaDatabase, parallel=parallel, pruner=pruner_factory(), quiet=True)

                        # Run-level setting, not a tuned param: recorded even when
                        # the study below yields nothing, so a non-default
                        # --catboost-border-count is never silently dropped.
                        if strategy_name.startswith("CatBoost"):
                            catPrefix = "catBoostMl" if "MultiLabel" in strategy_name else "catBoost"
                            existingData[f"{catPrefix}BorderCount"] = CATBOOST_BORDER_COUNT

                        # With per-trial budgets a study can end with every trial
                        # pruned - study.best_params would then raise and abort
                        # the remaining strategies of this game. Keep whatever was
                        # tuned before and move on.
                        if not has_completed_trials(study):
                            print(f"No completed trials for {strategy_name} (all pruned/failed) - keeping existing params")
                            existingData.get("modelScores", {}).pop(STRATEGY_DISPLAY_NAMES.get(strategy_name, strategy_name), None)
                            if RESULT_FILE:
                                writes = tres.writes_between(paramsBefore, existingData, rows=[display_name])
                                tres.safe_write_result(
                                    RESULT_FILE, studyName, status="done", current=None, decision="kept",
                                    reason="no completed trial this run (all pruned or failed) - parameters kept",
                                    summary=f"  {studyName}: no completed trials - parameters kept",
                                    record=None, challengerParams=None,
                                    progress=tres.trial_progress(study.get_trials(deepcopy=False), known_trials),
                                    finishedAt=tres.now_iso(), **writes)
                            continue

                        # Champion/challenger (src/TuningGate.py): this run's best
                        # trial is written only if it beats the served parameters
                        # and the untuned defaults, re-scored on this run's window.
                        # Never study.best_params: the study's all-time best is the
                        # trial that caught the biggest payout (keno LightGBM's 5.0
                        # of 10 Sept 2026 was one 6/6 on an otherwise losing window,
                        # and it stayed served because no later window came close).
                        prefix = strategy["objective"].prefix
                        code_defaults = {f"{prefix}{suffix}": default for suffix, _, default in BOOSTING_PARAM_SUFFIXES}
                        # The variety rule (11-12 Nov 2026), the weekly chain included: an input-blind trial
                        # or reference (the same ticket on VARIETY_LINE of the scored draws or more, run_backtest's
                        # tuning record) is neither written nor served back and blocks nothing.
                        tres.safe_write_result(RESULT_FILE, studyName, status="gate" if GATE_ENABLED else "writing",
                                               current=None)
                        outcome = challenge(
                            study, known_trials, objective, existingData, make_defaults(code_defaults, existingData),
                            timeout_seconds=TRIAL_TIMEOUT_SECONDS + 120, label=studyName,
                            margin=GATE_MARGIN, enabled=GATE_ENABLED, window_days=daysToRebuild,
                            se_margin=GATE_SE_MARGIN, lockbox_withheld=lockboxWithheld,
                            evaluate=gate_evaluate(objective, TRIAL_TIMEOUT_SECONDS + 120, studyName, daysToRebuild)
                            if RESULT_FILE else None,
                            variety=varietyRows,
                            variety_rule=tres.variety_rule(VARIETY_LINE, "draws") if varietyRows else None)
                        print(outcome["summary"])
                        existingData.setdefault("tuningGate", {})[display_name] = outcome["record"]
                        if outcome["params"] is not None:
                            existingData.update(outcome["params"])
                        if outcome["served_score"] is not None:
                            profits[strategy_name] = outcome["served_score"]
                        else:
                            # Kept without a score on this run's objective. An entry
                            # left from the raw-profit era (pick3 up to 41.6/bet) would
                            # be min-max scaled against bounds of about -1..+0.2 and
                            # take the whole [1, 2] vote-weight range for itself
                            # (Helpers._build_model_weight_lookup): neutral 1.0
                            # instead, until this row is re-scored.
                            existingData.get("modelScores", {}).pop(display_name, None)

                        # Predictor.py gates this model on its use_key; hyperopt
                        # never disables a model (the same policy the statistical
                        # hyperopt follows) - every method keeps producing its own
                        # tracked row so real-life results stay comparable.
                        if strategy["use_key"]:
                            existingData[strategy["use_key"]] = True

                        if RESULT_FILE:
                            # What this study's decision writes (12 Nov 2026): bestParams after it against the copy
                            # taken before the study; the vote weight lands in modelScores after the game's last
                            # strategy (below), so it is added here as it will be written.
                            after = copy.deepcopy(existingData)
                            if strategy_name in profits and strategy_name in STRATEGY_DISPLAY_NAMES:
                                after.setdefault("modelScores", {})[display_name] = profits[strategy_name]
                            writes = tres.writes_between(paramsBefore, after, rows=[display_name])
                            # "Apply this run's best": the challenger trial's parameters plus what this tuner writes
                            # with them (the row's use flag, CatBoost's border count) - none when the gate already
                            # wrote it or no trial that is not input-blind was scored
                            challengerParams = None
                            if outcome.get("trial") is not None and outcome["decision"] != "replaced":
                                challengerParams = trial_params(study, outcome["trial"])
                                if challengerParams is not None:
                                    if strategy["use_key"]:
                                        challengerParams[strategy["use_key"]] = True
                                    if strategy_name.startswith("CatBoost"):
                                        challengerParams[f"{catPrefix}BorderCount"] = CATBOOST_BORDER_COUNT
                            tres.safe_write_result(
                                RESULT_FILE, studyName, status="done", current=None, decision=outcome["decision"],
                                reason=outcome["reason"], summary=outcome["summary"], record=outcome["record"],
                                challengerParams=challengerParams,
                                progress=tres.trial_progress(study.get_trials(deepcopy=False), known_trials),
                                finishedAt=tres.now_iso(), **writes)
                    except Exception as e:
                        # the page's view of a study that broke; the game's own handler below still decides (as before)
                        tres.safe_write_result(RESULT_FILE, studyName, status="failed", current=None, error=str(e)[:500],
                                               finishedAt=tres.now_iso())
                        raise

                # The score is only used to weight this model's vote in
                # Helpers.count_number_frequencies_from_new_prediction's
                # combined numberFrequency view - never to disable a model.
                if profits:
                    print("Strategy scores: ", profits)
                    modelScores = existingData.get("modelScores", {})
                    modelScores.update({
                        STRATEGY_DISPLAY_NAMES[strategy_name]: score
                        for strategy_name, score in profits.items()
                        if strategy_name in STRATEGY_DISPLAY_NAMES
                    })
                    existingData["modelScores"] = modelScores

                pruned = prune_keno_flags(existingData)
                if pruned:
                    print(f"Dropped {pruned} stale per-model Keno subset flag(s) from bestParams_{dataset_name}.json")
                with open(jsonBestParamsFilePath, "w+") as outfile:
                    json.dump(existingData, outfile, indent=4)

            except Exception as e:
                print(f"Failed to Hyperopt {dataset_name.capitalize()}: {e}")

        try:
            for filename in os.listdir(os.getcwd()):
                if 'wget' in filename:
                    file_path = os.path.join(os.getcwd(), filename)
                    if os.path.isfile(file_path):
                        os.remove(file_path)
                        print(f"Deleted: {file_path}")
        except Exception as e:
            print("Failed to cleanup folder")

        if pushToGit:
            try:
                helpers.git_push(commit_message="Saving latest boosting hyperopt")
            except Exception as e:
                print("Failed to push latest predictions:", e)
    finally:
        remove_lock()
