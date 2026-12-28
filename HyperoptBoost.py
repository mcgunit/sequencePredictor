import os, argparse, json, sys, math, copy, hashlib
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
from src.BoostingBase import apply_boosting_params, unread_suffixes, ticket_read, BOOSTING_PARAM_SUFFIXES
from src.TuningScore import score_rows, attrs_for_trial, describe
from src.TuningGate import challenge, make_defaults, prune_keno_flags, evaluate_reference
import src.TuningResult as tres
import src.SearchRanges as sranges
import src.StudyArchive as sarchive
from src.Lockbox import (load_or_warn as load_lockbox, split_rows as lockbox_split, window_counts as lockbox_window,
                         describe as describe_lockbox, describe_withheld as describe_lockbox_withheld)
from src.Command import Command
from src.Helpers import Helpers
from src.DataFetcher import DataFetcher, tuner_fetch
from src.HyperoptRunner import (open_study, fail_stale_running_trials, has_completed_trials, optimize_study,
                                mark_trial_skipped, install_sigterm_handler, total_memory_gb, make_storage)
# a design point the runner stopped under memory pressure is run again, not replaced by a sampled trial (2026-12-23):
# the one implementation the RL and quantum tuners use too
from HyperoptRLTicket import requeue_stopped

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

    # Streaming pruning (off by default since 2026-12-22, PRUNE_PERCENTILE;
    # `trial` is None then): after every completed day the partial summary is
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
                # judged by the pruner, not stopped under memory pressure: requeue_stopped does not run it again
                trial.set_user_attr("pruned_early", True)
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
    # dates (2026-12-22): the per-day series the gate pairs day by day carries the draws' dates, for the served
    # parameters' out-of-sample score (src/TuningScore.score_rows, src/TuningGate.py)
    model_summary["tuning"] = score_rows(results, model_name, payout=has_payout, positional=positional,
                                         game=dataset_name,
                                         variety_line=VARIETY_LINE if variety_applies(dataset_name) else None,
                                         dates=list(getattr(loader, "dates", []) or []))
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


# --- the default search criteria (2026-12-22) ----------------------------------------------------------------------
# From a review of the 9,176 boosting trials of 26 Sep - 19 Dec 2026: within a run the completed trials' scores spread
# by 0.71 of one trial's own standard error and the run's best sat 1.02 standard errors above its median - what the
# maximum of ten noise draws gives. The search could tell nothing apart, the gate was fed by that maximum (139 of 360
# decisions replaced what was served; re-scored a week later those rows had lost 1.26 standard errors) and the
# sampler was steered by September's objective. What changed here:
#   - the ranges are cut to where the bins did not read worse (suggest_boosting_params), per row and game: a knob
#     a row does not read on a game is not suggested there, and the keys older runs left of it are dropped from
#     the file when a run writes it (prune_unread_keys, 2026-12-23);
#   - four knobs whose bins were flat are fixed (FIXED_SUFFIXES) - as one-value ranges, so a served value is still
#     scored as it is by the gate and --ranges can open one again;
#   - a run scores the same fixed points every time (design_points), enqueued instead of sampled: a configuration is
#     then scored on new draws run after run, the one way a weak effect can add up - random points every week
#     accumulate nothing;
#   - eight trials per study and run instead of fifteen, none pruned (a pruned trial took 0.94 of a completed one's
#     wall time, and a fixed design needs every point scored);
#   - a study starts fresh every run (run_history): its past trials are archived, not read. A run that keeps them
#     (--continue-history) still starts a study fresh by itself when its stored trials cannot take this run's
#     ranges (stored_conflict: Optuna refuses a changed scale or list).
# The window (-d 90), the trial budget and the gate's margin are as they were.

# Trials per study and run. A row with a count of its own: TRIALS[strategy] or TRIALS[(strategy, game)]; -t on the
# command line overrides the table for the whole run.
DEFAULT_TRIALS = 8
TRIALS = {}

# The knobs this change fixes, by key suffix. The reset tool (src/ResetServedParams.py) reads FIXED_PARAMS below.
FIXED_SUFFIXES = {"Subsample": 1.0, "ColsampleByTree": 1.0, "MinChildWeight": 1.0, "RegLambda": 1.0}


def trials_for(strategy_name, game, asked=None):
    """Trials of one study in this run: -t when given, else the row's count in TRIALS, else DEFAULT_TRIALS."""
    if asked is not None:
        return max(1, int(asked))
    return int(TRIALS.get((strategy_name, game), TRIALS.get(strategy_name, DEFAULT_TRIALS)))


def suggest_boosting_params(trial, prefix, game=None):
    """
    The search space of the boosting row under `prefix` on `game` (None: a set game that is not keno), with each key
    prefixed (see BOOSTING_PARAM_SUFFIXES in src/BoostingBase.py) so the six models' tuned values land under their
    own bestParams_<game>.json keys instead of clobbering each other - the same reasoning as
    HyperoptDeepLearning.MODEL_PARAM_PREFIX.

    Built per row and game since 2026-12-22: a knob the row does not read there (BoostingBase.unread_suffixes) is
    not suggested, so it is neither searched nor written back as a tuned value. The knobs a row does read are the
    same for the three libraries. Their ranges were too until 2026-12-28; now a corner in which one row keeps clearly
    less of a planted rule is out for that row and stays for the others: on fair draws such a point scores like any
    other, so the gate cannot tell. The figures below are the share a row's ticket keeps of what knowing the rule gives.

    Ranges (the default search criteria above):
      Estimators      100-300 in steps of 50; keno 50-150 (bins at or below 100 read 0.09-0.11 standard errors
                      lower elsewhere; keno's fit time grows with it and bought no score). CatBoostMultiLabel on keno
                      100-150 (2026-12-28; a weak rule: 0.11 at 50 trees and 0.01, 0.54 at 100 and 0.032)
      LearningRate    0.01-0.1, log (above 0.1 read 0.06-0.11 standard errors lower). Since 2026-12-28 both CatBoost
                      rows on the set games from 0.03: CatBoost learns less per tree there, and trees x rate has to
                      be about 3 (on Pick3 and Joker+ it reads the rule in full at 100 trees and 0.01); and
                      XGBoostMultiLabel and LightGBMMultiLabel to 0.05: under a weak rule their lowest corner keeps
                      the most of it and the top the least (keno 0.63 against 0.29, lotto 0.50 against 0.24)
      Maxdepth        2-6 on the set games (flat over 1-10), 3-10 on the positional games (64% of their trials and
                      the best bin sat at 7-10; depth 1-2 read 0.4 lower), 1-4 on keno (5-6 read 0.6-1.1 lower).
                      Keno's per-position rows from 2 since 2026-12-28 (at 50 trees and 0.01 XGBoost and LightGBM
                      keep 0.47 and 0.41 of a strong rule at depth 1, 0.66 and 0.62 at depth 2).
                      CatBoost on the positional games stops at 7 (its symmetric trees cost 2^depth; median minutes
                      per trial by depth 1-6: 1-4, 7: 9, 8: 24, 9: 61)
      PreviousDraws   1-30; keno 1-20 (the 1-2 bin read highest; keno's fit time grows with it)
      Subsample, ColsampleByTree, MinChildWeight, RegLambda
                      fixed at 1.0 as one-value ranges (their bins were flat); CatBoost has no MinChildWeight (unread)
      TopK            not searched since 2026-12-28: no row reads it any more
      ForceNested, SubsetMode, SubsetTemperature
                      keno only. ForceNested true is SubsetMode top by another name: the list stays [True, False]
                      here so that a served true is still scored by the gate, and a run holds it to false through
                      its default --choices (default_ranges). SubsetTemperature 0.02-0.3, log: 97% of the softmax
                      trials had it above 0.3, where the draw from the 20-number ticket is near uniform. It is
                      suggested with either mode - the gate's references and the knob list need the key whichever
                      mode a trial has - and read with softmax only.
    A fixed value is a one-value range and never a missing suggest call: Predictor would go on serving the stale
    key while the gate scored the code default.
    """
    keno = "keno" in str(game or "").lower()
    positional = helpers.is_positional_game(game)
    unread = unread_suffixes(prefix, game)
    catboost, multilabel = prefix.startswith("catBoost"), prefix.endswith("Ml")
    key = lambda suffix: f"{prefix}{suffix}"
    trees = (100 if catboost and multilabel else 50, 150) if keno else (100, 300)
    rate = (0.03 if catboost and not positional else 0.01, 0.05 if multilabel and not catboost else 0.1)
    if keno:
        depth = (1 if multilabel else 2, 4)
    elif positional:
        depth = (3, 7 if catboost else 10)
    else:
        depth = (2, 6)
    params = {
        key("Estimators"): trial.suggest_int(key("Estimators"), trees[0], trees[1], step=50),
        key("LearningRate"): trial.suggest_float(key("LearningRate"), rate[0], rate[1], log=True),
        key("Maxdepth"): trial.suggest_int(key("Maxdepth"), depth[0], depth[1]),
        key("PreviousDraws"): trial.suggest_int(key("PreviousDraws"), 1, 20 if keno else 30, step=1),
    }
    if "ForceNested" not in unread:
        params[key("ForceNested")] = trial.suggest_categorical(key("ForceNested"), [True, False])
    for suffix in ("Subsample", "ColsampleByTree", "MinChildWeight", "RegLambda"):
        if suffix not in unread:
            # RegLambda keeps its log scale: a study refuses a parameter whose scale changed
            params[key(suffix)] = trial.suggest_float(key(suffix), FIXED_SUFFIXES[suffix], FIXED_SUFFIXES[suffix],
                                                      log=suffix == "RegLambda")
    if "SubsetMode" not in unread:
        params[key("SubsetMode")] = trial.suggest_categorical(key("SubsetMode"), ["top", "softmax"])
    if "SubsetTemperature" not in unread:
        params[key("SubsetTemperature")] = trial.suggest_float(key("SubsetTemperature"), 0.02, 0.3, log=True)
    return params


def default_ranges(prefix, game):
    """
    The list knobs a run holds to some of their values without being asked - its default --choices
    (src/SearchRanges.py: a gate reference, which holds its values, is scored as it is whatever the list; narrowing
    the list in suggest_boosting_params instead would make Optuna refuse a served value outside it, the incumbent
    would count as unscored and could not block). Keno: ForceNested false.
    """
    if "keno" in str(game or "").lower():
        return {f"{prefix}ForceNested": sranges.Choices(("false",))}
    return {}


def row_ranges(prefix, game, asked=None):
    """The ranges laid over a row's suggest calls in a run: its defaults, then what the run asked for (--ranges, --choices)."""
    return {**default_ranges(prefix, game), **(asked or {})}


def row_space(prefix, game, asked=None):
    """The knobs a trial of this row is asked for in a run, as src/SearchRanges.probe lists them (nothing is fitted)."""
    return sranges.probe(sranges.with_ranges(lambda trial: suggest_boosting_params(trial, prefix, game),
                                             row_ranges(prefix, game, asked)))


# --- the fixed design ------------------------------------------------------------------------------------------------
# A run's trials are points fixed in advance. Point i has one coordinate in [0, 1) per knob, the same for a knob of
# that name under every row and game (the coordinate belongs to the key's suffix), so the six rows of a game are
# scored on the same configurations wherever their ranges coincide. The points come in blocks of DESIGN_BLOCK: within
# a block every knob takes each of DESIGN_BLOCK equal strata of its range once (a Latin hypercube), the order of the
# strata per knob decided by a SHA-256 of (DESIGN_SEED, suffix, block) - no random number generator, so the points
# are the same on every machine and library version. The first block sits on the strata's centres; a run with more
# than DESIGN_BLOCK trials (-t) goes on into the next blocks, a run with fewer takes the first points.
# DESIGN_SEED was chosen once (2026-12-22) as the smallest whole number whose first block has no pair of the six
# searched knobs with a rank correlation above 0.3 in size (the self-check holds it to that).
DESIGN_BLOCK = 8
DESIGN_SEED = 163088
DESIGN_SEARCHED = ("Estimators", "LearningRate", "Maxdepth", "PreviousDraws", "SubsetMode", "SubsetTemperature")
# A knob that is read only under one value of a list knob takes its coordinate from that knob's: where the points
# fall inside the list knob's own slices. With SubsetMode's two values the four softmax points of a block then take
# the four quarters of the temperature's range, instead of whichever four of eight strata the order left them.
DESIGN_NESTED = {"SubsetTemperature": "SubsetMode"}


def _design_hash(*parts):
    return hashlib.sha256(":".join(str(part) for part in parts).encode()).digest()


def design_coordinate(suffix, index, seed=None):
    """Point `index`'s coordinate in [0, 1) for the knob with this key suffix."""
    seed = DESIGN_SEED if seed is None else seed
    block, position = divmod(int(index), DESIGN_BLOCK)
    order = sorted(range(DESIGN_BLOCK), key=lambda stratum: _design_hash(seed, suffix, block, stratum))
    within = 0.5 if block == 0 else int.from_bytes(_design_hash(seed, suffix, block, "offset")[:8], "big") / 2.0 ** 64
    return (order[position] + within) / DESIGN_BLOCK


def design_value(knob, coordinate):
    """A knob's value at a coordinate in [0, 1): its range cut evenly (on the log scale for a log knob, by steps for a stepped one)."""
    if knob.get("kind") == "choice":
        choices = knob["choices"]
        return choices[min(len(choices) - 1, int(coordinate * len(choices)))]
    low, high = knob.get("low", 0), knob.get("high", 0)
    if knob.get("kind") == "int":
        step = int(knob.get("step") or 1)
        count = (int(high) - int(low)) // step + 1
        return int(low) + step * min(count - 1, int(coordinate * count))
    if low == high:
        return float(low)
    if knob.get("log"):
        value = math.exp(math.log(low) + coordinate * (math.log(high) - math.log(low)))
    elif knob.get("step"):
        count = int(round((high - low) / knob["step"])) + 1
        return float(low + knob["step"] * min(count - 1, int(coordinate * count)))
    else:
        value = low + coordinate * (high - low)
    return min(float(high), max(float(low), float(f"{value:.6g}")))


def design_points(prefix, game, count, asked=None):
    """The first `count` points of the fixed design for this row in a run: [{key: value}] over the row's knobs (row_space)."""
    knobs = row_space(prefix, game, asked)
    by_suffix = {knob["key"][len(prefix):]: knob for knob in knobs}

    def coordinate(suffix, index):
        parent = by_suffix.get(DESIGN_NESTED.get(suffix))
        slices = len(parent.get("choices") or []) if parent else 0
        if slices > 1:
            return (design_coordinate(DESIGN_NESTED[suffix], index) * slices) % 1.0
        return design_coordinate(suffix, index)

    return [{knob["key"]: design_value(knob, coordinate(suffix, index)) for suffix, knob in by_suffix.items()}
            for index in range(max(0, int(count)))]


def drop_waiting(study):
    """
    Design points a stopped run queued and never started are marked failed (process.lock: one tuner at a time, so a
    waiting trial at this point is nobody's). Left alone they would be this run's first trials - with that run's
    ranges - and its own points would stay behind for the next. Returns how many.
    """
    waiting = study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.WAITING,))
    for t in waiting:
        print(f"Marking waiting trial {t.number} of {study.study_name} as failed (queued by an earlier run)")
        study._storage.set_trial_state_values(t._trial_id, state=optuna.trial.TrialState.FAIL)
    return len(waiting)


def enqueue_design(study, points):
    """
    Queues the design's points as the study's next trials, in order (Optuna hands a waiting trial out before it
    samples one, to one trial process each), each marked with its place in the design - so the scores of one point
    on successive runs can be read together from the archives. Call drop_waiting first and run exactly len(points)
    trials after it. Returns how many were queued.
    """
    for index, point in enumerate(points):
        study.enqueue_trial(dict(point), user_attrs={"design": {"point": index, "of": len(points),
                                                                "seed": DESIGN_SEED, "block": DESIGN_BLOCK}})
    return len(points)


def knob_distribution(knob):
    """The Optuna distribution of a knob as src/SearchRanges.probe lists it."""
    if knob.get("kind") == "choice":
        return optuna.distributions.CategoricalDistribution(tuple(knob["choices"]))
    if knob.get("kind") == "int":
        return optuna.distributions.IntDistribution(int(knob.get("low", 0)), int(knob.get("high", 0)),
                                                    step=int(knob.get("step") or 1), log=bool(knob.get("log")))
    return optuna.distributions.FloatDistribution(float(knob.get("low", 0)), float(knob.get("high", 0)),
                                                  step=knob.get("step"), log=bool(knob.get("log")))


def stored_conflict(study_name, storage_url, knobs, ticket=None):
    """
    None when the stored study (or none) can take these knobs, else the first reason it cannot. A completed trial that
    scored another ticket than `ticket` (BoostingBase.ticket_read; stamped on every trial since 2026-12-28) is one: the
    per-position rows' set-game tickets are read another way since then, and the two scores do not belong in one study.
    Otherwise Optuna refuses a
    parameter whose scale changed (SubsetTemperature: linear until 2026-12-22, log since) or whose list changed
    (ForceNested held to false) in a study that holds it under the other: every trial would fail on its first
    suggest. Each knob is held against the newest stored trial that has it.
    """
    try:
        study = optuna.load_study(study_name=study_name, storage=make_storage(storage_url))
    except KeyError:
        return None
    for t in study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,)):
        if t.user_attrs.get("ticket") != ticket:
            return f"trial {t.number} scored the row's earlier ticket"
    pending = {knob["key"]: knob_distribution(knob) for knob in knobs}
    for t in reversed(study.get_trials(deepcopy=False)):
        for name in [name for name in pending if name in t.distributions]:
            try:
                optuna.distributions.check_distribution_compatibility(t.distributions[name], pending.pop(name))
            except ValueError as e:
                return f"{name}: {e}"
        if not pending:
            break
    return None


def run_history(asked, continue_history=False, now=None):
    """
    The run's fresh start for src/StudyArchive.ensure ({'': stamp, row: stamp}; None: the studies continue). By
    default every study of a run starts fresh - its trials are archived and removed first - whatever was asked: the
    history of a boosting study added nothing measurable (the sampler's "good" group dated from September's
    objective), and with a fixed design nothing reads it. --continue-history keeps the trials: then only what the
    run or the Hyperopts page asked for counts (study_history adds a study that cannot continue).
    """
    history = dict(asked or {})
    if not continue_history:
        history[""] = sarchive.latest(history.get(""), sarchive.stamp_now(now))
    return history or None


def study_history(history, conflict, now=None):
    """The run's history for one study: as it is, or - its stored trials cannot take the run's ranges - fresh now."""
    if not conflict:
        return history
    out = dict(history or {})
    out[""] = sarchive.latest(out.get(""), sarchive.stamp_now(now))
    return out


# Wall-clock budget per tuning trial and the CatBoost border count, set from
# the CLI in __main__ (module globals so the shared objective can read them).
# A trial over budget is recorded as PRUNED - see make_boosting_objective.
TRIAL_TIMEOUT_SECONDS = 1200
CATBOOST_BORDER_COUNT = 254
# Refit cadence (days per fit) for the walk-forward evaluation and the pruning
# percentile (0 disables pruning) - set from the CLI in __main__.
REFIT_EVERY = 7
REFIT_BLOCKS = 5  # the block count the budget, threads and parallelism were calibrated for
# Whether the refit blocks are counted from the oldest draw instead of the newest (BoostingBase.setRefitEvery): the
# backtest record sets it (BacktestRecord.py), so that a past month keeps its tickets when new draws come in.
REFIT_ANCHORED = False


def refit_block(days):
    """
    The draws that share one fit in a window of `days`: REFIT_BLOCKS blocks, never shorter than a week. One rule for
    this tuner's window and for a backtest of the same length (RunBacktest.py, 2026-12-28: it kept 7 where the gate
    fits every 18 of its 90 draws, and pick3 LightGBM read 0.18 there against the gate's 0.26 at the same settings).
    """
    return max(7, -(-int(days) // REFIT_BLOCKS))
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
# Off by default since 2026-12-22 (0): a run scores a fixed design, every point of it, and pruning saved no time - a
# pruned trial took 0.94 of a completed one's wall time (the refit blocks run in parallel) and 32% of the trials
# were lost to it. --prune-percentile 75 is the bottom-quartile pruning described above.
PRUNE_PERCENTILE = 0.0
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
        params = suggest_boosting_params(trial, prefix, dataset_name)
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
        # optimize_study doesn't count a sampled one toward --trials, so the
        # study still evaluates the requested number of real configurations.
        # Since 2026-12-22 a run's trials are the fixed design's points, on
        # ranges cut to where one timeout was seen in 4,339 trials: the gate
        # stays for a wider --ranges and a slower machine.
        cost = fit_cost(prefix, params)
        trial.set_user_attr("fit_cost", cost)
        trial.set_user_attr("budget_tag", BUDGET_TAG)
        ticket = ticket_read(prefix, dataset_name)
        if ticket:
            trial.set_user_attr("ticket", ticket)   # which ticket this score is of (stored_conflict)
        # A FixedTrial (a TuningGate reference: the served parameters being
        # re-scored) has no study and gets no cost gate - it is what Predictor
        # serves and refits every day, so it is evaluated once regardless.
        study = getattr(trial, "study", None)
        floor = known_timeout_cost_floor(study, BUDGET_TAG) if study is not None else None
        if floor is not None and cost >= floor:
            reason = (f"fit cost {cost:.0f} >= {floor:.0f} of a trial that hit the "
                      f"{TRIAL_TIMEOUT_SECONDS}s budget")
            trial.set_user_attr("skipped", reason)
            # A point of the fixed design counts toward the run's trials although it is skipped (2026-12-22):
            # uncounted, the study would go on to a trial beyond the design, sampled instead of fixed.
            if not (getattr(trial, "user_attrs", None) or {}).get("design"):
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
        model.setRefitEvery(REFIT_EVERY, anchored=REFIT_ANCHORED)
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
    {strategy: {game: [knob]}}: each row's own search space on every game it is tuned on, as a run searches it -
    the per-row, per-game knobs of suggest_boosting_params under the run's default --choices (row_space; src/
    SearchRanges.probe - nothing is read or fitted).
    """
    return {name: {game: row_space(strategy["objective"].prefix, game)
                   for game in GAME_CONFIG if not strategy.get("games") or game in strategy["games"]}
            for name, strategy in STRATEGIES.items()}


def _fixed_params():
    """{bestParams key: {game: value}} of the knobs the objectives fix: FIXED_SUFFIXES where the row reads the knob."""
    table = {}
    for strategy in STRATEGIES.values():
        prefix = strategy["objective"].prefix
        for game in GAME_CONFIG:
            if strategy.get("games") and game not in strategy["games"]:
                continue
            unread = unread_suffixes(prefix, game)
            for suffix, value in FIXED_SUFFIXES.items():
                if suffix not in unread:
                    table.setdefault(f"{prefix}{suffix}", {})[game] = value
    return table


# {bestParams key: {game: value}}: the parameters the 2026-12-22 search criteria fix - exactly the one-value number
# ranges of suggest_boosting_params, row by row and game by game (the self-check holds the two together).
# src/ResetServedParams.py resets a served value that differs: values selected by a search that could tell nothing
# apart, e.g. the MinChildWeight 5.33 that left vikinglotto's XGBoostMultiLabel half constant. Per game since
# 2026-12-23: a key the row does not read on a game (MinChildWeight on CatBoost; TopK on every row since
# 2026-12-28) is not fixed there but dropped from the file (prune_unread_keys). ForceNested is not here: a served
# true is the "top" read-out, and setting it to false alone would hand such a keno row to its stored SubsetMode and
# temperature - it is replaced together with them when a challenger wins.
FIXED_PARAMS = _fixed_params()


def prune_unread_keys(served, game):
    """
    Removes from a game's bestParams dict the boosting keys its rows do not read there (BoostingBase.unread_suffixes)
    and returns the names that went (2026-12-23). Until 2026-12-22 all twelve knobs were searched and written for
    every row on every game, so the files carry e.g. catBoostMlTopK and xgBoostMlSubsetTemperature 1.725 for lotto,
    shown as tuned values although nothing reads them. The tuner no longer suggests them; what the old runs left is
    dropped when a run writes the file, as the per-model Keno flags were (TuningGate.prune_keno_flags). No ticket
    changes: Predictor serves the code default for a missing key (apply_boosting_params), and the row reads neither.
    A row that is not run on the game is left alone.
    """
    stale = []
    for strategy in STRATEGIES.values():
        if strategy.get("games") and game not in strategy["games"]:
            continue
        prefix = strategy["objective"].prefix
        for suffix in sorted(unread_suffixes(prefix, game)):
            if f"{prefix}{suffix}" in served:
                del served[f"{prefix}{suffix}"]
                stale.append(f"{prefix}{suffix}")
    return stale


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
        # off by default since 2026-12-22 (a run scores every point of its fixed design); 75 is the rule checked here
        assert saved["PRUNE_PERCENTILE"] == 0.0 and isinstance(boost_pruner(68), optuna.pruners.NopPruner), saved["PRUNE_PERCENTILE"]
        module["PRUNE_PERCENTILE"] = 75.0
        assert pruned_at(75.0, 0.2) and not pruned_at(75.0, 0.3) and not pruned_at(75.0, 0.5)
        assert pruned_at(25.0, 0.5) and not pruned_at(25.0, 0.7), "the percentile is the share KEPT on a maximising study"
        assert pruned_at(75.0, 0.2, history=[(1, 0.9), (2, 0.9)]), "a lucky early peak does not save a trial at the checkpoint"
        assert not pruned_at(75.0, 0.05, step=6), "no judgement between checkpoints (10 scored days: steps 5 and 7)"
        assert pruned_at(75.0, 0.2, step=7), "the second checkpoint at three quarters"
        assert pruned_at(75.0, 0.3, first=0, old=[2.0] * 8) and not pruned_at(75.0, 0.3, first=8, old=[2.0] * 8), \
            "older weeks' trials (numbered below first_trial) are no peers: counted, their 2.0s would prune 0.3"
        module["PRUNE_PERCENTILE"] = 75.0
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
    _self_check_search()
    print("HyperoptBoost self-check OK: the pruner (off by default; --prune-percentile 75) stops the bottom quartile (75 keeps the top 75%; 25 kept only the top "
          "quarter) at half and three quarters of the scored days, on the value there, against this run's trials only; the lockbox days are backtested but never scored - not by a trial, not by the pruner's steps, not "
          "by a gate reference; a candidate stuck on one ticket is flagged input-blind and the gate passes it over; the "
          "result file goes running -> progress per trial -> current (trial, then the gate's references) -> done with "
          "the decision's writes and challengerParams (with the row's use flag), or failed; the search space is each "
          "row's own on each game (no knob the row does not read there, and what older runs left of such keys is dropped from the file), fixed knobs are one-value ranges - FIXED_PARAMS names exactly those, per game - a run's "
          "trials are the same eight fixed points every time - queued, never sampled (one stopped under memory pressure is queued again), the same for the three libraries "
          "where their ranges coincide - and a served value outside the new ranges or lists is still scored by the gate; "
          "a study starts fresh every run, and by itself when its stored trials cannot take the run's ranges")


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


def _self_check_search():
    """
    The default search criteria of 2026-12-22: the per-row, per-game space, the fixed design and how it reaches a
    study, the gate's references under the new ranges and lists, the history default. In-memory and temp-folder
    studies, a stub Backtester; nothing is fitted.
    """
    import contextlib
    import io
    import tempfile
    import warnings
    import src.HyperoptRunner as runner

    def space(strategy, game, asked=None):
        return {knob["key"][len(STRATEGIES[strategy]["objective"].prefix):]: knob
                for knob in row_space(STRATEGIES[strategy]["objective"].prefix, game, asked)}

    def box(knob):
        return (knob.get("low", 0), knob.get("high", 0), knob.get("step"), bool(knob.get("log")))

    # 1. the ranges, per game class
    lotto, keno, pick3 = space("XGBoost", "lotto"), space("XGBoost", "keno"), space("XGBoost", "pick3")
    assert box(lotto["Estimators"]) == (100, 300, 50, False) and box(keno["Estimators"]) == (50, 150, 50, False), lotto["Estimators"]
    assert all(box(s["LearningRate"]) == (0.01, 0.1, None, True) for s in (lotto, keno, pick3)), lotto["LearningRate"]
    assert box(lotto["Maxdepth"])[:2] == (2, 6) and box(keno["Maxdepth"])[:2] == (2, 4) and box(pick3["Maxdepth"])[:2] == (3, 10)
    #    ... and per row since 2026-12-28, without the corners in which that row keeps the least of a planted rule: keno's
    #    per-position rows from depth 2, CatBoost from rate 0.03 on the set games (its multi-label row on keno from 100 trees); the low
    #    corner of the other two multi-label rows stays - it is their best one - and their rate stops at 0.05
    for name, strategy in STRATEGIES.items():
        for game in GAME_CONFIG:
            if strategy.get("games") and game not in strategy["games"]:
                continue
            here, cat, ml = space(name, game), name.startswith("CatBoost"), name.endswith("MultiLabel")
            assert box(here["LearningRate"])[:2] == (0.03 if cat and not helpers.is_positional_game(game) else 0.01, 0.05 if ml and not cat else 0.1), (name, game, here["LearningRate"])
            assert box(here["Estimators"])[:2] == ((100 if cat and ml else 50, 150) if game == "keno" else (100, 300)), (name, game)
            assert game != "keno" or box(here["Maxdepth"])[:2] == (1 if ml else 2, 4), (name, here["Maxdepth"])
            assert not (cat and ml) or here["Estimators"]["low"] * here["LearningRate"]["low"] >= 3 - 1e-9, "trees x rate"
    assert box(space("CatBoost", "pick3")["Maxdepth"])[:2] == (3, 7) and box(space("CatBoost", "jokerplus")["Maxdepth"])[:2] == (3, 7) \
        and box(space("CatBoost", "lotto")["Maxdepth"])[:2] == (2, 6), "CatBoost's depth stops at 7 on the positional games"
    assert box(lotto["PreviousDraws"])[:2] == (1, 30) and box(keno["PreviousDraws"])[:2] == (1, 20) and box(pick3["PreviousDraws"])[:2] == (1, 30)
    assert box(keno["SubsetTemperature"]) == (0.02, 0.3, None, True) and keno["SubsetMode"]["choices"] == ["top", "softmax"]
    # 2. fixed knobs are one-value ranges (never a missing suggest call where the row reads the knob), RegLambda on
    #    its log scale as before; FIXED_PARAMS names them under every row's prefix
    for suffix, value in FIXED_SUFFIXES.items():
        assert box(lotto[suffix])[:2] == (value, value), (suffix, lotto[suffix])
    assert lotto["RegLambda"].get("log") is True
    #    ... per game, and exactly the one-value number ranges of the rows' spaces (2026-12-23): a key a row does not
    #    read on a game is not fixed there
    sets, every = list(NON_POSITIONAL_GAMES), list(GAME_CONFIG)
    assert len(FIXED_PARAMS) == 22 and FIXED_PARAMS["xgBoostMlMinChildWeight"] == {game: 1.0 for game in sets} \
        and FIXED_PARAMS["lightGbmSubsample"] == {game: 1.0 for game in every} \
        and not any(suffix in key for key in FIXED_PARAMS for suffix in ("ForceNested", "TopK", "catBoostMinChildWeight", "catBoostMlMinChildWeight")), FIXED_PARAMS
    assert all(type(value) is float for key, games in FIXED_PARAMS.items() for value in games.values()), \
        "the values as a bestParams file holds them (the reset tool tells 1 from 1.0)"
    fixed_in_spaces = {}
    for name, strategy in STRATEGIES.items():
        for game in GAME_CONFIG:
            if strategy.get("games") and game not in strategy["games"]:
                continue
            for knob in row_space(strategy["objective"].prefix, game):
                if knob["kind"] != "choice" and knob.get("low", 0) == knob.get("high", 0):
                    fixed_in_spaces.setdefault(knob["key"], {})[game] = knob["low"]
    assert fixed_in_spaces == FIXED_PARAMS, {k: (fixed_in_spaces.get(k), FIXED_PARAMS.get(k)) for k in set(fixed_in_spaces) ^ set(FIXED_PARAMS)}
    # 3. per row and game: a knob the row does not read there is not in its space (until 2026-12-22 all twelve were)
    for name, strategy in STRATEGIES.items():
        prefix = strategy["objective"].prefix
        for game in GAME_CONFIG:
            if strategy.get("games") and game not in strategy["games"]:
                continue
            suffixes = set(space(name, game))
            assert not suffixes & unread_suffixes(prefix, game), (name, game, suffixes & unread_suffixes(prefix, game))
            # everything the row reads is in it - BorderCount apart, a run-level setting that is never searched
            assert suffixes == {s_ for s_, _, _ in BOOSTING_PARAM_SUFFIXES} - unread_suffixes(prefix, game) - {"BorderCount"}, (name, game, suffixes)
    assert not any("TopK" in space(name, game) for name, games in search_spaces().items() for game in games), "no row reads TopK since 2026-12-28"
    assert not {"ForceNested", "SubsetMode", "SubsetTemperature"} & set(lotto) and {"ForceNested", "SubsetMode", "SubsetTemperature"} <= set(keno)
    assert "MinChildWeight" not in space("CatBoost", "lotto") and "MinChildWeight" in space("LightGBM", "lotto")
    assert len(space("XGBoostMultiLabel", "lotto")) == 8 and len(space("CatBoost", "pick3")) == 7
    #    ... and the knobs a row reads are the same for the three libraries (CatBoost: no MinChildWeight), with the
    #    same ranges but CatBoost's rate, its depth on the positional games and its multi-label row's trees on keno
    for game in GAME_CONFIG:
        for trio in (("XGBoost", "LightGBM", "CatBoost"), ("XGBoostMultiLabel", "LightGBMMultiLabel", "CatBoostMultiLabel")):
            if STRATEGIES[trio[0]].get("games") and game not in STRATEGIES[trio[0]]["games"]:
                continue
            first = space(trio[0], game)
            for other in trio[1:]:
                theirs = space(other, game)
                for suffix in set(first) & set(theirs):
                    if other.startswith("CatBoost") and (suffix == "LearningRate" or (suffix == "Maxdepth" and helpers.is_positional_game(game))
                                                         or (suffix == "Estimators" and game == "keno" and other.endswith("MultiLabel"))):
                        continue
                    strip = lambda knob: {k: v for k, v in knob.items() if k != "key"}
                    assert strip(first[suffix]) == strip(theirs[suffix]), (game, other, suffix)
                assert set(first) - set(theirs) <= {"MinChildWeight"} and not set(theirs) - set(first), (game, other)
    # 4. keno's ForceNested: the list stays [True, False] in the objective, a run holds it to false (default
    #    --choices), and a run that names the knob itself decides
    probe = sranges.ProbeTrial()
    suggest_boosting_params(probe, "xgBoost", "keno")
    assert [k for k in probe.knobs if k["key"] == "xgBoostForceNested"][0]["choices"] == [True, False]
    assert keno["ForceNested"]["choices"] == [False]
    assert space("XGBoost", "keno", {"xgBoostForceNested": sranges.Choices(("true", "false"))})["ForceNested"]["choices"] == [True, False]
    assert search_spaces()["LightGBMMultiLabel"]["keno"] == row_space("lightGbmMl", "keno") and "pick3" not in search_spaces()["XGBoostMultiLabel"]
    #    what the runs that searched all twelve left in a file: the keys no row reads on the game are dropped when a
    #    run writes it (2026-12-23), everything a row reads - and everything that is not a boosting key - stays
    old_file = {f"{strategy['objective'].prefix}{suffix}": default for strategy in STRATEGIES.values()
                for suffix, _, default in BOOSTING_PARAM_SUFFIXES if suffix != "BorderCount"}
    old_file.update({"catBoostBorderCount": 254, "catBoostMlBorderCount": 254, "useBoost": True, "markovOrder": 2,
                     "tuningGate": {"XGBoost Model": {"decision": "kept"}}, "weightedEnsembleSubsetTemperature": 0.5})
    for game in GAME_CONFIG:
        served = copy.deepcopy(old_file)
        gone = prune_unread_keys(served, game)
        rows = [s["objective"].prefix for s in STRATEGIES.values() if not s.get("games") or game in s["games"]]
        assert set(gone) == {f"{prefix}{suffix}" for prefix in rows for suffix in unread_suffixes(prefix, game)} & set(old_file), (game, gone)
        assert set(served) == set(old_file) - set(gone) and all(served[key] == old_file[key] for key in served), game
        for prefix in rows:     # every key a trial of the row is asked for is still there, with its value
            assert all(knob["key"] in served for knob in row_space(prefix, game)), (game, prefix)
        assert prune_unread_keys(served, game) == [], "nothing left to drop on the next run"
    served = copy.deepcopy(old_file)
    assert sorted(prune_unread_keys(served, "lotto")) == sorted(
        [f"{p}{s_}" for p in ("xgBoost", "lightGbm", "catBoost", "xgBoostMl", "lightGbmMl", "catBoostMl") for s_ in ("ForceNested", "SubsetMode", "SubsetTemperature")]
        + [f"{p}TopK" for p in ("xgBoost", "lightGbm", "catBoost", "xgBoostMl", "lightGbmMl", "catBoostMl")]
        + ["catBoostMinChildWeight", "catBoostMlMinChildWeight"])
    assert served["catBoostBorderCount"] == 254 and served["xgBoostMaxdepth"] == 3 and served["markovOrder"] == 2 \
        and served["weightedEnsembleSubsetTemperature"] == 0.5 and "tuningGate" in served
    served = copy.deepcopy(old_file)
    assert sorted(prune_unread_keys(served, "pick3")) == sorted(
        [f"{p}{s_}" for p in ("xgBoost", "lightGbm", "catBoost") for s_ in ("ForceNested", "SubsetMode", "SubsetTemperature", "TopK")]
        + ["catBoostMinChildWeight"]) and "xgBoostMlTopK" in served, "the multi-label rows are not run on pick3: their keys are left alone"
    served = copy.deepcopy(old_file)
    assert sorted(prune_unread_keys(served, "keno")) == sorted(
        [f"{p}TopK" for p in ("xgBoost", "lightGbm", "catBoost", "xgBoostMl", "lightGbmMl", "catBoostMl")]
        + ["catBoostMinChildWeight", "catBoostMlMinChildWeight"])

    # 5. the fixed design: eight points by default, the same on every call, every value on its knob's grid, each knob
    #    spread over its range (a Latin hypercube), the same configurations for the three libraries where the
    #    ranges coincide
    assert trials_for("XGBoost", "lotto") == DEFAULT_TRIALS == 8 and trials_for("XGBoost", "lotto", 3) == 3
    saved_table = dict(TRIALS)
    TRIALS.update({"CatBoost": 4, ("CatBoost", "keno"): 2})
    try:
        assert trials_for("CatBoost", "lotto") == 4 and trials_for("CatBoost", "keno") == 2 and trials_for("XGBoost", "keno") == 8 \
            and trials_for("CatBoost", "keno", 12) == 12, "a row's own count, a row's own on one game, -t over both"
    finally:
        TRIALS.clear()
        TRIALS.update(saved_table)
    points = design_points("xgBoost", "lotto", 8)
    assert points == design_points("xgBoost", "lotto", 8) and len(points) == 8
    assert sorted(p["xgBoostPreviousDraws"] for p in points) == [2, 6, 10, 14, 17, 21, 25, 29], [p["xgBoostPreviousDraws"] for p in points]
    assert sorted(p["xgBoostEstimators"] for p in points) == [100, 100, 150, 200, 200, 250, 300, 300]
    assert sorted(p["xgBoostMaxdepth"] for p in design_points("xgBoost", "pick3", 8)) == list(range(3, 11)), "3-10: each depth once"
    rates = sorted(p["xgBoostLearningRate"] for p in points)
    assert 0.01 < rates[0] < 0.0134 and 0.075 < rates[-1] < 0.1 and all(1.25 < b_ / a_ < 1.42 for a_, b_ in zip(rates, rates[1:])), rates
    assert all(p["xgBoostMinChildWeight"] == p["xgBoostSubsample"] == p["xgBoostRegLambda"] == 1.0 for p in points)
    for name, strategy in STRATEGIES.items():
        prefix = strategy["objective"].prefix
        for game in GAME_CONFIG:
            if strategy.get("games") and game not in strategy["games"]:
                continue
            knobs = {knob["key"]: knob for knob in row_space(prefix, game)}
            for point in design_points(prefix, game, 16):
                assert set(point) == set(knobs), (name, game)
                for key_, value in point.items():
                    knob_distribution(knobs[key_])            # a distribution Optuna takes ...
                    assert knob_distribution(knobs[key_])._contains(knob_distribution(knobs[key_]).to_internal_repr(value)), (key_, value)
    unprefixed = lambda prefix, game, n: [{k[len(prefix):]: v for k, v in p.items()} for p in design_points(prefix, game, n)]
    shared = lambda rows: [{k: v for k, v in p.items() if k not in ("MinChildWeight", "LearningRate")} for p in rows]
    assert shared(unprefixed("xgBoost", "lotto", 8)) == shared(unprefixed("catBoostMl", "lotto", 8)) == shared(unprefixed("lightGbm", "lotto", 8)), \
        "one set of configurations for a game's six rows, the rate apart (2026-12-28): each row's own range, the same place in it"
    assert unprefixed("xgBoost", "keno", 8) == unprefixed("lightGbm", "keno", 8)
    #    keno's design holds no point any more in those corners (two of its eight had depth 1)
    assert all(p[f"{q}Maxdepth"] >= 2 for q in ("xgBoost", "lightGbm", "catBoost") for p in design_points(q, "keno", 16)) \
        and all(p["catBoostMlEstimators"] * p["catBoostMlLearningRate"] >= 3 for p in design_points("catBoostMl", "keno", 16))
    #    more trials go on into the next block, fewer take the first points; a run's own --ranges move the design
    assert design_points("xgBoost", "lotto", 12)[:8] == points and design_points("xgBoost", "lotto", 3) == points[:3]
    later = design_points("xgBoost", "lotto", 16)[8:]
    assert len({p["xgBoostPreviousDraws"] // 4 for p in later}) >= 7 and all(p not in points for p in later)
    ranged = design_points("xgBoost", "lotto", 8, sranges.parse("xgBoostEstimators,150,200,xgBoostSubsample,0.5,1.0"))
    assert {p["xgBoostEstimators"] for p in ranged} == {150, 200} and len({p["xgBoostSubsample"] for p in ranged}) == 8 \
        and all(0.5 <= p["xgBoostSubsample"] <= 1.0 for p in ranged), ranged
    #    keno: four points with each mode, and the four softmax points take the four quarters of the temperature
    kenoPoints = design_points("lightGbmMl", "keno", 8)
    softmax = sorted(p["lightGbmMlSubsetTemperature"] for p in kenoPoints if p["lightGbmMlSubsetMode"] == "softmax")
    quarter = lambda t: int(4 * math.log(t / 0.02) / math.log(0.3 / 0.02))
    assert len(softmax) == 4 and [quarter(t) for t in softmax] == [0, 1, 2, 3] and all(p["lightGbmMlForceNested"] is False for p in kenoPoints), softmax
    #    the seed: no pair of the searched knobs runs along another in the first block
    def rank_correlation(a_, b_):
        ra, rb = [sorted(a_).index(v) for v in a_], [sorted(b_).index(v) for v in b_]
        return 1 - 6 * sum((x - y) ** 2 for x, y in zip(ra, rb)) / (8 * 63)
    columns = {suffix: [design_coordinate(suffix, i) for i in range(8)] for suffix in DESIGN_SEARCHED}
    assert all(sorted(int(8 * u) for u in column) == list(range(8)) for column in columns.values()), "each stratum once per knob"
    worst = max(abs(rank_correlation(columns[a_], columns[b_])) for i, a_ in enumerate(DESIGN_SEARCHED) for b_ in DESIGN_SEARCHED[i + 1:])
    assert worst <= 0.3, worst

    #    the refit block of a window, one rule for the gate and for a backtest (2026-12-28), and what the record of the
    #    backtests asks for reaches the model
    assert [refit_block(days) for days in (1, 31, 35, 36, 90, 360)] == [7, 7, 7, 8, 18, 72] and REFIT_ANCHORED is False

    # 6. the points reach a study queued, not sampled: a sampler that refuses to be asked, the objective's own
    #    suggest calls under the run's ranges - the trials' parameters are the design's, in order
    class NoSampler(optuna.samplers.BaseSampler):
        def infer_relative_search_space(self, study, trial):
            return {}
        def sample_relative(self, study, trial, search_space):
            return {}
        def sample_independent(self, study, trial, name, distribution):
            raise AssertionError(f"{name} was sampled")

    verbosity = optuna.logging.get_verbosity()
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    module = globals()
    saved = {key: module[key] for key in ("Backtester", "DataLoader", "LOCKBOX", "BUDGET_TAG")}
    try:
        for prefix, game in (("lightGbmMl", "keno"), ("catBoost", "pick3"), ("xgBoost", "lotto")):
            study = optuna.create_study(direction="maximize", sampler=NoSampler())
            wanted = design_points(prefix, game, 8)
            assert enqueue_design(study, wanted) == 8
            ranged_suggest = sranges.with_ranges(lambda trial: suggest_boosting_params(trial, prefix, game), row_ranges(prefix, game))
            got = []
            for _ in range(8):
                trial = study.ask()
                got.append(ranged_suggest(trial))
                assert trial.user_attrs["design"]["point"] == len(got) - 1 and trial.user_attrs["design"]["of"] == 8
                study.tell(trial, 0.0)
            assert got == wanted, (prefix, game)
            try:
                ranged_suggest(study.ask())
                raise RuntimeError("a ninth trial would have been sampled without a word")
            except AssertionError:
                pass
        #    a point the runner stopped under memory pressure is queued again (2026-12-23; until then its replacement
        #    was a sampled trial) - not one the cost gate skipped, that ran out of its budget or that the pruner stopped
        with tempfile.TemporaryDirectory() as scratch:
            url = f"sqlite:///{os.path.join(scratch, 'db.sqlite3')}"
            wanted = design_points("lightGbmMl", "keno", 5)
            suggest = sranges.with_ranges(lambda trial: suggest_boosting_params(trial, "lightGbmMl", "keno"), row_ranges("lightGbmMl", "keno"))
            study = open_study("keno_LightGBMMultiLabel", url, quiet=True)
            enqueue_design(study, wanted)
            for mark in (None, "skipped", "timeout", "pruned_early", "scored"):
                trial = study.ask()
                suggest(trial)
                if mark == "scored":
                    study.tell(trial, 1.0)
                    continue
                if mark:
                    trial.set_user_attr(mark, True)
                study.tell(trial, state=optuna.trial.TrialState.PRUNED)
            with contextlib.redirect_stdout(io.StringIO()) as said:
                assert requeue_stopped("keno_LightGBMMultiLabel", url, set()) == 1 == len(study.get_trials(states=(optuna.trial.TrialState.WAITING,)))
            assert "design point 0" in said.getvalue() and "SubsetMode" in said.getvalue(), said.getvalue()
            trial = study.ask()
            assert suggest(trial) == wanted[0] and trial.user_attrs["design"] == {"point": 0, "of": 5, "seed": DESIGN_SEED, "block": DESIGN_BLOCK, "again": 1}, trial.user_attrs
        #    a stopped run's waiting points are failed, not run first
        study = optuna.create_study(direction="maximize", storage=optuna.storages.InMemoryStorage(), sampler=NoSampler())
        enqueue_design(study, design_points("xgBoost", "lotto", 2))
        assert drop_waiting(study) == 2 and drop_waiting(study) == 0
        enqueue_design(study, design_points("xgBoost", "pick3", 1))
        assert study.ask().number == 2 and [t.state.name for t in study.get_trials()[:2]] == ["FAIL", "FAIL"]

        # 7. the gate's references under the new space (a FixedTrial through the objective, a stub Backtester that
        #    records the model): served values outside the new ranges and lists are scored as they are, a key the
        #    row does not read is not asked for, and a design point skipped by the cost gate counts as a trial
        seen = {}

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
                seen["model"] = model
            def backtest(self, start_index=0, end_index=None, **kwargs):
                seen["subsets"] = kwargs.get("generate_subsets")
                return [{"index": i, "actual": [1, 2, 3, 4, 5], f"{self.name}_hits": 1 + i % 2} for i in range(start_index, end_index)]
            def summarize(self, results):
                return {"models": {self.name: {"days": len(results)}}}

        module["Backtester"], module["DataLoader"], module["LOCKBOX"] = StubBacktester, StubLoader, None
        served = {"lightGbmMlEstimators": 10, "lightGbmMlLearningRate": 0.9, "lightGbmMlMaxdepth": 9, "lightGbmMlPreviousDraws": 44,
                  "lightGbmMlForceNested": True, "lightGbmMlSubsample": 0.61, "lightGbmMlColsampleByTree": 0.7,
                  "lightGbmMlMinChildWeight": 6.4, "lightGbmMlRegLambda": 7.5, "lightGbmMlSubsetMode": "softmax",
                  "lightGbmMlSubsetTemperature": 1.725}
        objective = sranges.with_ranges(STRATEGIES["LightGBMMultiLabel"]["objective"], row_ranges("lightGbmMl", "keno"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fixed = optuna.trial.FixedTrial(dict(served))
            objective(fixed, "keno", "/nonexistent", GAME_CONFIG["keno"], 30, None)   # the stub has no profit rows: the score is not the point
        model = seen["model"]
        assert seen["subsets"] == KENO_SUBSET_VALUES, seen["subsets"]
        assert (model.n_estimators, model.max_depth, model.n_previous_draws, model.force_nested, model.subset_selection_mode) == (10, 9, 44, True, "softmax") \
            and model.min_child_weight == 6.4 and model.subsample == 0.61 and model.subset_temperature == 1.725 and model.learning_rate == 0.9, vars(model)
        assert set(fixed.params) == set(served), "the gate's param names are the row's own space on keno"
        #    the best trial of a keno run in "top" mode still names the temperature: an incumbent served in softmax
        #    mode is scored on the challenger's names, and would be unscorable without the key
        assert all("lightGbmMlSubsetTemperature" in p for p in kenoPoints)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lottoFixed = optuna.trial.FixedTrial({"xgBoostMlEstimators": 200, "xgBoostMlLearningRate": 0.1, "xgBoostMlMaxdepth": 3,
                                                  "xgBoostMlPreviousDraws": 11, "xgBoostMlSubsample": 1.0, "xgBoostMlColsampleByTree": 1.0,
                                                  "xgBoostMlMinChildWeight": 5.33, "xgBoostMlRegLambda": 1.0})
            STRATEGIES["XGBoostMultiLabel"]["objective"](lottoFixed, "lotto", "/nonexistent", GAME_CONFIG["lotto"], 30, None)
        assert seen["model"].min_child_weight == 5.33 and seen["subsets"] == [] and "xgBoostMlTopK" not in lottoFixed.params
        #    the cost gate: a costlier design point after a timeout is pruned and counted; a trial that is no point
        #    of the design is not (queued here without the design's mark, 2026-12-23: a sampled one was cheaper than
        #    the timeout in about one run of forty, and the check then failed on nothing)
        module["BUDGET_TAG"] = "self-check"
        study = optuna.create_study(direction="maximize")
        cheapest = min(design_points("xgBoost", "lotto", 8), key=lambda p: fit_cost("xgBoost", p))
        costliest = max(design_points("xgBoost", "lotto", 8), key=lambda p: fit_cost("xgBoost", p))
        study.add_trial(optuna.trial.create_trial(
            state=optuna.trial.TrialState.PRUNED, params=cheapest,
            distributions={knob["key"]: knob_distribution(knob) for knob in row_space("xgBoost", "lotto")},
            user_attrs={"timeout": True, "budget_tag": "self-check", "fit_cost": fit_cost("xgBoost", cheapest)}))
        enqueue_design(study, design_points("xgBoost", "lotto", 1))
        study.enqueue_trial(dict(costliest))
        for designed in (True, False):
            runner._LAST_TRIAL_SKIPPED = False
            trial = study.ask()
            try:
                STRATEGIES["XGBoost"]["objective"](trial, "lotto", "/nonexistent", GAME_CONFIG["lotto"], 30, None)
                raise RuntimeError("the cost gate let a costlier trial through")
            except optuna.TrialPruned:
                pass
            assert bool(trial.user_attrs.get("design")) is designed and runner._LAST_TRIAL_SKIPPED is (not designed), designed
        runner._LAST_TRIAL_SKIPPED = False

        #    the pruner's stop is marked as its own (--prune-percentile 75)
        class Pruned:
            user_attrs = {}
            def report(self, value, step):
                pass
            def should_prune(self):
                return True
            def set_user_attr(self, key, value):
                self.user_attrs[key] = value

        class CallingBacktester(StubBacktester):
            def backtest(self, progress_callback=None, **kwargs):
                progress_callback(1, [{"index": 0, "actual": [1, 2, 3, 4, 5], f"{self.name}_hits": 1}])

        module["Backtester"] = CallingBacktester
        try:
            run_backtest("xgboost", None, "lotto", "/nonexistent", GAME_CONFIG["lotto"], [], 30, None, trial=Pruned())
            raise RuntimeError("the pruner's stop did not stop the trial")
        except optuna.TrialPruned:
            assert Pruned.user_attrs == {"pruned_early": True}
        module["Backtester"] = StubBacktester

        # 8. history: every study of a run starts fresh; --continue-history keeps it, except a study whose stored
        #    trials cannot take the run's ranges (a study of the 0.05-2.0 linear temperature, an open ForceNested)
        from datetime import timezone
        now = datetime(2026, 12, 22, 12, 0, 0, tzinfo=timezone.utc)
        assert run_history(None, False, now) == {"": "20261222T120000Z"} and run_history(None, True, now) is None
        assert run_history({"": "20270101T000000Z", "XGBoost": "20261201T000000Z"}, False, now) == {"": "20270101T000000Z", "XGBoost": "20261201T000000Z"}
        assert run_history({"XGBoost": "20261201T000000Z"}, True, now) == {"XGBoost": "20261201T000000Z"}
        assert study_history(None, None) is None and study_history(None, "x: y", now) == {"": "20261222T120000Z"}
        with tempfile.TemporaryDirectory() as scratch:
            storage = f"sqlite:///{os.path.join(scratch, 'db.sqlite3')}"

            def old_trial(trial):
                trial.suggest_int("lightGbmMlEstimators", 10, 300, step=10)
                trial.suggest_categorical("lightGbmMlForceNested", [True, False])
                trial.suggest_float("lightGbmMlSubsetTemperature", 0.05, 2.0)
                trial.suggest_float("lightGbmMlRegLambda", 0.1, 10.0, log=True)
                return 0.0

            def lotto_trial(trial):
                trial.suggest_int("xgBoostEstimators", 10, 300, step=10)
                trial.suggest_float("xgBoostLearningRate", 0.01, 1.0, log=True)
                trial.suggest_float("xgBoostSubsample", 0.5, 1.0)
                trial.suggest_float("xgBoostRegLambda", 0.1, 10.0, log=True)
                trial.suggest_int("xgBoostTopK", 1, 30)
                return 0.0

            open_study("keno_LightGBMMultiLabel", storage, quiet=True).optimize(old_trial, n_trials=3)
            open_study("lotto_XGBoost", storage, quiet=True).optimize(lotto_trial, n_trials=3)
            assert stored_conflict("nope_XGBoost", storage, row_space("xgBoost", "lotto")) is None, "no study: nothing to conflict with"
            assert stored_conflict("lotto_XGBoost", storage, row_space("xgBoost", "lotto")) is None, \
                "a narrower range, another step, a one-value range: a stored study takes them"
            #    ... unless they scored another ticket (2026-12-28): a set game's per-position rows start fresh even
            #    with --continue-history; pick3's ticket and the multi-label rows' did not change
            assert (ticket_read("xgBoost", "lotto"), ticket_read("catBoost", "keno")) == ("inclusion", "inclusion") \
                and ticket_read("xgBoost", "pick3") is ticket_read("lightGbm", "jokerplus") is ticket_read("xgBoostMl", "lotto") is None
            assert "earlier ticket" in stored_conflict("lotto_XGBoost", storage, row_space("xgBoost", "lotto"), ticket_read("xgBoost", "lotto"))
            stamped = open_study("euromillions_XGBoost", storage, quiet=True)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                stamped.optimize(lambda trial: STRATEGIES["XGBoost"]["objective"](trial, "euromillions", "/nonexistent", GAME_CONFIG["euromillions"], 30, None), n_trials=1)
            assert stamped.trials[0].user_attrs.get("ticket") == "inclusion" \
                and stored_conflict("euromillions_XGBoost", storage, row_space("xgBoost", "euromillions"), "inclusion") is None, stamped.trials[0].user_attrs
            conflict = stored_conflict("keno_LightGBMMultiLabel", storage, row_space("lightGbmMl", "keno"))
            assert conflict and ("ForceNested" in conflict or "SubsetTemperature" in conflict), conflict
            #    without the fresh start the design's first trial fails on its first changed knob ...
            study = open_study("keno_LightGBMMultiLabel", storage, quiet=True)
            enqueue_design(study, design_points("lightGbmMl", "keno", 1))
            ranged_suggest = sranges.with_ranges(lambda trial: suggest_boosting_params(trial, "lightGbmMl", "keno"), row_ranges("lightGbmMl", "keno"))
            try:
                ranged_suggest(study.ask())
                raise RuntimeError("Optuna took a changed scale in a stored study")
            except ValueError:
                pass
            #    ... and with it (what a default run does to every study) the old trials are archived and the design runs
            info = sarchive.ensure("keno_LightGBMMultiLabel", storage, study_history(run_history(None, True, now), conflict, now),
                                   tuner="boost", game="keno", row="LightGBMMultiLabel", log=None)
            assert info["archivedTrials"] == 4 and info["archive"] and os.path.exists(os.path.join(scratch, sarchive.ARCHIVE_DIR, info["archive"])), info
            study = open_study("keno_LightGBMMultiLabel", storage, quiet=True)
            assert not study.get_trials() and stored_conflict("keno_LightGBMMultiLabel", storage, row_space("lightGbmMl", "keno")) is None
            enqueue_design(study, design_points("lightGbmMl", "keno", 2))
            assert [ranged_suggest(study.ask()) for _ in range(2)] == design_points("lightGbmMl", "keno", 2)
            again = sarchive.ensure("keno_LightGBMMultiLabel", storage, run_history(None, False, datetime(2026, 12, 29, tzinfo=timezone.utc)),
                                    tuner="boost", game="keno", row="LightGBMMultiLabel", log=None)
            assert again and again["archivedTrials"] == 2, "the next default run starts the study fresh again"
    finally:
        for key_, value in saved.items():
            module[key_] = value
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
            help='The challenger must also win by this many standard errors of the day-by-day difference with what it '
                 'is compared to, on top of the allowance for being the best of the run\'s trials (src/TuningGate.py, '
                 '22 Dec 2026); the larger of the two margins applies. Default 1 (13 Oct 2026); 0 = off.')
        parser.add_argument(
            '--no-gate', action='store_true',
            help='Write this run\'s best trial without comparing it to what is served. Never the '
                 'study\'s all-time best any more: that is how one lucky window locked itself in.')
        parser.add_argument(
            '-t', '--trials', type=int, default=None,
            help='Trials per study and run: the first N points of the fixed design (design_points). Default: the '
                 'row\'s count in the tuner\'s table (TRIALS, else %d; 15 sampled trials until 22 Dec 2026). A '
                 'point the cost gate skips as a predicted timeout counts.' % DEFAULT_TRIALS)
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
                 '75 = the bottom quartile is stopped (25, the default until 26 Oct 2026, stopped all but the top '
                 'quarter). Default 0 = no pruning (22 Dec 2026): a run scores every point of its fixed design.')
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

        # History (2026-12-22, src/StudyArchive.py): --fresh / --history-from - continue the studies (default)
        # or archive and remove their trials first
        sarchive.add_arguments(parser)
        parser.add_argument(
            '--continue-history', action='store_true',
            help='Keep the studies\' earlier trials. Default (22 Dec 2026): every study of a run starts fresh - its '
                 'trials are archived (data/hyperoptArchive/) and removed first; a run scores a fixed design, so '
                 'nothing reads them. A study whose stored trials cannot take this run\'s ranges (a changed scale '
                 'or list) starts fresh even with this.')

        args = parser.parse_args()

        print_intro()

        current_year = datetime.now().year
        print("Current Year:", current_year)

        daysToRebuild = int(args.days)
        TRIAL_TIMEOUT_SECONDS = int(args.trial_timeout)
        # every study of a run starts fresh unless --continue-history (run_history, 2026-12-22)
        ASKED_HISTORY = sarchive.asked(args)
        RUN_HISTORY = run_history(ASKED_HISTORY, args.continue_history)
        print("History: the earlier trials are kept (--continue-history), except in a study whose stored trials "
              "cannot take this run's ranges" if args.continue_history
              else "History: every study of this run starts fresh - its earlier trials are archived and removed first")
        CATBOOST_BORDER_COUNT = int(args.catboost_border_count)
        REFIT_EVERY = max(1, int(args.refit_every)) if args.refit_every is not None \
            else refit_block(daysToRebuild)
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
        ASKED_RANGES = sranges.parse(args.ranges, args.choices)
        STUDY_TAG = args.study_tag or None
        sranges.study_name("check", STUDY_TAG)
        if ASKED_RANGES:
            print(f"Search ranges of this run: {sranges.describe(ASKED_RANGES)}")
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

                # the game's new draws; the block is src/DataFetcher.tuner_fetch since 20 Dec 2026, under the chain's self-check
                tuner_fetch(dataFetcher, dataset_name, dataPath)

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
                    # this study's trials (the table, or -t) and the ranges laid over its suggest calls: the row's
                    # default --choices on this game, then the run's own (2026-12-22)
                    n_trials = trials_for(strategy_name, dataset_name, args.trials)
                    RANGES = row_ranges(strategy["objective"].prefix, dataset_name, ASKED_RANGES)
                    designPoints = design_points(strategy["objective"].prefix, dataset_name, n_trials, ASKED_RANGES)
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
                        # History (2026-12-22): every study of a run starts fresh (run_history) - the study is
                        # archived and removed before it is opened; a run that keeps its history still does so for
                        # a study whose stored trials cannot take this run's ranges (stored_conflict)
                        conflict = stored_conflict(studyName, optunaDatabase,
                                                   row_space(strategy["objective"].prefix, dataset_name, ASKED_RANGES),
                                                   ticket_read(strategy["objective"].prefix, dataset_name)) \
                            if args.continue_history else None
                        if conflict:
                            print(f"{studyName}: its stored trials cannot take this run's ranges ({conflict}) - "
                                  f"the study starts fresh")
                        HISTORY = study_history(RUN_HISTORY, conflict)
                        sarchive.ensure(studyName, optunaDatabase, HISTORY, tuner="boost", game=dataset_name,
                                        row=strategy_name, tag=STUDY_TAG, result_file=RESULT_FILE)
                        study = open_study(studyName, optunaDatabase, parallel=parallel)
                        fail_stale_running_trials(study)
                        # Trials that exist before this run - the gate compares
                        # only what this run adds (TuningGate.run_trials), and so
                        # does the pruner (CheckpointPruner's first_trial).
                        drop_waiting(study)
                        known_trials = {t.number for t in study.get_trials(deepcopy=False)}
                        first_trial = max(known_trials) + 1 if known_trials else 0
                        # The run's trials are the fixed design's points, queued before the first trial starts
                        # (2026-12-22): the same points every run, nothing sampled.
                        enqueue_design(study, designPoints)
                        print(f"{studyName}: {len(designPoints)} points of the fixed design queued (seed {DESIGN_SEED})")
                        pruner_factory = lambda days=pruneDays, first=first_trial: boost_pruner(days, first)

                        # the run's own search ranges (--ranges), laid over the objective's suggest calls
                        objective = lambda trial, strategy=strategy, dataset_name=dataset_name, dataPath=dataPath, \
                                           game_cfg=game_cfg, RANGES=RANGES: sranges.with_ranges(strategy["objective"], RANGES)(
                            trial, dataset_name, dataPath, game_cfg, daysToRebuild, years_back)

                        # the page's progress after every finished trial (HyperoptRunner's on_trial_done, coordinator)
                        def reportTrials(studyName=studyName, known_trials=known_trials):
                            tres.safe_write_result(RESULT_FILE, studyName,
                                                   progress=study_progress(studyName, optunaDatabase, known_trials))

                        # A design point the runner stopped under memory pressure (XGBoost and LightGBM run three
                        # trials side by side) is this run's next trial again, not a sampled one in its place (2026-12-23)
                        def afterTrial(studyName=studyName, known_trials=known_trials, parallel=parallel):
                            requeue_stopped(studyName, optunaDatabase, known_trials, parallel)
                            if RESULT_FILE:
                                reportTrials()

                        if RESULT_FILE:
                            reportTrials()
                        optimize_study(studyName, optunaDatabase,
                                       trial_objective(objective) if RESULT_FILE else objective, n_trials,
                                       parallel=parallel,
                                       pruner_factory=pruner_factory,
                                       expected_trial_gb=0.3 + 0.5 * plan_workers(daysToRebuild)[2],
                                       memory_reserve_gb=MEMORY_RESERVE_GB,
                                       on_trial_done=afterTrial)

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
                            variety_rule=tres.variety_rule(VARIETY_LINE, "draws") if varietyRows else None,
                            # the margin's selection term (src/TuningGate.py, 2026-12-22): the challenger is the
                            # best of this run's design points; the row's name finds its record of the run before
                            n_trials=len(designPoints), row=display_name)
                        print(outcome["summary"])
                        # what the record's scores are of (2026-12-28), so a backtest is only set beside a gate that
                        # refitted as often and read the same ticket (RunBacktest.gate_of, the Backtests page)
                        outcome["record"]["refit_every"] = REFIT_EVERY
                        outcome["record"]["ticket"] = ticket_read(prefix, dataset_name)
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
                # the keys no boosting row reads on this game, left by the runs that searched all twelve (2026-12-23)
                unreadKeys = prune_unread_keys(existingData, dataset_name)
                if unreadKeys:
                    print(f"Dropped {len(unreadKeys)} boosting key(s) no row reads on {dataset_name} from "
                          f"bestParams_{dataset_name}.json: {', '.join(unreadKeys)}")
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
