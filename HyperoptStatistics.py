import os, argparse, json, sys, copy, time
# Pin the BLAS/OpenMP pools before numpy is imported: every Backtester worker
# otherwise inherits a 16-thread OpenBLAS pool whose spin-waiting was measured
# (HyperoptBoost) at ~10 cores of pure overhead per single-threaded fit.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import optuna
import joblib
from art import text2art
from datetime import datetime

from src.Backtester import Backtester, BacktestTimeout
from src.DataLoader import DataLoader
from src.HyperoptRunner import (open_study, fail_stale_running_trials, has_completed_trials, optimize_study,
                                install_sigterm_handler, design_points, design_stop, design_signature, enqueue_design,
                                fail_waiting_trials, stored_trials_fit)
from src.Markov import Markov
from src.MarkovMonteCarlo import MarkovMonteCarlo
from src.MarkovBayesian import MarkovBayesian
from src.MarkovBayesianEnhanched import MarkovBayesianEnhanced
from src.PoissonMonteCarlo import PoissonMonteCarlo, WINDOW_KEY as POISSON_WINDOW_KEY, DEFAULT_RECENT_DRAWS as POISSON_WINDOW
from src.PoissonMarkov import PoissonMarkov
from src.LaplaceMonteCarlo import LaplaceMonteCarlo
from src.HybridStatisticalModel import HybridStatisticalModel
from src.MultiPick import in_score_order
from src.RowVariants import stash_scores
from src.VoteRows import voting_rows, vote_ranks, weight_scores
from src.ModelFactory import BASE_MODEL_NAMES, build_models, prepare_foundation_scores
from src.BoostingBase import data_fingerprint
from src.MarketModels import GARCH_NAME, HMM_NAME, LOG_FLOOR, MARKET_DEFAULTS, build_market_models
from src.TuningScore import score_rows, score_bets_by_day, attrs_for_trial, describe
from src.TuningGate import challenge, make_defaults, prune_keno_flags, evaluate_reference
import src.TuningResult as tres
import src.SearchRanges as sranges
import src.StudyArchive as sarchive
from src.Lockbox import (load_or_warn as load_lockbox, split_rows as lockbox_split, window_counts as lockbox_window,
                         describe as describe_lockbox, describe_withheld as describe_lockbox_withheld)
from src.Command import Command
from src.Helpers import Helpers, MARKET_GAMES
from src.DataFetcher import DataFetcher, tuner_fetch

command = Command()
helpers = Helpers()
dataFetcher = DataFetcher()

LOCK_FILE = os.path.join(os.getcwd(), "process.lock")

# Real per-game number ranges (see test data inspection) - needed so the
# Backtester's data-loader Markov instance and baselines use the actual game
# range instead of Markov's default (1-80). Keno has drawn 20 of 1-70 since
# 9 March 2008 (the 58 draws of 2 January-8 March 2008 are the earlier 1-80
# game, 56 of them with numbers above 70; src/ControlHistories drops them
# from the control histories; HyperoptBoost.py mirrors this table); until 5 Oct 2026
# it stood here as 1-80, Markov's default, which gave the synthetic control,
# the Q2 window features and the meta-learner tables ten numbers the real
# game never draws (README "Null controls", 5 Oct 2026).
GAME_CONFIG = {
    # Euromillions has 2 trailing star columns; EuroDreams/VikingLotto have 1
    # (dream number / super viking) - see Helpers.run_model_with_special_column.
    "euromillions": {"min": 1, "max": 50, "draw_size": 5, "skip_last_columns": 0, "special_column_count": 2},
    "lotto":        {"min": 1, "max": 45, "draw_size": 6, "skip_last_columns": 1, "special_column_count": 0},
    "eurodreams":   {"min": 1, "max": 40, "draw_size": 6, "skip_last_columns": 0, "special_column_count": 1},
    "keno":         {"min": 1, "max": 70, "draw_size": 20, "skip_last_columns": 0, "special_column_count": 0},
    "pick3":        {"min": 0, "max": 9, "draw_size": 3, "skip_last_columns": 0, "special_column_count": 0},
    # The market games (README roadmap item 4, src/MarketGame.py): one slot per
    # instrument of the frozen universe (5 coins, 5 shares), the digit is the
    # next day's return bin 0..9 - positional like pick3, scored on exact slot
    # hits, no payout table (the euro P&L is settled by the markets track).
    "crypto":       {"min": 0, "max": 9, "draw_size": 5, "skip_last_columns": 0, "special_column_count": 0},
    "shares":       {"min": 0, "max": 9, "draw_size": 5, "skip_last_columns": 0, "special_column_count": 0},
    # The week games (README item 4, M5): the same slots, one draw per ISO week;
    # in the tuners and the controls since 8 Oct 2026 (the quantum tuner skips
    # them by default - see HyperoptQuantum.py).
    "cryptoweek":   {"min": 0, "max": 9, "draw_size": 5, "skip_last_columns": 0, "special_column_count": 0},
    "sharesweek":   {"min": 0, "max": 9, "draw_size": 5, "skip_last_columns": 0, "special_column_count": 0},
    "vikinglotto":  {"min": 1, "max": 48, "draw_size": 6, "skip_last_columns": 0, "special_column_count": 1},
    # Joker+: six digits 0-9 drawn WITH replacement in a fixed order (a
    # positional game like pick3, see Helpers.is_positional_game) plus one
    # trailing zodiac column - a 12-sign special column stored as its 0..11
    # code (Helpers.encode_zodiac), modeled independently like the
    # Euromillions stars. skip_last_columns stays 0 so the sign is present
    # for the special-column split; draw_size counts the digits only.
    "jokerplus":    {"min": 0, "max": 9, "draw_size": 6, "skip_last_columns": 0, "special_column_count": 1},
}

# The month games (src/MarketGame.py, 18 Nov 2026), tuned BY HAND ONLY (decided 1 Dec 2026): a run that names one
# with -g - the Hyperopts page - tunes it, and a backtest can walk it; a run without -g (the weekend chain) and
# everything else that reads GAME_CONFIG (the controls, the meta-learners, the other tuners) leave them alone. They
# have about 50 (crypto) and 110 (shares) draws in all: a weekly tune on that would mostly fit noise.
BY_HAND_GAME_CONFIG = {
    "cryptomonth":  {"min": 0, "max": 9, "draw_size": 5, "skip_last_columns": 0, "special_column_count": 0},
    "sharesmonth":  {"min": 0, "max": 9, "draw_size": 5, "skip_last_columns": 0, "special_column_count": 0},
}
ALL_GAME_CONFIG = {**GAME_CONFIG, **BY_HAND_GAME_CONFIG}
# A game with so short a history keeps this many draws before the first backtested one: asked for more draws than
# that leaves, the window is what is left (window_draws) - a draw fitted on a handful of months is not a test.
MIN_FIT_DRAWS = 24


def window_draws(game, total_rows, days_to_rebuild):
    """The newest draws a backtest walks: days_to_rebuild; for a month game at most total_rows - MIN_FIT_DRAWS."""
    if any(name in str(game or "").lower() for name in BY_HAND_GAME_CONFIG):
        return max(0, min(int(days_to_rebuild), total_rows - MIN_FIT_DRAWS))
    return days_to_rebuild


KENO_SUBSET_VALUES = [5, 6, 7, 8, 9, 10]

# Games with a real payout table (Helpers.keno_ticket_profit /
# pick3_ticket_profit / jokerplus_ticket_profit): the Backtester computes
# profit rows for them, so their tuning objective is profit_per_bet instead
# of avg hits (see score_from_summary).
PAYOUT_GAMES = ("keno", "pick3", "jokerplus")

# Models with no per-position modeling of their own (they pool number
# frequencies globally across all digit positions) - excluded entirely for
# the positional games (Pick3, Joker+ - Helpers.is_positional_game), matching
# the same disable list Predictor.py uses, since no amount of hyperparameter
# tuning fixes a structurally non-positional model there. The old name stays
# as an alias for anything still importing it.
DISABLED_FOR_POSITIONAL = {"MarkovBayesian", "MarkovBayesianEnhanced", "PoissonMarkov", "HybridStatistical"}
DISABLED_FOR_PICK3 = DISABLED_FOR_POSITIONAL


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
    print("Predictor Hyperopt")
    print("Licence : MIT License")
    print(ascii_art)
    print("Find best parameters for Predictor")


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


# Wall-clock budget per tuning trial (CLI --trial-timeout): a statistical trial
# is seconds, so this only catches a runaway configuration - the Backtester
# terminates its pool and the trial is recorded as PRUNED (see run_backtest).
TRIAL_TIMEOUT_SECONDS = 1200
KENO_DAY_TABLE_REFIT_EVERY = 7   # the keno day table's boosting refit cadence (build_keno_ensemble_day_data)
# The run's shape until 2026-12-22 (15 trials on 90 draws for every row and game), still what TuningControls.py
# reads for its control studies, and DEFAULT_DAYS is still two things that must not move with the tuning windows:
# the window of a row or game the tables below do not name (the month games, a by-hand run), and the cut of the
# keno meta rows' out-of-sample copies - TrainMetaLearner.py fits them on the table days before the newest
# DEFAULT_DAYS draws, and the keno sub-selection step scores exactly those draws (scored_days).
DEFAULT_TRIALS = 15
DEFAULT_DAYS = 90

# --- the default search (decision 2026-12-22, from the review of 61,788 past trials) ---------------------------
# What the record showed for this tuner (73 studies, 14,985 trials, 16 weekends): within a run the spread of the 15
# scores was smaller than one trial's standard error for every lottery row (only the Regime HMM exceeded it), the
# gate replaced 20 of 584 row-weeks, and the replacement rate fell with the trial count the way the maximum of
# noise does (2.1% at 15 trials, 0.6% at 3). The search cannot tell two settings apart on 90 draws. The default is
# therefore: fewer searched settings (a setting that is fixed stays a suggest call with a one-value range, so the
# served value is still scored as it is by the gate and a hand run can still widen it with --ranges), fewer trials,
# more scored draws, and the same points every run.
#
# Trials per row and run: the points of the row's fixed design (src/HyperoptRunner.design_points - the same
# configurations every run, enqueued, never sampled). A row without a searched setting has one point: its one
# configuration is scored once, for the vote weight and the gate's record, and nothing is chosen. -t overrides the
# count for every row of a run (duplicate points are left out, so such a row still runs one).
ROW_TRIALS = {
    "Markov": 8, "MarkovMonteCarlo": 8, "MarkovBayesian": 6, "MarkovBayesianEnhanced": 6, "PoissonMarkov": 2,
    "PoissonMonteCarlo": 1, "LaPlaceMonteCarlo": 1, "HybridStatistical": 1,
    "KenoSubsetTuning": 8, "Garch": 4, "RegimeHmm": 10,
}
# Scored draws per game (the window every trial and gate reference is backtested on; -d overrides it for a run).
# 90 draws left a Lotto setting needing 0.25 hits a draw more than another (31% above chance) to stand two paired
# standard errors apart; the longer windows about halve that. Not lengthened to make up for the lockbox: its days
# inside the window are backtested and not scored, as before (about 296 scored of 360 on the daily games).
SCORED_DAYS = {
    "keno": 360, "pick3": 360, "jokerplus": 360, "crypto": 360, "shares": 360,
    "lotto": 300, "euromillions": 300,
    "eurodreams": 150, "vikinglotto": 150,
    "cryptoweek": 100, "sharesweek": 200,
}


def row_trials(strategy_name):
    """The design points a row is scored on per run (ROW_TRIALS; DEFAULT_TRIALS for a row the table does not name)."""
    return ROW_TRIALS.get(strategy_name, DEFAULT_TRIALS)


def scored_days(strategy_name, dataset_name):
    """
    The backtest window of a row on a game, in draws: SCORED_DAYS, DEFAULT_DAYS for a game it does not name (the
    month games: window_draws shortens it further). KenoSubsetTuning always DEFAULT_DAYS: its meta rows are ranked by
    copies fitted before the newest DEFAULT_DAYS draws, so a longer window would add days none of them may score.
    """
    if strategy_name == "KenoSubsetTuning":
        return DEFAULT_DAYS
    return SCORED_DAYS.get(dataset_name, DEFAULT_DAYS)
# Champion/challenger gate (src/TuningGate.py), set from the CLI in __main__:
# this run's best trial replaces the served parameters only if it beats them
# and the untuned defaults, re-scored on the same window, by GATE_MARGIN.
GATE_ENABLED = True
GATE_MARGIN = 0.0
# ... and by GATE_SE_MARGIN standard errors of its own score (TuningGate.challenge se_margin, 27 Oct 2026; until then
# any gain replaced). Every game here is fair, so no parameter set can predict a draw, and the gaps a run's best of
# 15 trials opens over the references are that null: on 24 Oct 30 of the 73 rows were replaced, every one by less
# than one standard error (median 0.23 SE, largest 0.86 - keno MarkovBayesianEnhanched), four of them on the same
# hit mean as the incumbent, winning on a smaller per-day spread alone. Over the five weekends 26 Sep - 24 Oct one SE
# would have let 4 of about 242 row-weeks through (about 1.7%, all lotto, three of them the 13 Oct era change): about
# one noise replacement per weekly run, the claim this margin makes - not a calibrated test of a best-of-15. It covers
# every strategy of this script: the lottery rows, GARCH and the Regime HMM (on the market log-score; their recent
# gaps were 0.06-0.47 SE, so they will mostly stay put) and KenoSubsetTuning (its own chain step runs this script).
GATE_SE_MARGIN = 1.0
# The revert's margin (TuningGate.challenge revert_margin, 27 Oct 2026): the untuned default is served back whenever
# it scores above the incumbent, by no margin - the default is not picked from trials, so it carries no selection
# luck, and on a game without skill going back to it costs nothing in expectation. Replayed on 26 Sep - 24 Oct under
# the one-SE challenger margin, this revert serves the default back on 6, 4, 4, 7 and 0 rows a weekend - about as
# often as the gate reverted before - where the challenger's margin on the revert too would have left 2, 1, 0, 2, 0.
GATE_REVERT_MARGIN = 0.0
# The lockbox (src/Lockbox.py, lockbox.json), set in __main__ - and by TuningControls.py, whose control histories
# carry the real dates, so its band is scored on the same days. Module global like SERVED_KENO_SUBSETS: the trial
# processes and the gate's reference children inherit it. Its days are backtested (each row is fitted on all
# history before it, as the daily predictor does) but never scored: every value that decides what is served - the
# trials, the gate's re-scores of the served parameters and the defaults, the standard error behind any margin,
# modelScores, the keno subset day table - is on the window's other days (26 Oct 2026; until then this tuner only
# warned, and 22 of lotto's 90 tuning draws were lockbox draws).
LOCKBOX = None

# The Hyperopts page (12 Nov 2026; HyperoptDeepLearning.py is the reference, src/TuningResult.py the shared
# helpers). With --result-file a run also writes each study's state there - running / gate / done / failed, the
# trials done, what is being scored right now (a trial or a gate reference, and its day), and the gate's verdict
# with what it writes and what "Apply this run's best" would write. Without it (the weekly chain) nothing of this is
# written. Module globals like LOCKBOX: the trial processes and the gate's reference children (src/HyperoptRunner
# forks) inherit what the parent set before the fork - the file, the study key, the role being scored.
RESULT_FILE = None
RESULT_KEY = None
CURRENT_ROLE = "trial"      # "trial", or "incumbent"/"default" while the gate re-scores a reference
CURRENT_TRIAL = None        # the trial number being scored (set by trial_objective in the trial's own process)
CURRENT_EVERY_SECONDS = 5.0  # at most one "current" write per process this often (plus the window's last day)
_last_current_write = [0.0]
# The variety rule (11-12 Nov 2026): a candidate that gives the same ticket on VARIETY_LINE or more of its scored
# backtest draws is input-blind - neither written nor served back, and it blocks nothing (TuningGate.challenge
# variety=True). Set in __main__ from --variety-line or config/tuning.json; TuningControls.py and RunBacktest.py,
# which import this module, score with the default line (their records carry the fields, their decisions ignore them).
VARIETY_LINE = tres.DEFAULT_VARIETY_LINE


def variety_applies(dataset_name, proper=False):
    """
    Whether a row's tickets are judged by the variety rule: the lottery games' rows only. Not the market games (12 Nov
    2026): their "ticket" is the next day's return bins of five instruments, and a calm market legitimately gets the
    same bins day after day - repeating there is not blindness to the input. Not the proper (log-score) rows either
    (GARCH, Regime HMM - market rows too): they are judged on their probabilities, not on a ticket.
    """
    return not proper and not helpers.is_market_game(dataset_name)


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
    """
    TuningGate.challenge's default reference scoring (evaluate_reference, a forked child), with the role set in the
    parent before the fork so the child's backtest reports "incumbent"/"default" as what is being scored.
    """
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
    dates = getattr(probe, "dates", [])
    return lockbox_window(dates, window_draws(dataPath, len(dates), days_to_rebuild), LOCKBOX)


def run_backtest(model_name, model, dataset_name, dataPath, game_cfg, subsets, days_to_rebuild, years_back,
                 proper=False):
    """
    Builds a dedicated DataLoader configured with this game's real number
    range (so Backtester's baselines/bookkeeping aren't stuck on Markov's
    defaults), runs `model` through Backtester over the last
    `days_to_rebuild` days, and returns that model's compact summary dict
    (see Backtester.summarize): {"hits_avg", "profit_total", "main": {...},
    "subsets": {...}, "errors": {...}} plus "tuning", the objective of
    src/TuningScore.py (a lower confidence bound over the days, jackpots
    capped) that score_from_summary returns.

    proper=True (the market rows): the Backtester also collects the row's
    per-slot probabilities (collect_scores) and the objective is the lower
    bound of the per-day mean log-score of the bin that happened - the
    proper score MarketRows.py judges these rows by - with the same
    probability floor the rows report under (MarketModels.LOG_FLOOR).

    Backtester reseeds numpy/random per backtested day (see Backtester.py),
    so results are deterministic for a given set of hyperparameters; the
    repeat-and-average the old Process-based pipeline did would return the
    same number, which is why the objective works on the spread over the
    days instead.
    """
    loader = DataLoader()
    loader.setDataPath(dataPath)
    loader.setGameRange(game_cfg["min"], game_cfg["max"])
    loader.setDrawSize(game_cfg["draw_size"])

    numbers, _, _ = loader.load_numbers(skipLastColumns=game_cfg["skip_last_columns"], years_back=years_back)
    total_rows = len(numbers)

    if total_rows == 0:
        return {}

    start_index = max(0, total_rows - window_draws(dataset_name, total_rows, days_to_rebuild))
    if start_index >= total_rows:
        return {}

    backtester = Backtester(loader)
    backtester.add_model(model_name, model)

    # Only Keno/Pick3/Joker+ have a real payout model to score profit with
    # (see Helpers.keno_ticket_profit/pick3_ticket_profit/
    # jokerplus_ticket_profit) - other games fall back to avg hits as the
    # tuning objective. A positional game without a payout table (the
    # market games) must still be NAMED to the Backtester: unnamed, it
    # sorts every ticket and counts set hits, and the slot score below would
    # then judge a sorted ticket against the drawn order.
    has_payout = dataset_name in PAYOUT_GAMES
    positional = helpers.is_positional_game(dataset_name)
    game_param = dataset_name if (has_payout or positional) else None
    # the Hyperopts page's "current" (12 Nov 2026): only with --result-file - without it no callback, as before
    window = total_rows - start_index
    progress_callback = (lambda done, rows: report_current(done, window)) if RESULT_FILE else None

    try:
        results = backtester.backtest(
            progress_callback=progress_callback,
            max_seconds=TRIAL_TIMEOUT_SECONDS,
            start_index=start_index,
            end_index=total_rows,
            generate_subsets=subsets,
            skipLastColumns=game_cfg["skip_last_columns"],
            years_back=years_back,
            include_baselines=False,
            verbose=False,
            game=game_param,
            special_column_count=game_cfg["special_column_count"],
            collect_scores=bool(proper)
        )
    except BacktestTimeout as e:
        print(f"Trial pruned: {e}")
        raise optuna.TrialPruned()

    # The lockbox days were backtested but are not scored (see LOCKBOX): the summary and the objective are the
    # window's other days. The loader's dates are read after the backtest - it reloaded the history it ran on.
    results = withhold_lockbox(results, getattr(loader, "dates", []))
    summary = backtester.summarize(results)
    model_summary = dict(summary.get("models", {}).get(model_name, {}))
    # the variety rule's fields (12 Nov 2026) on the same scored days: one ticket per draw, "<model>_prediction"
    model_summary["tuning"] = score_rows(results, model_name, payout=has_payout, positional=positional, game=dataset_name,
                                         proper=bool(proper), floor=LOG_FLOOR,
                                         variety_line=VARIETY_LINE if variety_applies(dataset_name, proper) else None,
                                         # dates (2026-12-23): the per-day series the gate pairs carries the draws' dates, as
                                         # the boosting tuner's does - an out-of-sample day is counted by its date, never by
                                         # a row index that moves when a missing draw is inserted into the past
                                         dates=list(getattr(loader, "dates", []) or []))
    return model_summary


def score_from_summary(model_summary):
    """
    Optuna objective value: the "tuning" score run_backtest attached
    (src/TuningScore.py - a lower confidence bound over the window's days,
    capped profit per bet where this game has a payout model, slot hits for
    the positional games, hits otherwise). A summary without it (an older
    caller) falls back to the pre-September-2026 value, raw profit_per_bet
    or avg hits: per bet so a trial betting fewer subset sizes is not
    penalised for placing fewer bets, but the number one jackpot-tier payout
    in the window decides (see Backtester.summarize()'s "lucky_strikes").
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


def finish_trial(trial, model_summary):
    """
    score_from_summary plus the diagnostics on the trial (the raw profit per
    bet, the lucky strikes - src/TuningScore.py), so a look at the study
    shows what a value was made of.
    """
    tuning = model_summary.get("tuning") if model_summary else None
    trial.set_user_attr("tuning", attrs_for_trial(tuning))
    print(f"Trial {trial.number}: {describe(tuning)}{describe_variety(tuning)}")
    return score_from_summary(model_summary)


# HybridStatistical's fixed temperature and alpha (2026-12-22): the defaults Predictor.py's template carries
HYBRID_TEMPERATURE = 0.918188590362822
HYBRID_ALPHA = 0.7874157368729954


def suggest_held(trial, name, choices, kept):
    """
    A list knob the default search holds to `kept` (2026-12-22), the way a run's own --choices holds one
    (src/SearchRanges.RangedTrial): the trials pick among the kept values, and
      - a gate reference (a FixedTrial: the served parameters, the defaults, a backtest of what is served) is asked
        with the whole list, so a served value outside the kept ones is scored as it is - a list narrowed in the
        suggest call itself makes FixedTrial refuse it, the incumbent then "could not be scored" and blocks nothing;
      - a run that names the knob with --choices picks from the whole list through its own choices.
    hyperoptSpaces.json (the probe) lists the kept values: what the default search picks from.
    """
    base, named = trial, False
    while isinstance(base, sranges.RangedTrial):
        named = named or isinstance(base._ranges.get(name), sranges.Choices)
        base = base._trial
    if named or isinstance(base, optuna.trial.FixedTrial):
        return trial.suggest_categorical(name, list(choices))
    return trial.suggest_categorical(name, [choice for choice in choices if choice in kept])


# The chain's order per game (2026-12-22), for Markov and MarkovMonteCarlo alike: the orders at which at least 80% of
# the next draw's lookups find a context seen five times or more (last 90 draws, production data). Order 2 reaches
# that on keno, Joker+, crypto and shares, order 3 on pick3 only (91%); on Lotto order 2 has 29%, on the week games
# 8% and 39%. A game the table does not name searches order 1. Not read in a set game's within-draw mode.
MARKOV_MAX_ORDER = {"keno": 2, "jokerplus": 2, "crypto": 2, "shares": 2, "pick3": 3}
# The tickets MarkovMonteCarlo simulates and votes over (2026-12-28): 1,000, and 64,000 on EuroMillions. The vote is
# drawn at random, so two runs of one day give two columns to the trained rows; on EuroMillions' served temperature the
# chain's scores are nearly flat and 1,000 tickets leave two runs correlated at 0.72 (0.99 at 64,000), elsewhere at
# 0.91 or more. 64,000 cost about 0.15 s a day more. The column's scale does not follow the number
# (MarkovMonteCarlo.VOTE_SCALE). A positional game samples its tickets one by one: 64,000 would cost minutes there.
MARKOV_MC_SIMULATIONS = {"euromillions": 64000}
MARKOV_MC_DEFAULT_SIMULATIONS = 1000
# markovAlpha in the within-draw mode, which does not read it (nor the blend mode): one value, so the setting is on
# every trial - the gate builds its references from the best trial's settings - and nothing is searched there.
MARKOV_WITHIN_ALPHA = 0.5
RECENCY_MODES = ["linear", "log", "constant"]
BLEND_MODES = ["linear", "harmonic", "log"]


def markov_order_range(dataset_name):
    """(1, the highest chain order searched on this game)."""
    return 1, MARKOV_MAX_ORDER.get(dataset_name, 1)


def markov_mc_simulations(dataset_name):
    """How many tickets MarkovMonteCarlo simulates on this game (MARKOV_MC_SIMULATIONS)."""
    return MARKOV_MC_SIMULATIONS.get(dataset_name, MARKOV_MC_DEFAULT_SIMULATIONS)


def markov_mc_chain_ranges(dataset_name):
    """{key: (low, high)} of markovMcOrder and markovMcMinOccurences for this game's MarkovMonteCarlo study."""
    return {"markovMcOrder": markov_order_range(dataset_name), "markovMcMinOccurences": (1, 1)}


def objective_markov(trial, dataset_name, dataPath, game_cfg, days_to_rebuild, years_back):
    # Positional games (Pick3, Joker+): digits stay in drawn order and Markov
    # scores whole tickets by pair affinity - see Helpers.is_positional_game.
    #
    # The default search of 2026-12-22 (src/Markov.py was rewritten that day: a set game's ticket is the n best
    # numbers by an untempered per-number score). Probed on that code, ten days a knob:
    #   - markovSoftMaxTemperature and markovPairDecayFactor change no ticket on a set game: positional games only;
    #   - markovMinOccurences is fixed at 1 (it applies to a context's total count since 21 Dec 2026; above 1 it is
    #     a no-op or sends the lookup back to the plain frequencies, and the smoothing shrinks thin contexts anyway);
    #   - markovSmoothingFactor is a pseudo-count and the only shrinkage: log 0.05-5 (0.01-1 linear until then);
    #   - markovRecencyMode keeps its three modes (5-10 of 10 tickets change on the set games), the weight is 1.0;
    #   - markovBlendMode is held to linear, where markovAlpha is read; neither is read in the within-draw mode;
    #   - markovOrder per game (MARKOV_MAX_ORDER).
    is_positional = helpers.is_positional_game(dataset_name)

    model = Markov()
    model.setDataPath(dataPath)
    if is_positional:
        model.setSoftMAxTemperature(trial.suggest_float('markovSoftMaxTemperature', 0.1, 1.0))
    model.setMinOccurrences(trial.suggest_int('markovMinOccurences', 1, 1))
    # Which transition the chain learns (README, 5 Oct 2026): the set games
    # choose between the column definition and the 2025 within-draw one; a
    # positional game has only the column path.
    transition_mode = trial.suggest_categorical('markovTransitionMode', ["column", "within"]) if not is_positional else "column"
    model.setTransitionMode(transition_mode)
    if transition_mode == "within":
        model.setAlpha(trial.suggest_float('markovAlpha', MARKOV_WITHIN_ALPHA, MARKOV_WITHIN_ALPHA))
    else:
        model.setAlpha(trial.suggest_float('markovAlpha', 0.1, 1.0))
    model.setRecencyWeight(trial.suggest_float('markovRecencyWeight', 1.0, 1.0))
    model.setRecencyMode(trial.suggest_categorical('markovRecencyMode', RECENCY_MODES))
    if is_positional:
        model.setPairDecayFactor(trial.suggest_float('markovPairDecayFactor', 0.1, 1.0))
    model.setSmoothingFactor(trial.suggest_float('markovSmoothingFactor', 0.05, 5.0, log=True))
    # markovSubsetSelectionMode is no longer searched (7 Oct 2026): Markov.generate_best_subset was never
    # reading it, and the stored 'softmax' would have sampled the keno subset almost uniformly; the subset is the top k.
    model.setBlendMode(suggest_held(trial, 'markovBlendMode', BLEND_MODES, ["linear"]))
    model.setMarkovOrder(trial.suggest_int('markovOrder', *markov_order_range(dataset_name)))

    model.setSortedPrediction(not is_positional)
    model.setUsePairScoring(is_positional)
    model.setPairScoringWeight(trial.suggest_float('markovPairScoringWeight', 0.1, 2.0) if is_positional else 0.0)

    subsets = []
    if "keno" in dataset_name:
        subsets = served_keno_subsets("markov")
        if subsets is None:
            return float("-inf")

    return finish_trial(trial, run_backtest("markov", model, dataset_name, dataPath, game_cfg, subsets, days_to_rebuild, years_back))


def objective_markov_mc(trial, dataset_name, dataPath, game_cfg, days_to_rebuild, years_back):
    # The same chain rules as Markov (2026-12-22): the minimum fixed at 1, the smoothing on log 0.05-5, the recency
    # weight 1.0, the order per game. The week games' own boxes of 25 Oct 2026 (order 1, a minimum up to 3 and 5) were
    # derived from the per-cell pruning that ended on 21 Dec 2026 and are gone: order 1, minimum 1, like every game
    # MARKOV_MAX_ORDER does not name. The temperature stays on every game: this row votes over tickets sampled with
    # it, set games included. markovMcNumSimulations is fixed per game (markov_mc_simulations; rank correlation with the
    # score -0.01 over 2,220 trials; it sets the vote's noise and its cost). markovMcPairDecayFactor is no longer asked for: nothing
    # reads it here (the base chain never scores pairs), on any game.
    is_positional = helpers.is_positional_game(dataset_name)
    chain = markov_mc_chain_ranges(dataset_name)

    base = Markov()
    base.setDataPath(dataPath)
    base.setSoftMAxTemperature(trial.suggest_float('markovMcSoftMaxTemperature', 0.1, 1.0))
    base.setMinOccurrences(trial.suggest_int('markovMcMinOccurences', *chain['markovMcMinOccurences']))
    base.setAlpha(trial.suggest_float('markovMcAlpha', 0.1, 1.0))
    base.setRecencyWeight(trial.suggest_float('markovMcRecencyWeight', 1.0, 1.0))
    base.setRecencyMode(trial.suggest_categorical('markovMcRecencyMode', RECENCY_MODES))
    base.setSmoothingFactor(trial.suggest_float('markovMcSmoothingFactor', 0.05, 5.0, log=True))
    # suggested even where the range is one value, so a written challenger carries its order
    base.setMarkovOrder(trial.suggest_int('markovMcOrder', *chain['markovMcOrder']))
    base.setSortedPrediction(not is_positional)

    model = MarkovMonteCarlo(base)
    simulations = markov_mc_simulations(dataset_name)
    model.setNumOfSimulations(trial.suggest_int('markovMcNumSimulations', simulations, simulations))

    subsets = []
    if "keno" in dataset_name:
        subsets = served_keno_subsets("markov_mc")
        if subsets is None:
            return float("-inf")

    return finish_trial(trial, run_backtest("markov_mc", model, dataset_name, dataPath, game_cfg, subsets, days_to_rebuild, years_back))


def objective_markov_bayesian(trial, dataset_name, dataPath, game_cfg, days_to_rebuild, years_back):
    # 2026-12-22: no pruning (minimum 0) and the temperature on a log scale as the one sharpening knob. The
    # between-draw transition counts match independent draws in mean and spread on every game, so a count threshold
    # keeps the cells that came up more often by chance; at temperature 0.05 any threshold up to the expected count
    # leaves the ticket unchanged on 96-100% of the days.
    model = MarkovBayesian()
    model.setDataPath(dataPath)
    model.setSoftMAxTemperature(trial.suggest_float('markovBayesianSoftMaxTemperature', 0.05, 1.0, log=True))
    model.setMinOccurrences(trial.suggest_int('markovBayesianMinOccurences', 0, 0))
    model.setAlpha(trial.suggest_float('markovBayesianAlpha', 0.2, 0.9))
    model.setSortedPrediction(not helpers.is_positional_game(dataset_name))

    subsets = []
    if "keno" in dataset_name:
        subsets = served_keno_subsets("markov_bayesian")
        if subsets is None:
            return float("-inf")

    return finish_trial(trial, run_backtest("markov_bayesian", model, dataset_name, dataPath, game_cfg, subsets, days_to_rebuild, years_back))


def objective_markov_bayesian_enhanced(trial, dataset_name, dataPath, game_cfg, days_to_rebuild, years_back):
    # 2026-12-22: as MarkovBayesian - no pruning, the temperature on a log scale. The 1-20 minimum made this a
    # frequency-only row on Vikinglotto above 10 and on EuroDreams above 15 (2.6% and 21% of the cells kept at 10).
    model = MarkovBayesianEnhanced()
    model.setDataPath(dataPath)
    model.setSoftMAxTemperature(trial.suggest_float('markovBayesianEnhancedSoftMaxTemperature', 0.1, 1.0, log=True))
    model.setAlpha(trial.suggest_float('markovBayesianEnhancedAlpha', 0.1, 1.0))
    model.setMinOccurrences(trial.suggest_int('markovBayesianEnhancedMinOccurences', 0, 0))
    model.setSortedPrediction(not helpers.is_positional_game(dataset_name))

    subsets = []
    if "keno" in dataset_name:
        subsets = served_keno_subsets("markov_bayesian_enhanced")
        if subsets is None:
            return float("-inf")

    return finish_trial(trial, run_backtest("markov_bayesian_enhanced", model, dataset_name, dataPath, game_cfg, subsets, days_to_rebuild, years_back))


def objective_poisson_mc(trial, dataset_name, dataPath, game_cfg, days_to_rebuild, years_back):
    # Not searched since 2026-12-22 (code audit finding boost-foundation-ensemble-5): the row's ticket is the closed
    # form of its per-position rates (src/PoissonMonteCarlo.py), so the simulation count is read by nothing and is
    # no longer asked for, and the weight factor scales every rate alike - it never ranked a number. Both were
    # searched for 16 weekends as if they were model parameters (rank correlation of the factor with the score: 0.056
    # over 1,920 trials). The factor and the window are one-value ranges: the served values are still scored as they
    # are, and the window is the one key every caller reads (PoissonMonteCarlo.WINDOW_KEY).
    model = PoissonMonteCarlo()
    model.setDataPath(dataPath)
    model.setWeightFactor(trial.suggest_float('poissonMonteCarloWeightFactor', 1.0, 1.0))
    model.setRecentDraws(trial.suggest_int(POISSON_WINDOW_KEY, POISSON_WINDOW, POISSON_WINDOW))
    model.setSortedPrediction(not helpers.is_positional_game(dataset_name))

    subsets = []
    if "keno" in dataset_name:
        subsets = served_keno_subsets("poisson_mc")
        if subsets is None:
            return float("-inf")

    return finish_trial(trial, run_backtest("poisson_mc", model, dataset_name, dataPath, game_cfg, subsets, days_to_rebuild, years_back))


def objective_poisson_markov(trial, dataset_name, dataPath, game_cfg, days_to_rebuild, years_back):
    # 2026-12-22: the weight is a real blend now (the ticket is the top of the normalised blend, src/PoissonMarkov.py;
    # until then it was a switch at 0.5 - the same score in 158 of 158 groups of trials on one side of it), searched
    # at its two design points 0.25 and 0.75. The simulation count is read by nothing (the Poisson part is its closed
    # form) and is no longer asked for.
    model = PoissonMarkov()
    model.setDataPath(dataPath)
    weight = trial.suggest_float('poissonMarkovWeight', 0.25, 0.75, step=0.5)
    model.setWeights(poisson_weight=weight, markov_weight=1 - weight)
    model.setSortedPrediction(not helpers.is_positional_game(dataset_name))

    subsets = []
    if "keno" in dataset_name:
        subsets = served_keno_subsets("poisson_markov")
        if subsets is None:
            return float("-inf")

    return finish_trial(trial, run_backtest("poisson_markov", model, dataset_name, dataPath, game_cfg, subsets, days_to_rebuild, years_back))


def objective_laplace_mc(trial, dataset_name, dataPath, game_cfg, days_to_rebuild, years_back):
    # Not searched since 2026-12-22: the simulation count is the row's only setting and it is not a model parameter -
    # it sets how random the ticket is and what it costs (the Lotto ticket at 100, 300 and 1,000 simulations shares
    # 22-31% of its numbers with the one at 2,000). One value, the default.
    model = LaplaceMonteCarlo()
    model.setDataPath(dataPath)
    model.setNumOfSimulations(trial.suggest_int('laplaceMonteCarloNumberOfSimulations', 900, 900))
    model.setSortedPrediction(not helpers.is_positional_game(dataset_name))

    subsets = []
    if "keno" in dataset_name:
        subsets = served_keno_subsets("laplace_mc")
        if subsets is None:
            return float("-inf")

    return finish_trial(trial, run_backtest("laplace_mc", model, dataset_name, dataPath, game_cfg, subsets, days_to_rebuild, years_back))


def objective_hybrid(trial, dataset_name, dataPath, game_cfg, days_to_rebuild, years_back):
    # Not searched since 2026-12-22: its four shared knobs showed rank correlations of 0.07 or less with the score
    # over 975 trials, at 58 minutes a week. One value each: the temperature, alpha and simulation count of the
    # defaults, and a minimum of 1 - the one value feeds two units (the Markov voter's context total and the
    # MarkovBayesian voter's weighted cell count), and the default 19 pruned the MarkovBayesian voter to a frequency
    # row on EuroDreams and Vikinglotto.
    model = HybridStatisticalModel()
    model.setDataPath(dataPath)
    model.setSoftMaxTemperature(trial.suggest_float('hybridStatisticalModelSoftMaxTemperature', HYBRID_TEMPERATURE, HYBRID_TEMPERATURE))
    model.setAlpha(trial.suggest_float('hybridStatisticalModelAlpha', HYBRID_ALPHA, HYBRID_ALPHA))
    model.setMinOccurrences(trial.suggest_int('hybridStatisticalModelMinOcurrences', 1, 1))
    model.setNumberOfSimulations(trial.suggest_int('hybridStatisticalModelNumberOfSimulations', 900, 900))
    model.setSortedPrediction(not helpers.is_positional_game(dataset_name))

    subsets = []
    if "keno" in dataset_name:
        subsets = served_keno_subsets("hybrid_statistical")
        if subsets is None:
            return float("-inf")

    return finish_trial(trial, run_backtest("hybrid_statistical", model, dataset_name, dataPath, game_cfg, subsets, days_to_rebuild, years_back))


# Caches the (expensive, one-time) precompute build_keno_ensemble_day_data does
# for objective_keno_subset_tuning, keyed by keno_table_key (the game, the root,
# the data path and the data folder's content, 2027-01-02) - study.optimize()
# calls the objective once per trial in the same process, and none of that
# precompute depends on the subset mode/temperature being searched, so it only
# needs to run once per hyperopt invocation instead of once per trial.
# --- the market rows (README roadmap item 4, M4) ------------------------------
# The two rows of src/MarketModels.py that model RETURNS rather than bins get
# their knobs tuned here, for the market games only, by the proper score
# (TuningScore proper=True: the lower bound of the per-day mean log-score of
# the bin that happened) - never by hit rate, which a near-one-hot forecast
# games. The trial's parameters go through build_market_models, the very
# call Predictor.py, the trainer, the controls and MarketRows.py configure
# the rows with, so a served set and a trial are built by the same code
# (what the gate's FixedTrial references rely on). The three Regime HMM rows
# share the regimeHmm* keys: one study on the full row, the two ablations
# follow - tuned apart they would stop being ablations. The template knobs
# (regimeHmmTemplate*) only label regimes and are not searched; the count
# range keeps its floor at two (the Single ablation is the one-regime model),
# and restarts/iterations/min_covar stay at their defaults for cost.

# The default search of the market rows (2026-12-22). Their trials did show real differences, and the models were
# not touched by the 21-22 Dec changes, so the boxes are narrowed on measured numbers (nats of log-score, run
# effects removed):
#   garchDist "t" (normal is 0.009-0.085 worse in all four markets) and garchMean "constant" (largest effect
#   0.004): held to that one value; garchWindow stays searched on 1,250-3,000 - crypto's best sits at 1,250-1,500 in
#   every run (+0.023, SE 0.005, over 1,500-2,000) and cryptoweek prefers 2,250-3,000;
#   regimeHmmFeatures "returns" (best or within 0.002 of best in all four; the other sets cost 0.057-0.082 on
#   crypto, 0.03 on shares) - on that set the single-regime ablation is a random walk with drift, which the gate
#   record says ("features"); regimeHmmValidation 250 and regimeHmmWindow 1,500 (crypto's expanding window -0.060,
#   shares at 750 -0.028; 1,500 within 0.007 of best); the two lookbacks are not read with "returns": one value
#   each, so a served feature set that reads them is still scored with its served lookbacks;
#   regimeHmmMax 3-6 on crypto (it improves up to the old bound: 130 of 150 trials and all 11 run-bests at 5), 2-4
#   elsewhere; regimeHmmPenalty log 0.25-1 (above 1: -0.04 to -0.05 on crypto), except shares, which keeps 0.25-4
#   (above 1 is +0.013, SE 0.005, and 4 of its 7 run-bests sit there); regimeHmmShrinkage 0.2-0.8 (the best bin was
#   the top one of 0-0.5 in three markets).
REGIME_HMM_MAX = {"crypto": (3, 6)}
REGIME_HMM_PENALTY = {"shares": (0.25, 4.0)}


def objective_garch(trial, dataset_name, dataPath, game_cfg, days_to_rebuild, years_back):
    params = {
        "garchMean": suggest_held(trial, "garchMean", ["constant", "zero", "ar1"], ["constant"]),
        "garchDist": suggest_held(trial, "garchDist", ["t", "normal"], ["t"]),
        "garchWindow": trial.suggest_int("garchWindow", 1250, 3000, step=250),
    }
    model = build_market_models(dataPath, params)[GARCH_NAME]
    return finish_trial(trial, run_backtest(GARCH_NAME, model, dataset_name, dataPath, game_cfg, [],
                                            days_to_rebuild, years_back, proper=True))


def objective_regime_hmm(trial, dataset_name, dataPath, game_cfg, days_to_rebuild, years_back):
    penalty = REGIME_HMM_PENALTY.get(dataset_name, (0.25, 1.0))
    params = {
        "regimeHmmMax": trial.suggest_int("regimeHmmMax", *REGIME_HMM_MAX.get(dataset_name, (2, 4))),
        "regimeHmmPenalty": trial.suggest_float("regimeHmmPenalty", penalty[0], penalty[1], log=True),
        "regimeHmmValidation": trial.suggest_int("regimeHmmValidation", 250, 250),
        "regimeHmmWindow": suggest_held(trial, "regimeHmmWindow", [0, 750, 1000, 1500, 2000], [1500]),
        "regimeHmmFeatures": suggest_held(trial, "regimeHmmFeatures", ["returns,vol,mom", "returns,vol", "returns,mom", "returns"], ["returns"]),
        "regimeHmmVolLookback": trial.suggest_int("regimeHmmVolLookback", MARKET_DEFAULTS["regimeHmmVolLookback"], MARKET_DEFAULTS["regimeHmmVolLookback"]),
        "regimeHmmMomLookback": trial.suggest_int("regimeHmmMomLookback", MARKET_DEFAULTS["regimeHmmMomLookback"], MARKET_DEFAULTS["regimeHmmMomLookback"]),
        "regimeHmmShrinkage": trial.suggest_float("regimeHmmShrinkage", 0.2, 0.8),
    }
    model = build_market_models(dataPath, params)[HMM_NAME]
    return finish_trial(trial, run_backtest(HMM_NAME, model, dataset_name, dataPath, game_cfg, [],
                                            days_to_rebuild, years_back, proper=True))


_KENO_SUBSET_TUNING_CACHE = {}


def keno_table_key(dataset_name, dataPath, root=None):
    """
    What a Keno day table belongs to (2027-01-02): the game, the root its settings and meta copies are read from
    (the working directory when none is given), the data path, and what the data folder holds
    (src/BoostingBase.data_fingerprint: the bytes of its year files; None for a folder that is not there).

    The cache was keyed by the game's name until that day. One run of this tuner is one process on one history, so
    nothing was wrong there; a process that runs the step for a second history, or for a later origin of the same
    one, was handed the first table: the same decision and the same scores on other draws. The folder's content
    rather than its row count and newest draw date, which the finding proposed: it moves whenever those two move,
    it also tells two histories on one calendar apart under one path, and it costs a read of the files (about 1 ms
    on keno) where the count and the date cost a load - in every trial process, which asks for the key once.
    Not in the key: bestParams_<game>.json and the meta copies under the root. A process that changes those and
    keeps the data has to drop the table itself (forget_keno_day_tables).
    """
    return (dataset_name, os.path.abspath(os.getcwd() if root is None else root), os.path.normpath(str(dataPath)),
            data_fingerprint(dataPath))


def keep_keno_day_table(key, table):
    """Stores a day table under its key; a table of what the same folder held before is dropped (it is never asked for again)."""
    for held in [held for held in _KENO_SUBSET_TUNING_CACHE
                 if isinstance(held, tuple) and isinstance(key, tuple) and held[:3] == key[:3] and held != key]:
        del _KENO_SUBSET_TUNING_CACHE[held]
    _KENO_SUBSET_TUNING_CACHE[key] = table
    return table


def forget_keno_day_tables():
    """Drops every cached day table (for a process that changed the settings or the meta copies a table was built with)."""
    _KENO_SUBSET_TUNING_CACHE.clear()

# The meta rows whose Keno sub-selection mode/temperature the subset tuning searches, with their artifact
# (data/models/keno/) and the bestParams keys Predictor.runMetaLearnerVariant reads for them. The quantum
# rows and the classical control joined on 15 Oct 2026 (item 3): until then they played the
# untuned softmax / 0.5 defaults while the classical meta rows were tuned.
KENO_SUBSET_META_ROWS = {
    "meta": ("meta_learner.joblib", "metaLearnerSubsetMode", "metaLearnerSubsetTemperature"),
    "meta_v2": ("meta_learner_v2.joblib", "metaLearnerV2SubsetMode", "metaLearnerV2SubsetTemperature"),
    "quantum_kernel": ("quantum_meta_learner.joblib", "quantumMetaLearnerSubsetMode", "quantumMetaLearnerSubsetTemperature"),
    "quantum_vqc": ("quantum_vqc_meta_learner.joblib", "quantumVqcSubsetMode", "quantumVqcSubsetTemperature"),
    "classical_svm": ("classical_svm_meta_learner.joblib", "classicalSvmSubsetMode", "classicalSvmSubsetTemperature"),
}

# The out-of-sample copies the day table ranks with (21 Dec 2026). The served artifacts are refitted on the trainer's
# whole table, the newest 300 draws, so every day of this step's newest DEFAULT_DAYS window was one of their training
# days and the meta rows' mode/temperature were tuned - and gated - in sample. TrainMetaLearner.py therefore also writes,
# for the games listed here, a copy of each meta row fitted only on the table days before the newest DEFAULT_DAYS draws
# (lockbox withheld), under data/models/<game>/subset_tuning/ with the same filename, carrying the ISO days it was
# fitted on ("train_dates", newest "trained_through"). The day table uses that copy only, and only on days after its
# newest training day; a row without a usable copy is left out of the step - not suggested, not scored, not gated.
KENO_SUBSET_TUNING_GAMES = ("keno",)
KENO_SUBSET_TEMPERATURE = 0.5   # the sub-selection's one temperature since 2026-12-22 (keno_subset_settings)
KENO_SUBSET_TUNING_DIR = "subset_tuning"


def keno_subset_tuning_artifact_path(root, dataset_name, filename):
    """Where TrainMetaLearner.py writes, and the day table reads, a meta row's out-of-sample copy."""
    return os.path.join(root, "data", "models", dataset_name, KENO_SUBSET_TUNING_DIR, filename)


def keno_meta_ticket(artifact, row):
    """
    (ticket, {number: probability}) of a meta row on one day-table row, as Predictor.runMetaLearnerVariant serves it
    (21 Dec 2026): ranked by QuantumModels.rank_numbers - the model's own ranking score, the kernel SVM rows' decision
    function and the VQC's logit, not predict_proba - and kept most-probable-first, never sorted. Until then this step
    ranked by predict_proba and sorted the ticket, so a "top" subset broke equal scores toward the lowest numbers while
    the served row broke them by its ranking.
    """
    from src.QuantumModels import rank_numbers
    feature_names = artifact["feature_names"]
    number_range = list(range(artifact["min_number"], artifact["max_number"] + 1))
    feature_matrix = [
        [row.get(f"{name}_scores", {}).get(number, 0.0) for name in feature_names]
        for number in number_range
    ]
    probabilities, ranked_numbers = rank_numbers(artifact["model"], feature_matrix, number_range)
    ticket = [int(n) for n in ranked_numbers[:artifact["draw_size"]]]
    return ticket, dict(zip(number_range, probabilities))


def keno_subset_meta_rows(days):
    """The meta rows the day table holds a ticket for on at least one day, in KENO_SUBSET_META_ROWS order."""
    return [row for row in KENO_SUBSET_META_ROWS if any(day.get(f"{row}_ticket") is not None for day in days)]


def keno_day_vote(row, model_names, dataset_name, draw_size, vote_scores):
    """
    (ticket, {number: vote}) of the WeightedEnsemble Model on one day-table row, (None, {}) without one - the vote
    Predictor.addWeightedEnsemblePrediction serves on a set game (2026-12-23), over the rows the table can rebuild:
    every row votes with its own rank-normalised scores over the whole range (src/VoteRows.vote_ranks, from the
    scores Predictor.applyMultiPick leaves on it), a row without scores with its ticket, the yardstick not at all,
    weighted by `vote_scores` (src/VoteRows.weight_scores: out-of-sample scores, none = equal weights), and the
    votes as they are - generate_subset_from_scores' softmax reads their scale. Until then this step still counted
    ticket membership under the in-sample modelScores and divided the counts by their sum, so the sub-selection mode
    was tuned on a vote that is no longer served.
    """
    rows = []
    for name in model_names:
        ticket, scores = row.get(f"{name}_prediction"), row.get(f"{name}_scores")
        if not ticket:
            continue
        entry = {"name": name, "predictions": [list(ticket)]}
        if scores:
            stash_scores(entry, scores)
            entry["predictions"] = [in_score_order(ticket, None, scores)]    # as served: the vote's ties follow this order
        rows.append(entry)
    rows = voting_rows(rows)
    if not rows:
        return None, {}
    votes, _specials = helpers.count_vote_scores({"newPrediction": rows}, draw_size, model_scores=vote_scores,
                                                 row_ranks=vote_ranks(rows, dataset_name))
    ticket = helpers.build_weighted_ensemble_prediction(votes, draw_size)
    return (ticket["predictions"][0], votes) if ticket else (None, {})


def build_keno_ensemble_day_data(dataset_name, dataPath, game_cfg, days_to_rebuild, years_back, root=None):
    """
    Backtests the 7 base models once, using their OWN already-tuned
    bestParams_<dataset_name>.json params (not re-tuned here), then
    reconstructs - for each backtested day - the WeightedEnsemble Model
    (keno_day_vote: the served recipe over the rows this table can rebuild)
    and MetaLearner Model main tickets and per-number score dicts Predictor.py
    would have produced that day. This is Keno-only (the only game with
    sub-selections), and everything here is independent of the subset
    mode/temperature objective_keno_subset_tuning searches over.

    Returns {"subset_sizes": [...], "days": [{"actual", "weighted_ticket",
    "weighted_scores", and per meta row "<row>_ticket"|None, "<row>_scores"|None
    for the rows of KENO_SUBSET_META_ROWS}, ...], "meta_rows": [the meta rows
    with a ticket on at least one day]}. Since 15 Oct 2026 the two
    quantum meta-learners and their classical control are in the table too:
    their rows played Keno subsets with the untuned softmax/0.5 defaults.
    Since 21 Dec 2026 the meta rows are ranked by their out-of-sample copies
    (KENO_SUBSET_TUNING_DIR), on the days after each copy's newest training day.

    `root` (2027-01-02): where bestParams_<dataset_name>.json and the meta copies (data/models/<game>/...) are read
    from. None is the working directory, as it always was: this tuner is started from its root. A caller that
    replays a history elsewhere names that root, so that copies fitted on the real game never rank its days.
    """
    root = os.getcwd() if root is None else root
    bestParamsPath = os.path.join(root, f"bestParams_{dataset_name}.json")
    bestParams = {}
    if os.path.exists(bestParamsPath):
        with open(bestParamsPath, "r") as infile:
            bestParams = json.load(infile)

    # The served sizes - the global use_<n> flags, the same set
    # served_keno_subsets gives every other strategy (SERVED_KENO_SUBSETS is
    # set in __main__ before this precompute runs; the fallback covers a
    # direct call). Predictor's statisticalMethod, where the meta-learner
    # rows are served, defaults a missing flag to True the same way.
    subset_sizes = list(SERVED_KENO_SUBSETS) if SERVED_KENO_SUBSETS is not None else keno_subsets_served(bestParams)
    if not subset_sizes:
        return {"subset_sizes": [], "days": []}

    loader = DataLoader()
    loader.setDataPath(dataPath)
    loader.setGameRange(game_cfg["min"], game_cfg["max"])
    loader.setDrawSize(game_cfg["draw_size"])

    numbers, _, _ = loader.load_numbers(skipLastColumns=game_cfg["skip_last_columns"], years_back=years_back)
    total_rows = len(numbers)
    if total_rows == 0:
        return {"subset_sizes": subset_sizes, "days": []}

    start_index = max(0, total_rows - days_to_rebuild)

    models = build_models(dataPath, bestParams, is_pick3=False)
    model_names = [name for name in BASE_MODEL_NAMES if name in models]
    # The boosting row refits once per block of KENO_DAY_TABLE_REFIT_EVERY days (BoostingBase.setRefitEvery:
    # block-aligned, never leaky - the boosting tuner's own cadence), and a block's days run on one worker so
    # they share the fit. Until 13 Oct 2026 it refitted every day: with the XGBoost the 3 Oct boosting gate
    # served (200 trees, depth 3, 11 previous draws - one keno fit measured at 430 s, against 91 s for the
    # 10 Oct one and a few seconds per day for every statistical row) the table hit its budget after 61 of 90
    # days on 10 Oct and KenoSubsetTuning was skipped. The table is a tuning input; Predictor.py still refits
    # daily, so the boosting row's scores here can trail a served day's by up to a week of draws.
    for model in models.values():
        if hasattr(model, "setRefitEvery"):
            model.setRefitEvery(KENO_DAY_TABLE_REFIT_EVERY)

    # Foundation models cannot run inside the Backtester's forked pool (see
    # ModelFactory.prepare_foundation_scores). This precompute happens in the
    # parent, which is also where this whole table is built so the trial
    # processes inherit it - so it is paid once per run, not once per trial.
    prepare_foundation_scores(
        models, start_index, total_rows,
        skipLastColumns=game_cfg["skip_last_columns"],
        label=f"{dataset_name} keno subsets: ")

    backtester = Backtester(loader)
    for name, model in models.items():
        backtester.add_model(name, model)

    # The one step of this tuner no trial budget reaches: it runs in the
    # coordinator, once per game. Bounded by its own wall clock (three trial
    # budgets: measured 43 min at 31 days on 2026-09-05 with a 90-tree
    # depth-8 XGBoost served, ~6 min a week later with the 10-tree one) so a
    # slow served configuration cannot hold the weekly chain for hours - the
    # row is then skipped this run instead.
    # the Hyperopts page's "current" while the table is built in the coordinator (role "day table", 12 Nov 2026)
    global CURRENT_ROLE
    window = total_rows - start_index
    progress_callback = (lambda done, rows: report_current(done, window)) if RESULT_FILE else None
    role_before, CURRENT_ROLE = CURRENT_ROLE, "day table"
    try:
        results = backtester.backtest(
            progress_callback=progress_callback,
            max_seconds=3 * TRIAL_TIMEOUT_SECONDS,
            start_index=start_index,
            end_index=total_rows,
            skipLastColumns=game_cfg["skip_last_columns"],
            years_back=years_back,
            include_baselines=False,
            collect_scores=True,
            verbose=False,
            chunksize=KENO_DAY_TABLE_REFIT_EVERY,
        )
    except BacktestTimeout as e:
        print(f"Keno ensemble day table not built ({e}) - KenoSubsetTuning is skipped this run")
        return {"subset_sizes": subset_sizes, "days": []}
    finally:
        CURRENT_ROLE = role_before

    # the table is what the subset trials and their gate references are scored on: its lockbox days are left out
    # (26 Oct 2026), like the rows' own trials - an empty table skips KenoSubsetTuning in __main__
    results = withhold_lockbox(results, getattr(loader, "dates", []))

    # what the served vote is weighted with on a set game: the gate records' out-of-sample scores, never modelScores
    vote_scores = weight_scores(dataset_name, bestParams, bestParams.get("modelScores", {}))

    from src.Lockbox import iso_day
    loaded_dates = list(getattr(loader, "dates", []) or [])

    def row_day(row):
        try:
            return iso_day(loaded_dates[int(row["index"])])
        except (KeyError, TypeError, ValueError, IndexError):
            return None

    def load_meta_artifact(meta_row, filename):
        # the out-of-sample copy only (21 Dec 2026, see KENO_SUBSET_TUNING_DIR): the served artifact was fitted on this
        # window's days, and ranking them with it tuned the row in sample
        artifact_path = keno_subset_tuning_artifact_path(root, dataset_name, filename)
        if not os.path.exists(artifact_path):
            print(f"{dataset_name} keno subsets: {meta_row} has no out-of-sample copy ({artifact_path}; TrainMetaLearner.py "
                  f"writes it) - the row is left out of this step: not tuned, not scored, not gated")
            return None
        try:
            artifact = joblib.load(artifact_path)
        except Exception as e:
            print(f"{dataset_name} keno subsets: failed to load the out-of-sample copy of {meta_row} ({e}) - the row is left out")
            return None
        if not isinstance(artifact, dict) or not isinstance(artifact.get("trained_through"), str) \
                or not isinstance(artifact.get("train_dates"), list):
            print(f"{dataset_name} keno subsets: the copy of {meta_row} does not say which days it was fitted on - the row is left out")
            return None
        return artifact

    artifacts = {row: load_meta_artifact(row, filename) for row, (filename, _mode, _temperature) in KENO_SUBSET_META_ROWS.items()}
    # a copy ranks only the days after its newest training day (and never one it was fitted on): the copy is fitted
    # before the newest DEFAULT_DAYS draws, so a run with a longer -d window, or a day whose date cannot be read,
    # leaves that row without a ticket there instead of scoring it in sample
    fitted_on = {row: set(artifact["train_dates"]) for row, artifact in artifacts.items() if artifact is not None}
    in_sample = dict.fromkeys(fitted_on, 0)

    rank_by_meta_artifact = keno_meta_ticket

    days = []
    for row in results:
        actual = row.get("actual", [])

        weighted_ticket, weighted_scores = keno_day_vote(row, model_names, dataset_name, game_cfg["draw_size"], vote_scores)
        if not weighted_ticket:
            continue

        day = {
            "actual": actual,
            "weighted_ticket": weighted_ticket,
            "weighted_scores": weighted_scores,
        }
        scored_day = row_day(row)
        day["day"] = scored_day   # the draw's ISO day, so a check can hold the meta tickets against their copies' training days
        for meta_row, artifact in artifacts.items():
            if artifact is None:
                day[f"{meta_row}_ticket"], day[f"{meta_row}_scores"] = None, None
                continue
            if scored_day is None or scored_day <= artifact["trained_through"] or scored_day in fitted_on[meta_row]:
                in_sample[meta_row] += 1
                day[f"{meta_row}_ticket"], day[f"{meta_row}_scores"] = None, None
                continue
            try:
                day[f"{meta_row}_ticket"], day[f"{meta_row}_scores"] = rank_by_meta_artifact(artifact, row)
            except Exception as e:
                # one artifact's inference failing (a class attribute renamed between the Saturday training and this
                # run, a non-finite column) drops its own row from the table, not the game's write - as Predictor's
                # runMetaLearnerVariant isolates each row (review of 15 Oct 2026)
                print(f"{dataset_name} keno subsets: {meta_row} artifact failed to score a day ({e}) - its row is left out")
                artifacts[meta_row] = None
                day[f"{meta_row}_ticket"], day[f"{meta_row}_scores"] = None, None

        days.append(day)

    for meta_row, count in in_sample.items():
        if count:
            print(f"{dataset_name} keno subsets: {meta_row}'s copy was fitted through {artifacts[meta_row]['trained_through'] if artifacts[meta_row] else '?'} - "
                  f"{count} of the table's {len(days)} days are not after it and get no {meta_row} ticket")
    meta_rows = keno_subset_meta_rows(days)
    print(f"{dataset_name} keno subsets: meta rows scored out of sample: {', '.join(meta_rows) or 'none'}")
    return {"subset_sizes": subset_sizes, "days": days, "meta_rows": meta_rows}


def keno_subset_settings(trial, present):
    """
    {row: (mode, temperature)} of a trial: the weighted vote and every meta row in `present`. The mode only since
    2026-12-22: the temperature is read in softmax mode alone and is one value, the default 0.5 (the step itself
    stays for now: it scores out of sample only since 21 Dec 2026, and the one resolvable effect on record - softmax
    hurting MetaLearnerV2 - is 16 trials of the in-sample period).
    """
    settings = {"weighted": (trial.suggest_categorical("weightedEnsembleSubsetMode", ["top", "softmax"]),
                             trial.suggest_float("weightedEnsembleSubsetTemperature", KENO_SUBSET_TEMPERATURE, KENO_SUBSET_TEMPERATURE))}
    for meta_row, (_filename, mode_key, temperature_key) in KENO_SUBSET_META_ROWS.items():
        if meta_row not in present:
            continue
        settings[meta_row] = (trial.suggest_categorical(mode_key, ["top", "softmax"]),
                              trial.suggest_float(temperature_key, KENO_SUBSET_TEMPERATURE, KENO_SUBSET_TEMPERATURE))
    return settings


def objective_keno_subset_tuning(trial, dataset_name, dataPath, game_cfg, days_to_rebuild, years_back, root=None):
    """
    Tunes Helpers.generate_subset_from_scores' mode/temperature for
    WeightedEnsemble Model and the meta rows of KENO_SUBSET_META_ROWS
    (MetaLearner, MetaLearnerV2, and since 15 Oct 2026 QuantumMetaLearner,
    QuantumVQC and ClassicalSVM) - Keno only (the only game with
    sub-selections). Unlike every other objective
    above, this doesn't re-tune any base model or subset size choice; it
    reuses the (cached, one-time) backtest from build_keno_ensemble_day_data
    and only searches over how each ensemble's already-ranked ticket gets
    sliced into a playable 5-10-number subset.
    """
    if "keno" not in dataset_name:
        return 0.0

    # the table of this game, this root and these draws (keno_table_key, 2027-01-02) - by the game's name alone until
    # then, which handed a second history, or a later origin, the first one's table
    table_key = keno_table_key(dataset_name, dataPath, root)
    cached = _KENO_SUBSET_TUNING_CACHE.get(table_key)
    if cached is None:
        cached = keep_keno_day_table(table_key, build_keno_ensemble_day_data(dataset_name, dataPath, game_cfg, days_to_rebuild,
                                                                            years_back, root=root))

    if not cached["days"]:
        return float("-inf")

    # one (mode, temperature) pair per row - the weighted vote and every meta row the table holds a ticket for. A meta
    # row without one (no out-of-sample copy, 21 Dec 2026) is not suggested, so the gate neither scores nor writes its
    # keys: until then its keys were drawn, written with a winning trial, and never tried on a single day
    present = cached.get("meta_rows")
    present = keno_subset_meta_rows(cached["days"]) if present is None else present
    settings = keno_subset_settings(trial, present)
    tuning = score_keno_subsets(cached, settings)
    trial.set_user_attr("tuning", attrs_for_trial(tuning))
    print(f"Trial {trial.number}: {describe(tuning)}{describe_variety(tuning)}")
    return tuning["score"]


def score_keno_subsets(cached, settings):
    """The tuning record of one {row: (mode, temperature)} on the day table (a function of its own since 2026-12-22:
    the fixed design reads a trial's settings and stops here)."""
    bets_by_day = []
    tickets_by_day = []   # the variety rule (12 Nov 2026): every subset a day's bets played, as that day's "ticket"

    for day in cached["days"]:
        day_bets = []
        day_tickets = []
        for subset_size in cached["subset_sizes"]:
            for meta_row, (mode, temperature) in settings.items():
                ticket, scores = day.get(f"{meta_row}_ticket"), day.get(f"{meta_row}_scores")
                if ticket is None:
                    continue
                subset = helpers.generate_subset_from_scores(scores, ticket, subset_size, mode=mode, temperature=temperature)
                day_tickets.append([meta_row, subset_size, sorted(int(n) for n in subset)])
                profit = helpers.keno_ticket_profit(subset, day["actual"])
                if profit is not None:
                    day_bets.append((profit, subset_size))

        bets_by_day.append(day_bets)
        tickets_by_day.append(day_tickets or None)

    # The same objective as the model strategies (src/TuningScore.py): a lower
    # confidence bound of the per-day capped profit per bet, not the raw mean
    # that one 6/6 in the window could decide.
    # The days are named (2026-12-23), so the gate compares two settings on the paired day-by-day difference and counts
    # the served setting's out-of-sample days; without them it fell back to two independent scores' standard errors,
    # far too wide for two cuts of the same tickets
    tuning = score_bets_by_day(bets_by_day, payout=True, keys=[day.get("day") for day in cached["days"]])
    # The variety rule (12 Nov 2026) on the subsets this candidate played: the whole day's set of subsets (every row,
    # every size) is that day's ticket. The day table's tickets move with the draws, so only a selection that ignores
    # them - which mode/temperature cannot do on its own - would repeat; the rule is the same gate as everywhere.
    tuning.update(tres.variety_of_tickets(tickets_by_day, VARIETY_LINE))
    return tuning


# Maps a -s/--strategies CLI name to its objective + the "use<X>" flag Predictor.py
# reads from bestParams_<game>.json to decide whether to run that model live.
#
# "games" restricts a strategy to the games it actually applies to; omitted (or
# None) means every game. Without this, a game-specific strategy still got a
# study created and every one of --trials trials run against it, each returning
# a constant no-op score - wasted runtime plus a meaningless "Best Score: 0.0"
# in the log and an empty study row in db.sqlite3 for every game it never
# applied to.
# What Predictor.py serves when a tuned key is missing from bestParams_<game>.json
# - its built-in template (Predictor.py, the bestParams_json_object literal)
# and the .get() fallbacks of the ensemble subset keys. The "default" reference
# of the champion/challenger gate (src/TuningGate.py): a first tuning of a row
# has to beat this, not just exist. Kept in step with Predictor.py by hand.
SERVED_DEFAULTS = {
    "markovSoftMaxTemperature": 0.10002049510925136,
    "markovMinOccurences": 9,
    "markovAlpha": 0.20682688936213361,
    "markovRecencyWeight": 1.591825953176242,
    "markovRecencyMode": "constant",
    "markovPairDecayFactor": 0.34980042438509473,
    "markovSmoothingFactor": 0.6342058116675424,
    "markovSubsetSelectionMode": "softmax",
    "markovBlendMode": "log",
    "markovOrder": 1,
    "markovPairScoringWeight": 0.0,
    "markovTransitionMode": "column",
    "markovMcSoftMaxTemperature": 0.1,
    "markovMcMinOccurences": 9,
    "markovMcAlpha": 0.2,
    "markovMcRecencyWeight": 1.0,
    "markovMcRecencyMode": "constant",
    "markovMcPairDecayFactor": 0.3,
    "markovMcSmoothingFactor": 0.6,
    "markovMcOrder": 1,
    "markovMcNumSimulations": 1000,
    "markovBayesianSoftMaxTemperature": 0.24235148017270242,
    "markovBayesianMinOccurences": 14,
    "markovBayesianAlpha": 0.1452615422969012,
    "markovBayesianEnhancedSoftMaxTemperature": 0.4244268734953605,
    "markovBayesianEnhancedAlpha": 0.4015984866176651,
    "markovBayesianEnhancedMinOccurences": 19,
    "poissonMonteCarloNumberOfSimulations": 600,
    "poissonMonteCarloWeightFactor": 0.836053158339262,
    "poissonMarkovWeight": 0.48068822894893704,
    "poissonMarkovNumberOfSimulations": 100,
    "laplaceMonteCarloNumberOfSimulations": 900,
    "hybridStatisticalModelSoftMaxTemperature": 0.918188590362822,
    "hybridStatisticalModelAlpha": 0.7874157368729954,
    "hybridStatisticalModelMinOcurrences": 19,
    "hybridStatisticalModelNumberOfSimulations": 900,
    "weightedEnsembleSubsetMode": "softmax",
    "weightedEnsembleSubsetTemperature": 0.5,
    "metaLearnerSubsetMode": "softmax",
    "metaLearnerSubsetTemperature": 0.5,
    "metaLearnerV2SubsetMode": "softmax",
    "metaLearnerV2SubsetTemperature": 0.5,
    "quantumMetaLearnerSubsetMode": "softmax",
    "quantumMetaLearnerSubsetTemperature": 0.5,
    "quantumVqcSubsetMode": "softmax",
    "quantumVqcSubsetTemperature": 0.5,
    "classicalSvmSubsetMode": "softmax",
    "classicalSvmSubsetTemperature": 0.5,
}
# The market rows' defaults are not copied by hand: build_market_models reads
# MarketModels.MARKET_DEFAULTS, and so does the gate, from the same table.
SERVED_DEFAULTS.update(MARKET_DEFAULTS)

# The settings the default search of 2026-12-22 fixes: {parameter: value, or {game: value} where the value or the
# row is a game's own}. Each is a one-value range (or a list held to one value) in its objective. Two readers:
#   - src/ResetServedParams.py, the one-time tool that resets the served values to these (dry run by default): the
#     served markovBayesian*, hybridStatisticalModel* and markov*MinOccurences values were selected under the
#     meaning they had before 21 Dec 2026 (Enhanced minimum 19 on Vikinglotto: a frequency-only row), and a fixed
#     setting is never searched again, so the gate alone would leave them served;
#   - the gate's "default" reference (SERVED_DEFAULTS below): a row reverted to its defaults is served these
#     values, never the old-meaning ones of Predictor.py's template (markovMinOccurences 9, markovBayesian 14,
#     Enhanced 19, Hybrid 19) or the market defaults this search rejects (the expanding window, three features).
# _self_check_defaults holds this table against what the objectives ask for.
_ORDER_ONE_GAMES = sorted(game for game in ALL_GAME_CONFIG if game not in MARKOV_MAX_ORDER)
_MARKET_ROW_GAMES = sorted(MARKET_GAMES)
# the rows that are not run on a positional game (DISABLED_FOR_POSITIONAL): their settings are the set games' own, so
# the reset tool neither rewrites nor adds a key no row reads on pick3, Joker+ or a market game
_SET_GAMES = sorted(game for game in ALL_GAME_CONFIG if not helpers.is_positional_game(game))
FIXED_PARAMS = {
    "markovMinOccurences": 1,
    "markovRecencyWeight": 1.0,
    "markovBlendMode": "linear",
    "markovOrder": {game: 1 for game in _ORDER_ONE_GAMES},
    "markovMcMinOccurences": 1,
    "markovMcRecencyWeight": 1.0,
    "markovMcNumSimulations": {game: markov_mc_simulations(game) for game in ALL_GAME_CONFIG},
    "markovMcOrder": {game: 1 for game in _ORDER_ONE_GAMES},
    "markovBayesianMinOccurences": {game: 0 for game in _SET_GAMES},
    "markovBayesianEnhancedMinOccurences": {game: 0 for game in _SET_GAMES},
    "poissonMonteCarloWeightFactor": 1.0,
    POISSON_WINDOW_KEY: POISSON_WINDOW,
    "laplaceMonteCarloNumberOfSimulations": 900,
    "hybridStatisticalModelSoftMaxTemperature": {game: HYBRID_TEMPERATURE for game in _SET_GAMES},
    "hybridStatisticalModelAlpha": {game: HYBRID_ALPHA for game in _SET_GAMES},
    "hybridStatisticalModelMinOcurrences": {game: 1 for game in _SET_GAMES},
    "hybridStatisticalModelNumberOfSimulations": {game: 900 for game in _SET_GAMES},
    "weightedEnsembleSubsetTemperature": {"keno": KENO_SUBSET_TEMPERATURE},
    **{temperature_key: {"keno": KENO_SUBSET_TEMPERATURE} for _f, _m, temperature_key in KENO_SUBSET_META_ROWS.values()},
    "garchMean": {game: "constant" for game in _MARKET_ROW_GAMES},
    "garchDist": {game: "t" for game in _MARKET_ROW_GAMES},
    "regimeHmmFeatures": {game: "returns" for game in _MARKET_ROW_GAMES},
    "regimeHmmValidation": {game: 250 for game in _MARKET_ROW_GAMES},
    "regimeHmmWindow": {game: 1500 for game in _MARKET_ROW_GAMES},
    # not read with "returns": reset with the feature set, to the values a challenger is written with
    "regimeHmmVolLookback": {game: MARKET_DEFAULTS["regimeHmmVolLookback"] for game in _MARKET_ROW_GAMES},
    "regimeHmmMomLookback": {game: MARKET_DEFAULTS["regimeHmmMomLookback"] for game in _MARKET_ROW_GAMES},
}


# The highest value of a setting that may stay served, per game (2026-12-28; src/ResetServedParams.py lowers a served
# value above it): a chain order the game's history cannot carry, chosen before MARKOV_MAX_ORDER existed, stayed served
# where the order is still searched - Joker+ ran at order 3, whose 1,000 contexts a digit read a planted repeat of the
# previous draw at half of what order 1 reads.
SERVED_MAXIMA = {key: {game: markov_order_range(game)[1] for game in ALL_GAME_CONFIG} for key in ("markovOrder", "markovMcOrder")}


def fixed_value(name, dataset_name):
    """(True, value) when the default search fixes `name` on this game, else (False, None)."""
    if name not in FIXED_PARAMS:
        return False, None
    value = FIXED_PARAMS[name]
    if isinstance(value, dict):
        return (True, value[dataset_name]) if dataset_name in value else (False, None)
    return True, value


# the gate's defaults carry the fixed values (a per-game entry: the one value its games share)
for _name, _value in FIXED_PARAMS.items():
    if isinstance(_value, dict):
        _values = list(_value.values())
        if _values and all(v == _values[0] for v in _values):
            SERVED_DEFAULTS[_name] = _values[0]
    else:
        SERVED_DEFAULTS[_name] = _value


def served_defaults(dataset_name):
    """SERVED_DEFAULTS with this game's own fixed values (2026-12-28): what the gate serves back on this game."""
    own = {name: fixed_value(name, dataset_name) for name in FIXED_PARAMS}
    return {**SERVED_DEFAULTS, **{name: value for name, (is_fixed, value) in own.items() if is_fixed}}


# "model_score": False keeps a strategy's served score out of modelScores:
# the market rows are scored by a log-score (about -2.3 at ten bins), the
# other rows of the same game by slot hits (about 0.7), and modelScores is
# min-max mapped to the vote weights of WeightedEnsemble Model
# (Helpers._build_model_weight_lookup) - one value on another scale would
# pin itself to weight 1 and squash every other row to the top of the range.
# Their scores live in the tuningGate record instead.
STRATEGIES = {
    "Markov": {"objective": objective_markov, "use_key": "useMarkov"},
    "MarkovMonteCarlo": {"objective": objective_markov_mc, "use_key": "useMarkovMonteCarlo"},
    "MarkovBayesian": {"objective": objective_markov_bayesian, "use_key": "useMarkovBayesian"},
    "MarkovBayesianEnhanced": {"objective": objective_markov_bayesian_enhanced, "use_key": "usevMarkovBayesianEnhanced"},
    "PoissonMonteCarlo": {"objective": objective_poisson_mc, "use_key": "usePoissonMonteCarlo"},
    "PoissonMarkov": {"objective": objective_poisson_markov, "use_key": "usePoissonMarkov"},
    "LaPlaceMonteCarlo": {"objective": objective_laplace_mc, "use_key": "useLaplaceMonteCarlo"},
    "HybridStatistical": {"objective": objective_hybrid, "use_key": "useHybridStatisticalModel"},
    # Not a base model - tunes WeightedEnsemble/MetaLearner's Keno subset
    # mode/temperature (see objective_keno_subset_tuning). No use_key: it
    # doesn't gate a run/skip flag, Predictor.py reads its tuned params
    # unconditionally whenever it builds a Keno subset. Keno-only: it's the
    # only game with sub-selections, so there is nothing to tune anywhere else.
    # "default": False - its own, last step of the weekly chain since 26 Oct
    # 2026 (jobs.js kenoSubsetTuning, runHyperopt.sh: -g keno -s
    # KenoSubsetTuning), after TrainMetaLearner.py: its day table scores the
    # five meta rows with the out-of-sample copies the retrain writes beside
    # their artifacts (21 Dec 2026, KENO_SUBSET_TUNING_DIR; the quantum ones
    # fitted on HyperoptQuantum.py's parameters) and the weighted vote on the
    # statistical and XGBoost parameters and modelScores on disk. Inside this
    # script's default run - the chain's first job - it read all of them a
    # week old (this run's own gate outcomes are written after the game's last
    # strategy, the boosting tuner and the retrain come later), and the
    # retrain then replaced the artifacts the meta rows had just been tuned on.
    "KenoSubsetTuning": {"objective": objective_keno_subset_tuning, "use_key": None, "games": ("keno",), "default": False},
    # The market rows (M4), market games only, judged by the proper score -
    # see objective_garch / objective_regime_hmm. Predictor.py reads the
    # tuned garch*/regimeHmm* keys through the same build_market_models call.
    "Garch": {"objective": objective_garch, "use_key": "useGarch", "games": tuple(sorted(MARKET_GAMES)), "model_score": False},
    "RegimeHmm": {"objective": objective_regime_hmm, "use_key": "useRegimeHmm", "games": tuple(sorted(MARKET_GAMES)), "model_score": False},
}

# What a run without -s tunes: every strategy but those marked "default": False (KenoSubsetTuning, a chain step of its
# own - see above). Named with -s, it still runs; TuningControls.py reads STRATEGIES and skips it by name.
DEFAULT_STRATEGIES = [name for name, strategy in STRATEGIES.items() if strategy.get("default", True)]

# Maps a STRATEGIES key to the exact "name" Predictor.py gives that model's
# prediction entry in listOfDecodedPredictions - so the per-model backtest
# score saved here can be looked up directly by Helpers.count_number_frequencies_from_new_prediction
# without a second translation step.
STRATEGY_DISPLAY_NAMES = {
    "Markov": "Markov Model",
    "MarkovMonteCarlo": "MarkovMonteCarlo Model",
    "MarkovBayesian": "MarkovBayesian Model",
    "MarkovBayesianEnhanced": "MarkovBayesianEnhanched Model",
    "PoissonMonteCarlo": "PoissonMonteCarlo Model",
    "PoissonMarkov": "PoissonMarkov Model",
    "LaPlaceMonteCarlo": "LaplaceMonteCarlo Model",
    "HybridStatistical": "HybridStatisticalModel",
    "Garch": GARCH_NAME,
    "RegimeHmm": HMM_NAME,
}


# The study attribute that names the fixed design a study holds (fresh_start_reason)
DESIGN_ATTR = "design"
# A row the table gives one point whose ranges a run widened by hand (--ranges, --choices) without -t
HAND_TRIALS = 4


def fixed_design(strategy_name, dataset_name, count, objective=None, key=None, dataPath=None, root=None):
    """
    (points, distributions): the `count` points of the row's fixed design on this game (src/HyperoptRunner
    .design_points: the same configurations every run, made from what the objective asks a trial for - duplicates
    left out, so a row without a searched setting has one point) and the distributions it asked for. `objective`:
    the row's own, or it with a run's ranges laid over it (sranges.with_ranges). Nothing is read or fitted: the
    backtest, the market model build and the keno scoring are stubbed for the call.
    `dataPath`, `root` (2027-01-02): the run's own, for the keno step - its design asks for the rows of the day table
    built on that data (keno_table_key). Without them, or without a table, it asks for every row.
    """
    objective = objective or STRATEGIES[strategy_name]["objective"]
    game_cfg = ALL_GAME_CONFIG[dataset_name]
    module = globals()
    saved = {name: module[name] for name in ("run_backtest", "build_market_models", "score_keno_subsets")}
    for name in saved:
        module[name] = design_stop
    # the keno step asks for the rows its day table holds: without a table (a check, a listing), every row. The
    # objective is called on a path that is not there, so the table - the run's, or the stand-in with every row - is
    # lent to that path's key for the call (2027-01-02: the cache is no longer keyed by the game's name alone)
    lent = None
    if strategy_name == "KenoSubsetTuning":
        design_key = keno_table_key(dataset_name, "/nonexistent")
        held = _KENO_SUBSET_TUNING_CACHE.get(keno_table_key(dataset_name, dataPath, root)) if dataPath is not None else None
        if held is not None or design_key not in _KENO_SUBSET_TUNING_CACHE:
            lent = (design_key, design_key in _KENO_SUBSET_TUNING_CACHE, _KENO_SUBSET_TUNING_CACHE.get(design_key))
            _KENO_SUBSET_TUNING_CACHE[design_key] = held if held is not None else \
                {"subset_sizes": [], "days": [{}], "meta_rows": list(KENO_SUBSET_META_ROWS)}
    try:
        return design_points(lambda trial: objective(trial, dataset_name, "/nonexistent", game_cfg, DEFAULT_DAYS, None),
                             count, key=key or f"{dataset_name}_{strategy_name}", with_distributions=True)
    finally:
        module.update(saved)
        if lent is not None:
            # what that key held before the call is put back (a check's own table), else the key is removed
            if lent[1]:
                _KENO_SUBSET_TUNING_CACHE[lent[0]] = lent[2]
            else:
                _KENO_SUBSET_TUNING_CACHE.pop(lent[0], None)


def is_searched(distributions):
    """Whether any setting of a design has more than one value."""
    return any(not distribution.single() for distribution in distributions.values())


# History (decision 2026-12-22). A lottery row's study starts fresh on every run: its earlier trials are archived
# and removed first, by the rule of src/StudyArchive.py (the file is written, read back and compared before anything
# is deleted) - the same rule the boosting, RL and quantum tuners follow and the Hyperopts page's "start fresh"
# uses, so one sentence describes every tuner. With a fixed design nothing reads the earlier trials (the points are
# enqueued, the sampler is never asked), and what they scored is another window: a study then holds one run on one
# window, and "the study's best" means this run's. The same point's scores on earlier runs are in the archives,
# each trial with its design and point (the "design" user attribute). --continue-history keeps the trials.
# The market rows' studies continue (CONTINUED_ROWS): the two rows whose trials showed real differences - their
# points' scores on successive windows stay together in the study, after the one fresh start their changed lists
# force (fresh_start_reason).
CONTINUED_ROWS = ("Garch", "RegimeHmm")


def study_history(strategy_name, asked, run_stamp, continue_history=False):
    """
    The fresh start src/StudyArchive.ensure is asked for one study of a run ({'': stamp, row: stamp} or None: the
    study continues). `asked`: what the run itself asked for (StudyArchive.asked: --fresh, --history-from, or None);
    `run_stamp`: the run's own start. A lottery row gets the run's stamp on top - every run starts it fresh - unless
    --continue-history; a row of CONTINUED_ROWS only what was asked.
    """
    if continue_history or strategy_name in CONTINUED_ROWS:
        return asked
    history = dict(asked or {})
    history[""] = sarchive.latest(history.get(""), run_stamp)
    return history


def fresh_start_reason(study, distributions, signature, default_design):
    """
    Why a study that would continue must start fresh before the run all the same (None: it continues), 2026-12-22 -
    a market row's study, or a lottery row's under --continue-history. Two things end its record (the tuner then
    archives and removes the trials through src/StudyArchive.ensure, the rule every fresh start follows, and starts
    an empty study):
      - the stored trials cannot take this run's distributions: a scale turned to log, a list with other choices
        (Optuna would refuse every trial);
      - a run of the row's default design finds a study that carries another design, or none (the trials of before
        2026-12-22, sampled under other ranges and methods).
    A run with its own -t or ranges never ends the record for the second reason: its points are trials of their own
    in the study (each trial names its design), and the default design's attribute stays.
    """
    if not study.get_trials(deepcopy=False):
        return None
    conflict = stored_trials_fit(study, distributions)
    if conflict:
        return f"its stored trials cannot take this run's settings ({conflict})"
    if default_design and study.user_attrs.get(DESIGN_ATTR) != signature:
        return ("it holds another design than the row's default one" if study.user_attrs.get(DESIGN_ATTR)
                else "its trials are from before the fixed design")
    return None


def search_spaces():
    """
    {strategy: {game: [knob]}}: what each strategy's objective searches on each game it is tuned on, read from the
    objectives themselves (src/SearchRanges.probe - the backtest and the market model build are stubbed, nothing is
    read or fitted). KenoSubsetTuning is left out: its objective needs the ensemble day table before it asks for a
    knob, and its knobs are the sub-selection's mode and temperature, not a model's.
    """
    module = globals()
    saved = module["run_backtest"], module["build_market_models"]
    module["run_backtest"] = sranges.stop
    module["build_market_models"] = sranges.stop
    try:
        out = {}
        for name, strategy in STRATEGIES.items():
            if name == "KenoSubsetTuning":
                continue
            for game, cfg in ALL_GAME_CONFIG.items():
                if strategy.get("games") and game not in strategy["games"]:
                    continue
                if helpers.is_positional_game(game) and name in DISABLED_FOR_POSITIONAL:
                    continue
                out.setdefault(name, {})[game] = sranges.probe(
                    lambda trial: strategy["objective"](trial, game, "/nonexistent", cfg, DEFAULT_DAYS, None))
        return out
    finally:
        module["run_backtest"], module["build_market_models"] = saved


def _self_check_ranges():
    """A run's ranges (--ranges) reach the trials and leave the gate's references as they are."""
    import warnings
    module = globals()
    saved = module["run_backtest"], module["finish_trial"]
    module["run_backtest"] = lambda *args, **kwargs: {}
    module["finish_trial"] = lambda trial, summary: float(trial.params["markovAlpha"])
    verbosity = optuna.logging.get_verbosity()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    try:
        ranges = sranges.parse("markovAlpha,0.4,0.5,markovOrder,2,2")
        assert ranges == {"markovAlpha": (0.4, 0.5), "markovOrder": (2.0, 2.0)}
        objective = sranges.with_ranges(objective_markov, ranges)
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=1))
        study.optimize(lambda trial: objective(trial, "lotto", "/nonexistent", GAME_CONFIG["lotto"], DEFAULT_DAYS, None), n_trials=5)
        assert all(0.4 <= t.params["markovAlpha"] <= 0.5 and t.params["markovOrder"] == 2 for t in study.trials)
        assert all(0.1 <= t.params["markovRecencyWeight"] <= 2.0 for t in study.trials)   # an unnamed key keeps its own
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            served = {**study.trials[0].params, "markovAlpha": 0.9, "markovOrder": 3}
            fixed = optuna.trial.FixedTrial(served)
            assert objective(fixed, "lotto", "/nonexistent", GAME_CONFIG["lotto"], DEFAULT_DAYS, None) == 0.9
        assert sranges.with_ranges(objective_markov, {}) is objective_markov
        # a list knob held to some of its values (--choices, 6 Dec 2026): the trials pick among those, a gate
        # reference keeps what it holds
        held = sranges.parse("markovAlpha,0.4,0.5", "markovBlendMode,2,log,linear")
        assert isinstance(held["markovBlendMode"], sranges.Choices) and held["markovAlpha"] == (0.4, 0.5)
        assert sranges.describe(held) == "markovAlpha 0.4 to 0.5, markovBlendMode from log / linear"
        objective = sranges.with_ranges(objective_markov, held)
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=1))
        study.optimize(lambda trial: objective(trial, "lotto", "/nonexistent", GAME_CONFIG["lotto"], DEFAULT_DAYS, None), n_trials=12)
        assert {t.params["markovBlendMode"] for t in study.trials} == {"linear", "log"}
        assert study.trials[0].distributions["markovBlendMode"].choices == ("linear", "log")   # the tuner's order
        fixed = optuna.trial.FixedTrial({**study.trials[0].params, "markovAlpha": 0.45, "markovBlendMode": "harmonic"})
        assert objective(fixed, "lotto", "/nonexistent", GAME_CONFIG["lotto"], DEFAULT_DAYS, None) == 0.45 and fixed.params["markovBlendMode"] == "harmonic"
        same = sranges.Choices(("16", "true", "none", "0.00001", "Adam"))
        assert all(same.has(v) for v in (16, 16.0, True, None, 1e-05, "adam")) and not any(same.has(v) for v in (32, False, 1, "sgd"))
        for bad, why in (("markovBlendMode,2,log", "announced"), ("markovBlendMode,log", "how many"), ("markovAlpha,1,x", "range and as a list")):
            try:
                sranges.parse("markovAlpha,0.4,0.5", bad)
            except ValueError as e:
                assert why in str(e), e
                continue
            raise AssertionError(bad)
        assert sranges.study_name("lotto_Markov", None) == "lotto_Markov" and sranges.study_name("lotto_Markov", "r1a2b") == "lotto_Markov-r1a2b"
        for bad in ("markovAlpha,0.5", "markovAlpha,0.9,0.1", "1x,0,1", "markovAlpha,a,b"):
            try:
                sranges.parse(bad)
            except ValueError:
                continue
            raise AssertionError(bad)
        try:
            sranges.study_name("lotto_Markov", "no good")
            raise AssertionError("tag")
        except ValueError:
            pass
    finally:
        module["run_backtest"], module["finish_trial"] = saved
        optuna.logging.set_verbosity(verbosity)
    spaces = search_spaces()
    keys = lambda strategy, game: {k["key"]: k for k in spaces[strategy][game]}
    assert "KenoSubsetTuning" not in spaces and "pick3" not in spaces["MarkovBayesian"] and set(spaces["Garch"]) == set(MARKET_GAMES) == set(MARKET_GAMES) & set(ALL_GAME_CONFIG)
    assert keys("Markov", "lotto")["markovAlpha"] == {"key": "markovAlpha", "kind": "float", "low": 0.1, "high": 1.0}
    assert "markovPairScoringWeight" in keys("Markov", "pick3") and "markovPairScoringWeight" not in keys("Markov", "lotto")
    assert keys("MarkovMonteCarlo", "cryptoweek")["markovMcMinOccurences"]["high"] == 1
    assert keys("MarkovMonteCarlo", "lotto")["markovMcNumSimulations"] == {"key": "markovMcNumSimulations", "kind": "int", "low": 1000, "high": 1000}
    # a bound of 0 is listed as 0 (2026-12-23: 0 == False dropped it, and the page's form had no minimum to show)
    assert keys("MarkovBayesian", "lotto")["markovBayesianMinOccurences"] == {"key": "markovBayesianMinOccurences", "kind": "int", "low": 0, "high": 0}
    assert keys("Markov", "lotto")["markovBlendMode"]["choices"] == ["linear"], "the listing shows what the default search picks from"
    assert keys("RegimeHmm", "crypto")["regimeHmmPenalty"]["log"] is True and keys("Garch", "shares")["garchMean"]["kind"] == "choice"


def _self_check():
    """
    MarkovMonteCarlo's search box per game, without a backtest or a database
    (in-memory studies, the backtest stubbed):
        python3 -c 'import HyperoptStatistics; HyperoptStatistics._self_check()'
    """
    import warnings
    module = globals()
    saved = module["run_backtest"], module["finish_trial"]
    module["run_backtest"] = lambda *args, **kwargs: {}
    module["finish_trial"] = lambda trial, summary: float(trial.params["markovMcMinOccurences"])
    verbosity = optuna.logging.get_verbosity()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    try:
        def objective(game):
            return lambda trial: objective_markov_mc(trial, game, "/nonexistent", GAME_CONFIG[game], DEFAULT_DAYS, None)

        def box(trial):
            return {key: (trial.distributions[key].low, trial.distributions[key].high) for key in ("markovMcOrder", "markovMcMinOccurences")}

        # 2026-12-22: the minimum is 1 on every game and the order is the game's (MARKOV_MAX_ORDER); the week games'
        # own boxes of 25 Oct 2026 (order 1, a minimum up to 3 and 5) are gone with the per-cell pruning they came from
        for game, top in (("cryptoweek", 1), ("sharesweek", 1), ("lotto", 1), ("crypto", 2), ("keno", 2), ("pick3", 3)):
            expected = {"markovMcOrder": (1, top), "markovMcMinOccurences": (1, 1)}
            assert markov_mc_chain_ranges(game) == expected, (game, markov_mc_chain_ranges(game))
            study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=1))
            study.optimize(objective(game), n_trials=3)
            assert all(box(t) == expected for t in study.trials), (game, [box(t) for t in study.trials])
            assert all("markovMcPairDecayFactor" not in t.params and t.params["markovMcNumSimulations"] == 1000 for t in study.trials)
        # the gate re-scores what is served as it is, also outside the box (cryptoweek serves order 3 / minimum 20)
        served = {"markovMcSoftMaxTemperature": 0.414, "markovMcMinOccurences": 20, "markovMcAlpha": 0.73,
                  "markovMcRecencyWeight": 1.42, "markovMcRecencyMode": "log", "markovMcPairDecayFactor": 0.78,
                  "markovMcSmoothingFactor": 0.37, "markovMcOrder": 3, "markovMcNumSimulations": 1900}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fixed = optuna.trial.FixedTrial(served)
            assert objective("cryptoweek")(fixed) == 20.0 and fixed.params["markovMcOrder"] == 3
    finally:
        module["run_backtest"], module["finish_trial"] = saved
        optuna.logging.set_verbosity(verbosity)

    _self_check_lockbox()
    _self_check_keno_subset_copies()
    _self_check_keno_table_key()
    _self_check_keno_vote()
    _self_check_gate()
    _self_check_page()
    _self_check_ranges()
    _self_check_defaults()

    # KenoSubsetTuning is a chain step of its own since 26 Oct 2026, after TrainMetaLearner.py (whose artifacts its day
    # table scores): a plain run leaves it out and keeps every other strategy in its order, -s can still name it
    assert "KenoSubsetTuning" in STRATEGIES and "KenoSubsetTuning" not in DEFAULT_STRATEGIES, DEFAULT_STRATEGIES
    assert DEFAULT_STRATEGIES == [name for name in STRATEGIES if name != "KenoSubsetTuning"], DEFAULT_STRATEGIES
    print("HyperoptStatistics self-check OK: the default search of 2026-12-22 - fixed settings as one-value ranges, held "
          "lists that still score a served value outside them, trials per row and scored draws per game, the same design "
          "points every run, enqueued; a lottery row's study starts fresh every run (its trials archived first), the "
          "market rows' continue after the one fresh start their changed lists force; FIXED_PARAMS is what the objectives fix; MarkovMonteCarlo searches order 1 with a "
          "minimum of 1 on the week games, and a served value outside a range is still scored as it is; the lockbox days are backtested but "
          "never scored - by a trial, a gate reference or the keno subset day table; the keno subset step ranks the meta "
          "rows with their out-of-sample copies only, on days after each copy's training days, and leaves a row without "
          "one out of its trials and gate; its weighted vote is the served one and its days are paired in the gate; a plain run leaves KenoSubsetTuning "
          "to its own chain step after the retrain; the gate's one-SE margin keeps the 24 Oct replacements out, and "
          "--gate-se-margin 0 restores them; a default above the incumbent is served back without a margin; a "
          "candidate stuck on one ticket is flagged input-blind (lottery rows, not the market ones) and the gate passes "
          "it over; the result file goes running -> progress per trial -> current (trial, then the gate's references) "
          "-> done with the decision's writes, or failed")


def _self_check_defaults():
    """
    The default search of 2026-12-22, without a backtest: the tables, what each objective asks for, the fixed design,
    FIXED_PARAMS against the objectives, the gate's references on served values outside the new ranges, and the
    study's fresh start - on a throwaway sqlite storage, with the trial processes the tuner really forks.
    """
    import tempfile
    import warnings

    # 1. trials per row, scored draws per game; DEFAULT_DAYS - the cut of the keno meta copies - is not raised
    assert [row_trials(name) for name in ("Markov", "MarkovMonteCarlo", "MarkovBayesian", "MarkovBayesianEnhanced",
                                          "PoissonMarkov", "RegimeHmm", "Garch", "KenoSubsetTuning")] == [8, 8, 6, 6, 2, 10, 4, 8]
    assert [row_trials(name) for name in ("PoissonMonteCarlo", "LaPlaceMonteCarlo", "HybridStatistical")] == [1, 1, 1]
    assert set(ROW_TRIALS) == set(STRATEGIES), "every row has its count"
    assert [scored_days("Markov", game) for game in ("keno", "pick3", "jokerplus", "crypto", "shares")] == [360] * 5
    assert [scored_days("Markov", game) for game in ("lotto", "euromillions", "eurodreams", "vikinglotto", "cryptoweek", "sharesweek")] \
        == [300, 300, 150, 150, 100, 200]
    assert scored_days("RegimeHmm", "crypto") == 360 and scored_days("Garch", "cryptomonth") == DEFAULT_DAYS
    assert DEFAULT_DAYS == 90 and scored_days("KenoSubsetTuning", "keno") == DEFAULT_DAYS, "the keno meta copies' cut"
    assert set(SCORED_DAYS) == set(GAME_CONFIG), "every scheduled game has its window"

    def design(strategy, game, count=None, objective=None):
        return fixed_design(strategy, game, row_trials(strategy) if count is None else count, objective)

    def space(strategy, game):
        return design(strategy, game, 8)[1]

    def span(distribution):
        return distribution.low, distribution.high

    # 2. what the objectives ask for
    lotto, pick3 = space("Markov", "lotto"), space("Markov", "pick3")
    assert span(lotto["markovMinOccurences"]) == (1, 1) and span(lotto["markovRecencyWeight"]) == (1.0, 1.0)
    assert span(lotto["markovSmoothingFactor"]) == (0.05, 5.0) and lotto["markovSmoothingFactor"].log is True
    assert "markovSoftMaxTemperature" not in lotto and "markovPairDecayFactor" not in lotto, "dead on a set game"
    assert span(pick3["markovSoftMaxTemperature"]) == (0.1, 1.0) and span(pick3["markovPairDecayFactor"]) == (0.1, 1.0)
    assert lotto["markovRecencyMode"].choices == ("linear", "log", "constant") and lotto["markovBlendMode"].choices == ("linear",)
    assert [span(space("Markov", game)["markovOrder"]) for game in ("lotto", "eurodreams", "cryptoweek", "sharesweek", "keno", "jokerplus", "crypto", "pick3")] \
        == [(1, 1), (1, 1), (1, 1), (1, 1), (1, 2), (1, 2), (1, 2), (1, 3)]
    mc = space("MarkovMonteCarlo", "sharesweek")
    assert span(mc["markovMcOrder"]) == (1, 1) and span(mc["markovMcMinOccurences"]) == (1, 1) and "markovMcPairDecayFactor" not in mc
    assert span(mc["markovMcNumSimulations"]) == (1000, 1000) and mc["markovMcSmoothingFactor"].log and "markovMcSoftMaxTemperature" in mc
    bayes, enhanced = space("MarkovBayesian", "lotto"), space("MarkovBayesianEnhanced", "vikinglotto")
    assert span(bayes["markovBayesianMinOccurences"]) == (0, 0) and bayes["markovBayesianSoftMaxTemperature"].log \
        and span(bayes["markovBayesianSoftMaxTemperature"]) == (0.05, 1.0) and span(bayes["markovBayesianAlpha"]) == (0.2, 0.9)
    assert span(enhanced["markovBayesianEnhancedMinOccurences"]) == (0, 0) and enhanced["markovBayesianEnhancedSoftMaxTemperature"].log \
        and span(enhanced["markovBayesianEnhancedSoftMaxTemperature"]) == (0.1, 1.0)
    assert design("PoissonMarkov", "lotto")[0] != [] and sorted(p["poissonMarkovWeight"] for p in design("PoissonMarkov", "lotto")[0]) == [0.25, 0.75]
    assert sorted(p["poissonMarkovWeight"] for p in design("PoissonMarkov", "keno", 15)[0]) == [0.25, 0.75], "duplicates are left out"
    assert "poissonMarkovNumberOfSimulations" not in space("PoissonMarkov", "lotto"), "read by nothing since the closed form"
    for strategy in ("PoissonMonteCarlo", "LaPlaceMonteCarlo", "HybridStatistical"):
        points, distributions = design(strategy, "lotto", 15)
        assert len(points) == 1 and not is_searched(distributions), (strategy, points)
    assert design("PoissonMonteCarlo", "pick3")[0] == [{"poissonMonteCarloWeightFactor": 1.0, POISSON_WINDOW_KEY: 100}]
    assert design("HybridStatistical", "keno")[0][0]["hybridStatisticalModelMinOcurrences"] == 1
    garch_points, garch = design("Garch", "crypto")
    assert len(garch_points) == 4 and garch["garchMean"].choices == ("constant",) and garch["garchDist"].choices == ("t",)
    assert span(garch["garchWindow"]) == (1250, 3000) and all(p["garchWindow"] % 250 == 0 for p in garch_points)
    hmm = {game: space("RegimeHmm", game) for game in ("crypto", "shares", "cryptoweek", "sharesweek")}
    assert [span(hmm[g]["regimeHmmMax"]) for g in hmm] == [(3, 6), (2, 4), (2, 4), (2, 4)]
    assert [span(hmm[g]["regimeHmmPenalty"]) for g in hmm] == [(0.25, 1.0), (0.25, 4.0), (0.25, 1.0), (0.25, 1.0)]
    assert all(hmm[g]["regimeHmmFeatures"].choices == ("returns",) and hmm[g]["regimeHmmWindow"].choices == (1500,)
               and span(hmm[g]["regimeHmmValidation"]) == (250, 250) and span(hmm[g]["regimeHmmShrinkage"]) == (0.2, 0.8) for g in hmm)
    assert len(design("RegimeHmm", "crypto")[0]) == 10
    keno_points, keno = design("KenoSubsetTuning", "keno")
    assert len(keno_points) == 8 and span(keno["weightedEnsembleSubsetTemperature"]) == (0.5, 0.5) \
        and {p["metaLearnerV2SubsetMode"] for p in keno_points} == {"top", "softmax"}

    # 3. the design: the same points on every call, each setting spread over its range on the points that ask for it
    points, _ = design("Markov", "lotto")
    assert points == design("Markov", "lotto")[0] and len(points) == 8 and design_signature(points) == design_signature(design("Markov", "lotto")[0])
    assert design("Markov", "euromillions")[0] != points, "another row and game, another design"
    within = [p for p in points if p["markovTransitionMode"] == "within"]
    column = [p for p in points if p["markovTransitionMode"] == "column"]
    assert len(within) == len(column) == 4 and all(p["markovAlpha"] == MARKOV_WITHIN_ALPHA for p in within)
    alphas = sorted(p["markovAlpha"] for p in column)
    assert alphas[0] < 0.33 and alphas[-1] > 0.77 and len(set(alphas)) == 4, alphas     # the whole range, on its own branch
    smoothing = sorted(p["markovSmoothingFactor"] for p in points)
    assert smoothing[0] < 0.09 and smoothing[-1] > 2.8 and len(set(smoothing)) == 8, smoothing
    assert sorted(sum(p["markovRecencyMode"] == mode for p in points) for mode in RECENCY_MODES) == [2, 3, 3]
    assert all(p["markovMinOccurences"] == 1 and p["markovBlendMode"] == "linear" and p["markovOrder"] == 1 for p in points)
    # a run's own ranges (--ranges, --choices) move the design; the row's default one is untouched
    ranged = sranges.with_ranges(objective_markov, sranges.parse("markovMinOccurences,1,9", "markovBlendMode,2,log,harmonic"))
    moved = design("Markov", "lotto", 8, ranged)[0]
    assert len({p["markovMinOccurences"] for p in moved}) > 3 and {p["markovBlendMode"] for p in moved} == {"harmonic", "log"}, moved

    # 4. FIXED_PARAMS is exactly what the objectives fix, row by row and game by game
    seen = set()
    for name, strategy in STRATEGIES.items():
        for game in ALL_GAME_CONFIG:
            if (strategy.get("games") and game not in strategy["games"]) or (helpers.is_positional_game(game) and name in DISABLED_FOR_POSITIONAL):
                continue
            row_points, distributions = design(name, game, 8)
            fixed = {key: row_points[0][key] for key in distributions
                     if all(key in p for p in row_points) and len({p[key] for p in row_points}) == 1}
            for key in distributions:
                is_fixed, value = fixed_value(key, game)
                assert is_fixed == (key in fixed), (name, game, key, is_fixed, fixed.get(key))
                if is_fixed:
                    assert value == fixed[key] and type(value) is type(fixed[key]), (name, game, key, value, fixed[key])
                    assert served_defaults(game)[key] == value, (key, served_defaults(game)[key], value)     # a revert serves it
                    seen.add(key)
                assert key in SERVED_DEFAULTS, f"the gate has no default for {key}"
    assert seen == set(FIXED_PARAMS), (seen ^ set(FIXED_PARAMS))
    assert fixed_value("markovOrder", "lotto") == (True, 1) and fixed_value("markovOrder", "pick3") == (False, None) \
        and fixed_value("garchDist", "lotto") == (False, None) and fixed_value("markovAlpha", "lotto") == (False, None)

    # the vote's simulations per game (2026-12-28), and the highest order that may stay served (ResetServedParams)
    assert fixed_value("markovMcNumSimulations", "euromillions") == (True, 64000) and fixed_value("markovMcNumSimulations", "lotto") == (True, 1000)
    assert served_defaults("euromillions")["markovMcNumSimulations"] == 64000 and SERVED_DEFAULTS["markovMcNumSimulations"] == 1000
    assert all(markov_mc_simulations(game) == 1000 for game in ALL_GAME_CONFIG if helpers.is_positional_game(game)), "sampled one by one there"
    assert SERVED_MAXIMA["markovOrder"]["jokerplus"] == SERVED_MAXIMA["markovMcOrder"]["jokerplus"] == 2 and SERVED_MAXIMA["markovOrder"]["pick3"] == 3 \
        and SERVED_MAXIMA["markovOrder"]["lotto"] == 1

    # 5. the gate's references: what production serves today outside the new ranges and lists is scored as it is
    module = globals()
    saved = {name: module[name] for name in ("run_backtest", "finish_trial", "build_market_models")}
    asked = {}
    module["run_backtest"] = lambda *args, **kwargs: {}
    module["finish_trial"] = lambda trial, summary: 1.0
    module["build_market_models"] = lambda dataPath, params: (asked.update(params) or {GARCH_NAME: None, HMM_NAME: None})
    try:
        served = {"markovSoftMaxTemperature": 0.42, "markovMinOccurences": 9, "markovAlpha": 0.2, "markovRecencyWeight": 1.59,
                  "markovRecencyMode": "constant", "markovPairDecayFactor": 0.35, "markovSmoothingFactor": 0.01, "markovBlendMode": "log",
                  "markovOrder": 3, "markovTransitionMode": "column", "markovPairScoringWeight": 0.0,
                  "markovMcSoftMaxTemperature": 0.4, "markovMcMinOccurences": 20, "markovMcAlpha": 0.7, "markovMcRecencyWeight": 1.4,
                  "markovMcRecencyMode": "log", "markovMcSmoothingFactor": 0.37, "markovMcOrder": 3, "markovMcNumSimulations": 1900,
                  "markovBayesianSoftMaxTemperature": 0.24, "markovBayesianMinOccurences": 14, "markovBayesianAlpha": 0.15,
                  "markovBayesianEnhancedSoftMaxTemperature": 0.42, "markovBayesianEnhancedAlpha": 0.4, "markovBayesianEnhancedMinOccurences": 19,
                  "poissonMonteCarloWeightFactor": 0.308, POISSON_WINDOW_KEY: 300, "poissonMarkovWeight": 0.48,
                  "laplaceMonteCarloNumberOfSimulations": 100, "hybridStatisticalModelSoftMaxTemperature": 0.3,
                  "hybridStatisticalModelAlpha": 0.5, "hybridStatisticalModelMinOcurrences": 19, "hybridStatisticalModelNumberOfSimulations": 300,
                  "garchMean": "ar1", "garchDist": "normal", "garchWindow": 500, "regimeHmmMax": 5, "regimeHmmPenalty": 3.0,
                  "regimeHmmValidation": 400, "regimeHmmWindow": 0, "regimeHmmFeatures": "returns,vol,mom", "regimeHmmVolLookback": 90,
                  "regimeHmmMomLookback": 30, "regimeHmmShrinkage": 0.05}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for name, strategy in STRATEGIES.items():
                if name == "KenoSubsetTuning":
                    continue
                game = "crypto" if strategy.get("games") else "lotto"
                fixed = optuna.trial.FixedTrial(dict(served))
                assert strategy["objective"](fixed, game, "/nonexistent", ALL_GAME_CONFIG[game], 30, None) == 1.0, name
                assert all(fixed.params[key] == served[key] for key in fixed.params), (name, fixed.params)
        # ... and the market rows are built with the served values, the lookbacks a served feature set reads included
        assert asked["regimeHmmFeatures"] == "returns,vol,mom" and asked["regimeHmmVolLookback"] == 90 and asked["garchDist"] == "normal", asked
        # a within-mode reference does not need the alpha's range: any served alpha is scored
        fixed = optuna.trial.FixedTrial({**served, "markovTransitionMode": "within", "markovAlpha": 0.91})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert objective_markov(fixed, "lotto", "/nonexistent", GAME_CONFIG["lotto"], 30, None) == 1.0 and fixed.params["markovAlpha"] == 0.91

        # 6. the study: enqueued points; a lottery row starts fresh every run, a market row's record continues
        module["finish_trial"] = lambda trial, summary: float(trial.params.get("markovSmoothingFactor", trial.params.get("garchWindow", 0)))
        verbosity = optuna.logging.get_verbosity()
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        try:
            with tempfile.TemporaryDirectory(dir="/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else None) as scratch:
                storage = f"sqlite:///{os.path.join(scratch, 'db.sqlite3')}"
                archive_dir = os.path.join(scratch, sarchive.ARCHIVE_DIR)
                archived = lambda: sorted(sarchive.read_archive(os.path.join(archive_dir, f))["trialCount"]
                                          for f in (os.listdir(archive_dir) if os.path.isdir(archive_dir) else []) if f.endswith(".json.gz"))
                # six runs' stamps, in the past: a study that starts fresh by itself is stamped now, after them
                s1, s2, s3, s4, s5, s6 = (f"202612{day}T060000Z" for day in ("01", "02", "03", "04", "05", "06"))
                assert study_history("Markov", None, s1) == {"": s1} and study_history("KenoSubsetTuning", None, s1) == {"": s1}
                assert study_history("Markov", {"": s3, "Markov": s1}, s2) == {"": s3, "Markov": s1}, "a later stamp of the run counts as it did"
                assert study_history("Markov", {"Markov": s1}, s2) == {"Markov": s1, "": s2}
                assert study_history("Markov", None, s1, continue_history=True) is None
                assert study_history("Garch", None, s1) is None and study_history("RegimeHmm", {"": s1}, s2) == {"": s1}, "the market rows continue"
                assert set(CONTINUED_ROWS) == {"Garch", "RegimeHmm"} and set(CONTINUED_ROWS) < set(STRATEGIES)

                def one_run(name, strategy, game, points_now, distributions_now, stamp, default_design=True, continue_history=False):
                    """The sequence __main__ runs for one study, without its gate."""
                    run = lambda trial: STRATEGIES[strategy]["objective"](trial, game, "/nonexistent", ALL_GAME_CONFIG[game], 30, None)
                    sarchive.ensure(name, storage, study_history(strategy, None, stamp, continue_history), tuner="statistics",
                                    game=game, row=strategy, log=None)
                    study = open_study(name, storage, quiet=True)
                    reason = fresh_start_reason(study, distributions_now, design_signature(points_now), default_design)
                    if reason:
                        sarchive.ensure(name, storage, {"": sarchive.stamp_now()}, tuner="statistics", game=game, row=strategy, log=None)
                        study = open_study(name, storage, quiet=True)
                    if default_design:
                        study.set_user_attr(DESIGN_ATTR, design_signature(points_now))
                    fail_stale_running_trials(study)
                    fail_waiting_trials(study)
                    known = {t.number for t in study.get_trials(deepcopy=False)}
                    enqueue_design(study, points_now, key=name)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        optimize_study(name, storage, run, len(points_now), parallel=1, ramp_seconds=0)
                    study = open_study(name, storage, quiet=True)
                    return reason, [t for t in study.get_trials(deepcopy=False) if t.number not in known], study

                # --- a lottery row: lotto Markov ---
                name = "lotto_Markov"
                points, distributions = fixed_design("Markov", "lotto", 3, key=name)
                signature = design_signature(points)
                lottery = lambda stamp, pts=points, **kw: one_run(name, "Markov", "lotto", pts, distributions, stamp, **kw)
                # a study of before 22 Dec 2026: the smoothing on a linear scale, the blend mode from three values
                old = open_study(name, storage, quiet=True)
                old.optimize(lambda trial: (trial.suggest_float("markovSmoothingFactor", 0.01, 1.0),
                                            trial.suggest_categorical("markovBlendMode", BLEND_MODES))[0], n_trials=4)
                why = fresh_start_reason(open_study(name, storage, quiet=True), distributions, signature, True)
                assert why and "cannot take this run's settings" in why and "markov" in why, why
                assert fresh_start_reason(open_study(name, storage, quiet=True), distributions, signature, False) == why, "a hand run too"
                # the first run: the old trials are archived and removed, the design's points are the study
                reason, mine, study = lottery(s1)
                assert reason is None and len(study.trials) == 3 and archived() == [4], (reason, len(study.trials), archived())
                assert [t.params for t in mine] == points and all(t.state == optuna.trial.TrialState.COMPLETE for t in mine), [t.params for t in mine]
                assert [t.user_attrs["design"]["point"] for t in mine] == [0, 1, 2] and mine[0].user_attrs["design"]["signature"] == signature
                assert study.user_attrs[DESIGN_ATTR] == signature and study.user_attrs[sarchive.ATTR] == s1
                # the next run starts fresh again: the same points, the study holds this run alone, the last run's
                # trials - and a point a killed run enqueued and never started - are in the archive
                study.enqueue_trial({"markovSmoothingFactor": 0.123})
                reason, mine, study = lottery(s2)
                assert reason is None and [t.params for t in study.trials] == points and len(mine) == 3 and archived() == [4, 4], archived()
                assert study.user_attrs[sarchive.ATTR] == s2
                newest = max(os.listdir(archive_dir))
                kept = sarchive.read_archive(os.path.join(archive_dir, newest))["trials"]
                assert [t["userAttrs"]["design"]["point"] for t in kept[:3]] == [0, 1, 2], "an archived trial names its design point"
                # --continue-history keeps the trials: the same points again in the same study; a point left waiting is failed
                study.enqueue_trial({"markovSmoothingFactor": 0.123})
                reason, mine, study = lottery(s3, continue_history=True)
                assert reason is None and [t.params for t in mine if t.state == optuna.trial.TrialState.COMPLETE] == points
                assert len(study.trials) == 3 + 1 + 3 and study.trials[3].state == optuna.trial.TrialState.FAIL, [t.state for t in study.trials]
                # ... a hand run with its own count adds its points and leaves the row's design in place
                more = fixed_design("Markov", "lotto", 2, key=name)[0]
                reason, mine, study = lottery(s4, pts=more, default_design=False, continue_history=True)
                assert reason is None and len(mine) == 2 and study.user_attrs[DESIGN_ATTR] == signature and len(study.trials) == 9
                # ... and when the row's default design changed (another count, other ranges) the study starts fresh by itself
                other = fixed_design("Markov", "lotto", 4, key=name)[0]
                reason, mine, study = lottery(s5, pts=other, continue_history=True)
                assert reason == "it holds another design than the row's default one" and len(study.trials) == 4, (reason, len(study.trials))
                assert archived() == [4, 4, 9], archived()
                # trials of before the fixed design that Optuna could still take: fresh for the default design only
                plain = "lotto_PoissonMarkov"
                open_study(plain, storage, quiet=True).optimize(lambda trial: trial.suggest_float("poissonMarkovWeight", 0.1, 1.0), n_trials=2)
                pm_points, pm_distributions = fixed_design("PoissonMarkov", "lotto", 2, key=plain)
                before = open_study(plain, storage, quiet=True)
                assert fresh_start_reason(before, pm_distributions, design_signature(pm_points), True) == "its trials are from before the fixed design"
                assert fresh_start_reason(before, pm_distributions, design_signature(pm_points), False) is None

                # --- a market row: crypto GARCH continues after the one fresh start its changed lists force ---
                name = "crypto_Garch"
                g_points, g_distributions = fixed_design("Garch", "crypto", 2, key=name)
                market = lambda stamp, **kw: one_run(name, "Garch", "crypto", g_points, g_distributions, stamp, **kw)
                open_study(name, storage, quiet=True).optimize(
                    lambda trial: (trial.suggest_int("garchWindow", 500, 3000, step=250), trial.suggest_categorical("garchDist", ["t", "normal"]),
                                   trial.suggest_categorical("garchMean", ["constant", "zero", "ar1"]))[0], n_trials=5)
                reason, mine, study = market(s1)
                assert reason and "cannot take this run's settings" in reason and len(study.trials) == 2 and archived() == [4, 4, 5, 9], (reason, archived())
                reason, mine, study = market(s2)
                assert reason is None and len(study.trials) == 4 and [t.params for t in study.trials] == g_points + g_points, "the record continues"
                assert [t.user_attrs["design"]["point"] for t in study.trials] == [0, 1, 0, 1] and archived() == [4, 4, 5, 9]
                # a run asked to start fresh (--fresh, the page's "start fresh") starts a market row's study fresh too
                later = "20991231T000000Z"       # after the stamp its own fresh start got a moment ago
                assert study_history("Garch", {"": later}, s3) == {"": later}
                sarchive.ensure(name, storage, study_history("Garch", {"": later}, s3), tuner="statistics", game="crypto", row="Garch", log=None)
                assert len(open_study(name, storage, quiet=True).trials) == 0 and archived() == [4, 4, 4, 5, 9]
        finally:
            optuna.logging.set_verbosity(verbosity)
    finally:
        module.update(saved)


def _self_check_gate():
    """
    The gate's margins (27 Oct 2026) on five of production's 24 Oct records, through TuningGate.challenge with their own
    scores (no backtest): (row, challenger, incumbent, default, the challenger's score_se). Each was replaced that day
    at margin 0 - the first two on the incumbent's very hit mean (0.70 and 0.88 a draw), keno MarkovBayesianEnhanched
    by the week's largest gap (0.86 SE), and the keno sub-selection and a Regime HMM row, the strategies the margin
    covers through this script too. Under GATE_SE_MARGIN and GATE_REVERT_MARGIN none is replaced or reverted; with
    se_margin 0 (--gate-se-margin 0) every one is replaced again, as it was. One 17 Oct record checks the revert's own
    margin: a default above the incumbent is served back without the challenger's margin.
    """
    w43 = [("euromillions HybridStatisticalModel", 0.6251, 0.6235, 0.4289, 0.0749),
           ("lotto Markov Model", 0.8006, 0.7886, 0.6235, 0.0771),
           ("keno MarkovBayesianEnhanched Model", -0.1134, -0.1675, -0.1774, 0.0625),
           ("keno KenoSubsetTuning", 0.3747, 0.3510, 0.1049, 0.1062),
           ("shares Regime HMM Model", -2.2848, -2.2898, -2.3370, 0.0106)]

    class Trial:
        def __init__(self, value, se):
            self.number, self.value, self.params = 1, value, {"knob": 2}
            self.state = optuna.trial.TrialState.COMPLETE
            self.user_attrs = {"tuning": {"score": value, "kind": "hits", "days": 90, "score_se": se}}

    class Study:
        def __init__(self, trial):
            self.trial, self.best_value = trial, trial.value
        def get_trials(self, deepcopy=False, states=None):
            return [self.trial]

    served = {"knob": 3}
    for row, ch, inc, default, se in w43:
        scores = {"incumbent": inc, "default": default}
        def run(**margins):
            return challenge(Study(Trial(ch, se)), set(), None, served, make_defaults({"knob": 1}, served), 10, row,
                             evaluate=lambda params, role: scores[role], **margins)["decision"]
        assert run(se_margin=GATE_SE_MARGIN, revert_margin=GATE_REVERT_MARGIN) == "kept", row
        assert run(se_margin=0.0) == "replaced", row

    # ... and the revert's own margin (GATE_REVERT_MARGIN) on lotto MarkovBayesianEnhanched of 17 Oct: the run's best
    # scored exactly the untuned default's +0.7552, 0.27 SE above the incumbent's +0.7307. Reverted that day at margin
    # 0, and still reverted under the one-SE challenger margin with the margin-free revert; with the challenger's margin
    # on the revert too (revert_margin None, the boosting and quantum tuners' rule) the weaker incumbent would stay
    scores = {"incumbent": 0.7307, "default": 0.7552}
    def revert(**margins):
        return challenge(Study(Trial(0.7552, 0.0893)), set(), None, served, make_defaults({"knob": 1}, served), 10,
                         "lotto MarkovBayesianEnhanched Model", evaluate=lambda params, role: scores[role], **margins)["decision"]
    assert revert(se_margin=GATE_SE_MARGIN, revert_margin=GATE_REVERT_MARGIN) == "reverted"
    assert revert(se_margin=GATE_SE_MARGIN) == "kept" and revert(se_margin=0.0) == "reverted"


def _self_check_page():
    """
    The Hyperopts page's wiring (12 Nov 2026) on a stub Backtester and DataLoader, a throwaway sqlite study and a temp
    result file - the sequence __main__ runs per strategy, without its argparse entry point:
      - the variety rule: a candidate whose ticket never changes is input_blind in its tuning record (lottery rows), a
        market game's row carries no variety fields, and the gate (variety=True) passes the blind trial over;
      - the result file: running -> progress after every trial (HyperoptRunner on_trial_done) -> "current" from the
        trial processes (role trial, its number, the window's last day) and from the gate's reference children (role
        incumbent/default) -> done with writes_between's params/modelScores/rows and challengerParams; failed on an
        exception; nothing at all without a result file.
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
            return [[1, 2, 3, 4, 5, 6]] * 40, None, None

    class StubBacktester:
        """A ticket per day that moves with the day - or the same ticket every day while stuck[0] is set."""
        def __init__(self, loader):
            self.loader, self.names = loader, []
        def add_model(self, name, model):
            self.names.append(name)
        def backtest(self, start_index=0, end_index=None, progress_callback=None, **kwargs):
            self.loader.load_numbers()
            rows = []
            for i in range(start_index, end_index):
                row = {"index": i, "actual": [1, 2, 3, 4, 5, 6]}
                for name in self.names:
                    row[f"{name}_hits"] = 1 + i % 2
                    row[f"{name}_prediction"] = [1, 2, 3, 4, 5, 6] if stuck[0] else [i % 40 + 1, 41, 42, 43, 44, 45]
                rows.append(row)
                if progress_callback is not None:
                    progress_callback(len(rows), rows)
            return rows
        def summarize(self, results):
            return {"models": {name: {"days": len(results)} for name in self.names}}

    module = globals()
    keys = ("Backtester", "DataLoader", "LOCKBOX", "RESULT_FILE", "RESULT_KEY", "CURRENT_ROLE", "CURRENT_TRIAL",
            "VARIETY_LINE")
    saved = {key: module[key] for key in keys}
    module["Backtester"], module["DataLoader"], module["LOCKBOX"] = StubBacktester, StubLoader, None
    verbosity = optuna.logging.get_verbosity()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    lotto = GAME_CONFIG["lotto"]
    try:
        # 1. the variety fields: stuck -> blind, moving -> not, a market game -> none
        module["VARIETY_LINE"] = 0.95
        stuck[0] = True
        blind = run_backtest("markov", None, "lotto", "/nonexistent", lotto, [], 30, None)["tuning"]
        assert blind["input_blind"] is True and blind["same_ticket_mean"] == 1.0 and blind["tickets"] == 30, blind
        stuck[0] = False
        moving = run_backtest("markov", None, "lotto", "/nonexistent", lotto, [], 30, None)["tuning"]
        assert moving["input_blind"] is False and moving["distinct_tickets"] == 30, moving
        market = run_backtest("markov", None, "crypto", "/nonexistent", GAME_CONFIG["crypto"], [], 30, None)["tuning"]
        assert "input_blind" not in market and variety_applies("lotto") and not variety_applies("crypto") \
            and not variety_applies("lotto", proper=True), market

        def objective(trial):
            knob = trial.suggest_float("markovAlpha", 0.1, 1.0)
            stuck[0] = knob > 0.9
            return finish_trial(trial, run_backtest("markov", None, "lotto", "/nonexistent", lotto, [], 30, None))

        with tempfile.TemporaryDirectory() as scratch:
            assert report_current(1, 30) is None and not os.listdir(scratch), "no result file: nothing written"
            result = os.path.join(scratch, "results", "run.json")
            storage = f"sqlite:///{os.path.join(scratch, 'db.sqlite3')}"
            name = "lotto_Markov"
            module["RESULT_FILE"], module["RESULT_KEY"] = result, name
            module["CURRENT_ROLE"], module["CURRENT_TRIAL"] = "trial", None
            served = {"markovAlpha": 0.5, "modelScores": {"Markov Model": 0.1}}
            before = copy.deepcopy(served)
            tres.write_result(result, name, tuner="statistics", game="lotto", row="Markov Model", status="running",
                              wanted=2, days=30, gate=True, varietyLine=0.95, startedAt=tres.now_iso())
            study = open_study(name, storage, quiet=True)
            known = {t.number for t in study.get_trials(deepcopy=False)}
            study.enqueue_trial({"markovAlpha": 0.95})   # stuck: input-blind
            study.enqueue_trial({"markovAlpha": 0.2})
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

            outcome = challenge(study, known, objective, served, make_defaults({"markovAlpha": 0.3}, served), 60, name,
                                variety=True, variety_rule=tres.variety_rule(0.95, "draws"), evaluate=watched)
            assert seen == ["incumbent", "default"] and module["CURRENT_ROLE"] == "trial", seen
            assert outcome["record"]["variety"]["blind_trials"] == [0] and outcome["trial"] == 1, outcome["record"]
            assert "95%" in outcome["record"]["variety"]["rule"]
            # the decision applied as __main__ applies it, and what it wrote
            served.setdefault("tuningGate", {})["Markov Model"] = outcome["record"]
            if outcome["params"] is not None:
                served.update(outcome["params"])
            after = copy.deepcopy(served)
            after["modelScores"]["Markov Model"] = 0.4
            writes = tres.writes_between(before, after, rows=["Markov Model"])
            assert writes["modelScores"] == {"Markov Model": 0.4} and "Markov Model" in writes["rows"], writes
            assert "tuningGate" not in writes["params"] and "modelScores" not in writes["params"], writes
            challenger = trial_params(study, outcome["trial"]) if outcome["decision"] != "replaced" else None
            tres.write_result(result, name, status="done", current=None, decision=outcome["decision"],
                              reason=outcome["reason"], summary=outcome["summary"], record=outcome["record"],
                              challengerParams=challenger, finishedAt=tres.now_iso(),
                              progress=tres.trial_progress(study.get_trials(deepcopy=False), known), **writes)
            entry = json.load(open(result))["studies"][name]
            assert entry["status"] == "done" and entry["current"] is None and entry["rows"]["Markov Model"]["variety"]
            assert entry["decision"] in ("replaced", "reverted", "kept") and entry["modelScores"] == {"Markov Model": 0.4}
            assert challenger in (None, {"markovAlpha": 0.2}), challenger
            tres.safe_write_result(result, "lotto_Poisson", status="failed", current=None, error="boom")
            assert json.load(open(result))["studies"]["lotto_Poisson"]["status"] == "failed"

        # 2. KenoSubsetTuning: the day's subsets are its ticket - a table whose tickets move is not blind, one stuck
        #    ticket is (the whole table the same every day)
        def subset_tuning(days):
            _KENO_SUBSET_TUNING_CACHE[keno_table_key("keno-selfcheck", "/nonexistent")] = {"subset_sizes": [5], "days": days}
            try:
                fixed = optuna.trial.FixedTrial({"weightedEnsembleSubsetMode": "top", "weightedEnsembleSubsetTemperature": 0.5,
                                                 **{mode: "top" for _f, mode, _t in KENO_SUBSET_META_ROWS.values()},
                                                 **{temp: 0.5 for _f, _m, temp in KENO_SUBSET_META_ROWS.values()}})
                objective_keno_subset_tuning(fixed, "keno-selfcheck", "/nonexistent", GAME_CONFIG["keno"], 30, None)
                return fixed.user_attrs["tuning"]
            finally:
                _KENO_SUBSET_TUNING_CACHE.pop(keno_table_key("keno-selfcheck", "/nonexistent"), None)

        def day(first):
            ticket = list(range(first, first + 20))
            return {"actual": list(range(1, 21)), "weighted_ticket": ticket,
                    "weighted_scores": {n: 1.0 / (1 + k) for k, n in enumerate(ticket)}}
        assert subset_tuning([day(1 + k) for k in range(10)])["input_blind"] is False
        assert subset_tuning([day(1)] * 10)["input_blind"] is True
    finally:
        for key, value in saved.items():
            module[key] = value
        stuck[0] = False
        optuna.logging.set_verbosity(verbosity)


def _self_check_lockbox():
    """
    The lockbox wiring (26 Oct 2026) on a stub Backtester and DataLoader: 100 dated draws, a 90-day window, 22 of its
    days in the lockbox and every one of them a perfect day for the model - if any reached a score it would show.
    """
    import tempfile
    import warnings
    from datetime import timedelta
    from src.Lockbox import parse

    dates = [datetime(2026, 1, 1) + timedelta(days=i) for i in range(100)]
    box = parse({"from": "2026-01-21", "to": "2026-02-11"})   # rows 20..41: 22 days of the window (rows 10..99)
    locked = {i for i, when in enumerate(dates) if box["from"] <= when.date() <= box["to"]}
    assert len(locked) == 22 and lockbox_window(dates, DEFAULT_DAYS, box) == (22, 68)

    class StubLoader:
        def setDataPath(self, path): pass
        def setGameRange(self, low, high): pass
        def setDrawSize(self, size): pass
        def load_numbers(self, **kwargs):
            self.dates = list(dates)
            return [[1, 2, 3, 4, 5, 6]] * len(dates), None, None

    class StubBacktester:
        """Rows like Backtester.backtest's: a lockbox day hits all six, any other day one; the keno table's tickets too."""
        def __init__(self, loader):
            self.loader, self.names = loader, []
        def add_model(self, name, model):
            self.names.append(name)
        def backtest(self, start_index=0, end_index=None, **kwargs):
            self.loader.load_numbers()   # the real one reloads the history it runs on, dates included
            rows = []
            for i in range(start_index, end_index):
                row = {"index": i, "actual": list(range(1, 21))}
                for name in self.names:
                    row[f"{name}_hits"] = 6 if i in locked else 1
                    row[f"{name}_prediction"] = list(range(1, 21)) if i in locked else list(range(51, 71))
                rows.append(row)
            return rows
        def summarize(self, results):
            return {"models": {name: {"days": len(results)} for name in self.names}}

    module = globals()
    saved = {key: module[key] for key in ("Backtester", "DataLoader", "LOCKBOX", "SERVED_KENO_SUBSETS", "build_models",
                                          "prepare_foundation_scores")}
    module["Backtester"], module["DataLoader"] = StubBacktester, StubLoader
    verbosity = optuna.logging.get_verbosity()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    try:
        lotto = GAME_CONFIG["lotto"]
        module["LOCKBOX"] = None
        assert lockbox_days("/nonexistent", lotto, DEFAULT_DAYS) == (0, None), "no lockbox: nothing withheld, nothing loaded"
        open_box = run_backtest("markov", None, "lotto", "/nonexistent", lotto, [], DEFAULT_DAYS, None)["tuning"]
        assert open_box["days"] == 90 and open_box["hits_mean"] > 1.0, open_box
        module["LOCKBOX"] = box
        assert lockbox_days("/nonexistent", lotto, DEFAULT_DAYS) == (22, 68), "the count __main__ logs and records"
        tuning = run_backtest("markov", None, "lotto", "/nonexistent", lotto, [], DEFAULT_DAYS, None)["tuning"]
        assert tuning["days"] == 68 and tuning["hits_mean"] == 1.0 and tuning["score_se"] == 0.0, tuning
        # each scored day of the series carries its draw's date (2026-12-23), the lockbox days are not in it
        assert tuning["day_dates"] == [dates[i].date().isoformat() for i in range(10, 100) if i not in locked], tuning.get("day_dates")
        # a gate reference is the objective driven by a FixedTrial (TuningGate.evaluate_reference): the same 68 days,
        # so the incumbent, the default and the standard error a margin is taken in never see the lockbox either
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fixed = optuna.trial.FixedTrial({key: SERVED_DEFAULTS[key] for key in (
                "markovSoftMaxTemperature", "markovMinOccurences", "markovAlpha", "markovRecencyWeight", "markovRecencyMode",
                "markovPairDecayFactor", "markovSmoothingFactor", "markovBlendMode", "markovOrder", "markovTransitionMode")})
            assert objective_markov(fixed, "lotto", "/nonexistent", lotto, DEFAULT_DAYS, None) == tuning["score"]
            assert fixed.user_attrs["tuning"]["days"] == 68
        # the keno subset day table: built on the same window, its lockbox days left out before any day is scored
        module["SERVED_KENO_SUBSETS"] = [5, 6]
        module["build_models"] = lambda *args, **kwargs: {"Markov Model": object()}
        module["prepare_foundation_scores"] = lambda *args, **kwargs: None
        here = os.getcwd()
        with tempfile.TemporaryDirectory() as scratch:   # no bestParams_keno.json, no meta artifacts: the weighted row only
            os.chdir(scratch)
            try:
                table = build_keno_ensemble_day_data("keno", "/nonexistent", GAME_CONFIG["keno"], DEFAULT_DAYS, None)
                module["LOCKBOX"] = None
                whole = build_keno_ensemble_day_data("keno", "/nonexistent", GAME_CONFIG["keno"], DEFAULT_DAYS, None)
            finally:
                os.chdir(here)
        assert len(table["days"]) == 68 and len(whole["days"]) == 90, (len(table["days"]), len(whole["days"]))
        assert all(day["weighted_ticket"] == list(range(51, 71)) for day in table["days"]), "a lockbox day reached the table"
    finally:
        for key, value in saved.items():
            module[key] = value
        optuna.logging.set_verbosity(verbosity)


def _check_keno_scores(i):
    """A stub base model's keno scores on table day i: a ranking that moves with the day."""
    return {n: ((n * 7 + i) % 70) / 70.0 for n in range(1, 71)}


def _check_keno_day_table(root, dates, days=DEFAULT_DAYS, names=("Markov Model",), scores_of=None, tickets_of=None,
                          started_in=None, settings_seen=None):
    """
    build_keno_ensemble_day_data on `root` (its data/models/keno is what the step reads), with a stub DataLoader and
    Backtester over `dates`: every row carries "<name>_scores" for the given base models (scores_of(name, i), None: the
    row left none; tickets_of(name, i): its ticket, by default the top of the scores). Returns (table, log lines).
    started_in (2027-01-02): None starts the step in `root`, as the tuner is; a folder starts it there and hands `root`
    as the argument. settings_seen: a list that is given the settings file the step read (what it hands build_models).
    """
    scores_of = scores_of or (lambda name, i: _check_keno_scores(i))
    tickets_of = tickets_of or (lambda name, i: sorted(scores_of(name, i), key=lambda n: -scores_of(name, i)[n])[:20])
    import contextlib
    import io

    class StubLoader:
        def setDataPath(self, path): pass
        def setGameRange(self, low, high): pass
        def setDrawSize(self, size): pass
        def load_numbers(self, **kwargs):
            self.dates = list(dates)
            return [list(range(1, 21))] * len(dates), None, None

    class StubBacktester:
        def __init__(self, loader):
            self.loader = loader
        def add_model(self, name, model): pass
        def backtest(self, start_index=0, end_index=None, **kwargs):
            self.loader.load_numbers()
            rows = []
            for i in range(start_index, end_index):
                row = {"index": i, "actual": [(i + k) % 70 + 1 for k in range(20)]}
                for name in names:
                    if scores_of(name, i):
                        row[f"{name}_scores"] = scores_of(name, i)
                    row[f"{name}_prediction"] = tickets_of(name, i)
                rows.append(row)
            return rows

    module = globals()
    saved = {key: module[key] for key in ("Backtester", "DataLoader", "LOCKBOX", "SERVED_KENO_SUBSETS", "build_models",
                                          "prepare_foundation_scores")}
    module.update(Backtester=StubBacktester, DataLoader=StubLoader, LOCKBOX=None, SERVED_KENO_SUBSETS=[5],
                  build_models=lambda *args, **kwargs: (settings_seen.append(dict(args[1])) if settings_seen is not None else None)
                  or dict.fromkeys(names, object()),
                  prepare_foundation_scores=lambda *args, **kwargs: None)
    here, said = os.getcwd(), io.StringIO()
    try:
        os.chdir(root if started_in is None else started_in)
        with contextlib.redirect_stdout(said):
            if started_in is None:
                table = build_keno_ensemble_day_data("keno", "/nonexistent", GAME_CONFIG["keno"], days, None)
            else:
                table = build_keno_ensemble_day_data("keno", "/nonexistent", GAME_CONFIG["keno"], days, None, root=root)
    finally:
        os.chdir(here)
        module.update(saved)
    return table, said.getvalue().splitlines()


def _self_check_keno_vote():
    """
    The keno step tunes the vote that is served (2026-12-23): on 90 stub days its weighted ticket and every
    sub-selection cut from it - top, and softmax from the same random state - are those of the row
    Predictor.addWeightedEnsemblePrediction assembles from the same rows, with the OrderStatistics Baseline in the day
    and an out-of-sample score in one gate record. Three rows: two whose tickets are the modes of the order statistics
    but whose own scores say otherwise, one that left no scores.
    """
    import tempfile
    from datetime import timedelta
    import numpy as np
    import Predictor

    modes = [1, 4, 8, 12, 15, 19, 23, 26, 30, 34, 37, 41, 45, 48, 52, 56, 59, 63, 67, 70]
    names = ("Markov Model", "PoissonMonteCarlo Model", "Chronos Model")

    def scores_of(name, i):
        if name == "Chronos Model":
            return None
        return {n: float(v) for n, v in enumerate(np.random.default_rng([i, len(name)]).random(70), start=1)}

    def tickets_of(name, i):
        return list(modes) if name != "Chronos Model" else sorted((i + 3 * k) % 70 + 1 for k in range(20))

    served = {"use_5": True, "use_9": True, **{f"use_{n}": False for n in (6, 7, 8, 10)}, "knob": 1,
              "modelScores": {"Markov Model": 0.9, "PoissonMonteCarlo Model": 0.1, "Chronos Model": 0.1},
              "tuningGate": {name: {"servedScoreOos": score, "served_params": {"knob": 1}}
                             for name, score in zip(names, (0.1, 0.4, 0.2))}}
    dates = [datetime(2026, 8, 1) + timedelta(days=i) for i in range(120)]
    with tempfile.TemporaryDirectory() as root:
        with open(os.path.join(root, "bestParams_keno.json"), "w") as out:
            json.dump(served, out)
        table, _lines = _check_keno_day_table(root, dates, names=names, scores_of=scores_of, tickets_of=tickets_of)
    assert len(table["days"]) == 90, len(table["days"])
    as_membership = 0
    for i, day in zip(range(30, 120), table["days"]):
        for mode in ("top", "softmax"):
            rows = [{"name": name, "predictions": [tickets_of(name, i)]} for name in names]
            rows.append({"name": "OrderStatistics Baseline", "predictions": [list(modes)]})
            for row in rows[:-1]:
                Predictor.applyMultiPick("keno", row, scores_of(row["name"], i))
            Predictor.applyMultiPick("keno", rows[-1], {n: 1.0 for n in modes})
            current = {"newPrediction": rows}
            np.random.seed(i)
            Predictor.addWeightedEnsemblePrediction(current, "keno", model_scores=served["modelScores"],
                                                    bestParams_json_object={**served, "weightedEnsembleSubsetMode": mode})
            row = current["newPrediction"][-1]
            assert row["name"] == "WeightedEnsemble Model" and set(row["predictions"][0]) == set(day["weighted_ticket"]), (i, row)
            np.random.seed(i)
            cut = [helpers.generate_subset_from_scores(day["weighted_scores"], day["weighted_ticket"], size, mode=mode,
                                                       temperature=KENO_SUBSET_TEMPERATURE) for size in (5, 9)]
            assert [sorted(s) for s in row["predictions"][1:]] == cut, (i, mode, row["predictions"][1:], cut)
        old = helpers.build_weighted_ensemble_prediction(helpers.count_number_frequencies_from_new_prediction(
            {"newPrediction": [{"name": name, "predictions": [tickets_of(name, i)]} for name in names]},
            model_scores=served["modelScores"]), 20)["predictions"][0]
        as_membership += set(old) == set(day["weighted_ticket"])
    assert as_membership == 0, "the membership vote under modelScores was another ticket on every one of these days"

    # the step's score names its days: two settings are compared day by day, and a served one is followed out of sample
    tuning = score_keno_subsets({"subset_sizes": [5], "days": table["days"]}, {"weighted": ("top", 0.5)})
    assert tuning["day_keys"] == tuning["day_dates"] == [d.date().isoformat() for d in dates[30:]] and len(tuning["day_values"]) == 90, tuning


def _self_check_keno_table_key():
    """
    The Keno day table is the table of its draws (2027-01-02, keno_table_key): two histories on one calendar, written
    to one data path one after the other, each get a table of their own; the same draws are built once; a later
    origin (the file grown) and another root are tables of their own; the design of the step reads the rows of the
    run's table. Real year files in a temporary folder, the build itself a stand-in that says which draws it read.
    """
    import tempfile
    from datetime import timedelta

    module = globals()
    cfg = GAME_CONFIG["keno"]
    first_day = datetime(2026, 9, 1)

    def write(folder, count, shift):
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "keno-gamedata-NL-2026.csv"), "w") as handle:
            handle.write("Datum;" + ";".join(f"Nummer {c + 1}" for c in range(20)) + "\n")
            for i in reversed(range(count)):
                handle.write(f"{first_day + timedelta(days=i):%Y-%m-%d};" + ";".join(str((i * 3 + shift + c) % 70 + 1) for c in range(20)) + "\n")

    built = []

    def build(dataset_name, dataPath, game_cfg, days_to_rebuild, years_back, root=None):
        with open(os.path.join(dataPath, "keno-gamedata-NL-2026.csv")) as handle:
            newest = handle.read().splitlines()[1]
        built.append((newest[:13], root))
        return {"subset_sizes": [5], "days": [], "meta_rows": [], "of": newest}

    def ask(folder, root=None):
        trial = optuna.trial.FixedTrial({})
        assert objective_keno_subset_tuning(trial, "keno", folder, cfg, 30, None, root=root) == float("-inf")
        return _KENO_SUBSET_TUNING_CACHE[keno_table_key("keno", folder, root)]["of"]

    saved, held = module["build_keno_ensemble_day_data"], dict(_KENO_SUBSET_TUNING_CACHE)
    module["build_keno_ensemble_day_data"] = build
    try:
        _KENO_SUBSET_TUNING_CACHE.clear()
        with tempfile.TemporaryDirectory() as scratch:
            folder, root = os.path.join(scratch, "data", "trainingData", "keno"), os.path.join(scratch, "root")
            os.makedirs(root)
            write(folder, 40, 0)
            planted = ask(folder, root)
            assert ask(folder, root) == planted and ask(folder + os.sep, root) == planted and len(built) == 1, "the same draws: one table"
            write(folder, 40, 0)
            assert ask(folder, root) == planted and len(built) == 1, "the same draws written again: the same table"
            write(folder, 40, 7)                                        # the same forty dates, other draws
            fair = ask(folder, root)
            assert len(built) == 2 and fair != planted and fair[:10] == planted[:10], \
                f"another history on the same calendar gets a table of its own ({built})"
            assert len(_KENO_SUBSET_TUNING_CACHE) == 1, "the first history's table left the cache"
            write(folder, 41, 7)                                        # the next origin: one draw more
            assert ask(folder, root)[:10] == "2026-10-11" and len(built) == 3, "a later origin is another table"
            other_root = os.path.join(scratch, "other")
            os.makedirs(other_root)
            ask(folder, other_root)
            assert len(built) == 4 and [named for _, named in built] == [root, root, root, other_root], "another root is another table, built on that root"
            assert ask(folder, root) and ask(folder, other_root) and len(built) == 4 and len(_KENO_SUBSET_TUNING_CACHE) == 2
            # started in the root without naming it: the same key as naming it (the default is the working directory)
            here = os.getcwd()
            try:
                os.chdir(root)
                assert keno_table_key("keno", folder) == keno_table_key("keno", folder, root) == keno_table_key("keno", folder, root + os.sep)
            finally:
                os.chdir(here)
            # the step's design reads the rows of the run's own table, and every row without one
            _KENO_SUBSET_TUNING_CACHE[keno_table_key("keno", folder, root)] = {"subset_sizes": [5], "days": [{}], "meta_rows": ["meta"]}
            own = set(fixed_design("KenoSubsetTuning", "keno", 4, dataPath=folder, root=root)[1])
            every = set(fixed_design("KenoSubsetTuning", "keno", 4)[1])
            assert own == {"weightedEnsembleSubsetMode", "weightedEnsembleSubsetTemperature", "metaLearnerSubsetMode", "metaLearnerSubsetTemperature"}, own
            assert every == own | {key for _f, mode, temp in KENO_SUBSET_META_ROWS.values() for key in (mode, temp)} and len(every) > len(own)
            _KENO_SUBSET_TUNING_CACHE[keno_table_key("keno", folder, other_root)] = {"subset_sizes": [5], "days": [{}], "meta_rows": []}
            assert set(fixed_design("KenoSubsetTuning", "keno", 4, dataPath=folder, root=other_root)[1]) == {
                "weightedEnsembleSubsetMode", "weightedEnsembleSubsetTemperature"}, "the other root's table holds no meta row"
            assert keno_table_key("keno", "/nonexistent") not in _KENO_SUBSET_TUNING_CACHE, "the design's own key is given back"
            # the run itself hands its data path to the design (2027-01-02, review of that day): without it the step's
            # design asks for every row, not for the rows of the run's table, and no check above runs that part
            with open(os.path.abspath(__file__), encoding="utf-8") as handle:
                run_part = handle.read().split('\nif __name__ == "__main__":')[-1]
            assert run_part.count("rangedObjective, key=studyName, dataPath=dataPath)") == 2 == run_part.count("fixed_design("), \
                "the run hands its data path to both of its fixed_design calls"
            assert "kenoTableKey = keno_table_key(dataset_name, dataPath)" in run_part and "_KENO_SUBSET_TUNING_CACHE[dataset_name]" not in run_part, \
                "the run keeps and reads its day table under keno_table_key"
            # the data path is part of the key: the same draws under another path are another table
            twin_folder = os.path.join(scratch, "twin", "keno")
            write(twin_folder, 40, 7)
            write(folder, 40, 7)
            assert data_fingerprint(twin_folder) == data_fingerprint(folder) and keno_table_key("keno", twin_folder, root) != keno_table_key("keno", folder, root)
            # the control: without the folder's content in the key (the game's name stood for the draws until that
            # day), the second history is handed the first one's table
            reading = module["data_fingerprint"]
            module["data_fingerprint"] = lambda folder: None
            try:
                _KENO_SUBSET_TUNING_CACHE.clear()
                del built[:]
                write(folder, 40, 0)
                first = ask(folder, root)
                write(folder, 40, 7)
                assert ask(folder, root) == first and len(built) == 1, "the control: a key without the draws reuses the first table"
            finally:
                module["data_fingerprint"] = reading
    finally:
        module["build_keno_ensemble_day_data"] = saved
        _KENO_SUBSET_TUNING_CACHE.clear()
        _KENO_SUBSET_TUNING_CACHE.update(held)


def _self_check_keno_subset_copies():
    """
    KenoSubsetTuning ranks the meta rows with their out-of-sample copies only (21 Dec 2026): 120 daily draws, the
    newest 90 the window. A copy fitted through the day before the window ranks every window day; a copy fitted into
    the window ranks only the days after its newest training day; a row with its served artifact only (fitted on the
    window's days, what the step used until then), or with a copy that does not say what it was fitted on, is left out
    of the table, the trials and the gate. No scored day is one of the training days of the copy that ranked it.
    """
    import tempfile
    import numpy as np
    from datetime import timedelta
    from sklearn.linear_model import LogisticRegression
    from src.Lockbox import iso_day

    dates = [datetime(2026, 8, 1) + timedelta(days=i) for i in range(120)]
    iso = [iso_day(d) for d in dates]
    features = np.array([[s] for s in _check_keno_scores(0).values()])
    labels = np.array([1 if n <= 20 else 0 for n in range(1, 71)])

    def artifact(train_days=None):
        out = {"model": LogisticRegression().fit(features, labels), "feature_names": ["Markov Model"],
               "min_number": 1, "max_number": 70, "draw_size": 20}
        if train_days is not None:
            out.update(train_dates=list(train_days), trained_through=max(train_days))
        return out

    with tempfile.TemporaryDirectory() as root:
        copies = {"meta": artifact(iso[:30]), "meta_v2": artifact(iso[:60]), "quantum_vqc": artifact()}
        for row, copy_artifact in copies.items():
            out = keno_subset_tuning_artifact_path(root, "keno", KENO_SUBSET_META_ROWS[row][0])
            os.makedirs(os.path.dirname(out), exist_ok=True)
            joblib.dump(copy_artifact, out)
        # the served artifact of quantum_kernel, fitted on the whole table - the step must not rank with it
        joblib.dump(artifact(iso), os.path.join(root, "data", "models", "keno", KENO_SUBSET_META_ROWS["quantum_kernel"][0]))
        table, lines = _check_keno_day_table(root, dates)
        # the root as an argument (2027-01-02): started somewhere else, the step reads this root's copies and settings
        # - the same table - and never the ones of the folder it was started in
        with tempfile.TemporaryDirectory() as elsewhere:
            named, named_lines = _check_keno_day_table(root, dates, started_in=elsewhere)
            assert named == table and named_lines == lines, "the root as an argument: the same table as started in the root"
            stray = keno_subset_tuning_artifact_path(elsewhere, "keno", KENO_SUBSET_META_ROWS["quantum_kernel"][0])
            os.makedirs(os.path.dirname(stray), exist_ok=True)
            joblib.dump(artifact(iso[:30]), stray)
            assert _check_keno_day_table(root, dates, started_in=elsewhere)[0] == table, "a copy in the folder the step was started in is not read"
            there, _ = _check_keno_day_table(elsewhere, dates)
            assert there["meta_rows"] == ["quantum_kernel"] != table["meta_rows"], "the control: started there without the argument, that folder's copies rank"
            # the settings file too (2027-01-02, review of that day: nothing above failed with bestParams still read
            # from the start folder): the step reads the named root's file, never the one of the folder it was started in
            for folder, settings in ((root, {"madeIn": "the named root"}), (elsewhere, {"madeIn": "the start folder"})):
                with open(os.path.join(folder, "bestParams_keno.json"), "w") as handle:
                    json.dump(settings, handle)
            seen = []
            assert _check_keno_day_table(root, dates, started_in=elsewhere, settings_seen=seen)[0] == table \
                and seen == [{"madeIn": "the named root"}], f"the settings of the folder the step was started in are not read ({seen})"
            _check_keno_day_table(elsewhere, dates, settings_seen=seen)
            assert seen[1:] == [{"madeIn": "the start folder"}], "the control: started there, that folder's settings are read"
            os.remove(os.path.join(root, "bestParams_keno.json"))

    days = table["days"]
    assert len(days) == 90 and [day["day"] for day in days] == iso[30:], [day["day"] for day in days][:3]
    assert table["meta_rows"] == ["meta", "meta_v2"], table["meta_rows"]
    for row in ("meta", "meta_v2"):
        for day in days:
            if day[f"{row}_ticket"] is not None:
                assert day["day"] > copies[row]["trained_through"] and day["day"] not in copies[row]["train_dates"], (row, day["day"])
    assert sum(day["meta_ticket"] is not None for day in days) == 90, "a copy fitted before the window ranks every day of it"
    assert sum(day["meta_v2_ticket"] is not None for day in days) == 60, "a copy fitted into the window: only the days after it"
    assert all(day[f"{row}_ticket"] is None for day in days for row in ("quantum_kernel", "quantum_vqc", "classical_svm"))
    assert any("meta_v2's copy was fitted through 2026-09-29 - 30 of the table's 90 days" in line for line in lines), lines
    assert any("quantum_kernel has no out-of-sample copy" in line for line in lines), lines
    assert any("the copy of quantum_vqc does not say which days it was fitted on" in line for line in lines), lines

    # the trials and the gate's references suggest only the rows the table holds
    copies_key = keno_table_key("keno-copies", "/nonexistent")
    _KENO_SUBSET_TUNING_CACHE[copies_key] = table
    verbosity = optuna.logging.get_verbosity()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    try:
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=1))
        study.optimize(lambda trial: objective_keno_subset_tuning(trial, "keno-copies", "/nonexistent", GAME_CONFIG["keno"], 90, None),
                       n_trials=3)
        wanted = {"weightedEnsembleSubsetMode", "weightedEnsembleSubsetTemperature", "metaLearnerSubsetMode",
                  "metaLearnerSubsetTemperature", "metaLearnerV2SubsetMode", "metaLearnerV2SubsetTemperature"}
        assert all(set(t.params) == wanted for t in study.trials), [sorted(t.params) for t in study.trials]
        # a table built before 21 Dec 2026 (no "meta_rows"): the rows are read off its days
        _KENO_SUBSET_TUNING_CACHE[copies_key] = {key: value for key, value in table.items() if key != "meta_rows"}
        fixed = optuna.trial.FixedTrial({**study.trials[0].params, "quantumVqcSubsetMode": "top"})
        objective_keno_subset_tuning(fixed, "keno-copies", "/nonexistent", GAME_CONFIG["keno"], 90, None)
        assert "quantumVqcSubsetMode" not in fixed.params and "metaLearnerV2SubsetMode" in fixed.params, fixed.params
    finally:
        _KENO_SUBSET_TUNING_CACHE.pop(copies_key, None)
        optuna.logging.set_verbosity(verbosity)

    # the day table's meta ticket is the served one (21 Dec 2026, keno_meta_ticket): ranked by the model's ranking
    # score and stored most-probable-first. A model whose probabilities are one constant (keno's quantum artifact of
    # 20 Dec 2026) but whose decision prefers the highest numbers: the ticket is 70, 69, ... - by predict_proba and
    # sorted it was 51..70 ascending, and a "top" subset of it took the lowest of those numbers
    class ConstantProbability:
        def predict_proba(self, X):
            return np.full((len(X), 2), 0.5)

        def rank_scores(self, X):
            return np.arange(len(X), dtype=float)

    flat = {"model": ConstantProbability(), "feature_names": ["Markov Model"], "min_number": 1, "max_number": 70, "draw_size": 20}
    ticket, scores = keno_meta_ticket(flat, {"Markov Model_scores": _check_keno_scores(0)})
    assert ticket == list(range(70, 50, -1)), ticket
    assert helpers.generate_subset_from_scores(scores, ticket, 5, mode="top") == [66, 67, 68, 69, 70]
    logistic = artifact()
    ticket, scores = keno_meta_ticket(logistic, {"Markov Model_scores": _check_keno_scores(3)})
    # equal scores go to the higher number, as in Predictor.rankByModel
    assert ticket == sorted(scores, key=lambda n: (-scores[n], -n))[:20] and ticket != sorted(ticket), ticket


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
            '-d', '--days', type=int, default=None,
            help='Backtest window in draws, for every trial and for the gate\'s references. Default (22 Dec 2026): '
                 'per game, SCORED_DAYS - 360 for the daily games, 300 for Lotto and EuroMillions, 150 for EuroDreams '
                 'and Vikinglotto, 100 and 200 for the week games; the keno sub-selection step and any other game '
                 f'{DEFAULT_DAYS}. Given, it is the window of every row and game of the run.')
        parser.add_argument(
            '-t', '--trials', type=int, default=None,
            help='Points of the fixed design per study. Default (22 Dec 2026): per row, ROW_TRIALS - Markov and '
                 'MarkovMonteCarlo 8, MarkovBayesian and Enhanced 6, PoissonMarkov 2, GARCH 4, Regime HMM 10, the keno '
                 'sub-selections 8, and one for a row without a searched setting. Given, it is the count for every row '
                 'of the run (a row without a searched setting still runs its one configuration).')
        parser.add_argument(
            '--gate-margin', type=float, default=0.0,
            help='How much this run\'s best trial must beat the served parameters AND the untuned '
                 'defaults by - both re-scored on the same window - before it replaces them '
                 '(src/TuningGate.py). 0 = any improvement beyond --gate-se-margin standard errors (the larger of the '
                 'two margins applies).')
        parser.add_argument(
            '--gate-se-margin', type=float, default=GATE_SE_MARGIN,
            help='The margin in standard errors (27 Oct 2026), since 22 Dec 2026 of the paired day-by-day difference '
                 'against each reference and on top of what the best of the run\'s trials gains by being chosen '
                 '(src/TuningGate.py). 0 = any gain replaces.')
        parser.add_argument(
            '--gate-revert-margin', type=float, default=GATE_REVERT_MARGIN,
            help='How much the untuned defaults must score above the served parameters to be served back when the '
                 'challenger is not written. 0 (default) = any amount: the defaults are not picked from trials.')
        parser.add_argument(
            '--no-gate', action='store_true',
            help='Write this run\'s best trial without comparing it to what is served. Never the '
                 'study\'s all-time best any more: that is how one lucky window locked itself in.')
        parser.add_argument(
            '--trial-timeout', type=int, default=1200,
            help='Wall-clock budget in seconds per tuning trial; a trial over budget is pruned '
                 '(recorded, not scored). Statistical trials take seconds, this catches runaways.')
        parser.add_argument(
            '-s', '--strategies',
            type=str,
            default=",".join(DEFAULT_STRATEGIES),
            help='Comma-separated list of strategies, e.g. "PoissonMonteCarlo,Markov,...". The default is every '
                 'strategy but KenoSubsetTuning, which the weekly chain runs as its own step after '
                 'TrainMetaLearner.py (-g keno -s KenoSubsetTuning).'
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
                 'its scored backtest draws or more is input-blind - neither written nor served back (lottery games '
                 'only). 0.5-1.0 (or 50-100); default the setting in config/tuning.json, else %g.'
                 % tres.DEFAULT_VARIETY_LINE)

        parser.add_argument(
            '--ranges', type=str, default='',
            help='Other search ranges for this run (1 Dec 2026, src/SearchRanges.py): key,minimum,maximum for every '
                 'key, e.g. "markovAlpha,0.2,0.8,markovOrder,1,2". The kind, step and log scale stay the tuner\'s own; '
                 'the gate still scores what is served and the defaults as they are.')
        parser.add_argument(
            '--choices', type=str, default='',
            help='List knobs held to some of their values for this run (6 Dec 2026, src/SearchRanges.py): key,how many,'
                 'values for every key, e.g. lstm_units,2,16,32. With --study-tag, like --ranges.')
        parser.add_argument(
            '--study-tag', type=str, default='',
            help='Run the studies as <game>_<strategy>-<tag> (letters and digits): a study of its own, so the trials '
                 'of another search box do not steer this one. The Hyperopts page passes one with changed ranges.')

        # History (2026-12-22, src/StudyArchive.py): --fresh / --history-from, and this tuner's own default - a
        # lottery row's study starts fresh every run, a market row's continues (study_history)
        sarchive.add_arguments(parser)
        parser.add_argument(
            '--continue-history', action='store_true',
            help='Keep the lottery rows\' earlier trials. Default (22 Dec 2026): a lottery row\'s study starts fresh '
                 'on every run - its trials are archived (data/hyperoptArchive/) and removed first - and the studies '
                 'of GARCH and the Regime HMM continue. A study whose stored trials cannot take this run\'s ranges '
                 '(a changed scale or list) starts fresh even with this.')

        args = parser.parse_args()

        print_intro()

        current_year = datetime.now().year
        print("Current Year:", current_year)

        DAYS_ASKED = int(args.days) if args.days is not None else None
        TRIALS_ASKED = int(args.trials) if args.trials is not None else None
        TRIAL_TIMEOUT_SECONDS = int(args.trial_timeout)
        GATE_ENABLED = not args.no_gate
        GATE_MARGIN = float(args.gate_margin)
        GATE_SE_MARGIN = float(args.gate_se_margin)
        GATE_REVERT_MARGIN = float(args.gate_revert_margin)
        HISTORY = sarchive.asked(args)
        RUN_STAMP = sarchive.stamp_now()
        CONTINUE_HISTORY = bool(args.continue_history)
        print("History: " + ("the earlier trials are kept (--continue-history), except in a study whose stored trials cannot "
                             "take this run's ranges" if CONTINUE_HISTORY else
                             "a lottery row's study starts fresh - its earlier trials are archived and removed first; "
                             f"the studies of {' and '.join(CONTINUED_ROWS)} continue"))
        years_back = None  # None = all available data
        pushToGit = bool(args.save)
        RESULT_FILE = args.result_file or None
        VARIETY_LINE = (tres.clamp_line(args.variety_line) if args.variety_line is not None
                        else tres.load_variety_line(os.getcwd()))
        print(f"Variety line: {tres.line_text(VARIETY_LINE)} of the scored backtest draws (input-blind at or above it; "
              f"lottery games only)")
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
        unknown_games = [g for g in games if g not in ALL_GAME_CONFIG]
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

        # the month games only when named (BY_HAND_GAME_CONFIG): the default of -g is GAME_CONFIG
        for dataset_name, game_cfg in ALL_GAME_CONFIG.items():
            if dataset_name not in games:
                continue
            try:
                print(f"\n{dataset_name.capitalize()}")
                dataPath = os.path.join(path, "data", "trainingData", dataset_name)

                # the game's new draws, none for a market game (its history is cut from the bars store); the block is
                # src/DataFetcher.tuner_fetch since 20 Dec 2026, under the chain's self-check
                tuner_fetch(dataFetcher, dataset_name, dataPath, is_market_game=helpers.is_market_game)

                jsonBestParamsFilePath = os.path.join(path, f"bestParams_{dataset_name}.json")
                existingData = {}
                if os.path.exists(jsonBestParamsFilePath):
                    with open(jsonBestParamsFilePath, "r") as infile:
                        existingData = json.load(infile)

                # Trials and gate references bet the sizes Predictor serves.
                SERVED_KENO_SUBSETS = keno_subsets_served(existingData) if "keno" in dataset_name else None
                if "keno" in dataset_name:
                    print(f"Keno subset sizes served (use_<n>): {SERVED_KENO_SUBSETS}")

                # The lockbox (src/Lockbox.py): how many of a window's days
                # the objective withholds, for the log and the gate records.
                # The window is not lengthened to make up for them - fewer
                # scored days and a wider standard error until the overlap
                # ages out (26 Oct 2026). Per window since 2026-12-22: a
                # row's window is its game's (scored_days), the keno
                # sub-selection step keeps DEFAULT_DAYS. A row left with no
                # day to score is skipped.
                lockboxWindows = {}

                is_positional = helpers.is_positional_game(dataset_name)
                profits = {}

                for strategy_name in strategies:
                    if strategy_name not in STRATEGIES:
                        print(f"Unknown strategy '{strategy_name}', skipping")
                        continue

                    if is_positional and strategy_name in DISABLED_FOR_POSITIONAL:
                        print(f"Skipping {strategy_name} for {dataset_name} - not a positional/per-column model")
                        continue

                    strategy = STRATEGIES[strategy_name]

                    applicable_games = strategy.get("games")
                    if applicable_games and dataset_name not in applicable_games:
                        print(f"Skipping {strategy_name} for {dataset_name} - only applies to: {', '.join(applicable_games)}")
                        continue

                    studyName = sranges.study_name(f"{dataset_name}_{strategy_name}", STUDY_TAG)
                    display_name = STRATEGY_DISPLAY_NAMES.get(strategy_name, strategy_name)
                    # this row's window on this game (SCORED_DAYS; -d for the whole run) and its lockbox days
                    daysToRebuild = DAYS_ASKED if DAYS_ASKED is not None else scored_days(strategy_name, dataset_name)
                    if daysToRebuild not in lockboxWindows:
                        lockboxWindows[daysToRebuild] = lockbox_days(dataPath, game_cfg, daysToRebuild, years_back)
                        if LOCKBOX:
                            print(describe_lockbox_withheld(dataset_name, LOCKBOX, *lockboxWindows[daysToRebuild]))
                    lockboxWithheld, scoredDays = lockboxWindows[daysToRebuild]
                    if LOCKBOX and lockboxWithheld and not scoredDays:
                        print(f"Skipping {strategy_name} for {dataset_name}: every day of the {daysToRebuild}-day window falls inside the lockbox")
                        continue
                    # the run's own search ranges (--ranges), laid over the objective's suggest calls
                    rangedObjective = sranges.with_ranges(strategy["objective"], RANGES)
                    n_trials = TRIALS_ASKED if TRIALS_ASKED is not None else row_trials(strategy_name)
                    # the Hyperopts page's result file (12 Nov 2026): this study's entry, and bestParams as it was
                    # before the study - what its decision changed is written as the difference (writes_between)
                    RESULT_KEY = studyName
                    CURRENT_ROLE, CURRENT_TRIAL = "trial", None
                    paramsBefore = copy.deepcopy(existingData) if RESULT_FILE else None
                    varietyRows = variety_applies(dataset_name)
                    tres.safe_write_result(RESULT_FILE, studyName, tuner="statistics", game=dataset_name, row=display_name,
                                           strategy=strategy_name, status="running", wanted=n_trials, days=daysToRebuild,
                                           gate=GATE_ENABLED, varietyLine=VARIETY_LINE if varietyRows else None,
                                           current=None, error=None, startedAt=tres.now_iso())
                    try:
                        # the day table of this game on this root and these draws (keno_table_key, 2027-01-02)
                        kenoTableKey = keno_table_key(dataset_name, dataPath) if strategy_name == "KenoSubsetTuning" else None
                        if strategy_name == "KenoSubsetTuning" and kenoTableKey not in _KENO_SUBSET_TUNING_CACHE:
                            # Trials run in their own processes (HyperoptRunner):
                            # the one-time ensemble backtest must be built here,
                            # in the parent, so every trial inherits it through
                            # the fork instead of rebuilding it (6-43 min in prod
                            # at 31 days, depending on the served XGBoost).
                            print(f"Precomputing the Keno ensemble day table for {strategy_name}")
                            keep_keno_day_table(kenoTableKey, build_keno_ensemble_day_data(
                                dataset_name, dataPath, game_cfg, daysToRebuild, years_back))
                        if strategy_name == "KenoSubsetTuning" and not _KENO_SUBSET_TUNING_CACHE[kenoTableKey]["days"]:
                            print(f"Skipping {strategy_name} for {dataset_name} - no day table this run")
                            tres.safe_write_result(RESULT_FILE, studyName, status="failed", current=None,
                                                   error="no keno ensemble day table this run (over its budget, no "
                                                         "served subset size, or every day in the lockbox) - skipped, "
                                                         "nothing written", finishedAt=tres.now_iso())
                            continue

                        # The row's fixed design (2026-12-22): the points this run scores - the same every run
                        # of the default search, so a configuration is scored on new draws run after run. Made
                        # after the keno day table: the keno step asks only for the rows the table holds.
                        designPoints, designDistributions = fixed_design(strategy_name, dataset_name, n_trials,
                                                                         rangedObjective, key=studyName, dataPath=dataPath)
                        if len(designPoints) == 1 and is_searched(designDistributions) and TRIALS_ASKED is None \
                                and row_trials(strategy_name) <= 1:
                            # a row the default search does not search, widened by hand without a count
                            designPoints, designDistributions = fixed_design(strategy_name, dataset_name, HAND_TRIALS,
                                                                             rangedObjective, key=studyName, dataPath=dataPath)
                        n_trials = len(designPoints)
                        designSignature = design_signature(designPoints)
                        defaultDesign = not RANGES and TRIALS_ASKED is None
                        print(f"{studyName}: {n_trials} point(s) of the fixed design {designSignature} on {daysToRebuild} draws"
                              + ("" if is_searched(designDistributions) else
                                 " - no searched setting: the one configuration is scored for the vote weight and the record"))
                        tres.safe_write_result(RESULT_FILE, studyName, wanted=n_trials)

                        # History (2026-12-22): a lottery row's study starts fresh on every run, a market row's
                        # when the run asked for it - or the row was marked so on the Hyperopts page since this
                        # study's trials (study_history): the study is archived and removed before it is opened
                        sarchive.ensure(studyName, optunaDatabase,
                                        study_history(strategy_name, HISTORY, RUN_STAMP, CONTINUE_HISTORY),
                                        tuner="statistics", game=dataset_name,
                                        row=strategy_name, tag=STUDY_TAG, result_file=RESULT_FILE)
                        study = open_study(studyName, optunaDatabase)
                        # ... and a study that continues starts fresh by itself when it cannot (fresh_start_reason):
                        # its trials are archived and removed by the same rule, never dropped
                        freshWhy = fresh_start_reason(study, designDistributions, designSignature, defaultDesign)
                        if freshWhy:
                            print(f"{studyName}: starting fresh - {freshWhy}")
                            sarchive.ensure(studyName, optunaDatabase, {"": sarchive.stamp_now()}, tuner="statistics",
                                            game=dataset_name, row=strategy_name, tag=STUDY_TAG, result_file=RESULT_FILE)
                            study = open_study(studyName, optunaDatabase)
                        if defaultDesign:
                            study.set_user_attr(DESIGN_ATTR, designSignature)
                        fail_stale_running_trials(study)
                        fail_waiting_trials(study)
                        # Trials that exist before this run - the gate compares
                        # only what this run adds (TuningGate.run_trials).
                        known_trials = {t.number for t in study.get_trials(deepcopy=False)}
                        enqueue_design(study, designPoints, key=studyName)

                        objective = lambda trial, rangedObjective=rangedObjective, dataset_name=dataset_name, dataPath=dataPath, \
                                           game_cfg=game_cfg, daysToRebuild=daysToRebuild: rangedObjective(
                            trial, dataset_name, dataPath, game_cfg, daysToRebuild, years_back)

                        # the page's progress after every finished trial (HyperoptRunner's on_trial_done, coordinator)
                        def reportTrials(studyName=studyName, known_trials=known_trials):
                            tres.safe_write_result(RESULT_FILE, studyName,
                                                   progress=study_progress(studyName, optunaDatabase, known_trials))

                        if RESULT_FILE:
                            reportTrials()
                        # One trial at a time: the Backtester already spreads each
                        # trial's days over every core, so a second concurrent
                        # trial would only add memory.
                        optimize_study(studyName, optunaDatabase,
                                       trial_objective(objective) if RESULT_FILE else objective, n_trials,
                                       parallel=1, expected_trial_gb=0.3,
                                       on_trial_done=reportTrials if RESULT_FILE else None)

                        study = open_study(studyName, optunaDatabase, quiet=True)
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
                        # and the untuned defaults, re-scored on this run's window,
                        # by GATE_SE_MARGIN of its own standard errors; the defaults
                        # are served back when they score above the served ones
                        # (GATE_REVERT_MARGIN, 27 Oct 2026).
                        # Never study.best_params: the study's all-time best is the
                        # trial that caught the biggest payout (pick3 Markov's 21
                        # per bet and PoissonMonteCarlo's 42 are one and two
                        # straights in a 31-day window, nothing else).
                        # The variety rule (11-12 Nov 2026), the weekly chain included: an input-blind trial
                        # or reference (the same ticket on VARIETY_LINE of the scored draws or more, run_backtest's
                        # tuning record) is neither written nor served back and blocks nothing. The lottery rows only
                        # (variety_applies): the market games' rows carry no variety fields, so it would change nothing
                        # there - they are left out of it explicitly.
                        tres.safe_write_result(RESULT_FILE, studyName, status="gate" if GATE_ENABLED else "writing",
                                               current=None)
                        outcome = challenge(
                            study, known_trials, objective, existingData, make_defaults(served_defaults(dataset_name), existingData),
                            timeout_seconds=TRIAL_TIMEOUT_SECONDS + 120, label=studyName,
                            margin=GATE_MARGIN, enabled=GATE_ENABLED, window_days=daysToRebuild,
                            lockbox_withheld=lockboxWithheld, se_margin=GATE_SE_MARGIN, revert_margin=GATE_REVERT_MARGIN,
                            evaluate=gate_evaluate(objective, TRIAL_TIMEOUT_SECONDS + 120, studyName, daysToRebuild)
                            if RESULT_FILE else None,
                            variety=varietyRows,
                            variety_rule=tres.variety_rule(VARIETY_LINE, "draws") if varietyRows else None,
                            # the margin's selection term (src/TuningGate.py, 2026-12-22): the challenger is the best
                            # of this run's design points; the row's name finds its record of the run before
                            n_trials=n_trials, row=display_name)
                        print(outcome["summary"])
                        # which fixed design the challenger was the best of
                        outcome["record"]["design"] = {"signature": designSignature, "points": n_trials,
                                                       "searched": is_searched(designDistributions)}
                        existingData.setdefault("tuningGate", {})[display_name] = outcome["record"]
                        if outcome["params"] is not None:
                            existingData.update(outcome["params"])
                        if strategy_name == "RegimeHmm":
                            # The feature set the three Regime HMM rows run on after this decision (one tuned set,
                            # shared on purpose - the ablations stay ablations). The comparison's meaning depends on
                            # it: on "returns" alone the Single row is a Gaussian with a constant mean and variance
                            # per instrument - a random walk with drift - so the record says which set it is
                            # (14 Oct 2026; the 10 Oct studies chose "returns" in all four markets unannounced).
                            outcome["record"]["features"] = existingData.get("regimeHmmFeatures", MARKET_DEFAULTS["regimeHmmFeatures"])
                        if not strategy.get("model_score", True):
                            # a log-score is not a vote weight (see STRATEGIES);
                            # the score is in the tuningGate record above
                            existingData.get("modelScores", {}).pop(display_name, None)
                        elif outcome["served_score"] is not None:
                            profits[strategy_name] = outcome["served_score"]
                        else:
                            # Kept without a score on this run's objective: drop a
                            # raw-profit-era entry (pick3 Markov 21/bet) rather than
                            # let it take the whole [1, 2] vote-weight range against
                            # bounds of about -1..+0.2 (Helpers._build_model_weight_lookup).
                            existingData.get("modelScores", {}).pop(display_name, None)

                        # Predictor.py reads these directly for Markov (they're not
                        # tuned separately per non-positional game the way the
                        # other models' sortedPrediction is, since Predictor.py
                        # derives that one from the game name at runtime for
                        # everyone else).
                        if strategy_name == "Markov":
                            existingData['markovSortedPrediction'] = not is_positional
                            existingData['markovUsePairScoring'] = is_positional
                            if not is_positional:
                                existingData['markovPairScoringWeight'] = 0.0

                        if RESULT_FILE:
                            # What this study's decision writes (12 Nov 2026): bestParams after it against the copy
                            # taken before the study. The vote weight lands in modelScores only after the game's
                            # last strategy (below), so it is added here as it will be written.
                            after = copy.deepcopy(existingData)
                            if strategy_name in profits and strategy_name in STRATEGY_DISPLAY_NAMES:
                                after.setdefault("modelScores", {})[display_name] = profits[strategy_name]
                            writes = tres.writes_between(paramsBefore, after, rows=[display_name])
                            # "Apply this run's best": the challenger trial's parameters plus what this tuner writes
                            # with them (Markov's sort/pair flags) - none when the gate already wrote it or no trial
                            # that is not input-blind was scored
                            challengerParams = None
                            if outcome.get("trial") is not None and outcome["decision"] != "replaced":
                                challengerParams = trial_params(study, outcome["trial"])
                                if challengerParams is not None and strategy_name == "Markov":
                                    for key in ("markovSortedPrediction", "markovUsePairScoring", "markovPairScoringWeight"):
                                        if key in existingData:
                                            challengerParams.setdefault(key, existingData[key])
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

                # Do not make a choice for best strategy - Predictor.py still
                # runs every enabled model so their real-life performance can
                # be compared over time. The score is only used to weight each
                # model's vote in Helpers.count_number_frequencies_from_new_prediction's
                # combined numberFrequency view, not to disable any model.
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
                helpers.git_push(commit_message="Saving latest statistical hyperopt")
            except Exception as e:
                print("Failed to push latest predictions:", e)
    finally:
        remove_lock()
