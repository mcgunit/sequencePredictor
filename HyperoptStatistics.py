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
                                install_sigterm_handler)
from src.Markov import Markov
from src.MarkovMonteCarlo import MarkovMonteCarlo
from src.MarkovBayesian import MarkovBayesian
from src.MarkovBayesianEnhanched import MarkovBayesianEnhanced
from src.PoissonMonteCarlo import PoissonMonteCarlo
from src.PoissonMarkov import PoissonMarkov
from src.LaplaceMonteCarlo import LaplaceMonteCarlo
from src.HybridStatisticalModel import HybridStatisticalModel
from src.ModelFactory import BASE_MODEL_NAMES, build_models, prepare_foundation_scores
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
# The weekly run's shape, shared with TuningControls.py so its control band is
# measured with the same number of trials on the same window.
DEFAULT_TRIALS = 15
DEFAULT_DAYS = 90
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
                                         variety_line=VARIETY_LINE if variety_applies(dataset_name, proper) else None)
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


def objective_markov(trial, dataset_name, dataPath, game_cfg, days_to_rebuild, years_back):
    # Positional games (Pick3, Joker+): digits stay in drawn order and Markov
    # scores whole tickets by pair affinity - see Helpers.is_positional_game.
    is_positional = helpers.is_positional_game(dataset_name)

    model = Markov()
    model.setDataPath(dataPath)
    model.setSoftMAxTemperature(trial.suggest_float('markovSoftMaxTemperature', 0.1, 1.0))
    model.setMinOccurrences(trial.suggest_int('markovMinOccurences', 1, 20))
    model.setAlpha(trial.suggest_float('markovAlpha', 0.1, 1.0))
    model.setRecencyWeight(trial.suggest_float('markovRecencyWeight', 0.1, 2.0))
    model.setRecencyMode(trial.suggest_categorical('markovRecencyMode', ["linear", "log", "constant"]))
    model.setPairDecayFactor(trial.suggest_float('markovPairDecayFactor', 0.1, 1.0))
    model.setSmoothingFactor(trial.suggest_float('markovSmoothingFactor', 0.01, 1.0))
    # markovSubsetSelectionMode is no longer searched (7 Oct 2026): Markov.generate_best_subset was never
    # reading it, and the stored 'softmax' would have sampled the keno subset almost uniformly; the subset is the top k.
    model.setBlendMode(trial.suggest_categorical('markovBlendMode', ["linear", "harmonic", "log"]))
    model.setMarkovOrder(trial.suggest_int('markovOrder', 1, 3))

    model.setSortedPrediction(not is_positional)
    model.setUsePairScoring(is_positional)
    # Which transition the chain learns (README, 5 Oct 2026): the set games
    # choose between the column definition and the 2025 within-draw one; a
    # positional game has only the column path.
    model.setTransitionMode(trial.suggest_categorical('markovTransitionMode', ["column", "within"]) if not is_positional else "column")
    model.setPairScoringWeight(trial.suggest_float('markovPairScoringWeight', 0.1, 2.0) if is_positional else 0.0)

    subsets = []
    if "keno" in dataset_name:
        subsets = served_keno_subsets("markov")
        if subsets is None:
            return float("-inf")

    return finish_trial(trial, run_backtest("markov", model, dataset_name, dataPath, game_cfg, subsets, days_to_rebuild, years_back))


# MarkovMonteCarlo's chain: the (low, high) the study searches for its order and
# for the count under which a transition is pruned. The week games search a
# narrower box (25 Oct 2026, item 6). Until 21 Dec 2026 Markov._normalize_table
# dropped every transition whose recency-weighted count was under
# markovMcMinOccurences; since 21 Dec 2026 the minimum applies to the context's
# total count and a kept context is smoothed (Markov._column_rows), so more
# columns stay live than the shares below, measured under the old rule. Under the old rule,
# and a column whose current context has none left falls back to its plain
# frequencies - the chain then plays no part. The week games are short: 223
# (cryptoweek) and 425 (sharesweek) weekly draws, so the 90 weeks of the tuning
# window are predicted from 133-222 and 335-424 draws. Counted on that window
# with constant weights (the lowest any recency mode gives - linear and log only
# raise the counts), the share of a week's columns whose current context keeps
# a transition:
#   order 1, minimum 1/2/3/4/5/6:  cryptoweek 100/99/92/69/47/21%, sharesweek 100/100/100/100/99/85%
#   order 2, minimum 1/2/3:        cryptoweek 84/19/1%,             sharesweek 96/42/8%
#   order 3, minimum 1/2:          cryptoweek 18/0%,                sharesweek 28/1%
# Nearly every order-2 or order-3 transition (100 or 1,000 contexts per column,
# ten next values each) is seen only once or twice in the whole history (97-100%
# of those seen at all), so past a minimum of 1 the chain is pruned on most
# columns at those orders - and the 1-3 x 1-20 box let the sampler settle
# there: cryptoweek's study put 32 of its 45 trials at order 3, and its served
# order 3 / minimum 20 (log recency) falls back on every column of every week
# of the window, as the untuned order 1 / minimum 9 did on 96% of them (every
# column of the week, 1% of the columns live) - the column frequencies, whose
# per-slot mode is the OrderStatistics Baseline's ticket (one ticket for the 31
# back-built weeks of 8 Mar - 4 Oct 2026). sharesweek's served order 1 /
# minimum 1 is live on every week and stays inside its box. The week games
# search order 1, with the minimum up to the largest count that keeps nine
# columns in ten live: 3 on cryptoweek, 5 on sharesweek. Every other game keeps
# the full box. Safe under the gate: the served parameters and the defaults
# are re-scored on the same objective whatever the box (a served value outside
# it is scored as is, TuningGate.evaluate_reference), so the fallback stays
# served unless a live chain beats it - on cryptoweek's window of 25 Oct it
# scored 0.655 against 0.44-0.57 for 26 points of the new box, scored read-only
# by this objective, so it may stay a while. The studies keep their names - the
# codebase starts a fresh study when the objective's scale changes
# (<game>-rl_ticket_gated, <game>-<variant>_slot_bound), and this objective is
# unchanged: Optuna accepts a narrower int range on a stored parameter (only its
# kind and log flag must match), the older trials stay as sampler history and
# the gate judges only this run's trials.
MARKOV_MC_CHAIN_RANGES = {"markovMcOrder": (1, 3), "markovMcMinOccurences": (1, 20)}
MARKOV_MC_WEEK_CHAIN_RANGES = {
    "cryptoweek": {"markovMcOrder": (1, 1), "markovMcMinOccurences": (1, 3)},
    "sharesweek": {"markovMcOrder": (1, 1), "markovMcMinOccurences": (1, 5)},
}


def markov_mc_chain_ranges(dataset_name):
    """{key: (low, high)} of markovMcOrder and markovMcMinOccurences for this game's MarkovMonteCarlo study."""
    return MARKOV_MC_WEEK_CHAIN_RANGES.get(dataset_name, MARKOV_MC_CHAIN_RANGES)


def objective_markov_mc(trial, dataset_name, dataPath, game_cfg, days_to_rebuild, years_back):
    is_positional = helpers.is_positional_game(dataset_name)
    chain = markov_mc_chain_ranges(dataset_name)

    base = Markov()
    base.setDataPath(dataPath)
    base.setSoftMAxTemperature(trial.suggest_float('markovMcSoftMaxTemperature', 0.1, 1.0))
    base.setMinOccurrences(trial.suggest_int('markovMcMinOccurences', *chain['markovMcMinOccurences']))
    base.setAlpha(trial.suggest_float('markovMcAlpha', 0.1, 1.0))
    base.setRecencyWeight(trial.suggest_float('markovMcRecencyWeight', 0.1, 2.0))
    base.setRecencyMode(trial.suggest_categorical('markovMcRecencyMode', ["linear", "log", "constant"]))
    base.setPairDecayFactor(trial.suggest_float('markovMcPairDecayFactor', 0.1, 1.0))
    base.setSmoothingFactor(trial.suggest_float('markovMcSmoothingFactor', 0.01, 1.0))
    # suggested even where the range is one value, so a written challenger carries its order
    base.setMarkovOrder(trial.suggest_int('markovMcOrder', *chain['markovMcOrder']))
    base.setSortedPrediction(not is_positional)

    model = MarkovMonteCarlo(base)
    model.setNumOfSimulations(trial.suggest_int('markovMcNumSimulations', 100, 2000, step=100))

    subsets = []
    if "keno" in dataset_name:
        subsets = served_keno_subsets("markov_mc")
        if subsets is None:
            return float("-inf")

    return finish_trial(trial, run_backtest("markov_mc", model, dataset_name, dataPath, game_cfg, subsets, days_to_rebuild, years_back))


def objective_markov_bayesian(trial, dataset_name, dataPath, game_cfg, days_to_rebuild, years_back):
    model = MarkovBayesian()
    model.setDataPath(dataPath)
    model.setSoftMAxTemperature(trial.suggest_float('markovBayesianSoftMaxTemperature', 0.05, 1.0))
    model.setMinOccurrences(trial.suggest_int('markovBayesianMinOccurences', 3, 15))
    model.setAlpha(trial.suggest_float('markovBayesianAlpha', 0.2, 0.9))
    model.setSortedPrediction(not helpers.is_positional_game(dataset_name))

    subsets = []
    if "keno" in dataset_name:
        subsets = served_keno_subsets("markov_bayesian")
        if subsets is None:
            return float("-inf")

    return finish_trial(trial, run_backtest("markov_bayesian", model, dataset_name, dataPath, game_cfg, subsets, days_to_rebuild, years_back))


def objective_markov_bayesian_enhanced(trial, dataset_name, dataPath, game_cfg, days_to_rebuild, years_back):
    model = MarkovBayesianEnhanced()
    model.setDataPath(dataPath)
    model.setSoftMAxTemperature(trial.suggest_float('markovBayesianEnhancedSoftMaxTemperature', 0.1, 1.0))
    model.setAlpha(trial.suggest_float('markovBayesianEnhancedAlpha', 0.1, 1.0))
    model.setMinOccurrences(trial.suggest_int('markovBayesianEnhancedMinOccurences', 1, 20))
    model.setSortedPrediction(not helpers.is_positional_game(dataset_name))

    subsets = []
    if "keno" in dataset_name:
        subsets = served_keno_subsets("markov_bayesian_enhanced")
        if subsets is None:
            return float("-inf")

    return finish_trial(trial, run_backtest("markov_bayesian_enhanced", model, dataset_name, dataPath, game_cfg, subsets, days_to_rebuild, years_back))


def objective_poisson_mc(trial, dataset_name, dataPath, game_cfg, days_to_rebuild, years_back):
    model = PoissonMonteCarlo()
    model.setDataPath(dataPath)
    model.setNumOfSimulations(trial.suggest_int('poissonMonteCarloNumberOfSimulations', 100, 1000, step=100))
    model.setWeightFactor(trial.suggest_float('poissonMonteCarloWeightFactor', 0.1, 1.0))
    model.setSortedPrediction(not helpers.is_positional_game(dataset_name))

    subsets = []
    if "keno" in dataset_name:
        subsets = served_keno_subsets("poisson_mc")
        if subsets is None:
            return float("-inf")

    return finish_trial(trial, run_backtest("poisson_mc", model, dataset_name, dataPath, game_cfg, subsets, days_to_rebuild, years_back))


def objective_poisson_markov(trial, dataset_name, dataPath, game_cfg, days_to_rebuild, years_back):
    model = PoissonMarkov()
    model.setDataPath(dataPath)
    weight = trial.suggest_float('poissonMarkovWeight', 0.1, 1.0)
    model.setWeights(poisson_weight=weight, markov_weight=1 - weight)
    model.setNumberOfSimulations(trial.suggest_int('poissonMarkovNumberOfSimulations', 100, 1000, step=100))
    model.setSortedPrediction(not helpers.is_positional_game(dataset_name))

    subsets = []
    if "keno" in dataset_name:
        subsets = served_keno_subsets("poisson_markov")
        if subsets is None:
            return float("-inf")

    return finish_trial(trial, run_backtest("poisson_markov", model, dataset_name, dataPath, game_cfg, subsets, days_to_rebuild, years_back))


def objective_laplace_mc(trial, dataset_name, dataPath, game_cfg, days_to_rebuild, years_back):
    model = LaplaceMonteCarlo()
    model.setDataPath(dataPath)
    model.setNumOfSimulations(trial.suggest_int('laplaceMonteCarloNumberOfSimulations', 100, 1000, step=100))
    model.setSortedPrediction(not helpers.is_positional_game(dataset_name))

    subsets = []
    if "keno" in dataset_name:
        subsets = served_keno_subsets("laplace_mc")
        if subsets is None:
            return float("-inf")

    return finish_trial(trial, run_backtest("laplace_mc", model, dataset_name, dataPath, game_cfg, subsets, days_to_rebuild, years_back))


def objective_hybrid(trial, dataset_name, dataPath, game_cfg, days_to_rebuild, years_back):
    model = HybridStatisticalModel()
    model.setDataPath(dataPath)
    model.setSoftMaxTemperature(trial.suggest_float('hybridStatisticalModelSoftMaxTemperature', 0.1, 1.0))
    model.setAlpha(trial.suggest_float('hybridStatisticalModelAlpha', 0.1, 1.0))
    model.setMinOccurrences(trial.suggest_int('hybridStatisticalModelMinOcurrences', 1, 20))
    model.setNumberOfSimulations(trial.suggest_int('hybridStatisticalModelNumberOfSimulations', 100, 1000, step=100))
    model.setSortedPrediction(not helpers.is_positional_game(dataset_name))

    subsets = []
    if "keno" in dataset_name:
        subsets = served_keno_subsets("hybrid_statistical")
        if subsets is None:
            return float("-inf")

    return finish_trial(trial, run_backtest("hybrid_statistical", model, dataset_name, dataPath, game_cfg, subsets, days_to_rebuild, years_back))


# Caches the (expensive, one-time) precompute build_keno_ensemble_day_data does
# for objective_keno_subset_tuning, keyed by dataset_name - study.optimize()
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

def objective_garch(trial, dataset_name, dataPath, game_cfg, days_to_rebuild, years_back):
    params = {
        "garchMean": trial.suggest_categorical("garchMean", ["constant", "zero", "ar1"]),
        "garchDist": trial.suggest_categorical("garchDist", ["t", "normal"]),
        "garchWindow": trial.suggest_int("garchWindow", 500, 3000, step=250),
    }
    model = build_market_models(dataPath, params)[GARCH_NAME]
    return finish_trial(trial, run_backtest(GARCH_NAME, model, dataset_name, dataPath, game_cfg, [],
                                            days_to_rebuild, years_back, proper=True))


def objective_regime_hmm(trial, dataset_name, dataPath, game_cfg, days_to_rebuild, years_back):
    params = {
        "regimeHmmMax": trial.suggest_int("regimeHmmMax", 2, 5),
        "regimeHmmPenalty": trial.suggest_float("regimeHmmPenalty", 0.25, 4.0, log=True),
        "regimeHmmValidation": trial.suggest_int("regimeHmmValidation", 120, 400, step=10),
        "regimeHmmWindow": trial.suggest_categorical("regimeHmmWindow", [0, 750, 1000, 1500, 2000]),
        "regimeHmmFeatures": trial.suggest_categorical("regimeHmmFeatures", ["returns,vol,mom", "returns,vol", "returns,mom", "returns"]),
        "regimeHmmVolLookback": trial.suggest_int("regimeHmmVolLookback", 20, 120, step=10),
        "regimeHmmMomLookback": trial.suggest_int("regimeHmmMomLookback", 5, 60, step=5),
        "regimeHmmShrinkage": trial.suggest_float("regimeHmmShrinkage", 0.0, 0.5),
    }
    model = build_market_models(dataPath, params)[HMM_NAME]
    return finish_trial(trial, run_backtest(HMM_NAME, model, dataset_name, dataPath, game_cfg, [],
                                            days_to_rebuild, years_back, proper=True))


_KENO_SUBSET_TUNING_CACHE = {}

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


def build_keno_ensemble_day_data(dataset_name, dataPath, game_cfg, days_to_rebuild, years_back):
    """
    Backtests the 7 base models once, using their OWN already-tuned
    bestParams_<dataset_name>.json params (not re-tuned here), then
    reconstructs - for each backtested day - the exact WeightedEnsemble Model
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
    """
    bestParamsPath = os.path.join(os.getcwd(), f"bestParams_{dataset_name}.json")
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

    model_scores = bestParams.get("modelScores", {})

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
        artifact_path = keno_subset_tuning_artifact_path(os.getcwd(), dataset_name, filename)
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

        newPrediction = [
            {"name": name, "predictions": [row.get(f"{name}_prediction", [])]}
            for name in model_names
        ]
        weighted_scores = helpers.count_number_frequencies_from_new_prediction(
            {"newPrediction": newPrediction}, model_scores=model_scores)
        weighted_ticket_entry = helpers.build_weighted_ensemble_prediction(weighted_scores, game_cfg["draw_size"])
        if not weighted_ticket_entry:
            continue

        day = {
            "actual": actual,
            "weighted_ticket": weighted_ticket_entry["predictions"][0],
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


def objective_keno_subset_tuning(trial, dataset_name, dataPath, game_cfg, days_to_rebuild, years_back):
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

    cached = _KENO_SUBSET_TUNING_CACHE.get(dataset_name)
    if cached is None:
        cached = build_keno_ensemble_day_data(dataset_name, dataPath, game_cfg, days_to_rebuild, years_back)
        _KENO_SUBSET_TUNING_CACHE[dataset_name] = cached

    if not cached["days"]:
        return float("-inf")

    # one (mode, temperature) pair per row - the weighted vote and every meta row the table holds a ticket for. A meta
    # row without one (no out-of-sample copy, 21 Dec 2026) is not suggested, so the gate neither scores nor writes its
    # keys: until then its keys were drawn, written with a winning trial, and never tried on a single day
    present = cached.get("meta_rows")
    present = keno_subset_meta_rows(cached["days"]) if present is None else present
    settings = {"weighted": (trial.suggest_categorical("weightedEnsembleSubsetMode", ["top", "softmax"]),
                             trial.suggest_float("weightedEnsembleSubsetTemperature", 0.05, 2.0))}
    for meta_row, (_filename, mode_key, temperature_key) in KENO_SUBSET_META_ROWS.items():
        if meta_row not in present:
            continue
        settings[meta_row] = (trial.suggest_categorical(mode_key, ["top", "softmax"]),
                              trial.suggest_float(temperature_key, 0.05, 2.0))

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
    tuning = score_bets_by_day(bets_by_day, payout=True)
    # The variety rule (12 Nov 2026) on the subsets this candidate played: the whole day's set of subsets (every row,
    # every size) is that day's ticket. The day table's tickets move with the draws, so only a selection that ignores
    # them - which mode/temperature cannot do on its own - would repeat; the rule is the same gate as everywhere.
    tuning.update(tres.variety_of_tickets(tickets_by_day, VARIETY_LINE))
    trial.set_user_attr("tuning", attrs_for_trial(tuning))
    print(f"Trial {trial.number}: {describe(tuning)}{describe_variety(tuning)}")
    return tuning["score"]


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
    assert keys("MarkovMonteCarlo", "cryptoweek")["markovMcMinOccurences"]["high"] == 3
    assert keys("MarkovMonteCarlo", "lotto")["markovMcNumSimulations"] == {"key": "markovMcNumSimulations", "kind": "int", "low": 100, "high": 2000, "step": 100}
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
            return {key: (trial.distributions[key].low, trial.distributions[key].high) for key in MARKOV_MC_CHAIN_RANGES}

        for game, expected in (("cryptoweek", {"markovMcOrder": (1, 1), "markovMcMinOccurences": (1, 3)}),
                               ("sharesweek", {"markovMcOrder": (1, 1), "markovMcMinOccurences": (1, 5)}),
                               ("crypto", MARKOV_MC_CHAIN_RANGES), ("pick3", MARKOV_MC_CHAIN_RANGES), ("keno", MARKOV_MC_CHAIN_RANGES)):
            study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=1))
            study.optimize(objective(game), n_trials=3)
            assert all(box(t) == expected for t in study.trials), (game, [box(t) for t in study.trials])
        # a week game's existing study, filled under the old 1-3 x 1-20 box, continues under the narrow one:
        # Optuna takes the narrower range, the sampler keeps the old trials as history, and every new trial -
        # past TPE's ten start-up trials - stays inside the box and still records the order a written challenger needs
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=1))
        study.optimize(objective("crypto"), n_trials=12)
        study.optimize(objective("cryptoweek"), n_trials=8)
        new = study.trials[12:]
        assert all(t.params["markovMcOrder"] == 1 and 1 <= t.params["markovMcMinOccurences"] <= 3 for t in new), [t.params for t in new]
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
    _self_check_gate()
    _self_check_page()
    _self_check_ranges()

    # KenoSubsetTuning is a chain step of its own since 26 Oct 2026, after TrainMetaLearner.py (whose artifacts its day
    # table scores): a plain run leaves it out and keeps every other strategy in its order, -s can still name it
    assert "KenoSubsetTuning" in STRATEGIES and "KenoSubsetTuning" not in DEFAULT_STRATEGIES, DEFAULT_STRATEGIES
    assert DEFAULT_STRATEGIES == [name for name in STRATEGIES if name != "KenoSubsetTuning"], DEFAULT_STRATEGIES
    print("HyperoptStatistics self-check OK: the week games search MarkovMonteCarlo at order 1 with a minimum count up to "
          "3 (cryptoweek) and 5 (sharesweek), every other game the full 1-3 x 1-20 box; an existing study continues under "
          "the narrower box, and a served value outside it is still scored as it is; the lockbox days are backtested but "
          "never scored - by a trial, a gate reference or the keno subset day table; the keno subset step ranks the meta "
          "rows with their out-of-sample copies only, on days after each copy's training days, and leaves a row without "
          "one out of its trials and gate; a plain run leaves KenoSubsetTuning "
          "to its own chain step after the retrain; the gate's one-SE margin keeps the 24 Oct replacements out, and "
          "--gate-se-margin 0 restores them; a default above the incumbent is served back without a margin; a "
          "candidate stuck on one ticket is flagged input-blind (lottery rows, not the market ones) and the gate passes "
          "it over; the result file goes running -> progress per trial -> current (trial, then the gate's references) "
          "-> done with the decision's writes, or failed")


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
            _KENO_SUBSET_TUNING_CACHE["keno-selfcheck"] = {"subset_sizes": [5], "days": days}
            try:
                fixed = optuna.trial.FixedTrial({"weightedEnsembleSubsetMode": "top", "weightedEnsembleSubsetTemperature": 0.5,
                                                 **{mode: "top" for _f, mode, _t in KENO_SUBSET_META_ROWS.values()},
                                                 **{temp: 0.5 for _f, _m, temp in KENO_SUBSET_META_ROWS.values()}})
                objective_keno_subset_tuning(fixed, "keno-selfcheck", "/nonexistent", GAME_CONFIG["keno"], 30, None)
                return fixed.user_attrs["tuning"]
            finally:
                _KENO_SUBSET_TUNING_CACHE.pop("keno-selfcheck", None)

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


def _check_keno_day_table(root, dates, days=DEFAULT_DAYS, names=("Markov Model",)):
    """
    build_keno_ensemble_day_data on `root` (its data/models/keno is what the step reads), with a stub DataLoader and
    Backtester over `dates`: every row carries "<name>_scores" for the given base models. Returns (table, log lines).
    """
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
                    row[f"{name}_scores"] = _check_keno_scores(i)
                    row[f"{name}_prediction"] = sorted(_check_keno_scores(i), key=lambda n: -_check_keno_scores(i)[n])[:20]
                rows.append(row)
            return rows

    module = globals()
    saved = {key: module[key] for key in ("Backtester", "DataLoader", "LOCKBOX", "SERVED_KENO_SUBSETS", "build_models",
                                          "prepare_foundation_scores")}
    module.update(Backtester=StubBacktester, DataLoader=StubLoader, LOCKBOX=None, SERVED_KENO_SUBSETS=[5],
                  build_models=lambda *args, **kwargs: dict.fromkeys(names, object()),
                  prepare_foundation_scores=lambda *args, **kwargs: None)
    here, said = os.getcwd(), io.StringIO()
    try:
        os.chdir(root)
        with contextlib.redirect_stdout(said):
            table = build_keno_ensemble_day_data("keno", "/nonexistent", GAME_CONFIG["keno"], days, None)
    finally:
        os.chdir(here)
        module.update(saved)
    return table, said.getvalue().splitlines()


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
    _KENO_SUBSET_TUNING_CACHE["keno-copies"] = table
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
        _KENO_SUBSET_TUNING_CACHE["keno-copies"] = {key: value for key, value in table.items() if key != "meta_rows"}
        fixed = optuna.trial.FixedTrial({**study.trials[0].params, "quantumVqcSubsetMode": "top"})
        objective_keno_subset_tuning(fixed, "keno-copies", "/nonexistent", GAME_CONFIG["keno"], 90, None)
        assert "quantumVqcSubsetMode" not in fixed.params and "metaLearnerV2SubsetMode" in fixed.params, fixed.params
    finally:
        _KENO_SUBSET_TUNING_CACHE.pop("keno-copies", None)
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
            '-d', '--days', type=int, default=DEFAULT_DAYS,
            help='Backtest window in draws, for every trial and for the gate\'s references. Was 31 '
                 'until September 2026, when the objective turned out to be decided by whether one '
                 'jackpot fell inside the window (README "Hyperopt & backtesting").')
        parser.add_argument('-t', '--trials', type=int, default=DEFAULT_TRIALS)
        parser.add_argument(
            '--gate-margin', type=float, default=0.0,
            help='How much this run\'s best trial must beat the served parameters AND the untuned '
                 'defaults by - both re-scored on the same window - before it replaces them '
                 '(src/TuningGate.py). 0 = any improvement beyond --gate-se-margin standard errors (the larger of the '
                 'two margins applies).')
        parser.add_argument(
            '--gate-se-margin', type=float, default=GATE_SE_MARGIN,
            help='The margin in standard errors of the challenger\'s own score (since 27 Oct 2026). 0 = any gain '
                 'replaces, the rule until then.')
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

        # History (2026-12-22, src/StudyArchive.py): --fresh / --history-from - continue the studies (default)
        # or archive and remove their trials first
        sarchive.add_arguments(parser)

        args = parser.parse_args()

        print_intro()

        current_year = datetime.now().year
        print("Current Year:", current_year)

        daysToRebuild = int(args.days)
        n_trials = int(args.trials)
        TRIAL_TIMEOUT_SECONDS = int(args.trial_timeout)
        GATE_ENABLED = not args.no_gate
        GATE_MARGIN = float(args.gate_margin)
        GATE_SE_MARGIN = float(args.gate_se_margin)
        GATE_REVERT_MARGIN = float(args.gate_revert_margin)
        HISTORY = sarchive.asked(args)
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

                # The lockbox (src/Lockbox.py): how many of the window's days
                # the objective withholds, for the log and the gate records.
                # The window is not lengthened to make up for them - fewer
                # scored days and a wider standard error until the overlap
                # ages out (26 Oct 2026). A game left with no day to score is
                # skipped, like the quantum tuner skips an empty table.
                lockboxWithheld, scoredDays = lockbox_days(dataPath, game_cfg, daysToRebuild, years_back)
                if LOCKBOX:
                    print(describe_lockbox_withheld(dataset_name, LOCKBOX, lockboxWithheld, scoredDays))
                    if lockboxWithheld and not scoredDays:
                        print(f"Skipping {dataset_name}: every day of the {daysToRebuild}-day window falls inside the lockbox")
                        continue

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
                        if strategy_name == "KenoSubsetTuning" and dataset_name not in _KENO_SUBSET_TUNING_CACHE:
                            # Trials run in their own processes (HyperoptRunner):
                            # the one-time ensemble backtest must be built here,
                            # in the parent, so every trial inherits it through
                            # the fork instead of rebuilding it (6-43 min in prod
                            # at 31 days, depending on the served XGBoost).
                            print(f"Precomputing the Keno ensemble day table for {strategy_name}")
                            _KENO_SUBSET_TUNING_CACHE[dataset_name] = build_keno_ensemble_day_data(
                                dataset_name, dataPath, game_cfg, daysToRebuild, years_back)
                        if strategy_name == "KenoSubsetTuning" and not _KENO_SUBSET_TUNING_CACHE[dataset_name]["days"]:
                            print(f"Skipping {strategy_name} for {dataset_name} - no day table this run")
                            tres.safe_write_result(RESULT_FILE, studyName, status="failed", current=None,
                                                   error="no keno ensemble day table this run (over its budget, no "
                                                         "served subset size, or every day in the lockbox) - skipped, "
                                                         "nothing written", finishedAt=tres.now_iso())
                            continue

                        # History (2026-12-22): a run asked to start fresh - or a row marked so on the Hyperopts
                        # page since this study's trials - has the study archived and removed before it is opened
                        sarchive.ensure(studyName, optunaDatabase, HISTORY, tuner="statistics", game=dataset_name,
                                        row=strategy_name, tag=STUDY_TAG, result_file=RESULT_FILE)
                        study = open_study(studyName, optunaDatabase)
                        fail_stale_running_trials(study)
                        # Trials that exist before this run - the gate compares
                        # only what this run adds (TuningGate.run_trials).
                        known_trials = {t.number for t in study.get_trials(deepcopy=False)}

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
                            study, known_trials, objective, existingData, make_defaults(SERVED_DEFAULTS, existingData),
                            timeout_seconds=TRIAL_TIMEOUT_SECONDS + 120, label=studyName,
                            margin=GATE_MARGIN, enabled=GATE_ENABLED, window_days=daysToRebuild,
                            lockbox_withheld=lockboxWithheld, se_margin=GATE_SE_MARGIN, revert_margin=GATE_REVERT_MARGIN,
                            evaluate=gate_evaluate(objective, TRIAL_TIMEOUT_SECONDS + 120, studyName, daysToRebuild)
                            if RESULT_FILE else None,
                            variety=varietyRows,
                            variety_rule=tres.variety_rule(VARIETY_LINE, "draws") if varietyRows else None)
                        print(outcome["summary"])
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
