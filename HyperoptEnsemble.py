import os, argparse, json, sys, time, re, copy, zlib
# Pin the BLAS pools before numpy is imported - the vote is a handful of small
# array ops per day; a 16-thread OpenBLAS pool would only add spin-wait
# overhead (measured on the other tuners, see HyperoptBoost.py).
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import optuna
import numpy as np
from art import text2art
from datetime import datetime, timezone

from src.Helpers import Helpers, MARKET_BINS
from src.HyperoptRunner import open_study, fail_stale_running_trials, install_sigterm_handler
from src.TuningGate import challenge, make_defaults, evaluate_reference
from src import TuningResult as tres
from src import TuningScore as tscore
from src import StudyArchive as sarchive
from src.Lockbox import (load_or_warn as load_lockbox, split_by_date as lockbox_split_days, describe as describe_lockbox,
                         describe_withheld as describe_lockbox_withheld)
from src.RowVariants import is_variant
from src.CouncilTicket import is_council
from src.VoteRows import effective_members, weighted_is_flat, positional_vote, voter_count, SUBSET_WEIGHTS_KEY
from src.VoteRows import (VOTE_EXCLUDED_ROWS, METHODS_KEY, METHODS_SINCE, METHODS_MIN_COVERAGE, vote_ranks, weight_scores,
                          made_under_current_methods, present_members)

helpers = Helpers()

LOCK_FILE = os.path.join(os.getcwd(), "process.lock")

ROW_NAME = "SubsetEnsemble Model"

# Like HyperoptRLTicket.py this tuner never touches the training CSVs or the
# Backtester: it scores candidate subsets on the pipeline's own stored day
# JSONs (data/database/<game>), the only place where EVERY tracked row -
# statistical, boosting, deep learning, meta-learner, quantum - exists side by
# side for the same draws. That is what makes the subset search possible over
# all of them, and it is the real-life record: each row's ticket is what the
# pipeline actually emitted that day, tuned as it was then.
#
# The positional games (pick3, Joker+) vote per slot (README roadmap item 7,
# Helpers.build_positional_vote_predictions - the same recipe Predictor.py
# serves) and are scored with their real payout tables. Joker+ is tuned only
# when bestParams_jokerplus.json sets JOKERPLUS_ENSEMBLE_FLAG, like the
# served rows: its digits are system-generated, the player only picks the
# sign.
# The market games (crypto, shares - README roadmap item 4, M4) vote per slot
# like pick3 and are scored with the fixed rule in bin space
# (Helpers.market_ticket_profit: long on an upper-half bin, +1/-1 on the
# actual half, minus a fee, in units) - the "profit" the positional machinery
# uses wherever it asks for one; the euro books live in the settlement. Two
# market rules since 25 Oct 2026 (src/VoteRows.py): XGBoost and LightGBM vote
# as one voter, and the weighted vote is weighted by each candidate's own
# score under this objective on this window (member_scores, written as
# SUBSET_WEIGHTS_KEY) - modelScores hold only four statistical market rows.
GAMES = ("euromillions", "lotto", "eurodreams", "keno", "vikinglotto", "pick3", "jokerplus", "crypto", "shares", "cryptoweek", "sharesweek")
JOKERPLUS_ENSEMBLE_FLAG = "useJokerplusEnsemble"

# Games with a real payout table (Keno: the playable subsets; pick3: the
# cumulative four-bet ticket; Joker+: the 1.50 EUR ticket); the others are
# scored by main-ticket hits. Since 2026-12-22 the payout games are scored
# by the capped score every other tuner uses (src/TuningScore.py,
# objective_kind): until then this tuner alone still ranked on the RAW
# profit per bet, so one payout set the standard error (keno 6.1, pick3 9.1
# on 19 Dec 2026), every keno combination sat within one of them of the best,
# and the margin in standard errors could not be reached - 0 of 20 keno and
# pick3 runs replaced anything.
PAYOUT_GAMES = ("keno", "pick3", "jokerplus")
# The market games add a small per-slot accuracy tie-breaker to the value
# (pick3 and Joker+ did too until 2026-12-22; their slot hits are the score
# itself now).
SLOT_ACCURACY_WEIGHT = 0.01


def objective_kind(dataset_name):
    """
    What a combination's value is the lower bound of, per game (2026-12-22):
      "capped_profit"  keno: the per-day profit per bet over the playable
                       sub-selections, every bet capped at TuningScore.
                       LUCKY_STRIKE_CAP and measured against a fair ticket of
                       its size (TuningScore.fair_capped_ev);
      "positional"     pick3, Joker+: the per-day digits in the right slot,
                       plus TuningScore.POSITIONAL_PROFIT_WEIGHT x the capped
                       profit bound as a tie-breaker;
      "market"         crypto, shares and their week games: the fixed-rule
                       units per day (Helpers.market_ticket_profit) plus
                       SLOT_ACCURACY_WEIGHT x the share of right slots - as
                       before;
      "hits"           the other lotteries: main-ticket hits - as before.
    """
    if helpers.is_market_game(dataset_name):
        return "market"
    if "pick3" in dataset_name or helpers.is_jokerplus(dataset_name):
        return "positional"
    if dataset_name in PAYOUT_GAMES:
        return "capped_profit"
    return "hits"

# Rows that can never be members: the two vote rows themselves (a vote over a
# vote), and the RL row, which Predictor.py appends AFTER the ensembles so it
# is never present when the vote is taken.
# ...and the yardstick (src/VoteRows.VOTE_EXCLUDED_ROWS, 2026-12-22): the OrderStatistics Baseline never votes - it
# was a candidate on the market games until then.
EXCLUDED_ROWS = ("WeightedEnsemble Model", ROW_NAME, "RL Ticket Model", "RL Position Model") + tuple(sorted(VOTE_EXCLUDED_ROWS))   # the position row too: appended after the vote, and its ticket IS the vote (8 Oct 2026)

# A game needs at least this many scoreable days before tuning on it means
# anything, and a subset is scored only on days where all of its members
# exist - a subset that ends up with fewer days than this is infeasible.
MIN_EVALUATION_DAYS = 10
# Every scored subset must sit on (nearly) the same draws, or values are not
# comparable: a subset is scored only on the days it would have been served
# (src/VoteRows.present_members: since 2026-12-23 a selection of five rows or
# more votes with the members that ran, a smaller one needs them all),
# and with 2^N subsets in the space, a subset that happened to break even on
# the ten days its members coexisted WILL be found and outrank every subset
# that lost the house edge over the whole window (seen in testing with an
# absolute 30-day floor: six rows, ten shared days, mean 0.0 vs -0.65 for
# everything scored on 300 days). So: a row is a candidate only when present
# on MIN_ROW_COVERAGE of the window, and a subset counts only when its
# members coexist on MIN_TRIAL_COVERAGE of it. Younger rows (boosting,
# meta-learner, quantum - weeks old next to a year of statistical rows) join
# automatically as they age into the window, or right away with a shorter
# --days.
MIN_ROW_COVERAGE = 0.8
MIN_TRIAL_COVERAGE = 0.6
# ...and the row must still be emitted: present on at least RECENT_MIN_DAYS
# of the RECENT_DAYS most recent scoreable days. History alone is not
# enough - the LSTM Base Model row stopped appearing in mid-August 2026 yet
# covered 79 of 87 lotto days, was selected, and the served row was then
# skipped every day for a missing member. Three of five tolerates a one-off
# DL child failure without dropping a live row for a week.
RECENT_DAYS = 5
RECENT_MIN_DAYS = 3
# Subset value = mean - penalty * std / sqrt(days) of the per-day score: a
# lower confidence bound that mildly favours the subsets scored on more of
# the window within the coverage band above. 0 = plain mean.
DEFAULT_CONFIDENCE_PENALTY = 1.0

# Search. The default space since 2026-12-22 (the search-defaults review of
# 61,788 trials): the plain vote minus at most one row, weighted or flat -
# 2(k+1) combinations for k candidate rows, the same ones every run, so the
# design is fixed and nothing is sampled. With the results dealt to other
# days the best of every subset (220-467 combinations) cleared the plain
# vote by one standard error in 70-90% of the copies; the best of this space
# in 20-42%, and by two in none. It cannot reach a small subset, which is the point: nothing in the
# record showed one to be more than the luckiest of hundreds. The choice
# against the nested "best m rows" family: that one needs a ranking of the
# rows on the window first, a second selection the null below would have to
# repeat.
# --search all is the search until that day, for a run by hand: every
# (subset, weighted) combination when 2^k x 2 fits the evaluation budget
# (k <= 12 at the default), beyond that a deterministic local search -
# hill-climbing over single flag toggles from the all-in vote (weighted and
# flat) and from the best pair, every subset evaluated once. Optuna's TPE was
# tried first and is the wrong tool here: sampling boolean flags
# independently, it collapses onto its mode and re-proposes the same subset
# trial after trial (a production run spent 162 trials on 37 distinct
# subsets, one of them 62 times), and the process-per-trial runner spends
# ~2 s launching a 5 ms evaluation. The gate's null reruns whichever search
# the run used.
SEARCH_SPACES = ("drop-one", "all")
DEFAULT_SEARCH_SPACE = "drop-one"
DEFAULT_MAX_EVALUATIONS = 16384
# Evaluated subsets are recorded into the game's Optuna study (db.sqlite3,
# the dashboard) as completed trials, best first - all of them when the
# search evaluated at most this many, otherwise the top ones - so the study
# is the ranking of this run, without duplicates. 20 since 2026-12-22 (256
# until then): nothing reads the record but the gate, which takes the best
# usable one, and writing 256 took 14-27 s a game against 0.2-6 s of search -
# 28,785 of the 29,789 trials in the database were this log.
DEFAULT_RECORD_TRIALS = 20
# No parameter of this tuner was fixed by the search-defaults review (2026-12-22): its flags are which rows vote.
# src/ResetServedParams.py reads this table from every tuner; an empty one means nothing to reset here.
FIXED_PARAMS = {}

# The champion/challenger gate (src/TuningGate.py, since 15 Oct 2026 - the last tuner of the Saturday chain that
# wrote its result without one): this run's best combination is written only if it beats the served selection
# and the plain vote (every candidate row, weighted - the WeightedEnsemble Model over the same rows), both
# re-scored on this run's days by this objective, and by GATE_SE_MARGIN standard errors of its own score; the
# plain vote is served back when it scores above the served selection and the challenger did not clear it by the
# margin (GATE_REVERT_MARGIN). The record is bestParams["tuningGate"]["SubsetEnsemble Model"].
GATE_ENABLED = True
GATE_MARGIN = 0.0
GATE_SE_MARGIN = 1.0
# The selection-aware margin (2026-12-22, second audit): the margin above took no account of the choice among the
# combinations. On production's own stored tickets with fair results, the best of 512 lotto combinations cleared the
# plain vote by one standard error in 28 of 30 runs (eurodreams 27 of 30), and the real best sat below the fair
# average for a best-of-512 - "replaced" and subsetEnsembleMean read as evidence and were what a fair draw gives.
# So the run's own search is repeated on NULL_COPIES copies of its window that keep every stored ticket and replace
# the results by fair ones (fair_results: the game's own drawing rule, src/ControlHistories.synthetic_row - never a
# shuffle of the days, which keeps a frequency edge in every copy and so cannot see one), and the best combination's
# gain over the plain vote is taken in each: the challenger is written only when its own gain exceeds the
# NULL_PERCENTILE-th percentile of those. The percentile is passed to the gate as its margin (the larger of it and
# the margin in standard errors applies, against the served selection too) and recorded with the null's mean as the
# record's "selectionNull". Nothing clears it: the plain vote is served when it scores above the served selection.
NULL_COPIES = 200
NULL_PERCENTILE = 95.0
NULL_MIN_COPIES = 20
# The revert takes no margin (TuningGate.challenge revert_margin, 27 Oct 2026): the plain vote is a fixed reference,
# not picked from the evaluated combinations. With the challenger's margin on the revert too, pick3's served
# [LaplaceMonteCarlo, Markov] could never be reverted: it trailed the plain vote by 0.49 (17 Oct) and 0.17 (24 Oct),
# while pick3's margin - one SE of its RAW profit per bet, not a capped one as this comment said until 2026-12-22
# (objective_kind: capped since that day) - was 1.30 and 1.12, wider than any gap between subsets.
# The plain vote is also every enumerated subset's starting point, so the challenger is never below it; a challenger
# that IS the plain vote and does not clear the served selection by the margin now serves it back.
GATE_REVERT_MARGIN = 0.0
GATE_TIMEOUT_SECONDS = 300    # one subset scores in milliseconds; the reference evaluations run in a forked child

# The variety rule (12 Nov 2026: the same gate everywhere, the weekly chain included). The vote of a combination
# gives one ticket per scored day - its main ticket (a lottery game; keno's 20-number vote, from which the playable
# sub-selections are sliced) or the per-slot vote's ticket (pick3, Joker+) - so the draws measure applies: a
# combination whose vote gave the same ticket on VARIETY_LINE or more of its scored days is input-blind
# (src/TuningResult.variety_of_tickets), neither written nor served back, and it blocks nothing
# (TuningGate.challenge(variety=True)). A vote of rows that each repeat their own ticket is stuck the same way, which
# is the point: the vote cannot see the draws its members do not. Not on the market games (crypto, shares and their
# week games): their "ticket" is a bin per instrument, a position that may rightly stay the same through a trend, not
# a lottery ticket - their records carry no input_blind and the rule changes nothing there. main() sets the line
# (--variety-line, else config/tuning.json, else 0.95); tune_game(variety_line=None) leaves the rule off (the older
# self-checks, whose hand-made rows repeat one ticket on purpose).
VARIETY_LINE = tres.DEFAULT_VARIETY_LINE
# The Hyperopts page's result file (--result-file, 12 Nov 2026; src/TuningResult): None = nothing written. "current"
# is written per evaluated combination at most every RESULT_THROTTLE_SECONDS (an evaluation takes milliseconds, so it
# carries the evaluation count, not a draw), and per gate reference ("incumbent" / "default").
RESULT_THROTTLE_SECONDS = 5.0
# History (2026-12-22, src/StudyArchive.py): the run's --fresh / --history-from, None = continue the studies.
# A run of this script starts every study fresh (run_history, the search-defaults review of 2026-12-22): no sampler
# reads the earlier rankings, so they only grow the database. tune_game called with HISTORY None (a self-check, a
# scratch root) still continues.
HISTORY = None
# The methods rule (src/VoteRows.METHODS_SINCE, 2026-12-22): a day file is scored only when its vote rows carry the
# stamp of the current methods, and the search runs only when those days are METHODS_MIN_COVERAGE of the window's
# scoreable days outside the lockbox; until then - until the day files are rebuilt, or the window has filled with
# new days - no selection is made and the plain vote of the candidate rows is served (serve_plain_vote).
METHODS_RULE = True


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
    ascii_art = text2art("Subset Ensemble Hyperopt")
    print("============================================================")
    print("Subset Ensemble Hyperopt")
    print("Licence : MIT License")
    print(ascii_art)
    print("Select the subset of rows the SubsetEnsemble Model votes over")


def get_keno_subset_sizes(name, bestParams_json_object):
    """
    Same lookup as Predictor.py's getKenoSubsetSizes: the use_5..use_10
    toggles are the hyperopt-tuned global choice every row respects, so the
    subset row is scored on exactly the sub-selections production would bet.
    """
    if "keno" not in name:
        return []
    return [size for size in (5, 6, 7, 8, 9, 10) if bestParams_json_object.get(f"use_{size}")]


# The SubsetEnsemble row's own keno slicing keys (Predictor.addSubsetEnsemblePrediction reads them first)
KENO_SLICING_KEYS = ("subsetEnsembleSubsetMode", "subsetEnsembleSubsetTemperature")


def keno_slicing(existingData):
    """
    (mode, temperature, source) the SubsetEnsemble row's keno sub-selections
    are scored with: Predictor's lookup - the row's own
    subsetEnsembleSubsetMode/Temperature, each falling back to the weighted
    vote's weightedEnsembleSubsetMode/Temperature (softmax / 0.5 untuned) -
    with source "own" when the row has a key of its own, else "weighted vote".

    Since 26 Oct 2026 the keno step re-tunes the weighted vote's keys at the
    end of the chain, after this tuner, so tune_game writes what it scored
    with as the row's own keys (served = gated) and records it in the gate
    record's "kenoSlicing". Those keys are then the tuner's pin, not a choice
    made by hand: while they still hold what the last record says it took
    from the weighted vote, they are read past, and the run follows the
    weighted vote again - a weekend behind the keno step, as served - instead
    of keeping the first pin for good. Keys set by hand are kept.
    """
    pin = ((existingData.get("tuningGate") or {}).get(ROW_NAME) or {}).get("kenoSlicing") or {}
    own = [existingData.get(key) for key in KENO_SLICING_KEYS]
    if pin.get("from") == "weighted vote" and own == [pin.get("mode"), pin.get("temperature")]:
        existingData = {key: value for key, value in existingData.items() if key not in KENO_SLICING_KEYS}
    mode = existingData.get("subsetEnsembleSubsetMode", existingData.get("weightedEnsembleSubsetMode", "softmax"))
    temperature = existingData.get("subsetEnsembleSubsetTemperature", existingData.get("weightedEnsembleSubsetTemperature", 0.5))
    return mode, temperature, "own" if any(key in existingData for key in KENO_SLICING_KEYS) else "weighted vote"


def load_evaluation_days(historyDir, days):
    """
    The most recent `days` day JSONs that can be scored: a non-empty
    currentPrediction (the rows that were predicted for that draw) and a
    realResult (the draw they are scored against). `days` <= 0 means all of
    them. Returned chronologically as (date, rows, realResult).
    """
    entries = []
    if not os.path.isdir(historyDir):
        return entries

    for fileName in os.listdir(historyDir):
        if not fileName.endswith(".json"):
            continue
        try:
            # File names are "YYYY-M-D.json" (not zero padded), which
            # strptime accepts fine; anything unparsable isn't a day file.
            fileDate = datetime.strptime(fileName[:-5], "%Y-%m-%d")
        except ValueError:
            continue
        try:
            with open(os.path.join(historyDir, fileName), "r") as infile:
                dayData = json.load(infile)
        except Exception:
            continue

        rows = dayData.get("currentPrediction") or []
        realResult = dayData.get("realResult") or []
        if not rows or not realResult:
            continue
        entries.append((fileDate, rows, realResult))

    entries.sort(key=lambda entry: entry[0])
    return entries[-days:] if days and days > 0 else entries


def candidate_rows(evaluation_days):
    """
    Row names eligible for the vote: present (with a non-empty main ticket)
    on at least MIN_ROW_COVERAGE of the evaluation days AND on at least
    RECENT_MIN_DAYS of the last RECENT_DAYS of them (a row the pipeline no
    longer emits cannot be a member of a served row), never one of
    EXCLUDED_ROWS. Sorted, so the parameter set is stable across runs.
    Returns (candidates, dropped_stale) with the rows that had the history
    but not the recent presence, for the log.
    """
    presence, recent = {}, {}
    recentDays = evaluation_days[-RECENT_DAYS:]
    for index, (_, rows, _) in enumerate(evaluation_days):
        isRecent = index >= len(evaluation_days) - len(recentDays)
        seen = set()
        for row in rows:
            name = row.get("name")
            # the variant rows (src/RowVariants.py, 8 Nov 2026) join only through a gated decision, later
            if not name or name in EXCLUDED_ROWS or name in seen or is_variant(name) or is_council(name):   # the Council rows are no members (17 Nov 2026)
                continue
            if row.get("predictions") and row["predictions"][0]:
                presence[name] = presence.get(name, 0) + 1
                if isRecent:
                    recent[name] = recent.get(name, 0) + 1
                seen.add(name)
    needed = max(MIN_EVALUATION_DAYS, int(np.ceil(MIN_ROW_COVERAGE * len(evaluation_days))))
    recentNeeded = min(RECENT_MIN_DAYS, len(recentDays))
    withHistory = sorted(name for name, count in presence.items() if count >= needed)
    candidates = [name for name in withHistory if recent.get(name, 0) >= recentNeeded]
    stale = [name for name in withHistory if name not in candidates]
    return candidates, stale


def include_param(name):
    """Study parameter name of a row's include flag ("Markov Model" -> subsetEnsemble_include_MarkovModel)."""
    return "subsetEnsemble_include_" + re.sub(r"[^A-Za-z0-9]+", "", name)


def main_count_of(rows, special_column_count, fallback):
    """
    Main-ticket size from the stored rows (the first non-empty main ticket
    minus the trailing special columns), like Predictor.addRLTicketPrediction.
    """
    for row in rows:
        if row.get("predictions") and row["predictions"][0]:
            return len(row["predictions"][0]) - special_column_count
    return fallback


def score_day(predictions, realResult, dataset_name, mainCount):
    """
    One day's contribution in the report's own currency (see
    Helpers.generate_model_performance_report): pick3 and Joker+ the net
    profit of the positional ticket (one bet), for Keno the net profit and
    bet count over the playable sub-selections (predictions[1:] - the
    20-number main ticket has no payout), elsewhere the main-ticket hits
    against the drawn mains (realResult sliced with main_special_split, so
    stars/dream/viking and lotto's bonus never count as mains).
    Returns (score, bets).
    """
    if "pick3" in dataset_name:
        p = helpers.pick3_ticket_profit(predictions[0], realResult)
        return (float(p), 1) if p is not None else (0.0, 0)
    if helpers.is_jokerplus(dataset_name):
        p = helpers.jokerplus_ticket_profit(predictions[0], realResult)
        return (float(p), 1) if p is not None else (0.0, 0)
    if helpers.is_market_game(dataset_name):
        p = helpers.market_ticket_profit(predictions[0], realResult)
        return (float(p), 1) if p is not None else (0.0, 0)
    if dataset_name in PAYOUT_GAMES:
        profit, bets = 0.0, 0
        for subset in predictions[1:]:
            p = helpers.keno_ticket_profit(subset, realResult)
            if p is not None:
                profit += float(p)
                bets += 1
        return profit, bets

    realMainCount, _ = helpers.main_special_split(dataset_name, realResult)
    realMains = set(int(n) for n in realResult[:realMainCount])
    ticketMains = set(int(n) for n in predictions[0][:mainCount])
    return float(len(ticketMains & realMains)), 1


def subset_votes(members, weighted, dataset_name, evaluation_days, model_scores, specialColumnCount,
                 fallbackMainCount, kenoSubsetSizes, subsetMode, subsetTemperature, ranks_by_day=None):
    """
    The vote of one subset on every evaluation day it would be served on, by
    the members that ran that day (src/VoteRows.present_members, 2026-12-23),
    exactly as Predictor.py will serve it: [(day index, predictions,
    main count)] - predictions the main ticket and, for keno, its playable
    sub-selections (Helpers.build_vote_ensemble_predictions), on a positional
    game the per-slot vote's ticket. None when the subset is infeasible
    before any day is looked at: fewer than two members (or voters: XGBoost
    and LightGBM alone on a market), or a weighted vote one member outweighs.

    The vote does not depend on the results, only on the stored rows - which
    is what lets the gate's null (selection_null) score the same votes
    against fair results.

    ranks_by_day (2026-12-22): per evaluation day, what each row votes with
    on a set game (src/VoteRows.vote_ranks of the day's rows: its own
    ranking of the whole range, read from the "Sampled" twin's stored
    scores); None computes it here. A day whose rows left no scores (before
    8 Nov 2026) votes by ticket membership, as it was served.
    """
    if len(members) < 2 or voter_count(members, dataset_name) < 2:
        return None  # a one-row "ensemble" is just that row - and on a market XGBoost + LightGBM are one (25 Oct 2026)
    weights = model_scores if weighted else None
    # ...and so is a weighted vote one member outweighs (its weight strictly greater than the others' together under
    # this run's vote weights): it wins every slot they disagree on, so the vote is its ticket under this row's name -
    # pick3 LaplaceMonteCarlo + Markov served Markov's ticket on 35 of 35 days, eurodreams LSTM Base + Laplace
    # Laplace's (25 Oct 2026). Infeasible rather than scored as that member: every value in the study and every
    # reference the gate scores is then an ensemble's, so "a subset beat the plain vote" never means "one row did".
    # The flat twin of the same subset stays in the search; Predictor.py skips such a selection on the day too.
    if len(effective_members(members, weights, dataset_name)) < 2:
        return None

    # The softmax Keno sub-selection samples; a fixed seed keeps identical
    # subsets identically scored (the other tuners reseed for the same reason).
    np.random.seed(42)
    memberSet = set(members)
    positional = helpers.is_positional_game(dataset_name)

    votes = []
    for index, (_, rows, _) in enumerate(evaluation_days):
        memberRows = [row for row in rows
                      if row.get("name") in memberSet and row.get("predictions") and row["predictions"][0]]
        present = {row["name"] for row in memberRows}
        if len(present) < len(members):
            # members did not run that day: a broad selection votes with the rest, any other is skipped - the served rule
            voting = present_members(members, present, dataset_name)
            if voting is None or len(effective_members(voting, weights, dataset_name)) < 2:
                continue
        if positional:
            # Per-slot vote over the full stored ticket (pick3: 3 digits;
            # Joker+: 6 digits + the zodiac code as slot 7), with the served
            # tie-break (a market tie to the bin nearest the middle) and the
            # served voters (XGBoost and LightGBM as one on a market).
            slotCount = len(memberRows[0]["predictions"][0])
            vote = positional_vote(memberRows, slotCount, model_scores=weights, game=dataset_name)
            if not vote:
                continue
            votes.append((index, [vote["ticket"]], slotCount))
        else:
            mainCount = main_count_of(memberRows, specialColumnCount, fallbackMainCount)
            ranks = ranks_by_day[index] if ranks_by_day is not None else vote_ranks(rows, dataset_name)
            predictions = helpers.build_vote_ensemble_predictions(
                memberRows, mainCount, specialColumnCount, model_scores=weights,
                keno_subset_sizes=kenoSubsetSizes, subset_mode=subsetMode, subset_temperature=subsetTemperature,
                row_ranks=ranks)
            if not predictions:
                continue
            votes.append((index, predictions, mainCount))
    return votes


def score_votes(votes, results, dataset_name, windowDays, confidencePenalty=DEFAULT_CONFIDENCE_PENALTY,
                variety_line=None, day_names=None):
    """
    The value of a subset's votes (subset_votes) against `results` - one
    result per evaluation day, the real ones or a fair copy's: {"value",
    "mean", "days", "se", "objective"} with value the lower confidence bound
    of the game's objective (objective_kind), se the standard error of the
    series it bounds (the unit of the gate's margin) and mean its plain mean,
    or None when there are no votes or they cover less than
    MIN_TRIAL_COVERAGE of the window (and at least MIN_EVALUATION_DAYS).
    The payout games also carry "profit_per_bet" (raw, uncapped - the
    objective until 2026-12-22) and "lucky_strikes" as diagnostics.

    With `variety_line` (12 Nov 2026) the result also carries the draws variety fields of the vote's tickets on the
    scored days (src/TuningResult.variety_of_tickets: same_ticket_mean, input_blind, ...) - the main ticket, or the
    per-slot vote's ticket on a positional game. tune_game passes it for the lottery games only.

    With `day_names` (2026-12-23: one ISO day per evaluation day) the result also carries the per-day series of the
    quantity the value bounds (src/TuningScore.SERIES_KEYS, keyed and dated by the day), which the gate pairs day by
    day against its references and reads the served selection's out-of-sample score from (src/TuningGate.py).
    tune_game passes them for the real results only - a fair copy of the gate's null needs none.
    """
    if votes is None:
        return None
    kind = objective_kind(dataset_name)
    needed = max(MIN_EVALUATION_DAYS, int(np.ceil(MIN_TRIAL_COVERAGE * windowDays)))
    tickets = []
    dayKeys = [] if day_names is not None else None
    if kind in ("capped_profit", "positional"):
        betsByDay, hitsByDay = [], []
        for index, predictions, mainCount in votes:
            realResult = results[index]
            if kind == "positional":
                ticket = predictions[0]
                profit = (helpers.jokerplus_ticket_profit(ticket, realResult) if helpers.is_jokerplus(dataset_name)
                          else helpers.pick3_ticket_profit(ticket, realResult))
                if profit is None:
                    continue
                betsByDay.append([(float(profit), None)])
                hitsByDay.append(float(sum(int(t) == int(r) for t, r in zip(ticket, realResult[:mainCount]))))
            else:
                bets = []
                for subset in predictions[1:]:
                    profit = helpers.keno_ticket_profit(subset, realResult)
                    if profit is not None:
                        bets.append((float(profit), len(subset)))
                if not bets:
                    continue
                betsByDay.append(bets)
            if dayKeys is not None:
                dayKeys.append(day_names[index])
            if variety_line is not None:
                tickets.append([int(n) for n in predictions[0]])
        if len(betsByDay) < needed:
            return None
        scored = tscore.score_bets_by_day(betsByDay, hitsByDay if kind == "positional" else None, payout=True,
                                          positional=(kind == "positional"), penalty=confidencePenalty, keys=dayKeys)
        se = float(scored["score_se"] or 0.0)
        if kind == "positional":
            mean = float(scored["hits_mean"])
        else:
            # the bound is mean - penalty x se of the per-day capped profit per bet above a fair ticket
            mean = float(scored["score"]) + float(confidencePenalty) * se
        result = {"value": float(scored["score"]), "mean": mean, "days": int(scored["days"]), "se": se,
                  "profit_per_bet": scored["profit_per_bet"], "lucky_strikes": scored["lucky_strikes"]}
        result.update({key: scored[key] for key in tscore.SERIES_KEYS if key in scored})
    else:
        daily, slotAccuracy = [], []
        for index, predictions, mainCount in votes:
            realResult = results[index]
            dayScore, dayBets = score_day(predictions, realResult, dataset_name, mainCount)
            if dayBets > 0:
                daily.append(dayScore / dayBets)
                if dayKeys is not None:
                    dayKeys.append(day_names[index])
                if kind == "market":
                    slotAccuracy.append(sum(int(t) == int(r) for t, r in zip(predictions[0], realResult[:mainCount])) / mainCount)
                if variety_line is not None:
                    # the scored days only - the ones the value is the mean of
                    tickets.append([int(n) for n in predictions[0]])
        result = bound_of(daily, slotAccuracy, windowDays, confidencePenalty)
        if result is None:
            return None
        if dayKeys is not None:
            # the series "se" is the standard error of (a market's slot-accuracy tie-breaker is one number, no series)
            result.update(tscore.day_series(dayKeys, daily))
    result["objective"] = kind
    if variety_line is not None:
        result["variety"] = tres.variety_of_tickets(tickets, variety_line)
    return result


def evaluate_subset(members, weighted, dataset_name, evaluation_days, model_scores, specialColumnCount,
                    fallbackMainCount, kenoSubsetSizes, subsetMode, subsetTemperature,
                    confidencePenalty=DEFAULT_CONFIDENCE_PENALTY, variety_line=None, ranks_by_day=None):
    """
    Scores one subset: the selected rows are voted exactly as Predictor.py
    will serve them (subset_votes) on every evaluation day the subset would be
    served on, and valued against the days' real results (score_votes): the lower
    confidence bound mean - confidencePenalty * std / sqrt(days) of the
    game's objective (objective_kind - main-ticket hits, keno's capped profit
    per bet above a fair ticket, pick3's slot hits, a market's fixed-rule
    units). Returns score_votes' dict, or None when the subset is infeasible:
    fewer than two members (or voters: XGBoost and LightGBM alone on a
    market), a weighted vote one member outweighs, or a subset served on
    less than MIN_TRIAL_COVERAGE of the window (and at least
    MIN_EVALUATION_DAYS).
    """
    votes = subset_votes(members, weighted, dataset_name, evaluation_days, model_scores, specialColumnCount,
                         fallbackMainCount, kenoSubsetSizes, subsetMode, subsetTemperature, ranks_by_day=ranks_by_day)
    return score_votes(votes, [realResult for _, _, realResult in evaluation_days], dataset_name,
                       len(evaluation_days), confidencePenalty, variety_line=variety_line,
                       day_names=day_names_of(evaluation_days))


def day_names_of(evaluation_days):
    """One ISO day per evaluation day: the keys and dates of a score's per-day series (score_votes)."""
    return [date.strftime("%Y-%m-%d") for date, _, _ in evaluation_days]


def bound_of(daily, slotAccuracy, windowDays, confidencePenalty=DEFAULT_CONFIDENCE_PENALTY):
    """
    The value of a per-day score series (evaluate_subset, member_scores):
    {"value", "mean", "days", "se"} with value the lower confidence bound
    mean - confidencePenalty x se plus SLOT_ACCURACY_WEIGHT x the mean slot
    accuracy (positional games), or None when the series covers less than
    MIN_TRIAL_COVERAGE of the windowDays (and at least MIN_EVALUATION_DAYS).
    """
    if len(daily) < max(MIN_EVALUATION_DAYS, int(np.ceil(MIN_TRIAL_COVERAGE * windowDays))):
        return None
    daily = np.array(daily, dtype=float)
    mean = float(daily.mean())
    std = float(daily.std(ddof=1)) if len(daily) > 1 else 0.0
    se = float(std / np.sqrt(len(daily)))
    value = mean - float(confidencePenalty) * se
    if slotAccuracy:
        value += SLOT_ACCURACY_WEIGHT * float(np.mean(slotAccuracy))
    return {"value": value, "mean": mean, "days": len(daily), "se": se}


def member_scores(candidates, dataset_name, evaluation_days, confidencePenalty=DEFAULT_CONFIDENCE_PENALTY):
    """
    {row: bound_of's {"value", "mean", "days", "se"} for the row on its own}
    on a positional game: each candidate's stored ticket, read through the
    same per-slot vote (a vote of one - evaluate_subset itself declines a
    one-row subset), scored by score_day on the days it ran and valued by
    bound_of - the subsets' metric over the subsets' window. Rows without a
    value (too few scored days) are left out and weigh 1.0, like an unscored
    row.

    The market games weigh their SubsetEnsemble Model by these (25 Oct
    2026): there modelScores hold only the four statistical rows, so every
    other member weighed 1.0 and "weighted" was nearly the flat vote. Scored
    on the window the subsets are selected on, the weights are in-sample on
    the day they are written, like the selection itself.
    """
    scores = {}
    for name in candidates:
        daily, slotAccuracy = [], []
        for _, rows, realResult in evaluation_days:
            row = next((r for r in rows if r.get("name") == name and r.get("predictions") and r["predictions"][0]), None)
            if row is None:
                continue
            slotCount = len(row["predictions"][0])
            vote = positional_vote([row], slotCount, game=dataset_name)
            if not vote:
                continue
            slotAccuracy.append(sum(int(t) == int(r) for t, r in zip(vote["ticket"], realResult[:slotCount])) / slotCount)
            dayScore, dayBets = score_day([vote["ticket"]], realResult, dataset_name, slotCount)
            if dayBets > 0:
                daily.append(dayScore / dayBets)
        result = bound_of(daily, slotAccuracy, len(evaluation_days), confidencePenalty)
        if result:
            scores[name] = result
    return scores


def subset_weights(scores):
    """
    {row: vote weight} from member_scores: the values min-max mapped to
    [1, 2] by the vote's own lookup (Helpers._build_model_weight_lookup) and
    rounded for the JSON file. The lookup maps such weights onto themselves
    (lowest 1.0, highest 2.0), so the served row, reading them back through
    it, weighs every member exactly as this run scored it; all 1.0 when every
    value is the same.
    """
    weight_for = helpers._build_model_weight_lookup({name: result["value"] for name, result in scores.items()})
    return {name: round(float(weight_for(name)), 4) for name in scores}


def space_size(candidate_count, max_evaluations, space=DEFAULT_SEARCH_SPACE):
    """How many combinations a search of `space` evaluates at most: 2(k+1) for "drop-one", else 2^k x 2 within the budget."""
    full = 2 * (candidate_count + 1) if space == "drop-one" else 2 ** candidate_count * 2
    return min(full, int(max_evaluations))


def search_subsets(candidates, evaluate, max_evaluations, space="all"):
    """
    space "drop-one" (the default of a run since 2026-12-22, see SEARCH_SPACES):
    the plain vote and the plain vote minus one row, each weighted and flat -
    2(k+1) combinations in a fixed order, within max_evaluations.

    space "all" (the search until then): exhaustive enumeration of every
    (subset, weighted) combination when 2^k x 2 fits max_evaluations,
    otherwise a deterministic local search:
    hill-climbing over single include-flag toggles and the weighted flip,
    started from the all-in vote (weighted and flat) and from the best pair,
    until no neighbour improves or the budget is spent. Every combination is
    evaluated at most once (memoized), so the returned ranking has no
    duplicates. Returns (ranking best-first as [(value, members, weighted,
    mean, days, se, variety)], evaluated combinations, infeasible
    combinations, how) - variety the draws variety fields of the vote's
    tickets, None without the variety rule (evaluate_subset, 12 Nov 2026).
    """
    k = len(candidates)
    cache = {}

    def score(mask, weighted):
        key = (mask, weighted)
        if key not in cache:
            members = [name for name, on in zip(candidates, mask) if on]
            cache[key] = evaluate(members, weighted)
        return cache[key]

    def value_of(mask, weighted):
        result = score(mask, weighted)
        return result["value"] if result else float("-inf")

    if space == "drop-one":
        how = "plain vote minus at most one row"
        allIn = tuple([True] * k)
        for mask in [allIn] + [allIn[:i] + (False,) + allIn[i + 1:] for i in range(k)]:
            for weighted in (True, False):
                if len(cache) < max_evaluations:
                    score(mask, weighted)
    elif 2 ** k * 2 <= max_evaluations:
        how = "exhaustive"
        for bits in range(2 ** k):
            mask = tuple(bool(bits >> i & 1) for i in range(k))
            for weighted in (True, False):
                score(mask, weighted)
    else:
        how = "local search"
        allIn = tuple([True] * k)
        starts = [(allIn, True), (allIn, False)]
        # Best pair as the third start: k(k-1) evaluations, then the climb
        # from below meets the climb from the all-in vote above.
        bestPair = None
        for i in range(k):
            for j in range(i + 1, k):
                if len(cache) >= max_evaluations:
                    break
                mask = tuple(idx in (i, j) for idx in range(k))
                for weighted in (True, False):
                    v = value_of(mask, weighted)
                    if bestPair is None or v > bestPair[0]:
                        bestPair = (v, mask, weighted)
        if bestPair is not None:
            starts.append((bestPair[1], bestPair[2]))

        for mask, weighted in starts:
            current = value_of(mask, weighted)
            while len(cache) < max_evaluations:
                bestMove = None
                neighbours = [(mask[:i] + (not mask[i],) + mask[i + 1:], weighted) for i in range(k)]
                neighbours.append((mask, not weighted))
                for nMask, nWeighted in neighbours:
                    if len(cache) >= max_evaluations:
                        break
                    v = value_of(nMask, nWeighted)
                    if bestMove is None or v > bestMove[0]:
                        bestMove = (v, nMask, nWeighted)
                if bestMove is None or bestMove[0] <= current:
                    break
                current, mask, weighted = bestMove

    ranking = sorted(
        ((result["value"], [name for name, on in zip(candidates, mask) if on], weighted, result["mean"], result["days"], result.get("se"),
          result.get("variety"))
         for (mask, weighted), result in cache.items() if result),
        key=lambda item: (item[0], -len(item[1])), reverse=True)
    infeasible = sum(1 for result in cache.values() if result is None)
    return ranking, len(cache), infeasible, how


def fair_results(dataset_name, evaluation_days, rng):
    """
    One fair copy of the window's results, a list aligned with
    evaluation_days, for the gate's null (selection_null, 2026-12-22).

    A lottery game: every day's result is drawn anew under the game's own
    rules and nothing else - src/ControlHistories.synthetic_row, the rule of
    the null controls (the main numbers without replacement from the game's
    range, pick3's and Joker+'s digits with replacement, the special columns
    from today's ranges) - cut to the length of the day's stored result.
    Never the real results dealt to other days: every such copy keeps the
    window's number frequencies, so a frequency edge is in the null as well
    and can never be seen against it.

    A market game has no drawing rule. Its fair process is a direction
    nobody can call: each day's stored bins are kept or mirrored as a whole
    (bin b -> K-1-b for every instrument) with probability one half. That
    keeps what a day's instruments share - most of them rise or fall
    together, which is what makes a day's units swing - and removes any edge
    in the direction. The synthetic walk of src/ControlHistories draws every
    instrument on its own; its day totals are narrower than a real market's,
    so the best combination's gain under it would be too small a hurdle.
    """
    if helpers.is_market_game(dataset_name):
        top = MARKET_BINS - 1
        return [[top - int(b) for b in realResult] if rng.random() < 0.5 else [int(b) for b in realResult]
                for _, _, realResult in evaluation_days]
    from src.ControlHistories import GAME_CONFIG, synthetic_row, trailing_ranges   # lazy: it imports the statistical tuner
    cfg = GAME_CONFIG[dataset_name]
    positional = helpers.is_positional_game(dataset_name)
    skip_last, special_count = cfg["skip_last_columns"], cfg["special_column_count"]
    trailing = trailing_ranges(dataset_name, [], cfg)   # the special columns' ranges; Lotto's bonus needs none
    return [synthetic_row(rng, cfg, positional, trailing, special_count, skip_last)[:len(realResult)]
            for _, _, realResult in evaluation_days]


def null_seed(dataset_name, evaluation_days):
    """The null's seed: the game and its window's last day, so a rerun on the same window draws the same copies."""
    last = evaluation_days[-1][0].strftime("%Y-%m-%d") if evaluation_days else ""
    return zlib.crc32(f"{dataset_name}|{last}|{len(evaluation_days)}".encode("utf-8"))


def selection_null(candidates, dataset_name, evaluation_days, evaluator, search, blind=(), copies=NULL_COPIES,
                   percentile=NULL_PERCENTILE, seed=None, progress=None):
    """
    The max-statistic null of the gate (2026-12-22, see NULL_COPIES): on
    `copies` fair copies of the window (fair_results - the stored tickets
    stay, the results are fair) the run's own search is repeated and the best
    usable combination's gain over the plain vote is taken.

      evaluator(results, days)  -> evaluate(members, weighted) for a copy
                                   (days: the evaluation days with the copy's
                                   results in place of the real ones)
      search(evaluate)          -> search_subsets' return value
      blind                     {(members tuple, weighted)} that cannot be the
                                challenger (input-blind votes: the tickets do
                                not change with the results, so the same
                                combinations are blind in every copy)

    Returns {"copies", "percentile", "gain": that percentile of the gains,
    "gainMean", "gainMax"}, or None when the plain vote cannot be scored or
    no combination is usable (then there is nothing to gate).
    """
    rng = np.random.default_rng(null_seed(dataset_name, evaluation_days) if seed is None else seed)
    blind = set(blind or ())
    gains = []
    for copy_index in range(int(copies)):
        results = fair_results(dataset_name, evaluation_days, rng)
        days = [(date, rows, result) for (date, rows, _), result in zip(evaluation_days, results)]
        evaluate = evaluator(results, days)
        plain = evaluate(list(candidates), True)
        if not plain:
            return None
        ranking = search(evaluate)[0]
        best = next((item[0] for item in ranking if (tuple(item[1]), bool(item[2])) not in blind), None)
        if best is None:
            return None
        gains.append(float(best) - float(plain["value"]))
        if progress:
            progress(copy_index + 1, int(copies))
    if not gains:
        return None
    return {"copies": len(gains), "percentile": float(percentile), "gain": float(np.percentile(gains, percentile)),
            "gainMean": float(np.mean(gains)), "gainMax": float(np.max(gains))}


def distinct_votes(combinations, vote_scores, dataset_name):
    """
    How many different votes the (members, weighted) combinations are (2026-12-23): a weighted vote that weighs
    every member as the flat one does (src/VoteRows.weighted_is_flat - on a set game every combination, until a gate
    record carries an out-of-sample score) is its flat twin's vote, scored twice. The count is what the gate's
    selection term is taken for (TuningGate.challenge n_trials): the challenger is the best of that many votes.
    """
    seen = set()
    for members, weighted in combinations:
        members = list(members)
        flat = (not weighted) or weighted_is_flat(members, vote_scores, dataset_name)
        seen.add((tuple(sorted(members)), not flat))
    return len(seen)


def without_twins(ranking, vote_scores, dataset_name):
    """
    The ranking without the flat twin of a weighted vote that weighs every member 1.0 (2026-12-23): the same vote,
    the same value, once is enough - in the study, and in the count the gate's selection term is taken for. The
    weighted one stays: the plain vote the gate reverts to is the weighted all-in vote.
    """
    weightedFlat = {tuple(item[1]) for item in ranking
                    if item[2] and weighted_is_flat(list(item[1]), vote_scores, dataset_name)}
    return [item for item in ranking if item[2] or tuple(item[1]) not in weightedFlat]


def record_results(study, candidates, ranking, limit, runTag, results=None):
    """
    Writes the ranking (best first, at most `limit` entries) into the Optuna
    study as completed trials - the include flags and the weighted flag as
    categorical parameters, members/mean/days/run as user attributes - so
    db.sqlite3 and the dashboard carry this run's ranking without duplicates.

    `results` (2026-12-23): {(members tuple, weighted): score_votes' result}
    of the evaluated combinations - a recorded trial's "tuning" then carries
    what the bound is of and its per-day series, which the gate pairs day by
    day against its references (the ranking's own entries hold the summary
    figures only).
    """
    distributions = {include_param(name): optuna.distributions.CategoricalDistribution([True, False])
                     for name in candidates}
    distributions["subsetEnsembleWeighted"] = optuna.distributions.CategoricalDistribution([True, False])
    recorded = 0
    for value, members, weighted, mean, days, se, variety in ranking[:limit]:
        params = {include_param(name): (name in members) for name in candidates}
        params["subsetEnsembleWeighted"] = bool(weighted)
        extra = (results or {}).get((tuple(members), bool(weighted)))
        study.add_trial(optuna.trial.create_trial(
            params=params, distributions=distributions, value=float(value),
            user_attrs={"members": list(members), "mean": float(mean), "scored_days": int(days), "run": runTag,
                        "tuning": subset_tuning(value, mean, days, se, variety, extra=extra)}))
        recorded += 1
    return recorded


def subset_tuning(value, mean, days, se, variety=None, extra=None):
    """
    The gate's diagnostics for a scored combination (TuningGate.challenge reads a trial's "tuning" attr), with the
    draws variety fields (input_blind, same_ticket_mean, ...) when the variety rule scored them (12 Nov 2026) and,
    from a score_votes result as `extra` (2026-12-22), what the bound is of ("objective", objective_kind), a payout
    game's raw profit per bet and lucky strikes, and the per-day series (src/TuningScore.SERIES_KEYS, 2026-12-23) the
    gate takes its paired margins and the out-of-sample score from - the gate leaves the series out of its record.
    """
    out = {"score": float(value), "kind": "subset_bound", "days": int(days), "mean": float(mean),
           "score_se": (float(se) if se is not None else None)}
    for key in ("objective", "profit_per_bet", "lucky_strikes") + tuple(tscore.SERIES_KEYS):
        if extra and extra.get(key) is not None:
            out[key] = extra[key]
    if variety:
        out.update(variety)
    return out


def reference_flags(existingData, candidates):
    """
    The gate's two references as include-flag dicts over this run's
    candidates, and a note when the served selection is not what the gate
    scores: (served, defaults, note).

    The served selection is bestParams "subsetEnsembleModels" /
    "subsetEnsembleWeighted" (weighted by default, as Predictor.
    addSubsetEnsemblePrediction reads it). When nothing was ever written, or
    a served member is no longer a candidate (a row the pipeline stopped
    emitting: live, Predictor skips a small selection on every day that
    member is absent, and a broad one votes without it, which is no
    combination of what was selected), the served flags are all False:
    the incumbent then scores -inf (evaluate_subset needs two members), so
    the run writes the challenger when it clears the plain vote by the
    margin and the plain vote otherwise, and the row is served again. The
    review of 15 Oct 2026 caught the first draft scoring "served minus the
    missing member" instead - a proxy the challenger could never beat by the
    margin, which would have kept a dead selection for good.

    The plain vote - every candidate, weighted - is the all-in vote over this
    run's candidates: what the WeightedEnsemble Model restricts to those rows
    (on a market weighted by the candidates' own scores, member_scores, since
    25 Oct 2026).
    """
    defaults = {include_param(name): True for name in candidates}
    defaults["subsetEnsembleWeighted"] = True
    nothing = {include_param(name): False for name in candidates}
    nothing["subsetEnsembleWeighted"] = bool(existingData.get("subsetEnsembleWeighted", True))
    members = [name for name in (existingData.get("subsetEnsembleModels") or [])]
    if not members:
        return nothing, defaults, "nothing served before this run - the incumbent is scored as nothing"
    missing = [name for name in members if name not in candidates]
    if missing:
        return nothing, defaults, (f"served member(s) not among this run's candidates: {', '.join(missing)} - "
                                   f"the served selection cannot vote as it was selected and is scored as nothing")
    served = {include_param(name): (name in set(members)) for name in candidates}
    served["subsetEnsembleWeighted"] = bool(existingData.get("subsetEnsembleWeighted", True))
    return served, defaults, None


def gate_objective(trial, candidates, evaluate):
    """The search's evaluation as a trial objective, for the gate's reference scoring (a FixedTrial of flags)."""
    members = [name for name in candidates if trial.suggest_categorical(include_param(name), [True, False])]
    weighted = bool(trial.suggest_categorical("subsetEnsembleWeighted", [True, False]))
    result = evaluate(members, weighted)
    if not result:
        return float("-inf")
    trial.set_user_attr("tuning", subset_tuning(result["value"], result["mean"], result["days"], result.get("se"),
                                                result.get("variety"), extra=result))
    return float(result["value"])


def members_of(params, candidates):
    """(members, weighted) from a dict of include flags."""
    return [name for name in candidates if params.get(include_param(name))], bool(params.get("subsetEnsembleWeighted", True))


def vote_shape(members, weighted, voteScores, dataset_name):
    """
    What a selection votes as under this run's weights (voteScores: what the
    weighted vote is weighted with - modelScores, on a market this run's
    subset_weights), for the gate's record (25 Oct 2026): "effectiveMembers",
    the members that can still change its ticket (src/VoteRows.effective_
    members - one member that outweighs the rest makes the vote its ticket),
    and "weightedEqualsFlat", a weighted vote that weighs every member as the
    flat one does (every weight 1.0: unscored, or scored at the minimum - the
    market members under modelScores until 25 Oct 2026), so "weighted" is the
    flat vote.
    """
    return {"effectiveMembers": effective_members(members, voteScores if weighted else None, dataset_name),
            "weightedEqualsFlat": bool(weighted and weighted_is_flat(members, voteScores, dataset_name))}


def study_name(dataset_name):
    """The game's Optuna study, which is also its key in the result file."""
    return f"{dataset_name}-subset_ensemble"


def run_history(args, now=None, log=print):
    """
    The run's history (2026-12-22, the search-defaults review): what --fresh / --history-from ask for, and without
    either a fresh start stamped now - every run of this tuner starts its studies fresh. The studies hold the
    rankings of earlier runs and no sampler reads them: the search is an enumeration.
    """
    asked = sarchive.asked(args, now=now, log=log)
    if asked:
        return asked
    stamp = sarchive.stamp_now(now)
    if log:
        log(f"History: every study of this run starts fresh ({stamp}) - the tuner's default since 2026-12-22")
    return {"": stamp}


def tune_game(dataset_name, path, evaluationDayCount, maxEvaluations, recordLimit, confidencePenalty, optunaDatabase, runTag,
              lockbox=None, variety_line=None, result_file=None, space=DEFAULT_SEARCH_SPACE, null_copies=NULL_COPIES):
    """
    _tune_game, with the result file's "failed" when it raises (12 Nov 2026). variety_line: the variety rule's line
    (None: off - main() always passes one); result_file: the Hyperopts page's JSON file (None: nothing written);
    space: the search space (SEARCH_SPACES); null_copies: the fair copies of the gate's null (NULL_COPIES).
    """
    try:
        return _tune_game(dataset_name, path, evaluationDayCount, maxEvaluations, recordLimit, confidencePenalty,
                          optunaDatabase, runTag, lockbox=lockbox, variety_line=variety_line, result_file=result_file,
                          space=space, null_copies=null_copies)
    except Exception as e:
        tres.safe_write_result(result_file, study_name(dataset_name), status="failed", current=None, error=str(e)[:500])
        raise


def _skipped(result_file, dataset_name, reason):
    """A game this run cannot tune (too few days, no candidates, switched off): the result file says why."""
    print(f"Skipping {dataset_name}: {reason}")
    tres.safe_write_result(result_file, study_name(dataset_name), status="skipped", current=None, decision=None,
                           reason=reason, finishedAt=tres.now_iso())


def _number_or_none(value):
    """A finite float, else None: bestParams_<game>.json is read by Node as well, which rejects NaN and Infinity."""
    return float(value) if isinstance(value, (int, float)) and np.isfinite(value) else None


def _tune_game(dataset_name, path, evaluationDayCount, maxEvaluations, recordLimit, confidencePenalty, optunaDatabase,
               runTag, lockbox=None, variety_line=None, result_file=None, space=DEFAULT_SEARCH_SPACE,
               null_copies=NULL_COPIES):
    """
    One game: the candidate rows, the search, this run's ranking into the
    study, the gate, the write. Extracted from __main__ on 15 Oct 2026 so a
    scratch root can exercise it.

    `lockbox` (src/Lockbox.py, 26 Oct 2026): its draws leave the window right
    after loading, before anything is chosen - the candidate rows' coverage,
    every subset's value, the market vote weights (member_scores), the gate's
    references and the standard error of its margin are all on the other
    days. Nothing here is fitted, so the days simply go; the window is not
    lengthened to make up for them (until 26 Oct 2026 this tuner had no
    lockbox code at all: 25-26 of the ~100 days of euromillions, lotto and
    eurodreams were lockbox draws, 12 of vikinglotto's 48).

    The methods rule (METHODS_RULE, 2026-12-22): the days whose vote rows do
    not carry the stamp of the current methods leave the window the same
    way, and while the stamped days are less than METHODS_MIN_COVERAGE of it
    nothing is searched - the plain vote of the candidate rows is written and
    the record says why.

    The gate is selection-aware since 2026-12-22 (selection_null): the
    search is repeated on fair copies of the window and the challenger must
    gain more over the plain vote than the 95th percentile of what the best
    combination gains there.

    The result file (12 Nov 2026): "running" at the start (wanted = the evaluation budget, then the number this game's
    search will really evaluate), "current" per evaluated combination (throttled, no draw: one takes milliseconds) and
    per gate reference, "progress" during the search (its own counts) and, once the ranking is recorded, the study's
    trial_progress, "gate", then "done" with the decision and what it wrote; "skipped" with the reason for a game this
    run cannot tune.
    """
    print(f"\n{dataset_name.capitalize()}")
    historyDir = os.path.join(path, "data", "database", dataset_name)
    studyName = study_name(dataset_name)
    # variety: lottery games only (VARIETY_LINE's comment - a market's bins may rightly repeat)
    varietyLine = None if helpers.is_market_game(dataset_name) else variety_line
    tres.safe_write_result(result_file, studyName, tuner="ensemble", game=dataset_name, row=ROW_NAME, status="running",
                           wanted=int(maxEvaluations), days=int(evaluationDayCount), gate=bool(GATE_ENABLED),
                           varietyLine=varietyLine, startedAt=tres.now_iso(), current=None)

    evaluation_days = load_evaluation_days(historyDir, evaluationDayCount)
    windowDays = len(evaluation_days)
    evaluation_days, lockedDays = lockbox_split_days(evaluation_days, lockbox)
    if lockbox:
        print(describe_lockbox_withheld(dataset_name, lockbox, len(lockedDays), len(evaluation_days)))
    if len(evaluation_days) < MIN_EVALUATION_DAYS:
        _skipped(result_file, dataset_name,
                 f"only {len(evaluation_days)} day JSONs with both "
                 f"a currentPrediction and a realResult{' outside the lockbox' if lockedDays else ''} "
                 f"(need at least {MIN_EVALUATION_DAYS})")
        return

    # The methods rule (2026-12-22): only the days made under the current methods are scored, and only when they
    # are most of the window - otherwise the plain vote is served, below, once the candidates are known
    scoreableDays = len(evaluation_days)
    stampedDays = [day for day in evaluation_days if made_under_current_methods(day[1])]
    covered = (not METHODS_RULE) or (len(stampedDays) >= MIN_EVALUATION_DAYS
                                     and len(stampedDays) >= METHODS_MIN_COVERAGE * scoreableDays)
    methods = {"since": METHODS_SINCE, "days": len(stampedDays), "of": scoreableDays, "needed": METHODS_MIN_COVERAGE}
    if METHODS_RULE:
        print(f"Made under the methods of {METHODS_SINCE}: {len(stampedDays)} of {scoreableDays} scoreable days"
              + ("" if covered else f" - less than {METHODS_MIN_COVERAGE:.0%}: no selection, the plain vote is served"))
        if covered:
            evaluation_days = stampedDays
    print(f"{'Evaluating on' if covered else 'Candidates from'} {len(evaluation_days)} days "
          f"({evaluation_days[0][0].date()} .. {evaluation_days[-1][0].date()})")

    candidates, stale = candidate_rows(evaluation_days)
    if stale:
        print(f"Not candidates (history but absent from {RECENT_DAYS - RECENT_MIN_DAYS + 1}+ of the "
              f"last {RECENT_DAYS} days - no longer emitted?): {', '.join(stale)}")
    if len(candidates) < 2:
        _skipped(result_file, dataset_name, f"only {len(candidates)} candidate row(s) present on "
                                             f"at least {MIN_ROW_COVERAGE:.0%} of those days")
        return
    print(f"Candidate rows ({len(candidates)}): {', '.join(candidates)}")
    paramNames = [include_param(name) for name in candidates]
    if len(set(paramNames)) != len(paramNames):
        _skipped(result_file, dataset_name, "two candidate rows map to the same parameter name")
        return

    jsonBestParamsFilePath = os.path.join(path, f"bestParams_{dataset_name}.json")
    existingData = {}
    if os.path.exists(jsonBestParamsFilePath):
        with open(jsonBestParamsFilePath, "r") as infile:
            existingData = json.load(infile)
    # what the decision changes, for the result file (TuningResult.writes_between)
    servedBefore = copy.deepcopy(existingData)

    if helpers.is_jokerplus(dataset_name) and not existingData.get(JOKERPLUS_ENSEMBLE_FLAG, False):
        _skipped(result_file, dataset_name, f"the vote rows are switched off for Joker+ "
                 f"(set \"{JOKERPLUS_ENSEMBLE_FLAG}\": true in bestParams_{dataset_name}.json to tune and serve them)")
        return

    kenoSubsetSizes = get_keno_subset_sizes(dataset_name, existingData)
    if "keno" in dataset_name and not kenoSubsetSizes:
        _skipped(result_file, dataset_name, f"no use_5..use_10 subset sizes enabled in "
                                             f"bestParams_{dataset_name}.json, nothing to score profit on")
        return

    modelScores = existingData.get("modelScores", {})

    if not covered:
        # Nothing is scored on tickets of the methods before: no search, no study, no weights. The plain vote - every
        # candidate row, weighted - is what the gate itself reverts to; it is written here unless it is served already.
        if voter_count(candidates, dataset_name) < 2:
            _skipped(result_file, dataset_name, "the candidate rows are one voter on a market game")
            return
        served, defaults, note = reference_flags(existingData, candidates)
        already = note is None and served == defaults
        decision = "kept" if already else "reverted"
        reason = (f"{len(stampedDays)} of the window's {scoreableDays} scoreable days were made under the methods of "
                  f"{METHODS_SINCE} (a selection needs {METHODS_MIN_COVERAGE:.0%}): nothing is selected on tickets of "
                  f"the methods before. The plain vote of the {len(candidates)} candidate rows is served until the day "
                  f"files are rebuilt or the window has filled with new days"
                  + (" - it is served already" if already else ""))
        record = {"date": datetime.now(timezone.utc).isoformat(timespec="seconds"), "tuner": "HyperoptEnsemble",
                  # as a gate record names itself (src/TuningGate.challenge); nothing was scored, so there is no
                  # out-of-sample score and no install to count one from - the first scored run starts that count
                  "label": studyName, "sample": "in-sample", "servedScoreOos": None,
                  "window_days": windowDays, "lockbox_days_withheld": len(lockedDays), "decision": decision,
                  "reason": reason, "trial": None, "challenger": None, "incumbent": None, "default": None,
                  "challenger_tuning": None, "incumbent_tuning": None, "default_tuning": None,
                  "methods": methods, "candidates": list(candidates)}
        existingData.setdefault("tuningGate", {})[ROW_NAME] = record
        if not already:
            existingData.update({
                "subsetEnsembleModels": list(candidates),
                "subsetEnsembleWeighted": True,
                "subsetEnsembleObjective": None,
                "subsetEnsembleMean": None,
                "subsetEnsembleTunedOn": {"days": 0, "from": None, "to": None, "lockboxDaysWithheld": len(lockedDays),
                                          "candidates": len(candidates), "evaluated": 0, "search": "none",
                                          "confidencePenalty": confidencePenalty, "decision": decision,
                                          "methods": METHODS_SINCE},
            })
        if helpers.is_market_game(dataset_name) and existingData.pop(SUBSET_WEIGHTS_KEY, None) is not None:
            # the market weights were each row's own score on tickets of the methods before: gone with the selection,
            # the weighted vote falls back to modelScores until a run scores the rows again
            record["weights_note"] = f"{SUBSET_WEIGHTS_KEY} removed - scored on tickets of the methods before"
        record.update(vote_shape(list(existingData.get("subsetEnsembleModels") or []),
                                 bool(existingData.get("subsetEnsembleWeighted", True)),
                                 weight_scores(dataset_name, existingData, modelScores), dataset_name))
        print(f"  {studyName}: {decision.upper()} - {reason}")
        with open(jsonBestParamsFilePath, "w+") as outfile:
            json.dump(existingData, outfile, indent=4)
        if result_file:
            writes = tres.writes_between(servedBefore, existingData, rows=[ROW_NAME])
            tres.safe_write_result(result_file, studyName, status="done", current=None, decision=decision, reason=reason,
                                   summary=f"  {studyName}: {reason}", record=record, challengerParams=None,
                                   wanted=0, finishedAt=tres.now_iso(), **writes)
        return

    specialColumnCount = next(
        (count for game, count in Helpers.SPECIAL_COLUMN_COUNTS.items() if game in dataset_name), 0)
    fallbackMainCount = main_count_of(evaluation_days[-1][1], specialColumnCount, 0)
    # What the weighted vote is weighted with (src/VoteRows.weight_scores): on a set game the rows' out-of-sample
    # scores and nothing else since 2026-12-22 (every row 1.0 until a gate record carries one), on pick3 and Joker+
    # modelScores, and on a market each candidate's own score under this objective on this window (25 Oct 2026) -
    # written with the selection below, so the served row and every combination scored here, the gate's references
    # included, weigh the members alike
    voteScores, memberResults = weight_scores(dataset_name, existingData, modelScores), None
    if helpers.is_market_game(dataset_name):
        memberResults = member_scores(candidates, dataset_name, evaluation_days, confidencePenalty)
        voteScores = subset_weights(memberResults) or modelScores   # none scored: what the served row falls back to
        if memberResults:
            print("Vote weights from each candidate's own score: " + ", ".join(
                f"{name} {weight:.2f}" for name, weight in sorted(voteScores.items(), key=lambda item: -item[1])))
        else:
            print("No candidate has enough scored days for a vote weight of its own - weighted by modelScores")
    # The served row slices its Keno subsets with the tuned
    # WeightedEnsemble mode/temperature unless it has its own - written for
    # keno below, so it is served with what it is gated with (keno_slicing).
    subsetMode, subsetTemperature, slicingFrom = keno_slicing(existingData)

    # What each row votes with on a set game: its own ranking of the whole range, from the scores the day file kept
    # (src/VoteRows.vote_ranks, 2026-12-22) - once per day, whatever the combination
    ranksByDay = [vote_ranks(rows, dataset_name) for _, rows, _ in evaluation_days]
    realResults = [realResult for _, _, realResult in evaluation_days]
    dayNames = day_names_of(evaluation_days)
    votesCache = {}
    # every combination's result on the real draws, with its per-day series: what a recorded trial's "tuning" carries
    # to the gate (record_results, 2026-12-23)
    realScored = {}

    def votes_for(members, weighted, scores, cacheable):
        # a combination's votes do not depend on the results: voted once, scored against the real results and
        # against every fair copy of the gate's null
        key = (tuple(members), bool(weighted))
        if cacheable and key in votesCache:
            return votesCache[key]
        votes = subset_votes(members, weighted, dataset_name, evaluation_days, scores, specialColumnCount,
                             fallbackMainCount, kenoSubsetSizes, subsetMode, subsetTemperature, ranks_by_day=ranksByDay)
        if cacheable:
            votesCache[key] = votes
        return votes

    def evaluator(results, scores=None, variety=None, real=False):
        """
        evaluate(members, weighted) against `results`; `scores`: other vote weights than this run's (a null copy's);
        `real`: the window's own results - scored with the per-day series and kept (realScored).
        """
        own = scores is None
        scores = voteScores if own else scores

        def evaluate(members, weighted):
            # a flat vote reads no weights, so its votes are the same under any
            votes = votes_for(members, weighted, scores, own or not weighted)
            result = score_votes(votes, results, dataset_name, len(evaluation_days), confidencePenalty,
                                 variety_line=variety, day_names=dayNames if real else None)
            if real and result:
                realScored[(tuple(members), bool(weighted))] = result
            return result
        return evaluate

    evaluate = evaluator(realResults, variety=varietyLine, real=True)

    def null_evaluator(results, days):
        # A market's vote weights are each candidate's own score on the window: part of what the run chose from the
        # results, so a fair copy derives its own from its own results
        if memberResults is None:
            return evaluator(results)
        return evaluator(results, scores=subset_weights(member_scores(candidates, dataset_name, days, confidencePenalty))
                         or modelScores)

    if not evaluate(list(candidates), True):
        _skipped(result_file, dataset_name, f"the plain vote of the {len(candidates)} candidate rows cannot be scored "
                 f"(it votes on less than {MIN_TRIAL_COVERAGE:.0%} of the window, or one row outweighs the rest): "
                 f"nothing to measure a selection against - keeping existing params")
        return

    planned = space_size(len(candidates), maxEvaluations, space)
    search = lambda evaluateCopy: search_subsets(candidates, evaluateCopy, maxEvaluations, space)
    search_evaluate = evaluate
    if result_file:
        tres.safe_write_result(result_file, studyName, wanted=planned)
        # the search's own progress (the study gets its trials only when the ranking is recorded below): every
        # evaluated combination counts, a feasible one as COMPLETE, an infeasible one (too few members, days or
        # voters) as INFEASIBLE; best = the highest value so far and its members
        searchState = {"n": 0, "feasible": 0, "best": None, "written": 0.0}

        def search_evaluate(members, weighted):
            result = evaluate(members, weighted)
            searchState["n"] += 1
            if result:
                searchState["feasible"] += 1
                if searchState["best"] is None or result["value"] > searchState["best"]["score"]:
                    searchState["best"] = {"trial": None, "score": float(result["value"]),
                                           "params": {"members": list(members), "weighted": bool(weighted)}}
            now = time.time()
            if now - searchState["written"] >= RESULT_THROTTLE_SECONDS or searchState["n"] >= planned:
                searchState["written"] = now
                n, ok = searchState["n"], searchState["feasible"]
                tres.safe_write_result(
                    result_file, studyName,
                    current=tres.current("trial", None, None, trial=None, evaluated=n, of=planned),
                    progress={"states": {"COMPLETE": ok, "INFEASIBLE": n - ok}, "done": n, "best": searchState["best"]})
            return result

    searchStart = time.time()
    ranking, evaluated, infeasible, how = search(search_evaluate)
    print(f"{how}: {evaluated} combinations evaluated ({infeasible} infeasible) "
          f"in {time.time() - searchStart:.1f}s")
    if not ranking:
        _skipped(result_file, dataset_name, f"no feasible subset (none votes on "
                                             f"{MIN_TRIAL_COVERAGE:.0%} of the window) - keeping existing params")
        return
    # every scored combination, the twins with them: the null's copies score them all, so all of them are named blind
    scoredRanking = ranking
    ranking = without_twins(ranking, voteScores, dataset_name)
    if len(ranking) < len(scoredRanking):
        print(f"  {len(scoredRanking) - len(ranking)} flat votes are their weighted twin's (every member weighs 1.0): "
              f"{len(ranking)} different votes")

    # The study is the record of this run's ranking (best first,
    # no duplicates); older runs' trials stay as history and
    # RUNNING leftovers of a killed run are marked failed.
    # History (2026-12-22, src/StudyArchive.py): a run asked to start fresh - or a game marked so on the Hyperopts
    # page since this study's trials - has the earlier runs' rankings archived and removed before this one is added.
    # A run of this script always asks (run_history).
    sarchive.ensure(studyName, optunaDatabase, HISTORY, tuner="ensemble", game=dataset_name, row="",
                    result_file=result_file)
    study = open_study(studyName, optunaDatabase, quiet=True)
    fail_stale_running_trials(study)
    known_trials = {t.number for t in study.get_trials(deepcopy=False)}   # before this run's ranking is added
    recordStart = time.time()
    recorded = record_results(study, candidates, ranking, recordLimit, runTag, results=realScored)
    print(f"Recorded the best {recorded} combinations into study {studyName} "
          f"in {time.time() - recordStart:.1f}s")
    tres.safe_write_result(result_file, studyName,
                           progress=tres.trial_progress(study.get_trials(deepcopy=False), known_trials))
    if varietyLine is not None:
        blind = sum(1 for item in ranking if (item[6] or {}).get("input_blind") is True)
        print(f"  variety: {blind} of {len(ranking)} feasible combinations give the same ticket on "
              f"{tres.line_text(varietyLine)} or more of their scored days (input-blind)")

    value, members, weighted, mean, days, _se, _variety = ranking[0]
    baseline = next((item for item in ranking if len(item[1]) == len(candidates) and item[2]), None)
    metric = {"capped_profit": "capped profit per bet above a fair ticket", "positional": "slot hits",
              "market": "fixed-rule units per day", "hits": "avg main hits"}[objective_kind(dataset_name)]
    if helpers.is_positional_game(dataset_name):
        metric += " (per-slot vote)"
    print(f"Best subset for {dataset_name} ({metric} {mean:.4f}, lower bound {value:.4f} on "
          f"{days} days, {'weighted' if weighted else 'flat'} vote): {', '.join(members)}")
    if baseline:
        print(f"  all-in weighted vote (the WeightedEnsemble Model over the same rows): "
              f"{metric} {baseline[3]:.4f}, lower bound {baseline[0]:.4f} on {baseline[4]} days")

    # The gate: this run's best combination against the served selection and the plain vote, re-scored by
    # the same evaluation (reference_flags, gate_objective). Until 15 Oct 2026 the best combination was
    # written as it was - the last tuner of the chain to do so.
    served, defaults, note = reference_flags(existingData, candidates)
    # A served selection one member outweighs under this run's weights is that member's ticket: evaluate_subset
    # scores it as nothing, and the record says why (25 Oct 2026)
    servedMembers, servedWeighted = members_of(served, candidates)
    servedEffective = vote_shape(servedMembers, servedWeighted, voteScores, dataset_name)["effectiveMembers"]
    if len(servedMembers) >= 2 and voter_count(servedMembers, dataset_name) < 2:
        # XGBoost + LightGBM alone on a market: one voter, scored as nothing - not "XGBoost's ticket" (25 Oct 2026)
        note = f"the served selection ({', '.join(servedMembers)}) is one voter on a market game - scored as nothing"
    elif len(servedMembers) >= 2 and len(servedEffective) < 2:
        note = (f"the served selection is {servedEffective[0]}'s ticket under this run's weights (it outweighs the "
                f"other member(s) together) - scored as nothing")
    if note:
        print(f"  {studyName}: {note}")
    study = open_study(studyName, optunaDatabase, quiet=True)
    objective = lambda trial, candidates=candidates, evaluate=evaluate: gate_objective(trial, candidates, evaluate)
    if result_file:
        tres.safe_write_result(result_file, studyName, status="gate", current=None)

    def gateEvaluate(params, role):
        # the gate's own default (TuningGate.evaluate_reference in a forked child), with the reference named first
        if result_file:
            tres.safe_write_result(result_file, studyName, current=tres.current(role, None, None))
        score, tuning = evaluate_reference(objective, params, GATE_TIMEOUT_SECONDS, f"{studyName} {role}")
        if score is None:
            # A reference the child could not score (a timeout, an error) "cannot block" in the gate - but the null's
            # margin is measured against the plain vote, so here it is scored again in this process rather than
            # dropped (2026-12-22): the evaluation is a few array operations, nothing a fork has to isolate
            try:
                trial = optuna.trial.FixedTrial(dict(params))
                score, tuning = float(objective(trial)), trial.user_attrs.get("tuning")
            except Exception as e:
                print(f"  {studyName} {role}: not scored in this process either ({e})")
                score, tuning = None, None
        return score, tuning

    # The selection-aware margin (2026-12-22, NULL_COPIES): the same search on fair copies of the window. Input-blind
    # combinations cannot be the challenger, here or there - their tickets do not change with the results.
    null, gateMargin = None, GATE_MARGIN
    if GATE_ENABLED:
        blindCombinations = {(tuple(item[1]), bool(item[2])) for item in scoredRanking
                             if (item[6] or {}).get("input_blind") is True}
        nullState = {"written": 0.0}

        def null_progress(done, of):
            now = time.time()
            if result_file and (now - nullState["written"] >= RESULT_THROTTLE_SECONDS or done >= of):
                nullState["written"] = now
                tres.safe_write_result(result_file, studyName, current=tres.current("fair copies of the window", done, of))

        nullStart = time.time()
        null = selection_null(candidates, dataset_name, evaluation_days, null_evaluator, search, blind=blindCombinations,
                              copies=max(NULL_MIN_COPIES, int(null_copies)), progress=null_progress)
        if null:
            gateMargin = max(GATE_MARGIN, null["gain"])
            print(f"  selection null: on {null['copies']} fair copies of the window the best of {evaluated} combinations "
                  f"gains {null['gainMean']:+.4f} over the plain vote on average, {null['gain']:+.4f} at the "
                  f"{null['percentile']:g}th percentile - the challenger's margin ({time.time() - nullStart:.1f}s)")
        else:
            # no null, no measure of what selection alone gives: the challenger is not written (fail closed)
            gateMargin = float("inf")
            print(f"  selection null: could not be built (no usable combination, or the plain vote unscored on a "
                  f"copy) - the challenger is not written")
    # n_trials (2026-12-23, the gate's own selection term - src/TuningGate.margin_in_se): the challenger is the best
    # of every usable vote the search scored (distinct_votes), not of the DEFAULT_RECORD_TRIALS recorded ones. The
    # gate's margin against each reference is then the larger of the null's percentile above and (the expected lead
    # of the best of that many + GATE_SE_MARGIN) standard errors of the paired day-by-day difference: two readings of
    # the same selection - the null knows how alike the combinations are, the paired difference how alike the
    # challenger and the reference - and the challenger has to clear both.
    usable = distinct_votes([(item[1], item[2]) for item in ranking
                             if not (GATE_ENABLED and (tuple(item[1]), bool(item[2])) in blindCombinations)],
                            voteScores, dataset_name)
    outcome = challenge(study, known_trials, objective, served, make_defaults(defaults, existingData),
                        timeout_seconds=GATE_TIMEOUT_SECONDS, label=studyName, margin=gateMargin,
                        enabled=GATE_ENABLED, window_days=windowDays, se_margin=GATE_SE_MARGIN,
                        lockbox_withheld=len(lockedDays), revert_margin=GATE_REVERT_MARGIN, evaluate=gateEvaluate,
                        variety=varietyLine is not None,
                        variety_rule=tres.variety_rule(varietyLine, "draws") if varietyLine is not None else None,
                        n_trials=max(1, usable), row=ROW_NAME)
    record = outcome["record"]
    record["candidates"] = list(candidates)
    record["methods"] = methods
    if GATE_ENABLED:
        # what the margin was made of, beside subsetEnsembleMean: the mean is in-sample, the best of `combinations`
        challengerScore, defaultScore = _number_or_none(outcome["challenger"]), _number_or_none(outcome["default"])
        realGain = challengerScore - defaultScore if challengerScore is not None and defaultScore is not None else None
        record["selectionNull"] = {
            "rule": (f"the challenger is written only when its gain over the plain vote exceeds the "
                     f"{NULL_PERCENTILE:g}th percentile of the best combination's gain on fair copies of the window "
                     f"(the same stored tickets, the same search, "
                     + ("each day's bins kept or mirrored" if helpers.is_market_game(dataset_name)
                        else "results drawn under the game's own rules") + ")"),
            "search": how, "combinations": int(evaluated),
            # the different votes among them that could be the challenger (distinct_votes): the gate's n_trials
            "votes": int(usable),
            "copies": null["copies"] if null else 0,
            "percentile": NULL_PERCENTILE,
            "gain": round(null["gain"], 6) if null else None,
            "gainMean": round(null["gainMean"], 6) if null else None,
            "gainMax": round(null["gainMax"], 6) if null else None,
            "realGain": round(realGain, 6) if realGain is not None else None,
            # "above selection noise" only for a challenger that was written: one above the null's percentile that
            # the gate still kept out (its margin on the paired difference, the served selection) says so
            "verdict": ("not built - the challenger is not written" if not null
                        else "above selection noise" if outcome["decision"] == "replaced"
                        else "above the null's percentile, not written by the gate" if realGain is not None and realGain > null["gain"]
                        else "no combination above selection noise"),
        }
        if null and outcome["decision"] != "replaced" and record["selectionNull"]["verdict"].startswith("no combination"):
            record["reason"] = f"{record['reason']} - no combination above selection noise" \
                               f" (gain {realGain if realGain is None else format(realGain, '+.4f')} against " \
                               f"{null['gain']:+.4f}, the {NULL_PERCENTILE:g}th percentile on {null['copies']} fair copies)"
            outcome["reason"] = record["reason"]
            outcome["summary"] = f"{outcome['summary']}\n  {studyName}: no combination above selection noise"
    print(outcome["summary"])
    if note:
        record["incumbent_note"] = note
    existingData.setdefault("tuningGate", {})[ROW_NAME] = record

    def selection_keys(params, decision):
        """The keys a selection is written as (the gate's params, or the challenger's for the result file)."""
        members, weighted = members_of(params, candidates)
        chosen = next((item for item in ranking if set(item[1]) == set(members) and item[2] == weighted), None)
        if chosen is None:   # the plain vote was not among the evaluated combinations (a local search can miss it)
            result = evaluate(members, weighted) or {"value": None, "mean": None, "days": 0}
            chosen = (result["value"], members, weighted, result["mean"], result["days"], result.get("se"), None)
        value, _members, _weighted, mean, days = chosen[:5]
        value, mean = _number_or_none(value), _number_or_none(mean)
        # Only the derived selection is written - never the row's own
        # score into modelScores (it would feed back into its own
        # weights), and not the include flags.
        return {
            "subsetEnsembleModels": list(members),
            "subsetEnsembleWeighted": bool(weighted),
            # in-sample, and the best of "evaluated" combinations: the record's selectionNull says what that alone gives
            "subsetEnsembleObjective": round(value, 4) if value is not None else None,
            "subsetEnsembleMean": round(mean, 4) if mean is not None else None,
            "subsetEnsembleTunedOn": {
                "days": int(days),
                "from": evaluation_days[0][0].strftime("%Y-%m-%d"),
                "to": evaluation_days[-1][0].strftime("%Y-%m-%d"),
                # the window's lockbox draws, not scored (from..to are the first and last scored day)
                "lockboxDaysWithheld": len(lockedDays),
                "candidates": len(candidates),
                "evaluated": int(evaluated),
                "search": how,
                "objective": objective_kind(dataset_name),
                "confidencePenalty": confidencePenalty,
                "decision": decision,
                "methods": METHODS_SINCE,
            },
        }

    if outcome["params"] is not None:
        existingData.update(selection_keys(outcome["params"], outcome["decision"]))

    if kenoSubsetSizes:
        # Served = gated on keno (26 Oct 2026): written whatever the gate decided, like a market's vote weights - it
        # scored the served selection, the plain vote and the challenger with this slicing, and the keno step re-tunes
        # the weighted vote's keys after this run, so without its own keys the row would be served with those.
        existingData.update(dict(zip(KENO_SLICING_KEYS, (subsetMode, subsetTemperature))))
        record["kenoSlicing"] = {"mode": subsetMode, "temperature": subsetTemperature, "from": slicingFrom}

    if memberResults is not None:
        # A market's vote weights (25 Oct 2026): written whatever the gate decided - it scored the served selection,
        # the plain vote and the challenger under them, so a kept selection is served with them too. The record keeps
        # the scores they were mapped from. Nothing scored: the served row falls back to modelScores, as scored here.
        if memberResults:
            existingData[SUBSET_WEIGHTS_KEY] = voteScores
        else:
            existingData.pop(SUBSET_WEIGHTS_KEY, None)
        record["memberScores"] = {name: round(float(result["value"]), 4) for name, result in memberResults.items()}

    # What the row votes as from now on, under this run's weights (record is the tuningGate entry set above):
    # its effective members, and whether "weighted" is the flat vote because every member weighs 1.0 (25 Oct 2026)
    record.update(vote_shape(list(existingData.get("subsetEnsembleModels") or []),
                             bool(existingData.get("subsetEnsembleWeighted", True)), voteScores, dataset_name))
    if record["weightedEqualsFlat"]:
        print(f"  {studyName}: the weighted vote is the flat one - every member weighs 1.0 "
              f"(unscored, or scored at the minimum)")

    with open(jsonBestParamsFilePath, "w+") as outfile:
        json.dump(existingData, outfile, indent=4)

    if result_file:
        # "Apply this run's best" (12 Nov 2026): the challenger's selection keys - the market weights and keno's
        # slicing are written whatever the decision, so they are in "params" already. None when the gate wrote the
        # challenger itself, or no trial that is not input-blind was scored.
        challengerParams = None
        if outcome.get("trial") is not None and outcome["decision"] != "replaced":
            try:
                challengerParams = selection_keys(study.trials[outcome["trial"]].params, "applied by hand")
            except Exception as e:  # the page's view only
                print(f"  {studyName}: could not build the challenger's parameters ({e})")
        writes = tres.writes_between(servedBefore, existingData, rows=[ROW_NAME])
        tres.safe_write_result(result_file, studyName, status="done", current=None, decision=outcome["decision"],
                               reason=outcome["reason"], summary=outcome["summary"], record=record,
                               challengerParams=challengerParams,
                               progress=tres.trial_progress(study.get_trials(deepcopy=False), known_trials),
                               finishedAt=tres.now_iso(), **writes)


def _stamped(rows, ticket=None):
    """
    A scratch day's rows as a day made under the current methods (2026-12-22): with the stamped vote row
    Predictor.py writes (src/VoteRows.stamp_methods) - never a candidate, EXCLUDED_ROWS - so tune_game scores the day.
    """
    return list(rows) + [{"name": "WeightedEnsemble Model", "predictions": [list(ticket or rows[0]["predictions"][0])],
                          METHODS_KEY: METHODS_SINCE}]


def _self_check():
    """The gate's wiring on hand-made data: python3 -c 'import HyperoptEnsemble; HyperoptEnsemble._self_check()'."""
    candidates = ["A Model", "B Model", "C Model"]
    nothing = {**{include_param(n): False for n in candidates}, "subsetEnsembleWeighted": True}
    served, defaults, note = reference_flags({}, candidates)
    assert served == nothing and "nothing served" in note and defaults == {**{include_param(n): True for n in candidates}, "subsetEnsembleWeighted": True}
    # a served member the pipeline no longer emits: the selection serves nothing live, so it is scored as nothing
    served, _, note = reference_flags({"subsetEnsembleModels": ["A Model", "C Model", "Gone Model"], "subsetEnsembleWeighted": False}, candidates)
    assert served == {**nothing, "subsetEnsembleWeighted": False} and "Gone Model" in note, (served, note)
    assert members_of(served, candidates) == ([], False)
    served, _, note = reference_flags({"subsetEnsembleModels": ["A Model", "C Model"], "subsetEnsembleWeighted": False}, candidates)
    assert note is None and served == {include_param("A Model"): True, include_param("B Model"): False, include_param("C Model"): True, "subsetEnsembleWeighted": False}, served
    assert members_of(served, candidates) == (["A Model", "C Model"], False)
    def evaluate(members, weighted):
        if len(members) < 2:
            return None
        return {"value": 0.1 * len(members) - (0.05 if weighted else 0.0), "mean": 0.1 * len(members), "days": 20, "se": 0.02}
    trial = optuna.trial.FixedTrial(served)
    value = gate_objective(trial, candidates, evaluate)
    assert abs(value - 0.2) < 1e-9 and trial.user_attrs["tuning"]["score_se"] == 0.02 and trial.user_attrs["tuning"]["kind"] == "subset_bound", (value, trial.user_attrs)
    assert gate_objective(optuna.trial.FixedTrial({include_param("A Model"): True, include_param("B Model"): False, include_param("C Model"): False, "subsetEnsembleWeighted": True}), candidates, evaluate) == float("-inf")
    # the gate on a fake study whose one new trial is this run's best: the served selection loses to it
    class FakeTrial:
        def __init__(self, number, value, params):
            self.number, self.value, self.params = number, value, params
            self.user_attrs = {"tuning": subset_tuning(value, value, 20, 0.0)}
            self.state = optuna.trial.TrialState.COMPLETE
    class FakeStudy:
        def __init__(self, trials):
            self._trials = trials
            self.best_value = max(t.value for t in trials)
        def get_trials(self, deepcopy=False):
            return self._trials
    best = {include_param("A Model"): True, include_param("B Model"): True, include_param("C Model"): True, "subsetEnsembleWeighted": False}
    study = FakeStudy([FakeTrial(0, 0.0, served), FakeTrial(1, 0.3, best)])
    outcome = challenge(study, {0}, lambda trial: gate_objective(trial, candidates, evaluate), served, make_defaults(defaults, {}),
                        timeout_seconds=60, label="self-check", margin=0.0, enabled=True, window_days=20, se_margin=0.0)
    assert outcome["decision"] == "replaced" and members_of(outcome["params"], candidates) == (candidates, False), outcome["reason"]
    # the plain vote beats a weak challenger and a weaker served selection: reverted to the defaults
    study = FakeStudy([FakeTrial(0, 0.0, served), FakeTrial(1, 0.21, {**best, "subsetEnsembleWeighted": True})])
    weak = lambda members, weighted: ({"value": 0.25 if (len(members) == 3 and weighted) else 0.1, "mean": 0.2, "days": 20, "se": 0.01} if len(members) >= 2 else None)
    outcome = challenge(study, {0}, lambda trial: gate_objective(trial, candidates, weak), served, make_defaults(defaults, {}),
                        timeout_seconds=60, label="self-check", margin=0.0, enabled=True, window_days=20, se_margin=0.0)
    assert outcome["decision"] == "reverted" and members_of(outcome["params"], candidates) == (candidates, True), outcome["reason"]
    # a dead served selection (a member no longer a candidate) is scored -inf: the run revives the row - here the
    # challenger does not clear the plain vote by the margin, so the plain vote is served
    dead, _, _ = reference_flags({"subsetEnsembleModels": ["A Model", "Gone Model"]}, candidates)
    study = FakeStudy([FakeTrial(0, 0.0, dead), FakeTrial(1, 0.21, {**best, "subsetEnsembleWeighted": True})])
    outcome = challenge(study, {0}, lambda trial: gate_objective(trial, candidates, weak), dead, make_defaults(defaults, {}),
                        timeout_seconds=60, label="self-check", margin=0.0, enabled=True, window_days=20, se_margin=0.0)
    assert outcome["decision"] == "reverted" and members_of(outcome["params"], candidates) == (candidates, True) and outcome["incumbent"] is None or outcome["incumbent"] == float("-inf"), (outcome["reason"], outcome["incumbent"])
    study = FakeStudy([FakeTrial(0, 0.0, dead), FakeTrial(1, 0.3, best)])
    outcome = challenge(study, {0}, lambda trial: gate_objective(trial, candidates, evaluate), dead, make_defaults(defaults, {}),
                        timeout_seconds=60, label="self-check", margin=0.0, enabled=True, window_days=20, se_margin=0.0)
    assert outcome["decision"] == "replaced" and members_of(outcome["params"], candidates) == (candidates, False), outcome["reason"]
    # the revert's margin (27 Oct 2026) on pick3's numbers of 17 Oct: the run's best combination WAS the plain vote
    # (-1.6841, SE 1.3022), the served [LaplaceMonteCarlo, Markov] scored -2.1734. The challenger cannot clear the
    # served pair by its one SE; with GATE_REVERT_MARGIN 0 the plain vote, above the pair, is served back - with the
    # challenger's margin on the revert too (None) the pair stayed, as it did on 17 and 24 Oct
    pair, _, _ = reference_flags({"subsetEnsembleModels": ["A Model", "C Model"], "subsetEnsembleWeighted": True}, candidates)
    plain = FakeTrial(1, -1.6841, defaults)
    plain.user_attrs = {"tuning": subset_tuning(-1.6841, -1.6841, 20, 1.3022)}
    pick3 = {"incumbent": -2.1734, "default": -1.6841}
    for revert_margin, expected in ((GATE_REVERT_MARGIN, "reverted"), (None, "kept")):
        outcome = challenge(FakeStudy([FakeTrial(0, 0.0, pair), plain]), {0}, None, pair, make_defaults(defaults, {}),
                            timeout_seconds=60, label="self-check", margin=GATE_MARGIN, enabled=True, window_days=20,
                            se_margin=GATE_SE_MARGIN, revert_margin=revert_margin, evaluate=lambda params, role: pick3[role])
        assert outcome["decision"] == expected and abs(outcome["record"]["margin"] - 1.3022) < 1e-12, (revert_margin, outcome["reason"])
        assert expected == "kept" or members_of(outcome["params"], candidates) == (candidates, True), outcome["params"]
    # evaluate_subset on hand-made days (25 Oct 2026): a weighted pair one member outweighs (A 2.0 against B 1.0) is
    # infeasible like a one-row subset, its flat twin and the trio (2.0 against 2.5) are scored
    days = [(datetime(2026, 9, 1 + i), [{"name": "A Model", "predictions": [[1, 2, 3]]}, {"name": "B Model", "predictions": [[6, 7, 3]]},
                                        {"name": "C Model", "predictions": [[1, 7, 4]]}], [1, 7, 3]) for i in range(12)]
    scores = {"A Model": 1.0, "B Model": 0.0, "C Model": 0.5}
    score = lambda members, weighted, game="pick3": evaluate_subset(members, weighted, game, days, scores, 0, 3, [], "softmax", 0.5)
    assert score(["A Model", "B Model"], True) is None
    assert score(["A Model", "B Model"], False) is not None and score(candidates, True) is not None
    # the market tie-break: A [1,2,3] against B [6,7,3], flat - slot 1 goes to 6 (nearer the middle), slot 2 to the
    # lower of the equidistant 2 and 7: [6,2,3] is long the first instrument, which closed in the lower half: -1 - fee
    assert abs(score(["A Model", "B Model"], False, "crypto")["mean"] - (-1.1)) < 1e-9, score(["A Model", "B Model"], False, "crypto")
    # the record: a pick3 copy, and a market vote whose weights are all 1.0 (X unscored, B at the minimum)
    assert vote_shape(["A Model", "B Model"], True, scores, "pick3") == {"effectiveMembers": ["A Model"], "weightedEqualsFlat": False}
    assert vote_shape(["X Model", "B Model"], True, scores, "crypto") == {"effectiveMembers": ["X Model", "B Model"], "weightedEqualsFlat": True}
    assert vote_shape(["X Model", "B Model"], False, scores, "crypto")["weightedEqualsFlat"] is False
    # the market rules of 25 Oct 2026 on hand-made crypto days, real bins [7, 2, 8]: XGBoost and LightGBM [7, 2, 8] are
    # long the two up instruments (+0.9 each, all three slots right), Markov [1, 6, 3] long the down one (-1.1), GNN
    # [6, 1, 1] long the first (+0.9)
    tickets = {"XGBoost Model": [7, 2, 8], "LightGBM Model": [7, 2, 8], "Markov Model": [1, 6, 3], "GNN Model": [6, 1, 1]}
    market = [(datetime(2026, 9, 1 + i), [{"name": n, "predictions": [t]} for n, t in tickets.items()], [7, 2, 8]) for i in range(12)]
    results = member_scores(list(tickets), "crypto", market)
    assert {n: round(r["value"], 4) for n, r in results.items()} == {"XGBoost Model": 1.81, "LightGBM Model": 1.81, "Markov Model": -1.1, "GNN Model": 0.9}, results
    weights = subset_weights(results)
    assert weights == {"XGBoost Model": 2.0, "LightGBM Model": 2.0, "Markov Model": 1.0, "GNN Model": 1.6873}, weights
    lookup = helpers._build_model_weight_lookup(weights)
    assert all(lookup(n) == w for n, w in weights.items()), "the served row reads the weights back unchanged"
    marketScore = lambda members, weighted: evaluate_subset(members, weighted, "crypto", market, weights, 0, 3, [], "softmax", 0.5)
    # the twins alone are one voter; flat with Markov they weigh 0.5 + 0.5 against its 1.0 - each slot a tie the
    # middle settles, [7, 6, 3]: +0.9 - 1.1 = -0.2 a day, where counted twice they outvoted it to their own +1.8.
    # Weighted by the members' own scores the pair is one voter of weight 2.0 against Markov's 1.0: +1.8 again.
    assert marketScore(["XGBoost Model", "LightGBM Model"], True) is None and marketScore(["XGBoost Model", "LightGBM Model"], False) is None
    assert abs(marketScore(["XGBoost Model", "LightGBM Model", "Markov Model"], False)["mean"] - (-0.2)) < 1e-9
    assert abs(marketScore(["XGBoost Model", "LightGBM Model", "Markov Model"], True)["mean"] - 1.8) < 1e-9
    # weighted by the members' own scores the vote is not the flat one any more, and GNN (1.69) outweighs Markov (1.0)
    assert vote_shape(["GNN Model", "Markov Model"], True, weights, "crypto") == {"effectiveMembers": ["GNN Model"], "weightedEqualsFlat": False}
    assert vote_shape(["XGBoost Model", "LightGBM Model", "GNN Model"], True, weights, "crypto") == \
        {"effectiveMembers": ["XGBoost Model", "LightGBM Model", "GNN Model"], "weightedEqualsFlat": False}
    assert vote_shape(["XGBoost Model", "LightGBM Model"], True, {}, "crypto")["weightedEqualsFlat"] is True
    _self_check_lockbox()
    _self_check_keno_slicing()
    _self_check_variety_and_result()
    _self_check_history()
    _self_check_objective_and_space()
    _self_check_score_vote()
    _self_check_methods_rule()
    null = _self_check_selection_null()
    print(f"selection null on fair results: replaced on {null['replaced']} of {null['runs']} runs from nothing served, "
          f"{null['replaced_served']} of {null['served_runs']} from a served selection; the rule until 2026-12-22 "
          f"(every subset, one standard error): {null['old_replaced']} of {null['served_runs']}")
    print("HyperoptEnsemble self-check OK: the gate's references, objective and decisions on hand-made data; a dominated "
          "weighted pair is infeasible; market ties go to the middle; weighted = flat is recorded; on a market XGBoost "
          "and LightGBM are one voter and the weights are the members' own scores; the lockbox draws leave the window "
          "before anything is chosen; keno is served with the slicing it was gated with; a stuck vote is input-blind "
          "and never written; the result file goes running -> done with what the decision wrote; a fresh start "
          "archives and removes the study's trials once per stamp and leaves what is served, and a run of the script "
          "starts fresh by itself; keno and pick3 are scored on the capped score; the default space is the plain vote "
          "minus at most one row; a stored day is voted on the rows' stored scores and the yardstick is no candidate; "
          "days of the methods before are never scored and the plain vote is served until they are most of the "
          "window; on fair results the gate replaces in about 5% of the runs or fewer and a planted effect still passes")


def _self_check_variety_and_result():
    """
    The variety rule and the result file (12 Nov 2026), on hand-made data and scratch roots:
    - evaluate_subset: a vote of rows that repeat one ticket every day is input-blind, a vote that follows changing
      rows is not, and a market vote carries no variety fields (tune_game passes no line there);
    - the gate: the run's best combination is input-blind, the next best is not - the challenger is the next best;
    - tune_game with a result file on a lotto root whose rows change their tickets daily: running -> done, the rows,
      record and what the decision wrote (writes_between); on a root whose rows never change: every combination is
      blind, the decision is "kept" and no selection is written.
    """
    import tempfile
    stuck = [(datetime(2026, 9, 1 + i), [{"name": "A Model", "predictions": [[1, 2, 3, 4, 5, 6]]},
                                         {"name": "B Model", "predictions": [[1, 2, 3, 4, 5, 7]]},
                                         {"name": "C Model", "predictions": [[1, 2, 3, 4, 8, 9]]}],
              [1, 2, 3, 10, 11, 12, 40]) for i in range(12)]
    rng = np.random.RandomState(3)
    ticket = lambda: sorted(int(n) for n in rng.choice(np.arange(1, 46), 6, replace=False))
    moving = [(day, [{"name": n, "predictions": [ticket()]} for n in ("A Model", "B Model", "C Model")], drawn)
              for day, _, drawn in stuck]
    score = lambda days, line, game="lotto": evaluate_subset(["A Model", "B Model", "C Model"], False, game, days, {}, 1, 6,
                                                               [], "softmax", 0.5, variety_line=line)
    blind, seeing = score(stuck, 0.95), score(moving, 0.95)
    assert blind["variety"]["input_blind"] is True and blind["variety"]["same_ticket_mean"] == 1.0, blind
    assert seeing["variety"]["input_blind"] is False, seeing
    assert "variety" not in score(stuck, None), "no line, no variety fields"
    tuning = subset_tuning(blind["value"], blind["mean"], blind["days"], blind["se"], blind["variety"])
    assert tuning["input_blind"] is True and tuning["variety_line"] == 0.95 and tuning["kind"] == "subset_bound"

    # the gate: trial 2 (0.5) is blind, trial 1 (0.3) is not -> 1 is the challenger and replaces the nothing served
    candidates = ["A Model", "B Model", "C Model"]
    served, defaults, _ = reference_flags({}, candidates)
    best = {**{include_param(n): True for n in candidates}, "subsetEnsembleWeighted": False}
    pair = {**best, include_param("C Model"): False}

    class FakeTrial:
        def __init__(self, number, value, params, blind):
            self.number, self.value, self.params = number, value, params
            self.user_attrs = {"tuning": {**subset_tuning(value, value, 20, 0.01), "input_blind": blind}}
            self.state = optuna.trial.TrialState.COMPLETE

    class FakeStudy:
        def __init__(self, trials):
            self._trials, self.best_value = trials, max(t.value for t in trials)

        def get_trials(self, deepcopy=False):
            return self._trials
    study = FakeStudy([FakeTrial(0, 0.0, served, False), FakeTrial(1, 0.3, pair, False), FakeTrial(2, 0.5, best, True)])
    outcome = challenge(study, {0}, None, served, make_defaults(defaults, {}), timeout_seconds=60, label="self-check",
                        margin=0.0, enabled=True, window_days=20, se_margin=0.0, revert_margin=0.0,
                        evaluate=lambda params, role: (float("-inf") if role == "incumbent" else 0.1, None),
                        variety=True, variety_rule=tres.variety_rule(0.95, "draws"))
    assert outcome["decision"] == "replaced" and outcome["trial"] == 1 and outcome["record"]["variety"]["blind_trials"] == [2], outcome["reason"]

    def scratch(root, rows_of_day):
        historyDir = os.path.join(root, "data", "database", "lotto")
        os.makedirs(historyDir)
        for day in range(1, 31):
            with open(os.path.join(historyDir, f"2026-1-{day}.json"), "w") as handle:
                json.dump({"currentPrediction": _stamped(rows_of_day(day)), "realResult": ticket() + [40]}, handle)

    import contextlib
    import io
    saved = GATE_SE_MARGIN
    module = globals()
    try:
        module["GATE_SE_MARGIN"] = 0.0   # hand-made days: a margin in standard errors is not what is checked here
        for kind in ("moving", "stuck"):
            with tempfile.TemporaryDirectory() as root:
                if kind == "moving":
                    scratch(root, lambda day: [{"name": n, "predictions": [ticket()]} for n in ("A Model", "B Model", "C Model")])
                else:
                    scratch(root, lambda day: [{"name": "A Model", "predictions": [[1, 2, 3, 4, 5, 6]]},
                                               {"name": "B Model", "predictions": [[1, 2, 3, 4, 5, 7]]},
                                               {"name": "C Model", "predictions": [[1, 2, 3, 4, 8, 9]]}])
                resultPath = os.path.join(root, "results", "run.json")
                with contextlib.redirect_stdout(io.StringIO()):
                    tune_game("lotto", root, 0, DEFAULT_MAX_EVALUATIONS, 8, DEFAULT_CONFIDENCE_PENALTY,
                              f"sqlite:///{os.path.join(root, 'db.sqlite3')}", "self-check", variety_line=0.95,
                              result_file=resultPath, null_copies=NULL_MIN_COPIES)
                with open(resultPath) as handle:
                    entry = json.load(handle)["studies"][study_name("lotto")]
                with open(os.path.join(root, "bestParams_lotto.json")) as handle:
                    written = json.load(handle)
                assert entry["tuner"] == "ensemble" and entry["row"] == ROW_NAME and entry["status"] == "done", entry
                # the default space (2026-12-22): the plain vote minus at most one of the three rows, weighted and flat
                assert entry["wanted"] == 8 and entry["varietyLine"] == 0.95 and entry["current"] is None, entry
                assert entry["record"] == written["tuningGate"][ROW_NAME] and ROW_NAME in entry["rows"], entry
                assert entry["progress"]["done"] >= 1 and entry["finishedAt"], entry["progress"]
                if kind == "moving":
                    assert entry["record"]["variety"]["blind_trials"] == [], entry["record"]["variety"]
                    if entry["decision"] in ("replaced", "reverted"):
                        assert entry["params"]["subsetEnsembleModels"] == written["subsetEnsembleModels"], entry["params"]
                    if entry["decision"] != "replaced" and entry["challengerParams"] is not None:
                        assert entry["challengerParams"]["subsetEnsembleTunedOn"]["decision"] == "applied by hand"
                else:
                    assert entry["decision"] == "kept" and "input-blind" in entry["reason"], entry["reason"]
                    # no usable combination: no null either, and nothing could have been written
                    assert entry["record"]["selectionNull"]["copies"] == 0, entry["record"]["selectionNull"]
                    assert "subsetEnsembleModels" not in written and "subsetEnsembleModels" not in entry["params"], entry["params"]
                    assert entry["challengerParams"] is None
        # a game it cannot tune: "skipped" with the reason
        with tempfile.TemporaryDirectory() as root:
            resultPath = os.path.join(root, "run.json")
            with contextlib.redirect_stdout(io.StringIO()):
                tune_game("lotto", root, 0, DEFAULT_MAX_EVALUATIONS, 8, DEFAULT_CONFIDENCE_PENALTY,
                          f"sqlite:///{os.path.join(root, 'db.sqlite3')}", "self-check", variety_line=0.95,
                          result_file=resultPath)
            with open(resultPath) as handle:
                entry = json.load(handle)["studies"][study_name("lotto")]
            assert entry["status"] == "skipped" and "day JSONs" in entry["reason"], entry
    finally:
        module["GATE_SE_MARGIN"] = saved


def _self_check_lockbox():
    """
    tune_game on a scratch root (26 Oct 2026): 30 lotto day JSONs, the first 18 in the lockbox. A and B call the
    lockbox draws perfectly and nothing after, C and D the reverse - scored on the whole window {A, B} would win
    (6 hits on 18 of 30 days), withheld it is {C, D} on the 12 days left, and the gate record says what was withheld.
    """
    import contextlib
    import io
    import tempfile
    from src.Lockbox import parse

    box = parse({"from": "2026-01-01", "to": "2026-01-18"})
    early, late = [1, 2, 3, 4, 5, 6], [11, 12, 13, 14, 15, 16]
    with tempfile.TemporaryDirectory() as root:
        historyDir = os.path.join(root, "data", "database", "lotto")
        os.makedirs(historyDir)
        for day in range(1, 31):
            rows = [{"name": name, "predictions": [list(ticket)]}
                    for name, ticket in (("A Model", early), ("B Model", early), ("C Model", late), ("D Model", late))]
            drawn = (early if day <= 18 else late) + [40]
            with open(os.path.join(historyDir, f"2026-1-{day}.json"), "w") as handle:
                json.dump({"currentPrediction": _stamped(rows), "realResult": drawn}, handle)
        # every scored day here is the same 6 hits, a series without spread (score_se 0): under the gate's margin in
        # standard errors such a challenger cannot have its margin measured and is never written (TuningGate fails
        # closed, 27 Oct 2026) - the first run below shows it; the lockbox wiring is checked with se_margin 0 after it
        module = globals()
        saved = module["GATE_SE_MARGIN"]
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                tune_game("lotto", root, 0, DEFAULT_MAX_EVALUATIONS, 4, DEFAULT_CONFIDENCE_PENALTY,
                          f"sqlite:///{os.path.join(root, 'db.sqlite3')}", "self-check", lockbox=box,
                          null_copies=NULL_MIN_COPIES)
            with open(os.path.join(root, "bestParams_lotto.json")) as handle:
                closed = json.load(handle)
            os.remove(os.path.join(root, "bestParams_lotto.json"))
            os.remove(os.path.join(root, "db.sqlite3"))
            module["GATE_SE_MARGIN"] = 0.0
            with contextlib.redirect_stdout(io.StringIO()):
                tune_game("lotto", root, 0, DEFAULT_MAX_EVALUATIONS, 4, DEFAULT_CONFIDENCE_PENALTY,
                          f"sqlite:///{os.path.join(root, 'db.sqlite3')}", "self-check", lockbox=box,
                          null_copies=NULL_MIN_COPIES)
        finally:
            module["GATE_SE_MARGIN"] = saved
        with open(os.path.join(root, "bestParams_lotto.json")) as handle:
            written = json.load(handle)
    gated = closed["tuningGate"][ROW_NAME]
    # never written; since 30 Oct 2026 the untuned default (the plain vote) still reverts an incumbent it beats
    # (here nothing was served, so the plain vote - every candidate - is written)
    assert gated["decision"] == "reverted" and "has no standard error and is not written" in gated["reason"] \
        and gated["challenger_tuning"]["score_se"] == 0.0 \
        and set(closed.get("subsetEnsembleModels") or []) == {"A Model", "B Model", "C Model", "D Model"}, (gated, closed.get("subsetEnsembleModels"))
    record = written["tuningGate"][ROW_NAME]
    assert record["window_days"] == 30 and record["lockbox_days_withheld"] == 18, record
    assert record["challenger"] == 6.0 and record["challenger_tuning"]["days"] == 12, record
    assert set(record["candidates"]) == {"A Model", "B Model", "C Model", "D Model"}, record["candidates"]
    if written.get("subsetEnsembleTunedOn"):
        tuned = written["subsetEnsembleTunedOn"]
        assert tuned["from"] == "2026-01-19" and tuned["lockboxDaysWithheld"] == 18 and tuned["days"] == 12, tuned
    assert set(written.get("subsetEnsembleModels") or []) >= {"C Model", "D Model"}, written.get("subsetEnsembleModels")
    assert not any(key in written for key in KENO_SLICING_KEYS) and "kenoSlicing" not in record, "keno slicing outside keno"


def _self_check_keno_slicing():
    """
    Served = gated on keno (26 Oct 2026): keno_slicing on hand-made bestParams, then tune_game three times on a scratch
    keno root (30 days of three random 20-number rows): the first run writes the weighted vote's slicing it scored with
    as the row's own keys; after the keno step has moved the weighted vote's, the next run follows it rather than its
    own pin; keys set by hand are what the row is scored, and then served, with.
    """
    import contextlib
    import io
    import tempfile

    weighted = {"weightedEnsembleSubsetMode": "top", "weightedEnsembleSubsetTemperature": 0.3}
    moved = {"weightedEnsembleSubsetMode": "softmax", "weightedEnsembleSubsetTemperature": 1.2}
    pin = lambda source: {"subsetEnsembleSubsetMode": "top", "subsetEnsembleSubsetTemperature": 0.3,
                          "tuningGate": {ROW_NAME: {"kenoSlicing": {"mode": "top", "temperature": 0.3, "from": source}}}}
    assert keno_slicing({}) == ("softmax", 0.5, "weighted vote") and keno_slicing(weighted) == ("top", 0.3, "weighted vote")
    assert keno_slicing({**weighted, "subsetEnsembleSubsetTemperature": 0.9}) == ("top", 0.9, "own"), "Predictor's per-key fallback"
    assert keno_slicing({**pin("weighted vote"), **moved}) == ("softmax", 1.2, "weighted vote"), "the tuner's own pin is read past"
    assert keno_slicing({**pin("weighted vote"), **moved, "subsetEnsembleSubsetTemperature": 0.9}) == ("top", 0.9, "own"), "a pin changed by hand"
    assert keno_slicing({**pin("own"), **moved}) == ("top", 0.3, "own"), "keys set by hand stay"

    rng = np.random.RandomState(7)
    draw = lambda: sorted(int(n) for n in rng.choice(np.arange(1, 71), 20, replace=False))
    with tempfile.TemporaryDirectory() as root:
        historyDir = os.path.join(root, "data", "database", "keno")
        os.makedirs(historyDir)
        for day in range(1, 31):
            rows = [{"name": name, "predictions": [draw()]} for name in ("A Model", "B Model", "C Model")]
            with open(os.path.join(historyDir, f"2026-1-{day}.json"), "w") as handle:
                json.dump({"currentPrediction": _stamped(rows), "realResult": draw()}, handle)
        paramsPath = os.path.join(root, "bestParams_keno.json")

        def run(**params):
            served = {}
            if os.path.exists(paramsPath):
                with open(paramsPath) as handle:
                    served = json.load(handle)
            served.update(params)
            with open(paramsPath, "w") as handle:
                json.dump(served, handle)
            with contextlib.redirect_stdout(io.StringIO()):
                tune_game("keno", root, 0, DEFAULT_MAX_EVALUATIONS, 4, DEFAULT_CONFIDENCE_PENALTY,
                          f"sqlite:///{os.path.join(root, 'db.sqlite3')}", "self-check", null_copies=NULL_MIN_COPIES)
            with open(paramsPath) as handle:
                written = json.load(handle)
            return [written.get(key) for key in KENO_SLICING_KEYS], written["tuningGate"][ROW_NAME]["kenoSlicing"]

        served, record = run(use_5=True, use_6=True, **weighted)
        assert served == ["top", 0.3] and record == {"mode": "top", "temperature": 0.3, "from": "weighted vote"}, (served, record)
        served, record = run(**moved)   # the keno step re-tuned the weighted vote after the first run
        assert served == ["softmax", 1.2] and record["from"] == "weighted vote", (served, record)
        served, record = run(subsetEnsembleSubsetTemperature=0.9)   # set by hand
        assert served == ["softmax", 0.9] and record == {"mode": "softmax", "temperature": 0.9, "from": "own"}, (served, record)


def _self_check_history():
    """
    History: continue or start fresh (2026-12-22, src/StudyArchive.py), through tune_game on a scratch lotto root:
    a rerun adds its ranking to the study's trials; a run asked to start fresh has them archived and removed first -
    once per stamp, the same stamp again continues; the Hyperopts page's mark (config/hyperoptFresh.json), which the
    weekly chain reads without an argument, does the same; what is served and the gate's record stay.
    """
    import contextlib
    import io
    import tempfile
    global HISTORY

    rng = np.random.RandomState(11)
    draw = lambda: sorted(int(n) for n in rng.choice(np.arange(1, 46), 6, replace=False))
    was = HISTORY
    with tempfile.TemporaryDirectory() as root:
        historyDir = os.path.join(root, "data", "database", "lotto")
        os.makedirs(historyDir)
        for day in range(1, 31):
            rows = [{"name": name, "predictions": [draw()]} for name in ("A Model", "B Model", "C Model")]
            with open(os.path.join(historyDir, f"2026-1-{day}.json"), "w") as handle:
                json.dump({"currentPrediction": _stamped(rows), "realResult": draw() + [7]}, handle)
        storage = f"sqlite:///{os.path.join(root, 'db.sqlite3')}"
        resultPath = os.path.join(root, "result.json")
        archiveDir = os.path.join(root, sarchive.ARCHIVE_DIR)
        archives = lambda: sorted(n for n in os.listdir(archiveDir) if n.endswith(".json.gz")) if os.path.isdir(archiveDir) else []
        trials = lambda: dict(sarchive.list_studies(storage)).get(study_name("lotto"))

        def run():
            with contextlib.redirect_stdout(io.StringIO()):
                tune_game("lotto", root, 0, DEFAULT_MAX_EVALUATIONS, 4, DEFAULT_CONFIDENCE_PENALTY, storage, "self-check",
                          result_file=resultPath, null_copies=NULL_MIN_COPIES)
            with open(resultPath) as handle:
                return json.load(handle)["studies"][study_name("lotto")]

        try:
            HISTORY = None
            run()
            first = trials()
            assert first and first > 0, first
            entry = run()
            assert trials() == 2 * first and not archives() and "history" not in entry, "continue: the study keeps its trials"
            with open(os.path.join(root, "bestParams_lotto.json")) as handle:
                servedBefore = handle.read()

            HISTORY = {"": "20261222T101500Z"}
            entry = run()
            assert trials() == first and len(archives()) == 1, (trials(), archives())
            assert entry["history"]["from"] == "20261222T101500Z" and entry["history"]["archivedTrials"] == 2 * first \
                and entry["history"]["archive"] == archives()[0], entry["history"]
            assert sarchive.read_archive(os.path.join(archiveDir, archives()[0]))["trialCount"] == 2 * first
            entry = run()
            assert trials() == 2 * first and len(archives()) == 1, "the same stamp again continues the fresh study"
            with open(os.path.join(root, "bestParams_lotto.json")) as handle:
                served = json.load(handle)
            assert ROW_NAME in served["tuningGate"] and json.loads(servedBefore).keys() == served.keys(), "what is served stays"

            # no argument, the page's mark of the game: the weekly chain's path
            HISTORY = None
            os.makedirs(os.path.join(root, "config"))
            with open(os.path.join(root, sarchive.MARKS_FILE), "w") as handle:
                json.dump({sarchive.mark_key("ensemble", "", "lotto"): {"at": "20261223T000000Z", "by": "self-check"},
                           sarchive.mark_key("ensemble", "", "keno"): {"at": "20261231T000000Z"}}, handle)
            run()
            assert trials() == first and len(archives()) == 2, (trials(), archives())
            run()
            assert trials() == 2 * first and len(archives()) == 2, "the mark is honoured once"
        finally:
            HISTORY = was
    # a run of the script starts fresh without being asked (2026-12-22): its own stamp, unless --fresh or
    # --history-from named one
    stamped = run_history(argparse.Namespace(fresh=False, history_from=""), log=None)
    assert set(stamped) == {""} and sarchive.STAMP.match(stamped[""]), stamped
    assert run_history(argparse.Namespace(fresh=False, history_from="20261222T101500Z"), log=None) == {"": "20261222T101500Z"}
    assert DEFAULT_RECORD_TRIALS == 20 and FIXED_PARAMS == {}


def _self_check_objective_and_space():
    """
    The capped score on keno and pick3, and the default search space (2026-12-22):
    - score_votes on keno: one 6/6 (raw +199) among losing days. The value is TuningScore's capped score of the same
      bets - the jackpot counts as one good bet (LUCKY_STRIKE_CAP), the raw profit per bet travels as a diagnostic;
      until that day the value was the bound of the raw profit per bet, which that one day decided.
    - pick3: the value is the slot-hit bound plus the capped profit as a tie-breaker, the standard error the slot hits'.
    - search_subsets(space="drop-one"): the plain vote and the plain vote minus one row, weighted and flat, nothing
      else; space "all" still enumerates every subset.
    """
    assert objective_kind("keno") == "capped_profit" and objective_kind("pick3") == "positional" \
        and objective_kind("jokerplus") == "positional" and objective_kind("lotto") == "hits" \
        and objective_kind("cryptoweek") == "market"
    drawn = list(range(1, 21))
    lucky, losing = [1, 2, 3, 4, 5, 6], [21, 22, 23, 24, 25, 26]
    votes = [(day, [list(range(1, 21)), lucky if day == 0 else losing], 20) for day in range(12)]
    result = score_votes(votes, [drawn] * 12, "keno", 12)
    bets = [[(float(helpers.keno_ticket_profit(v[1][1], drawn)), 6)] for v in votes]
    expected = tscore.score_bets_by_day(bets, payout=True, penalty=DEFAULT_CONFIDENCE_PENALTY)
    assert result["objective"] == "capped_profit" and abs(result["value"] - expected["score"]) < 1e-12, (result, expected)
    assert result["lucky_strikes"] == 1 and abs(result["profit_per_bet"] - (199.0 - 11.0) / 12) < 1e-9, result   # the raw mean: one payout's
    fair = tscore.fair_capped_ev(6)
    assert abs(result["mean"] - ((tscore.LUCKY_STRIKE_CAP - fair) + 11 * (-1.0 - fair)) / 12) < 1e-9, result
    assert result["mean"] < 2.0 < result["profit_per_bet"], "the jackpot is one good bet, not the window"
    # pick3: three days of 3, 1 and 0 right slots, repeated
    tickets = [[1, 2, 3], [1, 9, 9], [9, 9, 9]] * 4
    result = score_votes([(i, [t], 3) for i, t in enumerate(tickets)], [[1, 2, 3]] * 12, "pick3", 12)
    hits = [3.0, 1.0, 0.0] * 4
    assert result["objective"] == "positional" and abs(result["mean"] - np.mean(hits)) < 1e-12, result
    assert abs(result["se"] - np.std(hits, ddof=1) / np.sqrt(12)) < 1e-12, result
    assert abs(result["value"] - (np.mean(hits) - result["se"])) < 0.05, "the profit is a tie-breaker only"
    assert score_votes(None, [], "pick3", 12) is None and score_votes([], [], "lotto", 12) is None
    # the default space
    candidates = ["A Model", "B Model", "C Model", "D Model", "E Model"]
    seen = []

    def evaluate(members, weighted):
        seen.append((tuple(members), weighted))
        return {"value": 0.1 * len(members) + (0.01 if weighted else 0.0), "mean": 0.0, "days": 20, "se": 0.1} if len(members) >= 2 else None
    ranking, evaluated, infeasible, how = search_subsets(candidates, evaluate, DEFAULT_MAX_EVALUATIONS, "drop-one")
    assert evaluated == 12 == space_size(5, DEFAULT_MAX_EVALUATIONS, "drop-one") and infeasible == 0 and "at most one row" in how
    assert all(len(members) >= 4 for members, _ in seen) and seen[0] == (tuple(candidates), True), seen
    assert ranking[0][1] == candidates and ranking[0][2] is True
    del seen[:]
    _, evaluated, infeasible, how = search_subsets(candidates, evaluate, DEFAULT_MAX_EVALUATIONS, "all")
    assert evaluated == 64 == space_size(5, DEFAULT_MAX_EVALUATIONS, "all") and infeasible == 12 and how == "exhaustive"
    assert DEFAULT_SEARCH_SPACE == "drop-one" and space_size(20, DEFAULT_MAX_EVALUATIONS) == 42


def _self_check_score_vote():
    """
    The tuner votes a stored day as it was served (2026-12-22): on the rows' own scores, read from the day file's
    "Sampled" twins. Three keno rows whose tickets are all 1..20 while their stored scores rank 51..70 first: the vote
    by ticket membership - the recipe until that day - plays 1..20, the vote on scores 51..70, and its 5-number
    sub-selection is taken from the same vote. A day without stored scores is voted by membership, as it was
    served. The OrderStatistics Baseline is no candidate.
    """
    names = ("A Model", "B Model", "C Model")
    scores = {str(n): float(n) for n in range(1, 71)}
    rows = [{"name": name, "predictions": [list(range(1, 21))]} for name in names]
    twins = [{"name": f"{name} \u00b7 Sampled", "variant": "Sampled", "parent": name, "predictions": [list(range(1, 21))],
              "scores": scores} for name in names]
    drawn = list(range(51, 71))
    old = [(datetime(2026, 9, 1 + i), rows, drawn) for i in range(12)]
    new = [(datetime(2026, 9, 1 + i), rows + twins, drawn) for i in range(12)]
    args = ("keno", None, {}, 0, 20, [5], "top", 0.5)
    votes = subset_votes(list(names), False, args[0], new, *args[2:])
    assert votes[0][1][0] == list(range(51, 71)) and votes[0][1][1] == [66, 67, 68, 69, 70], votes[0][1]
    assert subset_votes(list(names), False, args[0], old, *args[2:])[0][1][0] == list(range(1, 21)), "no scores: membership"
    best = evaluate_subset(list(names), False, "keno", new, {}, 0, 20, [5], "top", 0.5)
    none = evaluate_subset(list(names), False, "keno", old, {}, 0, 20, [5], "top", 0.5)
    assert best["value"] > none["value"] and best["lucky_strikes"] == 12 and none["lucky_strikes"] == 0, (best, none)
    baseline = [{"name": "OrderStatistics Baseline", "predictions": [list(range(1, 21))]}]
    candidates, _ = candidate_rows([(day, dayRows + baseline, result) for day, dayRows, result in new])
    assert candidates == list(names) and "OrderStatistics Baseline" in EXCLUDED_ROWS, candidates

    # members that did not run (2026-12-23, src/VoteRows.present_members): of eight rows one fails on every third day,
    # another one each time - the plain vote votes on all 24 days, on those with the seven that ran, and so does the
    # vote minus one row; until then it had 16 days, and a group of four picked rows still has only its whole days
    eight = [f"{letter} Model" for letter in "ABCDEFGH"]
    rng = np.random.RandomState(11)
    lotto = lambda: [int(n) for n in rng.choice(np.arange(1, 46), 6, replace=False)]
    whole = [(datetime(2026, 9, 1 + i), [{"name": n, "predictions": [lotto()]} for n in eight], lotto() + [7]) for i in range(24)]
    failed = {i: eight[(i // 3) % 8] for i in range(0, 24, 3)}
    short = [(day, [row for row in dayRows if row["name"] != failed.get(i)], result) for i, (day, dayRows, result) in enumerate(whole)]
    vote = lambda members, days: {i: predictions for i, predictions, _ in
                                  subset_votes(members, False, "lotto", days, {}, 0, 6, [], "softmax", 0.5)}
    plain = vote(eight, short)
    assert sorted(plain) == list(range(24)) and sorted(vote(eight[1:], short)) == list(range(24)), sorted(plain)
    for i in range(24):
        ran = [name for name in eight if name != failed.get(i)]
        assert plain[i] == vote(ran, whole)[i], f"day {i}: the vote of the rows that ran"
    assert sorted(vote(eight[:4], short)) == [i for i in range(24) if failed.get(i) not in eight[:4]]
    assert evaluate_subset(eight, True, "lotto", short, {}, 0, 6, [], "softmax", 0.5)["days"] == 24


def _self_check_methods_rule():
    """
    The methods rule (2026-12-22), through tune_game on scratch lotto roots of 30 days with a served pair:
    - no day carries the stamp of the current methods: nothing is searched (no study), the plain vote of the three
      candidates is written ("reverted"), and the record says how many days were made under the methods; a second
      run finds it served ("kept");
    - 20 of the 30 days stamped (under 80%): the same;
    - 26 of 30 stamped: the search runs, on the 26 stamped days only, and the record carries the null.
    """
    import contextlib
    import io
    import tempfile

    rng = np.random.RandomState(5)
    draw = lambda: sorted(int(n) for n in rng.choice(np.arange(1, 46), 6, replace=False))

    def run(stamped_from):
        with tempfile.TemporaryDirectory() as root:
            historyDir = os.path.join(root, "data", "database", "lotto")
            os.makedirs(historyDir)
            for day in range(1, 31):
                rows = [{"name": name, "predictions": [draw()]} for name in ("A Model", "B Model", "C Model")]
                with open(os.path.join(historyDir, f"2026-1-{day}.json"), "w") as handle:
                    json.dump({"currentPrediction": _stamped(rows) if day >= stamped_from else rows,
                               "realResult": draw() + [7]}, handle)
            with open(os.path.join(root, "bestParams_lotto.json"), "w") as handle:
                json.dump({"subsetEnsembleModels": ["A Model", "B Model"], "subsetEnsembleWeighted": False}, handle)
            written = []
            for _ in range(2):
                with contextlib.redirect_stdout(io.StringIO()):
                    tune_game("lotto", root, 0, DEFAULT_MAX_EVALUATIONS, 4, DEFAULT_CONFIDENCE_PENALTY,
                              f"sqlite:///{os.path.join(root, 'db.sqlite3')}", "self-check", null_copies=NULL_MIN_COPIES)
                with open(os.path.join(root, "bestParams_lotto.json")) as handle:
                    written.append(json.load(handle))
            return written, os.path.exists(os.path.join(root, "db.sqlite3"))

    for stamped_from, days in ((31, 0), (11, 20)):
        (first, second), study = run(stamped_from)
        record = first["tuningGate"][ROW_NAME]
        assert not study, "nothing searched, no study"
        assert record["decision"] == "reverted" and record["methods"] == {"since": METHODS_SINCE, "days": days, "of": 30,
                                                                          "needed": METHODS_MIN_COVERAGE}, record
        assert "selectionNull" not in record and "plain vote" in record["reason"], record["reason"]
        assert first["subsetEnsembleModels"] == ["A Model", "B Model", "C Model"] and first["subsetEnsembleWeighted"] is True
        assert first["subsetEnsembleObjective"] is None and first["subsetEnsembleTunedOn"]["search"] == "none"
        assert second["tuningGate"][ROW_NAME]["decision"] == "kept" and second["subsetEnsembleModels"] == first["subsetEnsembleModels"]
    (first, _), study = run(5)
    record = first["tuningGate"][ROW_NAME]
    assert study and record["methods"]["days"] == 26 and record["selectionNull"]["copies"] == NULL_MIN_COPIES, record
    assert record["challenger_tuning"]["days"] <= 26 and record["decision"] in ("replaced", "reverted", "kept")
    assert record["selectionNull"]["search"] == "plain vote minus at most one row" and record["selectionNull"]["combinations"] == 8


def _self_check_selection_null():
    """
    The gate is selection-aware (2026-12-22, second audit). On stored tickets that hold nothing - seven rows of
    random lotto tickets over 70 days - with fair results:
    - the rule until that day (the best of every subset written when it clears the plain vote by one of its own
      standard errors) replaces in most of the runs;
    - the gate as tune_game runs it now (the default space, the null's 95th percentile as the margin, through
      TuningGate.challenge) replaces in about 5% of the runs or fewer - from nothing served and from a served
      selection alike.
    And it still passes a real effect: with a row that spoils the vote on every day, the plain vote without it is
    written.
    """
    rng = np.random.RandomState(2026)
    ticket = lambda: sorted(int(n) for n in rng.choice(np.arange(1, 46), 6, replace=False))
    candidates = [f"{letter} Model" for letter in "ABCDEFG"]
    days = [(datetime(2026, 1, 1) + (datetime(2026, 1, 2) - datetime(2026, 1, 1)) * i,
             [{"name": name, "predictions": [ticket()]} for name in candidates], ticket() + [7]) for i in range(70)]

    class FakeTrial:
        def __init__(self, number, item, scored):
            self.number, self.value = number, item[0]
            self.params = {**{include_param(n): (n in item[1]) for n in candidates}, "subsetEnsembleWeighted": bool(item[2])}
            self.user_attrs = {"tuning": subset_tuning(item[0], item[3], item[4], item[5],
                                                       extra=scored.get((tuple(item[1]), bool(item[2]))))}
            self.state = optuna.trial.TrialState.COMPLETE

    class FakeStudy:
        def __init__(self, trials):
            self._trials, self.best_value = trials, max(t.value for t in trials)

        def get_trials(self, deepcopy=False):
            return self._trials

    def decide(windowDays, served_members, copies=40):
        """The decision of one run on `windowDays`, as _tune_game takes it: (decision, null, written members, ranking, record)."""
        cache, scored = {}, {}
        names = day_names_of(windowDays)

        def evaluator(results, copyDays=None, real=False):
            def evaluate(members, weighted):
                key = (tuple(members), bool(weighted))
                if key not in cache:
                    cache[key] = subset_votes(members, weighted, "lotto", windowDays, {}, 0, 6, [], "softmax", 0.5,
                                              ranks_by_day=[{}] * len(windowDays))
                result = score_votes(cache[key], results, "lotto", len(windowDays), day_names=names if real else None)
                if real and result:
                    scored[key] = result
                return result
            return evaluate
        evaluate = evaluator([result for _, _, result in windowDays], real=True)
        search = lambda ev: search_subsets(candidates, ev, DEFAULT_MAX_EVALUATIONS, DEFAULT_SEARCH_SPACE)
        ranking = search(evaluate)[0]
        null = selection_null(candidates, "lotto", windowDays, evaluator, search, copies=copies)
        ranking = without_twins(ranking, {}, "lotto")
        existing = {"subsetEnsembleModels": served_members, "subsetEnsembleWeighted": True} if served_members else {}
        served, defaults, _ = reference_flags(existing, candidates)
        study = FakeStudy([FakeTrial(i + 1, item, scored) for i, item in enumerate(ranking[:DEFAULT_RECORD_TRIALS])])
        objective = lambda trial: gate_objective(trial, candidates, evaluate)

        def reference(params, role):
            trial = optuna.trial.FixedTrial(dict(params))
            return objective(trial), trial.user_attrs.get("tuning")
        outcome = challenge(study, set(), objective, served, make_defaults(defaults, existing), timeout_seconds=60,
                            label="self-check", margin=max(GATE_MARGIN, null["gain"]), enabled=True,
                            window_days=len(windowDays), se_margin=GATE_SE_MARGIN, revert_margin=GATE_REVERT_MARGIN,
                            evaluate=reference, row=ROW_NAME,
                            n_trials=distinct_votes([(item[1], item[2]) for item in ranking], {}, "lotto"))
        written = members_of(outcome["params"], candidates)[0] if outcome["params"] else None
        return outcome["decision"], null, written, ranking, outcome["record"]

    # the old rule on the same fair copies: every subset, one standard error of the best one's own score
    def old_rule(windowDays):
        cache = {}

        def evaluate(members, weighted):
            votes = subset_votes(members, weighted, "lotto", windowDays, {}, 0, 6, [], "softmax", 0.5,
                                 ranks_by_day=[{}] * len(windowDays))
            return score_votes(votes, [result for _, _, result in windowDays], "lotto", len(windowDays))
        ranking = search_subsets(candidates, evaluate, DEFAULT_MAX_EVALUATIONS, "all")[0]
        plain = next(item for item in ranking if len(item[1]) == len(candidates) and item[2])
        return ranking[0][0] > plain[0] + GATE_SE_MARGIN * ranking[0][5]

    copies = np.random.default_rng(7)
    runs, served_runs, replaced, replaced_served, old_replaced = 60, 24, 0, 0, 0
    for run in range(runs):
        fair = fair_results("lotto", days, copies)
        window = [(date, rows, result) for (date, rows, _), result in zip(days, fair)]
        decision, null, _, ranking, record = decide(window, None)
        replaced += decision == "replaced"
        if run == 0:
            # the gate pairs the challenger with the plain vote day by day (the series travel on the trial and on the
            # reference), counts every scored combination, and leaves the series out of its record
            # 16 combinations, 8 votes: without an out-of-sample score every weighted vote is its flat twin's, and
            # the flat twins leave the ranking; with a score on A and B only the pair without both keeps a twin
            assert len(ranking) == 8 and all(item[2] for item in ranking), ranking
            assert distinct_votes([(item[1], item[2]) for item in ranking], {}, "lotto") == 8
            both = [(tuple(m), w) for m in ([candidates] + [candidates[:i] + candidates[i + 1:] for i in range(7)]) for w in (True, False)]
            assert distinct_votes(both, {}, "lotto") == 8 and distinct_votes(both, {"A Model": 1.0, "B Model": 0.0}, "lotto") == 15
            assert record["n_trials"] == 8 and record["margins"]["default"]["basis"] == "paired", record
            assert record["margins"]["default"]["days"] == 70 and record["margin"] >= null["gain"], record["margins"]
            assert "day_values" not in (record["challenger_tuning"] or {}) and record["label"] == "self-check"
        assert null["copies"] == 40 and null["gain"] >= null["gainMean"] >= 0.0, null
        if run < served_runs:
            # a served selection of the space: the plain vote without one row
            replaced_served += decide(window, candidates[1:])[0] == "replaced"
            old_replaced += bool(old_rule(window))
    # about 5%: 60 runs at a true 5% give 8 or fewer in 99.6% of the cases, 24 runs 4 or fewer in 99.4% (the 95th
    # percentile of 40 copies is itself an estimate, hence "about"). The counts here are lower than that - 1 of 100 and
    # 0 of 40 when measured on 2026-12-23 - because the challenger also has to clear the gate's own selection term on
    # the paired difference (src/TuningGate.py). On production's real windows with fair results, through tune_game
    # (200 copies): see docs/changelog.md, 2026-12-23.
    assert replaced <= 8, f"replaced on {replaced} of {runs} fair copies"
    assert replaced_served <= 4, f"replaced a served selection on {replaced_served} of {served_runs} fair copies"
    assert old_replaced >= served_runs // 2, f"the rule until 2026-12-22 replaced on only {old_replaced} of {served_runs} fair copies"

    # a real effect passes: G's ticket is listed first and, with every row's ticket apart from the others', decides
    # the plain vote's ties; A..F hold three of the drawn numbers each day, G none
    planted = []
    for date, _, _ in days:
        drawn = ticket()
        others = [n for n in range(1, 46) if n not in drawn]
        rows = [{"name": "G Model", "predictions": [sorted(int(n) for n in rng.choice(others, 6, replace=False))]}]
        for name in candidates[:-1]:
            rows.append({"name": name, "predictions": [sorted([int(n) for n in rng.choice(drawn, 3, replace=False)]
                                                             + [int(n) for n in rng.choice(others, 3, replace=False)])]})
        planted.append((date, rows, drawn + [7]))
    decision, null, written, ranking, _ = decide(planted, None)
    plain = next(item for item in ranking if len(item[1]) == len(candidates) and item[2])
    assert decision == "replaced" and written is not None and "G Model" not in written, (decision, written, null)
    assert ranking[0][0] - plain[0] > null["gain"] > 0, (ranking[0][0], plain[0], null)
    # fair_results: a lottery copy is drawn under the game's rules (not the window's own results dealt again), a
    # market copy keeps or mirrors each day whole
    fair = fair_results("lotto", days, np.random.default_rng(1))
    assert all(len(f) == 7 and len(set(f[:6])) == 6 and all(1 <= n <= 45 for n in f) for f in fair)
    assert sorted(map(tuple, fair)) != sorted(tuple(r) for _, _, r in days)
    market = [(d, [], [8, 6, 2, 7, 2]) for d, _, _ in days]
    mirrored = fair_results("crypto", market, np.random.default_rng(1))
    assert set(map(tuple, mirrored)) == {(8, 6, 2, 7, 2), (1, 3, 7, 2, 7)}, set(map(tuple, mirrored))
    assert all(len(f) == 3 and all(0 <= n <= 9 for n in f) for f in fair_results("pick3", [(d, [], [1, 2, 3]) for d, _, _ in days], np.random.default_rng(1)))
    return {"runs": runs, "replaced": replaced, "served_runs": served_runs, "replaced_served": replaced_served, "old_replaced": old_replaced}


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
            description='Selects the rows the SubsetEnsemble Model votes over, per game',
            epilog='Check it out'
        )

        parser.add_argument('-d', '--days', type=int, default=120,
                            help='Most recent scoreable day JSONs to select on (0 = all). Rows present on fewer '
                                 'than 80%% of them are not candidates, so a shorter window lets younger rows '
                                 '(boosting, meta-learner, quantum) take part; a longer one gives more draws.')
        parser.add_argument('-t', '--trials', '--max-evaluations', dest='max_evaluations', type=int,
                            default=DEFAULT_MAX_EVALUATIONS,
                            help='Evaluation budget per game (subset x weighted/flat combinations). The default '
                                 'space (--search drop-one) has 2 x (rows + 1) of them. With --search all every '
                                 'combination is enumerated when 2^rows x 2 fits the budget (12 rows at the '
                                 'default), otherwise a deterministic local search runs within it. One '
                                 'evaluation takes 2-20 ms.')
        parser.add_argument('--search', choices=SEARCH_SPACES, default=DEFAULT_SEARCH_SPACE,
                            help='The search space: drop-one (default since 2026-12-22) = the plain vote minus at '
                                 'most one row, weighted or flat; all = every subset (the search until then). The '
                                 "gate's null repeats whichever is used.")
        parser.add_argument('--null-copies', type=int, default=NULL_COPIES,
                            help="Fair copies of the window the gate's null repeats the search on (at least "
                                 f"{NULL_MIN_COPIES}); the challenger must gain more over the plain vote than the "
                                 f"{NULL_PERCENTILE:g}th percentile of the best combination's gain on them.")
        parser.add_argument('--record', type=int, default=DEFAULT_RECORD_TRIALS,
                            help='How many of the best evaluated combinations are written into the Optuna '
                                 'study as trials (the dashboard ranking).')
        parser.add_argument(
            '--confidence-penalty', type=float, default=DEFAULT_CONFIDENCE_PENALTY,
            help='Subset value = mean - penalty * std / sqrt(days) of the per-day score, so a subset scored '
                 'on fewer days of the window does not outrank one scored on more. 0 = plain mean.')
        parser.add_argument('-s', '--save', type=helpers.str2bool, default=True)
        parser.add_argument(
            '--gate-margin', type=float, default=0.0,
            help="How much this run's best combination must beat the served selection and the plain vote by, "
                 "re-scored on this run's days, before it is written (src/TuningGate.py)")
        parser.add_argument(
            '--gate-se-margin', type=float, default=GATE_SE_MARGIN,
            help="The margin in standard errors of the challenger's own score; the larger of this and --gate-margin applies")
        parser.add_argument(
            '--gate-revert-margin', type=float, default=GATE_REVERT_MARGIN,
            help='How much the plain vote must score above the served selection to be served back when the challenger '
                 'is not written. 0 (default, since 27 Oct 2026) = any amount: the plain vote is not picked from the '
                 'evaluated combinations.')
        parser.add_argument('--no-gate', action='store_true', help="Write this run's best combination without the comparison")
        parser.add_argument(
            '--result-file', type=str, default=None,
            help="Also write each game's progress and the gate's verdict - with what it would write - to this JSON file "
                 "(src/TuningResult). The Hyperopts page runs the tuner this way with -s false (12 Nov 2026).")
        parser.add_argument(
            '--variety-line', type=float, default=None,
            help="The variety rule's line (12 Nov 2026): a combination whose vote gives the same ticket on this "
                 "share of its scored days or more is input-blind - neither written nor served back (lottery games "
                 "only). 0.5-1.0 (or 50-100); default the setting in config/tuning.json, else 0.95.")
        parser.add_argument(
            '-g', '--games',
            type=str,
            default=",".join(GAMES),
            help='Comma-separated list of games, e.g. "keno,lotto"'
        )
        sarchive.add_arguments(parser)   # --fresh / --history-from (2026-12-22)

        args = parser.parse_args()

        print_intro()
        HISTORY = run_history(args)   # fresh every run (2026-12-22)

        evaluationDayCount = int(args.days)
        maxEvaluations = max(4, int(args.max_evaluations))
        recordLimit = max(1, int(args.record))
        pushToGit = bool(args.save)
        confidencePenalty = max(0.0, float(args.confidence_penalty))
        GATE_ENABLED = not args.no_gate
        GATE_MARGIN = float(args.gate_margin)
        GATE_SE_MARGIN = float(args.gate_se_margin)
        GATE_REVERT_MARGIN = float(args.gate_revert_margin)
        resultFile = args.result_file or None
        VARIETY_LINE = (tres.clamp_line(args.variety_line) if args.variety_line is not None
                        else tres.load_variety_line(os.getcwd()))
        print(f"Variety line: {tres.line_text(VARIETY_LINE)} of the scored days on one ticket = input-blind "
              f"(lottery games)")

        print("Push to git: ", pushToGit)
        print("Evaluation budget per game: ", maxEvaluations)
        print(f"Search space: {args.search}; the gate's null: {max(NULL_MIN_COPIES, int(args.null_copies))} fair copies")

        games = [g.strip() for g in args.games.split(',') if g.strip()]
        unknown_games = [g for g in games if g not in GAMES]
        if unknown_games:
            print(f"Unknown or positional game(s), ignoring: {unknown_games}")
        print("Selected games:", games)

        path = os.getcwd()
        optunaDatabase = "sqlite:///db.sqlite3"
        runTag = datetime.now().strftime("%Y-%m-%d %H:%M")
        # The lockbox's draws leave every game's window (tune_game). A
        # malformed declaration is a warning, said once - the run then is not
        # lockbox-safe and the warning says so.
        lockbox = load_lockbox(path)
        if lockbox:
            print(f"Selecting under the {describe_lockbox(lockbox)}: its draws are never scored")

        for dataset_name in GAMES:
            if dataset_name not in games:
                continue
            try:
                tune_game(dataset_name, path, evaluationDayCount, maxEvaluations, recordLimit, confidencePenalty,
                          optunaDatabase, runTag, lockbox=lockbox, variety_line=VARIETY_LINE, result_file=resultFile,
                          space=args.search, null_copies=args.null_copies)
            except Exception as e:
                print(f"Failed to Hyperopt {dataset_name.capitalize()}: {e}")

        try:
            if pushToGit:
                helpers.git_push(commit_message="Saving latest subset ensemble hyperopt")
        except Exception as e:
            print("Failed to push latest predictions:", e)
    finally:
        remove_lock()
