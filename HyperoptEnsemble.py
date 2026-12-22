import os, argparse, json, sys, time, re, copy
# Pin the BLAS pools before numpy is imported - the vote is a handful of small
# array ops per day; a 16-thread OpenBLAS pool would only add spin-wait
# overhead (measured on the other tuners, see HyperoptBoost.py).
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import optuna
import numpy as np
from art import text2art
from datetime import datetime

from src.Helpers import Helpers
from src.HyperoptRunner import open_study, fail_stale_running_trials, install_sigterm_handler
from src.TuningGate import challenge, make_defaults, evaluate_reference
from src import TuningResult as tres
from src import StudyArchive as sarchive
from src.Lockbox import (load_or_warn as load_lockbox, split_by_date as lockbox_split_days, describe as describe_lockbox,
                         describe_withheld as describe_lockbox_withheld)
from src.RowVariants import is_variant
from src.CouncilTicket import is_council
from src.VoteRows import effective_members, weighted_is_flat, positional_vote, voter_count, SUBSET_WEIGHTS_KEY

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

# Games with a real payout table - their objective is profit per bet (Keno:
# the playable subsets; pick3: the cumulative four-bet ticket; Joker+: the
# 1.50 EUR ticket); the others are scored by main-ticket hits.
PAYOUT_GAMES = ("keno", "pick3", "jokerplus")
# Positional games add a small per-slot accuracy tie-breaker to the value:
# pick3/Joker+ payouts are sparse (most days every subset loses the stake),
# so many subsets tie on profit and the tie-breaker orders them by how often
# their slots were right.
SLOT_ACCURACY_WEIGHT = 0.01

# Rows that can never be members: the two vote rows themselves (a vote over a
# vote), and the RL row, which Predictor.py appends AFTER the ensembles so it
# is never present when the vote is taken.
EXCLUDED_ROWS = ("WeightedEnsemble Model", ROW_NAME, "RL Ticket Model", "RL Position Model")   # the position row too: appended after the vote, and its ticket IS the vote (8 Oct 2026)

# A game needs at least this many scoreable days before tuning on it means
# anything, and a subset is scored only on days where all of its members
# exist - a subset that ends up with fewer days than this is infeasible.
MIN_EVALUATION_DAYS = 10
# Every scored subset must sit on (nearly) the same draws, or values are not
# comparable: a subset is scored only on the days all of its members exist,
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

# Search. One subset evaluation is 2-20 ms in-process (the vote over ~100
# stored days), so the space is simply enumerated whenever 2^k x 2 (include
# flags x weighted/flat) fits the evaluation budget - k <= 12 at the default.
# Beyond that a deterministic local search runs: hill-climbing over single
# flag toggles from the all-in vote (weighted and flat) and from the best
# pair, every subset evaluated once. Optuna's TPE was tried first and is the
# wrong tool here: sampling boolean flags independently, it collapses onto
# its mode and re-proposes the same subset trial after trial (a production
# run spent 162 trials on 37 distinct subsets, one of them 62 times), and
# the process-per-trial runner spends ~2 s launching a 5 ms evaluation.
DEFAULT_MAX_EVALUATIONS = 16384
# Evaluated subsets are recorded into the game's Optuna study (db.sqlite3,
# the dashboard) as completed trials, best first - all of them when the
# search evaluated at most this many, otherwise the top ones - so the study
# is the ranking of this run, without duplicates.
DEFAULT_RECORD_TRIALS = 256

# The champion/challenger gate (src/TuningGate.py, since 15 Oct 2026 - the last tuner of the Saturday chain that
# wrote its result without one): this run's best combination is written only if it beats the served selection
# and the plain vote (every candidate row, weighted - the WeightedEnsemble Model over the same rows), both
# re-scored on this run's days by this objective, and by GATE_SE_MARGIN standard errors of its own score; the
# plain vote is served back when it scores above the served selection and the challenger did not clear it by the
# margin (GATE_REVERT_MARGIN). The record is bestParams["tuningGate"]["SubsetEnsemble Model"].
GATE_ENABLED = True
GATE_MARGIN = 0.0
GATE_SE_MARGIN = 1.0
# The revert takes no margin (TuningGate.challenge revert_margin, 27 Oct 2026): the plain vote is a fixed reference,
# not picked from the evaluated combinations. With the challenger's margin on the revert too, pick3's served
# [LaplaceMonteCarlo, Markov] could never be reverted: it trailed the plain vote by 0.49 (17 Oct) and 0.17 (24 Oct),
# while pick3's margin - one SE of a capped profit per bet - was 1.30 and 1.12, wider than any gap between subsets.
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
# History (2026-12-22, src/StudyArchive.py): the run's --fresh / --history-from, None = continue the studies
HISTORY = None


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


def evaluate_subset(members, weighted, dataset_name, evaluation_days, model_scores, specialColumnCount,
                    fallbackMainCount, kenoSubsetSizes, subsetMode, subsetTemperature,
                    confidencePenalty=DEFAULT_CONFIDENCE_PENALTY, variety_line=None):
    """
    Scores one subset: the selected rows are voted exactly as Predictor.py
    will serve them (Helpers.build_vote_ensemble_predictions) on every
    evaluation day where all of them exist, and scored per day like the
    report scores the served rows - profit per bet for Keno, main-ticket hits
    otherwise. Returns {"value", "mean", "days", "se"} with value the lower
    confidence bound mean - confidencePenalty * std / sqrt(days) of that
    per-day series (positional games add SLOT_ACCURACY_WEIGHT x the mean
    share of slots the ticket got right) and se that standard error
    std / sqrt(days), the unit of the gate's margin, or None when the subset is
    infeasible: fewer than two
    members (or voters: XGBoost and LightGBM alone on a market), a weighted
    vote one member outweighs, or members that coexist on less than
    MIN_TRIAL_COVERAGE of the window (and at least MIN_EVALUATION_DAYS).

    With `variety_line` (12 Nov 2026) the result also carries the draws variety fields of the vote's tickets on the
    scored days (src/TuningResult.variety_of_tickets: same_ticket_mean, input_blind, ...) - the main ticket, or the
    per-slot vote's ticket on a positional game. tune_game passes it for the lottery games only.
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

    daily, slotAccuracy, tickets = [], [], []
    for _, rows, realResult in evaluation_days:
        memberRows = [row for row in rows
                      if row.get("name") in memberSet and row.get("predictions") and row["predictions"][0]]
        if len({row["name"] for row in memberRows}) < len(members):
            continue  # a member did not run that day - production skips the row too
        if positional:
            # Per-slot vote over the full stored ticket (pick3: 3 digits;
            # Joker+: 6 digits + the zodiac code as slot 7), with the served
            # tie-break (a market tie to the bin nearest the middle) and the
            # served voters (XGBoost and LightGBM as one on a market).
            slotCount = len(memberRows[0]["predictions"][0])
            vote = positional_vote(memberRows, slotCount, model_scores=weights, game=dataset_name)
            if not vote:
                continue
            predictions = [vote["ticket"]]
            mainCount = slotCount
            slotAccuracy.append(sum(int(t) == int(r) for t, r in zip(vote["ticket"], realResult[:slotCount])) / slotCount)
        else:
            mainCount = main_count_of(memberRows, specialColumnCount, fallbackMainCount)
            predictions = helpers.build_vote_ensemble_predictions(
                memberRows, mainCount, specialColumnCount, model_scores=weights,
                keno_subset_sizes=kenoSubsetSizes, subset_mode=subsetMode, subset_temperature=subsetTemperature)
            if not predictions:
                continue
        dayScore, dayBets = score_day(predictions, realResult, dataset_name, mainCount)
        if dayBets > 0:
            daily.append(dayScore / dayBets)
            if variety_line is not None:
                # the scored days only - the ones the value is the mean of
                tickets.append([int(n) for n in predictions[0]])

    result = bound_of(daily, slotAccuracy, len(evaluation_days), confidencePenalty)
    if result is not None and variety_line is not None:
        result["variety"] = tres.variety_of_tickets(tickets, variety_line)
    return result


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


def search_subsets(candidates, evaluate, max_evaluations):
    """
    Exhaustive enumeration of every (subset, weighted) combination when
    2^k x 2 fits max_evaluations, otherwise a deterministic local search:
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

    if 2 ** k * 2 <= max_evaluations:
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


def record_results(study, candidates, ranking, limit, runTag):
    """
    Writes the ranking (best first, at most `limit` entries) into the Optuna
    study as completed trials - the include flags and the weighted flag as
    categorical parameters, members/mean/days/run as user attributes - so
    db.sqlite3 and the dashboard carry this run's ranking without duplicates.
    """
    distributions = {include_param(name): optuna.distributions.CategoricalDistribution([True, False])
                     for name in candidates}
    distributions["subsetEnsembleWeighted"] = optuna.distributions.CategoricalDistribution([True, False])
    recorded = 0
    for value, members, weighted, mean, days, se, variety in ranking[:limit]:
        params = {include_param(name): (name in members) for name in candidates}
        params["subsetEnsembleWeighted"] = bool(weighted)
        study.add_trial(optuna.trial.create_trial(
            params=params, distributions=distributions, value=float(value),
            user_attrs={"members": list(members), "mean": float(mean), "scored_days": int(days), "run": runTag,
                        "tuning": subset_tuning(value, mean, days, se, variety)}))
        recorded += 1
    return recorded


def subset_tuning(value, mean, days, se, variety=None):
    """
    The gate's diagnostics for a scored combination (TuningGate.challenge reads a trial's "tuning" attr), with the
    draws variety fields (input_blind, same_ticket_mean, ...) when the variety rule scored them (12 Nov 2026).
    """
    out = {"score": float(value), "kind": "subset_bound", "days": int(days), "mean": float(mean),
           "score_se": (float(se) if se is not None else None)}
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
    emitting: live, Predictor skips the row on every day that member is
    absent, so the selection serves nothing), the served flags are all False:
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
                                   f"the served selection cannot be served and is scored as nothing")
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
                                                result.get("variety")))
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


def tune_game(dataset_name, path, evaluationDayCount, maxEvaluations, recordLimit, confidencePenalty, optunaDatabase, runTag,
              lockbox=None, variety_line=None, result_file=None):
    """
    _tune_game, with the result file's "failed" when it raises (12 Nov 2026). variety_line: the variety rule's line
    (None: off - main() always passes one); result_file: the Hyperopts page's JSON file (None: nothing written).
    """
    try:
        return _tune_game(dataset_name, path, evaluationDayCount, maxEvaluations, recordLimit, confidencePenalty,
                          optunaDatabase, runTag, lockbox=lockbox, variety_line=variety_line, result_file=result_file)
    except Exception as e:
        tres.safe_write_result(result_file, study_name(dataset_name), status="failed", current=None, error=str(e)[:500])
        raise


def _skipped(result_file, dataset_name, reason):
    """A game this run cannot tune (too few days, no candidates, switched off): the result file says why."""
    print(f"Skipping {dataset_name}: {reason}")
    tres.safe_write_result(result_file, study_name(dataset_name), status="skipped", current=None, decision=None,
                           reason=reason, finishedAt=tres.now_iso())


def _tune_game(dataset_name, path, evaluationDayCount, maxEvaluations, recordLimit, confidencePenalty, optunaDatabase,
               runTag, lockbox=None, variety_line=None, result_file=None):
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
    print(f"Evaluating on {len(evaluation_days)} days "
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

    specialColumnCount = next(
        (count for game, count in Helpers.SPECIAL_COLUMN_COUNTS.items() if game in dataset_name), 0)
    fallbackMainCount = main_count_of(evaluation_days[-1][1], specialColumnCount, 0)
    modelScores = existingData.get("modelScores", {})
    # What the weighted vote is weighted with: modelScores, and on a market each candidate's own score under this
    # objective on this window (25 Oct 2026) - written with the selection below, so the served row and every
    # combination scored here, the gate's references included, weigh the members alike
    voteScores, memberResults = modelScores, None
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

    evaluate = lambda members, weighted, dataset_name=dataset_name, evaluation_days=evaluation_days, \
                      voteScores=voteScores, specialColumnCount=specialColumnCount, \
                      fallbackMainCount=fallbackMainCount, kenoSubsetSizes=kenoSubsetSizes, \
                      subsetMode=subsetMode, subsetTemperature=subsetTemperature: \
        evaluate_subset(members, weighted, dataset_name, evaluation_days, voteScores,
                        specialColumnCount, fallbackMainCount, kenoSubsetSizes, subsetMode,
                        subsetTemperature, confidencePenalty, variety_line=varietyLine)

    planned = min(2 ** len(candidates) * 2, int(maxEvaluations))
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
    ranking, evaluated, infeasible, how = search_subsets(candidates, search_evaluate, maxEvaluations)
    print(f"{how}: {evaluated} combinations evaluated ({infeasible} infeasible) "
          f"in {time.time() - searchStart:.1f}s")
    if not ranking:
        _skipped(result_file, dataset_name, f"no feasible subset (members never coexist on "
                                             f"{MIN_TRIAL_COVERAGE:.0%} of the window) - keeping existing params")
        return

    # The study is the record of this run's ranking (best first,
    # no duplicates); older runs' trials stay as history and
    # RUNNING leftovers of a killed run are marked failed.
    # History (2026-12-22, src/StudyArchive.py): a run asked to start fresh - or a game marked so on the Hyperopts
    # page since this study's trials - has the earlier runs' rankings archived and removed before this one is added
    sarchive.ensure(studyName, optunaDatabase, HISTORY, tuner="ensemble", game=dataset_name, row="",
                    result_file=result_file)
    study = open_study(studyName, optunaDatabase, quiet=True)
    fail_stale_running_trials(study)
    known_trials = {t.number for t in study.get_trials(deepcopy=False)}   # before this run's ranking is added
    recordStart = time.time()
    recorded = record_results(study, candidates, ranking, recordLimit, runTag)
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
    metric = "profit per bet" if dataset_name in PAYOUT_GAMES else ("fixed-rule units per day" if helpers.is_market_game(dataset_name) else "avg main hits")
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
    gateEvaluate = None
    if result_file:
        tres.safe_write_result(result_file, studyName, status="gate", current=None)

        def gateEvaluate(params, role):
            # the gate's own default (TuningGate.evaluate_reference in a forked child), with the reference named first
            tres.safe_write_result(result_file, studyName, current=tres.current(role, None, None))
            return evaluate_reference(objective, params, GATE_TIMEOUT_SECONDS, f"{studyName} {role}")
    outcome = challenge(study, known_trials, objective, served, make_defaults(defaults, existingData),
                        timeout_seconds=GATE_TIMEOUT_SECONDS, label=studyName, margin=GATE_MARGIN,
                        enabled=GATE_ENABLED, window_days=windowDays, se_margin=GATE_SE_MARGIN,
                        lockbox_withheld=len(lockedDays), revert_margin=GATE_REVERT_MARGIN, evaluate=gateEvaluate,
                        variety=varietyLine is not None,
                        variety_rule=tres.variety_rule(varietyLine, "draws") if varietyLine is not None else None)
    print(outcome["summary"])
    record = outcome["record"]
    record["candidates"] = list(candidates)
    if note:
        record["incumbent_note"] = note
    existingData.setdefault("tuningGate", {})[ROW_NAME] = record

    def selection_keys(params, decision):
        """The keys a selection is written as (the gate's params, or the challenger's for the result file)."""
        members, weighted = members_of(params, candidates)
        chosen = next((item for item in ranking if set(item[1]) == set(members) and item[2] == weighted), None)
        if chosen is None:   # the plain vote was not among the evaluated combinations (a local search can miss it)
            result = evaluate(members, weighted) or {"value": float("nan"), "mean": float("nan"), "days": 0}
            chosen = (result["value"], members, weighted, result["mean"], result["days"], result.get("se"), None)
        value, _members, _weighted, mean, days = chosen[:5]
        # Only the derived selection is written - never the row's own
        # score into modelScores (it would feed back into its own
        # weights), and not the include flags.
        return {
            "subsetEnsembleModels": list(members),
            "subsetEnsembleWeighted": bool(weighted),
            "subsetEnsembleObjective": round(float(value), 4),
            "subsetEnsembleMean": round(float(mean), 4),
            "subsetEnsembleTunedOn": {
                "days": int(days),
                "from": evaluation_days[0][0].strftime("%Y-%m-%d"),
                "to": evaluation_days[-1][0].strftime("%Y-%m-%d"),
                # the window's lockbox draws, not scored (from..to are the first and last scored day)
                "lockboxDaysWithheld": len(lockedDays),
                "candidates": len(candidates),
                "evaluated": int(evaluated),
                "search": how,
                "confidencePenalty": confidencePenalty,
                "decision": decision,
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
    print("HyperoptEnsemble self-check OK: the gate's references, objective and decisions on hand-made data; a dominated "
          "weighted pair is infeasible; market ties go to the middle; weighted = flat is recorded; on a market XGBoost "
          "and LightGBM are one voter and the weights are the members' own scores; the lockbox draws leave the window "
          "before anything is chosen; keno is served with the slicing it was gated with; a stuck vote is input-blind "
          "and never written; the result file goes running -> done with what the decision wrote; a fresh start "
          "archives and removes the study's trials once per stamp and leaves what is served")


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
                json.dump({"currentPrediction": rows_of_day(day), "realResult": ticket() + [40]}, handle)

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
                              result_file=resultPath)
                with open(resultPath) as handle:
                    entry = json.load(handle)["studies"][study_name("lotto")]
                with open(os.path.join(root, "bestParams_lotto.json")) as handle:
                    written = json.load(handle)
                assert entry["tuner"] == "ensemble" and entry["row"] == ROW_NAME and entry["status"] == "done", entry
                assert entry["wanted"] == 16 and entry["varietyLine"] == 0.95 and entry["current"] is None, entry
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
                json.dump({"currentPrediction": rows, "realResult": drawn}, handle)
        # every scored day here is the same 6 hits, a series without spread (score_se 0): under the gate's margin in
        # standard errors such a challenger cannot have its margin measured and is never written (TuningGate fails
        # closed, 27 Oct 2026) - the first run below shows it; the lockbox wiring is checked with se_margin 0 after it
        module = globals()
        saved = module["GATE_SE_MARGIN"]
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                tune_game("lotto", root, 0, DEFAULT_MAX_EVALUATIONS, 4, DEFAULT_CONFIDENCE_PENALTY,
                          f"sqlite:///{os.path.join(root, 'db.sqlite3')}", "self-check", lockbox=box)
            with open(os.path.join(root, "bestParams_lotto.json")) as handle:
                closed = json.load(handle)
            os.remove(os.path.join(root, "bestParams_lotto.json"))
            os.remove(os.path.join(root, "db.sqlite3"))
            module["GATE_SE_MARGIN"] = 0.0
            with contextlib.redirect_stdout(io.StringIO()):
                tune_game("lotto", root, 0, DEFAULT_MAX_EVALUATIONS, 4, DEFAULT_CONFIDENCE_PENALTY,
                          f"sqlite:///{os.path.join(root, 'db.sqlite3')}", "self-check", lockbox=box)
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
                json.dump({"currentPrediction": rows, "realResult": draw()}, handle)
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
                          f"sqlite:///{os.path.join(root, 'db.sqlite3')}", "self-check")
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
                json.dump({"currentPrediction": rows, "realResult": draw() + [7]}, handle)
        storage = f"sqlite:///{os.path.join(root, 'db.sqlite3')}"
        resultPath = os.path.join(root, "result.json")
        archiveDir = os.path.join(root, sarchive.ARCHIVE_DIR)
        archives = lambda: sorted(n for n in os.listdir(archiveDir) if n.endswith(".json.gz")) if os.path.isdir(archiveDir) else []
        trials = lambda: dict(sarchive.list_studies(storage)).get(study_name("lotto"))

        def run():
            with contextlib.redirect_stdout(io.StringIO()):
                tune_game("lotto", root, 0, DEFAULT_MAX_EVALUATIONS, 4, DEFAULT_CONFIDENCE_PENALTY, storage, "self-check",
                          result_file=resultPath)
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
                            help='Evaluation budget per game (subset x weighted/flat combinations). Every '
                                 'combination is enumerated when 2^rows x 2 fits the budget (12 rows at the '
                                 'default), otherwise a deterministic local search runs within it. One '
                                 'evaluation takes 2-20 ms.')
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
        HISTORY = sarchive.asked(args)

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
                          optunaDatabase, runTag, lockbox=lockbox, variety_line=VARIETY_LINE, result_file=resultFile)
            except Exception as e:
                print(f"Failed to Hyperopt {dataset_name.capitalize()}: {e}")

        try:
            if pushToGit:
                helpers.git_push(commit_message="Saving latest subset ensemble hyperopt")
        except Exception as e:
            print("Failed to push latest predictions:", e)
    finally:
        remove_lock()
