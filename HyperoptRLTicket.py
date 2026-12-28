import os, argparse, json, math, sys, time, shutil, copy, inspect
# Pin the BLAS pools before numpy is imported: the REINFORCE updates are small
# matrix ops, and with trials running in parallel (HyperoptRunner) every
# process would otherwise spin up a 16-thread OpenBLAS pool and thrash the box.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import optuna
from multiprocessing import cpu_count
from art import text2art
from datetime import datetime, timezone

from src.RLTicketModel import RLTicketModel, feature_rows, SEED as SERVED_SEED
from src.RLPositionModel import RLPositionModel, GATED_MARKETS, ROW_NAME as POSITION_ROW
from src.MarketSettle import cash_pnl, leg_rate
from src.TuningScore import score_bets_by_day, attrs_for_trial, describe, day_series, SERIES_KEYS
from src.TuningGate import challenge, make_defaults, evaluate_reference
from src import TuningResult as tres
from src import SearchRanges as sranges
from src import StudyArchive as sarchive
from src.Lockbox import (load_or_warn as load_lockbox, covers as lockbox_covers, split_by_date as lockbox_split_days,
                         describe as describe_lockbox, describe_withheld as describe_lockbox_withheld)
from src.Helpers import Helpers
from src.HyperoptRunner import (open_study, fail_stale_running_trials, has_completed_trials, optimize_study,
                                install_sigterm_handler)

helpers = Helpers()

LOCK_FILE = os.path.join(os.getcwd(), "process.lock")

# Unlike the other tuners this one never touches the training CSVs - the RL
# Ticket Model consumes the pipeline's own day JSONs (data/database/<game>).
# Per game we only need the main-ticket size as a fallback (when a day's rows
# can't provide it) and the trailing special-column count, so stored rows and
# realResults can be cut back to the main numbers exactly like Predictor.py's
# addRLTicketPrediction does. Lotto's unplayed bonus needs no entry of its own:
# scoring slices realResult[:drawSize], which drops any trailing extra column
# (stars/dream/viking AND the bonus) in one move.
GAME_CONFIG = {
    "euromillions": {"draw_size": 5, "special_column_count": 2},
    "lotto":        {"draw_size": 6, "special_column_count": 0},
    "eurodreams":   {"draw_size": 6, "special_column_count": 1},
    "keno":         {"draw_size": 20, "special_column_count": 0},
    "pick3":        {"draw_size": 3, "special_column_count": 0},
    "vikinglotto":  {"draw_size": 6, "special_column_count": 1},
    # The market games tune the RL POSITION model instead (README item 4, M4,
    # since 8 Oct 2026): the RL Ticket row is not served there; the position
    # row learns how much to put on the vote's call. draw_size = instruments.
    "crypto":       {"draw_size": 5, "special_column_count": 0, "position": True},
    "shares":       {"draw_size": 5, "special_column_count": 0, "position": True},
    "cryptoweek":   {"draw_size": 5, "special_column_count": 0, "position": True},
    "sharesweek":   {"draw_size": 5, "special_column_count": 0, "position": True},
}

# A game needs at least this many scoreable days before tuning on it means
# anything - below that the mean-per-day objective is mostly draw luck.
MIN_EVALUATION_DAYS = 10

# The untuned knobs the gate compares a ticket study's challenger with: what Predictor.addRLTicketPrediction
# serves when a key is missing (rlTicketMaxTrainSeconds is not searched - it stays at the production cap).
RL_TICKET_DEFAULTS = {"rlTicketLearningRate": 0.05, "rlTicketEpochs": 30, "rlTicketSamplesPerDay": 32, "rlTicketTrainDays": 120}
TICKET_ROW = "RL Ticket Model"
# The ticket studies were renamed when they came under the gate (13 Oct 2026): their earlier trials were scored on
# an uncapped mean per day (pick3's 2026 best was one 500 EUR straight; keno's a 13 Sep trial on the 1-80 game with
# one ticket size), a scale the capped bound below does not share - a fresh study keeps the sampler off them.
TICKET_STUDY_SUFFIX = "rl_ticket_gated"

# What Predictor.addRLPositionPrediction serves for a key bestParams_<market>.json
# does not have - the gate's untuned reference (src/TuningGate.make_defaults).
RL_POSITION_DEFAULTS = {
    "rlPositionLearningRate": 0.05,
    "rlPositionEpochs": 30,
    "rlPositionSamplesPerDay": 16,
    "rlPositionTrainDays": 120,
    "rlPositionRiskAversion": 0.1,
}
# The chain's champion/challenger gate (src/TuningGate.py), set from the CLI:
# every study (the lottery ticket studies since 13 Oct 2026, the market
# position studies since 8 Oct) writes this run's best trial only when it
# beats the served parameters and the untuned defaults, re-scored on the same days.
GATE_ENABLED = True
GATE_MARGIN = 0.0
# Both gates (ticket and position) also take GATE_SE_MARGIN standard errors of the challenger's own score (TuningGate.
# challenge se_margin, 27 Oct 2026; until then any gain replaced): on 17 and 24 Oct the ticket studies replaced 9 rows,
# every one by 0.00-0.59 SE (and on 24 Oct lotto's challenger, incumbent and default all scored 0.7607 - a flat
# objective), and at one SE none of the 12 ticket row-weeks would have been replaced. A margin also absorbs the
# trials' own noise: training is capped by the wall clock (maxTrainSeconds 60) and trials run 15 at a time while the
# references run alone, so the same knobs can score differently (the untuned default drifted 0.36 SE between the weeks).
GATE_SE_MARGIN = 1.0
# ... while the revert takes none (TuningGate.challenge revert_margin, 27 Oct 2026): the untuned default is served back
# whenever it scores above the incumbent. Not because these scores are exact - they are not (above) - but because the
# default is the unselected null: it is not picked from trials, and on a row without skill going back to it costs
# nothing in expectation, so part of these reverts will be noise and that is harmless. Replayed: 5 ticket reverts on
# 17 Oct (incumbents the ungated studies had written, which the defaults beat), 2 on 24 Oct.
GATE_REVERT_MARGIN = 0.0
# The position row's sit-out floor (position_sit_out, approved 27 Oct 2026): the served sizing is
# served only when its score - already the lower bound, mean minus one SE - is above SIT_OUT_SE_MARGIN of its own
# standard errors, i.e. its mean money per position is more than two standard errors above the 0 of never betting.
# Until then any bound above 0 served: on 24 Oct crypto served a sizing at +0.0084 with an SE of 0.0128 (mean size
# 0.0225, t 1.66) after its incumbent had held the row at +3e-19 - a policy that bet on one day of 40, where the
# bound is 0 by construction and "above 0" was decided by rounding. None of the eight market-weeks of 17 and 24 Oct
# clears it (the served sizings' t was at most 1.66), so the row will mostly sit out. Picked from 15 trials, t > 2 is a
# minimum bar, not a calibrated 2.3% test. No floor on the exposure: the mean size is recorded (over all positions and
# over the non-zero ones) for the reader only.
SIT_OUT_SE_MARGIN = 1.0
# The lockbox (src/Lockbox.py), loaded in __main__ and handed to every study (26 Oct 2026; until then this tuner had
# no lockbox code - 6 of vikinglotto's 40 ticket days were lockbox draws). Its days stay in the history a later day's
# policy trains on, as in production (fitting on history that holds
# lockbox draws is allowed - the daily predictor does it), but they are never scored - not in a trial, not in the
# gate's re-scores of the served and the default knobs, not in the plain rule the position studies are read against.
# The window is not lengthened to make up for them.

# The variety rule (12 Nov 2026: the same gate everywhere, the weekly chain included).
# - The ticket studies: the RL Ticket Model ASSEMBLES a lottery ticket per day (src/RLTicketModel: the policy picks
#   the numbers from the day's rows - its row's predictions[0], keno's playable subsets sliced after it), so the
#   draws measure applies like on every other row that predicts a ticket: a parameter set whose policy gave the same
#   main ticket on VARIETY_LINE or more of the scored walk-forward days is input-blind (src/TuningResult.
#   variety_of_tickets), neither written nor served back, and it blocks nothing (TuningGate.challenge(variety=True)).
#   A policy that settled on one ticket whatever the day's rows is exactly that. TICKET_VARIETY switches it off in one
#   place should the RL ticket be judged not a "ticket" in the rule's sense.
# - The position studies (crypto, shares and their week games): the RL Position Model's output is a size per
#   instrument - how much to put on the vote's call - not a ticket; a sizing that stays the same is a policy, not a
#   stuck prediction. No variety fields there, so the rule changes nothing.
# main() sets the line (--variety-line, else config/tuning.json, else 0.95); tune_ticket(variety_line=None) leaves
# the rule off.
TICKET_VARIETY = True
VARIETY_LINE = tres.DEFAULT_VARIETY_LINE
# This run's own search ranges and study tag (--ranges, --study-tag; src/SearchRanges.py, 1 Dec 2026). Module
# globals like VARIETY_LINE: the trial processes inherit them through the fork.
RANGES = {}
STUDY_TAG = None
# History (2026-12-22, src/StudyArchive.py): what StudyArchive.ensure is given for this run's studies - main() sets
# run_history (every study starts fresh unless --continue-history); None (a caller of tune_ticket / tune_position
# that sets nothing) continues the studies
HISTORY = None
# The Hyperopts page's result file (--result-file, 12 Nov 2026): "current" per walk-forward day of a trial or a gate
# reference (a day retrains the policy for up to rlTicketMaxTrainSeconds / rlPositionMaxTrainSeconds), at most every
# RESULT_THROTTLE_SECONDS per process plus the last day. CURRENT_ROLE is set in the parent before the gate forks a
# reference (the child inherits it); trials run as "trial".
CURRENT_ROLE = "trial"
RESULT_THROTTLE_SECONDS = 5.0

# --- The default search (2026-12-22, decided on the review of 61,788 past trials) -----------------------------------
# What the old box found (1,200 ticket trials, 48 gated row-weeks): the knobs explain nothing (out-of-bag R2 0.007),
# one walk-forward moves 0.22-0.47 SE with its seed alone - as much as the 20x learning-rate range - and the gate
# replaced on exactly that (pick3 5 of 8 weeks). So the search is no longer a random box that a sampler walks through:
#
# - A FIXED DESIGN. The same points every run (TICKET_DESIGN, POSITION_DESIGN), enqueued instead of sampled, so a
#   configuration is scored on new draws run after run - the one way a weak effect can add up. The learning rate stays
#   the log float it was (a list would refuse the served values, and a stored study refuses a number turned into a
#   list); the grid is the design's. -t above the design's size adds sampled trials behind it, -t below takes its
#   first points; a point outside this run's own --ranges is left out. A point whose trial the runner stops under
#   memory pressure is put back in the queue (requeue_stopped, 2026-12-23): the runner's replacement trial would
#   otherwise be a sampled one.
# - FIXED_PARAMS: the knobs that are no longer searched, each a one-value range in the objective (never a removed
#   suggest call: Predictor would go on serving the stale key while the gate scored the code default). The two lists
#   (samples per day, train days) keep their values in the suggest call and are held to one through the --choices
#   path (HELD): a served value outside a list narrowed in code raises in the gate's FixedTrial, and the incumbent
#   then "could not be scored" and blocks nothing. A one-time tool (src/ResetServedParams.py) reads FIXED_PARAMS to
#   reset what is served; --ranges / --choices widen a knob again for one run.
# - SEEDS. A trial and a gate reference are the served rule itself (2026-12-28, RLTicketModel.TRAINING_RULE): one
#   walk, every day's policy trained from zeros on the served seed, the ticket the mean of the served number of
#   policies. From 22 to 28 Dec a ticket trial was the mean of three walks of a single, warm-started policy, because
#   production ran unseeded; it runs on the fixed seed now, so there is no seed luck left to average that the served
#   row does not have too. More seeds (TICKET_SEEDS) are walked and averaged by seed_average, the spread in the
#   standard error.
# - Trials and scored days per game in code (trials_for, days_for); -t and -d override them for a run.
# - A fresh history (run_history): every study of a run starts fresh - its earlier trials are archived
#   (data/hyperoptArchive/) and removed first, through the History mechanism of src/StudyArchive.ensure. With a
#   fixed design nothing reads them, and what a sampler read was scored on other windows. --continue-history keeps
#   them - except in a study from before DESIGN_STAMP, which starts fresh even then: the lists held above cannot
#   continue in a stored study (Optuna refuses a changed list, every trial would fail).
TICKET_DESIGN = [{"rlTicketLearningRate": value} for value in (0.01, 0.03, 0.08, 0.2)]
# 0.02-0.1, not wider: at the old upper bound (0.2) the policy collapsed to size 0, the fastest way to the bound's 0
POSITION_LEARNING_RATE = (0.02, 0.1)
POSITION_DESIGN = [{"rlPositionLearningRate": value} for value in (0.02, 0.05, 0.1)]
FIXED_PARAMS = {
    "rlTicketEpochs": 30, "rlTicketSamplesPerDay": 32, "rlTicketTrainDays": 120,
    "rlPositionEpochs": 30, "rlPositionSamplesPerDay": 16, "rlPositionTrainDays": 120, "rlPositionRiskAversion": 0.1,
}
HELD = {key: sranges.Choices((str(FIXED_PARAMS[key]),)) for key in
        ("rlTicketSamplesPerDay", "rlTicketTrainDays", "rlPositionSamplesPerDay", "rlPositionTrainDays")}
TICKET_SEEDS = (SERVED_SEED,)
# Scored days: 40, and 80 on the two daily games (keno, pick3), whose 40 days are six weeks - twice the days halves
# the variance of the score. The window is the days walked; the lockbox's days in it are not scored.
DEFAULT_DAYS = 40
TICKET_DAYS = {"keno": 80, "pick3": 80}
DESIGN_STAMP = "20261222T193140Z"
# The RL rows' training rule changed on 2026-12-28 (from zeros every day; the position's risk aversion in units of the
# game's own spread): a study from before scored another policy, so it starts fresh even with --continue-history.
RULE_STAMP = "20261228T000000Z"


def trials_for(dataset_name, asked=None):
    """The trials of a game's study: -t when given, else its design's size (4 ticket points, 3 position points)."""
    if asked is not None:
        return int(asked)
    return len(POSITION_DESIGN if GAME_CONFIG[dataset_name].get("position") else TICKET_DESIGN)


def days_for(dataset_name, asked=None):
    """The walk-forward window of a game's study: -d when given, else the table's (TICKET_DAYS, DEFAULT_DAYS)."""
    if asked is not None:
        return int(asked)
    if GAME_CONFIG[dataset_name].get("position"):
        return DEFAULT_DAYS
    return TICKET_DAYS.get(dataset_name, DEFAULT_DAYS)


def run_ranges(held, ranges):
    """This run's own ranges and lists (--ranges, --choices) laid over the lists the tuner holds by default."""
    return {**(held or {}), **(ranges or {})}


def run_history(asked, continue_history=False, now=None):
    """
    The run's fresh start for src/StudyArchive.ensure ({'': stamp, row: stamp}), from what the run asked for
    (StudyArchive.asked: --fresh / --history-from, or None). By default every study of a run starts fresh, at this
    moment's stamp. --continue-history keeps the trials, except in a study that was not started fresh at
    DESIGN_STAMP or later (the default search's comment). A later stamp of the run or the page counts as it did.
    """
    history = dict(asked or {})
    history[""] = sarchive.latest(history.get(""), DESIGN_STAMP if continue_history else sarchive.stamp_now(now))
    return history


def rule_history(history):
    """`history` for this tuner's own studies: never the trials from before RULE_STAMP. None stays None."""
    return None if history is None else {**history, "": sarchive.latest(history.get(""), RULE_STAMP)}


def design_points(design, n_trials=None, ranges=None):
    """
    The design points a run enqueues: `design` in its own order, without the points outside this run's own ranges
    ({key: (low, high)} or a held list, src/SearchRanges), cut to n_trials. Nothing here is drawn: the same
    arguments give the same points on every run and every machine.
    """
    def inside(point):
        for key, value in point.items():
            box = (ranges or {}).get(key)
            if isinstance(box, sranges.Choices):
                if not box.has(value):
                    return False
            elif box is not None and not (box[0] <= value <= box[1]):
                return False
        return True
    points = [dict(point) for point in design if inside(point)]
    return points if n_trials is None else points[:max(0, int(n_trials))]


def drop_waiting(study):
    """
    Design points a killed run enqueued and never started are failed (process.lock: one tuner at a time, so a
    WAITING trial at this point is nobody's). Left alone they would be this run's first trials, and its own points
    would stay behind for the next. Returns how many.
    """
    waiting = study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.WAITING,))
    for t in waiting:
        print(f"Marking waiting trial {t.number} of {study.study_name} as failed (enqueued by an earlier run)")
        study._storage.set_trial_state_values(t._trial_id, state=optuna.trial.TrialState.FAIL)
    return len(waiting)


def enqueue_design(study, points):
    """
    The design points as the study's next trials (Optuna hands a waiting trial out before it samples one, to one
    trial process each), each marked with its place in the design (user attribute "design": {point, of}) so a
    point's scores of successive runs can be read together. A point names its design knobs only: every other knob
    is suggested by the objective, a one-value range unless the run widened it.
    """
    for index, point in enumerate(points):
        study.enqueue_trial(dict(point), user_attrs={"design": {"point": index, "of": len(points)}})
    if points:
        print(f"{study.study_name}: {len(points)} design point(s) - " + "; ".join(
            ", ".join(f"{key} {value:g}" for key, value in point.items()) for point in points))
    return len(points)


# how often a design point the runner stopped under memory pressure is put back in the queue
REQUEUE_LIMIT = 2


def requeue_stopped(study_name, storage_url, known_numbers, parallel=1):
    """
    A design point whose trial the runner stopped under memory pressure is enqueued again (2026-12-23). HyperoptRunner.
    optimize_study records such a trial as pruned, does not count it and starts a further one - which, the queue
    being empty by then, was a sampled trial: the run lost a point of its design and the gate chose among a draw
    instead (seen on the first scratch run, pick3, on a loaded machine). Called in the coordinator after every
    ended trial (on_trial_done), before the next one is started, so that next trial is the point again; its
    "design" attribute says which time ("again"). A point that ran out of its time budget (pruned with "timeout"),
    that the tuner's cost gate skipped ("skipped") or its pruner stopped ("pruned_early": HyperoptBoost, which uses
    this too) was judged and is not repeated, nor is one that failed, and no point is put back more than
    REQUEUE_LIMIT times. Returns how many were enqueued.
    """
    states = optuna.trial.TrialState
    study = open_study(study_name, storage_url, parallel=parallel, quiet=True)
    by_point = {}
    for t in study.get_trials(deepcopy=False):
        design = t.user_attrs.get("design")
        if t.number not in known_numbers and isinstance(design, dict) and "point" in design:
            by_point.setdefault(design["point"], []).append(t)
    again = 0
    for point, trials in sorted(by_point.items()):
        stopped = all(t.state == states.PRUNED and not any(t.user_attrs.get(name) for name in ("timeout", "skipped", "pruned_early"))
                      for t in trials)
        fixed = trials[-1].system_attrs.get("fixed_params")
        if not stopped or len(trials) > REQUEUE_LIMIT or not isinstance(fixed, dict):
            continue
        study.enqueue_trial(dict(fixed), user_attrs={"design": {**trials[0].user_attrs["design"], "again": len(trials)}})
        said = ", ".join(f"{key} {value:g}" if _number(value) else f"{key} {value}" for key, value in fixed.items())
        print(f"{study_name}: design point {point} ({said}) was "
              f"stopped under memory pressure - it is this run's next trial again")
        again += 1
    return again


# what seed_average takes from the seed with the least variety instead of averaging
VARIETY_FIELDS = ("variety_measure", "variety_line", "same_ticket_mean", "distinct_tickets", "tickets", "input_blind")


def seed_average(records):
    """
    One parameter set scored on several seeds, as one tuning record (2026-12-22). `records` are the seeds' own
    records (TuningScore's dict, or a tuner's own with "score" and "score_se"), each with the per-day series its
    standard error is of where it has one (TuningScore.SERIES_KEYS: day_keys, day_values, day_dates).

      score       the mean of the seeds' scores (-inf when a seed has none)
      score_se    sqrt(day_se^2 + seed_sd^2 / seeds): the day-to-day standard error of the seed-averaged days, and
                  the spread between the seeds' scores as it is left in a mean of that many. Against one seed's
                  record: the day part is at most the mean of the seeds' own standard errors and below it where
                  the seeds disagree from day to day, the seed part is new - a score that is mostly its seed no
                  longer looks as sure as its days alone make it. The days' noise is in both parts, so this errs
                  on the large side. Seeds that score alike on every day give exactly the one-seed standard error.
                  None when it cannot be measured (a seed without a score, one day).
      day_se, seed_sd, seeds, seed_scores, se_basis   the parts, for the reader. se_basis says where day_se is
                  from: "seed-averaged days", or - the seeds did not score the same days - "mean of the seeds'
                  standard errors", an upper bound of it.
      day_keys, day_values, day_dates   the seed-averaged days when the seeds scored the same days (none
                  otherwise): what the gate pairs day by day with a reference averaged the same way
      the other numbers   their mean over the seeds; what the seeds agree on stays as it is
      the variety fields  those of the seed with the least variety: a parameter set whose policy is stuck on one
                  ticket under one of its seeds can be served stuck, so it is input-blind.

    One record comes back as it is: a one-seed run writes what it always wrote.
    """
    records = [dict(record or {}) for record in records]
    if len(records) == 1:
        return records[0]
    n = len(records)
    out = {key: value for key, value in records[0].items() if key not in SERIES_KEYS}
    for key, first in list(out.items()):
        values = [record.get(key) for record in records]
        if any(value != first for value in values):
            out[key] = float(sum(values) / n) if all(_number(value) for value in values) else None
    scores = [record.get("score") for record in records]
    scored = all(_number(score) for score in scores)
    mean = sum(scores) / n if scored else None
    seed_sd = math.sqrt(sum((score - mean) ** 2 for score in scores) / (n - 1)) if scored else None

    day_se = basis = None
    keys = records[0].get("day_keys")
    if isinstance(keys, list) and keys and all(record.get("day_keys") == keys and isinstance(record.get("day_values"), list)
                                               and len(record["day_values"]) == len(keys) for record in records):
        by_day = [sum(record["day_values"][i] for record in records) / n for i in range(len(keys))]
        out.update(day_series(keys, by_day, records[0].get("day_dates")))
        if len(by_day) >= 2:
            centre = sum(by_day) / len(by_day)
            day_se = math.sqrt(sum((v - centre) ** 2 for v in by_day) / (len(by_day) - 1)) / math.sqrt(len(by_day))
            basis = "seed-averaged days"
    if day_se is None and all(_number(record.get("score_se")) for record in records):
        day_se = sum(record["score_se"] for record in records) / n
        basis = "mean of the seeds' standard errors"
    out["score"] = float(mean) if scored else float("-inf")
    out["score_se"] = math.sqrt(day_se ** 2 + seed_sd ** 2 / n) if scored and day_se is not None else None
    out.update({"seeds": n, "seed_scores": [float(score) if _number(score) else None for score in scores],
                "seed_sd": seed_sd, "day_se": day_se, "se_basis": basis})
    if any("input_blind" in record for record in records):
        stuck = max(records, key=lambda record: record.get("same_ticket_mean") if _number(record.get("same_ticket_mean")) else -1.0)
        out.update({key: stuck.get(key) for key in VARIETY_FIELDS if key in stuck})
    return out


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
    ascii_art = text2art("RL Ticket Hyperopt")
    print("============================================================")
    print("RL Ticket Hyperopt")
    print("Licence : MIT License")
    print(ascii_art)
    print("Find best parameters for the RL Ticket Model")


def clear_folder(folderPath):
    """
    Empties (files only) the per-trial policy folder. The models train from
    zeros and a run with a cutoff stores nothing (2026-12-28), so this only
    keeps what an earlier run left there away. Missing folder is fine.
    """
    try:
        for filename in os.listdir(folderPath):
            filePath = os.path.join(folderPath, filename)
            if os.path.isfile(filePath):
                os.remove(filePath)
    except FileNotFoundError:
        pass


def get_keno_subset_sizes(name, bestParams_json_object):
    """
    Same lookup as Predictor.py's getKenoSubsetSizes: Keno is the only game
    with sub-selections, and the use_5..use_10 toggles are the hyperopt-tuned
    global choice every row respects. Reused here so the tuner scores the RL
    row on exactly the subset sizes production would actually bet.
    """
    if "keno" not in name:
        return []
    return [size for size in (5, 6, 7, 8, 9, 10) if bestParams_json_object.get(f"use_{size}")]


def load_evaluation_days(historyDir, days):
    """
    The most recent `days` day JSONs that can be honestly scored: they need a
    non-empty currentPrediction (the rows the RL model consumes as features -
    the same rows Predictor.py hands it live) AND a realResult (the draw the
    emitted ticket is scored against). Returned chronologically.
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

        # the rows Predictor.py hands the RL step live: no Council rows (17 Nov 2026), and (21 Dec 2026,
        # RLTicketModel.feature_rows) no variant rows and no stored RL rows - the RL row joins the day after the step
        rows = feature_rows(dayData.get("currentPrediction") or [])
        realResult = dayData.get("realResult") or []
        if not rows or not realResult:
            continue
        entries.append((fileDate, rows, realResult))

    entries.sort(key=lambda entry: entry[0])
    return entries[-days:]


def derive_draw_size(rows, special_column_count, fallback_draw_size):
    """
    Same main-ticket-size derivation as addRLTicketPrediction: stored rows
    append the special columns after the mains, so the first non-empty main
    ticket's length minus the special count IS the main count. The static
    GAME_CONFIG size is only the fallback for a malformed day.
    """
    rowWithTicket = next((row for row in rows if row.get("predictions") and row["predictions"][0]), None)
    if rowWithTicket is not None:
        return len(rowWithTicket["predictions"][0]) - special_column_count
    return fallback_draw_size


def rl_row_material(rlRow, realResult, drawSize, is_pick3, is_keno):
    """
    One day of the RL ticket row as the shared objective's material
    (src/TuningScore.score_bets_by_day), so a ticket study is scored like the
    statistical and boosting rows (13 Oct 2026; until then the mean of
    a per-day profit or hit count, uncapped): (bets, hits). Keno: one (profit, size)
    bet per served subset - capped, the fair ticket of its size subtracted;
    pick3: the ticket's profit as one bet and its digits in the right slot
    as the hits (scored positional, like the pick3 rows); the other games:
    the main hits, no bets. An empty row is a day with 0 hits for pick3 and
    the hits games; a keno row without a playable (5-10-number) subset places
    no bet and, as in TuningScore, is not a day.
    """
    predictions = (rlRow or {}).get("predictions") or []
    mainTicket = predictions[0] if predictions else []
    if is_keno:
        bets = []
        for subset in predictions[1:]:
            profit = helpers.keno_ticket_profit(subset, realResult)
            if profit is not None:
                bets.append((float(profit), len(subset)))
        return bets, None
    if is_pick3:
        if not mainTicket:
            return [], 0
        profit = helpers.pick3_ticket_profit(mainTicket, realResult[:3])
        slots = sum(1 for a, b in zip(mainTicket[:3], realResult[:3]) if int(a) == int(b))
        return ([float(profit)] if profit is not None else []), slots
    if not mainTicket:
        return [], 0
    realMains = set(int(n) for n in realResult[:drawSize])
    return [], len(set(int(n) for n in mainTicket) & realMains)


def position_bets(sizes, returns_of_day, market="crypto"):
    """
    One day's paper money per instrument: the size times the daily rule's cash P&L (MarketSettle.cash_pnl) at the
    100-unit stake, a leg costing the market's rate (MarketSettle.leg_rate: the shares' Bolero costs since 31 Oct 2026).
    """
    fee = leg_rate(market)
    return [float(size) * cash_pnl(float(ret), fee=fee) for size, ret in zip(sizes, returns_of_day)]


def plain_rule_score(dataset_name, evaluation_days, returns, modelScores, lockbox=None):
    """
    The reference every position study is read against: size 1 where the
    vote's call is up, 0 where it is not - the row's own fallback without a
    policy. Same days, same money, same objective. The vote is the model's
    own (_voteTicket: the WeightedEnsemble voters, the market tie-break,
    XGBoost and LightGBM as one voter), so since 25 Oct 2026 the stored days'
    stuck deep-learning rows, baseline and aggregates no longer vote here
    either, and the two boosting twins no longer vote twice - this reference
    and the trials (objective_rl_position runs the model itself, its
    upShare and consensus features too) follow production's rule. The
    lockbox days are not scored, as in the trials.
    """
    model = RLPositionModel()
    bets_by_day = []
    for fileDate, rows, _ in evaluation_days:
        if lockbox_covers(lockbox, fileDate):
            continue
        ret = returns.get(fileDate.strftime("%Y-%m-%d"))
        rows = [r for r in rows if r.get("predictions") and r["predictions"][0]]
        if ret is None or not rows:
            continue
        slots = len(rows[0]["predictions"][0])
        ticket = model._voteTicket(rows, slots, modelScores, dataset_name)
        if ticket is None:
            continue
        bets_by_day.append(position_bets([1.0 if b >= model.k / 2 else 0.0 for b in ticket], ret, dataset_name))
    return score_bets_by_day(bets_by_day, payout=True)


def objective_rl_position(trial, dataset_name, evaluation_days, historyDir, dataPath, policyDir,
                          modelScores, maxTrainSeconds, returns, lockbox=None, result_file=None, study_key=None):
    """
    The position model's walk-forward (README item 4, M4): for each evaluation
    day D the policy is trained from zeros with cutoffDate=D on the market's day
    JSONs (as production does since 2026-12-28), sizes
    the rows made FOR D, and is paid the daily rule's paper money times the
    size on D's real returns. Trial value: the lower confidence bound of the
    per-day capped money per position (src/TuningScore, the same objective
    as the other tuners; the 20 cap, in the market's own currency, touches a
    daily position only at double size on a ten-percent day but bites often
    on a week game, where ten-percent weeks are routine). The utility the policy trains on is
    not the objective: rlPositionRiskAversion is a knob here (in crypto's units, scaled to the game by the model
    itself: RLPositionModel.money_unit), the money is what is scored. A lockbox day is history to the days after it
    but not sized, paid or scored (26 Oct 2026).

    result_file / study_key (12 Nov 2026): "current" per walked day (day_reporter). No variety fields: a size per
    instrument is not a ticket (TICKET_VARIETY's comment).
    """
    # the run's own search ranges (--ranges, --choices) over the lists held by default (HELD); a gate reference (a
    # FixedTrial: what is served, the defaults) is scored as it is, whatever the range or the list
    trial = sranges.RangedTrial(trial, run_ranges(HELD, RANGES))
    report = day_reporter(result_file, study_key, trial, len(evaluation_days))
    policyDir = os.path.join(policyDir, f"trial_{os.getpid()}")
    clear_folder(policyDir)
    model = RLPositionModel()
    model.setModelPath(policyDir)
    # The default search of 2026-12-22 (FIXED_PARAMS' comment): the learning rate on 0.02-0.1 (0.005-0.2 until then;
    # its three design points are POSITION_DESIGN), every other knob a one-value range or a list held to one value.
    # The old box's best trials piled up at the upper bounds of learning rate, epochs and samples - the fastest
    # route to size 0, which is what this objective rewards - and risk aversion is the "bet less" lever itself.
    fixed = FIXED_PARAMS
    model.setLearningRate(trial.suggest_float('rlPositionLearningRate', *POSITION_LEARNING_RATE, log=True))
    model.setEpochs(trial.suggest_int('rlPositionEpochs', fixed['rlPositionEpochs'], fixed['rlPositionEpochs'], step=10))
    model.setSamplesPerDay(trial.suggest_categorical('rlPositionSamplesPerDay', [8, 16, 32]))
    model.setTrainDays(trial.suggest_categorical('rlPositionTrainDays', [60, 120, 240]))
    model.setRiskAversion(trial.suggest_float('rlPositionRiskAversion', fixed['rlPositionRiskAversion'], fixed['rlPositionRiskAversion']))
    # untuned, the production cap: a trial is scored as production would run it
    model.setMaxTrainSeconds(maxTrainSeconds)
    # the seed is the model's own, the one production serves
    bets_by_day = []
    bet_days = []   # the scored days by name (their dates): the per-day series the gate pairs (TuningScore, 2026-12-22)
    sizes_taken = []
    for dayNumber, (fileDate, rows, _) in enumerate(evaluation_days, 1):
        ret = returns.get(fileDate.strftime("%Y-%m-%d"))
        if ret is None or lockbox_covers(lockbox, fileDate):
            report(dayNumber)
            continue
        row = model.run(dataset_name, rows, historyDir, dataPath,
                        {"cutoffDate": fileDate, "modelScores": modelScores, "returns": returns})
        report(dayNumber)
        if not row or not row.get("positions"):
            continue
        bets_by_day.append(position_bets(row["positions"], ret, dataset_name))
        bet_days.append(fileDate.strftime("%Y-%m-%d"))
        sizes_taken.extend(float(s) for s in row["positions"])
    shutil.rmtree(policyDir, ignore_errors=True)
    tuning = score_bets_by_day(bets_by_day, payout=True, keys=bet_days, dates={day: day for day in bet_days})
    # A policy that sits out everywhere scores exactly 0 - no money, no spread -
    # and under the bound that is the ceiling of a market whose calls lose
    # money net of fees; a sizing is served only when it beats that, which
    # is what sizing is for (tune_position's floor: rlPositionSitOut). The
    # mean size travels with the record so a reader can tell a sizing from a
    # near sit-out - over every position, and (27 Oct 2026) over the ones it
    # took: a policy betting size 1 on 8% of the instrument-days averages
    # 0.08 like one betting 0.08 everywhere, and only the second is near-flat.
    tuning["mean_size"] = float(sum(sizes_taken) / len(sizes_taken)) if sizes_taken else None
    taken = [s for s in sizes_taken if s > 0]
    tuning["mean_nonzero_size"] = float(sum(taken) / len(taken)) if taken else None
    trial.set_user_attr("tuning", attrs_for_trial(tuning))
    print(f"Trial {trial.number}: {describe(tuning)}")
    return tuning["score"]


def scored_days(dataset_name, evaluation_days, lockbox):
    """
    (withheld, scored) of a walk-forward window under the lockbox, logged in
    the other tuners' words - all of them are history, only `scored` are scored.
    """
    withheld = len(lockbox_split_days(evaluation_days, lockbox)[1])
    if lockbox:
        print(describe_lockbox_withheld(dataset_name, lockbox, withheld, len(evaluation_days) - withheld))
    return withheld, len(evaluation_days) - withheld


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def day_reporter(result_file, study_key, trial, days):
    """
    A walk-forward's "current" writer for the result file (12 Nov 2026): call it with the 1-based day done; it writes
    CURRENT_ROLE (a trial, or the gate reference the parent named before the fork) at most every
    RESULT_THROTTLE_SECONDS, and the last day. No result file: a no-op.
    """
    if not result_file:
        return lambda day: None
    last = [0.0]

    def report(day):
        now = time.time()
        if now - last[0] >= RESULT_THROTTLE_SECONDS or day >= days:
            last[0] = now
            tres.safe_write_result(result_file, study_key,
                                   current=tres.current(CURRENT_ROLE, day, days, trial=trial.number))
    return report


def run_study(studyName, optunaDatabase, objective, n_trials, parallel, known_trials, result_file):
    """
    optimize_study with the result file's per-trial progress (12 Nov 2026), through HyperoptRunner's on_trial_done
    when this checkout's runner offers it. After every ended trial a design point that was stopped under memory
    pressure is put back in the queue first (requeue_stopped, 2026-12-23).
    """
    global CURRENT_ROLE
    CURRENT_ROLE = "trial"

    def report_progress():
        study = open_study(studyName, optunaDatabase, parallel=parallel, quiet=True)
        tres.safe_write_result(result_file, studyName, progress=tres.trial_progress(
            study.get_trials(deepcopy=False), known_trials))

    def after_trial():
        requeue_stopped(studyName, optunaDatabase, known_trials, parallel)
        if result_file:
            report_progress()

    kwargs = {}
    if result_file:
        report_progress()
    if "on_trial_done" in inspect.signature(optimize_study).parameters:
        kwargs["on_trial_done"] = after_trial
    optimize_study(studyName, optunaDatabase, objective, n_trials, parallel=parallel, expected_trial_gb=0.3, **kwargs)


def gate_evaluate(objective, timeout_seconds, studyName, result_file):
    """
    The gate's reference scoring for the result file (None without one: TuningGate's own default): TuningGate.
    evaluate_reference in a forked child, with CURRENT_ROLE set to the reference first so the child reports it.
    """
    if not result_file:
        return None
    tres.safe_write_result(result_file, studyName, status="gate", current=None)

    def evaluate(params, role):
        global CURRENT_ROLE
        CURRENT_ROLE = role
        try:
            return evaluate_reference(objective, params, timeout_seconds, f"{studyName} {role}")
        finally:
            CURRENT_ROLE = "trial"
    return evaluate


def write_done(result_file, studyName, study, known_trials, outcome, before, after, row, challengerParams):
    """The result file's "done" entry: the decision and what it wrote (TuningResult.writes_between)."""
    if not result_file:
        return
    tres.safe_write_result(result_file, studyName, status="done", current=None, decision=outcome["decision"],
                           reason=outcome["reason"], summary=outcome["summary"], record=outcome["record"],
                           challengerParams=challengerParams,
                           progress=tres.trial_progress(study.get_trials(deepcopy=False), known_trials),
                           finishedAt=tres.now_iso(), **tres.writes_between(before, after, rows=[row]))


def challenger_params(study, outcome):
    """The challenger trial's parameters (the suggest names are the bestParams keys); None when the gate wrote it or
    no trial that is not input-blind was scored."""
    if outcome.get("trial") is None or outcome["decision"] == "replaced":
        return None
    try:
        return dict(study.trials[outcome["trial"]].params)
    except Exception:
        return None


def position_sit_out(served_score, served_tuning, enabled=True, previous=False, margin=0.0, se_margin=SIT_OUT_SE_MARGIN):
    """
    Whether the RL Position row sits out after the gate (rlPositionSitOut): (sit_out, reason, floor), with floor the
    score the served sizing had to beat (None when nothing was compared). A policy that never bets scores exactly 0,
    so the sit-out is a fourth reference the gate itself does not know. The served sizing - the challenger, the
    default or the incumbent, whichever the gate serves - is served only when its score (the lower bound, mean minus
    one SE) is above `margin` and above se_margin of its own standard errors (SIT_OUT_SE_MARGIN, 27 Oct 2026): with
    se_margin 1 its mean money per position is more than two standard errors above 0. Fail closed: a sizing without
    a standard error (None or 0: one day, no spread) sits out. se_margin 0 is the rule until then - any score above
    `margin`. The gate disabled: the written sizing is served; nothing scored this run: the last setting (`previous`)
    stays. The mean sizes in the reason are for the reader only - there is no floor on the exposure.
    """
    if not enabled:
        return False, "gate disabled - the written sizing is served", None
    if served_score is None:
        # nothing was scored this run (no finite trial, an unscorable reference): the last decision stands
        return bool(previous), f"no scored sizing this run - the sit-out setting stays {'on' if previous else 'off'}", None
    tuning = served_tuning or {}
    sizes = ""
    if _number(tuning.get("mean_size")):
        sizes = f" - mean size {tuning['mean_size']:.3f}" + (
            f" ({tuning['mean_nonzero_size']:.3f} on the positions it took)" if _number(tuning.get("mean_nonzero_size")) else "")
    if not se_margin or se_margin <= 0:
        if served_score > margin:
            return False, f"served sizing {served_score:+.4f} beats the 0 of never betting{sizes}", margin
        return True, f"served sizing {served_score:+.4f} does not beat the 0 of never betting{sizes} - the row sits out", margin
    se = tuning.get("score_se")
    if not (_number(se) and se > 0):
        return True, (f"served sizing {served_score:+.4f} has no standard error ({'none' if se is None else repr(se)}), "
                      f"so its lead over the 0 of never betting cannot be measured{sizes} - the row sits out"), None
    floor = max(margin, se_margin * se)
    errors = "one standard error" if se_margin == 1 else f"{se_margin:g} standard errors"
    # the mean in standard errors: the score is mean - 1 SE (TuningScore's penalty), so mean / SE = score / SE + 1
    t = served_score / se + 1
    lead = (f"its mean is {abs(t):.2f} standard errors {'above' if t >= 0 else 'below'} 0; "
            f"it needs more than {floor / se + 1:.3g} above")
    if served_score > floor:
        return False, (f"served sizing {served_score:+.4f} (SE {se:.4f}) beats the 0 of never betting by more than "
                       f"{errors} of its own: {lead}{sizes}"), floor
    return True, (f"served sizing {served_score:+.4f} (SE {se:.4f}) does not beat the 0 of never betting by {errors} "
                  f"of its own: {lead}{sizes} - the row sits out"), floor


def position_study_name(dataset_name):
    return sranges.study_name(f"{dataset_name}-rl_position", STUDY_TAG)


def ticket_study_name(dataset_name):
    return sranges.study_name(f"{dataset_name}-{TICKET_STUDY_SUFFIX}", STUDY_TAG)


class _ProbeModel:
    """Stands in for the RL model while its knobs are read: every setter does nothing, the one after the last knob stops."""
    def __getattr__(self, name):
        return sranges.stop if name == "setMaxTrainSeconds" else (lambda *args, **kwargs: None)


def search_spaces():
    """
    {'': {game: [knob]}}: the RL Position knobs on a market game, the RL Ticket knobs on a lottery game, read from
    the objectives (src/SearchRanges.probe; the model, the scratch folder and the reporter are stubbed).
    """
    module = globals()
    names = ("RLPositionModel", "RLTicketModel", "clear_folder", "day_reporter")
    saved = {name: module[name] for name in names}
    module.update(RLPositionModel=_ProbeModel, RLTicketModel=_ProbeModel, clear_folder=lambda *a, **k: None,
                  day_reporter=lambda *a, **k: (lambda *x, **y: None))
    try:
        out = {}
        for game, cfg in GAME_CONFIG.items():
            if helpers.is_market_game(game):
                out[game] = sranges.probe(lambda trial: objective_rl_position(
                    trial, game, [], "/nonexistent", "/nonexistent", "/nonexistent", {}, 0, {}))
            else:
                out[game] = sranges.probe(lambda trial: objective_rl_ticket(
                    trial, game, cfg, [], "/nonexistent", "/nonexistent", None, [], 0))
        return {"": out}
    finally:
        module.update(saved)


def _skipped(result_file, studyName, dataset_name, reason):
    """A game this run cannot tune: the log line, and the result file says why (12 Nov 2026)."""
    print(f"Skipping {dataset_name}: {reason}")
    tres.safe_write_result(result_file, studyName, status="skipped", current=None, decision=None, reason=reason,
                           finishedAt=tres.now_iso())


def tune_position(dataset_name, path, policyDir, evaluationDayCount, n_trials, parallel, optunaDatabase, lockbox=None,
                  result_file=None):
    """
    One market game's position study, gated, written to bestParams_<market>.json. result_file (12 Nov 2026): the
    Hyperopts page's JSON file - running, per-trial progress, "current" per walked day, gate, done (or skipped /
    failed); None writes nothing. evaluationDayCount / n_trials None (2026-12-22): the game's own, from the tables
    in code (days_for, trials_for).
    """
    evaluationDayCount = days_for(dataset_name, evaluationDayCount)
    n_trials = trials_for(dataset_name, n_trials)
    studyName = position_study_name(dataset_name)
    tres.safe_write_result(result_file, studyName, tuner="rlticket", game=dataset_name, row=POSITION_ROW,
                           status="running", wanted=int(n_trials), days=int(evaluationDayCount), gate=bool(GATE_ENABLED),
                           varietyLine=None, startedAt=tres.now_iso(), current=None)
    try:
        _tune_position(dataset_name, path, policyDir, evaluationDayCount, n_trials, parallel, optunaDatabase, lockbox,
                       result_file, studyName)
    except Exception as e:
        tres.safe_write_result(result_file, studyName, status="failed", current=None, error=str(e)[:500])
        raise


def _tune_position(dataset_name, path, policyDir, evaluationDayCount, n_trials, parallel, optunaDatabase, lockbox,
                   result_file, studyName):
    historyDir = os.path.join(path, "data", "database", dataset_name)
    dataPath = os.path.join(path, "data", "trainingData", dataset_name)
    returns = RLPositionModel()._loadReturns(dataPath)
    evaluation_days = [e for e in load_evaluation_days(historyDir, evaluationDayCount)
                       if e[0].strftime("%Y-%m-%d") in returns]
    withheld, scored = scored_days(dataset_name, evaluation_days, lockbox)
    if scored < MIN_EVALUATION_DAYS:
        _skipped(result_file, studyName, dataset_name,
                 f"only {scored} day JSONs with rows, a result and a return"
                 f"{' outside the lockbox' if withheld else ''} (need at least {MIN_EVALUATION_DAYS})")
        return
    print(f"Evaluating the position model on {len(evaluation_days)} days "
          f"({evaluation_days[0][0].date()} .. {evaluation_days[-1][0].date()})"
          + (f", {scored} of them scored" if withheld else ""))
    jsonBestParamsFilePath = os.path.join(path, f"bestParams_{dataset_name}.json")
    existingData = {}
    if os.path.exists(jsonBestParamsFilePath):
        with open(jsonBestParamsFilePath, "r") as infile:
            existingData = json.load(infile)
    servedBefore = copy.deepcopy(existingData)   # what the decision changes, for the result file
    modelScores = existingData.get("modelScores")
    maxTrainSeconds = existingData.get("rlPositionMaxTrainSeconds", 60)
    plain = plain_rule_score(dataset_name, evaluation_days, returns, modelScores, lockbox)
    print(f"  plain rule (size 1 where the vote is up): {describe(plain)}")
    shutil.rmtree(policyDir, ignore_errors=True)
    # History (2026-12-22): a run asked to start fresh - or a row marked so on the Hyperopts page since this
    # study's trials - has the study archived and removed before it is opened
    sarchive.ensure(studyName, optunaDatabase, rule_history(HISTORY), tuner="rlticket", game=dataset_name, row="", tag=STUDY_TAG,
                    result_file=result_file)
    study = open_study(studyName, optunaDatabase, parallel=parallel)
    fail_stale_running_trials(study)
    drop_waiting(study)
    known_trials = {t.number for t in study.get_trials(deepcopy=False)}
    # the fixed design (2026-12-22): the same points every run, enqueued - the study's next trials are these
    enqueue_design(study, design_points(POSITION_DESIGN, n_trials, RANGES))
    objective = lambda trial: objective_rl_position(trial, dataset_name, evaluation_days, historyDir, dataPath,
                                                    policyDir, modelScores, maxTrainSeconds, returns, lockbox,
                                                    result_file=result_file, study_key=studyName)
    studyStart = time.time()
    run_study(studyName, optunaDatabase, objective, n_trials, parallel, known_trials, result_file)
    print(f"Study {studyName} finished in {time.time() - studyStart:.1f}s")
    study = open_study(studyName, optunaDatabase, parallel=parallel, quiet=True)
    timeout = len(evaluation_days) * (maxTrainSeconds + 5) + 120
    # no variety rule here: a sizing is not a ticket (TICKET_VARIETY's comment)
    outcome = challenge(study, known_trials, objective, existingData, make_defaults(RL_POSITION_DEFAULTS, existingData),
                        timeout_seconds=timeout, label=studyName,
                        margin=GATE_MARGIN, enabled=GATE_ENABLED, window_days=len(evaluation_days),
                        lockbox_withheld=withheld, se_margin=GATE_SE_MARGIN, revert_margin=GATE_REVERT_MARGIN,
                        evaluate=gate_evaluate(objective, timeout, studyName, result_file), row=POSITION_ROW)
    print(outcome["summary"])
    record = outcome["record"]
    record["plain_rule"] = attrs_for_trial(plain)
    if outcome["params"] is not None:
        existingData.update(outcome["params"])
    # The floor the gate itself does not know: a policy that never bets scores exactly 0, so the sit-out is a
    # fourth reference. When what the gate serves (the challenger, the default or the incumbent) does not beat
    # it clearly - by one standard error of its own score on top of the bound since 27 Oct 2026 (position_sit_out)
    # - the row is served sitting out - the tuned knobs are still written, so the policy they describe is what the
    # next run compares - and the record says so. Until 13 Oct 2026 the comment above promised this floor but
    # nothing applied it: the 10 Oct gate served sizings below 0 on crypto and shares.
    served_tuning = outcome.get("served_tuning") or {}
    sit_out, reason, floor = position_sit_out(outcome["served_score"], served_tuning, enabled=GATE_ENABLED,
                                              previous=existingData.get("rlPositionSitOut", False), margin=GATE_MARGIN)
    record["sit_out"] = bool(sit_out)
    record["sit_out_reason"] = reason
    # the score the served sizing had to beat (None: nothing compared), and its exposure - for the reader only
    record["sit_out_floor"] = floor
    record["sit_out_se_margin"] = SIT_OUT_SE_MARGIN
    record["served_mean_size"] = served_tuning.get("mean_size")
    record["served_mean_nonzero_size"] = served_tuning.get("mean_nonzero_size")
    existingData["rlPositionSitOut"] = bool(sit_out)
    print(f"  {dataset_name}-rl_position: {record['sit_out_reason']}")
    existingData.setdefault("tuningGate", {})[POSITION_ROW] = record
    # paper money is not a slot-hit vote weight: never in modelScores (the market rows' rule)
    existingData.get("modelScores", {}).pop(POSITION_ROW, None)
    with open(jsonBestParamsFilePath, "w+") as outfile:
        json.dump(existingData, outfile, indent=4)
    shutil.rmtree(policyDir, ignore_errors=True)

    if result_file:
        # "Apply this run's best": the challenger's knobs, and the sit-out its own score and spread would set
        # (position_sit_out on the challenger's side, as if the gate had served it)
        challengerParams = challenger_params(study, outcome)
        if challengerParams is not None:
            challengerParams["rlPositionSitOut"] = bool(position_sit_out(
                outcome.get("challenger"), record.get("challenger_tuning"), enabled=GATE_ENABLED,
                previous=servedBefore.get("rlPositionSitOut", False), margin=GATE_MARGIN)[0])
        write_done(result_file, studyName, study, known_trials, outcome, servedBefore, existingData, POSITION_ROW,
                   challengerParams)


def tune_ticket(dataset_name, game_cfg, path, policyDir, evaluationDayCount, n_trials, parallel, optunaDatabase,
                lockbox=None, variety_line=None, result_file=None):
    """
    One lottery game's RL ticket study, gated, written to bestParams_<game>.json (a function since 13 Oct 2026).
    variety_line (12 Nov 2026): the variety rule's line (None: off; main() passes one while TICKET_VARIETY);
    result_file: the Hyperopts page's JSON file - running, per-trial progress, "current" per walked day, gate, done
    (or skipped / failed); None writes nothing. evaluationDayCount / n_trials None (2026-12-22): the game's own,
    from the tables in code (days_for: 80 on keno and pick3, 40 elsewhere; trials_for: the design's four points).
    """
    evaluationDayCount = days_for(dataset_name, evaluationDayCount)
    n_trials = trials_for(dataset_name, n_trials)
    studyName = ticket_study_name(dataset_name)
    tres.safe_write_result(result_file, studyName, tuner="rlticket", game=dataset_name, row=TICKET_ROW,
                           status="running", wanted=int(n_trials), days=int(evaluationDayCount), gate=bool(GATE_ENABLED),
                           varietyLine=variety_line, startedAt=tres.now_iso(), current=None)
    try:
        _tune_ticket(dataset_name, game_cfg, path, policyDir, evaluationDayCount, n_trials, parallel, optunaDatabase,
                     lockbox, variety_line, result_file, studyName)
    except Exception as e:
        tres.safe_write_result(result_file, studyName, status="failed", current=None, error=str(e)[:500])
        raise


def _tune_ticket(dataset_name, game_cfg, path, policyDir, evaluationDayCount, n_trials, parallel, optunaDatabase,
                 lockbox, variety_line, result_file, studyName):
    historyDir = os.path.join(path, "data", "database", dataset_name)

    evaluation_days = load_evaluation_days(historyDir, evaluationDayCount)
    withheld, scored = scored_days(dataset_name, evaluation_days, lockbox)
    if scored < MIN_EVALUATION_DAYS:
        _skipped(result_file, studyName, dataset_name,
                 f"only {scored} day JSONs with both a currentPrediction and a realResult"
                 f"{' outside the lockbox' if withheld else ''} (need at least {MIN_EVALUATION_DAYS})")
        return
    print(f"Evaluating on {len(evaluation_days)} days "
          f"({evaluation_days[0][0].date()} .. {evaluation_days[-1][0].date()})"
          + (f", {scored} of them scored" if withheld else ""))

    jsonBestParamsFilePath = os.path.join(path, f"bestParams_{dataset_name}.json")
    existingData = {}
    if os.path.exists(jsonBestParamsFilePath):
        with open(jsonBestParamsFilePath, "r") as infile:
            existingData = json.load(infile)
    servedBefore = copy.deepcopy(existingData)   # what the decision changes, for the result file

    kenoSubsetSizes = get_keno_subset_sizes(dataset_name, existingData)
    if "keno" in dataset_name and not kenoSubsetSizes:
        # Without playable subset sizes every Keno day scores a
        # constant 0 (the 20-number main ticket has no payout), so
        # the study would just pick noise.
        _skipped(result_file, studyName, dataset_name, f"no use_5..use_10 subset sizes enabled in "
                                                       f"bestParams_{dataset_name}.json, nothing to score profit on")
        return

    # Same numberRange derivation as addRLTicketPrediction: the game's main
    # range from Helpers.MAIN_NUMBER_RANGES (get_unique_labels). Until
    # 2026-12-22 eurodreams was overridden to 1-40 here, because
    # get_unique_labels answered 1-50 for it; the table is corrected at the
    # source since, and the range the policy is tuned on is unchanged.
    dataPath = os.path.join(path, "data", "trainingData", dataset_name)
    mainLabels = helpers.get_unique_labels(dataPath)
    numberRange = (int(min(mainLabels)), int(max(mainLabels)))

    maxTrainSeconds = existingData.get("rlTicketMaxTrainSeconds", 60)

    # Scratch policy dirs of trials a killed run left behind.
    shutil.rmtree(policyDir, ignore_errors=True)

    # History (2026-12-22): as in _tune_position - archived and removed before it is opened when asked for
    sarchive.ensure(studyName, optunaDatabase, rule_history(HISTORY), tuner="rlticket", game=dataset_name, row="", tag=STUDY_TAG,
                    result_file=result_file)
    study = open_study(studyName, optunaDatabase, parallel=parallel)
    fail_stale_running_trials(study)
    drop_waiting(study)
    known_trials = {t.number for t in study.get_trials(deepcopy=False)}
    # the fixed design (2026-12-22): the same points every run, enqueued - the study's next trials are these
    enqueue_design(study, design_points(TICKET_DESIGN, n_trials, RANGES))

    objective = lambda trial, dataset_name=dataset_name, game_cfg=game_cfg, evaluation_days=evaluation_days, \
                       historyDir=historyDir, numberRange=numberRange, kenoSubsetSizes=kenoSubsetSizes, \
                       maxTrainSeconds=maxTrainSeconds: objective_rl_ticket(
        trial, dataset_name, game_cfg, evaluation_days, historyDir,
        policyDir, numberRange, kenoSubsetSizes, maxTrainSeconds, lockbox,
        variety_line=variety_line, result_file=result_file, study_key=studyName)

    studyStart = time.time()
    run_study(studyName, optunaDatabase, objective, n_trials, parallel, known_trials, result_file)
    print(f"Study {studyName} finished in {time.time() - studyStart:.1f}s")

    study = open_study(studyName, optunaDatabase, parallel=parallel, quiet=True)
    if not has_completed_trials(study):
        print(f"No completed trials for {studyName} (all pruned/failed) - keeping existing params")
        tres.safe_write_result(result_file, studyName, status="skipped", current=None, decision=None,
                               reason="no completed trials (all pruned/failed) - keeping existing params",
                               progress=tres.trial_progress(study.get_trials(deepcopy=False), known_trials),
                               finishedAt=tres.now_iso())
        return

    # The champion/challenger gate (src/TuningGate.py, since 13 Oct 2026 for the ticket studies too):
    # this run's best trial replaces the served knobs only if it beats them and the untuned ones,
    # both re-scored on this run's days with this objective, by one standard error of its own score
    # (GATE_SE_MARGIN, 27 Oct 2026); the untuned ones are served back when they score above the served
    # ones and the challenger did not clear them (GATE_REVERT_MARGIN). Until 13 Oct the study's all-time
    # best was written, ungated.
    # The variety rule (12 Nov 2026, TICKET_VARIETY) when a line is given.
    # A reference is scored like a trial - TICKET_SEEDS walk-forwards - so its budget is that many walks.
    timeout = len(TICKET_SEEDS) * len(evaluation_days) * (maxTrainSeconds + 5) + 120
    outcome = challenge(study, known_trials, objective, existingData,
                        make_defaults(RL_TICKET_DEFAULTS, existingData),
                        timeout_seconds=timeout, label=studyName,
                        margin=GATE_MARGIN, enabled=GATE_ENABLED, window_days=len(evaluation_days),
                        lockbox_withheld=withheld, se_margin=GATE_SE_MARGIN, revert_margin=GATE_REVERT_MARGIN,
                        evaluate=gate_evaluate(objective, timeout, studyName, result_file),
                        variety=variety_line is not None,
                        variety_rule=tres.variety_rule(variety_line, "draws") if variety_line is not None else None,
                        row=TICKET_ROW)
    print(outcome["summary"])
    existingData.setdefault("tuningGate", {})[TICKET_ROW] = outcome["record"]
    if outcome["params"] is not None:
        existingData.update(outcome["params"])

    with open(jsonBestParamsFilePath, "w+") as outfile:
        json.dump(existingData, outfile, indent=4)

    # Leave no half-trained trial policy behind (per-trial subdirs
    # included) - the next tool in runHyperopt.sh shares the
    # hyperOptCache tree.
    shutil.rmtree(policyDir, ignore_errors=True)
    write_done(result_file, studyName, study, known_trials, outcome, servedBefore, existingData, TICKET_ROW,
               challenger_params(study, outcome))


def objective_rl_ticket(trial, dataset_name, game_cfg, evaluation_days, historyDir,
                        policyDir, numberRange, kenoSubsetSizes, maxTrainSeconds, lockbox=None,
                        variety_line=None, result_file=None, study_key=None, seeds=None):
    """
    Honest walk-forward over the pipeline's own day JSONs: for each evaluation
    day D the model is trained with cutoffDate=D (so it only ever sees days
    strictly before D - the history rebuild's look-ahead guard: the files from the draw the ticket is for are hidden)
    and its emitted ticket is scored against D's realResult. A walk's score is
    the tuners' common lower-bound objective (rl_row_material, 13 Oct 2026;
    the plain mean per day before, which one straight or keno tier decided).
    A lockbox day is history to the days after it, but no ticket is made
    for it (26 Oct 2026).

    Every day is trained from zeros by the model's own rule (RLTicketModel.TRAINING_RULE, 2026-12-28), so a trial
    scores exactly the ticket its knobs would have served: the default is one walk on the served seed. With more
    `seeds` the trial value is the mean of one walk per seed, and seed_average makes the record - the score's
    standard error with the seed spread in it, the seed-averaged days as the per-day series the gate pairs
    (day_keys: the days' dates). The gate's references run through this function.

    variety_line (12 Nov 2026): the record also carries the draws variety fields of the row's main ticket on the
    scored days (TICKET_VARIETY's comment; pick3's in slot order, the others' as a set) - of the seed with the least
    variety; result_file / study_key: "current" per walked day (day_reporter), counted over all the seeds' walks.
    """
    is_pick3 = "pick3" in dataset_name
    is_keno = "keno" in dataset_name
    # the run's own search ranges (--ranges, --choices) over the lists held by default (HELD); a gate reference (a
    # FixedTrial: what is served, the defaults) is scored as it is, whatever the range or the list
    trial = sranges.RangedTrial(trial, run_ranges(HELD, RANGES))
    seeds = tuple(TICKET_SEEDS if seeds is None else seeds)

    # Pointed at the hyperopt cache, NEVER at data/models/rl_model, which holds
    # the record of production's newest policy.
    # Trials run in parallel processes (HyperoptRunner.optimize_study), so each
    # gets its own scratch policy dir - removed again at the end of the trial.
    policyDir = os.path.join(policyDir, f"trial_{os.getpid()}")

    # The default search of 2026-12-22 (FIXED_PARAMS' comment): the learning rate keeps its log range - its four
    # design points are TICKET_DESIGN - and epochs, samples per day and train days are a one-value range or a list
    # held to one value (HELD). The old box's z-scores: epochs +0.08 at 10 and +0.10 at 60 without a trend, samples
    # 0.00 / +0.01 / -0.02, train days -0.22 / +0.11 / -0.07.
    fixed = FIXED_PARAMS
    learningRate = trial.suggest_float('rlTicketLearningRate', 0.005, 0.2, log=True)
    epochs = trial.suggest_int('rlTicketEpochs', fixed['rlTicketEpochs'], fixed['rlTicketEpochs'], step=10)
    samplesPerDay = trial.suggest_categorical('rlTicketSamplesPerDay', [16, 32, 64])
    trainDays = trial.suggest_categorical('rlTicketTrainDays', [60, 120, 240])

    report = day_reporter(result_file, study_key, trial, len(evaluation_days) * len(seeds))
    records = []
    for seedNumber, seed in enumerate(seeds):
        clear_folder(policyDir)
        # Fresh instance per walk (rather than Predictor.py's module-level
        # singleton) so no internal state (_mainCount etc.) bleeds between them.
        rlTicket = RLTicketModel()
        rlTicket.setModelPath(policyDir)
        rlTicket.setLearningRate(learningRate)
        rlTicket.setEpochs(epochs)
        rlTicket.setSamplesPerDay(samplesPerDay)
        rlTicket.setTrainDays(trainDays)
        # Deliberately untuned and kept at the production cap: a high-epoch trial
        # must be scored as production would actually run it - truncated by the
        # wall clock - not as an uncapped idealization production never executes.
        rlTicket.setMaxTrainSeconds(maxTrainSeconds)
        # The default is the seed production serves (TICKET_SEEDS); how many policies are averaged and the pull to
        # zero stay the model's own.
        rlTicket.setSeed(seed)

        bets_by_day, hits_by_day, tickets = [], [], []
        # the scored days by name (their dates), for the per-day series the gate pairs (TuningScore, 2026-12-22)
        bet_days, hit_days = [], []
        for dayNumber, (fileDate, rows, realResult) in enumerate(evaluation_days, 1):
            if lockbox_covers(lockbox, fileDate):
                report(seedNumber * len(evaluation_days) + dayNumber)
                continue
            drawSize = derive_draw_size(rows, game_cfg["special_column_count"], game_cfg["draw_size"])
            gameConfig = {
                "numberRange": numberRange,
                "drawSize": drawSize,
                "kenoSubsetSizes": kenoSubsetSizes,
                "isPick3": is_pick3,
                "perPositionClasses": 10,
                # The cutoff makes training see only days strictly before D, even
                # though every later day JSON already sits on disk with its
                # realResult - without it the trial would be scored on data the
                # policy peeked at.
                "cutoffDate": fileDate,
            }
            rlRow = rlTicket.run(dataset_name, rows, historyDir, gameConfig)
            report(seedNumber * len(evaluation_days) + dayNumber)
            bets, hits = rl_row_material(rlRow, realResult, drawSize, is_pick3, is_keno)
            day = fileDate.strftime("%Y-%m-%d")
            bets_by_day.append(bets)
            bet_days.append(day)
            if hits is not None:
                hits_by_day.append(hits)
                hit_days.append(day)
            if variety_line is not None and not (is_keno and not bets):
                # the scored days' tickets (a keno day without a playable subset places no bet and is no scored day);
                # an empty row is a day without a ticket
                mainTicket = ((rlRow or {}).get("predictions") or [None])[0]
                tickets.append(None if not mainTicket else
                               ([int(n) for n in mainTicket] if is_pick3 else sorted(int(n) for n in mainTicket)))

        # the tuners' common objective: the lower confidence bound over the days of the capped profit per bet (keno,
        # above a fair ticket of each size), of the slot hits with the capped profit as a tie-breaker (pick3), or of
        # the hits (the other games) - one lucky payout counts as one good bet, not as the study's best trial
        tuning = score_bets_by_day(bets_by_day, hits_by_day, payout=is_keno, positional=is_pick3,
                                   keys={"bets": bet_days, "hits": hit_days},
                                   dates={day: day for day in bet_days})
        if variety_line is not None:
            tuning = {**tuning, **tres.variety_of_tickets(tickets, variety_line)}
        records.append(tuning)

    shutil.rmtree(policyDir, ignore_errors=True)
    tuning = seed_average(records)
    trial.set_user_attr("tuning", attrs_for_trial(tuning))
    print(f"Trial {trial.number}: {describe(tuning)}" + (
        f" | {tuning['seeds']} seeds: " + ", ".join("-" if v is None else f"{v:+.4f}" for v in tuning["seed_scores"])
        if tuning.get("seeds") else ""))
    return tuning["score"]


def _self_check():
    """
    The lockbox wiring (26 Oct 2026) with stub RL models, no policy trained and no database:
        python3 -c 'import HyperoptRLTicket; HyperoptRLTicket._self_check()'
    Twelve lotto days, the first four in the lockbox and each a perfect ticket: the model makes a ticket for the last
    eight only, and the score sees those (2026-12-28; the policy warm-started through the lockbox days until then).
    """
    import tempfile
    import warnings
    from src.Lockbox import parse

    box = parse({"from": "2026-01-01", "to": "2026-01-04"})
    perfect, wrong = [1, 2, 3, 4, 5, 6], [11, 12, 13, 14, 15, 16]
    days = [(datetime(2026, 1, d), [{"name": "Markov Model", "predictions": [perfect if d <= 4 else wrong]}],
             perfect + [40]) for d in range(1, 13)]
    assert scored_days("lotto", days, box) == (4, 8) and scored_days("lotto", days, None) == (0, 12)

    class StubTicket:
        """Plays the stored row's ticket and remembers the days it was run for."""
        walked = []
        def __getattr__(self, name):
            return lambda *args, **kwargs: None    # the setters
        def run(self, dataset_name, rows, historyDir, gameConfig):
            StubTicket.walked.append(gameConfig["cutoffDate"])
            return {"predictions": [rows[0]["predictions"][0]]}

    module = globals()
    saved = module["RLTicketModel"], module["RLPositionModel"]
    module["RLTicketModel"] = StubTicket
    verbosity = optuna.logging.get_verbosity()
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    try:
        with tempfile.TemporaryDirectory() as policyDir, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            def score(lockbox):
                StubTicket.walked = []
                trial = optuna.trial.FixedTrial(dict(RL_TICKET_DEFAULTS))
                value = objective_rl_ticket(trial, "lotto", GAME_CONFIG["lotto"], days, policyDir, policyDir,
                                            (1, 45), [], 60, lockbox)
                return value, trial.user_attrs["tuning"], list(StubTicket.walked)
            # a trial walks every day once, on the served seed (2026-12-28)
            value, tuning, walked = score(None)
            assert tuning["days"] == 12 and tuning["hits_mean"] == 2.0 and len(walked) == 12 * len(TICKET_SEEDS), tuning
            value, tuning, walked = score(box)
            assert tuning["days"] == 8 and tuning["hits_mean"] == 0.0 and value == 0.0, tuning
            assert walked == [d[0] for d in days[4:]] * len(TICKET_SEEDS), "no ticket is made for a lockbox day"

        # the position studies' plain rule, read against: a lockbox day pays nothing either way
        class StubPosition:
            k = 10
            def _voteTicket(self, rows, slots, modelScores, game):
                return rows[0]["predictions"][0]
        module["RLPositionModel"] = StubPosition
        market = [(datetime(2026, 1, d), [{"name": "Markov Model", "predictions": [[9, 9]]}], [9, 9]) for d in range(1, 13)]
        returns = {when.strftime("%Y-%m-%d"): [0.05, 0.05] if when.day <= 4 else [-0.01, -0.01] for when, _, _ in market}
        whole = plain_rule_score("crypto", market, returns, None)
        held = plain_rule_score("crypto", market, returns, None, box)
        assert whole["days"] == 12 and held["days"] == 8 and held["profit_per_bet"] < 0 < whole["profit_per_bet"], (whole, held)
    finally:
        module["RLTicketModel"], module["RLPositionModel"] = saved
        optuna.logging.set_verbosity(verbosity)
    _self_check_gate()
    _self_check_variety_and_result()
    _self_check_loader()
    _self_check_design()
    _self_check_served_rule()
    print("HyperoptRLTicket self-check OK: the lockbox days are history (the policy trains on them) but never "
          "scored - not by a ticket trial, not by the position studies' plain rule; the gates take one standard error "
          "and revert without a margin; the position row sits out unless its sizing's mean is over two standard errors "
          "above 0 - every market of 24 Oct; a policy stuck on one ticket is input-blind and never written, a sizing "
          "carries no variety fields; the result file goes running -> done with what the decision wrote; the default "
          "search is a fixed design - the same points on every run, a trial the served rule itself (from zeros every "
          "day, the served seed), a served value outside a narrowed list still scored by the gate, a "
          "study from before the design archived and started fresh once, a design point stopped under memory "
          "pressure run again instead of a sampled trial")


def _self_check_served_rule():
    """
    2026-12-28: a trial and a gate reference score the ticket and the sizes production would have served - for every
    walked day the same as a model of its own with the same knobs set, as Predictor.py sets them, and nothing else
    (its own seed, no day walked before). Until then a trial was the mean of three seeds, each a policy warm-started
    through its walk, and production another one, unseeded.
    """
    import contextlib
    import io
    import tempfile
    import numpy as np

    rng = np.random.default_rng(3)
    ticket = lambda: [int(n) for n in rng.choice(np.arange(1, 46), 6, replace=False)]
    lotto = [(datetime(2026, 2, d), [{"name": f"Voter {v}", "predictions": [ticket()]} for v in range(5)], ticket() + [45])
             for d in range(1, 21)]
    market = [(datetime(2026, 2, d), [{"name": n, "predictions": [[int(b) for b in rng.integers(0, 10, 3)]]} for n in ("Markov Model", "XGBoost Model")],
               [int(b) for b in rng.integers(0, 10, 3)]) for d in range(1, 21)]
    returns = {when.strftime("%Y-%m-%d"): [float(r) for r in rng.normal(0.01, 0.1, 3)] for when, _, _ in market}
    module = globals()
    saved = module["RLTicketModel"], module["RLPositionModel"]
    scored = []

    def recorded(base):
        class Recorded(base):
            def run(self, *args):
                row = super().run(*args)
                scored.append(row)
                return row
        return Recorded
    try:
        with tempfile.TemporaryDirectory() as root, contextlib.redirect_stdout(io.StringIO()):
            for folder, days in (("lotto", lotto), ("cryptoweek", market)):
                os.makedirs(os.path.join(root, folder))
                for when, rows, real in days:
                    with open(os.path.join(root, folder, f"{when.year}-{when.month}-{when.day}.json"), "w") as handle:
                        json.dump({"currentPrediction": rows, "realResult": real}, handle)
            module["RLTicketModel"], module["RLPositionModel"] = recorded(saved[0]), recorded(saved[1])
            objective_rl_ticket(optuna.trial.FixedTrial(dict(RL_TICKET_DEFAULTS)), "lotto", GAME_CONFIG["lotto"], lotto[-3:],
                                os.path.join(root, "lotto"), os.path.join(root, "policy"), (1, 45), [], 60)
            tickets = [row["predictions"] for row in scored]
            scored.clear()
            objective_rl_position(optuna.trial.FixedTrial(dict(RL_POSITION_DEFAULTS)), "cryptoweek", market[-3:],
                                  os.path.join(root, "cryptoweek"), root, os.path.join(root, "policy"), {}, 60, returns)
            sizes = [row["positions"] for row in scored]
            served = []
            for when, rows, _ in reversed(lotto[-3:]):
                model = saved[0]()
                model.setModelPath(os.path.join(root, "served"))
                model.setLearningRate(0.05); model.setEpochs(30); model.setSamplesPerDay(32); model.setTrainDays(120)
                served.insert(0, model.run("lotto", rows, os.path.join(root, "lotto"),
                                           {"numberRange": (1, 45), "drawSize": 6, "isPick3": False, "cutoffDate": when})["predictions"])
            assert tickets == served and len({tuple(t[0]) for t in tickets}) > 1, (tickets, served)
            served = []
            for when, rows, _ in reversed(market[-3:]):
                model = saved[1]()
                model.setModelPath(os.path.join(root, "served"))
                model.setLearningRate(0.05); model.setEpochs(30); model.setSamplesPerDay(16); model.setTrainDays(120)
                served.insert(0, model.run("cryptoweek", rows, os.path.join(root, "cryptoweek"), root,
                                           {"cutoffDate": when, "returns": returns})["positions"])
            assert sizes == served and any(any(day) for day in sizes), (sizes, served)
    finally:
        module["RLTicketModel"], module["RLPositionModel"] = saved


def _self_check_design():
    """
    The default search of 2026-12-22 (FIXED_PARAMS' comment), with stub RL models on a scratch root:
    - the tables: days and trials per game, -d and -t over them; the design's points are the same list on every
      call, cut by -t and by a run's own ranges;
    - seed_average: seeds that score alike give the one-seed standard error, seeds that disagree from day to day
      shrink the day part and add the seed part, seeds on other days fall back to the mean of their standard errors;
    - a ticket trial is one walk on the served seed; with more seeds the mean of their walks;
    - the gate: a served value outside a narrowed list or range is scored as it is (in the code, a narrowed list
      raises in the gate's FixedTrial);
    - three runs of tune_ticket: a study from before the design (its trials on the old lists, which refuse the held
      ones) is archived and started fresh even when asked to continue; a default run starts fresh again and scores
      the same four points; a continued run fails the point a killed run left waiting and samples a fifth trial
      behind the design, inside the range. The gate counts the trials it chose among and pairs them by day;
    - a design point the runner stopped under memory pressure is put back in the queue (requeue_stopped), at most
      REQUEUE_LIMIT times, not one that ran out of its time budget - and through the runner itself: the point is
      the run's next trial again, nothing is sampled in its place.
    """
    import contextlib
    import glob
    import io
    import tempfile
    import warnings

    # 1. the tables and the design
    assert [days_for(g) for g in ("keno", "pick3", "lotto", "euromillions", "eurodreams", "vikinglotto", "crypto",
                                  "shares", "cryptoweek", "sharesweek")] == [80, 80, 40, 40, 40, 40, 40, 40, 40, 40]
    assert days_for("keno", 25) == 25 and days_for("lotto", 25) == 25, "-d overrides the table"
    assert [trials_for(g) for g in ("lotto", "keno", "crypto", "sharesweek")] == [4, 4, 3, 3] and trials_for("lotto", 9) == 9
    rates = lambda points, key="rlTicketLearningRate": [p[key] for p in points]
    assert rates(design_points(TICKET_DESIGN)) == [0.01, 0.03, 0.08, 0.2] == rates(design_points(TICKET_DESIGN)), "the same points on every call"
    assert rates(design_points(TICKET_DESIGN, 2)) == [0.01, 0.03] and design_points(TICKET_DESIGN, 0) == []
    assert rates(design_points(TICKET_DESIGN, 9, {"rlTicketLearningRate": (0.02, 0.1)})) == [0.03, 0.08], "a run's own range leaves the points outside it out"
    assert rates(design_points(POSITION_DESIGN), "rlPositionLearningRate") == [0.02, 0.05, 0.1]
    assert all(POSITION_LEARNING_RATE[0] <= r <= POSITION_LEARNING_RATE[1] for r in rates(POSITION_DESIGN, "rlPositionLearningRate"))
    defaults = {**RL_TICKET_DEFAULTS, **RL_POSITION_DEFAULTS}
    assert all(FIXED_PARAMS[key] == defaults[key] for key in FIXED_PARAMS), "every fixed knob is fixed at what Predictor serves untuned"
    assert set(HELD) <= set(FIXED_PARAMS) and all(HELD[key].has(FIXED_PARAMS[key]) and len(HELD[key]) == 1 for key in HELD)
    # the run's history: fresh at this moment's stamp by default; kept with --continue-history, but never from before
    # the design; a later stamp the run or the page asked for counts as it did
    at = datetime(2027, 1, 9, 2, 0, 0, tzinfo=timezone.utc)
    assert HISTORY is None and sarchive.STAMP.match(DESIGN_STAMP) and DESIGN_STAMP < sarchive.stamp_now(at)
    assert run_history(None, now=at) == {"": "20270109T020000Z"} and run_history(None, True) == {"": DESIGN_STAMP}
    assert run_history({"": "20270201T000000Z", "x": "20260101T000000Z"}, True, at) == {"": "20270201T000000Z", "x": "20260101T000000Z"}
    assert run_history({"": "20260101T000000Z"}, True) == {"": DESIGN_STAMP}, "an older stamp of the run does not undo the design's"
    # ... and never from before the training rule of 2026-12-28; no history asked for stays none, a row's own stamp stays
    assert rule_history(None) is None and rule_history({"": DESIGN_STAMP, "x": "1"}) == {"": RULE_STAMP, "x": "1"}
    assert rule_history(run_history(None, now=at)) == {"": "20270109T020000Z"}
    # the row's caveat on a market without a gate and this tuner name the same markets
    assert set(GATED_MARKETS) == {game for game, cfg in GAME_CONFIG.items() if cfg.get("position")}
    spaces = search_spaces()[""]
    knobs = {k["key"]: k for k in spaces["lotto"]}
    assert (knobs["rlTicketLearningRate"]["low"], knobs["rlTicketLearningRate"]["high"], knobs["rlTicketLearningRate"]["log"]) == (0.005, 0.2, True)
    assert knobs["rlTicketEpochs"]["low"] == knobs["rlTicketEpochs"]["high"] == 30 and knobs["rlTicketSamplesPerDay"]["choices"] == [32] \
        and knobs["rlTicketTrainDays"]["choices"] == [120], knobs
    knobs = {k["key"]: k for k in spaces["crypto"]}
    assert (knobs["rlPositionLearningRate"]["low"], knobs["rlPositionLearningRate"]["high"]) == POSITION_LEARNING_RATE \
        and knobs["rlPositionRiskAversion"]["low"] == knobs["rlPositionRiskAversion"]["high"] == 0.1 \
        and knobs["rlPositionSamplesPerDay"]["choices"] == [16] and knobs["rlPositionTrainDays"]["choices"] == [120], knobs

    # 2. seed_average
    def day_se_of(values):
        centre = sum(values) / len(values)
        return math.sqrt(sum((v - centre) ** 2 for v in values) / (len(values) - 1)) / math.sqrt(len(values))
    zigzag = [0.0, 2.0, 0.0, 2.0]
    names = ["2026-03-01", "2026-03-02", "2026-03-03", "2026-03-04"]

    def seed(values=zigzag, keys=names, **fields):
        return {"score": 1.0 - day_se_of(values), "score_se": day_se_of(values), "kind": "hits", "days": 4, "hits_mean": 1.0,
                **day_series(keys, values, keys), **fields}
    one = seed()
    assert seed_average([one]) == one, "one seed: the record as it always was"
    alike = seed_average([one, seed(), seed()])
    assert alike["score"] == one["score"] and abs(alike["score_se"] - one["score_se"]) < 1e-12 and alike["seed_sd"] == 0.0 \
        and alike["seeds"] == 3 and alike["day_values"] == zigzag and alike["day_keys"] == names == alike["day_dates"] \
        and alike["se_basis"] == "seed-averaged days", alike
    # seeds that disagree from day to day: the averaged days are flat (day part 0), the seeds' scores 0.9 / 1.2 / 1.5
    # spread 0.3, and 0.3 / sqrt(3) is what is left of that in their mean
    spread = seed_average([seed(score=0.9), seed(zigzag[::-1], score=1.2), seed([1.0] * 4, score=1.5, hits_mean=2.0)])
    assert abs(spread["score"] - 1.2) < 1e-12 and spread["day_se"] == 0.0 and abs(spread["seed_sd"] - 0.3) < 1e-12 \
        and abs(spread["score_se"] - 0.3 / math.sqrt(3)) < 1e-12 and spread["day_values"] == [1.0] * 4 \
        and abs(spread["hits_mean"] - 4.0 / 3) < 1e-12 and spread["days"] == 4 and spread["kind"] == "hits", spread
    assert spread["score_se"] < one["score_se"], "three seeds that disagree by day are surer than one of them"
    # both parts: the same seed scores on days that agree - the day part is the one-seed standard error again
    both = seed_average([seed(score=0.9), seed(score=1.2), seed(score=1.5)])
    assert abs(both["score_se"] - math.sqrt(one["score_se"] ** 2 + 0.09 / 3)) < 1e-12 and both["score_se"] > one["score_se"], both
    # seeds that scored other days: the mean of their standard errors stands in for the day part (an upper bound),
    # and there is no series to pair
    other = seed_average([seed(score_se=0.2), seed(keys=names[1:] + ["2026-03-05"], score_se=0.4)])
    assert other["se_basis"] == "mean of the seeds' standard errors" and abs(other["day_se"] - 0.3) < 1e-12 \
        and not any(key in other for key in SERIES_KEYS), other
    unscored = seed_average([seed(), seed(score=float("-inf"))])
    assert unscored["score"] == float("-inf") and unscored["score_se"] is None, "a seed without a score: the trial has none"
    stuck = seed_average([seed(input_blind=False, same_ticket_mean=0.2, tickets=4, distinct_tickets=4),
                          seed(input_blind=True, same_ticket_mean=1.0, tickets=4, distinct_tickets=1)])
    assert stuck["input_blind"] is True and stuck["same_ticket_mean"] == 1.0 and stuck["distinct_tickets"] == 1, stuck

    # 3. a ticket trial: the mean of its seeds' walks
    perfect, wrong = [1, 2, 3, 4, 5, 6], [11, 12, 13, 14, 15, 16]
    days = [(datetime(2026, 3, d), [{"name": "Markov Model", "predictions": [wrong]}], perfect + [40]) for d in range(1, 13)]

    def stub_hits(rate, seed, day):
        return (day * (seed % 7 + 2) + int(round(rate * 100)) * 3 + seed) % 5

    class StubTicket:
        """Hits by learning rate, seed and day; a perfect ticket at 64 samples per day, a value no trial is given."""
        walks = []

        def __init__(self):
            self.knobs = {}
            StubTicket.walks.append(self.knobs)

        def __getattr__(self, name):
            if name.startswith("set"):
                return lambda value, name=name: self.knobs.__setitem__(name[3:], value)
            raise AttributeError(name)

        def run(self, dataset_name, rows, historyDir, gameConfig):
            hits = 6 if self.knobs["SamplesPerDay"] == 64 else stub_hits(self.knobs["LearningRate"], self.knobs["Seed"], gameConfig["cutoffDate"].day)
            return {"predictions": [perfect[:hits] + wrong[:6 - hits]]}

    class StubPosition:
        made = []

        def __init__(self):
            self.knobs = {}
            StubPosition.made.append(self.knobs)

        def __getattr__(self, name):
            if name.startswith("set"):
                return lambda value, name=name: self.knobs.__setitem__(name[3:], value)
            raise AttributeError(name)

    module = globals()
    saved = module["RLTicketModel"], module["RLPositionModel"], module["HISTORY"]
    module["RLTicketModel"], module["RLPositionModel"] = StubTicket, StubPosition
    verbosity = optuna.logging.get_verbosity()
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    served = {"rlTicketLearningRate": 0.004, "rlTicketEpochs": 60, "rlTicketSamplesPerDay": 64, "rlTicketTrainDays": 240}
    try:
        with tempfile.TemporaryDirectory() as policyDir, warnings.catch_warnings():
            warnings.simplefilter("ignore")

            def score(params, **kwargs):
                StubTicket.walks = []
                trial = optuna.trial.FixedTrial(dict(params))
                with contextlib.redirect_stdout(io.StringIO()):
                    value = objective_rl_ticket(trial, "lotto", GAME_CONFIG["lotto"], days, policyDir, policyDir, (1, 45), [], 60, **kwargs)
                return value, trial.user_attrs["tuning"], list(StubTicket.walks)

            asked = (42, 43, 44)
            value, tuning, walks = score(RL_TICKET_DEFAULTS, seeds=asked)
            by_seed = [[float(stub_hits(0.05, seed, d)) for d in range(1, 13)] for seed in asked]
            seed_scores = [score_bets_by_day([], hits, payout=False)["score"] for hits in by_seed]
            by_day = [sum(hits[d] for hits in by_seed) / 3 for d in range(12)]
            centre = sum(seed_scores) / 3
            seed_sd = math.sqrt(sum((v - centre) ** 2 for v in seed_scores) / 2)
            assert [w["Seed"] for w in walks] == list(asked) and len(walks) == 3, walks
            assert tuning["seeds"] == 3 and tuning["seed_scores"] == seed_scores and len(set(seed_scores)) > 1, tuning
            assert abs(value - centre) < 1e-12 and value == tuning["score"], tuning
            assert max(abs(a - b) for a, b in zip(tuning["day_values"], by_day)) < 1e-6 and len(tuning["day_values"]) == 12 \
                and tuning["day_keys"] == [d[0].strftime("%Y-%m-%d") for d in days] == tuning["day_dates"], tuning
            assert abs(tuning["score_se"] - math.sqrt(day_se_of(by_day) ** 2 + seed_sd ** 2 / 3)) < 1e-6 and seed_sd > 0, tuning
            # the default: one walk on the served seed, nothing of the seeds in the record
            value, single, walks = score(RL_TICKET_DEFAULTS)
            assert TICKET_SEEDS == (SERVED_SEED,) == (42,) and walks[0]["Seed"] == SERVED_SEED
            assert value == seed_scores[0] and "seeds" not in single and len(walks) == 1 \
                and abs(single["score_se"] - day_se_of(by_seed[0])) < 1e-12 and single["score_se"] != tuning["score_se"], single

            # 4. the gate's reference: what is served, outside the held lists and the one-value range, scored as it is
            value, tuning, walks = score(served)
            assert value == 6.0 and tuning["hits_mean"] == 6.0 and len(walks) == 1, tuning
            assert all((w["LearningRate"], w["Epochs"], w["SamplesPerDay"], w["TrainDays"]) == (0.004, 60, 64, 240) for w in walks), walks
            try:
                optuna.trial.FixedTrial({"rlTicketSamplesPerDay": 64}).suggest_categorical("rlTicketSamplesPerDay", [32])
                raise AssertionError("a list narrowed in the code scores a served value outside it?")
            except ValueError:
                pass   # why the lists keep their values in the suggest call and are held through the --choices path
            # the position objective: the same, and a trial is given the fixed knobs around its design point
            StubPosition.made = []
            off = {"rlPositionLearningRate": 0.2, "rlPositionEpochs": 60, "rlPositionSamplesPerDay": 32,
                   "rlPositionTrainDays": 240, "rlPositionRiskAversion": 0.4}
            with contextlib.redirect_stdout(io.StringIO()):
                objective_rl_position(optuna.trial.FixedTrial(dict(off)), "crypto", [], policyDir, policyDir, policyDir, {}, 60, {})
                study = optuna.create_study(direction="maximize")
                enqueue_design(study, design_points(POSITION_DESIGN, 1))

                def knobs_only(t):
                    objective_rl_position(t, "crypto", [], policyDir, policyDir, policyDir, {}, 60, {})   # no days: -inf
                    return 0.0
                study.optimize(knobs_only, n_trials=1)
            assert (StubPosition.made[0]["LearningRate"], StubPosition.made[0]["RiskAversion"], StubPosition.made[0]["SamplesPerDay"]) == (0.2, 0.4, 32), StubPosition.made
            assert study.trials[0].params == {"rlPositionLearningRate": 0.02, "rlPositionEpochs": 30, "rlPositionSamplesPerDay": 16,
                                              "rlPositionTrainDays": 120, "rlPositionRiskAversion": 0.1}, study.trials[0].params

        # 5. three runs on a scratch root
        with tempfile.TemporaryDirectory() as root, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            historyDir = os.path.join(root, "data", "database", "lotto")
            os.makedirs(historyDir)
            for when, rows, real in days:
                with open(os.path.join(historyDir, f"{when.year}-{when.month}-{when.day}.json"), "w") as handle:
                    json.dump({"currentPrediction": rows, "realResult": real}, handle)
            with open(os.path.join(root, "bestParams_lotto.json"), "w") as handle:
                json.dump(served, handle)
            url = f"sqlite:///{os.path.join(root, 'db.sqlite3')}"
            name = ticket_study_name("lotto")
            # a study from before the design: its trials are on the old lists, and it refuses a list held to one value
            before = open_study(name, url, quiet=True)
            before.optimize(lambda t: float(t.suggest_categorical("rlTicketSamplesPerDay", [16, 32, 64])), n_trials=1)
            try:
                before.optimize(lambda t: float(t.suggest_categorical("rlTicketSamplesPerDay", [32])), n_trials=1)
                raise AssertionError("a stored study takes a narrowed list?")
            except ValueError:
                pass
            del before

            def run(n_trials, resultName, history):
                module["HISTORY"] = history
                resultPath = os.path.join(root, "results", resultName)
                with contextlib.redirect_stdout(io.StringIO()):
                    tune_ticket("lotto", GAME_CONFIG["lotto"], root, os.path.join(root, "policy"), None, n_trials, 4, url,
                                result_file=resultPath)
                with open(resultPath) as handle:
                    entry = json.load(handle)["studies"][name]
                study = open_study(name, url, quiet=True)
                return entry, study, sorted(study.get_trials(deepcopy=False), key=lambda t: t.number)

            archived = lambda: sorted(glob.glob(os.path.join(root, "data", "hyperoptArchive", f"{name}-*.json.gz")))
            # the first run, asked to continue (--continue-history): the study is from before the design, so it is
            # archived and started fresh all the same
            entry, study, trials = run(None, "first.json", run_history(None, True))
            assert len(archived()) == 1 and sarchive.read_archive(archived()[0])["trialCount"] == 2, archived()
            assert study.user_attrs.get(sarchive.ATTR) == RULE_STAMP > DESIGN_STAMP and entry["history"]["archivedTrials"] == 2, entry.get("history")
            assert entry["status"] == "done" and entry["wanted"] == 4 and entry["days"] == 40, entry
            assert [t.state.name for t in trials] == ["COMPLETE"] * 4, [t.state.name for t in trials]
            first = [(t.params, t.value) for t in trials]
            assert [p["rlTicketLearningRate"] for p, _ in first] == [0.01, 0.03, 0.08, 0.2], first
            assert all((p["rlTicketEpochs"], p["rlTicketSamplesPerDay"], p["rlTicketTrainDays"]) == (30, 32, 120) for p, _ in first), first
            assert all("seeds" not in t.user_attrs["tuning"] and len(t.user_attrs["tuning"]["day_values"]) == 12 for t in trials)
            assert [t.user_attrs["design"] for t in trials] == [{"point": i, "of": 4} for i in range(4)]
            # the gate scored what is served (64 samples a day: the stub's perfect ticket), and it stays;
            # the challenger is the best of the four points it counted, paired with the references day by day
            record = entry["record"]
            assert record["incumbent"] == 6.0 and record["decision"] == "kept" and record["run_trials"] == 4, record
            assert record["n_trials"] == 4 and record["margins"]["incumbent"]["basis"] == "paired" \
                and record["margins"]["incumbent"]["days"] == 12 and "day_values" not in record["challenger_tuning"], record
            with open(os.path.join(root, "bestParams_lotto.json")) as handle:
                assert {k: v for k, v in json.load(handle).items() if k != "tuningGate"} == served

            # the second run, the default: fresh again - the first run's four trials are archived, the same four
            # points are scored, and on the same days they score the same
            del study
            later = run_history(None)
            assert later[""] > DESIGN_STAMP
            entry, study, trials = run(None, "second.json", later)
            assert len(archived()) == 2 and entry["history"]["archivedTrials"] == 4 and study.user_attrs.get(sarchive.ATTR) == later[""], entry.get("history")
            assert [(t.params, t.value) for t in trials] == first, "the same four points on every run, scored the same on the same days"

            # the third run continues (--continue-history) behind a point a killed run left waiting, five trials asked for
            study.enqueue_trial({"rlTicketLearningRate": 0.15})
            del study
            entry, study, trials = run(5, "third.json", run_history(None, True))
            assert len(archived()) == 2 and "history" not in entry and study.user_attrs.get(sarchive.ATTR) == later[""], "a study from after the design continues"
            assert len(trials) == 10 and trials[4].state.name == "FAIL" and trials[4].params == {}, "the waiting point of the earlier run is failed, not run"
            assert [(t.params, t.value) for t in trials[5:9]] == first, "the design's points again"
            extra = trials[9]
            assert extra.state.name == "COMPLETE" and 0.005 <= extra.params["rlTicketLearningRate"] <= 0.2 \
                and extra.params["rlTicketSamplesPerDay"] == 32 and "design" not in extra.user_attrs \
                and entry["wanted"] == 5 and entry["record"]["run_trials"] == 5 and entry["record"]["n_trials"] == 5, extra.params

        # 6. a design point the runner stopped under memory pressure is the run's next trial again (2026-12-23)
        with tempfile.TemporaryDirectory() as root, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            url = f"sqlite:///{os.path.join(root, 'db.sqlite3')}"
            states = optuna.trial.TrialState
            suggest = lambda t: t.suggest_float("rlTicketLearningRate", 0.005, 0.2, log=True)
            study = open_study("requeue", url, quiet=True)
            study.optimize(suggest, n_trials=1)                                 # a trial of an earlier run
            known = {t.number for t in study.get_trials(deepcopy=False)}
            said = io.StringIO()
            with contextlib.redirect_stdout(said):
                enqueue_design(study, design_points(TICKET_DESIGN, 3))
                asked = [study.ask() for _ in range(3)]
                assert [suggest(t) for t in asked] == [0.01, 0.03, 0.08]
                study.tell(asked[0], 1.0)                                       # scored
                study.tell(asked[1], state=states.PRUNED)                       # stopped under memory pressure
                study._storage.set_trial_user_attr(asked[2]._trial_id, "timeout", True)
                study.tell(asked[2], state=states.PRUNED)                       # out of its time budget: evaluated
                assert requeue_stopped("requeue", url, known) == 1 and requeue_stopped("requeue", url, known) == 0, "once, while it waits"
                waiting = study.get_trials(deepcopy=False, states=(states.WAITING,))
                assert len(waiting) == 1 and waiting[0].system_attrs["fixed_params"] == {"rlTicketLearningRate": 0.03} \
                    and waiting[0].user_attrs["design"] == {"point": 1, "of": 3, "again": 1}, waiting
                # stopped again and again: put back REQUEUE_LIMIT times, then left alone
                study.tell(study.ask(), state=states.PRUNED)
                assert requeue_stopped("requeue", url, known) == 1
                study.tell(study.ask(), state=states.PRUNED)
                assert requeue_stopped("requeue", url, known) == 0 and REQUEUE_LIMIT == 2
                assert requeue_stopped("requeue", url, set(range(99))) == 0, "an earlier run's trials are not this run's"
            assert "design point 1 (rlTicketLearningRate 0.03) was stopped under memory pressure" in said.getvalue(), said.getvalue()

            # through the runner: two points side by side, the memory reading drops once while the second runs - it
            # is stopped, put back and scored; the run ends on its two points, nothing sampled
            import src.HyperoptRunner as runner
            lowOnce, firstTry = os.path.join(root, "low"), os.path.join(root, "first")

            def objective(trial):
                rate = suggest(trial)
                if rate == 0.03 and not os.path.exists(firstTry):
                    open(firstTry, "w").close()
                    open(lowOnce, "w").close()
                    time.sleep(60)                                              # stopped long before
                time.sleep(14 if rate == 0.01 else 0.2)
                return rate

            def reading():
                if os.path.exists(lowOnce):
                    os.remove(lowOnce)
                    return 0.5
                return 64.0

            savedReading = runner.available_memory_gb
            runner.available_memory_gb = reading
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    enqueue_design(open_study("pressure", url, quiet=True), design_points(TICKET_DESIGN, 2))
                    run_study("pressure", url, objective, 2, 2, set(), None)
            finally:
                runner.available_memory_gb = savedReading
            trials = sorted(open_study("pressure", url, quiet=True).get_trials(deepcopy=False), key=lambda t: t.number)
            assert [(t.state.name, t.params.get("rlTicketLearningRate")) for t in trials] == \
                [("COMPLETE", 0.01), ("PRUNED", 0.03), ("COMPLETE", 0.03)], [(t.state.name, t.params) for t in trials]
            assert trials[2].user_attrs["design"] == {"point": 1, "of": 2, "again": 1}, trials[2].user_attrs
    finally:
        module["RLTicketModel"], module["RLPositionModel"], module["HISTORY"] = saved
        optuna.logging.set_verbosity(verbosity)


def _self_check_loader():
    """
    21 Dec 2026: the evaluation days carry the rows Predictor.py hands the RL step live - the stored RL rows, the
    variant rows and the Council rows are dropped, so a trial decodes from the same voters production serves with.
    Before the fix the day's own 'RL Ticket Model' row and the variant row were among the trial's decode rows.
    """
    import tempfile
    rows = [{"name": "Markov Model", "predictions": [[1, 2, 3, 4, 5, 6]]},
            {"name": TICKET_ROW, "predictions": [[7, 8, 9, 10, 11, 12]]},
            {"name": POSITION_ROW, "predictions": [[1, 2]]},
            {"name": "Markov Model · Sampled", "predictions": [[13, 14, 15, 16, 17, 18]]},
            {"name": "Council (draws): qwen", "predictions": [[19, 20, 21, 22, 23, 24]]}]
    with tempfile.TemporaryDirectory() as historyDir:
        with open(os.path.join(historyDir, "2026-2-1.json"), "w") as handle:
            json.dump({"currentPrediction": rows, "realResult": [1, 2, 3, 4, 5, 6, 40]}, handle)
        loaded = load_evaluation_days(historyDir, 10)
    assert [[r["name"] for r in day_rows] for _, day_rows, _ in loaded] == [["Markov Model"]], loaded


def _self_check_variety_and_result():
    """
    The variety rule and the result file (12 Nov 2026), with stub RL models on scratch roots (two trials, one at a
    time, in a scratch Optuna database):
    - objective_rl_ticket: a policy that plays the same ticket every day is input-blind, one that plays the day's
      stored row is not, and without a line there are no variety fields;
    - tune_ticket with a result file: running -> done with the record, the rows and what the decision wrote; the stuck
      policy's run is "kept" with nothing written; too few days is "skipped";
    - tune_position with a result file: done, the record carries no input_blind, challengerParams (when offered)
      carries the sit-out its own score would set.
    """
    import contextlib
    import io
    import tempfile
    import warnings
    import numpy as np

    rng = np.random.RandomState(11)
    ticket = lambda: sorted(int(n) for n in rng.choice(np.arange(1, 46), 6, replace=False))
    days = [(datetime(2026, 2, d), [{"name": "Markov Model", "predictions": [ticket()]}], ticket() + [40]) for d in range(1, 13)]

    class StubTicket:
        """Plays the day's stored ticket, or (stuck) the same ticket every day."""
        stuck = False

        def __getattr__(self, name):
            return lambda *args, **kwargs: None    # the setters

        def run(self, dataset_name, rows, historyDir, gameConfig):
            return {"predictions": [[1, 2, 3, 4, 5, 6] if StubTicket.stuck else rows[0]["predictions"][0]]}

    class StubPosition:
        """Sizes 0.5 on every instrument; the vote's ticket is the stored row's."""
        k = 10

        def __getattr__(self, name):
            return lambda *args, **kwargs: None

        def _loadReturns(self, dataPath):
            return {when.strftime("%Y-%m-%d"): [float(r) for r in rng.normal(0, 0.02, 2)] for when, _, _ in market}

        def _voteTicket(self, rows, slots, modelScores, game):
            return rows[0]["predictions"][0]

        def run(self, dataset_name, rows, historyDir, dataPath, config):
            return {"positions": [0.5, 0.5]}

    market = [(datetime(2026, 2, d), [{"name": "Markov Model", "predictions": [[int(rng.randint(10)), int(rng.randint(10))]]}],
               [1, 2]) for d in range(1, 13)]

    def write_days(root, game, entries):
        historyDir = os.path.join(root, "data", "database", game)
        os.makedirs(historyDir)
        for when, rows, real in entries:
            with open(os.path.join(historyDir, f"{when.year}-{when.month}-{when.day}.json"), "w") as handle:
                json.dump({"currentPrediction": rows, "realResult": real}, handle)

    module = globals()
    saved = module["RLTicketModel"], module["RLPositionModel"], module["GATE_SE_MARGIN"]
    module["RLTicketModel"], module["RLPositionModel"] = StubTicket, StubPosition
    verbosity = optuna.logging.get_verbosity()
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    try:
        with tempfile.TemporaryDirectory() as policyDir, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for stuck in (True, False):
                StubTicket.stuck = stuck
                trial = optuna.trial.FixedTrial(dict(RL_TICKET_DEFAULTS))
                with contextlib.redirect_stdout(io.StringIO()):
                    objective_rl_ticket(trial, "lotto", GAME_CONFIG["lotto"], days, policyDir, policyDir, (1, 45), [], 60,
                                        variety_line=0.95)
                tuning = trial.user_attrs["tuning"]
                assert tuning["input_blind"] is stuck and tuning["tickets"] == 12 and tuning["kind"] == "hits", tuning
            trial = optuna.trial.FixedTrial(dict(RL_TICKET_DEFAULTS))
            with contextlib.redirect_stdout(io.StringIO()):
                objective_rl_ticket(trial, "lotto", GAME_CONFIG["lotto"], days, policyDir, policyDir, (1, 45), [], 60)
            assert "input_blind" not in trial.user_attrs["tuning"], "no line, no variety fields"

        module["GATE_SE_MARGIN"] = 0.0   # stub scores: the margin in standard errors is not what is checked here
        for kind in ("stuck", "seeing", "short"):
            StubTicket.stuck = kind == "stuck"
            with tempfile.TemporaryDirectory() as root, warnings.catch_warnings():
                warnings.simplefilter("ignore")
                write_days(root, "lotto", days if kind != "short" else days[:5])
                resultPath = os.path.join(root, "results", "run.json")
                with contextlib.redirect_stdout(io.StringIO()):
                    tune_ticket("lotto", GAME_CONFIG["lotto"], root, os.path.join(root, "policy"), 40, 2, 1,
                                f"sqlite:///{os.path.join(root, 'db.sqlite3')}", variety_line=0.95, result_file=resultPath)
                with open(resultPath) as handle:
                    entry = json.load(handle)["studies"][ticket_study_name("lotto")]
                assert entry["tuner"] == "rlticket" and entry["row"] == TICKET_ROW and entry["varietyLine"] == 0.95, entry
                if kind == "short":
                    assert entry["status"] == "skipped" and "day JSONs" in entry["reason"], entry
                    continue
                with open(os.path.join(root, "bestParams_lotto.json")) as handle:
                    written = json.load(handle)
                assert entry["status"] == "done" and entry["current"] is None and entry["wanted"] == 2, entry
                assert entry["record"] == written["tuningGate"][TICKET_ROW] and TICKET_ROW in entry["rows"], entry
                assert entry["progress"]["done"] == 2 and entry["finishedAt"], entry["progress"]
                if kind == "stuck":
                    assert entry["decision"] == "kept" and "input-blind" in entry["reason"], entry["reason"]
                    assert entry["params"] == {} and entry["challengerParams"] is None, entry
                else:
                    assert entry["record"]["variety"]["blind_trials"] == [], entry["record"]["variety"]
                    if entry["decision"] != "replaced":
                        assert set(entry["challengerParams"]) == set(RL_TICKET_DEFAULTS), entry["challengerParams"]

        with tempfile.TemporaryDirectory() as root, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            write_days(root, "crypto", market)
            resultPath = os.path.join(root, "run.json")
            with contextlib.redirect_stdout(io.StringIO()):
                tune_position("crypto", root, os.path.join(root, "policy"), 40, 2, 1,
                              f"sqlite:///{os.path.join(root, 'db.sqlite3')}", result_file=resultPath)
            with open(resultPath) as handle:
                entry = json.load(handle)["studies"][position_study_name("crypto")]
            assert entry["status"] == "done" and entry["row"] == POSITION_ROW and entry["varietyLine"] is None, entry
            assert "variety" not in entry["record"] and "input_blind" not in (entry["record"].get("challenger_tuning") or {}), entry["record"]
            assert "rlPositionSitOut" in entry["params"], entry["params"]
            if entry["challengerParams"] is not None:
                assert set(entry["challengerParams"]) == set(RL_POSITION_DEFAULTS) | {"rlPositionSitOut"}, entry["challengerParams"]
    finally:
        module["RLTicketModel"], module["RLPositionModel"], module["GATE_SE_MARGIN"] = saved
        optuna.logging.set_verbosity(verbosity)


def _self_check_gate():
    """
    The margins of 27 Oct 2026 on production's own gate records (bestParams of 17 and 24 Oct), no policy trained:
    the ticket gate through TuningGate.challenge with the recorded scores, the position sit-out (position_sit_out) on
    the served sides of 24 Oct.
    """
    class Trial:
        def __init__(self, value, se):
            self.number, self.value, self.params = 1, value, {"rlTicketEpochs": 50}
            self.state = optuna.trial.TrialState.COMPLETE
            self.user_attrs = {"tuning": {"score": value, "kind": "hits", "days": 40, "score_se": se}}

    class Study:
        def __init__(self, trial):
            self.trial, self.best_value = trial, trial.value
        def get_trials(self, deepcopy=False, states=None):
            return [self.trial]

    served = {"rlTicketEpochs": 20}
    def gate(ch, se, inc, default, **margins):
        scores = {"incumbent": inc, "default": default}
        return challenge(Study(Trial(ch, se)), set(), None, served, make_defaults(RL_TICKET_DEFAULTS, served), 10, "self-check",
                         evaluate=lambda params, role: scores[role], **margins)["decision"]
    ours = {"se_margin": GATE_SE_MARGIN, "revert_margin": GATE_REVERT_MARGIN}
    # euromillions, 17 Oct: replaced at margin 0 (+0.5542 over +0.4569, 0.81 SE); now kept out, and the untuned knobs
    # (+0.4823), which score above the served ones, are served back - with the challenger's margin on the revert
    # too the weaker incumbent would have stayed
    assert gate(0.5542, 0.1208, 0.4569, 0.4823) == "replaced"
    assert gate(0.5542, 0.1208, 0.4569, 0.4823, **ours) == "reverted"
    assert gate(0.5542, 0.1208, 0.4569, 0.4823, se_margin=GATE_SE_MARGIN) == "kept"
    # lotto, 24 Oct: challenger, incumbent and default all at +0.7607 - kept, whatever the margins
    assert gate(0.7607, 0.1143, 0.7607, 0.7607, **ours) == "kept" and gate(0.7607, 0.1143, 0.7607, 0.7607) == "kept"
    # vikinglotto, 24 Oct: replaced on 0.22 SE; now the default (+0.8096 over +0.7990) is served back
    assert gate(0.8262, 0.1238, 0.7990, 0.8096) == "replaced" and gate(0.8262, 0.1238, 0.7990, 0.8096, **ours) == "reverted"

    # the position sit-out on the served sides of 24 Oct (score, its tuning): none clears two standard errors
    crypto = (0.008435, {"score_se": 0.012843, "mean_size": 0.0225})     # replaced and served today: mean 1.66 SE
    single = (3.25e-19, {"score_se": 0.000898, "mean_size": 0.0025})     # its incumbent: one day of 40 with a bet
    shares = (-0.041600, {"score_se": 0.018166, "mean_size": 0.025})     # below 0: sat out then, sits out now
    cryptoweek = (0.195558, {"score_se": 0.346159, "mean_size": 0.228})  # kept and served: mean 1.56 SE
    sharesweek = (0.085338, {"score_se": 0.155180, "mean_size": 0.159})  # replaced and served: mean 1.55 SE
    for name, (score, tuning) in {"crypto": crypto, "its incumbent": single, "shares": shares,
                                  "cryptoweek": cryptoweek, "sharesweek": sharesweek}.items():
        sit_out, reason, floor = position_sit_out(score, tuning)
        assert sit_out and floor == tuning["score_se"] and reason.endswith("the row sits out"), (name, reason)
    # under the rule until 27 Oct (any bound above 0) crypto, cryptoweek and sharesweek were served - the single-day
    # incumbent too, on rounding
    assert [position_sit_out(s, t, se_margin=0.0)[0] for s, t in (crypto, single, shares, cryptoweek, sharesweek)] \
        == [False, False, True, False, False]
    sit_out, reason, floor = position_sit_out(0.25, {"score_se": 0.10, "mean_size": 0.30, "mean_nonzero_size": 0.60})
    assert not sit_out and floor == 0.10 and "3.50 standard errors above 0; it needs more than 2 above" in reason \
        and "0.600 on the positions it took" in reason, reason
    sit_out, _, _ = position_sit_out(0.25, {"score_se": 0.10}, margin=0.3)
    assert sit_out, "the gate's own margin, when larger, is the floor"
    # fail closed: no standard error (none, or 0 - no spread), or no diagnostics at all, sits out
    for tuning in ({"score_se": None, "mean_size": 0.5}, {"score_se": 0.0}, {}, None):
        sit_out, reason, floor = position_sit_out(0.25, tuning)
        assert sit_out and floor is None and "no standard error" in reason, (tuning, reason)
    # the gate disabled serves the written sizing; nothing scored keeps the last setting
    assert position_sit_out(-1.0, None, enabled=False)[0] is False
    assert position_sit_out(None, None, previous=True)[:2] == (True, "no scored sizing this run - the sit-out setting stays on")
    assert position_sit_out(None, None, previous=False)[0] is False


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

        # Days and trials per game come from the tables in code since 2026-12-22 (days_for: 80 walk-forward days
        # on keno and pick3, 40 elsewhere; trials_for: the fixed design's points, 4 for a ticket study and 3 for a
        # position study). Until then one number for every game: -d 40 -t 20.
        parser.add_argument('-d', '--days', type=int, default=None,
                            help='Walk-forward days for every game of this run. Default: per game in code - 80 on '
                                 'keno and pick3, 40 elsewhere (the lockbox days among them are history, not scored).')
        parser.add_argument('-t', '--trials', type=int, default=None,
                            help='Trials per study for this run. Default: the fixed design\'s points (4 learning '
                                 'rates for RL Ticket, 3 for RL Position). More than the '
                                 'design adds sampled trials behind it; fewer takes its first points.')
        parser.add_argument(
            '--parallel-trials', type=int, default=0,
            help='Upper bound on trials evaluated at the same time, each in its own process. 0 '
                 '(default) = auto: one per core (the REINFORCE loop is single-threaded and small), '
                 'launched only while the memory gate allows (see HyperoptRunner.optimize_study). '
                 '1 = off. The per-day wall-clock cap (rlTicketMaxTrainSeconds) is per process, '
                 'so as long as trials do not exceed the cores they do not slow each other down.')
        parser.add_argument('-s', '--save', type=helpers.str2bool, default=True)
        parser.add_argument(
            '-g', '--games',
            type=str,
            default=",".join(GAME_CONFIG.keys()),
            help='Comma-separated list of games, e.g. "keno,pick3"'
        )

        parser.add_argument(
            '--gate-margin', type=float, default=0.0,
            help='Every study (the lottery ticket studies and the market position studies): the challenger must '
                 'beat the served parameters and the untuned defaults by this much to be written (src/TuningGate.py); '
                 'the larger of this and --gate-se-margin standard errors applies.')
        parser.add_argument(
            '--gate-se-margin', type=float, default=GATE_SE_MARGIN,
            help="Every study: the margin in standard errors of the day-by-day difference with what it is compared to, on top of "
                 "the allowance for being the best of the run's trials (src/TuningGate.py, 22 Dec 2026). "
                 "0 = any gain replaces, the rule until then. The position row's sit-out floor is SIT_OUT_SE_MARGIN, not this.")
        parser.add_argument(
            '--gate-revert-margin', type=float, default=GATE_REVERT_MARGIN,
            help='How much the untuned knobs must score above the served ones to be served back when the challenger '
                 'is not written. 0 (default) = any amount: the untuned knobs are not picked from trials.')
        parser.add_argument('--no-gate', action='store_true', help="Write each study's best trial of this run without the comparison")
        parser.add_argument(
            '--result-file', type=str, default=None,
            help="Also write each study's progress and the gate's verdict - with what it would write - to this JSON "
                 "file (src/TuningResult). The Hyperopts page runs the tuner this way with -s false (12 Nov 2026).")
        parser.add_argument(
            '--variety-line', type=float, default=None,
            help="The variety rule's line (12 Nov 2026), for the ticket studies: knobs whose policy gives the "
                 "same ticket on this share of the scored days or more are input-blind - neither written nor served "
                 "back (not the position studies: a size is not a ticket). 0.5-1.0 (or 50-100); default the "
                 "setting in config/tuning.json, else 0.95.")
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
                 'nothing reads them. A study from before the 28 Dec 2026 training rule starts fresh even with this.')
        args = parser.parse_args()
        GATE_ENABLED = not args.no_gate
        GATE_MARGIN = float(args.gate_margin)
        GATE_SE_MARGIN = float(args.gate_se_margin)
        GATE_REVERT_MARGIN = float(args.gate_revert_margin)
        resultFile = args.result_file or None
        VARIETY_LINE = (tres.clamp_line(args.variety_line) if args.variety_line is not None
                        else tres.load_variety_line(os.getcwd()))

        print_intro()
        RANGES = sranges.parse(args.ranges, args.choices)
        STUDY_TAG = args.study_tag or None
        # every study of a run starts fresh unless --continue-history (run_history, 2026-12-22)
        ASKED_HISTORY = sarchive.asked(args)
        HISTORY = run_history(ASKED_HISTORY, args.continue_history)
        print("History: the earlier trials are kept (--continue-history), except in a study from before the "
              f"28 Dec 2026 training rule ({RULE_STAMP})" if args.continue_history
              else "History: every study of this run starts fresh - its earlier trials are archived and removed first")
        sranges.study_name("check", STUDY_TAG)
        if RANGES:
            print(f"Search ranges of this run: {sranges.describe(RANGES)}")
        if STUDY_TAG:
            print(f"Studies of their own: -{STUDY_TAG} added to their names")
        print(f"Variety line: {tres.line_text(VARIETY_LINE)} of the scored days on one ticket = input-blind "
              f"(ticket studies{'' if TICKET_VARIETY else ' - switched off: TICKET_VARIETY'})")

        # None: each game's own days and trials (days_for, trials_for)
        evaluationDayCount = None if args.days is None else int(args.days)
        n_trials = None if args.trials is None else int(args.trials)
        pushToGit = bool(args.save)
        cores = max(1, cpu_count() - 1)
        parallel = cores if int(args.parallel_trials) <= 0 else max(1, min(int(args.parallel_trials), cores))

        print("Push to git: ", pushToGit)
        print("Running ", "the fixed design's" if n_trials is None else n_trials, "trials")

        games = [g.strip() for g in args.games.split(',') if g.strip()]
        unknown_games = [g for g in games if g not in GAME_CONFIG]
        if unknown_games:
            print(f"Unknown game(s), ignoring: {unknown_games}")
        print("Selected games:", games)

        path = os.getcwd()
        optunaDatabase = "sqlite:///db.sqlite3"
        # One shared scratch policy dir is enough: games run sequentially and
        # every trial clears it before use.
        policyDir = os.path.join(path, "data", "hyperOptCache", "rl_model")
        # The lockbox's days are history but never scored (the lockbox note
        # above is_running). A malformed declaration is a warning, said once -
        # the run then is not lockbox-safe and the warning says so.
        lockbox = load_lockbox(path)
        if lockbox:
            print(f"Tuning under the {describe_lockbox(lockbox)}: its days are history to the later ones but never scored")

        for dataset_name, game_cfg in GAME_CONFIG.items():
            if dataset_name not in games:
                continue
            try:
                print(f"\n{dataset_name.capitalize()}")
                if game_cfg.get("position"):
                    tune_position(dataset_name, path, policyDir, evaluationDayCount, n_trials, parallel, optunaDatabase,
                                  lockbox=lockbox, result_file=resultFile)
                    continue
                tune_ticket(dataset_name, game_cfg, path, policyDir, evaluationDayCount, n_trials, parallel, optunaDatabase,
                            lockbox=lockbox, variety_line=VARIETY_LINE if TICKET_VARIETY else None,
                            result_file=resultFile)

            except Exception as e:
                print(f"Failed to Hyperopt {dataset_name.capitalize()}: {e}")

        try:
            if pushToGit:
                helpers.git_push(commit_message="Saving latest RL ticket hyperopt")
        except Exception as e:
            print("Failed to push latest predictions:", e)
    finally:
        remove_lock()
