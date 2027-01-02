import os, argparse, json, sys, time, copy

# Must be set before TensorFlow is imported (the src imports below pull it in):
# without it TF's first process grabs virtually the whole GPU at startup, so
# any second TF process - or a big trial on the 6GB card - dies with cuDNN
# RESOURCE_EXHAUSTED even when the card is otherwise idle. Allow-growth makes
# TF allocate only what it actually uses.
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
import numpy as np
import subprocess
import joblib

from art import text2art
from datetime import datetime, timezone
from multiprocessing import Pool, cpu_count, get_context
from concurrent.futures import ProcessPoolExecutor, TimeoutError as FuturesTimeoutError

from src.TCN import TCNModel
from src.LSTM import LSTMModel
from src.UnifiedLstmTcn import UnifiedLstmTcnModel
from src.UnifiedLstmGruTcn import UnifiedLstmGruTcnModel
from src.Markov import Markov
from src.MarkovMonteCarlo import MarkovMonteCarlo
from src.MarkovBayesian import MarkovBayesian
from src.MarkovBayesianEnhanched import MarkovBayesianEnhanced
from src.PoissonMonteCarlo import PoissonMonteCarlo, window_from
from src.PoissonMarkov import PoissonMarkov
from src.LaplaceMonteCarlo import LaplaceMonteCarlo
from src.HybridStatisticalModel import HybridStatisticalModel
from src.ChronosModel import ChronosModel
from src.TimesFmModel import TimesFmModel
from src.Baselines import ColumnFrequencyBaseline
from src.TransformerModel import TransformerModel
from src.GNN import GNNModel
from src.AutoencoderAnomaly import AutoencoderAnomaly
from src.RLTicketModel import RLTicketModel, voted_specials
from src.RLPositionModel import RLPositionModel
from src.XGBoost import XGBoostPredictor, XGBoostMultiLabelPredictor
from src.LightGBM import LightGBMPredictor, LightGBMMultiLabelPredictor
from src.CatBoost import CatBoostPredictor, CatBoostMultiLabelPredictor
from src.BoostingBase import apply_boosting_params, parallel_fit_width
from src.Since import load as load_since
from src.Command import Command
from src.Helpers import Helpers
from src.DataFetcher import DataFetcher, no_data_status, run_status, daily_fetch
from src.MarketGame import daily_refresh as market_refresh
from src.MarketSettle import settle_and_export as market_settle
from src.MarketModels import build_market_models, GARCH_NAME
from src.ModelFactory import STATISTICAL_DEFAULTS, MARKET_FIXED_DEFAULTS
from src import RowVariants as rowVariants
from src import CouncilTicket as councilTicket
from src import RebuildWindow as rebuildWindow
from src import ParamOverrides as paramOverrides
from src.MultiPick import config_for as multiPickConfig, ordered_and_extras as multiPickOrder, order_for as probabilityOrder, in_score_order as inScoreOrder
from src.PrizeTables import game_of as prizeTableGame, backfill as prizeBackfill
from src.VoteRows import POSITIONAL_VOTE_DEFAULT_ROWS, effective_members, positional_vote, voter_count, subset_vote_scores
from src.VoteRows import VOTE_EXCLUDED_ROWS, voting_rows, vote_ranks, weight_scores, stamp_methods, present_members   # the set games' vote on scores (2026-12-22)

tcn = TCNModel()
lstm = LSTMModel()
lstmSmoothed = LSTMModel()   # the LSTM Smoothed Model row, see LSTM_ROWS
unifiedLstmTcn = UnifiedLstmTcnModel()
unifiedLstmGruTcn = UnifiedLstmGruTcnModel()
transformer = TransformerModel()
gnn = GNNModel()
autoencoderAnomaly = AutoencoderAnomaly()
rlTicket = RLTicketModel()
rlPosition = RLPositionModel()
markov = Markov()
markovMcBase = Markov()
markovMonteCarlo = MarkovMonteCarlo(markovMcBase)
markovBayesian = MarkovBayesian()
markovBayesianEnhanced = MarkovBayesianEnhanced()
poissonMonteCarlo = PoissonMonteCarlo()
laplaceMonteCarlo = LaplaceMonteCarlo()
hybridStatisticalModel = HybridStatisticalModel()
# Zero-shot foundation-model row and the baseline it has to be read against
# (README roadmap item 5). Module-level like the models above, so the Chronos
# worker process is loaded once and reused for every game and history day.
chronosModel = ChronosModel()
timesFmModel = TimesFmModel()
orderStatisticsBaseline = ColumnFrequencyBaseline()
poissonMarkov = PoissonMarkov()
xgboostPredictor = XGBoostPredictor()
command = Command()
helpers = Helpers()
dataFetcher = DataFetcher()

LOCK_FILE = os.path.join(os.getcwd(), "process.lock")

# Euromillions (2 star columns), EuroDreams (1 dream number), VikingLotto
# (1 super viking) and Joker+ (1 zodiac sign, stored as its 0..11 code - see
# Helpers.encode_zodiac) are drawn from their own, smaller range - model them
# independently from the main numbers (see
# Helpers.run_model_with_special_column) instead of mixing them into the
# same pool/sort. Lotto's bonus number is not modeled at all (it isn't
# played), so it keeps being fully dropped via skipLastColumns. Mirrored in
# Helpers.SPECIAL_COLUMN_COUNTS, HyperoptDeepLearning.py and server.js.
SPECIAL_COLUMN_COUNTS = {"euromillions": 2, "eurodreams": 1, "vikinglotto": 1, "jokerplus": 1}

# --- DEEP LEARNING TIME BUDGETS (set from --dl-model-seconds / --dl-timeout) ---
# What let the heavy DL models back into the daily cron: their training used
# to take so long it blocked the prediction flow (disabled mid-August 2026).
# DL_MODEL_SECONDS caps ONE model's training run (src/TimeBudget.py: the run
# stops at the budget like an early stop and predicts with the best weights
# reached - quality degrades, the row survives). DL_TIMEOUT_SECONDS is the
# parent's hard deadline on the whole per-day DL child (0 = auto, see
# dlChildDeadline: enabled models x (DL_MODEL_SECONDS + per-model overhead)
# + child start-up); at the deadline the child is killed and the rows it had
# finished are kept (deepLearningStep checkpoints them after every model,
# cheap rows first). The budget caps fit() only: data loading, graph build
# and first-batch compilation, the post-stop validation pass, prediction and
# saving run outside it (measured 1-40 s per model, the TCN's first batch
# alone took 50 s), hence the per-model overhead allowance. The per-model
# budget travels into the spawned child as an argument - spawn starts a
# fresh interpreter, module globals set here never reach it.
DL_MODEL_SECONDS = 240
DL_TIMEOUT_SECONDS = 0
DL_PER_MODEL_OVERHEAD_SECONDS = 60
DL_CHILD_STARTUP_SECONDS = 120
# The memorise rows' training budget (8 Nov 2026): a fresh shallow network fitted to the training draws for
# this long, after every settle row has finished (src/RowVariants.py)
DL_MEMORISE_SECONDS = 120

# --- POSITIONAL VOTE ROWS (pick3, Joker+ - README roadmap item 7) ---
# The untuned WeightedEnsemble Model votes per slot over the rows that own a
# model of their own only: the meta rows are aggregates of these and the DL
# research rows emit identical tickets day after day, so an all-rows vote
# double-counts. The tuned SubsetEnsemble Model may contain any row
# HyperoptEnsemble.py selected. POSITIONAL_VOTE_DEFAULT_ROWS lives in
# src/VoteRows.py since 25 Oct 2026 (imported above), so the RL Position Model
# votes over the same rows; on the market games XGBoost and LightGBM vote as
# one there (VoteRows.MARKET_SHARED_VOTE_ROWS). Joker+ gets both rows only
# behind this flag in bestParams_jokerplus.json: its digits are
# system-generated, the player only picks the sign, so a digit ticket is
# fiction there (see README, Joker+).
JOKERPLUS_ENSEMBLE_FLAG = "useJokerplusEnsemble"


def positionalEnsembleEnabled(name, bestParams_json_object):
    """Vote rows run for every game except Joker+, which needs JOKERPLUS_ENSEMBLE_FLAG."""
    if Helpers.is_jokerplus(name):
        return bool((bestParams_json_object or {}).get(JOKERPLUS_ENSEMBLE_FLAG, False))
    return True


def applyMultiPick(name, row, scores):
    """
    Lotto multi-pick (src/MultiPick.py, README): for a multi-pick game, put
    the row's six numbers in the order of the model's OWN number ranking
    (highest first - not small to large) and add the next three numbers it
    did not play as row["multiPick"], for a 7-, 8- or 9-number system play.
    `scores` is the row's OWN {number: score} - the statistical and boosting
    rows' number scores, a deep-learning row's probabilities, a meta-learner
    row's ranking, a vote row's weighted votes, the RL ticket's decode
    scores; a row without one (HybridStatisticalModel) keeps its ticket as
    it is and gets no extras. Returns whether extras were added.

    The other number games (src/MultiPick.PROBABILITY_ORDER, 2 Nov
    2026): every ticket of the row - keno's subsets too - gets its mains in
    the same score order, highest first, the specials where they were; no
    extras. The numbers played do not change, only their order.
    """
    ordered, mainsCount = probabilityOrder(name)
    if not ordered or not scores or not row.get("predictions") or not row["predictions"][0]:
        return False
    # the row's own scores, for its sampled variant row (src/RowVariants.py, 8 Nov 2026): addSampledRows reads and
    # removes them once the day's ensembles and RL ticket have read the rows
    rowVariants.stash_scores(row, scores)
    cfg = multiPickConfig(name)
    if not cfg:
        row["predictions"] = [inScoreOrder(ticket, mainsCount, scores) if ticket else ticket for ticket in row["predictions"]]
        return False
    ticket = list(row["predictions"][0])
    mains, rest = ticket[:cfg["draw"]], ticket[cfg["draw"]:]
    ordered, extras = multiPickOrder(mains, scores, cfg["extra"], cfg["pool"])
    row["predictions"][0] = [int(n) for n in ordered] + list(rest)
    if extras:
        row["multiPick"] = [int(n) for n in extras]
    return bool(extras)


def holdVariantRows(rows):
    """
    Takes the variant rows (memorise rows: made by the DL child, statisticalMethod and boostingMethod alongside the
    settle rows) out of the day's rows, in place, and returns them: the vote chart, the vote rows, SubsetEnsemble
    and the RL ticket read the rows next, and the variants enter none of them (8 Nov 2026). The caller puts
    them back after the RL ticket, before addSampledRows.
    """
    held = [row for row in rows if isinstance(row, dict) and rowVariants.is_variant(row.get("name"))]
    rows[:] = [row for row in rows if not (isinstance(row, dict) and rowVariants.is_variant(row.get("name")))]
    return held


def addSampledRows(current_json_object, name, jsonFilePath, bestParams_json_object):
    """
    The "<row> · Sampled" rows of a number game's day (src/RowVariants.py, 8 Nov 2026): each row that has
    scores gets a twin whose ticket is drawn from them with its tuned temperature instead of taking their top.
    Called after the last consumer of the day's rows (the vote rows, SubsetEnsemble, the RL ticket), so the
    variants never vote or feed them, and before the day file is written; it also removes the stashed scores.
    Never costs the day its other rows.
    """
    rows = current_json_object.get("newPrediction") or []
    try:
        ordered, mainsCount = probabilityOrder(name)
        if ordered:
            cfg = multiPickConfig(name)
            day = os.path.splitext(os.path.basename(jsonFilePath))[0]
            added = rowVariants.add_sampled_rows(rows, name, day, bestParams_json_object, mainsCount,
                                                 cfg["extra"] if cfg else 0)
            print(f"Sampled rows ({name}): {len(added)} added")
    except Exception as e:
        print(f"Sampled rows ({name}) skipped: {e}")
    finally:
        for row in rows:
            if isinstance(row, dict):
                row.pop(rowVariants.SCORES_KEY, None)


def orderedGame(name):
    """True for a game whose tickets keep the row's probability order (applyMultiPick): lotto and the other number games."""
    return probabilityOrder(name)[0]


def metaLearnerTicket(rankedNumbers, drawSize, rankedSpecials=(), specialDrawSize=0):
    """
    A flat meta-learner row's ticket (runMetaLearnerVariant): its top drawSize numbers in the model's own ranking,
    highest first, then its top specialDrawSize specials, highest first (21 Dec 2026: stored most-probable-first,
    never sorted; until then both blocks were sorted small to large and only applyMultiPick restored the mains'
    order, on the games it orders).
    """
    return [int(n) for n in list(rankedNumbers)[:int(drawSize)]] + \
        [int(n) for n in list(rankedSpecials)[:int(specialDrawSize)]]


def _self_check_meta_ticket_order():
    """
    python3 -c "import Predictor; Predictor._self_check_meta_ticket_order()" (21 Dec 2026): a meta-learner row stores
    its ticket most-probable-first (mains, then specials), and runMetaLearnerVariant builds its tickets through
    metaLearnerTicket, with no sorted() left on them. Import only: nothing is run or written.
    """
    import inspect
    ranked = [44, 3, 17, 29, 8, 41, 12, 1]
    assert metaLearnerTicket(ranked, 6) == [44, 3, 17, 29, 8, 41], metaLearnerTicket(ranked, 6)
    assert metaLearnerTicket(ranked, 5, [11, 2, 7], 2) == [44, 3, 17, 29, 8, 11, 2]
    assert metaLearnerTicket([np.int64(5), np.int64(1)], 2) == [5, 1] and all(type(n) is int for n in metaLearnerTicket([np.int64(5)], 1))
    # applyMultiPick on a lotto row keeps the stored order when its scores rank the same way
    scores = {n: 1.0 / (i + 1) for i, n in enumerate(ranked)}
    row = {"name": "MetaLearner Model", "predictions": [metaLearnerTicket(ranked, 6)]}
    applyMultiPick("lotto", row, scores)
    assert row["predictions"][0] == [44, 3, 17, 29, 8, 41] and row["multiPick"] == [12, 1], row
    # the closure: its tickets come from metaLearnerTicket, none sorted
    body = inspect.getsource(statisticalMethod)
    serve = body[body.index("def runMetaLearnerVariant"):body.index("runMetaLearnerVariant(metaLearnerPath")]
    assert "sorted(rankedNumbers" not in serve and "sorted(rankedSpecialNumbers" not in serve, "a meta-learner ticket is sorted again"
    assert serve.count("metaLearnerTicket(") >= 2, "runMetaLearnerVariant no longer builds its tickets with metaLearnerTicket"
    print("Predictor meta-learner ticket order OK: most-probable-first, mains then specials, never sorted")


def matchingSplitArgs(name, realResult):
    """
    (specialColumnCount, realMainCount) for find_best_matching_prediction, so
    matches are scored per pool (mains against mains, specials against
    specials) instead of one pooled set intersection. Lotto follows the real
    game's tiers: 6 played numbers score against the 6 drawn mains, and the
    7th (bonus) value only supplements a partial match - "5 (1)" is a high
    tier, "6 (0)" the jackpot - so lotto passes realMainCount=6 and
    find_best_matching_prediction matches the trailing bonus against the
    ticket itself into the special count ("vikinglotto" contains "lotto" but
    its viking is a dedicated special column, hence the exclusion).
    Keno/pick3 fall through with (0, None) - no split needed. Joker+ gets
    (1, None): its 7th value is the zodiac code, a dedicated special column.
    Callers also pass game=name so find_best_matching_prediction can apply
    Joker+'s left/right-run hit semantics (Helpers.jokerplus_runs) instead of
    a set intersection - every other game ignores that argument.
    """
    specialColumnCount = next(
        (count for game, count in SPECIAL_COLUMN_COUNTS.items() if game in name), 0)
    realMainCount = None
    if "lotto" in name and "vikinglotto" not in name:
        realMainCount = len(realResult) - 1
    return specialColumnCount, realMainCount


def getKenoSubsetSizes(name, bestParams_json_object):
    """
    Keno is the only game with sub-selections (playable 5-10-number tickets
    out of the full 20). Shared by statisticalMethod (individual models),
    the two vote-ensemble rows (addWeightedEnsemblePrediction /
    addSubsetEnsemblePrediction) and the MetaLearner block, so all of them
    respect the same use_5..use_10 hyperopt-tuned toggles instead of each
    reimplementing this lookup.
    """
    if "keno" not in name:
        return []
    return [size for size in (5, 6, 7, 8, 9, 10) if bestParams_json_object.get(f"use_{size}")]


# Caches loaded meta_learner.joblib artifacts (see TrainMetaLearner.py), so a
# rebuild loop over many history days doesn't reload the same artifact from
# disk on every single day. Keyed by the path, the file's modification time
# and its size (2027-01-02); by the path alone until then, so a process that
# outlived a retraining - one that walks several origins, with the trainer run
# in between - kept serving the artifact it had loaded first. One day's run
# and a rebuild never rewrite the file, so they load it once, as before.
metaLearnerCache = {}


def metaArtifactKey(artifactPath):
    """The cache key of one artifact file: (path, modification time in ns, size in bytes)."""
    stat = os.stat(artifactPath)
    return (artifactPath, stat.st_mtime_ns, stat.st_size)


def cachedMetaArtifact(artifactPath):
    """
    The artifact at artifactPath, from metaLearnerCache when the file is the one loaded before (same path,
    modification time and size), else loaded - and what the cache held of the file before it is dropped.
    The key is read before the load: a file replaced between the two is loaded new under the old key and loaded
    once more at the next call, never served stale.
    """
    key = metaArtifactKey(artifactPath)
    artifact = metaLearnerCache.get(key)
    if artifact is None:
        artifact = joblib.load(artifactPath)
        for held in [held for held in metaLearnerCache if isinstance(held, tuple) and held[0] == artifactPath]:
            del metaLearnerCache[held]
        metaLearnerCache[key] = artifact
    return artifact


def _self_check_meta_artifact_cache():
    """
    python3 -c "import Predictor; Predictor._self_check_meta_artifact_cache()" (2027-01-02): a meta-learner artifact
    is loaded once while its file stays as it is, and again when the file was written again - also one of the same
    size. On files in a temporary folder; the module's cache is put back as it was.
    """
    import tempfile
    kept, loads = dict(metaLearnerCache), []
    load = joblib.load
    try:
        metaLearnerCache.clear()
        joblib.load = lambda path, *args, **kwargs: loads.append(path) or load(path, *args, **kwargs)
        with tempfile.TemporaryDirectory() as scratch:
            path, other = os.path.join(scratch, "meta_learner.joblib"), os.path.join(scratch, "meta_learner_v2.joblib")
            joblib.dump({"feature_names": ["a"], "trained_through": "2026-06-01"}, path)
            joblib.dump({"feature_names": ["b"], "trained_through": "2026-06-01"}, other)
            first = cachedMetaArtifact(path)
            assert cachedMetaArtifact(path) is first and cachedMetaArtifact(other)["feature_names"] == ["b"] \
                and cachedMetaArtifact(path) is first and loads == [path, other], f"one load per file while it stays ({loads})"
            # retrained: the same path, another size
            joblib.dump({"feature_names": ["a", "c"], "trained_through": "2026-09-01"}, path)
            second = cachedMetaArtifact(path)
            assert second["trained_through"] == "2026-09-01" and loads == [path, other, path], "a file written again is loaded again"
            # retrained to a file of the same size: the modification time tells (set by hand, a second later)
            size, stamp = os.path.getsize(path), os.stat(path).st_mtime_ns
            joblib.dump({"feature_names": ["a", "d"], "trained_through": "2026-09-08"}, path)
            os.utime(path, ns=(stamp + 10 ** 9, stamp + 10 ** 9))
            assert os.path.getsize(path) == size, "the check needs a file of the same size"
            third = cachedMetaArtifact(path)
            assert third["trained_through"] == "2026-09-08" and cachedMetaArtifact(path) is third and len(loads) == 4
            assert sorted(key[0] for key in metaLearnerCache) == sorted([path, other]), "one entry per file: the older ones are dropped"
            assert cachedMetaArtifact(other)["feature_names"] == ["b"] and len(loads) == 4, "the other file was never reloaded"
            # the size is in the key for the other case (2027-01-02, review of that day: nothing above failed with the
            # size taken out): a file written again within one tick of the clock - the same modification time, set
            # back by hand here - and of another size is loaded again
            stamp = os.stat(path).st_mtime_ns
            joblib.dump({"feature_names": ["a", "d", "e", "f"], "trained_through": "2026-09-15"}, path)
            os.utime(path, ns=(stamp, stamp))
            assert os.stat(path).st_mtime_ns == stamp and os.path.getsize(path) != size, "the check needs the same time and another size"
            assert cachedMetaArtifact(path)["trained_through"] == "2026-09-15" and len(loads) == 5, \
                "a file of another size at the same modification time is loaded again"
    finally:
        joblib.load = load
        metaLearnerCache.clear()
        metaLearnerCache.update(kept)
    import inspect
    body = inspect.getsource(statisticalMethod)
    assert "cachedMetaArtifact(artifactPath)" in body and "metaLearnerCache" not in body, \
        "runMetaLearnerVariant reads its artifact through cachedMetaArtifact only"
    print("Predictor meta-learner artifact cache OK: one load while the file stays, a new load when it is written again "
          "(another size, or the same size at another time), one entry per file")


def print_intro():
    # Generate ASCII art with the text "LSTM"
    ascii_art = text2art("Predictor")
    # Print the introduction and ASCII art
    print("============================================================")
    print("Predictor")
    print("Licence : MIT License")
    print(ascii_art)
    print("Prediction artificial intelligence")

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

def dayFileWithoutTicket(jsonFilePath):
    """
    Whether a day file exists but holds no ticket (18 Nov 2026). The live
    path writes the day file once after the deep-learning step, with the
    result and the scored tickets but an empty newPrediction, and again at
    the end with the new ticket. A run killed in between (Joker+, 17 Nov
    2026: a power outage after 42 minutes) left that first file; the
    next run found the file, said "Prediction already made" and the draw had
    no ticket at all. Such a file is made again. An unreadable file counts
    too; a file whose newPrediction has rows never does.
    """
    if not jsonFilePath or not os.path.exists(jsonFilePath):
        return False
    try:
        with open(jsonFilePath, "r") as handle:
            rows = json.load(handle).get("newPrediction")
    except (OSError, ValueError, AttributeError):
        return True
    return not rows


def stampTicket(current_json_object, fittedThrough=None):
    """
    Records in the day file when its ticket (newPrediction) was made, as UTC
    ISO time: MarketSettle.ticket_times reads it to tell a ticket that was out
    before its day could be followed from a back-built one, and
    next_day_predictions shows it as the ticket's time. A file's modification
    time was the only record until 13 Oct 2026, and update_matching_numbers'
    re-linking (a missed-day recovery) rewrites every day file.

    fittedThrough (17 Dec 2026): the date of the newest draw the ticket's rows
    were fitted on - the file's own date, for a live day and for a rebuilt
    one (src/RebuildWindow.py). A file without the field was written before
    that day; a rebuilt one among them was fitted through the draw before.
    """
    current_json_object["madeAt"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if fittedThrough:
        current_json_object["fittedThrough"] = str(fittedThrough)[:10]


def linkPreviousDay(curr_json, prev_json, name):
    """
    A day's played tickets are the tickets the day before made for it: the
    previous file's newPrediction becomes this file's currentPrediction, with
    its best match against this day's draw.
    """
    curr_json["currentPredictionRaw"] = prev_json.get("newPredictionRaw", [])
    curr_json["currentPrediction"] = prev_json.get("newPrediction", [])
    curr_json["currentNumberFrequency"] = prev_json.get("numberFrequency", {})

    specialColumnCount, realMainCount = matchingSplitArgs(name, curr_json["realResult"])
    curr_json["matchingNumbers"] = helpers.find_best_matching_prediction(
        curr_json["realResult"], curr_json["currentPrediction"],
        specialColumnCount=specialColumnCount, realMainCount=realMainCount, game=name
    )


def update_matching_numbers(name, path):
    json_dir = os.path.join(path, "data", "database", name)
    if not os.path.exists(json_dir):
        print(f"Directory does not exist: {json_dir}")
        return

    # Step 1: Get all JSON files
    json_files = [f for f in os.listdir(json_dir) if f.endswith(".json")]

    # Step 2: Sort by date
    def parse_date(filename):
        try:
            name_part = filename.replace(".json", "")
            return datetime.strptime(name_part, "%Y-%m-%d")
        except ValueError:
            return datetime.max  # Skip improperly named files

    sorted_files = sorted(json_files, key=parse_date)

    # Step 3: Iterate through each pair (previous, current)
    for i in range(1, len(sorted_files)):
        prev_file = os.path.join(json_dir, sorted_files[i - 1])
        curr_file = os.path.join(json_dir, sorted_files[i])

        with open(prev_file, "r") as f_prev, open(curr_file, "r") as f_curr:
            prev_json = json.load(f_prev)
            curr_json = json.load(f_curr)
        
        #print("prev_json: ", prev_json)
        #print("curr_json: ", curr_json)

        linkPreviousDay(curr_json, prev_json, name)

        # Save updated JSON - re-linking never changes the file's own ticket (newPrediction), so its write time is
        # kept: MarketSettle reads it as when the ticket was made for the files written before "madeAt" existed
        stamp = os.stat(curr_file)
        with open(curr_file, "w") as f_curr_out:
            json.dump(curr_json, f_curr_out, indent=2)
        os.utime(curr_file, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))

    print(f"Updated matching numbers in {len(sorted_files) - 1} files.")


def process_single_history_entry_first_step(args):
    """
    First step to prepare the database and perform the statistical method.
    In this step we can process multible files.
    """
    
    (historyIndex, historyEntry, historyData, name, dataPath, previousJsonFilePath, path, skipLastColumns) = args

    historyDate, historyResult = historyEntry
    jsonFileName = f"{historyDate.year}-{historyDate.month}-{historyDate.day}.json"
    jsonFilePath = os.path.join(path, "data", "database", name, jsonFileName)
    # A rebuild writes the day anew, and the Council rows cannot be made again (one LLM answer per row and day,
    # 17 Nov 2026): the ones the file holds are carried to the second step, which puts them back.
    councilKept = councilTicket.kept_rows(jsonFilePath)

    current_json_object = {
        "councilKept": councilKept,
        "currentPredictionRaw": [],
        "currentPrediction": [],
        "currentNumberFrequency": {},
        "realResult": historyResult,
        "newPrediction": [],
        "newPredictionRaw": [],
        "matchingNumbers": {},
        "labels": [],
        "numberFrequency": []
    }

    try:
        # Check the previous prediction with the real result
        if previousJsonFilePath and os.path.exists(previousJsonFilePath):
            with open(previousJsonFilePath, 'r') as openfile:
                print("openfile: ", openfile)
                previous_json_object = json.load(openfile)
            current_json_object["currentPredictionRaw"] = previous_json_object["newPredictionRaw"]
            current_json_object["currentPrediction"] = previous_json_object["newPrediction"]
            current_json_object["currentNumberFrequency"] = previous_json_object.get("numberFrequency", {})

        specialColumnCount, realMainCount = matchingSplitArgs(name, current_json_object["realResult"])
        best_matching_prediction = helpers.find_best_matching_prediction(
            current_json_object["realResult"], current_json_object["currentPrediction"],
            specialColumnCount=specialColumnCount, realMainCount=realMainCount, game=name)
        current_json_object["matchingNumbers"] = best_matching_prediction

        

        with open(jsonFilePath, "w+") as outfile:
            json.dump(current_json_object, outfile, indent=2)
    except Exception as e:
        print("Failed to check previous json: ", e)

    try: 
        listOfDecodedPredictions = []

        # A rebuilt day is fitted as a live run of that day: on the draws up to
        # and including its own (src/RebuildWindow.py, 17 Dec 2026; until then
        # on the draws before it, so its ticket for the next draw was one draw
        # stale).
        listOfDecodedPredictions = statisticalMethod(
           listOfDecodedPredictions, dataPath, path, name, skipRows=rebuildWindow.skip_rows(len(historyData), historyIndex)
           , skipLastColumns=skipLastColumns, liveDay=False
        )

        current_json_object["newPrediction"] = listOfDecodedPredictions
        stampTicket(current_json_object, rebuildWindow.fitted_through(historyData, historyIndex))
    except Exception as e:
        print("Failed to perform statistical method: ", e)

    with open(jsonFilePath, "w+") as outfile:
        json.dump(current_json_object, outfile, indent=2)

    return jsonFilePath


# The two LSTM rows (src/LSTM.py): one network, the same unprefixed tuned keys
# (HyperoptDeepLearning.py's lstm_model study), two losses. LSTM Base Model
# trains on plain cross-entropy, as it has since 49bcb2f5 (3 Feb 2026); the
# LSTM Smoothed Model (25 Oct 2026: one row with label smoothing, one
# without) puts the tuned labelSmoothing into its loss. Each row has its own
# use<Prefix> switch (default on), weights folder and fingerprint, warm-start
# guard and learning check, and is tracked on its own. Cost: the twin is a
# second full LSTM training behind --ai, about 150 s more per game and day
# (LSTM Base took 153 s on average over its 84 runs in the 11-24 Oct 2026
# logs, half of them at the 240 s budget), and the DL child's auto deadline
# grows by one model (enabledDlModelCount). Folder None = the run's modelPath
# (data/models/lstm_model).
# (model instance, use<Prefix> key, display name, weights folder, label smoothing in the loss)
LSTM_ROWS = [
    (lstm, "useLstm", "LSTM Base Model", None, False),
    (lstmSmoothed, "useLstmSmoothed", "LSTM Smoothed Model", "lstm_smoothed_model", True),
]


def freshRetrainAsked(repoPath, name, displayName):
    """The pending fresh-retrain request of a deep-learning row (src/ParamOverrides.py), or None; never raises."""
    try:
        asked = paramOverrides.needs_fresh(repoPath, name, displayName)
        if asked:
            print(f"{displayName} ({name}): a manual setting changed - training from new weights")
        return asked
    except Exception as e:
        print(f"{displayName} ({name}): fresh-retrain request not read: {e}")
        return None


def freshRetrainDone(repoPath, name, displayName, asked):
    try:
        paramOverrides.mark_fresh_done(repoPath, name, displayName, asked)
    except Exception as e:
        print(f"{displayName} ({name}): fresh retrain not recorded (it repeats next run): {e}")


def configureLstmModel(model, name, displayName, labelSmoothed, bestParams_json_object, trainSeconds=None):
    """An LSTM_ROWS row's tuned keys (the bare LSTM keys; the LSTMModel defaults when absent) and budget."""
    model.setApplyLabelSmoothing(labelSmoothed)
    # Tuned keys are applied when present; a game that HyperoptDeepLearning.py
    # has never tuned (jokerplus on 2026-09-17: none of the 16 keys) keeps
    # the LSTMModel defaults instead of taking the whole DL step down with a
    # KeyError before the TCN/unified rows ran - the same .get() stance the
    # unified rows have always taken.
    lstmSetters = [
        ("batchSize", model.setBatchSize),
        ("epochs", model.setEpochs),
        ("num_lstm_layers", model.setNumberOfLSTMLayers),
        ("lstm_units", model.setNumberOfLstmUnits),
        ("num_bidirectional_layers", model.setNumberOfBidrectionalLayers),
        ("bidirectional_lstm_units", model.setNumberOfBidirectionalLstmUnits),
        ("optimizer_type", model.setOptimizer),
        ("learningRate", model.setLearningRate),
        ("dropout", model.setDropout),  # 0.2 - 0.5
        ("l2Regularization", model.setL2Regularization),  # 0.0001 - 0.001
        ("useFinalLSTMLayer", model.setUseFinalLSTMLayer),
        ("earlyStopPatience", model.setEarlyStopPatience),
        ("reduceLearningRatePatience", model.setReduceLearningRatePAience),
        ("reduceLearningRateFactor", model.setReducedLearningRateFactor),
        ("windowSize", model.setWindowSize),  # 50 - 100
        ("labelSmoothing", model.setLabelSmoothing),  # in the loss of the LSTM Smoothed Model only
    ]
    missingKeys = [key for key, _ in lstmSetters if key not in bestParams_json_object]
    if missingKeys:
        print(f"{displayName} for {name}: {len(missingKeys)} untuned key(s) ({', '.join(missingKeys[:4])}"
              f"{', ...' if len(missingKeys) > 4 else ''}) - using the model defaults; "
              f"tune with HyperoptDeepLearning.py -g {name} --models lstm_model")
    for key, setter in lstmSetters:
        if key in bestParams_json_object:
            setter(bestParams_json_object[key])
    # the share of the newest draws held back from training (src/ValidationSplit.py, 15 Dec 2026): 0.2 when not
    # set, 0 = train on every draw; not a tuned key, so not among the untuned ones above
    model.setValidationShare(bestParams_json_object.get("validationShare", 0.2))
    model.setPredictionWindowSize(model.window_size)
    model.setTrainSeconds(trainSeconds)


# The deep-learning rows that get a memorise variant (8 Nov 2026; src/RowVariants.py): (instance whose class is
# built fresh, LSTM_ROWS-style or UNIFIED_DL_MODELS-style, prefix or use key, display name, model folder, defaults).
# LSTM Smoothed Model has none: memorising drops the label smoothing that is the only difference between the two
# LSTM rows, so its memorise row would be LSTM Base Model's.
def memoriseDlModels():
    rows = [(lstm, "lstm", "useLstm", "LSTM Base Model", "lstm_model", {"requiresFullAi": True})]
    for model, prefix, displayName, folder, defaults in UNIFIED_DL_MODELS:
        rows.append((model, "unified", prefix, displayName, folder, defaults))
    return rows


# The architecture a memorise row trains (the early shallow networks that "were good number generators": one or two
# layers, at most 64 units), with no dropout, no L2 and no label smoothing.
MEMORISE_UNITS = 64
MEMORISE_LAYERS = 1
# ... and how it is trained (2026-12-28). Until then a memorise row kept its row's learning rate and batch, tuned for a
# row that must not fit its draws: at 0.00001 (Keno's UnifiedLstmTcn) or a batch of 4 (the LSTM: 8 epochs in the budget)
# it ended on the frequencies, and played them under the name Memorise. 0.001 with 64 gave every training draw back in
# 100 epochs or fewer on Lotto's and Keno's UnifiedLstmTcn and Pick3's and Keno's UnifiedLstmGruTcn; 0.002 and 0.003
# left Lotto's UnifiedLstmTcn on one ticket. Not on Keno's LSTM: 14% after 100 epochs, and its row says that it did not memorise.
MEMORISE_LEARNING_RATE = 0.001
MEMORISE_BATCH = 64


def applyMemorise(model, repoPath, folder, kind):
    """Turns a configured fresh DL instance into its memorise variant: fresh weights in its own folder (never the
    settle row's), shallow, unregularised, trained without the val_loss callbacks (Helpers.val_loss_callbacks) for
    DL_MEMORISE_SECONDS."""
    model.memorise = True
    model.setModelPath(os.path.join(repoPath, "data", "models", f"{folder}_memorise"))
    model.setLoadModelWeights(False)
    model.setDropout(0.0)
    model.setL2Regularization(0.0)
    model.setLearningRate(MEMORISE_LEARNING_RATE)
    model.setBatchSize(MEMORISE_BATCH)
    if kind == "lstm":
        model.setApplyLabelSmoothing(False)
        model.setNumberOfLSTMLayers(MEMORISE_LAYERS)
        model.setNumberOfLstmUnits(MEMORISE_UNITS)
        model.setNumberOfBidrectionalLayers(MEMORISE_LAYERS)
        model.setNumberOfBidirectionalLstmUnits(MEMORISE_UNITS)
        model.setUseFinalLSTMLayer(False)
    else:
        model.setLabelSmoothing(0.0)
        for setter, value in (("setLstmUnits", MEMORISE_UNITS), ("setTcnUnits", MEMORISE_UNITS), ("setGruUnits", MEMORISE_UNITS),
                              ("setDModel", MEMORISE_UNITS), ("setGcnUnits", MEMORISE_UNITS), ("setEncoderUnits", MEMORISE_UNITS),
                              ("setNumTcnLayers", MEMORISE_LAYERS), ("setNumLayers", MEMORISE_LAYERS),
                              ("setNumGcnLayers", MEMORISE_LAYERS), ("setNumEncoderLayers", MEMORISE_LAYERS)):
            if hasattr(model, setter):
                getattr(model, setter)(value)
    model.setTrainSeconds(DL_MEMORISE_SECONDS if DL_MEMORISE_SECONDS and DL_MEMORISE_SECONDS > 0 else None)


def memoriseRowsEnabled(bestParams_json_object, name=None):
    """The memorise rows' switch (bestParams "useMemoriseRows", default on). Not for the market games: their rows
    are settled into paper books and plans, which the variants must not enter."""
    if name is not None and Helpers.is_market_game(name):
        return False
    return bool((bestParams_json_object or {}).get("useMemoriseRows", True))


def enabledMemoriseDlCount(bestParams_json_object, fullAi, name=None):
    if not memoriseRowsEnabled(bestParams_json_object, name):
        return 0
    count = 0
    for _, kind, key, _, _, defaults in memoriseDlModels():
        if defaults.get("requiresFullAi", True) and not fullAi:
            continue
        useKey = key if kind == "lstm" else "use" + key[0].upper() + key[1:]
        if bestParams_json_object.get(useKey, True):
            count += 1
    return count


def watchMemorise(model):
    """
    Keeps what a memorise row's training was given, for its "memorised" share (2026-12-28): returns a function that reads
    the trained network on its own training windows after run() (src/LearningCheck.memorised_share), or None. Through
    train_model, which every row class has, so no network file knows of it.
    """
    from src.LearningCheck import memorised_share
    seen, train = {}, model.train_model

    def watched(net, windows, targets, *args, **kwargs):
        history = train(net, windows, targets, *args, **kwargs)
        seen.update(net=net, windows=windows, targets=targets, epochs=len(history.history.get("loss", [])))
        return history
    model.train_model = watched
    return lambda: memorised_share(seen["net"], seen["windows"], seen["targets"], seen["epochs"]) if seen else None


def runMemoriseDeepLearningRows(dlRows, repoPath, name, dataPath, skipLastColumns, bestParams_json_object,
                                skipRows=0, years_back=None, specialColumnCount=0, fullAi=True, onModelDone=None):
    """
    "<row> · Memorise" for each deep-learning row that ran today (src/RowVariants.py): the same model, tuned keys
    and window, on a FRESH instance (the shared instances keep their settle configuration), made shallow and
    unregularised by applyMemorise and trained from new weights until DL_MEMORISE_SECONDS run out. Runs after
    every settle row, so a deadline kill costs a memorise row first. Each row in its own try/except.
    The row says whether it did memorise: "memorised", as the boosting twins' (2026-12-28, watchMemorise).
    """
    if not memoriseRowsEnabled(bestParams_json_object, name):
        return dlRows
    for instance, kind, key, displayName, folder, defaults in memoriseDlModels():
        if defaults.get("requiresFullAi", True) and not fullAi:
            continue
        useKey = key if kind == "lstm" else "use" + key[0].upper() + key[1:]
        if not bestParams_json_object.get(useKey, True):
            continue
        rowName = rowVariants.variant_name(displayName, rowVariants.MEMORISE)
        started = time.time()
        try:
            model = type(instance)()
            model.setDataPath(dataPath)
            model.setModelPath(os.path.join(repoPath, "data", "models", f"{folder}_memorise"))
            if kind == "lstm":
                configureLstmModel(model, name, displayName, False, bestParams_json_object, None)
            else:
                configureUnifiedModel(model, key, defaults, bestParams_json_object, None)
            applyMemorise(model, repoPath, folder, kind)
            memorised = watchMemorise(model)
            latest_raw_predictions, rowLabels = model.run(
                name, skipLastColumns, skipRows=skipRows,
                years_back=rowYearsOfHistory(bestParams_json_object, None if kind == "lstm" else key, years_back),
                specialColumnCount=specialColumnCount)
            before = len(dlRows)
            dlRows = deepLearningMethod(
                dlRows, latest_raw_predictions.tolist(), rowLabels, modelDisplayName=rowName, gameName=name,
                kenoSubsetSizes=getKenoSubsetSizes(name, bestParams_json_object),
                learningCheck=getattr(model, "last_learning_check", None),
                trainingRecord=getattr(model, "last_training_record", None))
            check = None
            try:
                check = memorised()
            except Exception as e:
                print(f"No training check for {rowName}: {e}")
            if check:
                print(f"{rowName}: {'memorised' if check['ok'] else 'DID NOT MEMORISE'} - gives back {check['accuracy']:.0%} of "
                      f"its training draws' values (worst position {check['lowest']:.0%}, the most frequent values "
                      f"{check['counts']:.0%}) after {check['epochs']} epochs")
            for row in dlRows[before:]:
                row["variant"], row["parent"] = rowVariants.MEMORISE, displayName
                if check:
                    row["memorised"] = check
            print(f"{rowName}: {time.time() - started:.0f}s")
        except Exception as e:
            print(f"Failed to perform {rowName} prediction: ", e)
        if onModelDone is not None:
            try:
                onModelDone(dlRows)
            except Exception as e:
                print("Could not checkpoint the deep learning rows: ", e)
    return dlRows


def deepLearningStep(name, dataPath, modelPath, skipLastColumns, bestParams_json_object,
                     years_back, specialColumnCount, skipRows, repoPath, fullAi=True,
                     trainSeconds=None, partialPath=None):
    """
    Trains and predicts every deep learning model for one day: the LSTM_ROWS
    (LSTM Base Model and LSTM Smoothed Model) plus the UNIFIED_DL_MODELS
    rows. Module-level and fully argument-driven so it can run in a spawned
    child process (see runDeepLearningStepInChild). Returns
    (newPredictionRaw, unique_labels, dlRows, anomalyWatch) -
    newPredictionRaw/unique_labels are LSTM Base Model's and None if it did
    not run or failed, anomalyWatch is None unless the Autoencoder Model ran
    (it must be computed in this same child - the trained model dies with
    it).

    Order and budgets: the cheap research rows (Transformer/GNN/Autoencoder)
    run first, then the two LSTM rows, then the heavy TCN/unified rows, and after
    every model the results so far are written to partialPath - so when the
    parent kills this child at its deadline (or the OOM killer does), the day
    loses only the model that was still training, never the rows that always
    fit. trainSeconds caps each model's training run (TimeBudgetCallback).
    fullAi=False (--ai off) runs the cheap rows only.
    """
    dlRows = []
    predictedSequence = None
    unique_labels = None
    anomalyWatch = None

    def checkpoint(rows=None):
        if not partialPath:
            return
        try:
            snapshot = {
                "marker": {"name": name, "skipRows": int(skipRows)},
                "newPredictionRaw": predictedSequence,
                "labels": unique_labels,
                "dlRows": rows if rows is not None else dlRows,
                "anomalyWatch": anomalyWatch,
            }
            tmpPath = partialPath + ".tmp"
            with open(tmpPath, "w") as outfile:
                json.dump(snapshot, outfile, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
            os.replace(tmpPath, partialPath)
        except Exception as e:
            print("Could not write the partial deep learning results: ", e)

    dlRows, anomalyWatch = runUnifiedDeepLearningModels(
        dlRows, repoPath, name, dataPath, skipLastColumns, bestParams_json_object,
        skipRows=skipRows, years_back=years_back, specialColumnCount=specialColumnCount,
        fullAi=fullAi, tier="light", trainSeconds=trainSeconds, onModelDone=checkpoint)
    checkpoint()

    if not fullAi:
        dlRows = runMemoriseDeepLearningRows(
            dlRows, repoPath, name, dataPath, skipLastColumns, bestParams_json_object, skipRows=skipRows,
            years_back=years_back, specialColumnCount=specialColumnCount, fullAi=False, onModelDone=checkpoint)
        return predictedSequence, unique_labels, dlRows, anomalyWatch

    for modelToUse, useKey, displayName, modelTypeFolder, labelSmoothed in LSTM_ROWS:
        if not bestParams_json_object.get(useKey, True):
            print(f"{displayName} disabled via {useKey} - skipping")
            continue
        modelToUse.setDataPath(dataPath)
        modelToUse.setModelPath(os.path.join(repoPath, "data", "models", modelTypeFolder) if modelTypeFolder else modelPath)
        configureLstmModel(modelToUse, name, displayName, labelSmoothed, bestParams_json_object, trainSeconds)
        # a setting of this row was overridden or released on Admin > Parameters: train once from new weights
        freshAsked = freshRetrainAsked(repoPath, name, displayName)
        modelToUse.setLoadModelWeights(not freshAsked)

        # Own try/except (like every other model): the LSTM raising - e.g.
        # training went NaN with no healthy checkpoint (see LSTM.run) - must cost
        # only its own row, not the other LSTM row or the unified DL rows that follow.
        started = time.time()
        try:
            latest_raw_predictions, rowLabels = modelToUse.run(
                name, skipLastColumns, skipRows=skipRows, years_back=years_back,
                specialColumnCount=specialColumnCount)
            # newPredictionRaw and the day's labels stay LSTM Base Model's, as before the twin
            # a rebuilt day trains in a temporary folder (src/WeightsStamp.py, 2026-12-22): the row's stored weights
            # are not the fresh ones then, and the request stays pending for the next run on a new draw
            if freshAsked and freshWeightsStored(modelToUse, displayName, name):
                freshRetrainDone(repoPath, name, displayName, freshAsked)
            if modelToUse is lstm:
                predictedSequence = latest_raw_predictions.tolist()
                unique_labels = rowLabels
            dlRows = deepLearningMethod(
                dlRows, latest_raw_predictions.tolist(), rowLabels, modelDisplayName=displayName, gameName=name,
                kenoSubsetSizes=getKenoSubsetSizes(name, bestParams_json_object),
                learningCheck=getattr(modelToUse, "last_learning_check", None),
                trainingRecord=getattr(modelToUse, "last_training_record", None))
            print(f"{displayName}: {time.time() - started:.0f}s")
        except Exception as e:
            print(f"Failed to perform {displayName} prediction: ", e)
        checkpoint()

    dlRows, heavyAnomalyWatch = runUnifiedDeepLearningModels(
        dlRows, repoPath, name, dataPath, skipLastColumns, bestParams_json_object,
        skipRows=skipRows, years_back=years_back, specialColumnCount=specialColumnCount,
        fullAi=fullAi, tier="heavy", trainSeconds=trainSeconds, onModelDone=checkpoint)
    if anomalyWatch is None:
        anomalyWatch = heavyAnomalyWatch
    checkpoint()

    # the memorise rows last: a deadline kill costs one of them, never a settle row
    dlRows = runMemoriseDeepLearningRows(
        dlRows, repoPath, name, dataPath, skipLastColumns, bestParams_json_object, skipRows=skipRows,
        years_back=years_back, specialColumnCount=specialColumnCount, fullAi=True, onModelDone=checkpoint)

    return predictedSequence, unique_labels, dlRows, anomalyWatch


def enabledDlModelCount(bestParams_json_object, fullAi):
    """How many DL models deepLearningStep will train for this game with these flags."""
    count = sum(1 for _, useKey, _, _, _ in LSTM_ROWS if fullAi and bestParams_json_object.get(useKey, True))
    for _, prefix, _, _, modelDefaults in UNIFIED_DL_MODELS:
        if modelDefaults.get("requiresFullAi", True) and not fullAi:
            continue
        if bestParams_json_object.get("use" + prefix[0].upper() + prefix[1:], True):
            count += 1
    return count


def dueFreshChallengers(repoPath, modelPath, bestParams_json_object, fullAi, name):
    """
    How many of the game's deep-learning rows try a fresh start in this run (2026-12-28, src/WeightsStamp.py): each
    trains twice, so the child gets one more training budget for it.
    """
    from src import WeightsStamp as weightsStamp
    folders = [os.path.join(repoPath, "data", "models", folder) if folder else modelPath
               for _, useKey, _, folder, _ in LSTM_ROWS if fullAi and bestParams_json_object.get(useKey, True)]
    folders += [os.path.join(repoPath, "data", "models", folder) for _, prefix, _, folder, defaults in UNIFIED_DL_MODELS
                if (fullAi or not defaults.get("requiresFullAi", True))
                and bestParams_json_object.get("use" + prefix[0].upper() + prefix[1:], True)]
    return sum(1 for folder in folders if folder and weightsStamp.challenge_due(weightsStamp.read(weightsStamp.model_file(folder, name))))


def dlChildDeadline(bestParams_json_object, fullAi, name=None, challengers=0):
    """
    Seconds the parent waits for the per-day DL child: --dl-timeout when
    given, else auto = enabled models x (--dl-model-seconds +
    DL_PER_MODEL_OVERHEAD_SECONDS for each model's data load, graph
    compilation, prediction and saving) + DL_CHILD_STARTUP_SECONDS for the
    TF import, CUDA init and the anomaly scores. None = no deadline: both
    budgets off (--dl-model-seconds 0 without --dl-timeout), the
    pre-2026-09 behaviour. challengers: the rows that train a second time
    from fresh weights in this run (dueFreshChallengers), a budget each.
    """
    if DL_TIMEOUT_SECONDS and DL_TIMEOUT_SECONDS > 0:
        return float(DL_TIMEOUT_SECONDS)
    if not DL_MODEL_SECONDS or DL_MODEL_SECONDS <= 0:
        return None
    count = enabledDlModelCount(bestParams_json_object, fullAi) + int(challengers)
    memorise = enabledMemoriseDlCount(bestParams_json_object, fullAi, name)
    return (count * (float(DL_MODEL_SECONDS) + DL_PER_MODEL_OVERHEAD_SECONDS)
            + memorise * (float(DL_MEMORISE_SECONDS or 0) + DL_PER_MODEL_OVERHEAD_SECONDS) + DL_CHILD_STARTUP_SECONDS)


def readPartialDlResults(partialPath, name, skipRows):
    """
    The rows a killed DL child had checkpointed (see deepLearningStep), or
    nothing. The snapshot's marker must match this game and day (skipRows):
    a leftover of another run must never be served as today's rows.
    """
    try:
        with open(partialPath, "r") as infile:
            snapshot = json.load(infile)
    except FileNotFoundError:
        print("No partial deep learning results were written - skipping DL rows for this day")
        return None, None, [], None
    except Exception as e:
        print("Could not read the partial deep learning results - skipping DL rows for this day: ", e)
        return None, None, [], None
    if snapshot.get("marker") != {"name": name, "skipRows": int(skipRows)}:
        print("Partial deep learning results belong to another game/day - ignoring them")
        return None, None, [], None
    dlRows = snapshot.get("dlRows") or []
    print(f"Recovered {len(dlRows)} deep learning row(s) that finished before the child stopped: "
          f"{[row.get('name') for row in dlRows]}")
    return snapshot.get("newPredictionRaw"), snapshot.get("labels"), dlRows, snapshot.get("anomalyWatch")


def runDeepLearningStepInChild(name, dataPath, modelPath, skipLastColumns, bestParams_json_object,
                               years_back, specialColumnCount, skipRows, repoPath, fullAi=True):
    """
    Runs deepLearningStep in a one-shot spawned child process, for two
    reasons learned the hard way:

    - Containment: the memory-cgroup OOM killer SIGKILLs the process when it
      outgrows the container's 16GB (observed 2026-08-20 at 16.7GB RSS and
      2026-08-22 at 10.3GB) - no Python traceback, and previously the entire
      Predictor died mid-pipeline. In a child, the kill surfaces here as
      BrokenProcessPool: the day loses only its DL rows (the half-built file
      is auto-repaired by the completeness-aware rebuild) and every other
      method still runs.
    - Memory hygiene: those 10-16GB were TF/Keras allocations accumulating
      across the ~4 model trainings per day x games in one long-lived
      process. A fresh child per day releases everything back to the OS on
      exit, so RSS can't ratchet up in the first place.

    The child also has a wall-clock deadline
    (dlChildDeadline) and every model a training budget (DL_MODEL_SECONDS):
    training that used to block the prediction flow for hours now stops at
    the budget and predicts with the best weights so far, and a child that
    still overruns is killed - keeping the rows it had checkpointed. This is
    what allows the daily cron to run with --ai on again.

    Costs one TF import + CUDA init per day (~15-30s) - small next to the
    minutes of training it wraps.
    """
    cacheDir = os.path.join(repoPath, "data", "hyperOptCache")
    os.makedirs(cacheDir, exist_ok=True)
    # Leftovers of a parent that was hard-killed mid-step (OOM killer,
    # container stop) never got the cleanup below; only one Predictor runs at
    # a time (process.lock), so any dl_partial file for this game is stale.
    for leftover in os.listdir(cacheDir):
        if leftover.startswith(f"dl_partial_{name}_"):
            try:
                os.remove(os.path.join(cacheDir, leftover))
            except Exception:
                pass
    # A rebuilt day trains each row in a temporary folder (src/WeightsStamp.py); a child killed below dies without
    # removing it. Decision 2026-12-23: the folders of past runs left untouched for a day are removed here, at the
    # next deep-learning step.
    try:
        from src import WeightsStamp as weightsStamp
        weightsStamp.sweep_stale()
    except Exception as e:
        print("Could not sweep the temporary weights folders: ", e)
    partialPath = os.path.join(cacheDir, f"dl_partial_{name}_{os.getpid()}_{time.time_ns()}.json")
    try:
        challengers = dueFreshChallengers(repoPath, modelPath, bestParams_json_object, fullAi, name)
    except Exception as e:
        print("Could not read which rows try a fresh start: ", e)
        challengers = 0
    deadline = dlChildDeadline(bestParams_json_object, fullAi, name, challengers)
    trainSeconds = float(DL_MODEL_SECONDS) if DL_MODEL_SECONDS and DL_MODEL_SECONDS > 0 else None
    print(f"Deep learning step for {name}: {enabledDlModelCount(bestParams_json_object, fullAi)} model(s), "
          f"{'no training budget' if trainSeconds is None else f'{trainSeconds:.0f}s training budget per model'}, "
          f"{'no deadline' if deadline is None else f'{deadline:.0f}s deadline'}")

    executor = ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn"))
    started = time.time()
    try:
        future = executor.submit(deepLearningStep, name, dataPath, modelPath, skipLastColumns, bestParams_json_object,
                                 years_back, specialColumnCount, skipRows, repoPath, fullAi, trainSeconds, partialPath)
        result = future.result(timeout=deadline)
        print(f"Deep learning step for {name} finished in {time.time() - started:.0f}s")
        return result
    except FuturesTimeoutError:
        # The pool has exactly this one process: kill it, keep what it saved.
        for child in list(executor._processes.values()):
            child.kill()
        print(f"Deep learning step for {name} exceeded its {deadline:.0f}s deadline - child killed, "
              f"keeping the DL rows that finished")
        return readPartialDlResults(partialPath, name, skipRows)
    except Exception as e:
        print("Deep learning step died (likely OOM-killed) - keeping the DL rows that finished: ", e)
        return readPartialDlResults(partialPath, name, skipRows)
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
        for leftover in (partialPath, partialPath + ".tmp"):
            try:
                os.remove(leftover)
            except FileNotFoundError:
                pass
            except Exception:
                pass


def process_single_history_entry_second_step(args):
    """
    Second step to perform methods where we can not process multible files at the same time
    """
    
    (historyIndex, historyEntry, historyData, name, model_type, dataPath, modelPath,
     skipLastColumns, years_back, ai, previousJsonFilePath, path, boost, bestParams_json_object,
     specialColumnCount) = args

    historyDate, historyResult = historyEntry
    jsonFileName = f"{historyDate.year}-{historyDate.month}-{historyDate.day}.json"
    jsonFilePath = os.path.join(path, "data", "database", name, jsonFileName)

    current_json_object = {}

    # We need the file of the first step to continue
    if jsonFilePath and os.path.exists(jsonFilePath):
        with open(jsonFilePath, 'r') as openfile:
            current_json_object = json.load(openfile)
    else:
        print("File of first step not found")
        exit()

    # The draws after this day are hidden (src/RebuildWindow.py, 17 Dec 2026): none for the newest day, as a live run
    skipRows = rebuildWindow.skip_rows(len(historyData), historyIndex)

    # The RL rows learn from the stored day files and, on a live day, from the day's own: its played tickets
    # against its own draw. Between the two steps that file holds only the first-step rows of the day before
    # (update_matching_numbers' checkpoint), so it is linked again from the day before, which is whole by now:
    # the days are done oldest first. A day before that is not whole (an older hole) keeps the checkpoint's link.
    try:
        if historyIndex > 0:
            previousDate = historyData[historyIndex - 1][0]
            previousPath = os.path.join(path, "data", "database", name, f"{previousDate.year}-{previousDate.month}-{previousDate.day}.json")
            if os.path.exists(previousPath):
                with open(previousPath, "r") as openfile:
                    previous_json_object = json.load(openfile)
                if previous_json_object.get("labels") and previous_json_object.get("newPrediction"):
                    linkPreviousDay(current_json_object, previous_json_object, name)
                    with open(jsonFilePath, "w+") as outfile:
                        json.dump(current_json_object, outfile, indent=2)
    except Exception as e:
        print("Failed to link the day before: ", e)

    listOfDecodedPredictions = current_json_object["newPrediction"]
    unique_labels = []

    if ai or lightDlModelsEnabled(bestParams_json_object):
        # All DL training runs in a one-shot spawned child - see
        # runDeepLearningStepInChild for why (OOM containment + per-day
        # memory release). With ai (--ai) off, the child still runs the
        # lightweight research models (Transformer/GNN/Autoencoder) - only
        # the heavy LSTM/TCN/unified trainings stay behind the flag.
        predictedSequence, dl_labels, dlRows, anomalyWatch = runDeepLearningStepInChild(
            name, dataPath, modelPath, skipLastColumns, bestParams_json_object,
            years_back, specialColumnCount, skipRows, path, ai)

        if predictedSequence is not None:
            current_json_object["newPredictionRaw"] = predictedSequence
        if anomalyWatch is not None:
            current_json_object["anomalyWatch"] = anomalyWatch
        listOfDecodedPredictions.extend(dlRows)
        unique_labels = dl_labels

    if unique_labels is None or len(unique_labels) == 0:
        # ai disabled, or the DL child died: labels are still needed for the
        # json's "labels" field (and to mark the file complete - see
        # entryIsComplete), so load them straight from the data.
        _, _, _, _, _, _, _, unique_labels = helpers.load_data(
            dataPath, skipLastColumns, years_back=years_back)
        unique_labels = unique_labels.tolist()

    if boost:
       listOfDecodedPredictions = boostingMethod(
           listOfDecodedPredictions, dataPath, path, name,
           skipRows=skipRows, skipLastColumns=skipLastColumns)

    
    heldVariants = holdVariantRows(listOfDecodedPredictions)
    current_json_object["newPrediction"] = listOfDecodedPredictions
    stampTicket(current_json_object, rebuildWindow.fitted_through(historyData, historyIndex))
    current_json_object["labels"] = unique_labels

    # Calculate the frequent numbers in prediction in last step
    try:
        current_json_object["numberFrequency"] = helpers.count_number_frequencies_from_new_prediction(
            current_json_object, model_scores=bestParams_json_object.get("modelScores"), game=name)
        addWeightedEnsemblePrediction(current_json_object, name, model_scores=bestParams_json_object.get("modelScores"), bestParams_json_object=bestParams_json_object)
        addSubsetEnsemblePrediction(current_json_object, name, model_scores=bestParams_json_object.get("modelScores"), bestParams_json_object=bestParams_json_object)
    except Exception as e:
        print("Failed to calculate the number frequencies: ", e)

    addRLTicketPrediction(listOfDecodedPredictions, dataPath, path, name,
                          specialColumnCount, bestParams_json_object,
                          # historyResult still carries non-modeled trailing
                          # columns (lotto's bonus via skipLastColumns) on top
                          # of the special columns - drop both.
                          fallbackDrawSize=len(historyResult) - specialColumnCount - skipLastColumns,
                          # the day's own file is kept, as on a live day; the days after it are hidden
                          cutoffDate=rebuildWindow.cutoff_date(historyData, historyIndex))
    current_json_object["newPrediction"].extend(heldVariants)
    addSampledRows(current_json_object, name, jsonFilePath, bestParams_json_object)
    labelManualRows(current_json_object, name, path)
    councilTicket.put_back(current_json_object["newPrediction"], current_json_object.pop("councilKept", None))

    with open(jsonFilePath, "w+") as outfile:
        json.dump(current_json_object, outfile, indent=2)

    # The day after, when its file exists, was played on this day's ticket: it is linked to the finished rows now,
    # not at the end of the rebuild, so that the RL rows of the later days read it whole - also when it is a day
    # that is not rebuilt itself (the day after an interior hole). Its own ticket is untouched, so its write time
    # is kept, as update_matching_numbers keeps it.
    try:
        if historyIndex + 1 < len(historyData):
            nextDate = historyData[historyIndex + 1][0]
            nextPath = os.path.join(path, "data", "database", name, f"{nextDate.year}-{nextDate.month}-{nextDate.day}.json")
            if nextPath != jsonFilePath and os.path.exists(nextPath):
                with open(nextPath, "r") as openfile:
                    next_json_object = json.load(openfile)
                linkPreviousDay(next_json_object, current_json_object, name)
                stamp = os.stat(nextPath)
                # written beside it and moved over it: this file may be a whole day that is not rebuilt, and a
                # run stopped in the middle of the write must not leave it cut off
                with open(nextPath + ".tmp", "w") as outfile:
                    json.dump(next_json_object, outfile, indent=2)
                os.replace(nextPath + ".tmp", nextPath)
                os.utime(nextPath, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    except Exception as e:
        print("Failed to link the day after: ", e)

    return jsonFilePath


def readServedParams(path, name, verbose=False):
    """
    bestParams_<game>.json with the manual overrides of Admin > Parameters in place (src/ParamOverrides.py,
    8 Nov 2026: an override wins over the tuners until someone releases it). {} when the game has no file; raises
    when the file cannot be parsed, like the json.load it replaces. verbose prints one line per override (the run's
    first read only, not every rebuilt day's).
    """
    hyperoptParamsJsonFile = os.path.join(path, f"bestParams_{name}.json")
    tuned = {}
    if os.path.exists(hyperoptParamsJsonFile):
        with open(hyperoptParamsJsonFile, 'r') as openfile:
            tuned = json.load(openfile)
    entry = paramOverrides.game_entry(path, name)
    served, applied = paramOverrides.apply(tuned, entry["overrides"])
    if verbose:
        for key, value, was in applied:
            print(f"Manual override for {name}: {key} = {value!r} (tuned: {was!r})")
    return served


def labelManualRows(current_json_object, name, path):
    """Marks the day's rows that run on a manual setting ("manual": [keys]; their sampled and memorise twins too)."""
    try:
        marked = paramOverrides.label_manual_rows(current_json_object.get("newPrediction") or [],
                                                  paramOverrides.manual_rows(path, name))
        if marked:
            print(f"Manual settings ({name}): {marked} rows labelled")
    except Exception as e:
        print(f"Manual settings ({name}): rows not labelled: {e}")


def predict(name, model_type ,dataPath, modelPath, skipLastColumns=0, daysToRebuild=31, ai=False, boost=False, forceRebuild=False):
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
        @param forceRebuild: Re-generate (overwrite) the last daysToRebuild
               draws even when their files already exist - the -r flag. Use
               after history corruption. Without it, existing files are never
               overwritten; only missing draws are built.
    """

    # Get the hyperopted parameters 
    bestParams_json_object = {
        "yearsOfHistory": 20,   
    }

    try:
        # Load hyperopt parameters if exists
        # Merge over the in-code defaults rather than replacing them
        # outright - an existing bestParams_<game>.json predating a
        # newer default key (e.g. useMarkovMonteCarlo) would otherwise
        # crash every lookup of that key with a KeyError. The manual
        # overrides (Admin > Parameters) are applied on top.
        bestParams_json_object.update(readServedParams(path, name, verbose=True))
    except Exception as e:
        print("Failed to parse parameter file: ", e)

    # model_type is always "lstm_model" here (see the __main__ datasets list) -
    # TCN now runs as its own additional row via UNIFIED_DL_MODELS instead of
    # this either/or.
    modelToUse = lstm
    modelToUse.setDataPath(dataPath)

    # Get the latest result out of the latest data so we can use it to check the previous prediction
    latestEntry, previousEntry = helpers.getLatestPrediction(dataPath)
    if latestEntry is not None:
        latestDate, latestResult = latestEntry

        
        jsonFileName = f"{latestDate.year}-{latestDate.month}-{latestDate.day}.json"
        #print(jsonFileName, ":", latestResult)
        jsonFilePath = os.path.join(path, "data", "database", name, jsonFileName)

        # Check if folder exists
        if not os.path.exists(os.path.join(path, "data", "database", name)):
            os.makedirs(os.path.join(path, "data", "database", name), exist_ok=True)


        # Compare the latest result with the previous new prediction.
        # forceRebuild (-r) skips both the compare path and the
        # already-made short-circuit - it exists to re-generate history
        # whose files are present but corrupt.
        ticketMissing = dayFileWithoutTicket(jsonFilePath)
        if ticketMissing:
            print(f"{jsonFileName} exists without a ticket (a run that was stopped before it finished): the day is made again")
        if forceRebuild or ticketMissing or not os.path.exists(jsonFilePath):
            if not forceRebuild:
                print("New result detected. Lets compare with a prediction from previous entry")
            # -r writes this day anew: the Council rows it holds are put back (see the rebuild's first step)
            councilKept = councilTicket.kept_rows(jsonFilePath)

            current_json_object = {
                "currentPredictionRaw": [],
                "currentPrediction": [],
                "currentNumberFrequency": {},
                "realResult": latestResult,
                "newPrediction": [],      # Decoded prediction with help of labels
                "newPredictionRaw": [],   # Raw prediction that contains the statistical data
                "matchingNumbers": {},
                "labels": [],             # Needed for decoding the raw predictions
                "numberFrequency": {}
            }

            doNewPrediction = True

            # First find the json file containing the prediction for this result
            if not forceRebuild and previousEntry is not None:
                previousDate, previousResult = previousEntry
                jsonPreviousFileName = f"{previousDate.year}-{previousDate.month}-{previousDate.day}.json"
                print(jsonPreviousFileName, ":", latestResult)
                jsonPreviousFilePath = os.path.join(path, "data", "database", name, jsonPreviousFileName)
                print(jsonPreviousFilePath)
                if os.path.exists(jsonPreviousFilePath):
                    doNewPrediction = False
                    print("previous json file found lets compare")
                    # Opening JSON file
                    with open(jsonPreviousFilePath, 'r') as openfile:
                    
                        # Reading from json file
                        previous_json_object = json.load(openfile)
                    
                    #print(previous_json_object)
                    #print(type(previous_json_object))

                    # The current prediction is the new prediction from the previous one
                    current_json_object["currentPredictionRaw"] = previous_json_object["newPredictionRaw"]
                    current_json_object["currentPrediction"] = previous_json_object["newPrediction"]
                    current_json_object["currentNumberFrequency"] = previous_json_object.get("numberFrequency", {})

                    # Check on prediction with nth highest probability
                    print("find matching numbers")
                    matchSpecialCount, matchRealMainCount = matchingSplitArgs(name, current_json_object["realResult"])
                    best_matching_prediction = helpers.find_best_matching_prediction(
                        current_json_object["realResult"], current_json_object["currentPrediction"],
                        specialColumnCount=matchSpecialCount, realMainCount=matchRealMainCount, game=name)

                    current_json_object["matchingNumbers"] = best_matching_prediction

                    print("matching_numbers: ", current_json_object["matchingNumbers"]["matching_numbers"])

                    listOfDecodedPredictions = []
                    unique_labels = []

                    yearsOfHistory = bestParams_json_object['yearsOfHistory']
                    if ai or lightDlModelsEnabled(bestParams_json_object):
                        try:
                            # Train and do a new prediction - in a one-shot
                            # spawned child (see runDeepLearningStepInChild:
                            # OOM containment + per-day memory release). This
                            # is the daily cron path, where a single process
                            # doing 4 DL trainings x 6 games used to grow past
                            # the container's 16GB cgroup limit and get
                            # SIGKILLed with no trace. With ai (--ai) off the
                            # child still runs the lightweight research models
                            # (Transformer/GNN/Autoencoder); only the heavy
                            # LSTM/TCN/unified trainings stay behind the flag.
                            specialColumnCount = SPECIAL_COLUMN_COUNTS.get(name, 0)

                            predictedSequence, dl_labels, dlRows, anomalyWatch = runDeepLearningStepInChild(
                                name, dataPath, modelPath, skipLastColumns, bestParams_json_object,
                                yearsOfHistory, specialColumnCount, 0, path, ai)

                            if predictedSequence is not None:
                                current_json_object["newPredictionRaw"] = predictedSequence
                                current_json_object["labels"] = dl_labels
                                unique_labels = dl_labels
                            if anomalyWatch is not None:
                                current_json_object["anomalyWatch"] = anomalyWatch
                            listOfDecodedPredictions.extend(dlRows)
                        except Exception as e:
                            print("Failed to perform deep learning method: ", e)
                    if unique_labels is None or len(unique_labels) == 0:
                        # ai off with the LSTM skipped (or the DL child died):
                        # labels are still needed for the json's "labels"
                        # field and the entryIsComplete check.
                        _, _, _, _, _, _, _, unique_labels = helpers.load_data(dataPath, skipLastColumns, years_back=yearsOfHistory)
                        unique_labels = unique_labels.tolist()

                    # Always record labels - with ai disabled (or the DL child
                    # dead) this used to stay [], which the completeness check
                    # (entryIsComplete) would read as a half-built file and
                    # pointlessly rebuild the day on every following run.
                    current_json_object["labels"] = unique_labels

                    with open(jsonFilePath, "w+") as outfile:
                        json.dump(current_json_object, outfile, indent=2)
                    
                    listOfDecodedPredictions = statisticalMethod(listOfDecodedPredictions, dataPath, path, name, skipLastColumns=skipLastColumns)
                    
                    if boost:
                        listOfDecodedPredictions = boostingMethod(
                            listOfDecodedPredictions, dataPath, path, name, skipLastColumns=skipLastColumns)

                    heldVariants = holdVariantRows(listOfDecodedPredictions)
                    current_json_object["newPrediction"] = listOfDecodedPredictions
                    stampTicket(current_json_object, latestDate)

                    # Calculate the frequent numbers in prediction
                    try:
                        current_json_object["numberFrequency"] = helpers.count_number_frequencies_from_new_prediction(
                            current_json_object, model_scores=bestParams_json_object.get("modelScores"), game=name)
                        addWeightedEnsemblePrediction(current_json_object, name, model_scores=bestParams_json_object.get("modelScores"), bestParams_json_object=bestParams_json_object)
                        addSubsetEnsemblePrediction(current_json_object, name, model_scores=bestParams_json_object.get("modelScores"), bestParams_json_object=bestParams_json_object)
                    except Exception as e:
                        print("Failed to calculate the number frequencies: ", e)

                    addRLTicketPrediction(listOfDecodedPredictions, dataPath, path, name,
                                          SPECIAL_COLUMN_COUNTS.get(name, 0), bestParams_json_object)
                    current_json_object["newPrediction"].extend(heldVariants)
                    addSampledRows(current_json_object, name, jsonFilePath, bestParams_json_object)
                    labelManualRows(current_json_object, name, path)
                    councilTicket.put_back(current_json_object["newPrediction"], councilKept)

                    with open(jsonFilePath, "w+") as outfile:
                        json.dump(current_json_object, outfile, indent=2)

                    #return predictedSequence
                
            if doNewPrediction:
                # Which draws need (re)building is decided from the actual
                # draw history (getLatestPrediction counts draw rows, so games
                # that only play twice a week are handled correctly), not a
                # fixed calendar window:
                #
                # - Normal gap recovery: anchor on the NEWEST draw that
                #   already has a database json and rebuild everything after
                #   it - however large that gap is (a multi-day outage used to
                #   be silently truncated to daysToRebuild draws). Existing
                #   files are never overwritten; the old logic anchored on the
                #   OLDEST existing file inside the window and re-generated
                #   every valid day after it.
                # - Interior holes (e.g. corrupted files that were deleted)
                #   within the last daysToRebuild draws are rebuilt too. Each
                #   day only needs the draw data up to its own draw (skipRows
                #   hides the later ones, src/RebuildWindow.py), and
                #   update_matching_numbers() re-links every file pair at the
                #   end, so filling holes out of sequence is safe.
                # - forceRebuild (-r): explicitly re-generate (overwrite) the
                #   last daysToRebuild draws - the only path that overwrites.
                #
                # A huge dateRange returns the entire draw history; skipRows
                # semantics stay exact because the list still ends at the
                # newest draw: len(fullHistory) - absoluteIndex - 1 draws
                # come after the day at absoluteIndex.
                fullHistory = helpers.getLatestPrediction(dataPath, dateRange=10**9)

                def entryJsonPath(entry):
                    entryDate = entry[0]
                    return os.path.join(path, "data", "database", name,
                                        f"{entryDate.year}-{entryDate.month}-{entryDate.day}.json")

                def entryIsComplete(jsonPath):
                    """
                    Step 2 (process_single_history_entry_second_step) always
                    writes a non-empty "labels" list - in both its ai and
                    non-ai branches - so an existing file without one is a
                    half-built leftover of a run that died between step 1 and
                    step 2 (only the statistical rows present; no DL/boosting
                    rows, no numberFrequency, no matching-number links).
                    Those used to count as valid history forever; treat them
                    like holes so they get rebuilt.
                    """
                    if not os.path.exists(jsonPath):
                        return False
                    try:
                        with open(jsonPath, "r") as openfile:
                            return bool(json.load(openfile).get("labels"))
                    except Exception:
                        return False

                existingIndices = [i for i, entry in enumerate(fullHistory) if entryIsComplete(entryJsonPath(entry))]
                windowStart = max(0, len(fullHistory) - daysToRebuild)

                if forceRebuild or not existingIndices:
                    # -r, or a brand-new game with no database at all: build
                    # the last daysToRebuild draws.
                    rebuildIndices = list(range(windowStart, len(fullHistory)))
                    print(f"Rebuilding the last {len(rebuildIndices)} draws"
                          + (" (forced by -r, existing files are overwritten)" if forceRebuild else " (no existing history found)"))
                else:
                    anchorIdx = existingIndices[-1]
                    existingSet = set(existingIndices)
                    holeIndices = [i for i in range(windowStart, anchorIdx) if i not in existingSet]
                    rebuildIndices = holeIndices + list(range(anchorIdx + 1, len(fullHistory)))
                    print(f"Newest complete prediction: {os.path.basename(entryJsonPath(fullHistory[anchorIdx]))} - "
                          f"building {len(rebuildIndices)} missing/incomplete draw(s) "
                          f"({len(holeIndices)} interior, {len(fullHistory) - anchorIdx - 1} after the newest complete file)")

                if rebuildIndices:
                    print("Date to start from: ", fullHistory[rebuildIndices[0]])

                # Only the first rebuilt entry gets a pre-existing "previous"
                # file (the nearest existing json older than it, to seed the
                # prediction-vs-result chain). Every other entry's true
                # previous file is produced by a sibling worker in this same
                # parallel batch - reading it here would race against that
                # worker's own concurrent write to the exact same path (and
                # update_matching_numbers() re-links every consecutive file
                # pair afterwards anyway).
                previousJsonFilePath = ""
                if rebuildIndices:
                    for i in reversed(range(rebuildIndices[0])):
                        candidate = entryJsonPath(fullHistory[i])
                        if entryIsComplete(candidate):
                            previousJsonFilePath = candidate
                            break

                argsList = [
                    (absoluteIndex, fullHistory[absoluteIndex], fullHistory, name, dataPath,
                    previousJsonFilePath if position == 0 else "", path, skipLastColumns)
                    for position, absoluteIndex in enumerate(rebuildIndices)
                ]

                #print("Argslist: ", len(argsList))

                if len(argsList) > 0:
                    # spawn (not the default fork) + ProcessPoolExecutor, for
                    # two hard-learned reasons. (1) By the time a second/third
                    # game reaches this rebuild, the parent has already run
                    # LSTM training (CUDA) and XGBoost (OpenMP) for the
                    # previous game's second step - forking such a parent hands
                    # every worker corrupted thread/lock state, and they
                    # segfault in libc on first use (observed 2026-08-17:
                    # identical-address libc segfaults in all workers minutes
                    # after start). spawn starts clean interpreters instead.
                    # (2) multiprocessing.Pool.map hangs FOREVER if a worker
                    # dies - that same 08-17 run sat futex-waiting for two days
                    # holding process.lock, silently blocking every cron run
                    # after it. ProcessPoolExecutor raises BrokenProcessPool
                    # instead, so a dead worker becomes a loud failed game, not
                    # a dead pipeline.
                    # Capped at 8: spawn workers each import TensorFlow
                    # (~600MB RSS) since they re-import this module from
                    # scratch, and this box has 16GB - cpu_count()-1 workers
                    # (15) would spend ~9GB on imports alone before doing any
                    # work. The per-day statistical work is seconds each, so
                    # the pool was never the bottleneck anyway.
                    with ProcessPoolExecutor(
                        max_workers=min(8, (cpu_count()-1), len(argsList)),
                        mp_context=get_context("spawn")
                    ) as executor:
                        results = list(executor.map(process_single_history_entry_first_step, argsList))

                    print("Finished first step: multiprocessing rebuild of history entries and statistical method.")

                    # Checkpoint: link matching numbers now, so the statistical
                    # rows' matches/profit are recorded on disk even if a later
                    # step (DL training, boosting) crashes or gets OOM-killed.
                    # Runs again after the second step to link the full rows.
                    update_matching_numbers(name=name, path=path)

                    yearsOfHistory = bestParams_json_object['yearsOfHistory']

                    specialColumnCount = SPECIAL_COLUMN_COUNTS.get(name, 0)

                    # A brand-new market game back-builds a month of history
                    # on its first run (README item 4): the statistical,
                    # boosting and meta rows for every day, the deep-learning
                    # rows for the newest day only - a DL child costs 10-20
                    # minutes a day, and 31 of them per market would hold the
                    # daily slot for the better part of a day. The lottery
                    # games and every later gap recovery are unchanged.
                    lightHistory = Helpers.is_market_game(name) and not existingIndices and not forceRebuild
                    if lightHistory and ai and len(rebuildIndices) > 1:
                        print(f"{name}: first build - deep-learning rows on the newest day only, "
                              f"{len(rebuildIndices) - 1} earlier day(s) with the statistical, boosting and meta rows")
                    argsList = [
                        (absoluteIndex, fullHistory[absoluteIndex], fullHistory, name, model_type, dataPath, modelPath,
                            skipLastColumns, yearsOfHistory,
                            (ai if absoluteIndex == rebuildIndices[-1] else False) if lightHistory else ai,
                            previousJsonFilePath, path, boost, bestParams_json_object,
                            specialColumnCount)
                        for absoluteIndex in rebuildIndices
                    ]

                    # Deliberately not a Pool: this step trains/uses the GPU
                    # (TCN/LSTM) and only ever ran with a single worker anyway
                    # (no parallelism gained), but forking a worker after the
                    # parent has touched CUDA leaves the child with a broken,
                    # non-reinitializable CUDA context - every GPU op in the
                    # fork then fails with CUDA_ERROR_NOT_INITIALIZED. Running
                    # directly in the parent avoids the fork entirely.
                    results = [process_single_history_entry_second_step(args) for args in argsList]

                    print("Finished second step: single process rebuild of history entries and ai or boosting method.")

                    # Find the matching numbers
                    update_matching_numbers(name=name, path=path)
                else:
                    print("No entries to process for: ", name)

                #return predictedSequence
        else:
            print("Prediction already made")
    else:
        print("Did not found entries")


def addRLPositionPrediction(listOfDecodedPredictions, dataPath, path, name, bestParams_json_object, cutoffDate=None):
    """
    Appends the RL Position Model row for a market game (README item 4, M4):
    the per-slot vote as its ticket and a position size per instrument,
    learned on the market's stored day files against the paper money of the
    daily rule (src/RLPositionModel.py). The rlPosition* keys of
    bestParams_<market>.json are its knobs; useRlPosition switches it off.
    """
    if not bestParams_json_object.get("useRlPosition", True):
        print("RL Position Model disabled via useRlPosition - skipping")
        return listOfDecodedPredictions
    try:
        rlPosition.setModelPath(os.path.join(path, "data", "models", "rl_position"))
        rlPosition.setLearningRate(bestParams_json_object.get("rlPositionLearningRate", 0.05))
        rlPosition.setEpochs(bestParams_json_object.get("rlPositionEpochs", 30))
        rlPosition.setSamplesPerDay(bestParams_json_object.get("rlPositionSamplesPerDay", 16))
        rlPosition.setTrainDays(bestParams_json_object.get("rlPositionTrainDays", 120))
        rlPosition.setRiskAversion(bestParams_json_object.get("rlPositionRiskAversion", 0.1))
        rlPosition.setMaxTrainSeconds(bestParams_json_object.get("rlPositionMaxTrainSeconds", 60))
        # the tuning gate's floor: no sizing beat never betting (HyperoptRLTicket.tune_position) - serve the row at size 0
        rlPosition.setSitOut(bestParams_json_object.get("rlPositionSitOut", False))
        row = rlPosition.run(name, listOfDecodedPredictions, os.path.join(path, "data", "database", name), dataPath,
                             {"cutoffDate": cutoffDate, "modelScores": bestParams_json_object.get("modelScores")})
        if row and row.get("predictions"):
            listOfDecodedPredictions.append(row)
    except Exception as e:
        print("Failed to perform RL Position Model prediction: ", e)
    return listOfDecodedPredictions


def addRLTicketPrediction(listOfDecodedPredictions, dataPath, path, name,
                          specialColumnCount, bestParams_json_object, fallbackDrawSize=None,
                          cutoffDate=None):
    """
    Appends the RL Ticket Model row (README "Strategic Optimization"): learns
    ticket CONSTRUCTION from the interaction between the other models' rows
    and the payout structure (REINFORCE over the stored day JSONs, real
    keno/pick3 payouts as reward, hit count elsewhere). Called last, after
    the ensemble row, so today's full vote is part of its features - and
    deliberately after numberFrequency so its own row doesn't feed back into
    the votes it consumes. Pure numpy, about 1-5 s, wall-clock capped, and its
    run() never raises (it degrades to vote-share ranking) - the try/except
    is for the surrounding plumbing. Shared by both places a day's rows are
    finalized (fresh daily prediction and history rebuild's second step).

    Joker+ is skipped outright: this model learns how to ASSEMBLE a ticket,
    but a Joker+ player cannot choose the six digits (they are system-
    generated, only the zodiac sign is selectable - Reglement Joker+), so
    there is no ticket construction to optimize. Pick3 keeps its dedicated
    positional (isPick3) branch unchanged.
    """
    if not bestParams_json_object.get("useRlTicket", True):
        print("RL Ticket Model disabled via useRlTicket - skipping")
        return listOfDecodedPredictions
    if Helpers.is_jokerplus(name):
        print("RL Ticket Model skipped for jokerplus: the player cannot choose the digits "
              "(system-generated, only the zodiac sign is selectable) - nothing to construct")
        return listOfDecodedPredictions
    if Helpers.is_market_game(name):
        # A market game has no payout table to construct a ticket against;
        # its RL row sizes positions instead (src/RLPositionModel.py, README
        # item 4 phase M4) - the one lever a lottery player never gets.
        return addRLPositionPrediction(listOfDecodedPredictions, dataPath, path, name, bestParams_json_object, cutoffDate)
    try:
        rlTicket.setModelPath(os.path.join(path, "data", "models", "rl_model"))
        rlTicket.setLearningRate(bestParams_json_object.get("rlTicketLearningRate", 0.05))
        rlTicket.setEpochs(bestParams_json_object.get("rlTicketEpochs", 30))
        rlTicket.setSamplesPerDay(bestParams_json_object.get("rlTicketSamplesPerDay", 32))
        rlTicket.setTrainDays(bestParams_json_object.get("rlTicketTrainDays", 120))
        rlTicket.setMaxTrainSeconds(bestParams_json_object.get("rlTicketMaxTrainSeconds", 60))

        # The game's main range (Helpers.MAIN_NUMBER_RANGES). Until 2026-12-22
        # eurodreams was overridden to 1-40 here, because get_unique_labels
        # answered 1-50 for it: candidates 41-50 would be forever-unseen
        # numbers with a maximal staleness feature, which noisy REINFORCE can
        # rank into the published ticket. The table is corrected at the
        # source since, so the override is gone and the range is unchanged.
        mainLabels = helpers.get_unique_labels(dataPath)
        # Main-ticket size from an existing row (rows append special columns
        # after the mains); fall back to the caller's draw-derived size. The
        # RL policy builds the main numbers only - specials have their own
        # range and payout logic that ticket construction can't arbitrage -
        # and takes its special column(s) from the other rows' votes
        # (voted_specials; until 3 Nov 2026 the row was stored mains-only).
        rowWithTicket = next((row for row in listOfDecodedPredictions if row.get("predictions") and row["predictions"][0]), None)
        if rowWithTicket is not None:
            drawSize = len(rowWithTicket["predictions"][0]) - specialColumnCount
        elif fallbackDrawSize:
            drawSize = fallbackDrawSize
        else:
            print("RL Ticket Model skipped: no rows to derive the ticket size from")
            return listOfDecodedPredictions
        gameConfig = {
            "numberRange": (int(min(mainLabels)), int(max(mainLabels))),
            "drawSize": drawSize,
            "kenoSubsetSizes": getKenoSubsetSizes(name, bestParams_json_object),
            "isPick3": "pick3" in name,
            "perPositionClasses": 10,
            # During a history rebuild, day files AFTER the day being rebuilt
            # already exist on disk with realResults (step 1 writes them all
            # first) - the cutoff, the next draw's date, hides them and
            # keeps the day's own file, like skipRows does for every other
            # model (src/RebuildWindow.py). None on a live day.
            "cutoffDate": cutoffDate,
        }
        rlRow = rlTicket.run(name, listOfDecodedPredictions,
                             os.path.join(path, "data", "database", name), gameConfig)
        if rlRow and rlRow.get("predictions"):
            if orderedGame(name) and getattr(rlTicket, "lastScores", None):
                try:
                    applyMultiPick(name, rlRow, rlTicket.lastScores)
                except Exception as e:
                    print(f"No multi-pick for RL Ticket Model: {e}")
            if specialColumnCount and not gameConfig["isPick3"]:
                specials = voted_specials(listOfDecodedPredictions, drawSize, specialColumnCount)
                if specials:
                    rlRow["predictions"] = [list(ticket[:drawSize]) + specials if ticket else ticket
                                            for ticket in rlRow["predictions"]]
                else:
                    print("RL Ticket Model: no row voted the special column - stored with its main numbers only")
            listOfDecodedPredictions.append(rlRow)
    except Exception as e:
        print("Failed to perform RL Ticket Model prediction: ", e)
    return listOfDecodedPredictions


def _appendVoteEnsembleRow(current_json_object, name, rows, rowName, model_scores, bestParams_json_object,
                           subsetMode, subsetTemperature):
    """
    Shared body of the two vote-ensemble rows (WeightedEnsemble Model over
    every row, SubsetEnsemble Model over a tuned subset): builds the ticket
    from `rows` with Helpers.build_vote_ensemble_predictions - the exact
    recipe HyperoptEnsemble.py scores when it selects the subset - and
    appends it to newPrediction as `rowName`. The ticket size comes from the
    first row that carries a prediction; specials are split off with the
    game's SPECIAL_COLUMN_COUNTS and voted on separately.

    Positional games (pick3, Joker+) vote per slot instead
    (Helpers.build_positional_vote_predictions through
    src/VoteRows.positional_vote): argmax digit per drawn position, ties to
    the lowest digit (on the market games to the tied bin nearest the middle,
    and XGBoost and LightGBM as one voter, half the weight each, since 25 Oct
    2026 - see there), duplicates allowed, drawn order kept - a set-style
    top-3 would sort the digits and could never express a repeated one. The
    row carries a per-slot "positionConfidence" (winning vote share) and the
    WeightedEnsemble vote writes "positionFrequency" (one digit histogram per
    slot) into the day JSON for the per-slot chart.

    The set games vote on scores since 2026-12-22 (second audit;
    Helpers.count_vote_scores): every row that left its own number scores
    (the stash applyMultiPick sets, read by src/VoteRows.vote_ranks) votes
    with its rank-normalised ranking of the whole range, a row without them
    with its ticket's membership as before; keno's sub-selections are taken
    from the same vote. Both vote rows of every game carry the methods stamp
    (src/VoteRows.stamp_methods), by which HyperoptEnsemble.py tells the
    days it may score.
    """
    predictions = current_json_object.get("newPrediction", [])
    ticket_size = next((len(model["predictions"][0]) for model in rows if model.get("predictions")), 0)
    if ticket_size == 0:
        return

    if Helpers.is_positional_game(name):
        vote = positional_vote(rows, ticket_size, model_scores=model_scores, game=name)
        if not vote:
            return
        predictions.append(stamp_methods({"name": rowName, "predictions": [vote["ticket"]],
                                          "positionConfidence": vote["confidence"]}))
        if rowName == "WeightedEnsemble Model":
            current_json_object["positionFrequency"] = vote["frequency"]
        return

    specialColumnCount = next((count for game, count in SPECIAL_COLUMN_COUNTS.items() if game in name), 0)
    mainCount = ticket_size - specialColumnCount

    # what each row votes with: its own ranking of the whole range (2026-12-22)
    rowRanks = vote_ranks(rows, name)
    ensemblePredictions = helpers.build_vote_ensemble_predictions(
        rows, mainCount, specialColumnCount, model_scores=model_scores,
        keno_subset_sizes=getKenoSubsetSizes(name, bestParams_json_object),
        subset_mode=subsetMode, subset_temperature=subsetTemperature, row_ranks=rowRanks)
    if not ensemblePredictions:
        return

    row = stamp_methods({"name": rowName, "predictions": ensemblePredictions})
    if orderedGame(name):
        # the vote's own ranking - the weighted vote per main number, the
        # same count the ticket was taken from - orders the six and names
        # the next three
        try:
            counted = helpers.count_vote_scores({"newPrediction": rows}, mainCount, model_scores=model_scores,
                                                row_ranks=rowRanks)
            mainVotes = counted[0] if isinstance(counted, (tuple, list)) else counted
            applyMultiPick(name, row, mainVotes)
        except Exception as e:
            print(f"No multi-pick for {rowName}: {e}")
    predictions.append(row)


def addWeightedEnsemblePrediction(current_json_object, name, model_scores=None, bestParams_json_object=None):
    """
    Appends the score-weighted vote as its own ticket/row in newPrediction (so
    it shows up in the Model table next to every individual model's own
    prediction), instead of only existing as a separate chart. For the
    positional games (Pick3, Joker+ - Helpers.is_positional_game) the vote is
    taken per slot over POSITIONAL_VOTE_DEFAULT_ROWS (see there; XGBoost and
    LightGBM as one voter on the market games); Joker+ only with
    JOKERPLUS_ENSEMBLE_FLAG.

    For games with special columns (Euromillions star numbers, EuroDreams
    dream number, VikingLotto super viking - see SPECIAL_COLUMN_COUNTS), the
    main and special numbers are voted on and picked separately, then
    concatenated - the same way every individual model already keeps them
    separate via Helpers.run_model_with_special_column. A single flat vote
    over the whole row would let main-range numbers (a much bigger pool)
    crowd out the special slot(s), producing an out-of-range special number.

    For Keno, also generates the same use_5..use_10 sub-selections every
    individual model produces, using Helpers.generate_subset_from_scores
    over the already-computed main vote so a subset is just "which of these
    20 numbers", not a fresh vote. The recipe itself lives in
    Helpers.build_vote_ensemble_predictions (shared with SubsetEnsemble
    Model and HyperoptEnsemble.py).
    """
    bestParams_json_object = bestParams_json_object or {}
    rows = current_json_object.get("newPrediction", [])
    if Helpers.is_positional_game(name):
        if not positionalEnsembleEnabled(name, bestParams_json_object):
            return
        rows = [row for row in rows if row.get("name") in POSITIONAL_VOTE_DEFAULT_ROWS]
    else:
        # the yardstick never votes (2026-12-22, src/VoteRows.VOTE_EXCLUDED_ROWS): until then the OrderStatistics
        # Baseline was one of the voters on the set games
        rows = voting_rows(rows)
    # a set game's vote is weighted by out-of-sample scores only - equal weights until a gate record carries one
    # (2026-12-22, src/VoteRows.weight_scores); the positional games keep modelScores
    model_scores = weight_scores(name, bestParams_json_object, model_scores)
    _appendVoteEnsembleRow(
        current_json_object, name, rows, "WeightedEnsemble Model",
        model_scores, bestParams_json_object,
        bestParams_json_object.get("weightedEnsembleSubsetMode", "softmax"),
        bestParams_json_object.get("weightedEnsembleSubsetTemperature", 0.5))


def addSubsetEnsemblePrediction(current_json_object, name, model_scores=None, bestParams_json_object=None):
    """
    `SubsetEnsemble Model` (README roadmap item 2): the WeightedEnsemble vote
    restricted to the rows HyperoptEnsemble.py selected for this game -
    bestParams "subsetEnsembleModels" (the member names) and
    "subsetEnsembleWeighted" (vote with the modelScores weights - on the
    market games with the tuner's own "subsetEnsembleWeights" once written,
    on the set games with the rows' out-of-sample scores only since
    2026-12-22, src/VoteRows.subset_vote_scores - or count every member
    once). Nothing
    is served until the tuner has written a selection of at least two rows
    (two voters: XGBoost and LightGBM are one on a market). On a day on which
    selected members did not run (src/VoteRows.present_members, the rule the
    tuner scores its days by too, 2026-12-23): a broad selection - the plain
    vote of every candidate row, or that minus one - votes with the members
    that did while they are at least half of it, so one failed row does not
    take this row off the day; a selection of fewer than five rows is
    skipped, a vote among what is left would be a different ensemble wearing
    this row's name. A day on which one member outweighs the rest is skipped
    too (src/VoteRows.effective_members). Positional
    games vote per slot over the selected rows (any row the tuner picked,
    unlike the untuned WeightedEnsemble Model); Joker+ only with
    JOKERPLUS_ENSEMBLE_FLAG.
    Keno sub-selections use subsetEnsembleSubsetMode/Temperature when tuned,
    otherwise WeightedEnsemble Model's tuned values.
    """
    bestParams_json_object = bestParams_json_object or {}
    if Helpers.is_positional_game(name) and not positionalEnsembleEnabled(name, bestParams_json_object):
        return

    # the yardstick never votes (2026-12-22): a selection written before that day may still name it
    members = [member for member in (bestParams_json_object.get("subsetEnsembleModels") or [])
               if member not in VOTE_EXCLUDED_ROWS]
    if len(members) < 2:
        return
    if voter_count(members, name) < 2:
        # XGBoost + LightGBM alone on a market: one voter, which HyperoptEnsemble scores as infeasible (25 Oct 2026)
        print(f"SubsetEnsemble Model skipped for {name}: {members} are one voter on a market game")
        return

    rows = [row for row in current_json_object.get("newPrediction", [])
            if row.get("name") in members and row.get("predictions") and row["predictions"][0]]
    present = {row["name"] for row in rows}
    missing = [member for member in members if member not in present]
    voting = present_members(members, present, name)
    if voting is None:
        print(f"SubsetEnsemble Model skipped for {name}: selected member(s) not predicted today: {missing}")
        return
    if missing:
        print(f"SubsetEnsemble Model for {name}: votes with {len(voting)} of its {len(members)} members, not predicted today: {missing}")
    members = voting

    # On the markets modelScores weigh only the four statistical rows - every other member 1.0 - so the tuner writes
    # one score per candidate from its own objective and window, and the weighted vote reads those (25 Oct 2026);
    # until the first Saturday run after that writes them, modelScores as before. A set game: the rows'
    # out-of-sample scores only, equal weights without one (2026-12-22, src/VoteRows.weight_scores)
    weights = subset_vote_scores(name, bestParams_json_object, model_scores) \
        if bestParams_json_object.get("subsetEnsembleWeighted", True) else None
    # A member whose weight is strictly greater than the others' together wins every slot they disagree on: the
    # vote would be that member's ticket wearing this row's name (pick3 LaplaceMonteCarlo + Markov served Markov's
    # on 35 of 35 days). HyperoptEnsemble scores such a selection as infeasible, like a one-row subset, so it is
    # skipped here too (25 Oct 2026) - checked on today's weights, since modelScores move every week.
    effective = effective_members(members, weights, name)
    if len(effective) < 2:
        print(f"SubsetEnsemble Model skipped for {name}: under today's weights {effective[0]} outweighs the other "
              f"member(s) together - the vote would be its ticket")
        return
    _appendVoteEnsembleRow(
        current_json_object, name, rows, "SubsetEnsemble Model", weights, bestParams_json_object,
        bestParams_json_object.get("subsetEnsembleSubsetMode",
                                   bestParams_json_object.get("weightedEnsembleSubsetMode", "softmax")),
        bestParams_json_object.get("subsetEnsembleSubsetTemperature",
                                   bestParams_json_object.get("weightedEnsembleSubsetTemperature", 0.5)))


def _self_check_vote_rows():
    """
    python3 -c "import Predictor; Predictor._self_check_vote_rows()" (2026-12-23, the second audit's finding
    boost-foundation-ensemble-4): the two vote rows as this file assembles them, on a hand-made keno day.
    - A and B are per-position rows: their tickets are the modes of the order statistics, their own scores rank
      31..50 (A) and 21..40 (B) first; C left no scores and plays 31..50; the OrderStatistics Baseline holds the modes. By ticket
      membership - the vote until 2026-12-22, baseline included - three of four tickets are the modes and so is the
      vote. On scores, without the baseline, the WeightedEnsemble Model plays 31..50, its 5-number sub-selection
      comes from the same vote, and the ticket is stored most-probable-first.
    - modelScores (the tuners' in-sample scores) no longer weigh a set game's vote: with them alone it is the equal
      vote; a gate record's out-of-sample score does weigh it.
    - the SubsetEnsemble Model drops the baseline from a selection written before that day, and both rows carry the
      methods stamp HyperoptEnsemble.py reads.
    - a plain vote votes with the rows that ran (2026-12-23).
    - pick3 still votes per slot under modelScores.
    """
    from contextlib import redirect_stdout
    from io import StringIO
    from src.VoteRows import METHODS_KEY, METHODS_SINCE, OOS_SCORE_KEY
    modes = [1, 4, 8, 12, 15, 19, 23, 26, 30, 34, 37, 41, 45, 48, 52, 56, 59, 63, 67, 70]
    scores_a = {n: (2.0 if 31 <= n <= 50 else 1.0) + n * 1e-4 for n in range(1, 71)}
    scores_b = {n: (2.0 if 21 <= n <= 40 else 1.0) + n * 1e-4 for n in range(1, 71)}

    def day():
        rows = [{"name": "A Model", "predictions": [list(modes)]}, {"name": "B Model", "predictions": [list(modes)]},
                {"name": "C Model", "predictions": [list(range(31, 51))]},
                {"name": "OrderStatistics Baseline", "predictions": [list(modes)]}]
        rowVariants.stash_scores(rows[0], scores_a)
        rowVariants.stash_scores(rows[1], scores_b)
        rowVariants.stash_scores(rows[3], {n: 1.0 for n in modes})
        return {"newPrediction": rows}

    def vote_row(current, name="WeightedEnsemble Model"):
        return next((row for row in current["newPrediction"] if row["name"] == name), None)

    in_sample = {"A Model": 0.9, "B Model": 0.1, "C Model": 0.1}
    served = {"use_5": True, "weightedEnsembleSubsetMode": "top", "modelScores": in_sample}
    # the recipe until 2026-12-22, for the contrast: every row's ticket, the baseline with them
    old = helpers.build_vote_ensemble_predictions(day()["newPrediction"], 20, 0, keno_subset_sizes=[5], subset_mode="top")
    assert sorted(old[0]) == modes and {1, 70} <= set(old[0]), old

    current = day()
    addWeightedEnsemblePrediction(current, "keno", model_scores=in_sample, bestParams_json_object=served)
    row = vote_row(current)
    assert row is not None and row[METHODS_KEY] == METHODS_SINCE, row
    ticket, subset = row["predictions"][0], row["predictions"][1]
    assert sorted(ticket) == list(range(31, 51)) and not {1, 70} & set(ticket), ticket
    assert len(subset) == 5 and set(subset) <= set(ticket), subset
    # stored most-probable-first: the order of the vote's own scores, which the row leaves for its sampled twin
    votes = {int(n): v for n, v in row[rowVariants.SCORES_KEY].items()}
    assert len(votes) == 70 and ticket == sorted(ticket, key=lambda n: -votes[n]) and ticket != sorted(ticket), ticket
    # 31..40 are in all three votes, 40 highest in A's and B's ranking; then A's and C's 50..41
    assert ticket == list(range(40, 30, -1)) + list(range(50, 40, -1)) and subset == [40, 39, 38, 37, 36], (ticket, subset)
    # modelScores alone: the equal vote (A 0.9 against 0.1 would have weighed 2.0 against 1.0)
    equal = day()
    addWeightedEnsemblePrediction(equal, "keno", model_scores=None, bestParams_json_object={k: v for k, v in served.items() if k != "modelScores"})
    assert vote_row(equal)["predictions"] == row["predictions"], "in-sample scores weigh nothing on a set game"
    # an out-of-sample score in A's gate record: A weighs 2.0, and its own first number, 50, moves up from place 11 to 8
    gated = {**served, "aDepth": 3, "tuningGate": {
        row: {OOS_SCORE_KEY: score, "served_params": params, "incumbent_tuning": {"kind": "capped_profit"}}
        for row, score, params in (("A Model", 0.4, {"aDepth": 3}), ("B Model", 0.1, {"bDepth": 2}), ("C Model", 0.1, {"cDepth": 2}))}}
    weighted = day()
    addWeightedEnsemblePrediction(weighted, "keno", model_scores=in_sample, bestParams_json_object=gated)
    assert ticket.index(50) == 10 and vote_row(weighted)["predictions"][0].index(50) == 7, vote_row(weighted)["predictions"][0]
    # ...and not once the parameters it was measured on are no longer the ones served
    moved = day()
    addWeightedEnsemblePrediction(moved, "keno", model_scores=in_sample, bestParams_json_object={**gated, "aDepth": 4})
    assert vote_row(moved)["predictions"][0] == ticket, "a figure of other parameters weighs nothing"

    # SubsetEnsemble: a selection from before 2026-12-22 that names the baseline - it does not vote
    selection = {**served, "subsetEnsembleModels": ["A Model", "C Model", "OrderStatistics Baseline"], "subsetEnsembleWeighted": True}
    current = day()
    addSubsetEnsemblePrediction(current, "keno", model_scores=in_sample, bestParams_json_object=selection)
    subsetRow = vote_row(current, "SubsetEnsemble Model")
    assert subsetRow is not None and subsetRow[METHODS_KEY] == METHODS_SINCE, current["newPrediction"][-1]
    assert sorted(subsetRow["predictions"][0]) == list(range(31, 51)), subsetRow["predictions"][0]
    alone = day()
    addSubsetEnsemblePrediction(alone, "keno", bestParams_json_object={**served, "subsetEnsembleModels": ["A Model", "OrderStatistics Baseline"]})
    assert vote_row(alone, "SubsetEnsemble Model") is None, "one voter left: no row"

    # the plain vote of many rows on a day some did not run (2026-12-23): six rows selected, D left no ticket and E no
    # row at all - the vote is that of the four that ran, not a day without the row. Three of six gone: still half.
    # Four gone, or one of a selection of four: skipped
    six = ["A Model", "B Model", "C Model", "D Model", "E Model", "F Model"]

    def short_day(gone):
        made = day()
        made["newPrediction"][3:3] = [{"name": row, "predictions": [list(range(31, 51))]} for row in six[3:]]
        made["newPrediction"] = [row for row in made["newPrediction"] if row["name"] not in gone]
        return made

    def served_on(made, members):
        with redirect_stdout(StringIO()):
            addSubsetEnsemblePrediction(made, "keno", bestParams_json_object={**served, "subsetEnsembleModels": members})
        return vote_row(made, "SubsetEnsemble Model")
    made = short_day({"E Model"})
    next(row for row in made["newPrediction"] if row["name"] == "D Model")["predictions"] = []
    short, four = served_on(made, six), served_on(short_day({"D Model", "E Model"}), ["A Model", "B Model", "C Model", "F Model"])
    assert short is not None and four is not None and short["predictions"] == four["predictions"], (short, four)
    assert short[METHODS_KEY] == METHODS_SINCE and served_on(short_day(set(six[3:])), six) is not None
    assert served_on(short_day(set(six[2:])), six) is None and served_on(short_day({"D Model"}), six[:4]) is None

    # pick3: per slot, under modelScores, as before - Markov 2.0 against two rows of 1.0 that disagree with each other
    pick3 = {"newPrediction": [{"name": "Markov Model", "predictions": [[1, 2, 3]]}, {"name": "XGBoost Model", "predictions": [[4, 5, 6]]},
                               {"name": "LightGBM Model", "predictions": [[7, 5, 9]]}, {"name": "OrderStatistics Baseline", "predictions": [[0, 0, 0]]}]}
    addWeightedEnsemblePrediction(pick3, "pick3", model_scores={"Markov Model": 0.9, "XGBoost Model": 0.1, "LightGBM Model": 0.1}, bestParams_json_object={})
    row = vote_row(pick3)
    assert row["predictions"] == [[1, 2, 3]] or row["predictions"] == [[1, 5, 3]], row
    assert row["predictions"][0][0] == 1 and row[METHODS_KEY] == METHODS_SINCE and "positionFrequency" in pick3, row
    print("Predictor vote rows self-check OK: on a set game the rows vote with their own ranking of the whole range, "
          "the OrderStatistics Baseline does not vote, the ticket and keno's sub-selection come from the same vote and "
          "are stored most-probable-first; modelScores weigh nothing there, an out-of-sample score does; both rows "
          "carry the methods stamp; pick3 votes per slot as before")


def freshWeightsStored(model, displayName, name):
    """
    Whether a fresh retrain that was asked for (freshRetrainAsked) is in the row's stored weights after this run
    (2026-12-22, src/WeightsStamp.py). Not on a rebuilt day: that run trains in a temporary folder and leaves the
    stored weights - trained under the settings from before the request - as they are, so the request must stay
    pending until a run on a new draw trains and saves the fresh ones.
    """
    from src import WeightsStamp as weightsStamp
    stored = weightsStamp.saved_live(model)
    if not stored:
        print(f"{displayName} ({name}): a rebuilt day - the fresh retrain stays asked for until a run on a new draw")
    return stored


def deepLearningMethod(listOfDecodedPredictions, newPredictionRaw, unique_labels, modelDisplayName="LSTM Base Model",
                       gameName="", kenoSubsetSizes=None, learningCheck=None, trainingRecord=None):

    try:
        nthPredictions = {
            "name": modelDisplayName,
            "predictions": []
        }
        # The row's 'no better than the frequencies' label (the model's
        # last_learning_check, src/LearningCheck.py, 25 Oct 2026): a label
        # for the admin pages only - no ensemble, ranking or tuner drops on it.
        if learningCheck:
            nthPredictions["learningCheck"] = learningCheck
        # How much the weights behind this ticket were trained (the model's last_training_record,
        # src/WeightsStamp.py, 2026-12-22): this run's epochs, the epochs since the last fresh start and its date,
        # the newest draw fitted on, and whether the run used the row's stored weights or - a rebuilt day - fresh
        # ones in a temporary folder. A record for the admin pages only: nothing ranks or votes on it.
        if isinstance(trainingRecord, dict) and trainingRecord:
            nthPredictions["trainingRecord"] = dict(trainingRecord)

        # The ticket (src/DeepLearningDecode.py, shared with HyperoptDeepLearning.py so the tuner scores what is
        # served, 21 Dec 2026). A set game (2026-12-22): the top n numbers by the row's own inclusion probability,
        # summed over the main positions, most probable first - no longer the per-position argmax, which played
        # the range edges and lost a number whose probability is spread over positions; two stars are the top two
        # by their summed probability, never one star twice. A series break for these rows' hits and for the vote
        # rows. Positional games: the per-position argmax, unchanged.
        from src import DeepLearningDecode as dlDecode
        predicted_digits = dlDecode.decode_ticket(newPredictionRaw, unique_labels, gameName)

        nthPredictions["predictions"].append(predicted_digits)

        # Keno is the only game with playable sub-selections (5-10 numbers
        # out of the game's range, not only out of the 20-number ticket since
        # 21 Dec 2026) - mirrors
        # HyperoptDeepLearning.py's deepLearningMethod, reusing the DL
        # prediction's per-number softmax probability as the subset score.
        #
        # kenoSubsetSizes comes from getKenoSubsetSizes (the hyperopt-tuned
        # use_5..use_10 flags), the same choice every statistical model and
        # XGBoost respects. This used to be a hardcoded range(5, 11), so the
        # DL rows placed a bet at every subset size regardless of which ones
        # tuning had actually selected - e.g. all six for Keno while
        # bestParams_keno.json enables only use_10, making those rows'
        # tracked results non-comparable with every other model's.
        if "keno" in gameName:
            try:
                number_scores = helpers.score_numbers_from_prediction(newPredictionRaw, unique_labels)
                # the global top-k by the row's own inclusion probabilities over the whole label range (EV-optimal for
                # every size; a softmax sample at 0.5 until 7 Oct 2026, the per-position maximum - which is
                # edge-biased - until 8 Oct 2026, the top-k within the argmax ticket until 21 Dec 2026, which never
                # played a high-inclusion number that is no position's argmax)
                nthPredictions["predictions"].extend(dlDecode.keno_subsets(
                    number_scores, kenoSubsetSizes if kenoSubsetSizes is not None else range(5, 11),
                    helpers.generate_subset_from_scores))
            except Exception as e:
                print("Failed to generate keno subsets: ", e)

        # Probability order (lotto: plus the next three, the multi-pick), after
        # keno's subsets so they are ordered too: the per-number probability
        # summed over the main positions' softmax - the inclusion probability -
        # as the keno subsets use it (the maximum over the positions until 8 Oct
        # 2026 led most DL rows' ranking with the edge numbers 44 and 1 and put
        # 45 among the extras). Only the main positions count: a star's or the
        # dream number's softmax is over another pool sharing the same labels.
        # Since 2026-12-22 the ticket is the head of this same ranking, so the
        # order is the decode's own and lotto's extras are its numbers 7 to 9.
        if orderedGame(gameName):
            try:
                mainsCount = probabilityOrder(gameName)[1]
                mainRaw = newPredictionRaw[:mainsCount] if mainsCount and len(newPredictionRaw) > mainsCount else newPredictionRaw
                applyMultiPick(gameName, nthPredictions, helpers.score_numbers_from_prediction(mainRaw, unique_labels))
            except Exception as e:
                print(f"No probability order for {modelDisplayName}: {e}")

        listOfDecodedPredictions.append(nthPredictions)

    except Exception as e:
        print("Failed to perform nth prediction: ", e)

    return listOfDecodedPredictions


def _self_check_deep_learning_rows():
    """
    python3 -c "import Predictor; Predictor._self_check_deep_learning_rows()" (2026-12-22, the second audit's
    dl-core-and-fixes-3, -4, -7 and -9): a deep-learning row's ticket on a set game is the head of its own inclusion
    ranking (lotto's extras the numbers after it, keno's subsets its first numbers, two different stars); the row
    entry carries the training record of the weights behind it; and a fresh retrain that was asked for is not marked
    done by a rebuilt day, whose fresh weights stay in a temporary folder. Stub models: nothing is trained or written.
    """
    from src import DeepLearningDecode as dlDecode
    from src.DeepLearningDecode import _peaked

    # lotto: 20 has 0.15 on each of the six positions and is no position's argmax; the positions peak at the edges
    labels = list(range(1, 46))
    raw = _peaked(6, 45, [0, 8, 17, 26, 35, 44], peak=0.22, extra={19: 0.15})
    ranking = dlDecode.ranked_numbers(dlDecode.inclusion_scores(raw, labels, "lotto"))
    record = {"epochs": 65, "cumulativeEpochs": 194, "freshStart": "2026-12-19", "runs": 3, "fittedThrough": "2026-12-21",
              "warmStart": True, "liveWeights": True, "validationShare": 0.0}
    row = deepLearningMethod([], raw.tolist(), labels, modelDisplayName="TCN Base Model", gameName="lotto", trainingRecord=record)[0]
    assert row["predictions"][0] == ranking[:6] and row["predictions"][0][0] == 20, row["predictions"]
    assert row["multiPick"] == ranking[6:9], (row["multiPick"], ranking[:9])
    assert row["predictions"][0] != dlDecode.argmax_ticket(raw, labels), "the per-position argmax is no longer the ticket"
    assert row["trainingRecord"] == record and row["trainingRecord"] is not record
    assert "trainingRecord" not in deepLearningMethod([], raw.tolist(), labels, gameName="lotto")[0], "no record: no key"

    # EuroMillions: both star positions peak at 3 - two different stars, in the stars' range, after five mains
    main = _peaked(5, 50, [6, 6, 20, 33, 44])
    stars = _peaked(2, 12, [2, 2], extra={8: 0.2})
    combined, combLabels = helpers.combine_special_prediction(main, stars, range(1, 51), range(1, 13))
    ticket = deepLearningMethod([], combined.tolist(), combLabels, gameName="euromillions")[0]["predictions"][0]
    assert len(ticket) == 7 and len(set(ticket[:5])) == 5 and ticket[5:] == [3, 9], ticket

    # keno: the 20 numbers in ranking order, each served subset its first numbers
    klabels = list(range(1, 71))
    kraw = _peaked(20, 70, [0, 0] + [3 * i for i in range(1, 19)], extra={69: 0.25})
    tickets = deepLearningMethod([], kraw.tolist(), klabels, gameName="keno", kenoSubsetSizes=[5, 10])[0]["predictions"]
    assert len(tickets) == 3 and len(set(tickets[0])) == 20 and tickets[0][0] == 70, tickets
    assert tickets[1] == tickets[0][:5] and tickets[2] == tickets[0][:10], tickets

    # positional: the per-position argmax, a repeated digit included
    praw = _peaked(3, 10, [5, 5, 2])
    assert deepLearningMethod([], praw.tolist(), list(range(10)), gameName="pick3")[0]["predictions"][0] == [5, 5, 2]

    # The fresh retrain: done when the run stored its weights, pending after a rebuilt day - in both loops
    class Stub:
        """A row as the two loops drive it: every setter accepted, run() answers a pick3 output and its record."""
        window_size = 20

        def __init__(self, live):
            self.last_training_record = {"epochs": 4, "cumulativeEpochs": 4, "freshStart": "2026-12-20", "runs": 1,
                                         "fittedThrough": "2026-12-20", "warmStart": False, "liveWeights": live}
            self.last_learning_check = None

        def __getattr__(self, name):
            if name.startswith("set"):
                return lambda *args, **kwargs: None
            raise AttributeError(name)

        def run(self, *args, **kwargs):
            return _peaked(3, 10, [1, 2, 3]), list(range(10))

    global UNIFIED_DL_MODELS, LSTM_ROWS, freshRetrainAsked, freshRetrainDone
    real = UNIFIED_DL_MODELS, LSTM_ROWS, freshRetrainAsked, freshRetrainDone
    done = []
    try:
        freshRetrainAsked = lambda repoPath, name, displayName: {"asked": displayName}
        freshRetrainDone = lambda repoPath, name, displayName, asked: done.append(displayName)
        quiet = {"useMemoriseRows": False}
        for live in (True, False):
            done.clear()
            UNIFIED_DL_MODELS = [(Stub(live), "tcn", "TCN Base Model", "tcn_model", {})]
            LSTM_ROWS = [(Stub(live), "useLstm", "LSTM Base Model", None, False)]
            rows = deepLearningStep("pick3", "data", "models", 0, quiet, None, 0, 0, "repo")[2]
            assert [r["name"] for r in rows] == ["LSTM Base Model", "TCN Base Model"], rows
            assert all(r["trainingRecord"]["liveWeights"] is live and r["predictions"] == [[1, 2, 3]] for r in rows), rows
            assert done == (["LSTM Base Model", "TCN Base Model"] if live else []), (live, done)
    finally:
        UNIFIED_DL_MODELS, LSTM_ROWS, freshRetrainAsked, freshRetrainDone = real

    # the memorise rows (2026-12-28): their own learning rate and batch whatever the row is served with, and the share of
    # the training draws they give back on the row
    class MemoriseStub(Stub):
        def __init__(self, live=True):
            super().__init__(live)
            self.set = {}

        def __getattr__(self, name):
            if name.startswith("set") and name != "set":
                return lambda *args: self.set.__setitem__(name, args[0] if args else None)
            raise AttributeError(name)

        def predict(self, windows, verbose=0):
            return np.eye(10)[np.asarray(windows)[:, 0]] if self.set["setLearningRate"] == 0.001 else np.full((len(windows), 3, 10), 0.1)

        def train_model(self, net, windows, targets, *args, **kwargs):
            import types
            return types.SimpleNamespace(history={"loss": [1.0] * 5})

        def run(self, *args, **kwargs):
            made.append(self)
            windows = np.tile(np.arange(10), 30)[:, None, None] * np.ones((1, 1, 3), dtype=int)
            self.train_model(self, windows, np.eye(10)[windows[:, 0]])
            return super().run()
    made = []
    real = UNIFIED_DL_MODELS, LSTM_ROWS
    realLstm = lstm
    try:
        UNIFIED_DL_MODELS = [(MemoriseStub(), "tcn", "TCN Base Model", "tcn_model", {})]
        globals()["lstm"] = MemoriseStub()
        slow = {"tcn_learningRate": 0.00001, "tcn_batchSize": 16, "learningRate": 0.005, "batchSize": 4, "num_lstm_layers": 1}
        rows = runMemoriseDeepLearningRows([], "repo", "pick3", "data", 0, slow)
        assert [r["name"] for r in rows] == ["LSTM Base Model · Memorise", "TCN Base Model · Memorise"], rows
        assert all(m.set["setLearningRate"] == 0.001 and m.set["setBatchSize"] == 64 for m in made), [m.set for m in made]
        assert all(r["memorised"] == {"accuracy": 1.0, "lowest": 1.0, "counts": 0.102, "epochs": 5, "ok": True} for r in rows), rows
        # a row that tries a fresh start gets a second training budget before the child is killed
        import tempfile
        from src import WeightsStamp as weightsStamp
        with tempfile.TemporaryDirectory() as root:
            folder = os.path.join(root, "data", "models", "tcn_model")
            os.makedirs(folder)
            LSTM_ROWS = []
            due = lambda: dueFreshChallengers(root, None, {}, True, "pick3")
            assert due() == 0
            for above, expected in ((6, 0), (7, 1)):
                with open(weightsStamp.stamp_path(weightsStamp.model_file(folder, "pick3")), "w") as handle:
                    json.dump({"fittedThrough": "2026-12-27", "aboveCounts": above}, handle)
                assert due() == expected, (above, due())
            assert dlChildDeadline({}, True, "crypto", 1) - dlChildDeadline({}, True, "crypto") == DL_MODEL_SECONDS + DL_PER_MODEL_OVERHEAD_SECONDS
    finally:
        UNIFIED_DL_MODELS, LSTM_ROWS = real
        globals()["lstm"] = realLstm

    # the step that runs the child sweeps the temporary folders a killed child left behind (2026-12-23), before it
    # starts the next one
    import inspect
    step = inspect.getsource(runDeepLearningStepInChild)
    assert "weightsStamp.sweep_stale()" in step and step.index("weightsStamp.sweep_stale()") < step.index("executor.submit("), \
        "runDeepLearningStepInChild sweeps the stale temporary weights folders before the child starts"
    print("Predictor deep-learning rows OK: inclusion ticket, two different stars, training record, fresh retrain kept for a new draw")


# (model instance, bestParams key prefix, display name, model_type folder) -
# shared by both places the LSTM deep learning model runs, so
# TCN Base Model / UnifiedLstmTcn Model / UnifiedLstmGruTcn Model show up as
# their own additional rows next to LSTM Base Model, tracked independently in
# real-life results. Each model gets its own isolated try/except (like every
# other model in this file) so one failing doesn't take down the others.
# The fifth element holds per-model default overrides for the shared keys the
# loop reads with .get(): the Transformer defaults to a longer window (long-
# range attention is its whole point) and the Autoencoder defaults to zero
# label smoothing (its reconstruction NLL doubles as the anomaly signal -
# smoothing would bias the NLL floor and mask predictability spikes).
#
# The code defaults of 2026-12-23 (audit findings dl-core-and-fixes-1 and -2; src/DeepLearningTuning.py's
# _PREFIXED_DEFAULTS / _MODEL_DEFAULTS mirror these two tables and say what was measured): what a row trains with
# for a key bestParams_<game>.json does not hold. Until then every row shared window 20, learning rate 0.001,
# L2 0.0005, batch 16, 64 units, 4 heads and keyDim 32, and the planted control (src/PlantedControl.py) read the
# TCN, both unified rows, the GNN and the Autoencoder at those settings as blind: none learned a strong planted
# dependency. UNIFIED_DL_DEFAULTS are settings the unified rows pass it with; a row's own dict below holds what that
# row needed besides (the TCN and the Autoencoder a short window, a higher learning rate and less regularisation -
# since 26 Dec 2026 the TCN has the shared dropout, only its L2 is smaller; the GNN its one graph layer -
# numGcnLayers is read by the GNN alone) or what it already passed with (the Transformer:
# its settings of before, unchanged).
UNIFIED_DL_DEFAULTS = {
    "batchSize": 32, "epochs": 1000, "lstmUnits": 32, "tcnUnits": 32, "numTcnLayers": 2, "gruUnits": 32,
    "dModel": 64, "numLayers": 2, "ffnFactor": 4, "gcnUnits": 32, "numGcnLayers": 1, "embeddingDim": 16,
    "decay": 0.999, "latentDim": 16, "encoderUnits": 64, "numEncoderLayers": 2, "dropout": 0.3,
    "l2Regularization": 0.0001, "learningRate": 0.0003, "earlyStopPatience": 20, "reduceLearningRatePatience": 5,
    "reduceLearningRateFactor": 0.5, "windowSize": 12, "labelSmoothing": 0.05, "numHeads": 2, "keyDim": 16,
}
UNIFIED_DL_MODELS = [
    (tcn, "tcn", "TCN Base Model", "tcn_model", {"windowSize": 4, "learningRate": 0.001, "l2Regularization": 0.00001}),
    (unifiedLstmTcn, "unifiedLstmTcn", "UnifiedLstmTcn Model", "unified_lstm_tcn_model", {}),
    (unifiedLstmGruTcn, "unifiedLstmGruTcn", "UnifiedLstmGruTcn Model", "unified_lstm_gru_tcn_model", {}),
    (transformer, "transformer", "Transformer Model", "transformer_model",
     {"windowSize": 30, "learningRate": 0.001, "l2Regularization": 0.0005, "batchSize": 16, "numHeads": 4, "keyDim": 32, "requiresFullAi": False}),
    (gnn, "gnn", "GNN Model", "gnn_model", {"requiresFullAi": False}),
    (autoencoderAnomaly, "autoencoder", "Autoencoder Model", "autoencoder_model",
     {"labelSmoothing": 0.0, "windowSize": 4, "dropout": 0.1, "learningRate": 0.001, "l2Regularization": 0.00001, "requiresFullAi": False}),
]


def lightDlModelsEnabled(bestParams_json_object):
    """
    True if at least one of the lightweight research models (the registry
    entries with requiresFullAi=False) is enabled by its use<Prefix> key.
    From mid-August to 2026-09-16 the cron ran with --ai off because the
    LSTM/TCN/unified trainings blew the time budget and blocked the flow;
    the Transformer/GNN/Autoencoder rows are an order of magnitude cheaper,
    so they got their own gate and run (in the same one-shot spawned child)
    even without --ai - and still do when --ai is off by hand. Callers use
    this to skip spawning the child (one TF import, ~15-30s) when nothing in
    it would run anyway.
    """
    return any(
        bestParams_json_object.get("use" + prefix[0].upper() + prefix[1:], True)
        for _, prefix, _, _, modelDefaults in UNIFIED_DL_MODELS
        if not modelDefaults.get("requiresFullAi", True))


def rowYearsOfHistory(bestParams_json_object, prefix, years_back):
    """
    The years of draws one deep-learning row trains on (8 Nov 2026: every model its own parameters). The two
    LSTM rows (prefix None) read the bare yearsOfHistory, which the caller passes as years_back; every other row reads
    its own "<prefix>_yearsOfHistory", which HyperoptDeepLearning.py tunes and writes per study, and falls back to the
    bare key when the file has none. Until 8 Nov 2026 every row read the bare key and the prefixed ones were stored
    unread; on that day every game's prefixed values equalled the bare one, so no row's history changed.
    """
    if years_back is None or prefix is None:
        return years_back
    value = (bestParams_json_object or {}).get(f"{prefix}_yearsOfHistory")
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
        return int(value)
    return years_back


def configureUnifiedModel(model, prefix, modelDefaults, bestParams_json_object, trainSeconds=None):
    """A UNIFIED_DL_MODELS row's tuned keys (bestParams "<prefix>_<key>", the defaults when absent) and budget."""
    # the default of a key the file does not hold (2026-12-23): the row's own (modelDefaults), else the shared one
    default = lambda name: modelDefaults[name] if name in modelDefaults else UNIFIED_DL_DEFAULTS[name]
    model.setBatchSize(bestParams_json_object.get(f"{prefix}_batchSize", default("batchSize")))
    model.setEpochs(bestParams_json_object.get(f"{prefix}_epochs", default("epochs")))
    # Architecture-specific setters are all hasattr-guarded: the
    # registry mixes TCN-, LSTM-, attention-, graph- and
    # autoencoder-shaped models, and an unconditional call to a
    # setter a model doesn't have would land in this try/except and
    # silently cost that model's row for the day.
    if hasattr(model, "setLstmUnits"):
        model.setLstmUnits(bestParams_json_object.get(f"{prefix}_lstmUnits", default("lstmUnits")))
    if hasattr(model, "setTcnUnits"):
        model.setTcnUnits(bestParams_json_object.get(f"{prefix}_tcnUnits", default("tcnUnits")))
    if hasattr(model, "setNumTcnLayers"):
        model.setNumTcnLayers(bestParams_json_object.get(f"{prefix}_numTcnLayers", default("numTcnLayers")))
    if hasattr(model, "setGruUnits"):
        model.setGruUnits(bestParams_json_object.get(f"{prefix}_gruUnits", default("gruUnits")))
    if hasattr(model, "setDModel"):
        model.setDModel(bestParams_json_object.get(f"{prefix}_dModel", default("dModel")))
    if hasattr(model, "setNumLayers"):
        model.setNumLayers(bestParams_json_object.get(f"{prefix}_numLayers", default("numLayers")))
    if hasattr(model, "setFfnFactor"):
        model.setFfnFactor(bestParams_json_object.get(f"{prefix}_ffnFactor", default("ffnFactor")))
    if hasattr(model, "setGcnUnits"):
        model.setGcnUnits(bestParams_json_object.get(f"{prefix}_gcnUnits", default("gcnUnits")))
    if hasattr(model, "setNumGcnLayers"):
        model.setNumGcnLayers(bestParams_json_object.get(f"{prefix}_numGcnLayers", default("numGcnLayers")))
    if hasattr(model, "setEmbeddingDim"):
        model.setEmbeddingDim(bestParams_json_object.get(f"{prefix}_embeddingDim", default("embeddingDim")))
    if hasattr(model, "setDecay"):
        model.setDecay(bestParams_json_object.get(f"{prefix}_decay", default("decay")))
    if hasattr(model, "setLatentDim"):
        model.setLatentDim(bestParams_json_object.get(f"{prefix}_latentDim", default("latentDim")))
    if hasattr(model, "setEncoderUnits"):
        model.setEncoderUnits(bestParams_json_object.get(f"{prefix}_encoderUnits", default("encoderUnits")))
    if hasattr(model, "setNumEncoderLayers"):
        model.setNumEncoderLayers(bestParams_json_object.get(f"{prefix}_numEncoderLayers", default("numEncoderLayers")))
    model.setDropout(bestParams_json_object.get(f"{prefix}_dropout", default("dropout")))
    model.setL2Regularization(bestParams_json_object.get(f"{prefix}_l2Regularization", default("l2Regularization")))
    model.setLearningRate(bestParams_json_object.get(f"{prefix}_learningRate", default("learningRate")))
    model.setEarlyStopPatience(bestParams_json_object.get(f"{prefix}_earlyStopPatience", default("earlyStopPatience")))
    # the share of the newest draws held back from training (src/ValidationSplit.py, 15 Dec 2026)
    model.setValidationShare(bestParams_json_object.get(f"{prefix}_validationShare", 0.2))
    model.setReduceLearningRatePatience(bestParams_json_object.get(f"{prefix}_reduceLearningRatePatience", default("reduceLearningRatePatience")))
    model.setReducedLearningRateFactor(bestParams_json_object.get(f"{prefix}_reduceLearningRateFactor", default("reduceLearningRateFactor")))
    model.setWindowSize(bestParams_json_object.get(f"{prefix}_windowSize", default("windowSize")))
    model.setPredictionWindowSize(model.window_size)
    model.setLabelSmoothing(bestParams_json_object.get(f"{prefix}_labelSmoothing", default("labelSmoothing")))
    if hasattr(model, "setNumHeads"):
        model.setNumHeads(bestParams_json_object.get(f"{prefix}_numHeads", default("numHeads")))
    if hasattr(model, "setKeyDim"):
        model.setKeyDim(bestParams_json_object.get(f"{prefix}_keyDim", default("keyDim")))
    if hasattr(model, "setTrainSeconds"):
        model.setTrainSeconds(trainSeconds)


def runUnifiedDeepLearningModels(listOfDecodedPredictions, path, name, dataPath, skipLastColumns,
                                  bestParams_json_object, skipRows=0, years_back=None, specialColumnCount=0,
                                  fullAi=True, tier=None, trainSeconds=None, onModelDone=None):
    """
    Runs UnifiedLstmTcn Model and UnifiedLstmGruTcn Model (see
    src/UnifiedLstmTcn.py / src/UnifiedLstmGruTcn.py) alongside the existing
    LSTM Base Model row. Uses bestParams_json_object.get(..., default) - not
    bracket indexing - since these are new keys that won't exist in any
    bestParams_<game>.json written before this feature landed (the project
    already hit a real KeyError crash once from assuming a new key always
    exists).

    tier="light" runs only the cheap research rows (requiresFullAi=False),
    tier="heavy" only the TCN/unified rows, None both. trainSeconds is each
    model's training budget (setTrainSeconds); onModelDone(rows) is called
    after every model so deepLearningStep can checkpoint partial results.
    """
    autoencoderRan = False
    for model, prefix, displayName, modelTypeFolder, modelDefaults in UNIFIED_DL_MODELS:
        # Heavy rows (TCN/unified*) stay behind the --ai flag; the lightweight
        # research rows only need their own use<Prefix> toggle (default on).
        heavy = modelDefaults.get("requiresFullAi", True)
        if heavy and not fullAi:
            continue
        if (tier == "light" and heavy) or (tier == "heavy" and not heavy):
            continue
        if not bestParams_json_object.get("use" + prefix[0].upper() + prefix[1:], True):
            print(f"{displayName} disabled via use{prefix[0].upper() + prefix[1:]} - skipping")
            continue
        started = time.time()
        try:
            modelPath = os.path.join(path, "data", "models", modelTypeFolder)
            model.setDataPath(dataPath)
            model.setModelPath(modelPath)
            # a setting of this row was overridden or released on Admin > Parameters: train once from new weights
            freshAsked = freshRetrainAsked(path, name, displayName)
            model.setLoadModelWeights(not freshAsked)
            configureUnifiedModel(model, prefix, modelDefaults, bestParams_json_object, trainSeconds)

            latest_raw_predictions, unique_labels = model.run(
                name, skipLastColumns, skipRows=skipRows,
                years_back=rowYearsOfHistory(bestParams_json_object, prefix, years_back),
                specialColumnCount=specialColumnCount)

            listOfDecodedPredictions = deepLearningMethod(
                listOfDecodedPredictions, latest_raw_predictions.tolist(), unique_labels, modelDisplayName=displayName,
                gameName=name, kenoSubsetSizes=getKenoSubsetSizes(name, bestParams_json_object),
                learningCheck=getattr(model, "last_learning_check", None),
                trainingRecord=getattr(model, "last_training_record", None))

            # not on a rebuilt day, whose fresh weights stay in a temporary folder (src/WeightsStamp.py, 2026-12-22)
            if freshAsked and freshWeightsStored(model, displayName, name):
                freshRetrainDone(path, name, displayName, freshAsked)
            if model is autoencoderAnomaly:
                autoencoderRan = True
            print(f"{displayName}: {time.time() - started:.0f}s")
        except Exception as e:
            print(f"Failed to perform {displayName} prediction: ", e)
        if onModelDone is not None:
            try:
                onModelDone(listOfDecodedPredictions)
            except Exception as e:
                print("Could not checkpoint the deep learning rows: ", e)

    # Security layer (README "Unsupervised Anomaly Detection"): the
    # autoencoder's reconstruction NLL on each REAL draw, computed on the
    # model just trained above (same args -> cached, no second training).
    # A strongly negative rolling z (the real draw suddenly became easy to
    # reconstruct) is a predictability spike - the alert condition. Must run
    # here, inside the spawned DL child, because the trained model dies with
    # the child process.
    #
    # Rule 2 (2026-12-22, src/WatchNulls.anomaly_watch): the NEWEST draw
    # alone is judged, on both sides, by its rank among this game's own
    # scored NLLs - it rings when it is the lowest or the highest of them -
    # so 2 draws in the pool ring by chance on every game (1 in 100 on 200
    # scored draws), whatever the NLL's shape; "alert" is that crossing and
    # belongs to its draw. Until then: "the lowest z of the last 30 draws
    # under -3", which held one crossing for 30 draws, rang on 7% of fair
    # days and was almost out of reach on a sorted draw. "tail" fingerprints
    # the newest draws, so the report can tell a re-cut history and restart
    # its count of crossings there.
    anomalyWatch = None
    if autoencoderRan:
        try:
            from src import WatchNulls as watchNulls
            scores = autoencoderAnomaly.computeAnomalyScores(
                name, skipLastColumns, skipRows=skipRows,
                years_back=rowYearsOfHistory(bestParams_json_object, "autoencoder", years_back),
                specialColumnCount=specialColumnCount)
            if scores:
                scoredDraws = (getattr(autoencoderAnomaly, "_anomaly_cache", None) or {}).get("numbers")
                anomalyWatch = watchNulls.anomaly_watch(scores, numbers=scoredDraws)
        except Exception as e:
            print("Failed to compute autoencoder anomaly scores: ", e)

    return listOfDecodedPredictions, anomalyWatch


# The market rows are kept per game across the days of one run, like the
# module-level statistical models above: the Regime HMM reselects its number
# of regimes on a cadence of game days and caches that selection per anchor,
# which only pays off when the same instance serves the consecutive days of a
# history rebuild. Rebuilt when the game's garch*/regimeHmm* parameters change.
_marketRowCache = {}


def marketRowsFor(name, dataPath, path, bestParams_json_object):
    relevant = {k: v for k, v in sorted(bestParams_json_object.items()) if k.startswith(("garch", "regimeHmm"))}
    key = (name, dataPath, json.dumps(relevant, sort_keys=True, default=str))
    if _marketRowCache.get("key") != key:
        _marketRowCache.clear()
        _marketRowCache["key"] = key
        _marketRowCache["rows"] = build_market_models(dataPath, bestParams_json_object,
                                                      state_dir=os.path.join(path, "data", "models", name),
                                                      regime_log=os.path.join(path, "data", "markets", f"{name}-regimes.json"))
    return _marketRowCache["rows"]


# The statistical memorise rows (8 Nov 2026; src/RowVariants.py): the row's own configured model on the last
# MEMORISE_WINDOW_DRAWS draws only, with nothing that pulls it back to the long-run counts - alpha 1 (the transitions
# alone, no blend with the frequencies), every transition kept (min occurrences 1), no smoothing. It chases the
# latest draws, the statistical counterpart of a network fitting its training draws. PoissonMarkov is half of one
# (2026-12-28): its Markov part gets these settings, its Poisson part - poissonMarkovWeight of the blend, 0.48 in the
# code - has none of them and stays the plain count of those draws.
MEMORISE_WINDOW_DRAWS = 30


def statisticalMemoriseModels():
    return [("Markov Model", markov), ("MarkovMonteCarlo Model", markovMonteCarlo), ("MarkovBayesian Model", markovBayesian),
            ("MarkovBayesianEnhanched Model", markovBayesianEnhanced), ("PoissonMonteCarlo Model", poissonMonteCarlo),
            ("PoissonMarkov Model", poissonMarkov), ("LaplaceMonteCarlo Model", laplaceMonteCarlo)]


def runStatisticalMemoriseRows(rows, name, skipRows, skipLastColumns, specialColumnCount, subsets, bestParams_json_object,
                               rowScores):
    """
    Appends "<row> · Memorise" for each statistical row made today: a copy of the configured model (its caches
    cleared; the module-level instance keeps its settle state), memorise settings, run inside
    Helpers.recent_window. Its number scores (computed inside the same window) go into rowScores under the
    variant's name, so statisticalMethod's ranking loop orders its ticket like any row's; a variant gets no sampled
    twin of its own (RowVariants.add_sampled_rows). Each row in its own try/except.
    """
    if not memoriseRowsEnabled(bestParams_json_object, name):
        return
    window = int(bestParams_json_object.get("memoriseWindowDraws", MEMORISE_WINDOW_DRAWS) or MEMORISE_WINDOW_DRAWS)
    present = {row.get("name") for row in rows if isinstance(row, dict)}
    mainSkip = specialColumnCount if specialColumnCount > 0 else skipLastColumns
    for rowName, instance in statisticalMemoriseModels():
        if rowName not in present:
            continue
        variantName = rowVariants.variant_name(rowName, rowVariants.MEMORISE)
        try:
            model = copy.deepcopy(instance)
            # the chain sits inside two of the rows; PoissonMarkov's was left out until 2026-12-28, and on 30 draws its
            # minimum of 5 dropped nearly every context: the part was a second count of the draws, not a chain
            targets = [model] + ([model.model] if isinstance(model, MarkovMonteCarlo) else [])
            targets += [model.markov_model] if isinstance(model, PoissonMarkov) else []
            for target in targets:
                if hasattr(target, "clear"):
                    target.clear()
                if hasattr(target, "setAlpha"):
                    target.setAlpha(1.0)
                if hasattr(target, "setMinOccurrences"):
                    target.setMinOccurrences(1)
                if hasattr(target, "setSmoothingFactor"):
                    target.setSmoothingFactor(0.0)
            with Helpers.recent_window(window):
                sequence, variantSubsets = helpers.run_model_with_special_column(
                    model, generateSubsets=subsets, skipRows=skipRows, skipLastColumns=skipLastColumns,
                    specialColumnCount=specialColumnCount)
                if orderedGame(name) and hasattr(model, "score_numbers"):
                    try:
                        rowScores[variantName] = model.score_numbers(skipRows=skipRows, skipLastColumns=mainSkip)
                    except Exception as e:
                        print(f"No number ranking for {variantName}: {e}")
            rows.append({"name": variantName, "predictions": [sequence] + [variantSubsets[k] for k in variantSubsets],
                         "variant": rowVariants.MEMORISE, "parent": rowName, "memoriseWindowDraws": window})
        except Exception as e:
            print(f"Failed to perform {variantName}: ", e)


def _self_check_served_defaults():
    """
    python3 -c "import Predictor; Predictor._self_check_served_defaults()" (2026-12-23): a base row whose settings
    bestParams_<game>.json does not hold is served what HyperoptStatistics.py scores as its default (the fixed values
    of the default search), in both places the rows are set up - the rows' own blocks and the re-apply before the
    meta rows - and the PoissonMonteCarlo row reads the one window key (poissonMonteCarloNumberOfRecentDraws). The
    model runs are stubbed: only what the rows were set to is read.
    """
    import tempfile
    from contextlib import redirect_stdout
    from io import StringIO
    import HyperoptStatistics as tuner
    from src.MarketModels import MARKET_DEFAULTS

    defaults = tuner.SERVED_DEFAULTS
    rowsOf = {"markov": (markov, {"min_occurrences": "markovMinOccurences", "recency_weight": "markovRecencyWeight", "blend_mode": "markovBlendMode",
                                  "markov_order": "markovOrder", "smoothing_factor": "markovSmoothingFactor", "alpha": "markovAlpha"}),
              "markovMc": (markovMcBase, {"min_occurrences": "markovMcMinOccurences", "recency_weight": "markovMcRecencyWeight", "markov_order": "markovMcOrder"}),
              "bayes": (markovBayesian, {"min_occurrences": "markovBayesianMinOccurences"}),
              "enhanced": (markovBayesianEnhanced, {"min_occurrences": "markovBayesianEnhancedMinOccurences"}),
              "poisson": (poissonMonteCarlo, {"recent_draws": "poissonMonteCarloNumberOfRecentDraws", "recent_weight_factor": "poissonMonteCarloWeightFactor"}),
              "hybrid": (hybridStatisticalModel.markov, {"min_occurrences": "hybridStatisticalModelMinOcurrences"})}
    flags = ("useMarkov", "useMarkovMonteCarlo", "useMarkovBayesian", "usevMarkovBayesianEnhanced", "usePoissonMonteCarlo", "usePoissonMarkov",
             "useLaplaceMonteCarlo", "useHybridStatisticalModel")
    module = globals()
    keptRunner = helpers.run_model_with_special_column
    keptMarket = module["marketRowsFor"]
    marketParams = []
    ran = []

    def oneRun(root, name, params, metaBlock):
        with open(os.path.join(root, f"bestParams_{name}.json"), "w") as handle:
            json.dump({**{flag: not metaBlock for flag in flags}, "useChronosFeature": False, "useTimesFmFeature": False, "useChronosModel": False,
                       "useTimesFmModel": False, "useOrderStatisticsBaseline": False, **params}, handle)
        artifact = os.path.join(root, "data", "models", name, "meta_learner.joblib")
        os.makedirs(os.path.dirname(artifact), exist_ok=True)
        if metaBlock:
            open(artifact, "w").close()             # not a readable artifact: its row fails after the re-apply that is checked here
        for model, attributes in rowsOf.values():   # nothing may be left over from another run
            for attribute in attributes:
                setattr(model, attribute, None)
        ran.clear()
        with redirect_stdout(StringIO()):
            statisticalMethod([], os.path.join(root, "data", "trainingData", name), root, name)
        if os.path.exists(artifact):
            os.remove(artifact)

    def held(row, want, where):
        model, attributes = rowsOf[row]
        for attribute, key in attributes.items():
            assert getattr(model, attribute) == want.get(key, defaults[key]), (where, row, key, getattr(model, attribute), want.get(key, defaults[key]))

    try:
        helpers.run_model_with_special_column = lambda model, **kwargs: (ran.append(model), ([1, 2, 3], {}))[1]
        module["marketRowsFor"] = lambda name, dataPath, path, params: (marketParams.append(dict(params)), {})[1]
        with tempfile.TemporaryDirectory() as root:
            for metaBlock in (False, True):
                rows = [row for row in rowsOf if not (metaBlock and row == "hybrid")]     # the hybrid row is no meta feature
                for want in ({}, {"poissonMonteCarloNumberOfRecentDraws": 37, "markovMinOccurences": 4}):
                    oneRun(root, "lotto", want, metaBlock)
                    for row in rows:
                        held(row, want, f"lotto, meta block {metaBlock}")
                    assert markov.sorted_prediction is True and markov.use_pair_scoring is False, "a set game's ticket is sorted without the key too"
                    assert metaBlock or any(model is poissonMonteCarlo for model in ran)
                oneRun(root, "cryptomonth", {}, metaBlock)      # a month game has no file of its own yet
                for row in ("markov", "markovMc", "poisson"):
                    held(row, {}, f"cryptomonth, meta block {metaBlock}")
                assert markov.sorted_prediction is False and markov.use_pair_scoring is True, "what the tuner scores a positional game on"
        assert marketParams and all({**MARKET_DEFAULTS, **{k: v for k, v in p.items() if k in MARKET_DEFAULTS}}
                                    == {k: defaults[k] for k in MARKET_DEFAULTS} for p in marketParams), "the market rows' defaults"
    finally:
        helpers.run_model_with_special_column = keptRunner
        module["marketRowsFor"] = keptMarket
    _self_check_memorise_settings()
    print("Predictor served-defaults self-check OK")


def _self_check_memorise_settings():
    """
    Every chain of the statistical memorise rows runs with alpha 1, a minimum of 1 and no smoothing (2026-12-28:
    PoissonMarkov's Markov part kept 0.7 / 5 / 0.01), and the rows' own instances keep the settings they are served with.
    """
    keptRunner = helpers.run_model_with_special_column
    ran = []
    served = [(chain.alpha, chain.min_occurrences, chain.smoothing_factor) for chain in (markov, markovMcBase, poissonMarkov.markov_model)]
    rows = [{"name": rowName} for rowName, _ in statisticalMemoriseModels()]
    try:
        helpers.run_model_with_special_column = lambda model, **kwargs: (ran.append(model), ([1, 2, 3], {}))[1]
        runStatisticalMemoriseRows(rows, "pick3", 0, 0, 0, [], {"useMemoriseRows": True}, {})
    finally:
        helpers.run_model_with_special_column = keptRunner
    assert len(ran) == len(statisticalMemoriseModels()) and len(rows) == 2 * len(ran), [row["name"] for row in rows]
    chains = []
    for model in ran:
        chains += [model.model] if isinstance(model, MarkovMonteCarlo) else [model.markov_model] if isinstance(model, PoissonMarkov) else \
            [model] if hasattr(model, "setAlpha") else []
    assert len(chains) == 5, [type(chain).__name__ for chain in chains]
    for chain in chains:
        assert (chain.alpha, chain.min_occurrences) == (1.0, 1), (type(chain).__name__, chain.alpha, chain.min_occurrences)
        assert getattr(chain, "smoothing_factor", 0.0) == 0.0, (type(chain).__name__, chain.smoothing_factor)
    assert served == [(chain.alpha, chain.min_occurrences, chain.smoothing_factor) for chain in (markov, markovMcBase, poissonMarkov.markov_model)]


def statisticalMethod(listOfDecodedPredictions, dataPath, path, name, skipRows=0, skipLastColumns=0, liveDay=True):

    bestParams_json_object = {
        "use_5":True,
        "use_6":True,
        "use_7":True,
        "use_8":True,
        "use_9":True,
        "use_10":True,
        "yearsOfHistory": 20,
        "useMarkov":False,
        "useMarkovMonteCarlo":False,
        "useMarkovBayesian":True,
        "usevMarkovBayesianEnhanced":True,
        "usePoissonMonteCarlo":False,
        "usePoissonMarkov":True,
        "useLaplaceMonteCarlo":False,
        "useHybridStatisticalModel":True,
        # The base rows' settings the file does not hold (decision 2026-12-23): src/ModelFactory.STATISTICAL_DEFAULTS and
        # MARKET_FIXED_DEFAULTS, the one table build_models and the tuner's "default" reference read too, so a row is
        # served what the gate scored. The literals that stood here still held the minimums 9 / 9 / 14 / 19 / 19 of
        # before 21 Dec 2026.
        **STATISTICAL_DEFAULTS,
        **MARKET_FIXED_DEFAULTS,
        "markovSortedPrediction": not Helpers.is_positional_game(name),
        "markovUsePairScoring": Helpers.is_positional_game(name),
        "batchSize": 8,
        "epochs": 1000,
        "num_lstm_layers": 1,
        "lstm_units": 32,
        "num_bidirectional_layers": 1,
        "bidirectional_lstm_units": 16,
        "optimizer_type": "adam",
        "learningRate": 0.005,
        "dropout": 0.2,
        "l2Regularization": 0.0001,
        "useFinalLSTMLayer": False,
        "earlyStopPatience": 100,
        "reduceLearningRatePatience": 50,
        "reduceLearningRateFactor": 0.9,
        "windowSize": 14,
        "labelSmoothing": 0.05
    }

    # Positional games (Pick3, Joker+ - see Helpers.is_positional_game): the
    # draw is an ORDERED digit sequence with repeats, so digits stay in drawn
    # order, and the models without per-position modeling (MarkovBayesian,
    # MarkovBayesianEnhanced, PoissonMarkov, HybridStatisticalModel - the
    # DISABLED_FOR_PICK3 set of HyperoptStatistics.py/ModelFactory.py) are
    # skipped. Joker+ additionally models its zodiac sign as a special column
    # (SPECIAL_COLUMN_COUNTS), appended as the 7th value of every row.
    isPositional = Helpers.is_positional_game(name)
    # Lotto multi-pick: every row's own {number: score} ranking, collected
    # where it is computed anyway (the meta-learner block scores every base
    # row, the meta rows rank every number) and completed at the end for the
    # rows it missed - see applyMultiPick.
    rowScores = {}

    tunedParamsLoaded = False
    try:
        # Load hyperopt parameters if exists
        hyperoptParamsJsonFile = os.path.join(path, f"bestParams_{name}.json")
        # Merge over the in-code defaults rather than replacing them
        # outright - an existing bestParams_<game>.json predating a
        # newer default key (e.g. useMarkovMonteCarlo) would otherwise
        # crash every lookup of that key with a KeyError. The manual
        # overrides (Admin > Parameters) are applied on top.
        bestParams_json_object.update(readServedParams(path, name))
        tunedParamsLoaded = os.path.exists(hyperoptParamsJsonFile)
    except Exception as e:
        print("Failed to parse parameter file: ", e)

    if isPositional:
        # The in-code use* defaults above are the tuned outcome for the SET
        # games: they enable exactly the four models a positional game must
        # skip and disable the four it can run. Gate on KEY presence, not on
        # the file existing: HyperoptStatistics writes markov*/poisson*/...
        # values but never the use* flags, so the first weekly run would
        # otherwise create bestParams_jokerplus.json, flip this override off
        # and silently leave the game with zero statistical rows (pick3 only
        # escapes because its file carries useMarkov etc. from an old commit).
        # A use* flag that IS present in the tuned file stays authoritative.
        # (a manual override of a use* flag counts as present: it is authoritative too)
        try:
            tunedKeys = set(readServedParams(path, name).keys())
        except Exception:
            tunedKeys = set()
        for flag in ("useMarkov", "useMarkovMonteCarlo", "usePoissonMonteCarlo", "useLaplaceMonteCarlo"):
            if flag not in tunedKeys:
                bestParams_json_object[flag] = True

    specialColumnCount = next((count for game, count in SPECIAL_COLUMN_COUNTS.items() if game in name), 0)

    # Positional games: digit order matters (Pick3 straight/box/pair payouts,
    # Joker+ left/right runs), so every model must return digits in drawn
    # order instead of ascending-sorted. Explicitly set every run (not just
    # for positional games) since these model instances are module-level
    # singletons reused sequentially across games/history days.
    sortedPrediction = not isPositional

    subsets = getKenoSubsetSizes(name, bestParams_json_object)


    
    
    if bestParams_json_object["useMarkov"]:
        try:
            # Markov
            #print("Performing Markov Prediction")
            markov.setDataPath(dataPath)
            markov.setSoftMAxTemperature(bestParams_json_object["markovSoftMaxTemperature"]) 
            markov.setMinOccurrences(bestParams_json_object["markovMinOccurences"]) 
            markov.setAlpha(bestParams_json_object["markovAlpha"])
            markov.setRecencyWeight(bestParams_json_object["markovRecencyWeight"])
            markov.setRecencyMode(bestParams_json_object["markovRecencyMode"])
            markov.setPairDecayFactor(bestParams_json_object["markovPairDecayFactor"])
            markov.setSmoothingFactor(bestParams_json_object["markovSmoothingFactor"])
            markov.setSubsetSelectionMode(bestParams_json_object["markovSubsetSelectionMode"])
            markov.setBlendMode(bestParams_json_object["markovBlendMode"])
            markov.setMarkovOrder(bestParams_json_object["markovOrder"])
            markov.setTransitionMode(bestParams_json_object.get("markovTransitionMode", "column"))
            # A positional game can never be served a sorted ticket (drawn
            # order is what it pays on), whatever a tuned flag says; the
            # other games keep reading their tuned value.
            markov.setSortedPrediction(False if isPositional else bestParams_json_object["markovSortedPrediction"])
            markov.setUsePairScoring(bestParams_json_object["markovUsePairScoring"])
            markov.setPairScoringWeight(bestParams_json_object["markovPairScoringWeight"])
            markov.clear()

            markovPrediction = {
                "name": "Markov Model",
                "predictions": []
            }

            markovSequence, markovSubsets = helpers.run_model_with_special_column(markov, generateSubsets=subsets, skipRows=skipRows, skipLastColumns=skipLastColumns, specialColumnCount=specialColumnCount)
            
            markovPrediction["predictions"].append(markovSequence)
            for key in markovSubsets:
                markovPrediction["predictions"].append(markovSubsets[key])

            listOfDecodedPredictions.append(markovPrediction)
        except Exception as e:
            print("Failed to perform Markov: ", e)

    if bestParams_json_object["useMarkovMonteCarlo"]:
        try:
            # Markov Monte Carlo
            #print("Performing Markov Monte Carlo Prediction")
            markovMcBase.setDataPath(dataPath)
            markovMcBase.setSoftMAxTemperature(bestParams_json_object["markovMcSoftMaxTemperature"])
            markovMcBase.setMinOccurrences(bestParams_json_object["markovMcMinOccurences"])
            markovMcBase.setAlpha(bestParams_json_object["markovMcAlpha"])
            markovMcBase.setRecencyWeight(bestParams_json_object["markovMcRecencyWeight"])
            markovMcBase.setRecencyMode(bestParams_json_object["markovMcRecencyMode"])
            markovMcBase.setPairDecayFactor(bestParams_json_object["markovMcPairDecayFactor"])
            markovMcBase.setSmoothingFactor(bestParams_json_object["markovMcSmoothingFactor"])
            markovMcBase.setMarkovOrder(bestParams_json_object["markovMcOrder"])
            markovMcBase.setSortedPrediction(sortedPrediction)
            markovMonteCarlo.setNumOfSimulations(bestParams_json_object["markovMcNumSimulations"])

            markovMcPrediction = {
                "name": "MarkovMonteCarlo Model",
                "predictions": []
            }

            markovMcSequence, markovMcSubsets = helpers.run_model_with_special_column(markovMonteCarlo, generateSubsets=subsets, skipRows=skipRows, skipLastColumns=skipLastColumns, specialColumnCount=specialColumnCount)

            markovMcPrediction["predictions"].append(markovMcSequence)
            for key in markovMcSubsets:
                markovMcPrediction["predictions"].append(markovMcSubsets[key])

            listOfDecodedPredictions.append(markovMcPrediction)
        except Exception as e:
            print("Failed to perform Markov Monte Carlo: ", e)

    if not isPositional and bestParams_json_object["useMarkovBayesian"]:
        try:
            # Markov Bayesian
            #print("Performing Markov Bayesian Prediction")
            markovBayesian.setDataPath(dataPath)
            markovBayesian.setSoftMAxTemperature(bestParams_json_object["markovBayesianSoftMaxTemperature"])
            markovBayesian.setAlpha(bestParams_json_object["markovBayesianAlpha"] )
            markovBayesian.setMinOccurrences(bestParams_json_object["markovBayesianMinOccurences"])
            markovBayesian.setSortedPrediction(sortedPrediction)
            markovBayesian.clear()

            markovBayesianPrediction = {
                "name": "MarkovBayesian Model",
                "predictions": []
            }

            markovBayesianSequence, markovBayesianSubsets = helpers.run_model_with_special_column(markovBayesian, generateSubsets=subsets, skipRows=skipRows, skipLastColumns=skipLastColumns, specialColumnCount=specialColumnCount)
            markovBayesianPrediction["predictions"].append(markovBayesianSequence)
            for key in markovBayesianSubsets:
                markovBayesianPrediction["predictions"].append(markovBayesianSubsets[key])

            listOfDecodedPredictions.append(markovBayesianPrediction)
        except Exception as e:
            print("Failed to perform Markov Bayesian: ", e)

    if not isPositional and bestParams_json_object["usevMarkovBayesianEnhanced"]:
        try:
            # Markov Bayesian Enhanced
            #print("Performing Markov Bayesian Enhanced Prediction")
            markovBayesianEnhanced.setDataPath(dataPath)
            markovBayesianEnhanced.setSoftMAxTemperature(bestParams_json_object["markovBayesianEnhancedSoftMaxTemperature"])
            markovBayesianEnhanced.setAlpha(bestParams_json_object["markovBayesianEnhancedAlpha"])
            markovBayesianEnhanced.setMinOccurrences(bestParams_json_object["markovBayesianEnhancedMinOccurences"])
            markovBayesianEnhanced.setSortedPrediction(sortedPrediction)
            markovBayesianEnhanced.clear()

            markovBayesianEnhancedPrediction = {
                "name": "MarkovBayesianEnhanched Model",
                "predictions": []
            }

            markovBayesianEnhancedSequence, markovBayesianEnhancedSubsets = helpers.run_model_with_special_column(markovBayesianEnhanced, generateSubsets=subsets, skipRows=skipRows, skipLastColumns=skipLastColumns, specialColumnCount=specialColumnCount)
            markovBayesianEnhancedPrediction["predictions"].append(markovBayesianEnhancedSequence)
            for key in markovBayesianEnhancedSubsets:
                markovBayesianEnhancedPrediction["predictions"].append(markovBayesianEnhancedSubsets[key])

            listOfDecodedPredictions.append(markovBayesianEnhancedPrediction)
        except Exception as e:
            print("Failed to perform Markov Bayesian Enhanced: ", e)

    if bestParams_json_object["usePoissonMonteCarlo"]:
        try:
            # Poisson Distribution with Monte Carlo Analysis
            #print("Performing Poisson Monte Carlo Prediction")
            poissonMonteCarlo.setDataPath(dataPath)
            poissonMonteCarlo.setNumOfSimulations(bestParams_json_object["poissonMonteCarloNumberOfSimulations"])
            poissonMonteCarlo.setWeightFactor(bestParams_json_object["poissonMonteCarloWeightFactor"])
            poissonMonteCarlo.setRecentDraws(window_from(bestParams_json_object))   # the row's one window key (2026-12-23)
            poissonMonteCarlo.setSortedPrediction(sortedPrediction)
            poissonMonteCarlo.clear()

            poissonMonteCarloPrediction = {
                "name": "PoissonMonteCarlo Model",
                "predictions": []
            }

            poissonMonteCarloSequence, poissonMonteCarloSubsets = helpers.run_model_with_special_column(poissonMonteCarlo, generateSubsets=subsets, skipRows=skipRows, skipLastColumns=skipLastColumns, specialColumnCount=specialColumnCount)

            poissonMonteCarloPrediction["predictions"].append(poissonMonteCarloSequence)
            for key in poissonMonteCarloSubsets:
                poissonMonteCarloPrediction["predictions"].append(poissonMonteCarloSubsets[key])

            listOfDecodedPredictions.append(poissonMonteCarloPrediction)    
        except Exception as e:
            print("Failed to perform Poisson Distribution with Monte Carlo Analysis: ", e)

    if not isPositional and bestParams_json_object["usePoissonMarkov"]:
        try:
            # Poisson-Markov Distribution
            #print("Performing Poisson-Markov Prediction")
            poissonMarkov.setDataPath(dataPath)
            poissonMarkov.setWeights(poisson_weight=bestParams_json_object["poissonMarkovWeight"], markov_weight=(1-bestParams_json_object["poissonMarkovWeight"]))
            poissonMarkov.setNumberOfSimulations(bestParams_json_object["poissonMarkovNumberOfSimulations"])
            poissonMarkov.setSortedPrediction(sortedPrediction)

            poissonMarkovPrediction = {
                "name": "PoissonMarkov Model",
                "predictions": []
            }

            poissonMarkovSequence, poissonMarkovSubsets = helpers.run_model_with_special_column(poissonMarkov, generateSubsets=subsets, skipRows=skipRows, skipLastColumns=skipLastColumns, specialColumnCount=specialColumnCount)

            poissonMarkovPrediction["predictions"].append(poissonMarkovSequence)
            for key in poissonMarkovSubsets:
                poissonMarkovPrediction["predictions"].append(poissonMarkovSubsets[key])

            listOfDecodedPredictions.append(poissonMarkovPrediction)    
        except Exception as e:
            print("Failed to perform Poisson-Markov Distribution: ", e)

    if bestParams_json_object["useLaplaceMonteCarlo"]:
        try:
            # Laplace Distribution with Monte Carlo Analysis
            #print("Performing Laplace Monte Carlo Prediction")
            laplaceMonteCarlo.setDataPath(dataPath)
            laplaceMonteCarlo.setNumOfSimulations(bestParams_json_object["laplaceMonteCarloNumberOfSimulations"])
            laplaceMonteCarlo.setSortedPrediction(sortedPrediction)
            laplaceMonteCarlo.clear()

            laplaceMonteCarloPrediction = {
                "name": "LaplaceMonteCarlo Model",
                "predictions": []
            }


            laplaceMonteCarloSequence, laplaceMonteCarloSubsets = helpers.run_model_with_special_column(laplaceMonteCarlo, generateSubsets=subsets, skipRows=skipRows, skipLastColumns=skipLastColumns, specialColumnCount=specialColumnCount)
            laplaceMonteCarloPrediction["predictions"].append(laplaceMonteCarloSequence)
            for key in laplaceMonteCarloSubsets:
                laplaceMonteCarloPrediction["predictions"].append(laplaceMonteCarloSubsets[key])
            
            listOfDecodedPredictions.append(laplaceMonteCarloPrediction)
        except Exception as e:
            print("Failed to perform Laplace Distribution with Monte Carlo Analysis: ", e)

    if not isPositional and bestParams_json_object["useHybridStatisticalModel"]:
        try:
            # Hybrid Statistical Model
            #print("Performing Hybrid Statistical Model Prediction")
            hybridStatisticalModel.setDataPath(dataPath)
            hybridStatisticalModel.setSoftMaxTemperature(bestParams_json_object["hybridStatisticalModelSoftMaxTemperature"])
            hybridStatisticalModel.setAlpha(bestParams_json_object["hybridStatisticalModelAlpha"])
            hybridStatisticalModel.setMinOccurrences(bestParams_json_object["hybridStatisticalModelMinOcurrences"])
            hybridStatisticalModel.setNumberOfSimulations(bestParams_json_object["hybridStatisticalModelNumberOfSimulations"])
            hybridStatisticalModel.setSortedPrediction(sortedPrediction)
            hybridStatisticalModel.clear()

            hybridStatisticalModelPrediction = {
                "name": "HybridStatisticalModel",
                "predictions": []
            }

            hybridStatisticalModelSequence, hybridStatisticalModelSubsets = helpers.run_model_with_special_column(hybridStatisticalModel, generateSubsets=subsets, skipRows=skipRows, skipLastColumns=skipLastColumns, specialColumnCount=specialColumnCount)
            hybridStatisticalModelPrediction["predictions"].append(hybridStatisticalModelSequence)
            for key in hybridStatisticalModelSubsets:
                hybridStatisticalModelPrediction["predictions"].append(hybridStatisticalModelSubsets[key])
            
            listOfDecodedPredictions.append(hybridStatisticalModelPrediction)
        except Exception as e:
            print("Failed to perform Hybrid Statistical Model: ", e)

    # Phase 1 stacking meta-learner(s) (see TrainMetaLearner.py): blends each
    # base model's own per-number score into one learned P(drawn), instead of
    # the flat/weighted vote WeightedEnsemble Model uses. Skipped gracefully
    # if this game hasn't been trained yet (no meta_learner*.joblib).
    #
    # The positional games (Pick3, Joker+) are served too, but only from a
    # *positional* artifact ("positional": True, one classifier per drawn
    # slot - see TrainMetaLearner.py): a flat per-number ranking has no
    # notion of digit order (the reason WeightedEnsemble Model still skips
    # them), so their base models are asked for score_positions (per-slot
    # digit scores) instead of score_numbers, and the ticket is each slot's
    # argmax digit in drawn order, duplicates kept - see runMetaLearnerVariant
    # below. Joker+'s artifact additionally carries a special_model for the
    # zodiac sign, served exactly like euromillions' special_model and
    # appended as the 7th value.
    #
    # MetaLearnerV2 Model (lens diversity, see README) reuses the exact same
    # base-model scores as MetaLearner Model - only the trained model class
    # differs (GradientBoostingClassifier vs LogisticRegression, see
    # TrainMetaLearner.py) - so both are computed from one shared score pass
    # instead of scoring every base model twice.
    # --- FOUNDATION MODELS, and the baseline they must be read against -----
    # Pretrained time-series models asked, zero-shot, for each drawn
    # position's next value: amazon/chronos-2 (src/ChronosModel.py) and
    # google/timesfm-3.0 (src/TimesFmModel.py), both through the identical
    # protocol so what they agree on is a property of the data and what only
    # one of them sees is a property of that model. They run in their own
    # interpreter with their own libraries, cost a fraction of a second per
    # game once warm, and degrade to no row at all when those libraries are
    # absent - so they are on by default and harmless where they cannot run.
    #
    # LIVE DAY ONLY (liveDay; until 17 Dec 2026 read from skipRows == 0, which
    # the newest rebuilt day has too since that day), for two reasons that
    # agree. A history
    # rebuild runs this step in a pool of up to 8 spawned children, and a
    # foundation worker in each would add 0.8 GB (Chronos) or 2.8 GB
    # (TimesFM) on top of that child's TensorFlow import - 16 GB does not
    # stretch that far. It is also the honest choice: backfilling a new row
    # into days that are already scored would hand it a track record it never
    # earned out of sample, the same rule the tuned SubsetEnsemble row keeps.
    for foundationFlag, foundationModel, foundationRow in (
            ("useChronos", chronosModel, "Chronos Model"),
            ("useTimesFm", timesFmModel, "TimesFM Model")):
        if not liveDay or skipRows != 0 or not bestParams_json_object.get(foundationFlag, True):
            continue
        try:
            foundationModel.setDataPath(dataPath)
            foundationModel.setSortedPrediction(sortedPrediction)
            # Same context the meta-learner's feature was collected with
            # (ModelFactory.build_models): a row served on a different amount
            # of history than it was trained on is a different model.
            foundationModel.setRecentDraws(bestParams_json_object.get("foundationContext", 512))
            foundationModel.clear()
            foundationSequence, foundationSubsets = helpers.run_model_with_special_column(
                foundationModel, generateSubsets=subsets, skipRows=skipRows,
                skipLastColumns=skipLastColumns, specialColumnCount=specialColumnCount)
            if foundationSequence:
                foundationPrediction = {"name": foundationRow, "predictions": [foundationSequence]}
                for key in foundationSubsets:
                    foundationPrediction["predictions"].append(foundationSubsets[key])
                listOfDecodedPredictions.append(foundationPrediction)
        except Exception as e:
            print(f"Failed to perform {foundationRow} prediction: ", e)
        finally:
            # Release the worker as soon as this game's row exists. Kept
            # warm across a whole predictor run the two of them would hold
            # 3.7 GB while the deep-learning child is training, for the sake
            # of saving a 1.4 s / 4.2 s load per game.
            foundationModel.close()

    # The honest yardstick for every per-position model, Chronos first: for a
    # sorted game the k-th position is the k-th order statistic, so its
    # historical mode is right by arithmetic rather than by prediction. A
    # per-position model is only interesting once it beats this row, not once
    # it beats chance. On the positional games the same computation is the
    # per-slot most frequent digit, which on an honest process is noise.
    if bestParams_json_object.get("useOrderStatisticsBaseline", True):
        try:
            orderStatisticsBaseline.setDataPath(dataPath)
            orderStatisticsBaseline.setSortedPrediction(sortedPrediction)
            baselineSequence, baselineSubsets = helpers.run_model_with_special_column(
                orderStatisticsBaseline, generateSubsets=subsets, skipRows=skipRows,
                skipLastColumns=skipLastColumns, specialColumnCount=specialColumnCount)
            if baselineSequence:
                baselinePrediction = {"name": "OrderStatistics Baseline", "predictions": [baselineSequence]}
                for key in baselineSubsets:
                    baselinePrediction["predictions"].append(baselineSubsets[key])
                listOfDecodedPredictions.append(baselinePrediction)
        except Exception as e:
            print("Failed to build the OrderStatistics Baseline: ", e)

    # The market rows (README roadmap item 4, M3 - src/MarketModels.py): the
    # GARCH row and the Regime HMM row with its two ablations, for the market
    # games only. They model the returns file next to the game files and hand
    # back one bin per instrument like every row. The HMM rows keep their
    # regime templates under data/models/<market>/ across the daily refits
    # and log which regime they believe the market is in for the market page
    # (data/markets/<market>-regimes.json). useGarch / useRegimeHmm in
    # bestParams_<market>.json switch the rows off; both default on.
    marketRows = {}
    if Helpers.is_market_game(name):
        try:
            marketRows = marketRowsFor(name, dataPath, path, bestParams_json_object)
        except Exception as e:
            print("Failed to build the market rows: ", e)
        for rowName, rowModel in marketRows.items():
            if not bestParams_json_object.get("useGarch" if rowName == GARCH_NAME else "useRegimeHmm", True):
                continue
            try:
                rowSequence, _ = helpers.run_model_with_special_column(
                    rowModel, generateSubsets=[], skipRows=skipRows,
                    skipLastColumns=skipLastColumns, specialColumnCount=specialColumnCount)
                if rowSequence:
                    listOfDecodedPredictions.append({"name": rowName, "predictions": [list(rowSequence)]})
            except Exception as e:
                print(f"Failed to perform {rowName}: ", e)

    metaLearnerPath = os.path.join(path, "data", "models", name, "meta_learner.joblib")
    metaLearnerV2Path = os.path.join(path, "data", "models", name, "meta_learner_v2.joblib")
    # Quantum meta-learners (README's quantum research track, trained by
    # the same TrainMetaLearner.py run): identical artifact shape, so they
    # are served by the exact same runMetaLearnerVariant below - only the
    # trained model class inside differs (see src/QuantumModels.py).
    quantumMetaLearnerPath = os.path.join(path, "data", "models", name, "quantum_meta_learner.joblib")
    quantumVqcMetaLearnerPath = os.path.join(path, "data", "models", name, "quantum_vqc_meta_learner.joblib")
    # The quantum kernel's classical control - an RBF-kernel SVC on the same
    # reduced features (src/QuantumModels.RbfKernelClassifier) - is its own
    # row for the same reason: the comparison is made on the History page.
    classicalSvmMetaLearnerPath = os.path.join(path, "data", "models", name, "classical_svm_meta_learner.joblib")

    if any(os.path.exists(p) for p in (metaLearnerPath, metaLearnerV2Path, quantumMetaLearnerPath,
                                       quantumVqcMetaLearnerPath, classicalSvmMetaLearnerPath)):
        try:
            # Re-apply this game's tuned params to every base model
            # feeding the meta-learner(s), independent of whether that
            # model's own useX flag happens to be enabled above - these
            # are module-level singletons reused across games/history
            # days, so without this they could still hold a previous
            # game's config.
            markov.setDataPath(dataPath)
            markov.setSoftMAxTemperature(bestParams_json_object["markovSoftMaxTemperature"])
            markov.setMinOccurrences(bestParams_json_object["markovMinOccurences"])
            markov.setAlpha(bestParams_json_object["markovAlpha"])
            markov.setRecencyWeight(bestParams_json_object["markovRecencyWeight"])
            markov.setRecencyMode(bestParams_json_object["markovRecencyMode"])
            markov.setPairDecayFactor(bestParams_json_object["markovPairDecayFactor"])
            markov.setSmoothingFactor(bestParams_json_object["markovSmoothingFactor"])
            markov.setSubsetSelectionMode(bestParams_json_object["markovSubsetSelectionMode"])
            markov.setBlendMode(bestParams_json_object["markovBlendMode"])
            markov.setMarkovOrder(bestParams_json_object["markovOrder"])
            markov.setTransitionMode(bestParams_json_object.get("markovTransitionMode", "column"))
            # Positional games pin these two exactly like
            # ModelFactory.build_models (is_positional=True) does for
            # TrainMetaLearner.py - unsorted and pair-scored - so the
            # score_positions the positional artifact is served come from the
            # same Markov configuration it was trained on, even if a
            # bestParams_<game>.json ever says otherwise. Every other game
            # keeps reading its tuned flags, unchanged.
            markov.setSortedPrediction(False if isPositional else bestParams_json_object["markovSortedPrediction"])
            markov.setUsePairScoring(True if isPositional else bestParams_json_object["markovUsePairScoring"])
            markov.setPairScoringWeight(bestParams_json_object["markovPairScoringWeight"])

            markovMcBase.setDataPath(dataPath)
            markovMcBase.setSoftMAxTemperature(bestParams_json_object["markovMcSoftMaxTemperature"])
            markovMcBase.setMinOccurrences(bestParams_json_object["markovMcMinOccurences"])
            markovMcBase.setAlpha(bestParams_json_object["markovMcAlpha"])
            markovMcBase.setRecencyWeight(bestParams_json_object["markovMcRecencyWeight"])
            markovMcBase.setRecencyMode(bestParams_json_object["markovMcRecencyMode"])
            markovMcBase.setPairDecayFactor(bestParams_json_object["markovMcPairDecayFactor"])
            markovMcBase.setSmoothingFactor(bestParams_json_object["markovMcSmoothingFactor"])
            markovMcBase.setMarkovOrder(bestParams_json_object["markovMcOrder"])
            markovMcBase.setSortedPrediction(sortedPrediction)
            markovMonteCarlo.setNumOfSimulations(bestParams_json_object["markovMcNumSimulations"])

            markovBayesian.setDataPath(dataPath)
            markovBayesian.setSoftMAxTemperature(bestParams_json_object["markovBayesianSoftMaxTemperature"])
            markovBayesian.setAlpha(bestParams_json_object["markovBayesianAlpha"])
            markovBayesian.setMinOccurrences(bestParams_json_object["markovBayesianMinOccurences"])
            markovBayesian.setSortedPrediction(sortedPrediction)

            markovBayesianEnhanced.setDataPath(dataPath)
            markovBayesianEnhanced.setSoftMAxTemperature(bestParams_json_object["markovBayesianEnhancedSoftMaxTemperature"])
            markovBayesianEnhanced.setAlpha(bestParams_json_object["markovBayesianEnhancedAlpha"])
            markovBayesianEnhanced.setMinOccurrences(bestParams_json_object["markovBayesianEnhancedMinOccurences"])
            markovBayesianEnhanced.setSortedPrediction(sortedPrediction)

            poissonMonteCarlo.setDataPath(dataPath)
            poissonMonteCarlo.setNumOfSimulations(bestParams_json_object["poissonMonteCarloNumberOfSimulations"])
            poissonMonteCarlo.setWeightFactor(bestParams_json_object["poissonMonteCarloWeightFactor"])
            poissonMonteCarlo.setRecentDraws(window_from(bestParams_json_object))   # the row's one window key (2026-12-23)
            poissonMonteCarlo.setSortedPrediction(sortedPrediction)

            poissonMarkov.setDataPath(dataPath)
            poissonMarkov.setWeights(poisson_weight=bestParams_json_object["poissonMarkovWeight"], markov_weight=(1 - bestParams_json_object["poissonMarkovWeight"]))
            poissonMarkov.setNumberOfSimulations(bestParams_json_object["poissonMarkovNumberOfSimulations"])
            poissonMarkov.setSortedPrediction(sortedPrediction)

            laplaceMonteCarlo.setDataPath(dataPath)
            laplaceMonteCarlo.setNumOfSimulations(bestParams_json_object["laplaceMonteCarloNumberOfSimulations"])
            laplaceMonteCarlo.setSortedPrediction(sortedPrediction)

            # Same configuration boostingMethod applies (and the same
            # ModelFactory.build_models applies when TrainMetaLearner.py
            # builds the training data), so the boosting feature the
            # meta-learner is served here is the one it was trained on.
            # .get() with defaults: these keys won't exist in a
            # bestParams_<game>.json written before HyperoptBoost.py ran.
            # Note the meta-learner scores main and special columns in two
            # separate passes, so this fits more than once per prediction -
            # src/XGBoost.py's fit cache keeps that to one fit per range.
            apply_boosting_params(xgboostPredictor, bestParams_json_object, "xgBoost")
            xgboostPredictor.setDataPath(dataPath)
            xgboostPredictor.setSortedPrediction(sortedPrediction)
            # Measured on this 16-core box (eurodreams, 50 nested binary
            # fits, estimators=50): 1 thread 2.8s, 4 threads 6.7s, 15
            # threads did not finish in 9+ minutes - the per-number
            # binary fits are far too small for OpenMP, whose spin-wait
            # overhead dominates and oversubscribes against everything
            # else. Same reasoning as ModelFactory.build_models'
            # setNumThreads(1).
            xgboostPredictor.setNumThreads(1)
            xgboostPredictor.setSaveModels(False)

            modelInstances = {
                "Markov Model": markov,
                "MarkovMonteCarlo Model": markovMonteCarlo,
                "MarkovBayesian Model": markovBayesian,
                "MarkovBayesianEnhanched Model": markovBayesianEnhanced,
                "PoissonMonteCarlo Model": poissonMonteCarlo,
                "PoissonMarkov Model": poissonMarkov,
                "LaplaceMonteCarlo Model": laplaceMonteCarlo,
                "XGBoost Model": xgboostPredictor,
            }
            # A market artifact (TrainMetaLearner on crypto/shares) was trained
            # with the market rows' probabilities as columns
            # (ModelFactory.build_models game=): served from the same
            # instances the row block above ran, so this day's fit is reused.
            modelInstances.update(marketRows)

            # The foundation models are features of the meta-learner too
            # (ModelFactory.BASE_MODEL_NAMES), and an artifact asks for a
            # column by name: without an instance here the column would be
            # served as 0.0 while it was TRAINED on real scores - a silent
            # train/serve mismatch, the worst kind. Added whenever the
            # libraries are installed, not behind the feature flag: the
            # artifact's own feature_names decide what is asked for, and a
            # column it names must be answered honestly or not at all. The
            # row block above has already filled this day's cache, so these
            # cost nothing here; if a game serves the feature with the row
            # switched off, the worker starts once for the day.
            for featureName, featureModel in (("Chronos Model", chronosModel), ("TimesFM Model", timesFmModel)):
                if not type(featureModel).installed():
                    continue
                featureModel.setDataPath(dataPath)
                featureModel.setSortedPrediction(not isPositional)
                featureModel.setRecentDraws(bestParams_json_object.get("foundationContext", 512))
                modelInstances[featureName] = featureModel

            def scoreNumbersFor(featureNames, skipLast, special):
                scored = {
                    featureName: modelInstances[featureName].score_numbers(
                        skipRows=skipRows, skipLastColumns=skipLast, specialColumnCount=special)
                    for featureName in featureNames if featureName in modelInstances
                }
                if special == 0:
                    rowScores.update(scored)      # the main-number rankings double as the rows' multi-pick rankings
                return scored

            def rankByModel(model, featureNames, perModelScores, numberRange):
                featureMatrix = [
                    [perModelScores.get(featureName, {}).get(number, 0.0) for featureName in featureNames]
                    for number in numberRange
                ]
                # 21 Dec 2026: ranked by the model's own ranking score (the
                # kernel SVM rows' decision function, not libsvm's CV Platt
                # probability, which was flat or inverted on these tables);
                # the probabilities still come back for subsets and row scores
                from src.QuantumModels import rank_numbers
                return rank_numbers(model, featureMatrix, numberRange)

            def scorePositionsFor(featureNames):
                # Positional counterpart of scoreNumbersFor: one {digit: score}
                # dict per drawn slot from every base model that models slots
                # (score_positions - see src/Markov.py and friends). A feature
                # the artifact names but no model here can score positionally
                # simply stays absent, which positionProbabilities reads as
                # 0.0 - the same value TrainMetaLearner.py's training table
                # put there. Slots are the main digits only: Joker+'s zodiac
                # column is dropped via skipLastColumns (same main-only call
                # scoreNumbersFor makes) and scored by the special_model
                # instead; pick3 has no special column, so this is its plain
                # skipLastColumns.
                return {
                    featureName: modelInstances[featureName].score_positions(
                        skipRows=skipRows,
                        skipLastColumns=specialColumnCount if specialColumnCount > 0 else skipLastColumns,
                        specialColumnCount=0)
                    for featureName in featureNames
                    if featureName in modelInstances and hasattr(modelInstances[featureName], "score_positions")
                }

            def positionProbabilities(model, featureNames, perModelPositionScores, position, digits):
                # Positional analogue of rankByModel for one slot: a row per
                # digit, a column per feature, read from that slot's
                # score_positions dict. A model that returned fewer slots
                # (e.g. Markov's [] on empty history) contributes 0.0.
                # Same per-slot normalization TrainMetaLearner applied when
                # building the training table (Helpers.normalize_position_scores)
                # - the artifact was fitted on probabilities, so it must be
                # served probabilities, not MarkovMonteCarlo's raw vote counts.
                normalizedByFeature = {
                    featureName: helpers.normalize_position_scores(perModelPositionScores.get(featureName, []))
                    for featureName in featureNames
                }
                featureMatrix = []
                for digit in digits:
                    featureRow = []
                    for featureName in featureNames:
                        slots = normalizedByFeature[featureName]
                        featureRow.append(slots[position].get(digit, 0.0) if position < len(slots) else 0.0)
                    featureMatrix.append(featureRow)
                return model.predict_proba(featureMatrix)[:, 1]

            # Cached by feature-name tuple so MetaLearner Model and
            # MetaLearnerV2 Model (same 7 base models, different trained
            # classifier - see TrainMetaLearner.py) don't score everything
            # twice when both artifacts exist and share the same features.
            # positionScoresByFeatures is the positional-game equivalent.
            mainScoresByFeatures = {}
            specialScoresByFeatures = {}
            positionScoresByFeatures = {}

            def runMetaLearnerVariant(artifactPath, displayName, subsetModeKey, subsetTemperatureKey):
                if not os.path.exists(artifactPath):
                    return
                try:
                    artifact = cachedMetaArtifact(artifactPath)

                    featureNames = tuple(artifact["feature_names"])

                    if artifact.get("positional"):
                        # Positional (Pick3/Joker+) artifact: one classifier
                        # per drawn slot, each fed the digit-by-feature matrix
                        # of that slot's score_positions - same feature order
                        # and 0.0-for-missing convention as the training table
                        # it learned from (TrainMetaLearner.py). The ticket is
                        # each slot's argmax digit in drawn order: NOT sorted
                        # (exact order is what pays) and duplicates kept
                        # (both games routinely draw them). np.argmax's
                        # first-max rule over ascending digits resolves a tie
                        # to the lowest digit, deterministically. The number
                        # of positions is the artifact's (3 for pick3, 6 for
                        # jokerplus), never hardcoded. No subsets: neither
                        # game has any (getKenoSubsetSizes).
                        if featureNames not in positionScoresByFeatures:
                            positionScoresByFeatures[featureNames] = scorePositionsFor(featureNames)
                        perModelPositionScores = positionScoresByFeatures[featureNames]

                        digits = [int(digit) for digit in artifact.get(
                            "classes", range(artifact["min_number"], artifact["max_number"] + 1))]
                        ticket = []
                        for position, positionModel in enumerate(artifact["position_models"]):
                            probabilities = positionProbabilities(
                                positionModel, featureNames, perModelPositionScores, position, digits)
                            ticket.append(digits[int(np.argmax(probabilities))])

                        # Joker+: the zodiac sign is not a slot of the digit
                        # sequence but its own special column, so it is
                        # served from the artifact's special_model exactly
                        # like euromillions' stars (special-only score pass
                        # over the codes 0..11) and appended as the 7th value.
                        if specialColumnCount > 0 and "special_model" in artifact:
                            if featureNames not in specialScoresByFeatures:
                                specialScoresByFeatures[featureNames] = scoreNumbersFor(featureNames, 0, specialColumnCount)
                            perModelSpecialScores = specialScoresByFeatures[featureNames]
                            specialNumberRange = list(range(artifact["special_min_number"], artifact["special_max_number"] + 1))
                            _, rankedSpecialNumbers = rankByModel(artifact["special_model"], featureNames, perModelSpecialScores, specialNumberRange)
                            # the sign most-probable-first like every special (21 Dec 2026; one value, so unchanged)
                            ticket = ticket + metaLearnerTicket([], 0, rankedSpecialNumbers, artifact["special_draw_size"])

                        listOfDecodedPredictions.append({"name": displayName, "predictions": [ticket]})
                        return

                    if isPositional:
                        # A flat (per-number) artifact would rank digits as a
                        # set and hand a positional game a sorted,
                        # deduplicated ticket - silently wrong, so it is
                        # refused rather than served. TrainMetaLearner.py only
                        # ever writes positional artifacts for these games.
                        print(f"Skipping {displayName} for {name}: artifact is not positional")
                        return

                    # Main numbers: same main-only call (drops the special
                    # column(s) via skipLastColumns) every individual
                    # model's own run() makes via
                    # Helpers.run_model_with_special_column - see
                    # Backtester.py's collect_scores split for why this
                    # must not also pass specialColumnCount in the same
                    # call.
                    if featureNames not in mainScoresByFeatures:
                        mainScoresByFeatures[featureNames] = scoreNumbersFor(
                            featureNames, specialColumnCount if specialColumnCount > 0 else skipLastColumns, 0)
                    perModelScores = mainScoresByFeatures[featureNames]

                    minNumber = artifact["min_number"]
                    maxNumber = artifact["max_number"]
                    numberRange = list(range(minNumber, maxNumber + 1))
                    probabilities, rankedNumbers = rankByModel(artifact["model"], featureNames, perModelScores, numberRange)
                    # most-probable-first, mains then specials, never sorted (21 Dec 2026, metaLearnerTicket); the
                    # subsets below are taken from this ticket by the scores, so their numbers do not change
                    ticket = metaLearnerTicket(rankedNumbers, artifact["draw_size"])

                    if specialColumnCount > 0 and "special_model" in artifact:
                        if featureNames not in specialScoresByFeatures:
                            specialScoresByFeatures[featureNames] = scoreNumbersFor(featureNames, 0, specialColumnCount)
                        perModelSpecialScores = specialScoresByFeatures[featureNames]
                        specialNumberRange = list(range(artifact["special_min_number"], artifact["special_max_number"] + 1))
                        _, rankedSpecialNumbers = rankByModel(artifact["special_model"], featureNames, perModelSpecialScores, specialNumberRange)
                        ticket = ticket + metaLearnerTicket([], 0, rankedSpecialNumbers, artifact["special_draw_size"])

                    predictions = [ticket]
                    mainScoreByNumber = dict(zip(numberRange, probabilities))
                    rowScores[displayName] = mainScoreByNumber
                    for subsetSize in subsets:
                        predictions.append(helpers.generate_subset_from_scores(
                            mainScoreByNumber, ticket, subsetSize,
                            mode=bestParams_json_object.get(subsetModeKey, "softmax"),
                            temperature=bestParams_json_object.get(subsetTemperatureKey, 0.5)))

                    listOfDecodedPredictions.append({"name": displayName, "predictions": predictions})
                except Exception as e:
                    print(f"Failed to perform {displayName} prediction: ", e)

            runMetaLearnerVariant(metaLearnerPath, "MetaLearner Model", "metaLearnerSubsetMode", "metaLearnerSubsetTemperature")
            runMetaLearnerVariant(metaLearnerV2Path, "MetaLearnerV2 Model", "metaLearnerV2SubsetMode", "metaLearnerV2SubsetTemperature")
            # Quantum rows share the classical rows' feature names, so the
            # score caches above mean all five variants cost one scoring
            # pass; runMetaLearnerVariant's artifact-missing early-return
            # and per-variant try/except give each row a graceful skip and
            # failure isolation (an artifact that fails to unpickle - e.g.
            # src/QuantumModels.py missing on an older checkout - only
            # loses its own row).
            runMetaLearnerVariant(quantumMetaLearnerPath, "QuantumMetaLearner Model", "quantumMetaLearnerSubsetMode", "quantumMetaLearnerSubsetTemperature")
            runMetaLearnerVariant(quantumVqcMetaLearnerPath, "QuantumVQC Model", "quantumVqcSubsetMode", "quantumVqcSubsetTemperature")
            runMetaLearnerVariant(classicalSvmMetaLearnerPath, "ClassicalSVM Model", "classicalSvmSubsetMode", "classicalSvmSubsetTemperature")
        except Exception as e:
            print("Failed to perform Meta-Learner prediction: ", e)

    runStatisticalMemoriseRows(listOfDecodedPredictions, name, skipRows, skipLastColumns, specialColumnCount, subsets,
                               bestParams_json_object, rowScores)

    if orderedGame(name):
        mainSkip = specialColumnCount if specialColumnCount > 0 else skipLastColumns
        rankable = {
            "Markov Model": markov, "MarkovMonteCarlo Model": markovMonteCarlo, "MarkovBayesian Model": markovBayesian,
            "MarkovBayesianEnhanched Model": markovBayesianEnhanced, "PoissonMonteCarlo Model": poissonMonteCarlo,
            "PoissonMarkov Model": poissonMarkov, "LaplaceMonteCarlo Model": laplaceMonteCarlo,
            "OrderStatistics Baseline": orderStatisticsBaseline, "Chronos Model": chronosModel, "TimesFM Model": timesFmModel,
        }
        scoredHere = []
        for row in listOfDecodedPredictions:
            rowName = row.get("name")
            if rowName not in rowScores and rowName in rankable and hasattr(rankable[rowName], "score_numbers"):
                try:
                    rowScores[rowName] = rankable[rowName].score_numbers(skipRows=skipRows, skipLastColumns=mainSkip)
                    scoredHere.append(rowName)
                except Exception as e:
                    print(f"No number ranking for {rowName}: {e}")
            try:
                applyMultiPick(name, row, rowScores.get(rowName))
            except Exception as e:
                print(f"No multi-pick for {rowName}: {e}")
        statistical = [r for r in scoredHere if r in ("Markov Model", "MarkovMonteCarlo Model", "MarkovBayesian Model",
                                                      "MarkovBayesianEnhanched Model", "PoissonMonteCarlo Model", "PoissonMarkov Model",
                                                      "LaplaceMonteCarlo Model")]
        if statistical:
            # with a meta-learner artifact these rankings come free from its scoring; without one this is the cost
            print(f"{name}: multi-pick rankings computed here for {len(statistical)} statistical row(s) - no meta-learner artifact "
                  f"under data/models/{name}/ scored them; about ten seconds a day until TrainMetaLearner.py has run")

    return listOfDecodedPredictions

# (instance, bestParams key prefix, display name, use-flag key, is_multi_label).
#
# Three gradient-boosting libraries x two formulations, each its own tracked
# row so the comparison is like-for-like: all six share the identical feature
# window, ticket construction and subset generator (see src/BoostingBase.py),
# so a difference between rows is attributable to the library or the
# formulation, not to incidental plumbing differences.
#
# XGBoost Model keeps the unprefixed-by-history "xgBoost" prefix and the
# "useBoost" flag it already has in every bestParams_<game>.json, so its
# tracked history stays continuous. Each model gets its own isolated
# try/except (like every other model in this file) so one failing - including
# one whose library isn't installed - doesn't take down the others.
BOOSTING_MODELS = [
    # Deliberately the module-level xgboostPredictor singleton, not a fresh
    # instance: statisticalMethod's meta-learner block scores the very same
    # object for this game/day, so sharing it lets BoostingBase's fit cache
    # serve both from one training run.
    (xgboostPredictor, "xgBoost", "XGBoost Model", "useBoost", False),
    (XGBoostMultiLabelPredictor(), "xgBoostMl", "XGBoostMultiLabel Model", "useXgBoostMultiLabel", True),
    (LightGBMPredictor(), "lightGbm", "LightGBM Model", "useLightGbm", False),
    (LightGBMMultiLabelPredictor(), "lightGbmMl", "LightGBMMultiLabel Model", "useLightGbmMultiLabel", True),
    (CatBoostPredictor(), "catBoost", "CatBoost Model", "useCatBoost", False),
    (CatBoostMultiLabelPredictor(), "catBoostMl", "CatBoostMultiLabel Model", "useCatBoostMultiLabel", True),
]


# The boosting memorise rows (8 Nov 2026; src/RowVariants.py): the row's tuned parameters with deep,
# unregularised trees - no minimum child weight, no L2, every row and column, a high learning rate and many
# rounds - so the ensemble fits its training draws instead of stopping at the counts. CatBoost's are off by
# default (bestParams "memoriseCatBoost"): depth is its real cost knob (a keno multi-label fit at the tuned depth
# took ~17 minutes) and depth 8 every day would cost hours.
MEMORISE_BOOSTING = {"setMaxDepth": 8, "setEstimators": 300, "setLearningRate": 0.3, "setMinChildWeight": 0.0,
                     "setRegLambda": 0.0, "setSubsample": 1.0, "setColsampleByTree": 1.0}
# Where those settings do not memorise (25 Dec 2026), by row prefix and game. Without L2, LightGBM's leaf values on
# a rare class are a gradient sum over a Hessian sum near zero: the loss of its multiclass fits on these three games
# went from about 2 to 33 within 25 rounds, and the row played from trees that knew 2-16% of their own training
# draws. L2 1 keeps the 300 rounds and gives them all back; 0.1 is enough on the data of that day and 0.01 is not,
# so 1 leaves room. LightGBM's own min_sum_hessian_in_leaf repairs it too, from 0.1 (0.01 does not), and is 3-4 times
# faster on keno, but no row has a setting for it, and side by side the time no longer matters. The rows that
# memorise as they are (its other games, its multi-label rows, XGBoost's) keep their settings and so their series.
MEMORISE_BOOSTING_REPAIRS = {("lightGbm", "keno"): {"setRegLambda": 1.0}, ("lightGbm", "lotto"): {"setRegLambda": 1.0},
                             ("lightGbm", "euromillions"): {"setRegLambda": 1.0}}


def boostingMemoriseEnabled(prefix, bestParams_json_object, name):
    if not memoriseRowsEnabled(bestParams_json_object, name):
        return False
    if prefix.lower().startswith("catboost"):
        return bool(bestParams_json_object.get("memoriseCatBoost", False))
    return True


def runBoostingMemoriseRow(model, prefix, displayName, rows, dataPath, path, name, bestParams_json_object, subsets,
                           skipRows, skipLastColumns, specialColumnCount, isPositional):
    """
    "<row> · Memorise" for one boosting row: a fresh instance (its own empty fit cache, nothing saved), the tuned
    parameters, then MEMORISE_BOOSTING and its repair for this row and game. Its fits run side by side
    (25 Dec 2026: the same models, src/BoostingBase.py setParallelFits; not CatBoost's, which was not measured), and
    the row says whether it did memorise: "memorised", from training_check on its own training draws.
    """
    variantName = rowVariants.variant_name(displayName, rowVariants.MEMORISE)
    started = time.time()
    try:
        fresh = type(model)()
        apply_boosting_params(fresh, bestParams_json_object, prefix)
        for setter, value in {**MEMORISE_BOOSTING, **MEMORISE_BOOSTING_REPAIRS.get((prefix, name), {})}.items():
            getattr(fresh, setter)(value)
        fresh.setDataPath(dataPath)
        fresh.setModelPath(os.path.join(path, "data", "models", f"{prefix.lower()}_{name}_memorise_models"))
        fresh.setSortedPrediction(not isPositional)
        fresh.setNumThreads(1)
        if not prefix.lower().startswith("catboost"):
            fresh.setParallelFits(parallel_fit_width())
        fresh.setSaveModels(False)
        sequence, modelSubsets = helpers.run_model_with_special_column(
            fresh, generateSubsets=subsets, skipRows=skipRows, skipLastColumns=skipLastColumns,
            specialColumnCount=specialColumnCount)
        row = {"name": variantName, "predictions": [sequence] + [modelSubsets[k] for k in modelSubsets],
               "variant": rowVariants.MEMORISE, "parent": displayName}
        if orderedGame(name):
            try:
                applyMultiPick(name, row, fresh.score_numbers(
                    skipRows=skipRows, skipLastColumns=specialColumnCount if specialColumnCount > 0 else skipLastColumns))
            except Exception as e:
                print(f"No multi-pick for {variantName}: {e}")
        try:
            check = fresh.training_check()
            if check:
                row["memorised"] = check
                print(f"{variantName}: {'memorised' if check['ok'] else 'DID NOT MEMORISE'} - gives back "
                      f"{check['accuracy']:.0%} of its training draws' numbers (worst slot or number {check['lowest']:.0%}), "
                      f"{check['rounds']} of {check['asked']} rounds kept at the least")
        except Exception as e:
            print(f"No training check for {variantName}: {e}")
        rows.append(row)
        print(f"{variantName}: {time.time() - started:.0f}s")
    except Exception as e:
        print(f"Failed to perform {variantName}: ", e)


def boostingMethod(listOfDecodedPredictions, dataPath, path, name, skipRows=0, skipLastColumns=0):
    """
    Every gradient-boosting model as its own tracked prediction row, driven
    exactly like the statistical models above: the same
    Helpers.run_model_with_special_column call (so Euromillions' star columns /
    EuroDreams' dream number / VikingLotto's super viking are modeled
    independently, and Lotto's unplayed bonus column is dropped), the same
    getKenoSubsetSizes subset choice, and the same {size: subset} dict.

    The multi-label models are skipped for the positional games (Pick3,
    Joker+ - Helpers.is_positional_game): they model set membership ("is this
    number in the next draw"), which cannot represent digit order or the
    repeated digits those games routinely produce - the same reason
    WeightedEnsemble Model is skipped there (the meta-learner instead serves
    them from a positional artifact, see statisticalMethod). The per-position
    models are generic over the number of slots (3 for pick3, 6 for
    jokerplus - see src/BoostingBase.py PerPositionBoostingPredictor).
    """
    bestParams_json_object = {
        "use_5": True, "use_6": True, "use_7": True,
        "use_8": True, "use_9": True, "use_10": True,
    }
    # Every model runs unless its flag is explicitly disabled - hyperopt tunes
    # each model but never turns one off, so their real-life results stay
    # comparable over time.
    bestParams_json_object.update({useKey: True for _, _, _, useKey, _ in BOOSTING_MODELS})

    try:
        # Load hyperopt parameters if exists
        # Merged over the in-code defaults (not replacing them) for the
        # same reason statisticalMethod does it: a
        # bestParams_<game>.json written before a newer key exists
        # would otherwise KeyError on every lookup of that key. The
        # manual overrides (Admin > Parameters) are applied on top.
        bestParams_json_object.update(readServedParams(path, name))
    except Exception as e:
        print("Failed to parse parameter file in boost method: ", e)

    subsets = getKenoSubsetSizes(name, bestParams_json_object)
    specialColumnCount = next((count for game, count in SPECIAL_COLUMN_COUNTS.items() if game in name), 0)
    isPositional = Helpers.is_positional_game(name)

    for model, prefix, displayName, useKey, isMultiLabel in BOOSTING_MODELS:
        if not bestParams_json_object.get(useKey, True):
            continue

        if isPositional and isMultiLabel:
            continue

        try:
            apply_boosting_params(model, bestParams_json_object, prefix)
            model.setDataPath(dataPath)
            model.setModelPath(os.path.join(path, "data", "models", f"{prefix.lower()}_{name}_models"))
            # Positional games (Pick3, Joker+) - digits stay in drawn order,
            # duplicates included. Every other game gets a ticket of distinct
            # numbers: the most probable ones, since 2026-12-28 on the
            # per-position rows too (src/BoostingBase.py _build_ticket: most
            # probable first, the stars and the other specials from their own
            # range). Set explicitly each run: these are module-level
            # singletons reused across games/history days.
            model.setSortedPrediction(not isPositional)
            # This step runs single-process, but giving the library the
            # machine's cores was measured to be actively harmful on this
            # box: the per-number binary fits are so small that OpenMP
            # spin-wait overhead dominates (eurodreams, estimators=50:
            # 1 thread 2.8s, 4 threads 6.7s, 15 threads >9 minutes). One
            # thread, matching ModelFactory.build_models.
            model.setNumThreads(1)
            model.setSaveModels(True)
            # No clear() here (unlike the statistical models, whose clear()
            # drops accumulated counts): BoostingBase keys its fit cache on the
            # data slice *and* every training hyperparameter, so a stale fit
            # can never be reused. Keeping it means the main-numbers fit the
            # meta-learner block already did for this game/day is reused rather
            # than retrained.

            sequence, modelSubsets = helpers.run_model_with_special_column(
                model, generateSubsets=subsets, skipRows=skipRows,
                skipLastColumns=skipLastColumns, specialColumnCount=specialColumnCount)

            prediction = {"name": displayName, "predictions": [sequence]}
            for key in modelSubsets:
                prediction["predictions"].append(modelSubsets[key])

            if orderedGame(name):
                # the fit is cached, so the ranking costs a prediction pass only
                try:
                    applyMultiPick(name, prediction, model.score_numbers(
                        skipRows=skipRows, skipLastColumns=specialColumnCount if specialColumnCount > 0 else skipLastColumns))
                except Exception as e:
                    print(f"No multi-pick for {displayName}: {e}")

            listOfDecodedPredictions.append(prediction)
        except Exception as e:
            print(f"Failed to perform {displayName}: ", e)
            continue

        if boostingMemoriseEnabled(prefix, bestParams_json_object, name):
            runBoostingMemoriseRow(model, prefix, displayName, listOfDecodedPredictions, dataPath, path, name,
                                   bestParams_json_object, subsets, skipRows, skipLastColumns, specialColumnCount,
                                   isPositional)

    return listOfDecodedPredictions


if __name__ == "__main__":
    
    if is_running():
        print("Another instance is already running. Exiting.")
        sys.exit(1)

    if not create_lock():
        print("Failed to create lock file. Exiting.")
        sys.exit(1)

    exitStatus = 0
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

        parser.add_argument('-r', '--rebuild_history', type=helpers.str2bool, default=False)
        parser.add_argument(
            '-a', '--ai', type=helpers.str2bool, default=False,
            help='Enable the HEAVY deep learning models (LSTM/TCN/Unified). '
                 'Off by default; the daily cron (runPredictor.sh) turns it on '
                 'now that every training run is capped by --dl-model-seconds '
                 'and the per-day DL child by --dl-timeout, so training can no '
                 'longer block the prediction flow (it did, so it was off from '
                 'mid-August 2026 until this landed). The '
                 'lightweight research models (Transformer/GNN/Autoencoder) '
                 'run regardless, gated by their own useTransformer/useGnn/'
                 'useAutoencoder keys in bestParams_<game>.json. ANDed with '
                 'each game\'s own ai flag in the datasets list.')
        parser.add_argument(
            '--dl-model-seconds', type=int, default=DL_MODEL_SECONDS,
            help='Wall-clock training budget per deep learning model per day (default 240). At the '
                 'budget the run stops like an early stop and predicts with the best weights so far - '
                 'the row survives, only training quality degrades. Checked after every batch, so a '
                 'model can overrun by one batch (a freshly compiled graph\'s first batch took up to 50 s). '
                 '0 = unlimited, which also switches the automatic --dl-timeout off.')
        parser.add_argument(
            '--dl-timeout', type=int, default=DL_TIMEOUT_SECONDS,
            help='Hard deadline in seconds for the whole per-day deep learning child; at the deadline '
                 'the child is killed and the rows it had finished are kept (cheap rows run first). '
                 '0 (default) = auto: enabled models x (--dl-model-seconds + 60 s of load/compile/predict '
                 'overhead) + 120 s child start-up - 42 min for 8 models at the default budget, more with the Memorise rows. With '
                 '--dl-model-seconds 0 there is no automatic deadline; pass one here to keep a hard cap.')
        parser.add_argument(
            '-b', '--boost', type=helpers.str2bool, default=True,
            help='Enable the gradient boosting models. ANDed with each '
                 'game\'s own boost flag in the datasets list.')
        parser.add_argument('-d', '--days', type=int, default=31)
        parser.add_argument('-s', '--save', type=helpers.str2bool, default=True)
        parser.add_argument(
            '-g', '--games',
            type=str,
            default="euromillions,lotto,eurodreams,jokerplus,keno,pick3,vikinglotto,crypto,shares,cryptoweek,sharesweek,cryptomonth,sharesmonth",
            help='Comma-separated list of games, e.g. "euromillions,lotto,..."'
        )
        args = parser.parse_args()

        print_intro()

        current_year = datetime.now().year
        print("Current Year:", current_year)

        daysToRebuild = int(args.days)
        rebuildHistory = bool(args.rebuild_history)
        pushToGit = bool(args.save)
        aiEnabled = bool(args.ai)
        boostEnabled = bool(args.boost)
        DL_MODEL_SECONDS = max(0, int(args.dl_model_seconds))
        DL_TIMEOUT_SECONDS = max(0, int(args.dl_timeout))

        print("Deep learning enabled: ", aiEnabled)
        print("Deep learning budgets: ", f"{DL_MODEL_SECONDS}s per model training" if DL_MODEL_SECONDS else "no per-model budget",
              "/", f"{DL_TIMEOUT_SECONDS}s per day" if DL_TIMEOUT_SECONDS else "auto deadline per day")
        print("Boosting enabled: ", boostEnabled)

        print("Push to git: ", pushToGit)

        # Convert the comma-separated string into a clean list
        games = [g.strip() for g in args.games.split(',') if g.strip()]

        print("Selected games:", games)

        path = os.getcwd()

        # Here we can force disable ai and boost methods. If enabled here we let hyperopt decide
        # (boost is on for every game now that XGBoost Model runs on the same
        # interface as the statistical/DL models - it gets its own tracked
        # prediction row, tuned by HyperoptBoost.py, so its real-life results
        # can be compared against every other method.)
        datasets = [
            # (dataset_name, model_type, skip_last_columns, ai, xgboost)
            ("euromillions", "lstm_model", 0, True, True),
            ("lotto", "lstm_model", 1, True, True),
            ("eurodreams", "lstm_model", 0, True, True),
            # skip_last_columns is 0: the zodiac column is a MODELED special
            # column (SPECIAL_COLUMN_COUNTS), not an unplayed trailing value
            # like lotto's bonus, so it must stay in the loaded data.
            ("jokerplus", "lstm_model", 0, True, True),
            ("keno", "lstm_model", 0, True, True),    # DL models now generate Keno subsets too (see deepLearningMethod)
            ("pick3", "lstm_model", 0, True, True),
            ("vikinglotto", "lstm_model", 0, True, True),
            # The market games (README roadmap item 4): positional like pick3,
            # their history is written by MarketsDaily.py from the bars store
            # before this run - never fetched here.
            ("crypto", "lstm_model", 0, True, True),
            ("shares", "lstm_model", 0, True, True),
            # The week games (M5): one draw per week, cut from the base
            # market's bars right after it - a new draw once a week, so the
            # heavy rows cost a day's work once a week.
            ("cryptoweek", "lstm_model", 0, True, True),
            ("sharesweek", "lstm_model", 0, True, True),
            # The month games (roadmap item 11, 18 Nov 2026): one draw per calendar month, the paper trader's
            # third input; a new draw once a month.
            ("cryptomonth", "lstm_model", 0, True, True),
            ("sharesmonth", "lstm_model", 0, True, True),
        ]

        # the lottery games whose draws were asked for, and those whose fetch failed (see the run's status at the end)
        fetchAsked, fetchFailed = [], []
        # the games whose prediction raised: the run goes on with the others and ends with a failing status
        crashedGames = []
        for dataset_name, model_type, skip_last_columns, ai, boost in datasets:
            try:
                if dataset_name in games:
                    print(f"\n{dataset_name.capitalize()}")
                    modelPath = os.path.join(path, "data", "models", model_type)
                    dataPath = os.path.join(path, "data", "trainingData", dataset_name)

                    # The game's data before its prediction: a market game's history is refreshed from the bars, a
                    # lottery game's export is downloaded when its folder holds no year file with a header line, and
                    # its new draws are fetched. The block is src/DataFetcher.daily_fetch since 20 Dec 2026, where
                    # the chain's self-check runs it: it fills fetchAsked and fetchFailed, and False skips the game
                    # (a market game without history).
                    if not daily_fetch(dataFetcher, dataset_name, path, current_year, fetchAsked, fetchFailed,
                                       run=command.run, is_market_game=Helpers.is_market_game, market_refresh=market_refresh):
                        continue

                    # Predict with hyperopt params
                    predict(dataset_name, model_type, dataPath, modelPath, skipLastColumns=skip_last_columns, daysToRebuild=daysToRebuild, ai=(ai and aiEnabled), boost=(boost and boostEnabled), forceRebuild=rebuildHistory)
                else:
                    pass

            except Exception as e:
                print(f"Failed to predict {dataset_name.capitalize()}: {e}")
                crashedGames.append(dataset_name)

        
        print("Finished with predictions")

        # A run without data is a failed run (16 Nov 2026): when the fetch failed for every lottery game asked for,
        # the run still finishes what follows (the report, the push, the lock) and then ends with NO_DATA_EXIT, which
        # the scheduler answers by starting it again an hour later (jobs.js). With at least one game answered the
        # status stays 0: the failed games are a draw behind and catch up on the next run.
        # A game whose prediction raised fails the run too (16 Nov 2026): status 1, after the report and the push.
        exitStatus = run_status(no_data_status(fetchAsked, fetchFailed), crashedGames)
        if fetchFailed:
            print(f"DATA FETCH: failed for {len(fetchFailed)} of {len(fetchAsked)} game(s) ({', '.join(fetchFailed)})"
                  + (f" - NO DATA for this run: it ends with status {exitStatus}" if exitStatus == no_data_status(fetchAsked, fetchFailed) and exitStatus else ""))
        if crashedGames:
            print(f"GAME FAILED: the prediction raised for {', '.join(crashedGames)} - the run ends with status {exitStatus}")

        # Per-game/per-model performance summary over all scored history -
        # rendered by the web UI's History page (see server.js /database) and
        # committed alongside the prediction jsons below.
        # The forward record (src/Since.py): a declared date from which the
        # History page ranks the frozen design's own days. A malformed
        # since.json costs the since ranking, never the report.
        since = None
        try:
            since = load_since(path)
        except ValueError as e:
            print(f"SINCE WARNING: {e} - the History page keeps the all-history ranking only")
        try:
            helpers.generate_model_performance_report(os.path.join(path, "data", "database"), since=since)
        except Exception as e:
            print("Failed to generate model performance report: ", e)

        # The market games (README roadmap item 4): settle every stored day
        # against the real returns and export what the Crypto and Shares
        # pages draw (data/markets/). A failure costs the pages a day, never
        # the predictions.
        for market_game in [g for g in games if Helpers.is_market_game(g)]:
            try:
                market_settle(path, market_game)
            except Exception as e:
                print(f"{market_game}: settlement/export failed: {e}")

        # try:
        #     helpers.generatePredictionTextFile(os.path.join(path, "data", "database"))
        # except Exception as e:
        #     print("Failed to generate txt file:", e)

        try:
            for filename in os.listdir(os.getcwd()):
                if 'wget' in filename:
                    file_path = os.path.join(os.getcwd(), filename)
                    if os.path.isfile(file_path):
                        os.remove(file_path)
                        print(f"Deleted: {file_path}")
        except Exception as e:
            print("Failed to cleanup folder")

        try:
            if pushToGit:
                helpers.git_push()
        except Exception as e:
            print("Failed to push latest predictions:", e)
    finally:
        remove_lock()  # Ensure the lock is removed even if an error occurs
    if exitStatus:
        sys.exit(exitStatus)
    
    

    
