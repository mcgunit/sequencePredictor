import ctypes
import datetime
import hashlib
import importlib
import json
import math
import multiprocessing
import os, sys
import time
import numpy as np
import joblib
from concurrent.futures import ThreadPoolExecutor
from typing import List
from collections import defaultdict

# Dynamically adjust the import path for Helpers
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, os.pardir))
src_dir = os.path.join(parent_dir, 'src')

if current_dir not in sys.path:
    sys.path.append(current_dir)
if src_dir not in sys.path:
    sys.path.append(src_dir)

from Helpers import Helpers
from DeepLearningDecode import ranked_numbers

helpers = Helpers()

# How the per-position rows' ticket on a set game is read (2026-12-28): the numbers with the highest inclusion
# probability, most probable first (PerPositionBoostingPredictor._build_ticket). The tuner stamps it on its trials and
# on the gate's record, so a score of the ticket before it (each position's own most probable value, repeats refilled)
# is never set beside one of this ticket.
TICKET_READ = "inclusion"


def ticket_read(prefix, game):
    """TICKET_READ for a row whose ticket is read that way on `game`, None for one whose ticket did not change."""
    return None if str(prefix).endswith("Ml") or helpers.is_positional_game(str(game or "").lower()) else TICKET_READ


def data_fingerprint(dataPath):
    """
    What a data folder holds, as one short text (2027-01-02): the name, the length and the bytes of every *.csv in
    it, names in order - the files Helpers.load_data reads. None when the folder cannot be read.

    It is the part of a fit's key that says WHICH DRAWS the fit was made from. Until that day the boosting rows keyed
    a fit on the data path, skipRows, the columns and the hyperparameters, the foundation rows' forecasts on the path,
    the context and the three numbers, and the Keno sub-selection day table on the game's name: one process that saw
    a file grow, or a second history written to the same path, was served the first fit (reproduced: a pick3 file
    grown from 120 to 160 draws, the same instance played the 120-draw ticket, a fresh one another). Production runs
    one process per day and a rebuild moves skipRows per day, so neither was affected; a harness that walks several
    origins or histories in one process is.

    The bytes, not the row count and the newest draw date: two histories on one calendar (a planted one and its fair
    twin, src/PlantedControl) have the same count and the same dates. And the files, not the loaded array
    (src/Markov.py fingerprints that one, it has it in hand): a key is asked for before anything is loaded, a hit
    must not cost a load, and this read is 0.1-1 ms on the production folders against a parse of every date. With
    skipRows, the columns and years_back in the key beside it, the loaded slice follows from these bytes.
    src/BacktestPin.fingerprint hashes the same bytes up to a date, per line, and refuses a row whose date it cannot
    read, which the loader skips: not used here for that reason.
    """
    try:
        names = sorted(name for name in os.listdir(dataPath) if name.endswith(".csv"))
        digest = hashlib.blake2b(digest_size=16)
        for name in names:
            with open(os.path.join(dataPath, name), "rb") as handle:
                data = handle.read()
            label = name.encode("utf-8")
            digest.update(b"%d:" % len(label) + label + b"%d:" % len(data) + data)
        return digest.hexdigest()
    except (OSError, TypeError, ValueError):
        return None


# Maps a bestParams/Optuna key suffix to the setter that consumes it, and the
# default used when the key is absent. Shared by Predictor.py (reading tuned
# values out of bestParams_<game>.json) and HyperoptBoost.py (writing them in
# from trial suggestions), so the two can never drift apart on a key name.
#
# Full key = f"{prefix}{suffix}", e.g. prefix "xgBoost" -> "xgBoostEstimators".
# Note "Maxdepth" (not "MaxDepth"): that's the spelling already persisted in
# every bestParams_<game>.json, and renaming it would orphan tuned values.
BOOSTING_PARAM_SUFFIXES = [
    ("Estimators", "setEstimators", 200),
    ("LearningRate", "setLearningRate", 0.1),
    ("Maxdepth", "setMaxDepth", 3),
    ("PreviousDraws", "setPreviousDraws", 11),
    ("TopK", "setTopK", 16),
    ("ForceNested", "setForceNested", True),
    ("Subsample", "setSubsample", 1.0),
    ("ColsampleByTree", "setColsampleByTree", 1.0),
    ("MinChildWeight", "setMinChildWeight", 1.0),
    ("RegLambda", "setRegLambda", 1.0),
    ("SubsetMode", "setSubsetSelectionMode", "softmax"),
    ("SubsetTemperature", "setSubsetTemperature", 0.5),
    # CatBoost only (the other backends ignore it): number of feature-split
    # candidates per numeric feature, CatBoost's own default 254. Exposed as a
    # bestParams key (<prefix>BorderCount) for experimentation - measured on
    # this data it is NOT a speed lever: the multi-label features are 0/1
    # indicators (one split candidate whatever the setting: 1014 s vs 1016 s
    # for a 50-classifier fit, identical scores), and the per-position raw
    # values 1-50 gain only ~1.17x at 32. Tree depth is the real cost knob.
    ("BorderCount", "setBorderCount", 254),
]


def unread_suffixes(prefix, game):
    """
    The BOOSTING_PARAM_SUFFIXES the row under `prefix` does not read on `game` (2026-12-22): a value of one of
    them changes no ticket and no sub-selection there, so the tuner does not search it (HyperoptBoost
    .suggest_boosting_params builds its space per row and game from this) and a run no longer writes it as a tuned
    value. Until then all twelve knobs were searched for every row on every game: lotto's XGBoostMultiLabel had 8
    live knobs of 12, pick3's CatBoost 7, and the others were written back as tuned (catBoostMlTopK,
    xgBoostMlSubsetTemperature on lotto).

    - TopK: by no row on any game since 2026-12-28. It ranked the numbers that refilled a set game's colliding picks;
      the per-position rows read that ticket from the inclusion probabilities now (_build_ticket). It stays in
      BOOSTING_PARAM_SUFFIXES so that a run drops it from the files it writes and older records can still be read.
    - ForceNested, SubsetMode, SubsetTemperature: read in generate_best_subset, which runs for keno sub-selections.
    - MinChildWeight on CatBoost: passed as min_data_in_leaf, which the default symmetric trees ignore (two fits
      that differ only in it give identical probabilities).
    - BorderCount: CatBoost only (a run-level setting, never searched).
    The self-check proves each on small fits, so a model change that makes one of them live fails there first.
    """
    prefix, text = str(prefix), str(game or "").lower()
    unread = {"TopK"}
    if "keno" not in text:
        unread.update(("ForceNested", "SubsetMode", "SubsetTemperature"))
    if prefix.startswith("catBoost"):
        unread.add("MinChildWeight")
    else:
        unread.add("BorderCount")
    return unread


def apply_boosting_params(model, params, prefix):
    """
    Applies every tuned boosting parameter found under `prefix` to `model`,
    falling back to the shared default for any key the params dict doesn't
    have - so a bestParams_<game>.json written before a given knob existed
    doesn't raise, it just keeps that knob's default.
    """
    for suffix, setter, default in BOOSTING_PARAM_SUFFIXES:
        getattr(model, setter)(params.get(f"{prefix}{suffix}", default))
    return model


# What one running fit takes at its peak: keno's XGBoost memorise fit (6,264 rows x 340 features, 70
# classes, depth 8, 300 rounds; 24 Dec 2026), the largest of the seven lottery games.
PARALLEL_FIT_MB = 165

# training_check: the training draws it reads back, and what every slot (or number) has to give back of them
TRAINING_CHECK_DRAWS = 256
MEMORISED_FROM = 0.9


def parallel_fit_width(free_cores=2, fit_mb=PARALLEL_FIT_MB):
    """
    How many boosting fits may run side by side in this process now (25 Dec 2026), for setParallelFits: its
    cores less `free_cores`, and no more than half of the available memory holds. 1 in a worker of a process pool
    (a history rebuild, a tuner's backtest): the pool already uses the cores.
    """
    if multiprocessing.parent_process() is not None:
        return 1
    try:
        cores = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cores = os.cpu_count() or 1
    width = cores - int(free_cores)
    try:
        with open("/proc/meminfo") as handle:
            available_kb = next(int(line.split()[1]) for line in handle if line.startswith("MemAvailable:"))
        width = min(width, int(available_kb / 1024 / 2 // fit_mb))
    except (OSError, StopIteration, ValueError):
        width = min(width, 4)                # no reading: a width that fits in any case
    return max(1, width)


def _openmp_default_setters():
    """
    omp_set_num_threads of every OpenMP library loaded in this process (25 Dec 2026), for _one_openmp_thread_here.
    Looked up once, before the pool starts, from the process's own memory map. Not with threadpoolctl: its scan holds
    the loader's lock while it waits for Python's, and a pool thread that loads or fits at that moment holds Python's
    while it waits for the loader's: both trial runs of the memorise row made that way hung for good.
    """
    names = ("libgomp", "libomp", "libiomp")
    setters = []
    try:
        with open("/proc/self/maps") as handle:
            paths = {line.split(None, 5)[-1].strip() for line in handle if "/" in line}
        for path in sorted(paths):
            if os.path.basename(path).startswith(names):
                setters.append(ctypes.CDLL(path, mode=os.RTLD_NOLOAD).omp_set_num_threads)
    except (OSError, AttributeError):
        pass                                 # not limited: the models are the same, the idle teams stay
    return setters


def _one_openmp_thread_here(setters):
    """
    OpenMP's default of one thread, for the calling thread only (25 Dec 2026). With n_jobs=1 xgboost still opens a
    few parallel regions at OpenMP's own default, and every thread that calls it then starts a team of cpu_count
    threads. omp_set_num_threads sets that default per calling thread, so this runs in each thread of the pool (its
    initializer) and ends with it: the main thread and every other thread keep theirs.
    """
    for set_num_threads in setters:
        set_num_threads(1)


class BoostingPredictorBase:
    """
    Everything the gradient-boosting models share, so XGBoost / LightGBM /
    CatBoost are one implementation with a swappable backend rather than three
    near-identical files that drift apart.

    Subclasses supply only the library-specific parts:
        _make_classifier(num_classes)  -> an unfitted sklearn-API classifier
        _fit_classifier(model, X, y, sample_weight)
        library_name                   -> used in log messages

    Everything else - the same interface every statistical model in src/
    exposes - lives here:
        setDataPath / setSortedPrediction / clear
        run(generateSubsets, skipRows, skipLastColumns, specialColumnCount, years_back)
            -> (prediction, {subset_size: [numbers]})
        score_numbers(...) -> {number: score}

    Two formulations subclass this, and both are tracked as separate
    prediction rows so they can be compared directly:

    - PerPositionBoostingPredictor: one multiclass classifier per draw
      position. Models "which number lands in slot i", which genuinely fits a
      positional game (Pick3's 3 digits, Joker+'s 6 - the slot count is read
      from the data, never hardcoded) but imposes slot identity on games that
      have none (Keno's 20 numbers are unordered).
    - MultiLabelBoostingPredictor: one binary classifier per number in the
      game's range, answering "is this number in the next draw". Matches the
      structure of a non-positional game directly, and is far cheaper: Keno
      goes from 20 multiclass fits over 80 classes to 80 binary fits.
    """

    library_name = "boosting"

    def __init__(self):
        self.lengthOfDraw = 20
        self.dataPath = ""
        self.modelPath = ""
        self.n_previous_draws = 5
        self.n_estimators = 100
        self.max_depth = 5
        self.learning_rate = 0.1
        self.subsample = 1.0
        self.colsample_bytree = 1.0
        self.min_child_weight = 1.0
        self.reg_lambda = 1.0
        self.models = []
        self.labels = []
        self._fit_key = None
        self._fit_state = None
        self.top_k = 5
        self.force_nested = False
        self.subset_selection_mode = "softmax"
        self.subset_temperature = 0.5
        self.sorted_prediction = True  # Set False for positional games (Pick3, Joker+)
        self.save_models = False       # Opt-in: Backtester runs many days in parallel
        self.num_threads = 1           # 1 by default, see setNumThreads
        self.parallel_fits = 1         # 1 = one fit after the other, see setParallelFits
        self.border_count = 254        # CatBoost only, see BOOSTING_PARAM_SUFFIXES
        # Tuning-only speed knob (see setRefitEvery): 1 = refit for every
        # requested day (production behavior).
        self.refit_every = 1
        self.refit_anchored = False
        self._day_key = None
        self._day_state = None
        # Fit cache keyed by _fit_signature, a few entries deep: special-column
        # games fit the main range and the special range alternately for every
        # day (Helpers.run_model_with_special_column), and a single-slot cache
        # would refit BOTH on every day - which turned the refit cadence into a
        # slowdown (measured: cadence 7 took 2.7x longer than cadence 1 on
        # eurodreams CatBoost, 14 refits per 7-day block instead of 2).
        self._fit_cache = {}
        self._fit_cache_limit = 4

    # --- SETTERS ---
    def setDataPath(self, dataPath): self.dataPath = dataPath
    def setModelPath(self, modelPath): self.modelPath = modelPath
    def setPreviousDraws(self, nPreviousDraws): self.n_previous_draws = int(nPreviousDraws)
    def setEstimators(self, nEstimators): self.n_estimators = int(nEstimators)
    def setMaxDepth(self, maxDepth): self.max_depth = int(maxDepth)
    def setLearningRate(self, learningRate): self.learning_rate = float(learningRate)
    def setSubsample(self, subsample): self.subsample = float(subsample)
    def setColsampleByTree(self, colsample): self.colsample_bytree = float(colsample)
    def setMinChildWeight(self, minChildWeight): self.min_child_weight = float(minChildWeight)
    def setRegLambda(self, regLambda): self.reg_lambda = float(regLambda)
    def setTopK(self, topK): self.top_k = int(topK)
    def setForceNested(self, forceNested): self.force_nested = bool(forceNested)
    def setSubsetSelectionMode(self, mode): self.subset_selection_mode = mode
    def setSubsetTemperature(self, temperature): self.subset_temperature = float(temperature)
    def setSortedPrediction(self, use): self.sorted_prediction = bool(use)
    def setSaveModels(self, save): self.save_models = bool(save)
    def setNumThreads(self, numThreads): self.num_threads = max(1, int(numThreads))
    def setParallelFits(self, fits):
        """
        How many of the row's fits (one per position, or per number) run side by side, each in its own thread (25
        Dec 2026). Default 1: one after the other, in the calling thread. Asked for by the memorise rows of the
        daily run only (Predictor.py runBoostingMemoriseRow), where keno's XGBoost took 2,250 s. The fits are
        independent and each keeps num_threads library threads, so the models are the same to the byte (the
        self-check) - which is why this is not in _fit_signature. CatBoost: the same on one small history (28 Dec 2026).
        """
        self.parallel_fits = max(1, int(fits))

    def setBorderCount(self, borderCount): self.border_count = max(1, min(65535, int(borderCount)))
    def setRefitEvery(self, days, anchored=False):
        """
        Refit cadence for walk-forward evaluation: with k > 1 the days
        skipRows 1..k share ONE fit trained on the data before the oldest of
        them, k+1..2k the next, and so on (block-aligned - a fit never sees a
        row a per-day fit for that day would not have seen, so this is
        conservative, never leaky). Every day still builds its own prediction
        features from its own draws. Hyperopt uses this because refitting a
        boosted ensemble for each of the 31 evaluated days is the entire cost
        of a trial while lottery data does not drift over a month; production
        (Predictor.py) leaves it at 1.

        anchored (2026-12-28, the backtest record): the blocks are counted from the oldest draw of the history instead
        of from the newest one. A day with n draws before it is fitted on the first n - n % k of them, so its ticket
        depends on the draws before it alone. Counted from the newest draw, every new draw moves the blocks and a past
        month gets other tickets with the same settings (pick3 CatBoost's November 2026: -120 EUR on the data of
        23 Dec, +41 EUR on that of 26 Dec). The tuner keeps the plain count: its window ends on the newest draw anyway.
        """
        self.refit_every = max(1, int(days))
        self.refit_anchored = bool(anchored)

    def setLengtOfDraw(self, lengthOfDraw):
        self.lengthOfDraw = int(lengthOfDraw)

    def clear(self):
        """Same contract as the statistical models' clear(): drop all fitted state."""
        self.models = []
        self.labels = []
        self._fit_key = None
        self._fit_state = None

    # --- BACKEND HOOKS ---
    def _make_classifier(self, num_classes):
        raise NotImplementedError

    def _fit_classifier(self, model, X, y, sample_weight=None):
        model.fit(X, y, sample_weight=sample_weight)
        return model

    def _rounds_kept(self, model):
        """The boosting rounds in a fitted classifier (CatBoost's attribute; the other backends override this)."""
        return int(model.tree_count_)

    def _fit_all(self, fit_one, count):
        """
        fit_one(0 .. count - 1): the models in that order, whichever is ready first, setParallelFits of them at a
        time. The libraries train outside Python's lock, so threads are enough. A fit that raises is raised here
        either way: the first one in order; side by side, what has not started by then is dropped.
        """
        width = min(self.parallel_fits, count)
        if width <= 1:
            return [fit_one(index) for index in range(count)]
        with ThreadPoolExecutor(max_workers=width, initializer=_one_openmp_thread_here,
                                initargs=(_openmp_default_setters(),)) as pool:
            running = [pool.submit(fit_one, index) for index in range(count)]
            try:
                return [fit.result() for fit in running]
            except BaseException:
                pool.shutdown(wait=False, cancel_futures=True)
                raise

    # --- DID IT MEMORISE ---
    def training_check(self, sample=TRAINING_CHECK_DRAWS):
        """
        How much of its own training draws the fitted model gives back (25 Dec 2026), for the rows that call
        themselves Memorise: LightGBM's played keno, lotto and euromillions from diverged fits that knew 2-16% of
        theirs, and nothing said so. None before a fit, else
          accuracy  the share of the drawn numbers given back by the row's own read-out (_training_hits), over
                    `sample` training draws spread evenly over the history, main and special range together
          lowest    the same for the worst slot (per position) or the worst number (multi-label)
          rounds    the fewest boosting rounds a classifier kept, of the `asked` ones. Not the verdict: a fit that
                    knows its draws stops early too (vikinglotto: 62 of 300 at accuracy 1), and a diverged one can
                    keep all 300 (keno's first slot, at accuracy 0.12)
          ok        lowest is MEMORISED_FROM or more
        A row whose features repeat with different outcomes (a window of 1 draw on pick3) cannot reach it, and says
        so rightly. Reads the fits in the cache, so it belongs right after run(); it costs predictions, no fit.
        """
        if not self._fit_cache:
            return None
        served = self._fit_snapshot()
        hits, tries, rounds = [], [], []
        try:
            for draws, window, snapshot in list(self._fit_cache.values()):
                self._restore_fit_snapshot(snapshot)
                rounds += [self._rounds_kept(model) for model in self.models if not isinstance(model, float)]
                days = np.linspace(window, len(draws) - 1, min(len(draws) - window, int(sample))).astype(int)
                part_hits, part_tries = self._training_hits(draws, window, [int(day) for day in days])
                hits += part_hits
                tries += part_tries
        finally:
            self._restore_fit_snapshot(served)
        shares = [h / t for h, t in zip(hits, tries) if t]
        if not shares or not rounds:
            return None
        lowest = float(min(shares))
        return {"accuracy": round(float(sum(hits)) / float(sum(tries)), 3), "lowest": round(lowest, 3),
                "rounds": int(min(rounds)), "asked": int(self.n_estimators), "ok": lowest >= MEMORISED_FROM}

    # --- LABEL ENCODING ---
    def _build_labels(self, draws, unique_labels=None):
        """
        Class list for the fit: the game's own label set (Helpers.load_data's
        unique_labels, which covers the whole data folder) unioned with
        whatever appears in this training slice, so a value present in the
        slice can never fall outside the class space. Derived from data rather
        than a hardcoded range, so Pick3's 0-9 and a special column's own small
        range work without special-casing.
        """
        values = set(int(n) for draw in draws for n in draw)
        if unique_labels is not None:
            values |= set(int(label) for label in unique_labels)
        self.labels = sorted(values)

    def _encode(self, value):
        return self.labels.index(int(value))

    def _decode(self, index):
        return int(self.labels[int(index)])

    # --- DATA ---
    def load_numbers(self, skipRows=0, skipLastColumns=0, years_back=None, specialColumnCount=0):
        _, _, _, _, _, numbers, _, unique_labels = helpers.load_data(
            self.dataPath,
            skipRows=skipRows,
            skipLastColumns=skipLastColumns,
            years_back=years_back,
            specialColumnCount=specialColumnCount
        )
        if specialColumnCount == 0:
            # the game's own main range (Helpers.MAIN_NUMBER_RANGES; 13 Oct 2026 for eurodreams, whose labels were 1-50
            # then - ten classes that are never drawn, and a fallback ticket full of 41-50). Since 2026-12-22
            # get_unique_labels reads the same table, so this answers what load_data gave
            unique_labels = helpers.main_number_labels(self.dataPath, unique_labels)
        return numbers, unique_labels

    def _effective_window(self, draws):
        """
        n_previous_draws can be tuned well above what a short history (or a
        deep skipRows during a backtest) actually supports - clamp instead of
        raising, so a model with less history still predicts.
        """
        return max(1, min(self.n_previous_draws, len(draws) - 1))

    # --- FIT CACHE ---
    _UNREAD = object()      # "no fingerprint handed in": None is an answer of its own (a folder that cannot be read)

    def _fit_signature(self, skipRows, skipLastColumns, specialColumnCount, years_back, data=_UNREAD):
        """
        Everything that changes what a fit produces: the data slice plus every
        training hyperparameter. Excludes top_k / sorted_prediction / the
        subset knobs, which only affect how an existing fit is read out. Any
        setter call that matters invalidates the cache by changing this key -
        nothing to remember to invalidate by hand.

        The last element is the data folder's content (data_fingerprint,
        2027-01-02): the path and skipRows name a slice, not the draws in it,
        and an instance that outlived a change of the file served the old fit.
        `data` is that fingerprint when the caller has just read it
        (_ensure_fitted reads it once per request); read here otherwise. It is
        the last element so that the places of the others stay (skipRows is
        the third, the self-check reads it there).
        """
        return (
            type(self).__name__, self.dataPath, skipRows, skipLastColumns, specialColumnCount, years_back,
            self.n_previous_draws, self.n_estimators, self.max_depth, self.learning_rate,
            self.subsample, self.colsample_bytree, self.min_child_weight, self.reg_lambda, self.border_count,
            self.num_threads,
            data_fingerprint(self.dataPath) if data is self._UNREAD else data,
        )

    # Every attribute fit() derives from its data. Snapshot/restore as a unit:
    # restoring only models+labels once left lengthOfDraw at the special
    # range's 1 after a main-range re-activation, which cut the collision
    # refill short and produced 5-number lotto/eurodreams tickets.
    _FIT_STATE_ATTRS = ("models", "labels", "lengthOfDraw")

    def _fit_snapshot(self):
        return {name: getattr(self, name) for name in self._FIT_STATE_ATTRS if hasattr(self, name)}

    def _restore_fit_snapshot(self, snapshot):
        for name, value in snapshot.items():
            setattr(self, name, value)

    def _day_draws(self, skipRows, skipLastColumns, specialColumnCount, years_back, data=_UNREAD):
        """
        The draws before one day. Cached per day because run()/score_numbers()/score_positions() are called back to
        back for the same day. Keyed on the data folder's content too (2027-01-02, see _fit_signature).
        """
        dayKey = (self.dataPath, skipRows, skipLastColumns, specialColumnCount, years_back,
                  data_fingerprint(self.dataPath) if data is self._UNREAD else data)
        if self._day_key != dayKey or self._day_state is None:
            dayNumbers, _ = self.load_numbers(
                skipRows=skipRows, skipLastColumns=skipLastColumns,
                years_back=years_back, specialColumnCount=specialColumnCount)
            self._day_key = dayKey
            self._day_state = [[int(n) for n in draw] for draw in dayNumbers]
        return self._day_state

    def _ensure_fitted(self, skipRows, skipLastColumns, specialColumnCount, years_back):
        """
        Loads + fits, or returns the previous (draws, window) if this exact
        request was just served. Backtester with collect_scores=True calls
        run() and score_numbers() back to back per day with identical
        parameters (and twice more for a special-column game's second range).
        Unlike the statistical models - whose fit is a cheap frequency count -
        refitting a boosted ensemble is the model's entire cost.
        """
        # What the data folder holds right now, read once for this request (2027-01-02): part of the fit's key and of
        # the day's, so a file that grew, or another history under the same path, is fitted again. While the folder
        # stays as it is - one day's run, a rebuild day after day - it is one constant and every key hits where it did.
        data = data_fingerprint(self.dataPath)

        # Block-aligned fit slice (see setRefitEvery): skipRows 1..k -> k,
        # k+1..2k -> 2k, ... ; skipRows 0 (today) and k == 1 are unchanged.
        k = self.refit_every
        if k > 1 and self.refit_anchored:
            # counted from the oldest draw: the draws before this day alone say where its block starts
            before = len(self._day_draws(skipRows, skipLastColumns, specialColumnCount, years_back, data))
            fitSkip = skipRows + (before % k if before >= 2 * k else 0)
        else:
            fitSkip = skipRows if (k <= 1 or skipRows <= 0) else ((skipRows + k - 1) // k) * k

        key = self._fit_signature(fitSkip, skipLastColumns, specialColumnCount, years_back, data)
        cached = self._fit_cache.get(key)
        if cached is None:
            numbers, unique_labels = self.load_numbers(
                skipRows=fitSkip, skipLastColumns=skipLastColumns,
                years_back=years_back, specialColumnCount=specialColumnCount)

            if len(numbers) == 0:
                return None

            draws = [[int(n) for n in draw] for draw in numbers]
            window = self.fit(draws, unique_labels=unique_labels)
            # Everything a fit produces: the classifiers AND the label table
            # _decode/_encode read (the main range's 1-40 vs the special
            # range's 1-5 differ - restoring only the models decodes with the
            # wrong table).
            cached = (draws, window, self._fit_snapshot())
            # fits of what this folder held before are of no use once it holds something else (2027-01-02): dropped,
            # so that training_check, which reads every fit in the cache, reads fits of the present data only
            for held in [held for held in self._fit_cache
                         if isinstance(held, tuple) and len(held) == len(key) and held[1] == key[1] and held[-1] != key[-1]]:
                del self._fit_cache[held]
            if len(self._fit_cache) >= self._fit_cache_limit:
                self._fit_cache.pop(next(iter(self._fit_cache)))
            self._fit_cache[key] = cached
        else:
            # Re-activate everything this fit produced (the other range's fit
            # may have replaced it since).
            self._restore_fit_snapshot(cached[2])

        self._fit_key = key
        self._fit_state = (cached[0], cached[1])

        if fitSkip == skipRows:
            return self._fit_state

        # The fit came from an older block: the prediction features must still
        # come from THIS day's draws (the window ends the draw before the day).
        dayDraws = self._day_draws(skipRows, skipLastColumns, specialColumnCount, years_back, data)
        if len(dayDraws) == 0:
            return None
        return dayDraws, self._fit_state[1]

    # --- SUBSETS ---
    def generate_best_subset(self, number_scores, ticket_numbers, nSubset):
        """
        The shared subset generator every ensemble row uses
        (Helpers.generate_subset_from_scores). force_nested maps to
        mode="top": a deterministic top-N slice is inherently nested (the
        5-subset is contained in the 6-subset, and so on), which is what that
        flag asked for.
        """
        mode = "top" if self.force_nested else self.subset_selection_mode
        return helpers.generate_subset_from_scores(
            number_scores, ticket_numbers, nSubset,
            mode=mode, temperature=self.subset_temperature)

    # --- PERSISTENCE ---
    def _model_folder(self, specialColumnCount=0):
        """
        Main and special-column models are two different fits over two
        different number ranges (see Helpers.run_model_with_special_column),
        so they must not overwrite each other on disk.
        """
        return os.path.join(self.modelPath, "special" if specialColumnCount > 0 else "main")

    def save(self, folder_path: str):
        os.makedirs(folder_path, exist_ok=True)
        for i, model in enumerate(self.models):
            joblib.dump(model, os.path.join(folder_path, f"model_{i}.joblib"))
        joblib.dump(self.labels, os.path.join(folder_path, "labels.joblib"))

    def load(self, folder_path: str):
        self.labels = joblib.load(os.path.join(folder_path, "labels.joblib"))
        self.models = []
        i = 0
        while True:
            model_path = os.path.join(folder_path, f"model_{i}.joblib")
            if not os.path.exists(model_path):
                break
            self.models.append(joblib.load(model_path))
            i += 1
        if not self.models:
            raise FileNotFoundError(f"No model files found in: {folder_path}")

    # --- PUBLIC INTERFACE (matches every statistical model in src/) ---
    def run(self, generateSubsets=None, skipRows=0, skipLastColumns=0, specialColumnCount=0, years_back=None):
        if generateSubsets is None:
            generateSubsets = []

        fitted = self._ensure_fitted(skipRows, skipLastColumns, specialColumnCount, years_back)
        if fitted is None:
            return [], {}

        draws, window = fitted

        if self.save_models and self.modelPath:
            try:
                self.save(self._model_folder(specialColumnCount))
            except Exception as e:
                print(f"Failed to save {self.library_name} models: ", e)

        prediction, number_scores = self._predict(draws, window)

        subsets = {}
        for subset_size in generateSubsets:
            subsets[subset_size] = self.generate_best_subset(number_scores, prediction, subset_size)

        return prediction, subsets

    def score_numbers(self, skipRows=0, skipLastColumns=0, specialColumnCount=0, years_back=None):
        """
        Per-number score for stacking (Phase 1) / Backtester.collect_scores,
        covering the whole number range so the meta-learner sees every
        candidate.
        """
        fitted = self._ensure_fitted(skipRows, skipLastColumns, specialColumnCount, years_back)
        if fitted is None:
            return {}

        draws, window = fitted
        return self._score(draws, window)

    # --- FORMULATION HOOKS ---
    def _training_hits(self, draws, window, days):
        """(hits, tries) per slot or per number: what the model gives back of the training draws at `days`."""
        raise NotImplementedError

    def fit(self, draws, unique_labels=None):
        raise NotImplementedError

    def _predict(self, draws, window):
        """Returns (ticket, {number: score})."""
        raise NotImplementedError

    def _score(self, draws, window):
        """Returns {number: score} over the full range."""
        raise NotImplementedError


class PerPositionBoostingPredictor(BoostingPredictorBase):
    """
    One multiclass classifier per draw position, over a flattened window of the
    n_previous_draws preceding draws (raw values). The original formulation -
    the only one that can represent a positional game (Pick3, Joker+), where
    slot identity is real and digits may repeat. The number of positions is
    len(draws[0]) of the loaded slice (setLengtOfDraw in fit), so a 6-digit
    game and a 1-column special-only fit (Joker+'s zodiac codes) work without
    special-casing.
    """

    def _prepare_data(self, draws: List[List[int]], window: int):
        X, Y = [], [[] for _ in range(self.lengthOfDraw)]
        for i in range(window, len(draws)):
            X.append(np.asarray(draws[i - window:i], dtype=float).flatten())
            for pos in range(self.lengthOfDraw):
                Y[pos].append(self._encode(draws[i][pos]))
        return np.array(X), [np.array(y) for y in Y]

    def fit(self, draws, unique_labels=None):
        draws = [[int(n) for n in draw] for draw in draws]

        if len(draws) < 2:
            raise ValueError(f"Need at least 2 draws to train {self.library_name}.")

        self.setLengtOfDraw(len(draws[0]))
        self._build_labels(draws, unique_labels)

        window = self._effective_window(draws)
        X, Ys = self._prepare_data(draws, window)
        num_classes = len(self.labels)

        def fit_position(pos):
            y_pos = Ys[pos]
            X_pos = X
            weights = np.ones(len(y_pos), dtype=float)

            # Multiclass boosting requires every class 0..num_classes-1 to be
            # present. Pad missing ones with a copy of the first row at a
            # near-zero sample weight, so the class exists without
            # meaningfully polluting the fit.
            missing_labels = sorted(set(range(num_classes)) - set(y_pos.tolist()))
            if missing_labels:
                X_pos = np.vstack([X_pos] + [X[0]] * len(missing_labels))
                y_pos = np.append(y_pos, missing_labels)
                weights = np.append(weights, np.full(len(missing_labels), 1e-6))

            model = self._make_classifier(num_classes)
            self._fit_classifier(model, X_pos, y_pos, sample_weight=weights)
            return model

        self.models = []
        self.models = self._fit_all(fit_position, self.lengthOfDraw)

        return window

    def _training_hits(self, draws, window, days):
        """
        Per slot: on how many of the training draws at `days` the row's ticket holds the number drawn there. A
        positional game: the slot's own pick. A set game (2026-12-28, with the ticket): anywhere in the ticket, since
        the row plays the numbers and not the slots; the slot only says which of a sorted draw's numbers is lost.
        """
        hits = [0] * len(self.models)
        for (ticket, _), day in zip(self._read_days(draws, window, days), days):
            held = set(ticket)
            for pos in range(len(hits)):
                hits[pos] += int((int(draws[day][pos]) in held) if self.sorted_prediction else ticket[pos] == int(draws[day][pos]))
        return hits, [len(days)] * len(hits)

    def _read_days(self, draws, window, days):
        """The row's own read-out (ticket, number scores) for the days at `days`, one prediction pass per position."""
        X = np.array([np.asarray(draws[day - window:day], dtype=float).flatten() for day in days])
        by_position = np.array([np.asarray(model.predict_proba(X)) for model in self.models])
        return [self._read(by_position[:, row]) for row in range(len(days))]

    def _position_probabilities(self, draws, window):
        """Per-position class-probability matrix, shape (lengthOfDraw, num_classes)."""
        features = np.asarray(draws[-window:], dtype=float).flatten().reshape(1, -1)
        return np.array([model.predict_proba(features)[0] for model in self.models])

    def _average_confidence(self, position_probabilities):
        """{number: average probability} across the draw positions: score_numbers(), the whole range for the meta-learner."""
        totals = defaultdict(lambda: {"total": 0.0, "count": 0})

        for probs in position_probabilities:
            for index in range(len(probs)):
                number = self._decode(index)
                totals[number]["total"] += float(probs[index])
                totals[number]["count"] += 1

        return {number: value["total"] / value["count"] for number, value in totals.items()}

    def _build_ticket(self, position_probabilities, inclusion):
        """
        Positional games (sorted_prediction=False) keep the per-position argmax
        in drawn order, duplicates included - a valid result there.

        A set game (2026-12-28): the lengthOfDraw numbers with the highest
        inclusion probability, most probable first - the read-out of the
        deep-learning rows (src/DeepLearningDecode.decode_ticket, whose ranking
        this is) and of the score every other reader of the row already used
        (the keno sub-selections, lotto's extra numbers, the votes). Until then
        it was each sorted position's own most probable value with collisions
        refilled: a number spread over several positions was never played, and a
        row that had learned a rule lost a good part of it at the ticket (one lag
        rule, 28 Dec 2026, share of what knowing the rule gives: keno LightGBM
        0.28 against 0.50 now, lotto's 0.39 against 0.55, its CatBoost 0.17
        against 0.28).

        A special-only fit (stars, dream number, viking) is ranked the same way
        within its own range: one special is that position's most probable
        value, two stars are two different ones.
        """
        if not self.sorted_prediction:
            return [self._decode(int(np.argmax(probs))) for probs in position_probabilities]
        return ranked_numbers(inclusion)[:self.lengthOfDraw]

    def _inclusion_probabilities(self, position_probabilities):
        """
        {number: probability summed over the draw positions} - the chance the
        row gives a number of being drawn at all (the positions of a sorted
        draw are disjoint events for one number). Every position's classifier
        covers the whole class range, so this is _average_confidence times the
        position count: the same ranking, on the 0-1 scale
        the subset temperature was tuned against (the averaged score is one
        twentieth of it on keno, which would make the tuned softmax read-out
        a near-uniform sample at every temperature in its 0.05-2.0 range).
        """
        totals = defaultdict(float)
        for probs in position_probabilities:
            for index, probability in enumerate(probs):
                totals[self._decode(index)] += float(probability)
        return dict(totals)

    def _read(self, position_probabilities):
        """
        (ticket, number_scores) from one day's probabilities. The scores -
        what run() slices the keno sub-selections from - are the inclusion
        probabilities (_inclusion_probabilities), and since 2026-12-28 a set
        game's ticket is the head of the same list (_build_ticket). Until 8 Oct
        2026 the sub-selections came from an average over each position's top_k
        numbers, which measures how peaked the positions are: the first and
        last of a sorted draw always are, and most days were led by 1, 70 and
        their neighbours. See Helpers.score_numbers_from_prediction.
        """
        inclusion = self._inclusion_probabilities(position_probabilities)
        return self._build_ticket(position_probabilities, inclusion), inclusion

    def _predict(self, draws, window):
        return self._read(self._position_probabilities(draws, window))

    def _score(self, draws, window):
        return self._average_confidence(self._position_probabilities(draws, window))

    def score_positions(self, skipRows=0, skipLastColumns=0, specialColumnCount=0, years_back=None):
        """
        Per-position class probabilities for the positional (Pick3/Joker+)
        meta-learner: one {number: probability} dict per draw position, in
        drawn order - the very matrix _predict's argmax ticket is read from,
        before _average_confidence pools it and throws the slot identity away.
        Lives on this formulation only, not the shared base: a multi-label
        model answers "is this number drawn at all", so it has no per-slot
        distribution to hand out. Goes through the shared fit cache, so
        calling it right after run()/score_numbers() on the same day costs
        one predict_proba per position, not a refit. Empty history returns []
        - same convention as score_numbers' {}.
        """
        fitted = self._ensure_fitted(skipRows, skipLastColumns, specialColumnCount, years_back)
        if fitted is None:
            return []

        draws, window = fitted
        return [
            {self._decode(index): float(probability) for index, probability in enumerate(row)}
            for row in self._position_probabilities(draws, window)
        ]

    def predict(self, draws: List[List[int]]) -> List[int]:
        """Ticket only, from an already-fitted model."""
        return self._predict(draws, self._effective_window(draws))[0]


class MultiLabelBoostingPredictor(BoostingPredictorBase):
    """
    One binary classifier per number in the game's range: "is this number in
    the next draw?". No slot identity is imposed, which matches how a
    non-positional game (Keno, Lotto, Euromillions, ...) actually works - see
    the README's "within-draw structure versus temporal predictability" note.

    Features are the multi-hot encoding of each draw in the window (one
    indicator per number per past draw) rather than the per-position model's
    raw sorted values. Raw sorted values encode "the 3rd smallest number was
    17", which is order-statistic structure, not membership; multi-hot encodes
    "17 was drawn 2 draws ago", which is what a membership question needs.

    Not meaningful for the positional games (Pick3, Joker+): digit order is
    part of the result and digits repeat, neither of which a set-membership
    model can represent. Callers should skip it there (Predictor.py's
    boostingMethod does, via Helpers.is_positional_game), the same way they
    skip WeightedEnsemble/MetaLearner.

    Cost note: this is much cheaper than the per-position formulation. Keno
    goes from 20 multiclass fits over 80 classes (which boost one tree group
    per class per round internally) to 80 plain binary fits.
    """

    def _multi_hot(self, draws_window):
        """One multi-hot vector per draw in the window, concatenated."""
        index_of = {label: i for i, label in enumerate(self.labels)}
        features = np.zeros(len(draws_window) * len(self.labels), dtype=float)
        for offset, draw in enumerate(draws_window):
            base = offset * len(self.labels)
            for number in draw:
                index = index_of.get(int(number))
                if index is not None:
                    features[base + index] = 1.0
        return features

    def _prepare_data(self, draws, window):
        X, Y = [], []
        for i in range(window, len(draws)):
            X.append(self._multi_hot(draws[i - window:i]))
            drawn = set(int(n) for n in draws[i])
            Y.append([1 if label in drawn else 0 for label in self.labels])
        return np.array(X), np.array(Y, dtype=int)

    def fit(self, draws, unique_labels=None):
        draws = [[int(n) for n in draw] for draw in draws]

        if len(draws) < 2:
            raise ValueError(f"Need at least 2 draws to train {self.library_name}.")

        self.setLengtOfDraw(len(draws[0]))
        self._build_labels(draws, unique_labels)

        window = self._effective_window(draws)
        X, Y = self._prepare_data(draws, window)

        def fit_number(index):
            y = Y[:, index]

            # A number that never appeared (or always appeared) in this slice
            # gives a single-class column, which no classifier can fit. Store
            # the constant rate instead of a model - _predict handles both.
            if len(set(y.tolist())) < 2:
                return float(y.mean())

            model = self._make_classifier(2)
            self._fit_classifier(model, X, y)
            return model

        self.models = []
        self.models = self._fit_all(fit_number, len(self.labels))

        return window

    def _training_hits(self, draws, window, days):
        """
        Per number: of the training draws at `days` that hold it, how many have it in the ticket of the most
        probable numbers. Not the classifiers' own yes/no accuracy: a constant answers "no" and is right 6 times in 7.
        """
        hits, tries = [0] * len(self.labels), [0] * len(self.labels)
        for (ticket, _), day in zip(self._read_days(draws, window, days), days):
            held = set(ticket)
            for number in draws[day]:
                index = self._encode(number)
                tries[index] += 1
                hits[index] += int(int(number) in held)
        return hits, tries

    def _read_days(self, draws, window, days):
        """The row's own read-out (ticket, number scores) for the days at `days`, one prediction pass per number."""
        X = np.array([self._multi_hot(draws[day - window:day]) for day in days])
        probabilities = np.zeros((len(days), len(self.labels)))
        for index, model in enumerate(self.models):
            if isinstance(model, float):
                probabilities[:, index] = model
                continue
            classes = list(getattr(model, "classes_", [0, 1]))
            if 1 in classes:
                probabilities[:, index] = np.asarray(model.predict_proba(X))[:, classes.index(1)]
        return [self._read({self._decode(index): float(p) for index, p in enumerate(row)}) for row in probabilities]

    def _number_probabilities(self, draws, window):
        features = self._multi_hot(draws[-window:]).reshape(1, -1)

        scores = {}
        for index, model in enumerate(self.models):
            number = self._decode(index)
            if isinstance(model, float):
                scores[number] = model
                continue
            probabilities = model.predict_proba(features)[0]
            # Column order follows model.classes_, so this stays correct even
            # if a backend orders them differently.
            classes = list(getattr(model, "classes_", [0, 1]))
            scores[number] = float(probabilities[classes.index(1)]) if 1 in classes else 0.0

        return scores

    def _predict(self, draws, window):
        return self._read(self._number_probabilities(draws, window))

    def _read(self, number_scores):
        ranked = sorted(number_scores, key=number_scores.get, reverse=True)
        ticket = ranked[:self.lengthOfDraw]
        return (sorted(ticket) if self.sorted_prediction else ticket), number_scores

    def _score(self, draws, window):
        return self._number_probabilities(draws, window)


# --- the planted control of the boosting rows (2026-12-28) ----------------------------------------------------------
# Whether a row, at the settings it is served with, can see a dependency at all - what src/PlantedControl.py does for
# the deep-learning rows, in the same record format, so the pages can show it beside the row. A row that cannot see a
# strong planted rule scores on the real draws like any other, and its silence says nothing about them: eurodreams'
# CatBoost was served 80 trees at rate 0.014 and depth 1, keno's LightGBM 20 at 0.0125 and depth 1, and the weekend
# gate kept both, because on fair draws a near-constant row costs nothing.
#
# The histories have the game's own shape and length (CONTROL_SHAPES; the main numbers only, no star, dream number,
# viking or sign). Per seed: one fit on that history with the row's own fit(), then the row's own ticket on the
# CONTROL_TEST draws after it, without a refit. The plants:
#   lag1   each number of a draw comes back one higher in the next with probability rho (PlantedControl.planted_history):
#          the ladder 0.5, 0.2, 0.1, down to the first that fails
#   tilt   as many numbers as are drawn are CONTROL_TILT times as likely as the others in every draw (on a positional
#          game one digit per position): no order, only frequencies
#   null   fair draws: no reading may come from them
# edge: the row's hits above chance as a share of what a player who knows the rule gets above chance (1 = all of it, 0 =
# a random ticket), with its standard error over the draws of all seeds. On fair draws nobody has a gain, so there the
# scale is the strongest lag-1 plant's. A cell is passed when the hits over all its seeds are CONTROL_Z standard errors
# above chance and the edge is CONTROL_EDGE or more: over so many draws a trace of the rule is already significant, and
# a row that keeps a twentieth of a rule this strong is of no use as a detector. Fair draws raise an alarm at CONTROL_Z,
# whatever the edge (one control in 740 by chance). `learns` counts the seeds that pass on their own - the count the
# deep-learning rows' record has - and decides nothing here: 300 draws of one seed are few for the tilt.
CONTROL_SHAPES = {     # the main numbers' draws a game's row is fitted on (28 Dec 2026, src/Helpers.load_data)
    "lotto": {"kind": "set", "positions": 6, "classes": 45, "first": 1, "draws": 1591},
    "euromillions": {"kind": "set", "positions": 5, "classes": 50, "first": 1, "draws": 2010},
    "eurodreams": {"kind": "set", "positions": 6, "classes": 40, "first": 1, "draws": 328},
    "vikinglotto": {"kind": "set", "positions": 6, "classes": 48, "first": 1, "draws": 318},
    "keno": {"kind": "set", "positions": 20, "classes": 70, "first": 1, "draws": 6285},
    "pick3": {"kind": "positional", "positions": 3, "classes": 10, "first": 0, "draws": 7964},
    "jokerplus": {"kind": "positional", "positions": 6, "classes": 10, "first": 0, "draws": 5168},
}
CONTROL_VERSION = 1
CONTROL_STRENGTHS = (0.5, 0.2, 0.1)
CONTROL_SEEDS = (1, 2, 3)
CONTROL_TEST = 300
CONTROL_TILT = 2.0
CONTROL_Z = 3.0
CONTROL_EDGE = 0.10
CONTROL_MODES = ("strongest", "ladder", "full")
CONTROL_BLIND = "blind at these settings"
# The version of what a row does with its settings, kept among a control's settings (PlantedControl.ROW_CODE): the
# per-position rows' ticket changed on 2026-12-28, and a control made before such a change is not current.
CONTROL_CODE = {prefix: "2026-12-28" for prefix in ("xgBoost", "lightGbm", "catBoost")}
CONTROL_CODE_KEY = "codeVersion"
# display name -> (module, class, bestParams prefix)
CONTROL_ROWS = {
    "XGBoost Model": ("XGBoost", "XGBoostPredictor", "xgBoost"),
    "XGBoostMultiLabel Model": ("XGBoost", "XGBoostMultiLabelPredictor", "xgBoostMl"),
    "LightGBM Model": ("LightGBM", "LightGBMPredictor", "lightGbm"),
    "LightGBMMultiLabel Model": ("LightGBM", "LightGBMMultiLabelPredictor", "lightGbmMl"),
    "CatBoost Model": ("CatBoost", "CatBoostPredictor", "catBoost"),
    "CatBoostMultiLabel Model": ("CatBoost", "CatBoostMultiLabelPredictor", "catBoostMl"),
}
# the settings a fit is made with (the sub-selection knobs change no ticket and are not part of a control)
CONTROL_SUFFIXES = ("Estimators", "LearningRate", "Maxdepth", "PreviousDraws", "Subsample", "ColsampleByTree",
                    "MinChildWeight", "RegLambda")


def _planted_control():
    """src/PlantedControl.py (standard library only at import), whichever way this module was loaded."""
    try:
        from src import PlantedControl
    except ImportError:  # run from src/
        import PlantedControl
    return PlantedControl


def control_row(row):
    """(display name, module, class, prefix) of a boosting row named by its display name or its prefix."""
    for name, (module, cls, prefix) in CONTROL_ROWS.items():
        if row in (name, prefix):
            return name, module, cls, prefix
    raise ValueError(f"{row} is not a boosting row")


def control_settings(game, row, served=None):
    """
    ({bestParams key: value} a control of the row is made at, the keys taken from the code default): the settings its
    fit reads on `game`, from the served parameters (bestParams with the manual overrides in place).
    """
    prefix = control_row(row)[3]
    served = served if isinstance(served, dict) else {}
    unread = unread_suffixes(prefix, game)
    defaults = {suffix: default for suffix, _, default in BOOSTING_PARAM_SUFFIXES}
    keys = {f"{prefix}{suffix}": defaults[suffix] for suffix in CONTROL_SUFFIXES if suffix not in unread}
    return {key: served.get(key, default) for key, default in keys.items()}, sorted(key for key in keys if key not in served)


def _control_stamp(prefix, settings):
    """The settings as a record keeps them: with the version of what the row does with them, for a row that has one."""
    return {**settings, **({CONTROL_CODE_KEY: CONTROL_CODE[prefix]} if prefix in CONTROL_CODE else {})}


def boosting_control_current(record, game, served):
    """Whether a control record still describes what is served on `game`: its settings are the served ones (the code
    default for a key the file does not hold) and it was made with today's code of the row."""
    try:
        prefix = control_row((record or {}).get("model"))[3]
    except (AttributeError, ValueError):
        return False
    kept, now = record.get("settings"), _control_stamp(prefix, control_settings(game, prefix, served)[0])
    if record.get("shape") != game or not isinstance(kept, dict) or set(kept) != set(now):
        return False
    return all(kept[key] == value or (isinstance(value, (int, float)) and isinstance(kept[key], (int, float))
                                      and abs(float(kept[key]) - float(value)) <= 1e-12 * max(1.0, abs(float(value))))
               for key, value in now.items())


def _tilted_history(shape, seed, draws, tilt=CONTROL_TILT):
    """(draws oldest first, the numbers favoured - per position on a positional shape): the plant 'tilt'."""
    rng = np.random.default_rng([int(seed), 71, shape["positions"], shape["classes"]])
    positions, classes = shape["positions"], shape["classes"]
    if shape["kind"] == "positional":
        favoured = rng.integers(0, classes, size=positions)
        weights = np.ones((positions, classes))
        weights[np.arange(positions), favoured] = tilt
        out = np.stack([rng.choice(classes, size=draws, p=w / w.sum()) for w in weights], axis=1)
    else:
        favoured = rng.permutation(classes)[:positions]
        weights = np.ones(classes)
        weights[favoured] = tilt
        out = np.sort(np.argsort(-(rng.gumbel(size=(draws, classes)) + np.log(weights)), axis=1)[:, :positions], axis=1)
    return out + shape["first"], [int(v) + shape["first"] for v in favoured]


def _follow_share(shape, rho):
    """How often a planted number comes at strength rho (1 / classes, or positions / classes on a set, without one)."""
    k, n = shape["positions"], shape["classes"]
    if shape["kind"] == "positional":
        return rho + (1.0 - rho) / n
    others = sum(math.comb(k - 1, c) * rho ** c * (1.0 - rho) ** (k - 1 - c) * (k - c) / (n - c) for c in range(k))
    return rho + (1.0 - rho) * others


def _control_seed(module, cls, prefix, settings, shape, plant, rho, seed, test):
    """One history: (the row's hits, the hits of a player who knows the rule or None) on each of the `test` draws after it."""
    draws = shape["draws"] + test
    favoured = None
    if plant == "tilt":
        history, favoured = _tilted_history(shape, seed, draws)
    else:
        history = _planted_control().planted_history(shape, plant, rho, seed, draws)
    history = [[int(v) for v in draw] for draw in history]
    try:
        backend = importlib.import_module(module)
    except ImportError:
        backend = importlib.import_module(f"src.{module}")
    model = getattr(backend, cls)()
    apply_boosting_params(model, settings, prefix)
    positional = shape["kind"] == "positional"
    model.setSortedPrediction(not positional)
    model.setSaveModels(False)
    # side by side, one library thread each: the same models as one after the other, CatBoost's too (28 Dec 2026)
    threads = str(os.environ.get("OMP_NUM_THREADS") or "")
    model.setParallelFits(min(int(threads) if threads.isdigit() and int(threads) > 0 else 4, parallel_fit_width()))
    first, classes = shape["first"], shape["classes"]
    window = model.fit(history[:shape["draws"]], unique_labels=list(range(first, first + classes)))
    days = list(range(shape["draws"], draws))
    count = (lambda ticket, drawn: sum(a == b for a, b in zip(ticket, drawn))) if positional else (lambda ticket, drawn: len(set(ticket) & set(drawn)))
    tickets = [ticket for ticket, _ in model._read_days(history, window, days)]
    mine = [count(ticket, history[day]) for ticket, day in zip(tickets, days)]
    knows = None
    if plant == "lag1":
        knows = [count([(v - first + 1) % classes + first for v in history[day - 1]], history[day]) for day in days]
    elif plant == "tilt":
        knows = [count(favoured, history[day]) for day in days]
    return mine, knows, len({tuple(ticket) for ticket in tickets})


def _edge(hits, chance, gain):
    """(edge, its standard error, z of the hits against chance) for per-draw hits; gain: what knowing the rule gives a draw."""
    values = np.asarray(hits, dtype=float) - chance
    se = float(np.std(values, ddof=1)) / math.sqrt(len(values)) if len(values) > 1 else 0.0
    mean = float(np.mean(values))
    z = mean / se if se > 0 else 0.0 if mean == 0 else math.copysign(99.0, mean)
    return mean / gain, se / gain, z


def _control_cell(run, plant, rho, seeds, chance, scale=None):
    """One plant at one strength: run(plant, rho, seed) -> _control_seed's answer. scale: the gain fair draws are read on."""
    cell = {"plant": plant, "rho": float(rho), "seeds": len(seeds), "learns": 0, "passed": None, "errors": []}
    mine, knows, edges, tickets = [], [], [], []
    runs = []
    for seed in seeds:
        try:
            runs.append(run(plant, rho, seed))
        except Exception as error:   # noqa: BLE001 - a failed fit is said on the cell, never read as 'blind'
            cell["errors"].append(f"{type(error).__name__}: {error}"[:200])
    for hits, known, distinct in runs:
        mine += hits
        knows += known or []
        tickets.append(distinct)
    if not mine:
        return cell
    gain = (float(np.mean(knows)) - chance) if knows else scale
    for hits, known, _ in runs:
        own = (float(np.mean(known)) - chance) if known else scale
        edge, _, z = _edge(hits, chance, own)
        edges.append(round(edge, 3))
        cell["learns"] += int(z >= CONTROL_Z and (plant == "null" or edge >= CONTROL_EDGE))
    edge, se, z = _edge(mine, chance, gain)
    cell.update(edge=round(edge, 3), edgeSe=round(se, 3), z=round(z, 1), hits=round(float(np.mean(mine)), 3),
                chanceHits=round(chance, 3), ruleHits=round(float(np.mean(knows)), 3) if knows else None,
                draws=len(mine), edges=edges, tickets=tickets)
    if plant == "null":
        cell["passed"] = False if z >= CONTROL_Z else None if cell["errors"] else True
    else:
        # most of the seeds have to have run: what is left without them is no verdict (PlantedControl.undecided)
        enough = len(runs) >= _planted_control().needed(len(seeds))
        cell["passed"] = enough and z >= CONTROL_Z and edge >= CONTROL_EDGE
    return cell


def control_words(record, shape):
    """What a control showed, in the reader's terms, or None without a verdict."""
    if record.get("status") not in ("passed", "blind"):
        return None
    share = lambda rho: f"{100.0 * _follow_share(shape, rho):.0f}%"
    fair = f"{100.0 * (1 if shape['kind'] == 'positional' else shape['positions']) / shape['classes']:.0f}%"
    what = "a digit that follows the previous one" if shape["kind"] == "positional" else "a number that follows one of the previous draw"
    lag = [cell for cell in record["cells"] if cell["plant"] == "lag1"]
    if record["blind"]:
        return f"does not see {what}, even {share(lag[0]['rho'])} of the time instead of {fair}"
    text = f"sees {what} {share(record['weakest'])} of the time instead of {fair}"
    if record["failedAt"] is not None:
        text += f", not {share(record['failedAt'])}"
    elif not any(not cell["passed"] for cell in lag):
        text += " (nothing weaker was tried)"
    if record["null"] is False:
        text += "; it also scored above chance on fair draws, so this is no proof"
    return text


def boosting_row_control(game, row, served=None, mode="full", seeds=CONTROL_SEEDS, strengths=CONTROL_STRENGTHS,
                         test=CONTROL_TEST, draws=None, log=print, runner=None):
    """
    The planted control of one boosting row on one game at the settings it is served with (see above). row: its display
    name or bestParams prefix; served: the game's bestParams with the manual overrides in place (PlantedControl
    .served_settings), None for the code defaults. mode:
      strongest  the lag-1 plant at the strongest strength only
      ladder     the lag-1 plant down the strengths, to the first that fails
      full       the ladder, the tilt and the fair draws (the default: it takes seconds to minutes a row)
    Returns a record as src/PlantedControl.run_control's: version, at, model (the prefix), row, shape (the game: its own
    draws' shape), status passed | blind | error, passed, blind, weakest, strongest, failedAt, null, label, words,
    settings, settingsKey, atDefault, cells - and of its own `tilt` (seen or not) and, in every cell, the edge with its
    standard error (edge, edgeSe), z, the hits a draw beside chance's and the rule's, and the edge per seed. draws and
    test shorten the histories (self-checks: such a record is no verdict on the row); runner(plant, rho, seed) stands in for the fits.
    """
    name, module, cls, prefix = control_row(row)
    if game not in CONTROL_SHAPES:
        raise ValueError(f"{game} has no shape of its own here")
    if prefix.endswith("Ml") and CONTROL_SHAPES[game]["kind"] == "positional":
        raise ValueError(f"{game} does not run {name}")
    if mode not in CONTROL_MODES:
        raise ValueError(f"mode is one of {', '.join(CONTROL_MODES)}")
    shape = {**CONTROL_SHAPES[game], "name": game, **({"draws": int(draws)} if draws else {})}
    settings, defaulted = control_settings(game, prefix, served)
    k, n = shape["positions"], shape["classes"]
    chance = k / n if shape["kind"] == "positional" else k * k / n
    run = runner or (lambda plant, rho, seed: _control_seed(module, cls, prefix, settings, shape, plant, rho, seed, int(test)))
    seeds, started, cells = [int(s) for s in seeds], time.time(), []

    def cell(plant, rho, scale=None):
        done = _control_cell(run, plant, rho, seeds, chance, scale)
        cells.append(done)
        if done.get("edge") is not None:
            said = {"null": {True: "clean", False: "FALSE ALARM", None: "no reading"}}.get(plant, {True: "seen", False: "not seen"})[done["passed"]]
            log(f"Planted control ({name}, {game}, {plant}{f' rho {rho:g}' if plant == 'lag1' else ''}): edge {done['edge']:.3f} +- {done['edgeSe']:.3f}, "
                f"z {done['z']:.1f}, seeds {done['edges']} - {said}")
        if done["errors"]:
            log(f"Planted control ({name}, {game}, {plant}): {done['errors'][0]}")
        return done

    ladder = sorted((float(v) for v in strengths), reverse=True)
    top = cell("lag1", ladder[0])
    if top["passed"] and mode != "strongest":
        for rho in ladder[1:]:
            if not cell("lag1", rho)["passed"]:
                break
    if mode == "full":
        cell("tilt", 0.0)
        scale = (top["ruleHits"] - chance) if top.get("ruleHits") else k * (_follow_share(shape, ladder[0]) - chance / k)
        cell("null", 0.0, scale)
    pc = _planted_control()
    kept = _control_stamp(prefix, settings)
    record = {"version": CONTROL_VERSION, "at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
              "model": prefix, "row": name, "shape": game, "draws": shape["draws"], "testDraws": int(test),
              "seedCount": len(seeds), "seedList": seeds, "device": "cpu", "settings": kept,
              "settingsKey": hashlib.sha1(json.dumps([prefix, game, kept], sort_keys=True).encode("utf-8")).hexdigest()[:12],
              "atDefault": defaulted, "cells": cells, "seconds": round(time.time() - started, 1)}
    # the verdict is PlantedControl's own reading of the lag-1 ladder and the fair draws
    record.update({key: value for key, value in pc.summary(cells, mode).items() if key not in ("cross", "lag5", "special")})
    tilt = next((c for c in cells if c["plant"] == "tilt"), None)
    record["tilt"] = None if tilt is None or pc.undecided(tilt) else bool(tilt["passed"])
    record["label"] = CONTROL_BLIND if record["blind"] else pc.label(record)
    record["words"] = control_words(record, shape)
    return record


def _self_check():
    """
    What unread_suffixes says, held against the models on small fits (2026-12-22):  python3 -m src.BoostingBase
    A knob listed as unread changes no ticket, no score and no sub-selection of that row; a model change that makes
    one of them live fails here, and the tuner's search space (built from the same table) has to follow.
    Then (25 Dec 2026) the fits side by side (setParallelFits) and training_check, and (2026-12-28) the per-position
    rows' ticket on a set game, the anchored refit blocks and the planted control of the boosting rows.
    """
    import random
    import threading
    import time
    import BoostingBase as base          # the module the backends import (this file may be running as __main__)
    from XGBoost import XGBoostPredictor, XGBoostMultiLabelPredictor
    from LightGBM import LightGBMPredictor, LightGBMMultiLabelPredictor
    from CatBoost import CatBoostPredictor, CatBoostMultiLabelPredictor

    # 1. the table
    every = {suffix for suffix, _, _ in base.BOOSTING_PARAM_SUFFIXES}
    subset = {"ForceNested", "SubsetMode", "SubsetTemperature"}
    assert base.unread_suffixes("xgBoost", "lotto") == subset | {"BorderCount", "TopK"}
    assert base.unread_suffixes("xgBoostMl", "lotto") == subset | {"BorderCount", "TopK"}
    assert base.unread_suffixes("lightGbm", "keno") == {"BorderCount", "TopK"} and base.unread_suffixes("lightGbmMl", "keno") == {"BorderCount", "TopK"}
    assert base.unread_suffixes("xgBoost", "pick3") == subset | {"BorderCount", "TopK"} == base.unread_suffixes("lightGbm", "jokerplus")
    assert base.unread_suffixes("catBoost", "lotto") == subset | {"MinChildWeight", "TopK"}
    assert base.unread_suffixes("catBoostMl", "keno") == {"MinChildWeight", "TopK"} and base.unread_suffixes("catBoost", "pick3") == subset | {"MinChildWeight", "TopK"}
    assert all(base.unread_suffixes(prefix, game) <= every for prefix in ("xgBoost", "catBoostMl") for game in ("lotto", "keno", "pick3"))
    assert base.unread_suffixes("xgBoost", None) == base.unread_suffixes("xgBoost", "lotto"), "no game named: a set game that is not keno"

    rng = random.Random(11)
    set_draws = [sorted(rng.sample(range(1, 21), 5)) for _ in range(70)]          # a set game: 5 of 20
    digit_draws = [[rng.randint(0, 9) for _ in range(3)] for _ in range(90)]      # a positional game: three digits

    def small(cls, **settings):
        model = cls()
        model.setEstimators(8)
        model.setMaxDepth(2)
        model.setPreviousDraws(2)
        for setter, value in settings.items():
            getattr(model, setter)(value)
        return model

    # 2. TopK: read by no row (2026-12-28; until then it refilled a per-position row's colliding picks on a set game)
    for cls in (XGBoostMultiLabelPredictor, LightGBMMultiLabelPredictor, CatBoostMultiLabelPredictor):
        model = small(cls)
        window = model.fit(set_draws)
        model.setTopK(1)
        low = model._predict(set_draws, window)
        model.setTopK(30)
        assert model._predict(set_draws, window) == low and len(low[0]) == 5, f"{cls.__name__}: TopK changed a multi-label ticket"
    for cls in (XGBoostPredictor, LightGBMPredictor, CatBoostPredictor):
        model = small(cls)
        model.setSortedPrediction(False)
        window = model.fit(digit_draws)
        model.setTopK(1)
        low = model._predict(digit_draws, window)
        model.setTopK(30)
        assert model._predict(digit_draws, window) == low and len(low[0]) == 3, f"{cls.__name__}: TopK changed a positional ticket"
    for cls in (XGBoostPredictor, LightGBMPredictor, CatBoostPredictor):
        model = small(cls)
        window = model.fit(set_draws)
        tickets = []
        for top_k in (1, 3, 30):
            model.setTopK(top_k)
            tickets.append(model._predict(set_draws, window))
        assert tickets[0] == tickets[1] == tickets[2], f"{cls.__name__}: TopK changed a set game's ticket"

    # 2b. the per-position rows' ticket on a set game (2026-12-28): the numbers with the highest inclusion probability,
    #     most probable first. 8 is no position's most probable number and has 0.3 at each of three: until then the
    #     ticket was 2, 5, 9 and two refilled ones, and 8 was not in it
    model = small(XGBoostPredictor)
    model.lengthOfDraw, model.labels = 3, list(range(1, 11))
    hand = np.full((3, 10), 0.02)
    for pos, peak in enumerate((2, 5, 9)):
        hand[pos, peak - 1], hand[pos, 7] = 0.35, 0.30
    hand[1, 1] += 0.05                                                             # 2 is ahead of 5 and 9
    ticket, inclusion = model._read(hand)
    assert ticket[:2] == [8, 2] and len(set(ticket)) == 3 and set(ticket) < {8, 2, 5, 9}, ticket
    assert ticket == sorted(inclusion, key=lambda n: (-inclusion[n], n))[:3] and abs(inclusion[8] - 0.9) < 1e-9, "the head of the scores the row hands out"
    average = model._average_confidence(hand)
    assert all(abs(average[n] * 3 - inclusion[n]) < 1e-12 for n in inclusion), "score_numbers: the same ranking, on its own scale"
    model.setForceNested(True)                                                     # keno: "top" is the head of the ticket
    assert [model.generate_best_subset(inclusion, ticket, size) for size in (1, 2)] == [[8], [2, 8]]
    model.setSortedPrediction(False)
    assert model._read(hand)[0] == [2, 5, 9], "a positional game keeps each position's own pick, in drawn order"
    #     the stars: two positions of their own range, never the same star twice; one special: its most probable value
    stars = small(XGBoostPredictor)
    stars.lengthOfDraw, stars.labels = 2, list(range(1, 13))
    two = np.full((2, 12), 0.05)
    two[:, 2] = 0.4
    two[:, 8] = 0.15
    assert stars._read(two)[0] == [3, 9], stars._read(two)[0]
    stars.lengthOfDraw = 1
    assert stars._read(two[:1])[0] == [3]
    #     one pass over many days reads what a day read on its own does, for both formulations
    for cls in (XGBoostPredictor, LightGBMMultiLabelPredictor, CatBoostPredictor):
        model = small(cls)
        window = model.fit(set_draws)
        for day, (ticket, scores) in zip((30, 69), model._read_days(set_draws, window, [30, 69])):
            alone, own = model._predict(set_draws[:day], window)
            assert ticket == alone and all(abs(scores[n] - own[n]) < 1e-9 for n in own), (cls.__name__, day, ticket, alone)

    # 2c. the refit blocks counted from the oldest draw (2026-12-28): a day's fit is the one on the draws before its
    #     block's start whatever came in since; counted from the newest draw (the tuner's way) it moves with each
    def blocks(total, anchored):
        model, fitted, out = small(XGBoostPredictor), [], {}
        model.load_numbers = lambda skipRows=0, **kwargs: (set_draws[:total][:total - skipRows], list(range(1, 21)))
        model.fit = lambda draws, unique_labels=None: fitted.append(len(draws)) or 2
        model.setRefitEvery(7, anchored=anchored)
        for day in range(40, 60):                                                  # the days' own places in the history
            draws, _ = model._ensure_fitted(total - day, 0, 0, None)
            assert draws == set_draws[:day], "the features are the day's own draws"
            out[day] = model._fit_key[2]                                           # the draws left out of the fit
        return {day: total - skipped for day, skipped in out.items()}, fitted
    first, fits = blocks(62, True)
    assert first == {day: day - day % 7 for day in range(40, 60)} == blocks(63, True)[0] == blocks(69, True)[0] and fits == [35, 42, 49, 56], (first, fits)
    assert blocks(62, False)[0] != blocks(63, False)[0], "the control: from the newest draw one more draw moves the blocks"
    assert all(0 <= day - trained < 7 for total in (62, 63) for day, trained in blocks(total, False)[0].items())

    # 2d. a fit knows which draws it was made from (2027-01-02, data_fingerprint in the fit's key and the day's). The
    #     finding's own experiment, on real files: a pick3 file grows from 120 to 160 draws under one instance, which
    #     must fit again and play what a fresh instance plays. Then the other two cases: the same files written again
    #     are the same fit, and another history on the same calendar (same dates, same count, other draws) is not.
    #     The history leans on 7 in its first 120 draws and on 2 after, so the two fits play another first digit.
    import datetime
    import tempfile
    lean = random.Random(20270102)
    digits = [[(7 if lean.random() < 0.6 else lean.randint(0, 9)) if day < 120 else (2 if lean.random() < 0.9 else lean.randint(0, 9)),
               lean.randint(0, 9), lean.randint(0, 9)] for day in range(160)]
    twin = [[lean.randint(0, 9), 5 if lean.random() < 0.9 else lean.randint(0, 9), lean.randint(0, 9)] for _ in range(160)]

    def write_digits(folder, draws):
        os.makedirs(folder, exist_ok=True)
        first = datetime.date(2026, 1, 1)
        rows = [f"{first + datetime.timedelta(days=day):%Y-%m-%d};" + ";".join(str(value) for value in draw) for day, draw in enumerate(draws)]
        with open(os.path.join(folder, "pick3-gamedata-NL-2026.csv"), "w", encoding="utf-8") as handle:
            handle.write("Datum;Nummer 1;Nummer 2;Nummer 3\n" + "\n".join(reversed(rows)) + "\n")     # newest first, as the real files

    def counted(folder):
        model, fitted = small(XGBoostPredictor, setEstimators=12, setPreviousDraws=3), []
        model.setDataPath(folder)
        model.setSortedPrediction(False)
        fit = model.fit
        model.fit = lambda draws, unique_labels=None: fitted.append(len(draws)) or fit(draws, unique_labels=unique_labels)
        return model, fitted

    with tempfile.TemporaryDirectory() as scratch:
        folder = os.path.join(scratch, "pick3")
        assert base.data_fingerprint(folder) is None, "a folder that is not there has no fingerprint"
        write_digits(folder, digits[:120])
        at_120 = base.data_fingerprint(folder)
        model, fitted = counted(folder)
        old_ticket = model.run()[0]
        assert model.run()[0] == old_ticket and model.score_numbers() and model.score_positions() and fitted == [120], \
            f"one day, asked four times: one fit ({fitted})"
        write_digits(folder, digits[:120])
        assert base.data_fingerprint(folder) == at_120 and model.run()[0] == old_ticket and fitted == [120], \
            "the same draws written again: the same fingerprint, the fit is reused"
        write_digits(folder, digits)
        assert base.data_fingerprint(folder) != at_120
        grown = model.run()[0]
        fresh = counted(folder)[0].run()[0]
        assert fitted == [120, 160] and grown == fresh and grown != old_ticket, \
            f"the file grew from 120 to 160 draws: the same instance fits again and plays the fresh instance's ticket ({fitted}, {grown}, {fresh}, {old_ticket})"
        assert model.run(skipRows=40)[0] == old_ticket and fitted == [120, 160, 120], "and 40 draws back it is the first history again, by a fit of its own"
        assert model.training_check() is not None and sorted(len(held[0]) for held in model._fit_cache.values()) == [120, 160]
        write_digits(folder, twin)
        other = model.run()[0]
        assert fitted == [120, 160, 120, 160] and other == counted(folder)[0].run()[0] and other != grown, \
            f"another history on the same calendar: the same dates and count, another fit ({fitted}, {other}, {grown})"
        assert all(held[-1] == base.data_fingerprint(folder) for held in model._fit_cache), "the first history's fits left the cache with it"
        #   the control: the key of before that day (no fingerprint in it) serves the 120-draw fit for 160 draws
        write_digits(folder, digits[:120])
        stale, stale_fits = counted(folder)
        reading, base.data_fingerprint = base.data_fingerprint, lambda folder: None
        try:
            stale.run()
            write_digits(folder, digits)
            assert stale.run()[0] == old_ticket != fresh and stale_fits == [120], "the control: without the fingerprint the old fit is served"
        finally:
            base.data_fingerprint = reading
        #   the day's own draws are keyed the same way (2027-01-02, review of that day: nothing above failed with the
        #   folder's content taken out of the day's key alone). With refit blocks the fit is an older block's and the
        #   window is read from the day's draws, which are cached per day. Two histories on one calendar whose first
        #   digit is the one before it plus one, five apart: three days back the same instance must play the second
        #   history's next digit, as a fresh instance does - with the day's key as it was it played the first one's.
        step = [[day % 10, lean.randint(0, 9), lean.randint(0, 9)] for day in range(120)]
        apart = [[(day + 5) % 10, lean.randint(0, 9), lean.randint(0, 9)] for day in range(120)]

        def in_blocks():
            model = counted(folder)[0]
            model.setRefitEvery(7)
            return model

        write_digits(folder, step)
        model = in_blocks()
        assert model.run(skipRows=3)[0][0] == step[117][0] == 7, "the check needs a row that reads the rule off the day's window"
        write_digits(folder, apart)
        moved = model.run(skipRows=3)[0]
        assert moved == in_blocks().run(skipRows=3)[0] and moved[0] == apart[117][0] == 2, \
            f"another history on the same calendar, refit blocks: the window is the day's draws of what the folder holds now ({moved})"

    # 3. the subset knobs are read when sub-selections are asked for (keno), and only then
    asked = []
    original = base.helpers.generate_subset_from_scores
    base.helpers.generate_subset_from_scores = lambda scores, ticket, size, mode="softmax", temperature=0.5: asked.append((size, mode, temperature)) or sorted(ticket)[:size]
    try:
        model = small(XGBoostMultiLabelPredictor)
        window = model.fit(set_draws)
        model._ensure_fitted = lambda *args: (set_draws, window)
        model.setForceNested(True)
        model.setSubsetSelectionMode("softmax")
        model.setSubsetTemperature(0.07)
        ticket, subsets = model.run(generateSubsets=[])
        assert not asked and subsets == {} and len(ticket) == 5, "no sub-selection asked for: the three knobs are not read"
        model.run(generateSubsets=[3])
        assert asked == [(3, "top", 0.07)], f"ForceNested is the top read-out, whatever SubsetMode says: {asked}"
        model.setForceNested(False)
        model.run(generateSubsets=[3, 4])
        assert asked[1:] == [(3, "softmax", 0.07), (4, "softmax", 0.07)], asked
    finally:
        base.helpers.generate_subset_from_scores = original

    # 4. MinChildWeight: CatBoost's symmetric trees do not read it; XGBoost does (src/XGBoost.py caps it)
    X = np.array([[float((i >> bit) & 1) for bit in range(6)] for i in range(64)] * 2)
    y = np.array([int((i % 7) < 3) for i in range(128)])
    outputs = []
    for weight in (1.0, 10.0):
        model = small(CatBoostMultiLabelPredictor, setMinChildWeight=weight)
        outputs.append(model._fit_classifier(model._make_classifier(2), X, y).predict_proba(X))
    assert float(np.max(np.abs(outputs[0] - outputs[1]))) == 0.0, "CatBoost's MinChildWeight changed a fit: it is read now"
    assert small(XGBoostMultiLabelPredictor, setMinChildWeight=7.5)._make_classifier(2).get_params()["min_child_weight"] == 7.5

    # 5. setParallelFits: the same models to the byte, in position order, on a set game with classes that never occur
    #    (21-24: the padded rows) and on a positional one; not part of the fit's cache key
    def raw(classifier):
        if isinstance(classifier, float):
            return classifier
        return classifier.booster_.model_to_string() if hasattr(classifier, "booster_") else bytes(classifier.get_booster().save_raw("ubj"))

    def openmp():
        """OpenMP's default number of threads as the calling thread sees it, per library."""
        with open("/proc/self/maps") as handle:
            paths = {line.split(None, 5)[-1].strip() for line in handle if "/" in line}
        return [(p, ctypes.CDLL(p, mode=os.RTLD_NOLOAD).omp_get_max_threads()) for p in sorted(paths)
                if os.path.basename(p).startswith(("libgomp", "libomp", "libiomp"))]
    left = openmp()
    for cls in (XGBoostPredictor, LightGBMPredictor, XGBoostMultiLabelPredictor, LightGBMMultiLabelPredictor):
        multi = issubclass(cls, base.MultiLabelBoostingPredictor)
        for draws, labels, ordered in ((set_draws, list(range(1, 25)), True), (digit_draws, list(range(10)), False))[:1 if multi else 2]:
            fits = []
            for width in (1, 3, 16):
                model = small(cls, setSortedPrediction=ordered, setParallelFits=width)
                window = model.fit(draws, unique_labels=labels)
                fits.append(([raw(c) for c in model.models], model._predict(draws, window), model._score(draws, window)))
            assert fits[0] == fits[1] == fits[2], f"{cls.__name__}: side by side gave other models than one after the other"
            assert len(fits[0][0]) == (len(labels) if multi else len(draws[0])), "one model per position, or per number"
            assert len(set(fits[0][0][:20])) == len(fits[0][0][:20]), "no two of them the same, or the order would not show"
            assert not multi or fits[0][0][20:] == [0.0] * 4, "a number that never occurs keeps its rate, at its own place"
            assert model._fit_signature(0, 0, 0, None) == small(cls, setSortedPrediction=ordered)._fit_signature(0, 0, 0, None), \
                "how many fits run at once changes nothing a fit produces: not in the cache key"
    assert openmp() == left, "the pool's one-thread limit reached the thread that called fit"
    #    they do run at the same time (the barrier opens for three fits only), the first position's comes first though
    #    it is ready last, and in the pool OpenMP's default is one thread
    together, seen = threading.Barrier(3, timeout=30), []

    def last_first(pos):
        together.wait()
        seen.append({threads for _, threads in openmp()})
        time.sleep(0.05 * (3 - pos))
        return pos
    assert small(XGBoostPredictor, setParallelFits=3)._fit_all(last_first, 3) == [0, 1, 2]
    assert left and seen == [{1}] * 3, f"a pool thread kept OpenMP's default team: {seen}"
    #    a fit that raises is raised by fit(), the first in position order, and what has not started is dropped
    for width in (1, 2):
        started = []

        class Broken(XGBoostPredictor):
            def _fit_classifier(self, model, X, y, sample_weight=None):
                started.append(threading.get_ident())
                if list(y[:20]) == [d[1] for d in digit_draws[2:22]]:        # the second position's outcomes
                    raise ValueError("position 2 failed")
                time.sleep(0.2 if len(started) > 2 else 0.0)
                return super()._fit_classifier(model, X, y, sample_weight)
        wide = [[d[i % 3] if i < 3 else (d[i % 3] + i) % 10 for i in range(12)] for d in digit_draws]
        try:
            small(Broken, setSortedPrediction=False, setParallelFits=width).fit(wide)
            raise AssertionError("a failed position went unnoticed")
        except ValueError as e:
            assert str(e) == "position 2 failed" and len(started) < 12, (e, len(started))
        assert (set(started) == {threading.get_ident()}) == (width == 1), "one after the other is the calling thread's own work"
    #    the width: at least 1, bounded by the memory, and 1 in a worker of a process pool
    assert 1 <= base.parallel_fit_width() <= max(1, (os.cpu_count() or 1) - 2) and base.parallel_fit_width(fit_mb=10 ** 9) == 1
    assert base.parallel_fit_width(free_cores=10 ** 6) == 1
    parent = multiprocessing.parent_process
    multiprocessing.parent_process = lambda: object()
    try:
        assert base.parallel_fit_width() == 1, "a pool's worker asked for a pool of its own"
    finally:
        multiprocessing.parent_process = parent

    # 6. training_check: a deep fit knows its draws, a shallow one does not, for both formulations; every range in the
    #    cache counts, and the fit that is active stays active
    for cls in (XGBoostPredictor, XGBoostMultiLabelPredictor, LightGBMPredictor, LightGBMMultiLabelPredictor):
        verdicts = []
        for rounds, depth, rate in ((60, 8, 0.3), (2, 1, 0.01)):
            model = small(cls, setEstimators=rounds, setMaxDepth=depth, setLearningRate=rate, setMinChildWeight=0.0, setRegLambda=1.0)
            assert model.training_check() is None, "nothing is fitted yet"
            window = model.fit(set_draws)
            model._fit_cache["main"] = (set_draws, window, model._fit_snapshot())
            verdicts.append(model.training_check())
            assert verdicts[-1]["asked"] == rounds and 1 <= verdicts[-1]["rounds"] <= rounds, verdicts[-1]
        assert verdicts[0]["ok"] is True and verdicts[0]["accuracy"] > 0.95, f"{cls.__name__}, deep: {verdicts[0]}"
        assert verdicts[1]["ok"] is False and verdicts[1]["accuracy"] < 0.7, f"{cls.__name__}, shallow: {verdicts[1]}"
    model = small(XGBoostPredictor, setEstimators=60, setMaxDepth=8, setLearningRate=0.3, setMinChildWeight=0.0)
    window = model.fit(set_draws)
    model._fit_cache["main"] = (set_draws, window, model._fit_snapshot())
    assert model.training_check()["ok"]
    noise = [[rng.randint(1, 4)] for _ in range(200)]                              # the second range: a constant fit
    model.setEstimators(1)
    model.setMinChildWeight(10.0 ** 6)
    small_window = model.fit(noise)
    model._fit_cache["special"] = (noise, small_window, model._fit_snapshot())
    active = model.models
    check = model.training_check()
    assert check["ok"] is False and check["lowest"] < 0.7 < check["accuracy"] and check["rounds"] == 1, f"a dead second range hides: {check}"
    assert model.models is active and model.lengthOfDraw == 1, "the check left another range's fit active"
    json.dumps(check)                                                             # it goes into the day file
    #    on a set game it asks for the ticket the row plays (2026-12-28): a fit that knows its draws has every drawn
    #    number in it, whichever position the number was drawn at; on a positional game the position's own pick counts
    knows = small(XGBoostPredictor)
    knows.lengthOfDraw, knows.labels, knows.models = 2, [1, 2, 3], [object(), object()]
    knows._read_days = lambda draws, window, days: [([3, 1], {}) for _ in days]
    assert knows._training_hits([[1, 3], [1, 3], [1, 2]], 1, [1, 2]) == ([2, 1], [2, 2])
    knows.setSortedPrediction(False)
    assert knows._training_hits([[1, 3], [3, 1], [3, 2]], 1, [1, 2]) == ([2, 1], [2, 2])

    # 7. the planted control (2026-12-28), with stand-ins for the fits: the verdicts, the edge and its error
    shape = base.CONTROL_SHAPES["lotto"]
    fair = 6 * 6 / 45

    def stand_in(share, fail=()):
        """Hits of a row that gets `share` of what the rule gives, by plant."""
        def run(plant, rho, seed):
            if (plant, rho, seed) in fail:
                raise MemoryError("no room")
            draw = np.random.default_rng([seed, int(rho * 10), len(plant)])
            gain = {"lag1": 4.0 * rho, "tilt": 0.6, "null": 0.0}[plant]
            got = {**{("lag1", s_): share for s_ in (0.5, 0.2, 0.1)}, ("null", 0.0): 0.0, ("tilt", 0.0): share}[(plant, rho)]
            return list(fair + got * gain + draw.normal(0, 0.8, 300)), (list(np.full(300, fair + gain)) if plant != "null" else None), 300
        return run
    quiet = lambda text: None
    good = base.boosting_row_control("lotto", "LightGBM Model", {"lightGbmMaxdepth": 2}, runner=stand_in(0.6), log=quiet)
    assert (good["status"], good["passed"], good["blind"], good["null"], good["tilt"], good["model"], good["shape"]) == ("passed", True, False, True, True, "lightGbm", "lotto"), good
    assert [(c["plant"], c["rho"]) for c in good["cells"]] == [("lag1", 0.5), ("lag1", 0.2), ("lag1", 0.1), ("tilt", 0.0), ("null", 0.0)] and good["weakest"] == 0.1, good["cells"]
    top, null = good["cells"][0], good["cells"][-1]
    assert abs(top["edge"] - 0.6) < 4 * top["edgeSe"] and abs(top["edgeSe"] - 0.8 / math.sqrt(900) / 2.0) < 0.003 and top["learns"] == 3 and top["chanceHits"] == 0.8, top
    assert abs(null["edge"]) < 4 * null["edgeSe"] and null["learns"] == 0 and null["passed"] is True and null["ruleHits"] is None, null
    assert good["settings"]["lightGbmMaxdepth"] == 2 and "lightGbmEstimators" in good["atDefault"] and "lightGbmTopK" not in good["settings"] and good["settings"]["codeVersion"] == "2026-12-28"
    assert good["words"] == "sees a number that follows one of the previous draw 21% of the time instead of 13% (nothing weaker was tried)", good["words"]
    dull = base.boosting_row_control("lotto", "lightGbm", None, runner=stand_in(0.05), log=quiet)
    assert dull["status"] == "blind" and dull["label"] == base.CONTROL_BLIND and [c["plant"] for c in dull["cells"]] == ["lag1", "tilt", "null"] and dull["tilt"] is False, dull
    assert dull["words"].startswith("does not see a number that follows one of the previous draw, even"), dull["words"]
    broken = base.boosting_row_control("lotto", "lightGbm", None, mode="strongest", runner=stand_in(0.6, {("lag1", 0.5, 1), ("lag1", 0.5, 2)}), log=quiet)
    assert broken["status"] == "error" and broken["blind"] is None and broken["words"] is None and "MemoryError" in broken["cells"][0]["errors"][0], broken
    alarm = base.boosting_row_control("lotto", "lightGbm", None, log=quiet, runner=lambda plant, rho, seed: stand_in(0.6)("lag1", 0.5, seed) if plant == "null" else stand_in(0.6)(plant, rho, seed))
    assert alarm["null"] is False and "no proof" in alarm["words"], alarm["words"]
    #    current: the served settings and today's code; a control of another game, of other settings or of the ticket
    #    before is not
    served = {"lightGbmMaxdepth": 2, "xgBoostMaxdepth": 9, "lightGbmSubsetMode": "top"}
    assert base.boosting_control_current(good, "lotto", served) and base.boosting_control_current(json.loads(json.dumps(good)), "lotto", {**served, "lightGbmEstimators": 200})
    assert not base.boosting_control_current(good, "keno", served) and not base.boosting_control_current(good, "lotto", {**served, "lightGbmMaxdepth": 3})
    assert not base.boosting_control_current({**good, "settings": {k: v for k, v in good["settings"].items() if k != "codeVersion"}}, "lotto", served)
    assert not base.boosting_control_current(None, "lotto", served) and "codeVersion" not in base.boosting_row_control("lotto", "catBoostMl", None, runner=stand_in(0.6), log=quiet, mode="strongest")["settings"]
    for wrong in (lambda: base.boosting_row_control("pick3", "xgBoostMl"), lambda: base.boosting_row_control("crypto", "xgBoost"), lambda: base.boosting_row_control("lotto", "Markov Model")):
        try:
            wrong()
            raise AssertionError("a row the game does not run was accepted")
        except ValueError:
            pass
    #    the plants: the share a planted number comes, and the favoured numbers of the tilt
    planted = base._planted_control().planted_history({**shape, "name": "lotto"}, "lag1", 0.5, 3, 4000)
    follows = np.mean([len({v % 45 + 1 for v in planted[t - 1]} & set(planted[t].tolist())) for t in range(1, 4000)]) / 6
    assert abs(follows - base._follow_share(shape, 0.5)) < 0.01 and abs(base._follow_share(shape, 0.0) - 6 / 45) < 1e-9, (follows, base._follow_share(shape, 0.5))
    tilted, favoured = base._tilted_history(shape, 3, 4000)
    counts = np.bincount(tilted.ravel(), minlength=46)
    assert len(favoured) == 6 and min(counts[favoured]) > max(np.delete(counts, [0] + favoured)) and all(len(set(row)) == 6 for row in tilted.tolist())
    digits, picks = base._tilted_history(base.CONTROL_SHAPES["pick3"], 3, 4000)
    assert [int(np.argmax(np.bincount(digits[:, pos]))) for pos in range(3)] == picks
    #    and with real fits: a setting that can learn the rule passes, one that hardly moves off the counts is blind
    fine = {"xgBoostEstimators": 60, "xgBoostLearningRate": 0.1, "xgBoostMaxdepth": 2, "xgBoostPreviousDraws": 1}
    seen = base.boosting_row_control("eurodreams", "XGBoost Model", fine, seeds=(1,), strengths=(0.5,), log=quiet)
    assert seen["status"] == "passed" and seen["null"] is True and seen["draws"] == 328, (seen["words"], seen["cells"])
    flat = base.boosting_row_control("eurodreams", "XGBoost Model", {**fine, "xgBoostEstimators": 1, "xgBoostLearningRate": 0.001, "xgBoostMinChildWeight": 1e6}, seeds=(1,), strengths=(0.5,), log=quiet)
    assert flat["status"] == "blind", flat["cells"]

    print("BoostingBase self-check OK: unread_suffixes holds on small fits - TopK changes no ticket, the three subset knobs "
          "are read only when sub-selections are asked for (ForceNested true is the top read-out), CatBoost fits the "
          "same model at MinChildWeight 1 and 10; side by side the XGBoost and LightGBM fits are the same to the "
          "byte, in their order, a failed one is raised and OpenMP's settings stay; training_check tells a fit "
          "that knows its draws from one that does not, in either range; a per-position row's ticket on a set game is the "
          "head of its inclusion scores and each position's own pick on a positional one; refit blocks counted from the "
          "oldest draw stay when draws come in; a fit is keyed on the data folder's content (a file grown from 120 to 160 "
          "draws is fitted again and plays a fresh instance's ticket, the same draws are reused, another history on the "
          f"same calendar is not); the planted control passes a row that sees the rule (edge {seen['cells'][0]['edge']}) "
          f"and calls one that cannot blind (edge {flat['cells'][0]['edge']})")


if __name__ == "__main__":
    _self_check()
