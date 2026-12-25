import ctypes
import json
import multiprocessing
import os, sys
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

helpers = Helpers()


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

    - TopK: read by the per-position rows only, and there only to refill slots whose argmax picks collide
      (_build_ticket) - a positional game keeps its picks as they are, and a multi-label row ranks by probability.
    - ForceNested, SubsetMode, SubsetTemperature: read in generate_best_subset, which runs for keno sub-selections.
    - MinChildWeight on CatBoost: passed as min_data_in_leaf, which the default symmetric trees ignore (two fits
      that differ only in it give identical probabilities).
    - BorderCount: CatBoost only (a run-level setting, never searched).
    The self-check proves each on small fits, so a model change that makes one of them live fails there first.
    """
    prefix, text = str(prefix), str(game or "").lower()
    unread = set()
    if prefix.endswith("Ml") or helpers.is_positional_game(text):
        unread.add("TopK")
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
        self-check) - which is why this is not in _fit_signature. Not measured on CatBoost.
        """
        self.parallel_fits = max(1, int(fits))

    def setBorderCount(self, borderCount): self.border_count = max(1, min(65535, int(borderCount)))
    def setRefitEvery(self, days):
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
        """
        self.refit_every = max(1, int(days))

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
    def _fit_signature(self, skipRows, skipLastColumns, specialColumnCount, years_back):
        """
        Everything that changes what a fit produces: the data slice plus every
        training hyperparameter. Excludes top_k / sorted_prediction / the
        subset knobs, which only affect how an existing fit is read out. Any
        setter call that matters invalidates the cache by changing this key -
        nothing to remember to invalidate by hand.
        """
        return (
            type(self).__name__, self.dataPath, skipRows, skipLastColumns, specialColumnCount, years_back,
            self.n_previous_draws, self.n_estimators, self.max_depth, self.learning_rate,
            self.subsample, self.colsample_bytree, self.min_child_weight, self.reg_lambda, self.border_count,
            self.num_threads,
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

    def _ensure_fitted(self, skipRows, skipLastColumns, specialColumnCount, years_back):
        """
        Loads + fits, or returns the previous (draws, window) if this exact
        request was just served. Backtester with collect_scores=True calls
        run() and score_numbers() back to back per day with identical
        parameters (and twice more for a special-column game's second range).
        Unlike the statistical models - whose fit is a cheap frequency count -
        refitting a boosted ensemble is the model's entire cost.
        """
        # Block-aligned fit slice (see setRefitEvery): skipRows 1..k -> k,
        # k+1..2k -> 2k, ... ; skipRows 0 (today) and k == 1 are unchanged.
        k = self.refit_every
        fitSkip = skipRows if (k <= 1 or skipRows <= 0) else ((skipRows + k - 1) // k) * k

        key = self._fit_signature(fitSkip, skipLastColumns, specialColumnCount, years_back)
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
        # come from THIS day's draws (the window ends the draw before the
        # day). Cached per day because run()/score_numbers()/score_positions()
        # are called back to back for the same day.
        dayKey = (self.dataPath, skipRows, skipLastColumns, specialColumnCount, years_back)
        if self._day_key != dayKey or self._day_state is None:
            dayNumbers, _ = self.load_numbers(
                skipRows=skipRows, skipLastColumns=skipLastColumns,
                years_back=years_back, specialColumnCount=specialColumnCount)
            if len(dayNumbers) == 0:
                return None
            self._day_key = dayKey
            self._day_state = ([[int(n) for n in draw] for draw in dayNumbers], self._fit_state[1])
        return self._day_state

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
        """Per slot: on how many of the training draws at `days` its most probable number is the one drawn there."""
        X = np.array([np.asarray(draws[day - window:day], dtype=float).flatten() for day in days])
        hits = []
        for pos, model in enumerate(self.models):
            picks = np.argmax(model.predict_proba(X), axis=1)
            hits.append(sum(self._decode(pick) == int(draws[day][pos]) for pick, day in zip(picks, days)))
        return hits, [len(days)] * len(hits)

    def _position_probabilities(self, draws, window):
        """Per-position class-probability matrix, shape (lengthOfDraw, num_classes)."""
        features = np.asarray(draws[-window:], dtype=float).flatten().reshape(1, -1)
        return np.array([model.predict_proba(features)[0] for model in self.models])

    def _average_confidence(self, position_probabilities, top_k=None):
        """
        {number: average probability} across draw positions. With top_k set,
        only each position's top_k most probable numbers contribute (the tuned
        read-out run() uses); without it every number gets a score, which
        score_numbers() needs so the meta-learner sees the full range.
        """
        totals = defaultdict(lambda: {"total": 0.0, "count": 0})

        for probs in position_probabilities:
            indices = np.argsort(probs)[-top_k:][::-1] if top_k else range(len(probs))
            for index in indices:
                number = self._decode(index)
                totals[number]["total"] += float(probs[index])
                totals[number]["count"] += 1

        return {number: value["total"] / value["count"] for number, value in totals.items()}

    def _build_ticket(self, position_probabilities, ranked_candidates):
        """
        Positional games (sorted_prediction=False) keep the per-position argmax
        in drawn order, duplicates included - a valid result there.

        Every other game needs lengthOfDraw *distinct* numbers: the
        per-position argmax alone routinely collides (several positions picking
        the same number), silently shrinking the real ticket. Collisions are
        refilled from the next-best candidates by average confidence.
        """
        picks = [self._decode(int(np.argmax(probs))) for probs in position_probabilities]

        if not self.sorted_prediction:
            return picks

        ticket, used = [], set()
        for number in picks:
            if number not in used:
                ticket.append(number)
                used.add(number)

        for number in ranked_candidates:
            if len(ticket) >= self.lengthOfDraw:
                break
            if number not in used:
                ticket.append(number)
                used.add(number)

        return sorted(ticket)

    def _inclusion_probabilities(self, position_probabilities):
        """
        {number: probability summed over the draw positions} - the chance the
        row gives a number of being drawn at all (the positions of a sorted
        draw are disjoint events for one number). Every position's classifier
        covers the whole class range, so this is _average_confidence without
        top_k times the position count: the same ranking, on the 0-1 scale
        the subset temperature was tuned against (the averaged score is one
        twentieth of it on keno, which would make the tuned softmax read-out
        a near-uniform sample at every temperature in its 0.05-2.0 range).
        """
        totals = defaultdict(float)
        for probs in position_probabilities:
            for index, probability in enumerate(probs):
                totals[self._decode(index)] += float(probability)
        return dict(totals)

    def _predict(self, draws, window):
        """
        (ticket, number_scores). The ticket is the per-position argmax,
        collisions refilled by the tuned top_k average confidence (see
        _build_ticket). The returned scores - what run() slices the keno
        subsets from - are the inclusion probabilities
        (_inclusion_probabilities). The top_k average measures how peaked
        the positions that like a number are, and on a sorted draw the
        first and last positions are always the most peaked (order
        statistics), so until 8 Oct 2026 the keno subsets of these rows
        were led by 1, 70 and their neighbours on most days ([1, 3, 4, 67,
        70] for XGBoost, [2, 3, 68, 69, 70] for CatBoost on 8 Oct 2026).
        For keno the stored TopK values were tuned when that average was
        also the subset read-out (the keno objective scores the subsets
        alone); after this change they only refill argmax collisions, and
        the Saturday gate re-scores them like for like. See
        Helpers.score_numbers_from_prediction.
        """
        position_probabilities = self._position_probabilities(draws, window)
        number_scores = self._average_confidence(position_probabilities, top_k=self.top_k)
        inclusion = self._inclusion_probabilities(position_probabilities)
        ranked = sorted(number_scores, key=number_scores.get, reverse=True)
        # The refill pool is the top_k candidates first, then every other number by inclusion: with a small top_k
        # (1 for keno and eurodreams LightGBM, 4 for vikinglotto XGBoost) the top_k pool alone could hold fewer
        # distinct numbers than the ticket needs, and the ticket came out short (17-19 of keno's 20; 5 of 6) - 13 Oct 2026
        ranked += [n for n in sorted(inclusion, key=inclusion.get, reverse=True) if n not in number_scores]
        return self._build_ticket(position_probabilities, ranked), inclusion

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
        X = np.array([self._multi_hot(draws[day - window:day]) for day in days])
        probabilities = np.zeros((len(days), len(self.labels)))
        for index, model in enumerate(self.models):
            if isinstance(model, float):
                probabilities[:, index] = model
                continue
            classes = list(getattr(model, "classes_", [0, 1]))
            if 1 in classes:
                probabilities[:, index] = model.predict_proba(X)[:, classes.index(1)]
        hits, tries = [0] * len(self.labels), [0] * len(self.labels)
        for row, day in enumerate(days):
            ticket = set(np.argsort(-probabilities[row], kind="stable")[:self.lengthOfDraw].tolist())
            for number in draws[day]:
                index = self._encode(number)
                tries[index] += 1
                hits[index] += int(index in ticket)
        return hits, tries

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
        number_scores = self._number_probabilities(draws, window)
        ranked = sorted(number_scores, key=number_scores.get, reverse=True)
        ticket = ranked[:self.lengthOfDraw]
        return (sorted(ticket) if self.sorted_prediction else ticket), number_scores

    def _score(self, draws, window):
        return self._number_probabilities(draws, window)


def _self_check():
    """
    What unread_suffixes says, held against the models on small fits (2026-12-22):  python3 -m src.BoostingBase
    A knob listed as unread changes no ticket, no score and no sub-selection of that row; a model change that makes
    one of them live fails here, and the tuner's search space (built from the same table) has to follow.
    Then (25 Dec 2026) the fits side by side (setParallelFits) and training_check.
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
    assert base.unread_suffixes("xgBoost", "lotto") == subset | {"BorderCount"}
    assert base.unread_suffixes("xgBoostMl", "lotto") == subset | {"BorderCount", "TopK"}
    assert base.unread_suffixes("lightGbm", "keno") == {"BorderCount"} and base.unread_suffixes("lightGbmMl", "keno") == {"BorderCount", "TopK"}
    assert base.unread_suffixes("xgBoost", "pick3") == subset | {"BorderCount", "TopK"} == base.unread_suffixes("lightGbm", "jokerplus")
    assert base.unread_suffixes("catBoost", "lotto") == subset | {"MinChildWeight"}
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

    # 2. TopK: not read by a multi-label row, nor by a per-position row on a positional game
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
    #    ... and it is read where the space keeps it: the ranking that refills a set game's colliding picks
    model = small(XGBoostPredictor)
    window = model.fit(set_draws)
    probabilities = model._position_probabilities(set_draws, window)
    assert model._average_confidence(probabilities, top_k=1) != model._average_confidence(probabilities, top_k=16)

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

    print("BoostingBase self-check OK: unread_suffixes holds on small fits - TopK changes no multi-label ticket and no "
          "positional ticket (and is the refill ranking of a per-position row on a set game), the three subset knobs "
          "are read only when sub-selections are asked for (ForceNested true is the top read-out), CatBoost fits the "
          "same model at MinChildWeight 1 and 10; side by side the XGBoost and LightGBM fits are the same to the "
          "byte, in their order, a failed one is raised and OpenMP's settings stay; training_check tells a fit "
          "that knows its draws from one that does not, in either range")


if __name__ == "__main__":
    _self_check()
