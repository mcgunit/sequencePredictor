# The plumbing shared by every pretrained time-series foundation model used
# as a per-position predictor (README roadmap item 5): Chronos-2
# (src/ChronosModel.py) and TimesFM-3 (src/TimesFmModel.py). A subclass only
# names its worker script and its defaults.
#
# WHERE THE MODEL RUNS. Not in this interpreter. torch and the model packages
# want numpy 2.x while the pipeline runs TensorFlow 2.16 on numpy 1.26, so
# they live in their own library directory (FOUNDATION_LIBS, default
# /root/.foundation-libs) and this class talks to a small worker process over
# JSON lines. The worker is kept warm for the life of the object, because a
# backtest asks for one forecast per day and paying the model load each time
# would dominate. Any failure - libraries missing, weights missing, worker
# crash, timeout - degrades to "no scores", which costs that row for the day
# and nothing else.
#
# WHERE THE WEIGHTS COME FROM (decision of 18 Dec 2026). The local Hugging
# Face cache, never the network: the worker is started with the hub offline
# (HF_HUB_OFFLINE=1) and loads a pinned revision, or what the cache's main
# holds when the pinned one is not there. Until that day every worker start
# asked the hub, and a weight file changed upstream would have been
# downloaded with no rate limit inside a nightly run, on a line that carries
# 1 MB/s in total. FOUNDATION_ALLOW_DOWNLOAD=1 in this process's environment
# is the only way to let a worker reach the hub; no scheduled run sets it.
# The worker's first reply names the revision it loaded, logged once per
# start. See the header of src/foundation/chronos_forecast.py.
#
# WHY THERE IS A PRECOMPUTE MODE. The meta-learner's training table is
# collected by src/Backtester.py, which forks a pool of workers and shares
# the model objects copy-on-write. A forked child must never talk to the
# parent's worker (both would write into the same pipe) and must never start
# one of its own (fifteen children x ~0.9 GB is how a 16 GB box dies), so the
# parent computes every day it will need up front, closes the worker, and
# switches to cache-only: the children then read the inherited dictionary and
# start nothing. The PID guard below is the belt to that braces.
#
# HOW A GAME IS READ (decision of 2026-12-22, second code audit). A forecast
# is a quantile curve of the next value, and reading label masses off that
# curve (src/foundation/quantile_labels.py) assumes the labels are ordered
# values. Two kinds of series are not, and were read that way until that day:
#
#   * a CATEGORY - a digit of pick3 or Joker+, a return bin of a market game,
#     the zodiac sign, a lone special number (EuroDreams' dream number,
#     Vikinglotto's viking). The ticket was an artefact of the read-out:
#     Chronos could only play 0, 1, 8 or 9 on pick3 and the share games (159
#     of 159 production picks), TimesFM mostly 3, 4 or 9, and a planted hot
#     digit in the middle of the range was read as its neighbour. A category
#     is now read through INDICATORS: per slot, one 0/1 series per label
#     ("the slot held this label"), all in one request, each forecast turned
#     into its mean; the slot's distribution is those means normalized and
#     the ticket takes the largest. Every label is read by the same rule.
#   * "is this number in the draw" on a SORTED SET game. The per-position
#     series there are order statistics, genuinely ordered, and the ticket
#     still comes from them (read it against the OrderStatistics Baseline).
#     But the per-number score was those per-position masses summed, and the
#     continuous read hands the first and the last label of the range extra
#     mass from every edge slot (keno, measured 2026-12-22 on the real
#     history: 0.35 on number 1 and 0.33 on 70 with Chronos, 0.39 and 0.41
#     with TimesFM, where every number's true share is 20/70 = 0.286) - so
#     the keno subsets, the stored most-probable-first order and the
#     meta-learner's column all leaned on 1 and 70 (production keno day
#     files of 10 Oct - 21 Dec 2026: 70 in 70 of 70 Chronos subsets of every
#     size and 1 in 61-68 of 70; TimesFM 1 in 70 of 70 and 70 in 63 of 70).
#     The per-number score is now read through INCLUSION indicators - one
#     0/1 series per number, "the number was drawn" - and normalized (same
#     history, new read: 0.29 on 1 and 0.28 on 70 with Chronos, 0.28 and
#     0.29 with TimesFM).
#
# What it costs: labels x slots series per day-slice instead of one per slot
# (pick3 30, Joker+ 60 + 12, a market game 50), and on a set game one more
# request of one series per number (keno 70, lotto 45).
# SERIES BREAK, 2026-12-22: the foundation rows' tickets on the positional
# and market games, their special numbers, the keno subsets, and both rows'
# meta-learner columns (score_positions on the positional games,
# score_numbers on the set games) are other numbers from that day on. A
# cached meta table and a meta-learner trained before it hold the old read.

import atexit
import ctypes
import json
import os
import signal
import subprocess
import sys
import threading

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, os.pardir))
if current_dir not in sys.path:
    sys.path.append(current_dir)

from Helpers import Helpers
# what a data folder holds, as one short text (2027-01-02): part of a forecast's key, see _cache_key. The rule is
# written once, beside the boosting rows' fit cache, which it was written for first.
from BoostingBase import data_fingerprint

helpers = Helpers()

WORKER_DIR = os.path.join(current_dir, "foundation")
LIBS = os.environ.get("FOUNDATION_LIBS", "/root/.foundation-libs")


def _die_with_parent():
    """
    PR_SET_PDEATHSIG: the worker gets SIGTERM the moment its parent dies.
    The history rebuild runs the statistical step in a pool of spawned
    processes, each of which would otherwise leave a ~0.4 GB forecasting
    worker behind when it exits - eight of those on a 16 GB box next to
    TensorFlow is how a machine runs out of memory quietly. The same guard
    src/HyperoptRunner.py uses for its trial processes.
    """
    try:
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)
    except Exception:
        pass


class FoundationModel:
    # Identity by attribute, not by isinstance: src/ modules here are imported
    # both as `src.X` (Predictor.py, ModelFactory.py) and as `X` (the sibling
    # imports inside src/), so the interpreter holds two distinct copies of
    # this class and isinstance() silently answers False across them.
    IS_FOUNDATION_MODEL = True

    # --- what a subclass defines --------------------------------------------
    WORKER_SCRIPT = None          # file name inside src/foundation/
    NAME = "Foundation Model"     # for log lines
    WORKER_ENV = {}               # extra environment for the worker
    PASSTHROUGH_ENV = ()          # env names copied through when set

    def __init__(self):
        self.dataPath = ""
        self.modelPath = ""
        self.recent_draws = 512          # context handed to the model
        self.quantiles = 199             # resolution of the forecast distribution
        self.startup_timeout = 300       # the model load, from the local cache (no download since 18 Dec 2026)
        self.request_timeout = 120
        self.sorted_prediction = True    # set games are played as a sorted ticket
        self.min_number = None
        self.max_number = None
        self._worker = None
        self._lock = threading.Lock()
        self._unavailable = None         # reason, once known
        self.revision = None             # the weights' revision, as the running worker reported it
        self._cache = {}
        self._cache_only = False         # precomputed: never start a worker
        self._said_changed = False       # the one line about a data folder that changed under a precomputed cache
        self._owner_pid = os.getpid()    # who owns the worker handle
        self._creator_pid = os.getpid()  # who built this object
        # Belt and braces next to PR_SET_PDEATHSIG: a clean interpreter exit
        # closes the worker instead of relying on the signal.
        atexit.register(self.close)

    # --- configuration (same shape as the statistical models) ---------------
    def setDataPath(self, dataPath): self.dataPath = dataPath
    def setModelPath(self, modelPath): self.modelPath = modelPath

    def setRecentDraws(self, n):
        n = max(8, int(n))
        # The worker took the context it was started with as its limit
        # (FOUNDATION_CONTEXT) and would cut a longer window down to it
        # without a word: a new context starts a new worker (2026-12-22, the
        # context is part of the cache key since that day - see _cache_key).
        if n != self.recent_draws and self._worker is not None:
            self.close()
        self.recent_draws = n

    def setQuantiles(self, n): self.quantiles = max(9, int(n))
    def setRequestTimeout(self, seconds): self.request_timeout = max(5, int(seconds))
    def setSortedPrediction(self, use): self.sorted_prediction = bool(use)

    def setGameRange(self, min_number, max_number):
        self.min_number = int(min_number)
        self.max_number = int(max_number)

    def clear(self):
        # A precomputed cache is the model: dropping it in cache-only mode
        # would silently turn every score into "no signal" for the rest of
        # the run, with no worker left to recompute it.
        if not self._cache_only:
            self._cache = {}

    @classmethod
    def worker_path(cls):
        return os.path.join(WORKER_DIR, cls.WORKER_SCRIPT)

    @classmethod
    def installed(cls):
        """
        Cheap, no-side-effect answer to "could this model run here at all?" -
        used by src/ModelFactory.py to decide whether the meta-learner gets a
        column for it, which must not depend on a worker starting.
        """
        return os.path.isdir(LIBS) and os.path.isfile(cls.worker_path())

    # --- the worker ----------------------------------------------------------
    def available(self):
        return self._unavailable is None

    def _start_worker(self):
        if self._worker is not None and self._worker.poll() is None:
            return self._worker
        # A model built in another process and reached here has been carried
        # across a fork - src/Backtester.py's pool is the case that matters.
        # Starting a worker per child is how fifteen of them each take
        # 0.8-2.8 GB, so this refuses instead, and says what to do about it.
        # The only supported way to use a foundation model inside that pool
        # is ModelFactory.prepare_foundation_scores before the fork.
        if os.getpid() != self._creator_pid:
            self._unavailable = (f"{self.NAME} was carried into another process (pid {os.getpid()}) without "
                                 f"being precomputed - call ModelFactory.prepare_foundation_scores "
                                 f"before the backtest forks")
            return None
        if not os.path.isdir(LIBS):
            self._unavailable = (f"the foundation libraries are not installed at {LIBS} - "
                                 f"see docs/models.md 'Foundation models'")
            return None
        env = {
            "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
            "HOME": os.environ.get("HOME", "/root"),
            "PYTHONPATH": LIBS,
            "PYTHONUNBUFFERED": "1",
            "FOUNDATION_LIBS": LIBS,
            "FOUNDATION_CONTEXT": str(self.recent_draws),
            # The 6 GB card is TensorFlow's; these models are small and run on
            # the CPU in a fraction of a second.
            "CUDA_VISIBLE_DEVICES": "",
            "HF_HUB_DISABLE_TELEMETRY": "1",
        }
        env.update(self.WORKER_ENV)
        for name in ("HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_OFFLINE", "HF_HUB_OFFLINE") + tuple(self.PASSTHROUGH_ENV):
            if os.environ.get(name):
                env[name] = os.environ[name]
        # Local cache only (18 Dec 2026): the hub is offline for the worker
        # whatever this process's environment says, unless the one explicit
        # switch came through a subclass's PASSTHROUGH_ENV. The worker script
        # applies the same rule itself, so a direct call is offline too.
        if env.get("FOUNDATION_ALLOW_DOWNLOAD") != "1":
            env.pop("FOUNDATION_ALLOW_DOWNLOAD", None)
            env["HF_HUB_OFFLINE"] = "1"
            env["TRANSFORMERS_OFFLINE"] = "1"
        try:
            worker = subprocess.Popen(
                [sys.executable, self.worker_path(), "--warm"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                env=env, text=True, bufsize=1, preexec_fn=_die_with_parent)
        except Exception as exc:
            self._unavailable = f"could not start the {self.NAME} worker: {exc}"
            return None

        ready = self._read_line(worker, self.startup_timeout)
        if not ready or not ready.get("ok"):
            self._unavailable = f"the {self.NAME} worker did not start: {(ready or {}).get('error', 'no reply')}"
            try:
                worker.kill()
            except Exception:
                pass
            return None
        self._worker = worker
        self._owner_pid = os.getpid()
        # Once per start: which weights this worker forecasts with. The line
        # is the worker's own - the pinned revision, or the fallback to the
        # cache's main with the revision it found there.
        self.revision = ready.get("revision")
        if ready.get("line"):
            print(f"{self.NAME}: {ready['line']}")
        return worker

    @staticmethod
    def _read_line(worker, timeout):
        """One JSON reply, or None when the worker is silent for too long."""
        result = {}

        def read():
            try:
                result["line"] = worker.stdout.readline()
            except Exception as exc:
                result["error"] = str(exc)

        thread = threading.Thread(target=read, daemon=True)
        thread.start()
        thread.join(timeout)
        if thread.is_alive() or not result.get("line"):
            return None
        try:
            return json.loads(result["line"])
        except json.JSONDecodeError:
            return None

    def _ask(self, series, labels, read="labels"):
        """
        One forecast request; None (and this model disabled) on any failure.
        read "labels": a probability per label and series, off the quantile
        curve (reply["scores"]). read "mean": the mean of each forecast, for
        0/1 indicator series (reply["means"]) - see HOW A GAME IS READ.
        """
        with self._lock:
            if self._unavailable is not None:
                return None
            # Inherited by fork: the handle in this object belongs to the
            # parent process. Writing to it here would interleave two
            # conversations in one pipe and corrupt both.
            if self._worker is not None and os.getpid() != self._owner_pid:
                self._worker = None
            if self._cache_only:
                self._unavailable = (f"{self.NAME} is running from a precomputed cache and was asked for "
                                     f"a day that is not in it")
                return None
            worker = self._start_worker()
            if worker is None:
                print(f"{self.NAME} unavailable: {self._unavailable}")
                return None
            request = {"series": series, "labels": labels, "quantiles": self.quantiles}
            if read != "labels":
                request["read"] = read
            try:
                worker.stdin.write(json.dumps(request) + "\n")
                worker.stdin.flush()
            except Exception as exc:
                self._unavailable = f"the {self.NAME} worker stopped accepting requests: {exc}"
                return None
            reply = self._read_line(worker, self.request_timeout)
            if reply is None:
                self._unavailable = f"the {self.NAME} worker did not answer within {self.request_timeout}s"
                self.close()
                return None
            if not reply.get("ok"):
                print(f"{self.NAME} could not forecast: {reply.get('error')}")
                return None
            return reply

    def close(self):
        # Closing re-arms the model. _unavailable is a per-worker verdict (a
        # timeout, a crashed start), not a permanent one: left set, a single
        # transient failure on the first game would silently drop the row for
        # every later game of the same run, since Predictor closes between
        # games. The refusals that MUST stay permanent - missing libraries, a
        # model carried across a fork, cache-only mode - are re-checked on
        # every call anyway.
        self._unavailable = None
        worker, self._worker = self._worker, None
        if worker is None or os.getpid() != self._owner_pid:
            return                       # not ours to close (inherited by fork)
        try:
            worker.stdin.close()
        except Exception:
            pass
        try:
            worker.wait(timeout=5)
        except Exception:
            try:
                worker.kill()
            except Exception:
                pass

    # --- scores ---------------------------------------------------------------
    def _labels(self, numbers):
        if self.min_number is not None and self.max_number is not None:
            return list(range(self.min_number, self.max_number + 1))
        values = [int(v) for draw in numbers for v in draw]
        return list(range(min(values), max(values) + 1)) if values else []

    def _cache_key(self, skipRows, skipLastColumns, specialColumnCount):
        """
        What one forecast depends on. The data path and the context are part
        of it since 2026-12-22: the key was the three numbers alone, lotto,
        eurodreams, vikinglotto and Joker+ all ask for (k, 1, 0), and a model
        that had forecast one game answered the next one with the first
        game's scores whenever nobody cleared it in between (reproduced:
        eurodreams received lotto's 45 labels). precompute() and its callers
        keep handing the three numbers; the rest is added here.

        The last element is the data folder's content (BoostingBase's
        data_fingerprint, 2027-01-02). Until that day the path stood for the
        draws: a model that lived through a change of the folder - a file
        that grew, a second history written to the same path - answered with
        the forecast of what the folder held before. One process per day and
        a precomputed table read while the folder stands still never met it;
        a harness that walks several origins or histories in one process
        does. The read is 0.1-1 ms on the production folders.
        """
        return (os.path.normpath(str(self.dataPath)), self.recent_draws, skipRows, skipLastColumns, specialColumnCount,
                data_fingerprint(self.dataPath))

    def _categorical(self, positions):
        """
        True when the loaded columns are categories, read through indicator
        series (see HOW A GAME IS READ): every column of a positional game -
        digits, return bins, the zodiac sign - and a lone column of any game,
        which has no order statistic to be (a single special number).
        """
        return bool(helpers.is_positional_game(self.dataPath)) or positions == 1

    @staticmethod
    def _normalized(labels, masses):
        """{label: share} of non-negative masses; uniform when they carry nothing."""
        masses = [max(0.0, float(mass)) for mass in masses]
        total = sum(masses)
        if total <= 0:
            return {label: 1.0 / len(labels) for label in labels}
        return {label: mass / total for label, mass in zip(labels, masses)}

    def _ask_means(self, series):
        """The mean of the forecast of each 0/1 indicator series, or None when the worker could not give them."""
        reply = self._ask(series, [], read="mean")
        if reply is None:
            return None
        means = reply.get("means")
        if not isinstance(means, list) or len(means) != len(series):
            print(f"{self.NAME} could not forecast: {len(series)} indicator series asked, "
                  f"{len(means) if isinstance(means, list) else 'no'} means returned")
            return None
        return means

    def _read(self, skipRows, skipLastColumns, specialColumnCount):
        """
        (slots, numbers) for one point in time. slots: one {label:
        probability} per loaded column. numbers: the per-number score of a
        sorted set game, {label: share}, read through inclusion indicators;
        None where the per-number score is the slots pooled (the categorical
        reads). ([], None) when there is nothing to forecast from or the
        worker could not answer: a day is read whole or not at all, so a row
        never gets its ticket from one read and its ranking from nothing.
        """
        _, _, _, _, _, numbers, _, _ = helpers.load_data(
            self.dataPath, skipRows=skipRows, skipLastColumns=skipLastColumns,
            specialColumnCount=specialColumnCount)
        numbers = [[int(value) for value in draw] for draw in numbers]
        if len(numbers) < 8 or not numbers[-1]:
            return [], None

        positions = len(numbers[-1])
        window = numbers[-self.recent_draws:]
        columns = [[draw[pos] for draw in window if len(draw) > pos] for pos in range(positions)]
        labels = self._labels(window)
        if not labels:
            return [], None

        if self._categorical(positions):
            # Per slot, one indicator series per label, all in one request.
            means = self._ask_means([[1 if value == label else 0 for value in column]
                                     for column in columns for label in labels])
            if means is None:
                return [], None
            width = len(labels)
            return [self._normalized(labels, means[slot * width:(slot + 1) * width]) for slot in range(positions)], None

        # A sorted set game: the positions are order statistics, read off the
        # quantile curve as ordered values, and they make the ticket.
        reply = self._ask([[float(value) for value in column] for column in columns], labels)
        if reply is None:
            return [], None
        # The worker rounds its masses to keep the reply small, so each slot
        # is renormalized here: consumers may rely on a slot being a
        # distribution, and "sums to one" should not depend on the transport.
        slots = []
        for slot in reply["scores"]:
            parsed = {int(label): float(mass) for label, mass in slot.items()}
            total = sum(parsed.values())
            slots.append({label: mass / total for label, mass in parsed.items()} if total > 0
                         else {label: 1.0 / len(parsed) for label in parsed})

        # "Is this number in the draw": one inclusion indicator per number.
        drawn = [set(draw) for draw in window]
        means = self._ask_means([[1 if label in draw else 0 for draw in drawn] for label in labels])
        if means is None:
            return [], None
        return slots, self._normalized(labels, means)

    def _forecast(self, skipRows=0, skipLastColumns=0, specialColumnCount=0, _key=None):
        """
        Per-position label distributions for one point in time, cached per
        (data path, context, skipRows, skipLastColumns, specialColumnCount,
        the data folder's content - _cache_key)
        so run() and the two score_* methods share the day's requests - and
        so a precomputed run can answer from the same dictionary without a
        worker at all. A sorted set game's per-number scores are cached
        beside them, under ("numbers",) + the same key. `_key` is that key
        when the caller made it already (score_numbers: one reading of the
        data folder for the slots and the per-number scores).
        """
        key = self._cache_key(skipRows, skipLastColumns, specialColumnCount) if _key is None else _key
        if key in self._cache:
            return self._cache[key]
        if self._cache_only:
            # a day nobody precomputed: no signal, no spawn. When the day was precomputed and the folder holds other
            # bytes now (2027-01-02), that is said once: every later day would be silent "no signal" otherwise.
            if not self._said_changed and any(isinstance(held, tuple) and len(held) == len(key) and held[:-1] == key[:-1]
                                              for held in self._cache):
                self._said_changed = True
                print(f"{self.NAME}: the data folder {key[0]} changed since its forecasts were precomputed - they are of "
                      f"other draws and are not used: no scores from this row until it is precomputed again")
            return []

        slots, numbers = self._read(skipRows, skipLastColumns, specialColumnCount)
        self._cache[key] = slots
        self._cache[("numbers",) + key] = numbers
        return slots

    def precompute(self, keys, label=None):
        """
        Fill the cache for every (skipRows, skipLastColumns, specialColumnCount)
        the caller will ask for, then close the worker and refuse to start
        another. This is what makes the model usable inside src/Backtester.py's
        forked pool - see the header. Returns the number of days that produced
        scores. The keys are for the data path and the context set on the
        model NOW (_cache_key): set both before this call, as every caller
        does, and leave them alone after it.
        """
        done = 0
        failed = 0
        try:
            for index, key in enumerate(keys):
                # One unusable day must not cost the game its whole table.
                # src/Backtester.py already tolerates exactly this per model
                # per day (it records a *_error and moves on), and the first
                # key is the likeliest to raise: when the window covers the
                # whole history, skipRows equals the row count and
                # Helpers.load_data is handed an empty slice.
                try:
                    if self._forecast(*key):
                        done += 1
                except Exception as exc:
                    failed += 1
                    if failed == 1:
                        print(f"{self.NAME}: no forecast for day-slice {key} ({type(exc).__name__}: {exc}) - "
                              f"that day gets no scores, the rest continue")
                if label and index and index % 50 == 0:
                    print(f"  {label}: {index}/{len(keys)} days forecast")
        finally:
            # Whatever happened, the worker must not survive into the caller's
            # next game and its fork pool: 0.8-2.8 GB held for the rest of a
            # run is exactly what this method exists to prevent.
            self.close()
            self._cache_only = True
        if failed:
            print(f"{self.NAME}: {failed} of {len(keys)} day-slices produced no scores")
        return done

    def score_positions(self, skipRows=0, skipLastColumns=0, specialColumnCount=0):
        """
        One {value: probability} dict per drawn position, in drawn order - the
        feature the positional meta-learner consumes. [] when the model could
        not be reached, which the consumers already treat as "no signal".
        """
        return self._forecast(skipRows, skipLastColumns, specialColumnCount)

    def score_numbers(self, skipRows=0, skipLastColumns=0, specialColumnCount=0):
        """
        Per-number score, normalized; {} when unavailable. On a sorted set
        game: the forecast of each number's inclusion indicator ("the number
        was drawn"), since 2026-12-22 - until then the per-position
        distributions pooled, which leaned on the first and the last number
        of the range (see HOW A GAME IS READ). On the categorical reads (a
        positional game, a lone special number): the slots pooled, as before.
        """
        key = self._cache_key(skipRows, skipLastColumns, specialColumnCount)
        slots = self._forecast(skipRows, skipLastColumns, specialColumnCount, _key=key)
        if not slots:
            return {}
        numbers = self._cache.get(("numbers",) + key)
        if numbers is not None:
            return dict(numbers)
        pooled = {}
        for slot in slots:
            for value, mass in slot.items():
                pooled[value] = pooled.get(value, 0.0) + mass
        total = sum(pooled.values())
        return {value: mass / total for value, mass in pooled.items()} if total else {}

    # --- ticket ----------------------------------------------------------------
    @staticmethod
    def _tie_break(slot):
        """
        Sort key for one slot: most likely first, and among EXACT ties the
        value closest to the slot's own mean. Ties are not rare on a sorted
        set game - a quantile curve read as a piecewise-linear CDF is flat
        across whole stretches of labels - and "first wins" over ascending
        values makes every one of them resolve to the lowest label, a
        measured downward bias of about 0.8 of a label. The mean is the only
        thing the distribution says about where the tie sits. (A slot read
        through indicators ties only when two forecast means are equal to
        nine decimals - in practice between labels that never came up in the
        window, at the bottom of the slot.)
        """
        centre = sum(value * mass for value, mass in slot.items())
        return lambda value: (-slot[value], abs(value - centre), value)

    def _positional_ticket(self, slots):
        """Positional games: the most likely value per slot, in drawn order, duplicates allowed."""
        return [min(slot, key=self._tie_break(slot)) for slot in slots]

    def _set_ticket(self, slots):
        """
        Set games: one distinct number per position, kept ascending. The
        per-position forecasts are order statistics, so taking each slot's
        best value in turn - skipping anything already used or below the
        previous pick - respects that structure instead of flattening it into
        one pooled top-N.
        """
        ticket = []
        used = set()
        for slot in slots:
            candidates = sorted(slot, key=self._tie_break(slot))
            choice = next((value for value in candidates if value not in used and (not ticket or value > ticket[-1])), None)
            if choice is None:
                choice = next((value for value in candidates if value not in used), None)
            if choice is None:
                continue
            ticket.append(choice)
            used.add(choice)
        return sorted(ticket) if self.sorted_prediction else ticket

    def generate_best_subset(self, predicted_numbers, nSubset):
        """The nSubset highest-scoring numbers of an already-built ticket (Keno)."""
        pooled = self.score_numbers()
        ranked = sorted(predicted_numbers, key=lambda value: (-pooled.get(int(value), 0.0), int(value)))
        return sorted(int(value) for value in ranked[:nSubset])

    def run(self, generateSubsets=[], skipRows=0, skipLastColumns=0, specialColumnCount=0):
        """
        Same contract as the statistical models: (prediction, subsets).
        An empty prediction means the model could not be reached - callers
        already skip a model that returns nothing.
        """
        slots = self._forecast(skipRows, skipLastColumns, specialColumnCount)
        if not slots:
            return [], {}

        positional = helpers.is_positional_game(self.dataPath)
        prediction = self._positional_ticket(slots) if positional else self._set_ticket(slots)

        subsets = {}
        if generateSubsets and prediction:
            pooled = self.score_numbers(skipRows, skipLastColumns, specialColumnCount)
            for size in generateSubsets:
                ranked = sorted(prediction, key=lambda value: (-pooled.get(int(value), 0.0), int(value)))
                subsets[size] = sorted(int(value) for value in ranked[:size])
        return prediction, subsets


# --- checks -------------------------------------------------------------------
#   python3 src/FoundationModel.py --self-check              no worker, no libraries: a stub answers (the test chain)
#   python3 src/FoundationModel.py --worker-check [chronos|timesfm|both] [--quick]
#                                                            the real worker, offline, CPU: minutes, by hand
#   python3 src/FoundationModel.py [game]                    the fork check, with the real Chronos worker

def _write_history(folder, draws, header=None):
    """One year file per calendar year of a synthetic history, oldest draw first, in the games' own layout."""
    import datetime
    os.makedirs(folder, exist_ok=True)
    game = os.path.basename(folder)
    day = datetime.date(2021, 1, 1)
    by_year = {}
    for draw in draws:
        by_year.setdefault(day.year, []).append(f"{day.isoformat()};" + ";".join(str(int(value)) for value in draw))
        day += datetime.timedelta(days=1)
    width = len(draws[0])
    header = header or ("Datum;" + ";".join(f"Nummer {index + 1}" for index in range(width)))
    for year, lines in by_year.items():
        with open(os.path.join(folder, f"{game}-gamedata-NL-{year}.csv"), "w", encoding="utf-8") as handle:
            handle.write(header + "\n" + "\n".join(reversed(lines)) + "\n")      # newest first, as the real files


def _planted(rng, size, labels, hot, share):
    """`size` values of `labels`, `hot` drawn with probability `share` and the others evenly."""
    weights = [share if label == hot else (1.0 - share) / (len(labels) - 1) for label in labels]
    return rng.choices(labels, weights=weights, k=size)


def _set_draws(rng, count, highest, drawn, hot=None, weight=1.0):
    """`count` sorted draws of `drawn` distinct numbers of 1..highest; `hot` is `weight` times as likely as another."""
    numbers = list(range(1, highest + 1))
    draws = []
    for _ in range(count):
        pool, draw = list(numbers), []
        for _ in range(drawn):
            pick = rng.choices(pool, weights=[weight if number == hot else 1.0 for number in pool], k=1)[0]
            pool.remove(pick)
            draw.append(pick)
        draws.append(sorted(draw))
    return draws


def _chi_square(counts):
    expected = sum(counts) / len(counts)
    return sum((count - expected) ** 2 / expected for count in counts)


# Chi-square, 9 degrees of freedom, upper 0.001 point: ten digits spread evenly are refused above it.
CHI2_9_AT_001 = 27.877


def _self_check():
    """
    python3 src/FoundationModel.py --self-check

    The plumbing, with a stub in the worker's place (no libraries, no weights, no worker process). What the stub
    is asked is the test: a category must reach the worker as 0/1 indicator series in the mean read, a sorted set
    game as its positions in the label read plus one inclusion indicator per number, and one game's forecast must
    never answer another game's question. The models themselves are measured by --worker-check.
    """
    import contextlib
    import io
    import random
    import tempfile

    import numpy as np

    if WORKER_DIR not in sys.path:
        sys.path.insert(0, WORKER_DIR)
    from quantile_labels import label_probabilities, levels_within

    levels = levels_within(199, 0.01, 0.99)

    class Stub(FoundationModel):
        NAME = "Stub Model"

        def __init__(self):
            super().__init__()
            self.asked = []
            self.fail_read = None

        def _ask(self, series, labels, read="labels"):
            self.asked.append({"path": self.dataPath, "read": read, "series": len(series), "labels": list(labels),
                               "binary": all(value in (0, 1) for one in series for value in one),
                               "length": max(len(one) for one in series)})
            if read == self.fail_read:
                return None
            if read == "mean":
                # what a forecaster of a 0/1 series should say: how often it was 1
                return {"means": [sum(one) / len(one) for one in series]}
            # an ordered series: its own quantiles, read by the workers' label read
            return {"scores": [label_probabilities(np.quantile(np.asarray(one, dtype=float), levels), levels, labels)
                               for one in series]}

    rng = random.Random(20261222)
    digits = list(range(10))
    with tempfile.TemporaryDirectory() as root:
        # --- 1. a positional game is read through indicators, per slot, and every digit can be played --------------
        played = [0] * 10
        for hot in digits:
            hots = [hot, (hot + 3) % 10, (hot + 7) % 10]
            folder = os.path.join(root, f"planted{hot}", "pick3")
            columns = [_planted(rng, 300, digits, slot_hot, 0.3) for slot_hot in hots]
            _write_history(folder, list(zip(*columns)))
            model = Stub()
            model.setDataPath(folder)
            model.setSortedPrediction(False)
            ticket, subsets = model.run()
            assert [a["read"] for a in model.asked] == ["mean"], \
                f"a positional game must be read through indicator series in one request, asked: {model.asked}"
            asked = model.asked[0]
            assert asked["binary"] and asked["series"] == 3 * 10 and asked["length"] == 300, asked
            assert ticket == hots and subsets == {}, f"digits planted at 30% in the three slots {hots}, ticket {ticket}"
            slots = model.score_positions()
            assert len(slots) == 3 and all(sorted(slot) == digits and abs(sum(slot.values()) - 1.0) < 1e-9 for slot in slots)
            assert all(abs(slot[slot_hot] - columns[index].count(slot_hot) / 300) < 1e-9
                       for index, (slot, slot_hot) in enumerate(zip(slots, hots))), "a slot is its indicators' means, normalized"
            pooled = model.score_numbers()
            assert abs(sum(pooled.values()) - 1.0) < 1e-9 and len(model.asked) == 1, "the pooled score is the same request"
            for digit in ticket:
                played[digit] += 1
        assert all(played), f"every digit 0-9 must be playable, played {played}"

        # fair digits: the largest indicator mean is spread over all ten digits
        fair = [0] * 10
        for index in range(70):
            folder = os.path.join(root, f"fair{index}", "pick3")
            _write_history(folder, [[rng.randrange(10) for _ in range(3)] for _ in range(120)])
            model = Stub()
            model.setDataPath(folder)
            for digit in model.run()[0]:
                fair[digit] += 1
        assert all(fair) and _chi_square(fair) < CHI2_9_AT_001, f"fair digits, picks per digit {fair}"

        # a market game is positional too (instrument = slot, return bin = label)
        folder = os.path.join(root, "market", "sharesweek")
        columns = [_planted(rng, 200, digits, slot_hot, 0.3) for slot_hot in (2, 7, 5, 0, 9)]
        _write_history(folder, list(zip(*columns)))
        model = Stub()
        model.setDataPath(folder)
        assert model.run()[0] == [2, 7, 5, 0, 9] and model.asked[0]["read"] == "mean" and model.asked[0]["series"] == 50, model.asked

        # --- 2. a sorted set game: positions in the label read (the ticket), inclusion indicators (the ranking) -----
        lotto = os.path.join(root, "set", "lotto")
        draws = _set_draws(rng, 400, 45, 6, hot=23, weight=3.0)
        bonus = [rng.choice([n for n in range(1, 46) if n not in draw]) for draw in draws]
        _write_history(lotto, [draw + [extra] for draw, extra in zip(draws, bonus)],
                       header="Datum;" + ";".join(f"Nummer {i + 1}" for i in range(6)) + ";Bonus")
        model = Stub()
        model.setDataPath(lotto)
        ticket, subsets = model.run(generateSubsets=[2], skipLastColumns=1)
        assert [(a["read"], a["series"], a["binary"]) for a in model.asked] == [("labels", 6, False), ("mean", 45, True)], \
            f"a set game: six positions in the label read, then one inclusion indicator per number, asked: {model.asked}"
        assert len(ticket) == 6 and ticket == sorted(set(ticket)), f"the ticket: six distinct numbers, ascending ({ticket})"
        scores = model.score_numbers(skipLastColumns=1)
        share = {number: sum(number in draw for draw in draws) for number in range(1, 46)}
        assert sorted(scores) == list(range(1, 46)) and abs(sum(scores.values()) - 1.0) < 1e-9
        assert all(abs(scores[number] - share[number] / sum(share.values())) < 1e-9 for number in scores), \
            "the per-number score is the inclusion indicators' means, normalized - not the positions pooled"
        assert max(scores, key=scores.get) == 23, "the number drawn three times as often leads the ranking"
        assert subsets[2] == sorted(sorted(ticket, key=lambda number: (-scores[number], number))[:2]), \
            "a subset holds the ticket's numbers with the highest inclusion score"
        assert len(model.asked) == 2, "run() and score_numbers() share the day's two requests"

        # the lone special number of a set game is a category: indicators, and the planted label is played
        dreams = os.path.join(root, "set", "eurodreams")
        mains = _set_draws(rng, 300, 40, 6)
        special = _planted(rng, 300, [1, 2, 3, 4, 5], 3, 0.4)
        _write_history(dreams, [draw + [dream] for draw, dream in zip(mains, special)],
                       header="Datum;" + ";".join(f"Nummer {i + 1}" for i in range(6)) + ";DreamNumber")
        model = Stub()
        model.setDataPath(dreams)
        ticket, _ = model.run(specialColumnCount=1)
        assert ticket == [3] and [(a["read"], a["series"], a["binary"]) for a in model.asked] == [("mean", 5, True)], \
            f"a lone special number is read through its five indicators, ticket {ticket}, asked {model.asked}"

        # a day is read whole or not at all: no ticket from one read with a ranking from nothing
        model = Stub()
        model.setDataPath(lotto)
        model.fail_read = "mean"
        assert model.run(generateSubsets=[2], skipLastColumns=1) == ([], {}) and model.score_numbers(skipLastColumns=1) == {}

        # --- 3. the cache: one game never answers for another, nor one context for another -------------------------
        model = Stub()
        model.setDataPath(lotto)
        first = model.score_numbers(0, 1, 0)
        model.setDataPath(dreams)
        second = model.score_numbers(0, 1, 0)
        asked_paths = [a["path"] for a in model.asked]
        assert asked_paths.count(dreams) == 2 and asked_paths.count(lotto) == 2, \
            f"the second game must be forecast itself, the worker was asked for {asked_paths}"
        assert max(first) == 45 and max(second) <= 40, f"eurodreams answered with labels up to {max(second)}"
        before = len(model.asked)
        model.setDataPath(lotto)
        assert model.score_numbers(0, 1, 0) == first and len(model.asked) == before, "back on the first game: its own cached scores"
        model.setDataPath(lotto + os.sep)
        assert model.score_numbers(0, 1, 0) == first and len(model.asked) == before, "the same folder written another way is the same key"
        model.setRecentDraws(64)
        shorter = model.score_numbers(0, 1, 0)
        assert len(model.asked) == before + 2 and model.asked[-1]["length"] == 64 and shorter != first, \
            "another context is another forecast"
        model.setRecentDraws(512)
        assert model.score_numbers(0, 1, 0) == first and len(model.asked) == before + 2
        model.clear()
        model.score_numbers(0, 1, 0)
        assert len(model.asked) == before + 4, "clear() drops the cache"

        # precomputed: the keys stay the three numbers, a forked child's question is answered from the dictionary,
        # and another game's question is answered with nothing rather than with this game's scores
        model = Stub()
        model.setDataPath(lotto)
        assert model.precompute([(1, 1, 0), (2, 1, 0)]) == 2 and model._cache_only
        asked = len(model.asked)
        assert model.score_numbers(1, 1, 0) and model.score_positions(2, 1, 0) and model.run(skipRows=1, skipLastColumns=1)[0]
        model.clear()
        assert model.score_numbers(2, 1, 0), "clear() keeps a precomputed cache"
        model.setDataPath(dreams)
        assert model.score_numbers(1, 1, 0) == {} and model.score_positions(1, 1, 0) == [] and len(model.asked) == asked, \
            "cache-only: another game gets no scores and the worker is not asked"

        # --- 3b. a forecast knows which draws it was made from (2027-01-02, the folder's content in the key) ----------
        #     two pick3 histories on one calendar, written to the same path one after the other, and a file that grows
        same_path = os.path.join(root, "one-calendar", "pick3")
        first_history = list(zip(*[_planted(rng, 300, digits, hot, 0.5) for hot in (1, 4, 6)]))
        second_history = list(zip(*[_planted(rng, 300, digits, hot, 0.5) for hot in (8, 2, 9)]))

        def fresh_ticket():
            model = Stub()
            model.setDataPath(same_path)
            model.setSortedPrediction(False)
            return model.run()[0]

        _write_history(same_path, first_history)
        model = Stub()
        model.setDataPath(same_path)
        model.setSortedPrediction(False)
        ticket = model.run()[0]
        asked = len(model.asked)
        assert ticket == [1, 4, 6] and model.run()[0] == ticket and model.score_positions() and len(model.asked) == asked, \
            "one day asked three times: one request"
        _write_history(same_path, first_history)
        assert model.run()[0] == ticket and len(model.asked) == asked, "the same draws written again: the cached forecast"
        _write_history(same_path, second_history)
        other = model.run()[0]
        assert other == [8, 2, 9] == fresh_ticket() and len(model.asked) == asked + 1, \
            f"another history on the same calendar is forecast itself, the same instance played {other}"
        _write_history(same_path, first_history)
        assert model.run()[0] == ticket and len(model.asked) == asked + 1, "the first history back: its own forecast, still held"
        _write_history(same_path, list(first_history) + list(second_history[:200]))
        grown = model.run()[0]
        assert grown == fresh_ticket() and len(model.asked) == asked + 2, "the file grew: forecast again, as a fresh instance does"
        #     the control: the key of before that day (no content in it) answers with the first history's forecast
        reading = data_fingerprint
        try:
            globals()["data_fingerprint"] = lambda folder: None
            _write_history(same_path, first_history)
            stale = Stub()
            stale.setDataPath(same_path)
            stale.setSortedPrediction(False)
            stale.run()
            _write_history(same_path, second_history)
            assert stale.run()[0] == [1, 4, 6] and len(stale.asked) == 1, "the control: without the content the old forecast is served"
        finally:
            globals()["data_fingerprint"] = reading
        #     precomputed: the folder changed under it - no scores (never the other history's), said once; the old
        #     bytes back, the precomputed forecasts answer again
        _write_history(same_path, first_history)
        model = Stub()
        model.setDataPath(same_path)
        model.setSortedPrediction(False)
        assert model.precompute([(0, 0, 0), (1, 0, 0)]) == 2
        asked = len(model.asked)
        _write_history(same_path, second_history)
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            assert model.score_positions(0, 0, 0) == [] and model.score_numbers(1, 0, 0) == {} and model.run()[0] == []
            assert model.score_positions(5, 0, 0) == [], "a day nobody precomputed: nothing, and nothing said about it"
        assert said.getvalue().count("changed since its forecasts were precomputed") == 1 and len(model.asked) == asked, said.getvalue()
        _write_history(same_path, first_history)
        assert model.run()[0] == [1, 4, 6] and len(model.asked) == asked

        # a new context closes the running worker (it was started with the old one as its limit)
        class Handle:
            closed = False
            stdin = type("In", (), {"close": lambda self: None})()
            def poll(self): return None
            def wait(self, timeout=None): Handle.closed = True
            def kill(self): Handle.closed = True
        model = Stub()
        model._worker = Handle()
        model.setRecentDraws(512)
        assert model._worker is not None, "the same context keeps the worker"
        model.setRecentDraws(256)
        assert model._worker is None and Handle.closed and model.recent_draws == 256

    print("FoundationModel self-check: OK (categories through indicators, every digit playable, set games ranked by "
          "inclusion, a day read whole or not at all, the cache keyed by game, context and the data folder's content: "
          "another history on the same calendar and a grown file are forecast again, a precomputed cache says nothing "
          "about other draws)")


def _worker_check(names, quick=False):
    """
    python3 src/FoundationModel.py --worker-check [chronos|timesfm|both] [--quick]

    The read-out measured with the real worker: offline, on the CPU, the pinned revision from the local cache,
    through the same code a prediction run uses (year files on disk -> run()). Synthetic histories with a known
    answer, each forecast on its own independent history:
      0. the mean read answers a constant indicator series with a small mean, never an exact zero;
      1. fair pick3 digits: the ticket's digits are spread over all ten (chi-square not refused at 0.001);
      2. a digit planted at 30% in a slot is that slot's pick in at least 90% of the forecasts, for every digit 0-9;
      3. a lone special number (five labels) planted at 40% is played;
      4. fair keno: the subset of five does not always hold 1 or 70, neither leads the per-number ranking more
         often than chance allows, and a number drawn more often than the others is found by it.
      5. fair digits relabelled (d written as (3d + 1) mod 10): the pick follows the relabelling in every slot.
    Exit 0 when every model named passes, 1 on a failed check, 2 when a model cannot run here (no libraries or no
    weights: nothing was measured).
    """
    import random
    import tempfile
    import time

    from ChronosModel import ChronosModel
    from TimesFmModel import TimesFmModel

    classes = {"chronos": ChronosModel, "timesfm": TimesFmModel}
    fair_histories, planted_histories, keno_fair, keno_planted, relabelled = (12, 2, 3, 1, 4) if quick else (67, 7, 12, 4, 20)
    digits = list(range(10))
    status = 0
    for name in names:
        cls = classes[name]
        if not cls.installed():
            print(f"{cls.NAME}: not installed at {LIBS} - nothing measured")
            status = max(status, 2)
            continue
        rng = random.Random(20261222)
        started = time.time()
        failures = []
        model = cls()
        with tempfile.TemporaryDirectory() as root:
            def forecast(folder, draws, **arguments):
                _write_history(folder, draws)
                model.setDataPath(folder)
                return model.run(**arguments)

            # 0. the mean read itself: never an exact zero or one, a constant series included. "Half the draws" is
            #    a seeded coin, not a strict alternation: that one is a pattern, which the model continues (Chronos-2
            #    answered 0.02 after ...0, 1 on 2026-12-22, a correct forecast and no measure of the read-out).
            flips = random.Random(64)        # its own stream: the histories below keep theirs
            coin = [flips.randrange(2) for _ in range(64)]
            reply = model._ask([[0] * 64, [1] * 64, coin, [0] * 60 + [1, 0, 0, 0]], [], read="mean")
            if reply is None:
                print(f"{cls.NAME}: no forecast ({model._unavailable or 'the worker did not answer the mean read'}) - nothing measured")
                model.close()
                status = max(status, 2)
                continue
            never, always, half, once = reply["means"]
            print(f"{cls.NAME}: the mean read of a label never seen {never:.4f}, always seen {always:.4f}, seen in "
                  f"{sum(coin)} of 64 draws at random {half:.3f}, once in 64 draws {once:.4f}")
            if not (0.0 < never < 0.1 and 0.9 < always < 1.0 and 0.2 < half < 0.8 and 0.0 < once < half):
                failures.append("the mean read of a constant or a simple indicator series is off")

            # 1. fair digits
            picks = [0] * 10
            for index in range(fair_histories):
                ticket, _ = forecast(os.path.join(root, f"fair{index}", "pick3"),
                                     [[rng.randrange(10) for _ in range(3)] for _ in range(512)])
                if not ticket:
                    break
                for digit in ticket:
                    picks[digit] += 1
            if sum(picks) == 0:
                print(f"{cls.NAME}: no forecast ({model._unavailable or 'the worker did not answer'}) - nothing measured")
                model.close()
                status = max(status, 2)
                continue
            chi = _chi_square(picks)
            edge = sum(picks[digit] for digit in (0, 1, 8, 9))
            print(f"{cls.NAME} (revision {model.revision}): fair digits, {sum(picks)} slot forecasts: picks per digit {picks}, "
                  f"chi-square {chi:.1f} (refused above {CHI2_9_AT_001}), {edge} in 0/1/8/9")
            if sum(picks) != fair_histories * 3 or chi >= CHI2_9_AT_001 or (not quick and not all(picks)):
                failures.append("fair digits are not spread over the ten digits")

            # 2. a planted digit, every digit
            found = {}
            for hot in digits:
                hits = total = 0
                for index in range(planted_histories):
                    columns = [_planted(rng, 512, digits, hot, 0.3) for _ in range(3)]
                    ticket, _ = forecast(os.path.join(root, f"hot{hot}_{index}", "pick3"), list(zip(*columns)))
                    hits += sum(digit == hot for digit in ticket)
                    total += 3
                found[hot] = (hits, total)
            print(f"{cls.NAME}: a digit planted at 30%, found per digit: " + ", ".join(f"{hot}: {hits}/{total}" for hot, (hits, total) in found.items()))
            if any(hits < 0.9 * total for hits, total in found.values()):
                failures.append("a planted digit is not found in 90% of the forecasts")

            # 3. a lone special number
            hits = 0
            for hot in (1, 2, 3, 4, 5):
                mains = _set_draws(rng, 512, 40, 6)
                special = _planted(rng, 512, [1, 2, 3, 4, 5], hot, 0.4)
                ticket, _ = forecast(os.path.join(root, f"dream{hot}", "eurodreams"),
                                     [draw + [dream] for draw, dream in zip(mains, special)], specialColumnCount=1)
                hits += int(ticket == [hot])
            print(f"{cls.NAME}: a special number of five planted at 40%: played for {hits} of 5 labels")
            if hits < 5:
                failures.append("a planted special number is not played")

            # 4. keno
            with_first = with_last = lead_edge = 0
            top5 = [0] * 70
            for index in range(keno_fair):
                folder = os.path.join(root, f"keno{index}", "keno")
                ticket, subsets = forecast(folder, _set_draws(rng, 512, 70, 20), generateSubsets=[5])
                scores = model.score_numbers()
                ranked = sorted(scores, key=lambda number: -scores[number])
                for number in ranked[:5]:
                    top5[number - 1] += 1
                lead_edge += int(ranked[0] in (1, 70))
                with_first += int(1 in subsets.get(5, []))
                with_last += int(70 in subsets.get(5, []))
            print(f"{cls.NAME}: fair keno, {keno_fair} histories: the subset of 5 holds 1 in {with_first}, 70 in {with_last}; "
                  f"1 or 70 leads the per-number ranking in {lead_edge}; in the top 5: 1 in {top5[0]}, 70 in {top5[-1]}, "
                  f"most often any number {max(top5)}")
            # the ticket holds 1 and 70 nearly always (the likeliest minimum and maximum), so by chance each is in a
            # subset of 5 out of 20 a quarter of the time; nine of twelve has probability 0.0004 under that
            limit = keno_fair if quick else 8
            if with_first > limit or with_last > limit or (not quick and (lead_edge > 4 or top5[0] > 6 or top5[-1] > 6)):
                failures.append("the keno read still leans on 1 or 70")
            first = top = 0
            for index in range(keno_planted):
                hot = (1, 35, 70, 12)[index % 4]
                forecast(os.path.join(root, f"kenohot{index}", "keno"), _set_draws(rng, 512, 70, 20, hot=hot, weight=2.2))
                scores = model.score_numbers()
                ranked = sorted(scores, key=lambda number: -scores[number])
                first += int(ranked[0] == hot)
                top += int(hot in ranked[:5])
            print(f"{cls.NAME}: keno, a number 2.2 times as likely as another: first of the ranking in {first} of {keno_planted}, "
                  f"in its top 5 in {top}")
            if top < keno_planted:
                failures.append("a planted keno number is not in the top 5 of the per-number ranking")

            # 5. the same fair histories with every digit d written as (3d + 1) mod 10: the pick must follow the
            #    relabelling, slot for slot - a read that favours a place in the range cannot (the ordinal read
            #    followed it on 6 of 60 slots with either model, measured 2026-12-22 on these twenty histories)
            relabel = random.Random(5)       # its own stream
            followed = total = 0
            for index in range(relabelled):
                draws = [[relabel.randrange(10) for _ in range(3)] for _ in range(512)]
                ticket, _ = forecast(os.path.join(root, f"plain{index}", "pick3"), draws)
                moved, _ = forecast(os.path.join(root, f"moved{index}", "pick3"),
                                    [[(3 * digit + 1) % 10 for digit in draw] for draw in draws])
                followed += sum(after == (3 * before + 1) % 10 for before, after in zip(ticket, moved))
                total += 3
            print(f"{cls.NAME}: digits relabelled, the pick followed the relabelling in {followed} of {total} slots")
            if followed < 0.95 * total:
                failures.append("the pick does not follow a relabelling of the digits")
        model.close()
        print(f"{cls.NAME}: {'FAILED - ' + '; '.join(failures) if failures else 'OK'} ({time.time() - started:.0f}s)")
        if failures:
            status = max(status, 1)
    return status


def _fork_check(game):
    # Self-check for the one property that cannot be allowed to regress: a
    # precomputed model must answer inside a forked child WITHOUT starting a
    # worker there. Fifteen backtest workers each holding a 0.8-2.8 GB
    # forecaster is how this box runs out of memory.
    #
    #   python3 src/FoundationModel.py [game]
    import glob
    import multiprocessing

    from ChronosModel import ChronosModel

    dataPath = os.path.join(parent_dir, "data", "trainingData", game)

    def workers_alive():
        # Exact argv, never a substring scan: a shell (or this very script)
        # whose command line merely MENTIONS the worker would otherwise count
        # itself - the same trap that makes `pkill -f` kill its own caller.
        # Its own children only (2026-12-22): another process's worker on the
        # same machine - a tuner's, a second check's - is not this check's.
        count = 0
        for cmdline in glob.glob("/proc/[0-9]*/cmdline"):
            try:
                with open(cmdline, "rb") as handle:
                    argv = handle.read().decode("utf-8", "replace").split("\0")
                with open(os.path.join(os.path.dirname(cmdline), "stat")) as handle:
                    parent = int(handle.read().rsplit(")", 1)[1].split()[1])
            except (OSError, ValueError, IndexError):
                continue
            if (len(argv) > 1 and os.path.basename(argv[1]) in {"chronos_forecast.py", "timesfm_forecast.py"}
                    and parent in family):
                count += 1
        return count

    family = {os.getpid()}

    if not ChronosModel.installed():
        print(f"Chronos is not installed at {LIBS} - see docs/models.md 'Foundation models'")
        sys.exit(1)

    model = ChronosModel()
    model.setDataPath(dataPath)
    keys = [(skip, 0, 0) for skip in (1, 2, 3)]
    print(f"precomputing {len(keys)} day-slices of {game}...")
    done = model.precompute(keys)
    assert done == len(keys), f"only {done} of {len(keys)} day-slices produced scores"
    assert model._cache_only, "precompute must switch the model to cache-only"
    after = workers_alive()
    print(f"precomputed {done} day-slices; workers still alive: {after}")
    assert after == 0, "precompute must close its worker before the pool forks"

    def child(queue):
        family.add(os.getpid())
        cached = model.score_positions(*keys[0])
        numbers = model.score_numbers(*keys[0])
        missing = model.score_positions(999999, 0, 0)     # a day nobody precomputed
        queue.put({"pid": os.getpid(), "cached_slots": len(cached), "cached_numbers": len(numbers),
                   "missing_slots": len(missing), "workers": workers_alive()})

    queue = multiprocessing.get_context("fork").Queue()
    children = [multiprocessing.get_context("fork").Process(target=child, args=(queue,)) for _ in range(4)]
    for process in children:
        process.start()
    results = [queue.get(timeout=120) for _ in children]
    for process in children:
        process.join()

    # The same fork, with a model nobody precomputed: it must refuse to start
    # a worker rather than quietly costing a gigabyte per child.
    naive = ChronosModel()
    naive.setDataPath(dataPath)

    def naive_child(queue):
        family.add(os.getpid())
        slots = naive.score_positions(1, 0, 0)
        queue.put({"pid": os.getpid(), "slots": len(slots), "workers": workers_alive()})

    naive_process = multiprocessing.get_context("fork").Process(target=naive_child, args=(queue,))
    naive_process.start()
    naive_result = queue.get(timeout=120)
    naive_process.join()
    assert naive_result["slots"] == 0, "an un-precomputed model answered inside a fork"
    assert naive_result["workers"] == 0, "an un-precomputed model started a worker inside a fork"
    print("un-precomputed model inside a fork: refused, 0 workers")

    for result in results:
        assert result["cached_slots"] > 0, f"child {result['pid']} lost the inherited cache"
        assert result["cached_numbers"] > 0, f"child {result['pid']} lost the inherited per-number scores"
        assert result["missing_slots"] == 0, f"child {result['pid']} answered for a day it never had"
        assert result["workers"] == 0, f"child {result['pid']} started {result['workers']} worker(s)"
    print(f"{len(results)} forked children: served from the inherited cache, started 0 workers, "
          f"returned no signal for an unknown day")
    print("OK")


if __name__ == "__main__":
    arguments = [argument for argument in sys.argv[1:] if not argument.startswith("--")]
    if "--self-check" in sys.argv:
        _self_check()
    elif "--worker-check" in sys.argv:
        which = (arguments[0] if arguments else "both").lower()
        if which not in ("chronos", "timesfm", "both"):
            sys.exit(f"--worker-check takes chronos, timesfm or both, not {which!r}")
        sys.exit(_worker_check(["chronos", "timesfm"] if which == "both" else [which], quick="--quick" in sys.argv))
    else:
        _fork_check(arguments[0] if arguments else "lotto")
