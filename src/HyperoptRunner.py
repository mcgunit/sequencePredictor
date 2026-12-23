"""
Shared Optuna run machinery for the Hyperopt* tuners.

HyperoptBoost, HyperoptStatistics, HyperoptRLTicket and HyperoptQuantum run
every tuning trial through optimize_study(); HyperoptDeepLearning keeps its
GPU-serial spawned child per trial and uses only the study helpers.

What one process per trial buys, measured on the 2026-09-09 production
HyperoptBoost run (keno: 14 hours, 7 of them timeouts) and its predecessors:

- Parallel trials where the objective is single-threaded (RL, quantum,
  XGBoost/LightGBM fits): how many is a per-tuner decision, and every launch
  beyond the first is gated on measured memory (PSS of the running trial
  trees), because this 16 GB container has been OOM-killed before.
- Crash isolation: a trial process that dies (exception, OOM kill) costs that
  trial, which is marked FAILED here; previously one exception aborted every
  remaining strategy of the game.
- Clean teardown: Ctrl+C or `kill <pid>` of the coordinator kills the trial
  trees (Backtester workers included, which would otherwise keep fitting as
  orphans) and the trial processes die with the parent (PR_SET_PDEATHSIG).
- Stale trials: a killed run leaves its trials RUNNING in db.sqlite3;
  fail_stale_running_trials marks them FAILED at the next start - required
  once TPESampler(constant_liar) is on, which treats RUNNING trials as live.
- A trial the tuner's own gate skipped (mark_trial_skipped, e.g. HyperoptBoost's
  predicted timeouts) is not counted toward n_trials, so a study still
  evaluates the requested number of real configurations.
- The fixed design (2026-12-22, design_points / enqueue_design below): the same
  points every run, made from the row's own ranges and enqueued, instead of new
  random points a sampler draws.
- Optional wall-clock deadline per trial (trial_timeout_seconds): the tree is
  killed and the trial recorded as PRUNED with user_attr timeout=True - for
  objectives without an internal budget (HyperoptBoost enforces its own
  through the Backtester and records the same attribute).

Fork, not spawn: the objective is passed as a live callable (closures over
already-loaded data tables are the norm here) and the Backtester hands its
worker state to its pool through a module global - both need copy-on-write
inheritance. Nothing in a coordinator has run library fits before forking,
which is the same discipline Backtester.py relies on.
"""
import os
import sys
import time
import signal
import warnings
import multiprocessing

import optuna

# TPESampler(constant_liar=True) is flagged experimental by Optuna; the
# warning would otherwise print once per trial process.
warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)

EXIT_TRIAL_SKIPPED = 3
_LAST_TRIAL_SKIPPED = False


def mark_trial_skipped():
    """
    Called by an objective, inside its trial process, right before it raises
    optuna.TrialPruned for a trial it decided not to evaluate at all; the
    coordinator then doesn't count that trial toward n_trials.
    """
    global _LAST_TRIAL_SKIPPED
    _LAST_TRIAL_SKIPPED = True


def make_storage(url):
    """
    One RDBStorage per process - a SQLAlchemy engine must not be used across a
    fork. The sqlite busy timeout is raised from Python's 5 s default: with
    concurrent trial processes each writing intermediate values, a write can
    briefly find the file locked and should wait, not raise.
    """
    return optuna.storages.RDBStorage(url, engine_kwargs={"connect_args": {"timeout": 60}})


def open_study(study_name, storage_url, parallel=1, pruner=None, quiet=False):
    """
    Study handle with the sampler this run uses (pruner as given, none by
    default). Sampler and pruner live in the process, not the db, so every
    trial process builds the same ones. constant_liar makes TPE treat trials
    other processes are still running as pessimistic observations, so
    concurrent trials don't sample the same neighbourhood (Optuna's documented
    setting for parallel optimization).
    """
    sampler = optuna.samplers.TPESampler(constant_liar=parallel > 1)
    verbosity = optuna.logging.get_verbosity()
    if quiet:
        # Every trial process re-opens the study; one "Using an existing
        # study" line per trial is noise.
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    try:
        return optuna.create_study(
            direction='maximize',
            storage=make_storage(storage_url),
            study_name=study_name,
            load_if_exists=True,
            pruner=pruner if pruner is not None else optuna.pruners.NopPruner(),
            sampler=sampler,
        )
    finally:
        optuna.logging.set_verbosity(verbosity)


def fail_stale_running_trials(study):
    """
    process.lock guarantees a single hyperopt process at a time, so a trial
    still RUNNING when its study is opened was left behind by a killed run
    (Ctrl+C, reboot, OOM). Marked failed: constant_liar would otherwise treat
    it as live forever, and study.best_params ignores it either way.
    """
    for t in study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.RUNNING,)):
        print(f"Marking stale trial {t.number} of {study.study_name} as failed (left by an earlier run)")
        study.tell(t.number, state=optuna.trial.TrialState.FAIL, skip_if_finished=True)


def has_completed_trials(study):
    return any(t.state == optuna.trial.TrialState.COMPLETE for t in study.get_trials(deepcopy=False))


# --- the fixed design (2026-12-22) ---------------------------------------------
# Decision 2026-12-22 (the review of 61,788 past trials): a tuner no longer draws new random points every run. A row
# is scored on the SAME few configurations run after run, so each of them is scored on new draws only and a weak
# effect can add up; a best-of-15 fresh random points every week is the maximum of noise and accumulates nothing.
# The points are made from the row's own ranges - whatever its objective asks a trial for - and enqueued
# (study.enqueue_trial), so the sampler is never asked and the study's older trials steer nothing.
#
#   points = design_points(lambda trial: objective(trial, ...), 8, key="lotto_Markov")   # backtest patched to design_stop
#   enqueue_design(study, points, key="lotto_Markov")
#   optimize_study(name, url, objective, len(points), ...)
#
# The design is a Latin hypercube on stratum midpoints: a parameter asked for on n points takes n evenly spread
# values (a list or a grid: each value floor(n / values) or one more times), one per point. Which point gets which
# value is a fixed order per parameter name (a hash of key, name and index: no random generator, so the same on
# every machine and Python). A parameter the objective asks for only on one branch (markovAlpha in column mode) is
# spread over the points of that branch alone, so it still covers its whole range there. Of `candidates` such
# designs the one whose parameters are least laid along each other (the largest correlation between two of them is
# the smallest) is kept: in a design of two to ten points two parameters would otherwise move together by accident
# and their effects could not be told apart.

import hashlib as _hashlib
import json as _json
import zlib as _zlib


class DesignStop(Exception):
    """Raised in place of the backtest: every setting of the point has been asked for."""


def design_stop(*args, **kwargs):
    raise DesignStop()


class DesignTrial:
    """
    A trial that answers every suggest call with point `index` of a `count`-point design (see above). `askers`:
    {name: the points that asked for it on the pass before} - a setting is spread over those points; without it,
    over all of them.
    """
    number = 0

    def __init__(self, index, count, key="", salt=0, askers=None):
        self.index, self.count, self.key, self.salt = int(index), max(1, int(count)), str(key), int(salt)
        self.askers = askers or {}
        self.params = {}
        self.levels = {}         # {name: 0..1, where in its range or list} of the settings that are not one value
        self.distributions = {}
        self.user_attrs = {}

    def _unit(self, name):
        among = self.askers.get(name)
        if not among or self.index not in among:
            among = range(self.count)
        # a cryptographic hash: a CRC is linear, and two names' orders came out as one another's mirror
        order = sorted(among, key=lambda i: (_hashlib.sha256(f"{self.key}|{self.salt}|{name}|{i}".encode("utf-8")).digest(), i))
        return (order.index(self.index) + 0.5) / len(order)

    def _pick(self, name, values):
        """One of `values` (a list, a grid): the unit value's share of the list."""
        if len(values) == 1:
            return values[0]
        at = min(len(values) - 1, int(self._unit(name) * len(values)))
        self.levels[name] = at / (len(values) - 1)
        return values[at]

    def suggest_float(self, name, low, high, step=None, log=False):
        if name in self.params:
            return self.params[name]
        self.distributions[name] = optuna.distributions.FloatDistribution(low, high, log=bool(log), step=step)
        if step:
            steps = int(round((high - low) / step + 1e-9))
            value = float(self._pick(name, [low + k * step for k in range(steps + 1)]))
        elif high <= low:
            value = float(low)
        else:
            unit = self.levels[name] = self._unit(name)
            raw = (low * (high / low) ** unit) if log else (low + unit * (high - low))
            value = min(float(high), max(float(low), float(f"{raw:.6g}")))
        self.params[name] = value
        return value

    def suggest_int(self, name, low, high, step=1, log=False):
        if name in self.params:
            return self.params[name]
        self.distributions[name] = optuna.distributions.IntDistribution(low, high, log=bool(log), step=step)
        self.params[name] = int(self._pick(name, list(range(int(low), int(high) + 1, int(step or 1)))))
        return self.params[name]

    def suggest_categorical(self, name, choices):
        if name in self.params:
            return self.params[name]
        self.distributions[name] = optuna.distributions.CategoricalDistribution(tuple(choices))
        self.params[name] = self._pick(name, list(choices))
        return self.params[name]

    def set_user_attr(self, key, value):
        self.user_attrs[key] = value

    def report(self, value, step):
        pass

    def should_prune(self):
        return False


def _design(call, count, key, salt):
    """The design of one salt: passes until every setting is spread over the points that ask for it."""
    askers, trials = None, []
    for _ in range(4):
        trials = []
        for index in range(count):
            trial = DesignTrial(index, count, key, salt, askers)
            try:
                call(trial)
            except DesignStop:
                pass
            trials.append(trial)
        asked = {}
        for trial in trials:
            for name in trial.levels:
                asked.setdefault(name, []).append(trial.index)
        if asked == askers:
            break
        askers = asked
    return trials


def _alignment(trials):
    """The largest correlation (absolute) between two settings of a design, over the points that hold both."""
    names = sorted({name for trial in trials for name in trial.levels})
    worst = 0.0
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            pairs = [(t.levels[a], t.levels[b]) for t in trials if a in t.levels and b in t.levels]
            if len(pairs) < 3:
                continue
            ma, mb = sum(x for x, _ in pairs) / len(pairs), sum(y for _, y in pairs) / len(pairs)
            va, vb = sum((x - ma) ** 2 for x, _ in pairs), sum((y - mb) ** 2 for _, y in pairs)
            if va <= 0 or vb <= 0:
                continue
            worst = max(worst, abs(sum((x - ma) * (y - mb) for x, y in pairs)) / (va * vb) ** 0.5)
    return worst


def design_points(call, count, key="", candidates=128, with_distributions=False):
    """
    The `count` points of the row's fixed design, the same on every call: [{parameter: value}], duplicates left out
    (a row whose settings are all one value has one point - nothing to search). `call(trial)` is the objective with
    its backtest patched to design_stop (it may also simply return). `key` names the row (its study name): two rows
    get two designs. with_distributions=True returns (points, {name: distribution}) - the distributions the
    objective asked for, for stored_trials_fit.
    """
    count = int(count)
    if count <= 0:
        return ([], {}) if with_distributions else []
    best = None
    for salt in range(max(1, int(candidates))):
        trials = _design(call, count, key, salt)
        alignment = _alignment(trials)
        if best is None or alignment < best[0] - 1e-12:
            best = (alignment, trials)
        if alignment <= 0.0:
            break                               # nothing laid along anything (or every setting is one value)
    points, seen, distributions = [], set(), {}
    for trial in best[1]:
        distributions.update(trial.distributions)
        mark = _json.dumps(trial.params, sort_keys=True, default=str)
        if mark not in seen:
            seen.add(mark)
            points.append(dict(trial.params))
    return (points, distributions) if with_distributions else points


def design_signature(points):
    """A short name of a design (its points, in order): a study that carries another one holds other points."""
    return format(_zlib.crc32(_json.dumps(points, sort_keys=True, default=str).encode("utf-8")), "08x")


def fail_waiting_trials(study):
    """
    Enqueued points a killed run never started are still WAITING and would be run before this run's own: marked
    failed, like the trials it left RUNNING (fail_stale_running_trials). Returns how many.
    """
    stale = study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.WAITING,))
    for t in stale:
        try:
            study._storage.set_trial_state_values(t._trial_id, state=optuna.trial.TrialState.FAIL)
        except Exception as e:  # noqa: BLE001 - a point run twice is the worst case
            print(f"Could not clear the waiting trial {t.number} of {study.study_name}: {e}")
    if stale:
        print(f"{study.study_name}: {len(stale)} enqueued trial(s) left by an earlier run marked failed")
    return len(stale)


def enqueue_design(study, points, key=""):
    """
    The design's points as the study's next trials, in order; each trial carries {"design": {key, point, of,
    signature}} as a user attribute, so the same point's scores on successive runs can be read together. Call
    fail_waiting_trials first; run exactly len(points) trials after it.
    """
    signature = design_signature(points)
    for index, point in enumerate(points):
        study.enqueue_trial(dict(point), user_attrs={"design": {"key": key, "point": index, "of": len(points),
                                                                "signature": signature}})
    return signature


def stored_trials_fit(study, distributions):
    """
    None when the study's stored trials can take these distributions, else the first reason they cannot. Optuna
    refuses a parameter whose scale changed (linear to log) or whose list of choices changed in a study that holds
    it: every trial would fail. The tuner then starts the study fresh (src/StudyArchive.ensure) by itself.
    """
    for t in reversed(study.get_trials(deepcopy=False)):
        for name, old in t.distributions.items():
            new = distributions.get(name)
            if new is None:
                continue
            try:
                optuna.distributions.check_distribution_compatibility(old, new)
            except ValueError as e:
                return f"{name}: {e}"
        if all(name in t.distributions for name in distributions):
            break                               # the newest trial holding every setting speaks for the study
    return None


# --- signals -----------------------------------------------------------------

def _exit_on_sigterm(signum, frame):
    """
    SIGTERM (kill <pid>) as an exception instead of an instant death, so the
    coordinator's cleanup runs (trial trees killed, process.lock removed by
    the caller's finally) and a trial process unwinds through the
    Backtester's `with Pool`, terminating its workers. Inherited by the
    forked trial processes - and by their pool workers, where it must NOT
    fire: a worker is inside a library fit, and an exception raised from a C
    callback there corrupted the heap on the way out (glibc "corrupted size
    vs. prev_size"). Workers take the default instant death instead.
    """
    if multiprocessing.current_process().name.startswith("ForkPoolWorker"):
        signal.signal(signum, signal.SIG_DFL)
        os.kill(os.getpid(), signum)
        return
    raise SystemExit(128 + signum)


def install_sigterm_handler():
    signal.signal(signal.SIGTERM, _exit_on_sigterm)


def _die_with_parent():
    """Linux prctl(PR_SET_PDEATHSIG, SIGTERM): the trial process ends when the coordinator does."""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)  # 1 = PR_SET_PDEATHSIG
    except (OSError, AttributeError):
        pass


# --- memory and process trees (ps is unreliable in this container) ------------

def _read_meminfo():
    values = {}
    with open("/proc/meminfo") as f:
        for line in f:
            key, _, rest = line.partition(":")
            values[key] = int(rest.split()[0]) * 1024
    return values


def total_memory_gb():
    try:
        return _read_meminfo()["MemTotal"] / 2 ** 30
    except (OSError, KeyError, ValueError):
        return 0.0


def available_memory_gb():
    """MemAvailable, further capped by the cgroup v2 limit when one is set."""
    try:
        available = _read_meminfo()["MemAvailable"]
    except (OSError, KeyError, ValueError):
        return float("inf")
    try:
        with open("/sys/fs/cgroup/memory.max") as f:
            limit = f.read().strip()
        with open("/sys/fs/cgroup/memory.current") as f:
            current = int(f.read().strip())
        if limit != "max":
            available = min(available, max(0, int(limit) - current))
    except (OSError, ValueError):
        pass
    return available / 2 ** 30


def _process_table():
    """{pid: (ppid, state)} straight from /proc."""
    table = {}
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        ppid, state = None, "?"
        try:
            with open(f"/proc/{name}/status") as f:
                for line in f:
                    if line.startswith("PPid:"):
                        ppid = int(line.split()[1])
                    elif line.startswith("State:"):
                        state = line.split()[1]
        except (OSError, ValueError, IndexError):
            continue
        if ppid is not None:
            table[int(name)] = (ppid, state)
    return table


def _descendants(pid, table):
    found, stack = [], [pid]
    while stack:
        parent = stack.pop()
        kids = [p for p, (pp, _) in table.items() if pp == parent]
        found.extend(kids)
        stack.extend(kids)
    return found


def _process_memory_bytes(pid):
    """
    PSS (shared pages counted proportionally) when the kernel offers it, RSS
    otherwise. Forked trial processes share most of their pages with the
    coordinator copy-on-write; RSS would count those pages once per process
    and make one 300 MB parent look like N x 300 MB.
    """
    try:
        with open(f"/proc/{pid}/smaps_rollup") as f:
            for line in f:
                if line.startswith("Pss:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return 0


def tree_memory_gb(pid):
    """Memory of a trial process plus everything it forked (Backtester workers)."""
    table = _process_table()
    return sum(_process_memory_bytes(p) for p in [pid] + _descendants(pid, table)) / 2 ** 30


def kill_tree(pid, grace_seconds=5):
    """
    SIGTERM a trial process together with its workers - killed on their own,
    the workers would keep fitting as orphans - then SIGKILL what survives
    the grace period.
    """
    table = _process_table()
    pids = _descendants(pid, table) + [pid]
    for p in pids:
        try:
            os.kill(p, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.time() + grace_seconds
    while time.time() < deadline:
        table = _process_table()
        if not any(p in table and not table[p][1].startswith("Z") for p in pids):
            return
        time.sleep(0.2)
    for p in pids:
        try:
            os.kill(p, signal.SIGKILL)
        except ProcessLookupError:
            pass


def run_isolated(fn, timeout_seconds=None, label="reference"):
    """
    Calls fn() in a forked child and returns ("ok", value), ("error", text)
    or ("timeout", None); the value travels back through a pipe, so it must
    be picklable (floats and dicts are what the callers send).

    For the champion/challenger references of src/TuningGate.py: scoring the
    served parameters is a full backtest, and a coordinator that has run a
    library fit itself can never safely fork a trial process again (the
    OpenMP/BLAS pools of a fit do not survive a fork) - so, like a trial, the
    reference runs in a child that dies with its parent, and a stalled one is
    killed with its workers after timeout_seconds.
    """
    ctx = multiprocessing.get_context("fork")
    parent_conn, child_conn = ctx.Pipe(duplex=False)
    sys.stdout.flush()
    sys.stderr.flush()

    def body():
        _die_with_parent()
        try:
            sys.stdout.reconfigure(line_buffering=True)
        except (AttributeError, ValueError):
            pass
        try:
            result = ("ok", fn())
        except BaseException as e:  # noqa: BLE001 - anything the objective raises is a result
            result = ("error", f"{type(e).__name__}: {e}")
        try:
            child_conn.send(result)
        except Exception as e:  # unpicklable value
            try:
                child_conn.send(("error", f"result could not be sent: {e}"))
            except Exception:
                pass
        child_conn.close()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)

    proc = ctx.Process(target=body, name=f"reference:{label}")
    proc.start()
    child_conn.close()
    deadline = time.time() + timeout_seconds if timeout_seconds else None
    result = ("error", "no result")
    try:
        try:
            while True:
                if parent_conn.poll(1):
                    try:
                        result = parent_conn.recv()
                    except EOFError:
                        result = ("error", "the child closed the pipe without a result")
                    break
                if not proc.is_alive():
                    # sent-and-exited between the poll and the liveness check?
                    if parent_conn.poll(0):
                        continue
                    result = ("error", f"the child exited with code {proc.exitcode} without a result")
                    break
                if deadline is not None and time.time() > deadline:
                    kill_tree(proc.pid)
                    result = ("timeout", None)
                    break
        except BaseException:
            # SIGTERM/Ctrl+C or a crash of the coordinator: never leave the
            # reference and its Backtester workers fitting for a run that is
            # gone - the caller's finally releases process.lock, and
            # multiprocessing's atexit hook would otherwise join this
            # non-daemon child without a timeout.
            kill_tree(proc.pid)
            raise
    finally:
        proc.join(timeout=10)
        parent_conn.close()
    return result


# --- the coordinator ------------------------------------------------------------

def _trial_process(study_name, storage_url, objective, parallel, pruner_factory):
    """
    Body of one trial process (forked by optimize_study): open the study, run
    exactly one trial, exit. Exit code EXIT_TRIAL_SKIPPED tells the parent the
    objective's own gate skipped this trial without evaluating it.
    """
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except (AttributeError, ValueError):
        pass
    _die_with_parent()
    pruner = pruner_factory() if pruner_factory is not None else None
    study = open_study(study_name, storage_url, parallel=parallel, pruner=pruner, quiet=True)

    def run_trial(trial):
        # Lets the coordinator find this trial if the process dies (see mark_trial_of).
        trial.set_user_attr("worker_pid", os.getpid())
        return objective(trial)

    study.optimize(run_trial, n_trials=1)
    if _LAST_TRIAL_SKIPPED:
        sys.exit(EXIT_TRIAL_SKIPPED)


def optimize_study(study_name, storage_url, objective, n_trials, parallel=1, pruner_factory=None,
                   expected_trial_gb=0.5, memory_reserve_gb=2.0, memory_hard_floor_gb=1.0,
                   ramp_seconds=3, trial_timeout_seconds=None, on_trial_done=None):
    """
    Runs n_trials evaluated trials of one study, up to `parallel` at a time,
    each in its own forked process.

    - `objective(trial)` is called inside the trial process; anything it
      closes over is inherited through the fork (read-only from its point of
      view - writes never reach the coordinator or other trials).
    - Trials the objective skipped via mark_trial_skipped don't count toward
      n_trials; attempts are capped at 4x n_trials so a study can't spin.
    - A further trial launches only when the memory gate allows: the largest
      footprint measured on the running trials (expected_trial_gb until
      measured) must fit with memory_reserve_gb to spare; under
      memory_hard_floor_gb the youngest trial is stopped and recorded as
      pruned. Launches are spaced ramp_seconds apart so a fresh trial has
      loaded its data before its footprint is read.
    - trial_timeout_seconds (optional): a trial older than this is killed and
      recorded as pruned with user_attr timeout=True.
    - A trial process that dies (exception, OOM kill) leaves its trial
      RUNNING; it is marked failed here, and three failures in a row give up
      on this study instead of the whole run.
    - on_trial_done (optional, 12 Nov 2026 - the Hyperopts page's progress):
      a callable without arguments, called in the coordinator after one or
      more trial processes ended (finished, skipped, failed, timed out or
      stopped under memory pressure) and their trials were recorded. What it
      raises is printed and ignored: it is a view, never part of the work.
      None (the default) changes nothing.
    """
    footprint_seen = float(expected_trial_gb)
    print(f"{study_name}: {n_trials} trials, up to {parallel} at a time, "
          f"memory reserve {memory_reserve_gb:g} GB, {available_memory_gb():.1f} GB available")

    def mark_trial_of(pid, state, note, **attrs):
        study = open_study(study_name, storage_url, parallel=parallel, quiet=True)
        for t in study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.RUNNING,)):
            if t.user_attrs.get("worker_pid") == pid:
                print(f"Trial {t.number} {note}")
                try:
                    for key, value in attrs.items():
                        study._storage.set_trial_user_attr(t._trial_id, key, value)
                except Exception as e:  # attributes are diagnostics only
                    print(f"Could not record attributes on trial {t.number}: {e}")
                study.tell(t.number, state=state, skip_if_finished=True)

    ctx = multiprocessing.get_context("fork")
    running = {}  # pid -> (Process, launched_at)
    evaluated = attempts = failures_in_a_row = 0
    max_attempts = n_trials * 4
    aborted = False

    def launch_allowed():
        if not running:
            return True
        newest = max(launched_at for _, launched_at in running.values())
        if time.time() - newest < ramp_seconds:
            return False
        return available_memory_gb() - footprint_seen >= memory_reserve_gb

    def stop_trial(pid, state, note, **attrs):
        nonlocal footprint_seen
        footprint_seen = max(footprint_seen, tree_memory_gb(pid))
        kill_tree(pid)
        running.pop(pid)[0].join()
        mark_trial_of(pid, state, note, **attrs)

    def trial_done():
        if on_trial_done is None:
            return
        try:
            on_trial_done()
        except Exception as e:  # noqa: BLE001 - the caller's view only
            print(f"{study_name}: on_trial_done failed ({e})")

    try:
        while True:
            ended = False
            for pid, (proc, _) in list(running.items()):
                if proc.is_alive():
                    continue
                proc.join()
                del running[pid]
                ended = True
                if proc.exitcode == EXIT_TRIAL_SKIPPED:
                    continue
                evaluated += 1
                if proc.exitcode == 0:
                    failures_in_a_row = 0
                    continue
                failures_in_a_row += 1
                mark_trial_of(pid, optuna.trial.TrialState.FAIL,
                              f"marked failed - its process exited with code {proc.exitcode}")
                if failures_in_a_row >= 3:
                    print(f"{study_name}: three trial processes failed in a row - giving up on this study")
                    aborted = True
            if ended:
                trial_done()

            want_more = not aborted and evaluated + len(running) < n_trials and attempts < max_attempts
            if not want_more and not running:
                break

            if want_more and len(running) < parallel and launch_allowed():
                sys.stdout.flush()
                sys.stderr.flush()
                proc = ctx.Process(target=_trial_process, name=f"trial:{study_name}",
                                   args=(study_name, storage_url, objective, parallel, pruner_factory))
                proc.start()
                running[proc.pid] = (proc, time.time())
                attempts += 1
                continue

            if running:
                now = time.time()
                settled = [pid for pid, (_, launched_at) in running.items() if now - launched_at >= ramp_seconds]
                footprint_seen = max([footprint_seen] + [tree_memory_gb(pid) for pid in settled])

                if trial_timeout_seconds:
                    for pid, (_, launched_at) in list(running.items()):
                        if now - launched_at > trial_timeout_seconds:
                            evaluated += 1  # a real evaluation that ran out of budget
                            stop_trial(pid, optuna.trial.TrialState.PRUNED,
                                       f"pruned - exceeded the {trial_timeout_seconds:.0f}s trial budget",
                                       timeout=True, seconds=round(now - launched_at, 1))
                            trial_done()

                if len(running) > 1 and available_memory_gb() < memory_hard_floor_gb:
                    youngest = max(running, key=lambda p: running[p][1])
                    print(f"{study_name}: {available_memory_gb():.1f} GB available - stopping the youngest "
                          f"concurrent trial (process {youngest}) before the OOM killer does")
                    stop_trial(youngest, optuna.trial.TrialState.PRUNED, "pruned - stopped under memory pressure")
                    trial_done()
            time.sleep(2)
    except BaseException:
        # Ctrl+C or a crash of the coordinator: never leave trial processes
        # (and their worker pools) computing for a run that is gone.
        for pid, (proc, _) in running.items():
            kill_tree(pid)
            proc.join(timeout=10)
        raise


# --- self-check ---------------------------------------------------------------

def _self_check():
    """
    The fixed design (2026-12-22), on in-memory studies - no file, no trial process (python3 -m src.HyperoptRunner).
    """
    def objective(trial):
        mode = trial.suggest_categorical("mode", ["column", "within"])
        # asked on one branch only: spread over that branch's points
        alpha = trial.suggest_float("alpha", 0.1, 1.0) if mode == "column" else trial.suggest_float("alpha", 0.5, 0.5)
        smoothing = trial.suggest_float("smoothing", 0.05, 5.0, log=True)
        order = trial.suggest_int("order", 1, 2)
        weight = trial.suggest_float("weight", 0.25, 0.75, step=0.5)
        fixed = trial.suggest_int("minimum", 1, 1)
        design_stop()                                    # the backtest's place: nothing after it runs
        raise AssertionError((alpha, smoothing, order, weight, fixed))

    # 1. the same points on every call; another row gets another design; a prefix is not promised, the count is
    points, distributions = design_points(objective, 8, key="lotto_Row", with_distributions=True)
    assert points == design_points(objective, 8, key="lotto_Row") and len(points) == 8
    assert points != design_points(objective, 8, key="keno_Row")
    assert design_signature(points) == design_signature([dict(p) for p in points]) != design_signature(points[::-1])
    assert set(points[0]) == {"mode", "alpha", "smoothing", "order", "weight", "minimum"}
    # 2. a range is cut into as many strata as points and each point takes one: the whole range, evenly
    smoothing = sorted(p["smoothing"] for p in points)
    edges = [0.05 * (5.0 / 0.05) ** (k / 8.0) for k in range(9)]
    assert all(edges[k] <= smoothing[k] <= edges[k + 1] for k in range(8)), smoothing
    # 3. a list or a grid: every value the same number of times, give or take one
    assert sorted(p["order"] for p in points) == [1] * 4 + [2] * 4 and sorted(p["weight"] for p in points) == [0.25] * 4 + [0.75] * 4
    assert sum(p["mode"] == "column" for p in points) == 4 and all(p["minimum"] == 1 for p in points)
    # 4. a setting asked for on one branch covers its range there; the other branch holds its one value
    column = sorted(p["alpha"] for p in points if p["mode"] == "column")
    assert all(p["alpha"] == 0.5 for p in points if p["mode"] == "within")
    assert all(0.1 + 0.9 * k / 4 <= column[k] <= 0.1 + 0.9 * (k + 1) / 4 for k in range(4)), column
    # 5. of the candidate designs the one whose settings are least laid along each other is kept: never worse than
    #    the first candidate, and two two-valued settings do not move as one
    first = _design(objective, 8, "lotto_Row", 0)
    assert min(_alignment(_design(objective, 8, "lotto_Row", salt)) for salt in range(128)) <= _alignment(first) < 1.0
    assert len({(p["order"], p["weight"]) for p in points}) > 2
    # 6. duplicates are left out: a row whose settings are all one value has one point; a count of zero none
    one = design_points(lambda trial: (trial.suggest_int("n", 900, 900), trial.suggest_float("f", 1.0, 1.0)), 15)
    assert one == [{"n": 900, "f": 1.0}] and type(one[0]["n"]) is int and type(one[0]["f"]) is float
    assert design_points(objective, 0) == [] and design_points(objective, 0, with_distributions=True) == ([], {})
    two = design_points(lambda trial: trial.suggest_float("w", 0.25, 0.75, step=0.5), 9)
    assert sorted(p["w"] for p in two) == [0.25, 0.75]
    assert distributions["smoothing"].log and distributions["weight"].step == 0.5 and distributions["minimum"].single()

    # 7. enqueued: the study's next trials are the points, in order, each naming its place; the sampler adds nothing
    verbosity = optuna.logging.get_verbosity()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    try:
        def scored(trial):
            try:
                objective(trial)
            except DesignStop:
                return float(trial.params["smoothing"])

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=1))
        signature = enqueue_design(study, points, key="lotto_Row")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            study.optimize(scored, n_trials=len(points))
        assert [t.params for t in study.trials] == points and signature == design_signature(points)
        assert [t.user_attrs["design"] for t in study.trials] == [
            {"key": "lotto_Row", "point": i, "of": 8, "signature": signature} for i in range(8)]
        # a point a killed run enqueued and never started is failed, not run before the next run's own
        study.enqueue_trial({"smoothing": 0.07})
        assert fail_waiting_trials(study) == 1 and study.trials[-1].state == optuna.trial.TrialState.FAIL
        assert fail_waiting_trials(study) == 0

        # 8. what a stored study refuses: a scale turned to log, a list with other choices - not a narrower range,
        #    another step or a setting the study never held
        fits = lambda new: stored_trials_fit(study, new)
        F, I, C = optuna.distributions.FloatDistribution, optuna.distributions.IntDistribution, optuna.distributions.CategoricalDistribution
        assert fits(distributions) is None
        assert fits({"alpha": F(0.3, 0.6), "order": I(1, 1), "weight": F(0.25, 0.75, step=0.25), "new": F(0.0, 1.0)}) is None
        assert "alpha" in fits({"alpha": F(0.1, 1.0, log=True)}) and "smoothing" in fits({"smoothing": F(0.05, 5.0)})
        assert "mode" in fits({"mode": C(("column",))}) and "order" in fits({"order": C((1, 2))})
        assert stored_trials_fit(optuna.create_study(), distributions) is None, "an empty study takes anything"
    finally:
        optuna.logging.set_verbosity(verbosity)
    print("HyperoptRunner self-check OK: the fixed design gives the same points on every call, one per stratum of a range, "
          "a list's values evenly, a one-branch setting over its branch, one point for a row without a searched setting; "
          "enqueued in order with their place; a point left waiting is failed; a stored study's refusals are named")


if __name__ == "__main__":
    _self_check()
