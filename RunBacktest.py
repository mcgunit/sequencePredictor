#!/usr/bin/env python3
"""
A backtest of one model on one game, started from Admin > Parameters (roadmap step 4, 8 Nov 2026).

The server (backtests.js) writes the request to config/backtests/<id>.json and queues the scheduler's "backtest" job
(jobs.js), which runs this script with --id and a --budget that ends it well before the next scheduled run. The
backtest is the weekend tuner's own evaluation, so its number is the gate's number: the row's tuner objective
(HyperoptStatistics / HyperoptBoost STRATEGIES) is driven by a trial that answers every setting the objective asks
for with the game's served value (the tuned file with the manual overrides, src/ParamOverrides.py) - or, when the
request says "tuned", the tuned file alone - and the code default where the file has none (the gate's defaults,
TuningGate.make_defaults). The Backtester walks the newest `days` draws forward, each day fitted on the history
before it; the lockbox days (lockbox.json) are backtested but never scored and never shown, as in the tuners.
A boosting row is not refitted for every day there: the draws of the window share as many fits as in the gate's window
of the same length (HyperoptBoost.refit_block: every 18 draws over 90; 2026-12-28, 7 whatever the window until then,
which gave another score than the gate at the same settings). The record says how many (result.refitEvery, and
result.gate.refitEvery for the gate's). The served row is refitted every day.

Progress and the result go to the same record file: status queued -> running (done/total days, every few seconds)
-> done | failed | out of time | stopped. Holds process.lock while it runs, like every pipeline script.

Covered: the rows a weekend tuner scores this way - the statistical rows, the market rows (GARCH, Regime HMM) and the
six boosting rows - and, since 10 Nov 2026, the seven deep-learning rows on the lottery games. Not yet: the quantum
rows, the ensembles, the meta-learners, the RL rows and the deep-learning rows on the markets.

The deep-learning rows (GPU_ROWS) are the deep-learning tuner's own evaluation (HyperoptDeepLearning.py): every
backtested draw is a retrain on the history before it, with production's 240 s training budget, and the score is the
tuner's - minus the mean excess loss over the counts (src/DeepLearningTuning.day_score; 0 = as good as serving the
counts). They run on the GPU worker (workers.js copies this checkout there, runs this script and copies the record
back), 3 draws by default (the deep-learning gate's window) (10 Nov 2026; 30 at most until 12 Dec 2026). The lockbox draws
are left out of the score and the day lines; each retrain's own validation split still contains the lockbox period,
as in the tuner (LOCKBOX_NOTE), and the result says so.

Run again (18 Dec 2026): a deep-learning retrain starts from a random initialisation, so two runs of the same values
on the same draws differ, and the Backtests page can repeat a finished run to show that spread (backtests.js). Such
a record carries `through` - the newest draw the run may see: the run reads a copy of the game's training data cut
at that date (src/BacktestPin.py), so it walks the very draws of the first run whatever came in since - and
`replay` - the values the first run ran with, laid over what is served today (with_replay) in place of the tried
values. A run that cannot walk those draws, or cannot be given those values, fails in words before it trains.
A value the first run took from a default that has moved since is replayed as recorded, not refused. Every
deep-learning result carries `dataSha256`, the fingerprint of the training data up to its newest draw; a repeat
whose `replay` holds one reads data with that fingerprint or fails before it trains (other data is not the same
draws); a first run without one is repeated unchecked. Such a repeat says so in its own result (`dataChecked`
false, 20 Dec 2026) beside the fingerprint of its cut copy, which the later repeats of the same first run are
checked against (`replay.dataSha256From`: the run and the time it was taken at).

    python3 RunBacktest.py --id <id> [--budget SECONDS]
    python3 RunBacktest.py --rows        (the rows and games it covers, as JSON - backtests.js is checked against it)
    python3 RunBacktest.py --gpu-rows    (the rows that run on the GPU worker, as JSON)
"""
import argparse
import contextlib
import json
import math
import os
import signal
import sys
import time
import warnings
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.abspath(__file__))
RECORD_DIR = os.path.join("config", "backtests")
LOCK_FILE = os.path.join(ROOT, "process.lock")
MAX_DAYS = 1000
WRITE_EVERY_SECONDS = 3

# row display name -> (tuner module, strategy key). Kept literal so --rows needs no heavy import.
STATISTICS_ROWS = {
    "Markov Model": "Markov", "MarkovMonteCarlo Model": "MarkovMonteCarlo", "MarkovBayesian Model": "MarkovBayesian",
    "MarkovBayesianEnhanched Model": "MarkovBayesianEnhanced", "PoissonMonteCarlo Model": "PoissonMonteCarlo",
    "PoissonMarkov Model": "PoissonMarkov", "LaplaceMonteCarlo Model": "LaPlaceMonteCarlo",
    "HybridStatisticalModel": "HybridStatistical", "GARCH Model": "Garch", "Regime HMM Model": "RegimeHmm",
}
BOOSTING_ROWS = {
    "XGBoost Model": "XGBoost", "XGBoostMultiLabel Model": "XGBoostMultiLabel", "LightGBM Model": "LightGBM",
    "LightGBMMultiLabel Model": "LightGBMMultiLabel", "CatBoost Model": "CatBoost", "CatBoostMultiLabel Model": "CatBoostMultiLabel",
}
# the deep-learning rows (HyperoptDeepLearning.MODEL_DISPLAY_NAMES): display name -> model type. Lottery games only,
# as the deep-learning tuner (its datasets); the GPU worker runs them
GPU_ROWS = {
    "LSTM Base Model": "lstm_model", "TCN Base Model": "tcn_model", "UnifiedLstmTcn Model": "unified_lstm_tcn_model",
    "UnifiedLstmGruTcn Model": "unified_lstm_gru_tcn_model", "Transformer Model": "transformer_model",
    "GNN Model": "gnn_model", "Autoencoder Model": "autoencoder_model",
}
GPU_DAYS_DEFAULT = 3    # the deep-learning gate's window (src/DeepLearningTuning.DAYS)
GPU_DAYS_MAX = MAX_DAYS   # no limit of its own since 12 Dec 2026 (30 until then): each draw is a retrain of about four minutes
# the columns the deep-learning tuner drops (its datasets): lotto's bonus number
GPU_SKIP_LAST_COLUMNS = {"lotto": 1}
LOTTERY_GAMES = ["lotto", "euromillions", "eurodreams", "vikinglotto", "jokerplus", "pick3", "keno"]
# the month games since 1 Dec 2026: backtested (and tuned) by hand only - HyperoptStatistics.BY_HAND_GAME_CONFIG; a
# backtest of one walks at most what leaves 24 months of history before its first draw (window_draws)
MARKET_GAMES = ["crypto", "shares", "cryptoweek", "sharesweek", "cryptomonth", "sharesmonth"]
POSITIONAL = ["pick3", "jokerplus"]
# the rows a positional game does not run (HyperoptStatistics/ModelFactory DISABLED_FOR_PICK3, the multi-label
# boosting rows), and the market rows that only the market games run
NOT_POSITIONAL = {"MarkovBayesian Model", "MarkovBayesianEnhanched Model", "PoissonMarkov Model", "HybridStatisticalModel",
                  "XGBoostMultiLabel Model", "LightGBMMultiLabel Model", "CatBoostMultiLabel Model"}
MARKET_ONLY = {"GARCH Model", "Regime HMM Model"}
# the rows the market games run: their statistical rows on positions, the market rows (no boosting on the markets)
MARKET_ROWS = {"Markov Model", "MarkovMonteCarlo Model", "PoissonMonteCarlo Model", "LaplaceMonteCarlo Model"} | MARKET_ONLY


def games_for(row):
    if row in GPU_ROWS:
        return list(LOTTERY_GAMES)
    if row in MARKET_ONLY:
        return list(MARKET_GAMES)
    games = [g for g in LOTTERY_GAMES if not (g in POSITIONAL and row in NOT_POSITIONAL)]
    return games + ([g for g in MARKET_GAMES] if row in MARKET_ROWS else [])


def covered():
    """{row: [games]} - what this script can backtest."""
    return {row: games_for(row) for row in list(STATISTICS_ROWS) + list(BOOSTING_ROWS) + list(GPU_ROWS)}


def days_max(row):
    return GPU_DAYS_MAX if row in GPU_ROWS else MAX_DAYS


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def json_safe(value):
    """The value with every non-finite number as None (16 Dec 2026). Python writes -inf and nan as -Infinity and NaN,
    which is not JSON: the server could not read such a record and the backtest vanished from its list - a
    deep-learning backtest without a scored draw (validation share 0) has a score of -inf."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


class Record:
    """The request/progress/result file of one backtest, rewritten atomically."""

    def __init__(self, root, backtest_id):
        if not backtest_id or not all(c.isalnum() or c in "-_" for c in backtest_id):
            raise ValueError("a backtest id is letters, digits, - and _")
        self.path = os.path.join(root, RECORD_DIR, f"{backtest_id}.json")
        with open(self.path) as handle:
            self.data = json.load(handle)
        self.last_write = 0.0

    def update(self, force=True, **fields):
        self.data.update(fields)
        if not force and time.time() - self.last_write < WRITE_EVERY_SECONDS:
            return
        self.last_write = time.time()
        tmp = f"{self.path}.tmp"
        with open(tmp, "w") as handle:
            json.dump(json_safe(self.data), handle, indent=1, allow_nan=False)
        os.replace(tmp, self.path)


def make_trial(params, defaults):
    """
    A FixedTrial that answers each setting the objective asks for with `params` (the served or tuned file), else the
    gate's default for it - and records what it answered, so the result says which values were backtested. A value
    outside the search range or the choices is used as it is (scoring what is served is the point; the gate does the
    same).
    """
    import optuna

    class ServedTrial(optuna.trial.FixedTrial):
        def __init__(self):
            super().__init__({})
            self.used = {}
            self.from_default = []

        def _suggest(self, name, distribution):
            if name in params:
                value = params[name]
            else:
                value = defaults(name)
                self.from_default.append(name)
            self._params[name] = value
            self._suggested_params[name] = value
            self._distributions[name] = distribution
            self.used[name] = value
            return value

    return ServedTrial()


def resolve(row, game):
    """(tuner module, objective, defaults table builder) for the row, or raises ValueError with the reason."""
    if row not in covered():
        raise ValueError(f"{row} cannot be backtested here yet (quantum, ensemble, meta-learner and RL rows come later)")
    if game not in covered()[row]:
        raise ValueError(f"{game} does not run {row}")
    if row in STATISTICS_ROWS:
        import HyperoptStatistics as tuner
        strategy = tuner.STRATEGIES[STATISTICS_ROWS[row]]
        return tuner, strategy["objective"], (lambda served: tuner.make_defaults(tuner.served_defaults(game), served))
    import HyperoptBoost as tuner
    from src.BoostingBase import BOOSTING_PARAM_SUFFIXES
    objective = tuner.STRATEGIES[BOOSTING_ROWS[row]]["objective"]
    prefix = objective.prefix
    table = {f"{prefix}{suffix}": default for suffix, _, default in BOOSTING_PARAM_SUFFIXES}
    return tuner, objective, (lambda served: tuner.make_defaults(table, served))


def refit_block(tuner, row, days):
    """
    The draws that share one fit in a backtest of `days` of a boosting row - the gate's for a window of that length,
    set on the tuner - or None for a row that is made anew for every draw.
    """
    if row not in BOOSTING_ROWS:
        return None
    tuner.REFIT_EVERY = tuner.refit_block(days)
    return tuner.REFIT_EVERY


def watch_backtests(tuner, record, captured):
    """Wraps the tuner's Backtester.backtest: progress into the record, the day rows and the loader kept for the result."""
    cls = tuner.Backtester
    original = cls.backtest

    def backtest(self, *args, **kwargs):
        captured["names"] = list(self.models)
        captured["loader"] = self.data_loader_model
        start = kwargs.get("start_index", 100)
        own = kwargs.get("progress_callback")
        started = time.time()

        def progress(done, results):
            captured["results"] = results
            total = captured.get("total") or done
            elapsed = time.time() - started
            record.update(force=done >= total, progress={"done": done, "total": total, "seconds": round(elapsed),
                                                         "eta": round(elapsed / done * (total - done)) if done else None})
            if own is not None:
                own(done, results)

        end = kwargs.get("end_index")
        if end is not None:
            captured["total"] = max(0, end - start)
        kwargs["progress_callback"] = progress
        out = original(self, *args, **kwargs)
        captured["results"] = out
        return out

    cls.backtest = backtest


def day_lines(tuner, captured, game):
    """The scored days (lockbox days left out entirely - never shown): date, hits, profit where the game pays."""
    results = captured.get("results") or []
    names = captured.get("names") or []
    loader = captured.get("loader")
    if not results or not names:
        return [], 0
    name = names[0]
    dates = list(getattr(loader, "dates", []) or [])
    scored = tuner.withhold_lockbox(results, dates)
    withheld = len(results) - len(scored)
    lines = []
    for row in scored:
        i = row.get("index")
        date = dates[i] if isinstance(i, int) and 0 <= i < len(dates) else None
        line = {"date": str(date)[:10] if date is not None else None, "hits": row.get(f"{name}_hits")}
        if isinstance(row.get(f"{name}_profit"), (int, float)):
            line["profit"] = round(float(row[f"{name}_profit"]), 2)
        lines.append(line)
    return lines, withheld


def create_lock():
    try:
        with open(LOCK_FILE, "x") as handle:
            handle.write(str(os.getpid()))
        return True
    except FileExistsError:
        try:
            with open(LOCK_FILE) as handle:
                pid = int(handle.read().strip())
            os.kill(pid, 0)
            return False
        except (ValueError, ProcessLookupError):
            os.remove(LOCK_FILE)   # a stale lock of a dead run
            return create_lock()
        except PermissionError:
            return False


def remove_lock():
    try:
        with open(LOCK_FILE) as handle:
            if handle.read().strip() == str(os.getpid()):
                os.remove(LOCK_FILE)
    except FileNotFoundError:
        pass


def served_params(root, game, values):
    """(tuned file, the values the backtest runs with, the manual values among them)."""
    from src import ParamOverrides as paramOverrides
    tuned_path = os.path.join(root, f"bestParams_{game}.json")
    tuned = json.load(open(tuned_path)) if os.path.exists(tuned_path) else {}
    if values == "tuned":
        return tuned, tuned, []
    params, applied = paramOverrides.apply(tuned, paramOverrides.game_entry(root, game)["overrides"])
    return tuned, params, [{"key": k, "value": v, "tuned": t} for k, v, t in applied]


def own_manual(manual, used):
    """
    The manual values the row itself read (8 Dec 2026): the game's manual values of other rows are in the file the
    backtest starts from, but they changed nothing in this backtest and are not listed with it.
    """
    return [line for line in manual if line["key"] in used]


def with_tried(params, tried):
    """
    (the values with the request's tried ones laid over them, [{key, value, served}]) - try settings, 1 Dec 2026:
    values for this backtest only; `served` is what the backtest would have run with instead (None: the code default).
    """
    if not isinstance(tried, dict) or not tried:
        return params, []
    lines = [{"key": key, "value": tried[key], "served": params.get(key)} for key in sorted(tried)]
    return {**params, **tried}, lines


def same_value(a, b):
    """Two settings' values are the same: 0 and 0.0 are, True and 1 are not."""
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    return a == b


def with_replay(params, replay, share_key=None, defaults_of=None):
    """
    The values of a repeated run (Run again, 18 Dec 2026): what is served today with the first run's own values laid
    over it - every key of replay["values"] set to that value, every key of replay["fromDefault"] taken out, so the
    code default applies as it did then. The request's tried values are not laid over: they are inside the replayed
    values already. The row's validation share (share_key) is not a setting the trial asks for: a first run without
    one among its values trained with the default share, so today's is taken out as well.
    A whole number where today's value is a fraction becomes one: the server's JSON does not tell 0 from 0.0.

    A default that moved (decision of 18 Dec 2026): the record holds the value the first run took from its default,
    so when today's default is another one - the code table was edited, or the served value it is derived from
    changed (a prefixed row's yearsOfHistory follows the bare key) - that key keeps the recorded value instead of
    being taken out: the repeat runs with the first run's values, it is not refused. defaults_of(values) gives
    today's default-for-a-name callable (KeyError: none) for the values without the fromDefault keys; without it
    every fromDefault key is taken out.
    """
    values = replay.get("values") if isinstance(replay, dict) else None
    if not isinstance(values, dict):
        return dict(params)
    out = dict(params)
    laid = {}
    for key, value in values.items():
        if isinstance(value, int) and not isinstance(value, bool) and isinstance(params.get(key), float):
            value = float(value)
        laid[key] = value
    out.update(laid)
    from_default = [key for key in (replay.get("fromDefault") or []) if isinstance(key, str)]
    for key in from_default:
        out.pop(key, None)
    if share_key and share_key not in values:
        out.pop(share_key, None)
    if defaults_of:
        default_for = defaults_of(dict(out))
        for key in from_default:
            if key not in laid:
                continue
            try:
                unmoved = same_value(default_for(key), laid[key])
            except KeyError:
                unmoved = False
            if not unmoved:
                out[key] = laid[key]
    return out


def replay_mismatch(used, replay):
    """
    Why a repeated run would not run with the first run's values, one phrase a setting ([]: it does): `used` is what
    the row's trial answered today from with_replay's values, replay["values"] what the first run ran with. They
    differ when the row reads a setting today that it did not read then (added since) or no longer reads one. A
    default that moved is no reason (with_replay replays the recorded value); the third phrase stays as a guard for
    a value that still comes out as another one. Said before the first retrain, in the record's error: a repeat
    with other values would be left out of its group's figures after hours of training.
    """
    values = replay.get("values") if isinstance(replay, dict) else None
    if not isinstance(values, dict):
        return []
    out = []
    for key in sorted(set(used) | set(values)):
        if key not in values:
            out.append(f"{key} is read today and was not then (now {used[key]!r})")
        elif key not in used:
            out.append(f"{key} is no longer read (then {values[key]!r})")
        elif not same_value(used[key], values[key]):
            out.append(f"{key} is {used[key]!r} now and was {values[key]!r}")
    return out


def tried_lines(tried):
    """A repeated run's tried values as the lines a finished record holds: its first run's, kept as they are."""
    if isinstance(tried, list):
        return [line for line in tried if isinstance(line, dict) and isinstance(line.get("key"), str)]
    if isinstance(tried, dict):
        return [{"key": key, "value": tried[key], "served": None} for key in sorted(tried)]
    return []


# the checkout whose cut copy of the training data is in use (pinned_data), for the stop handler: os._exit skips
# every finally
PINNED_ROOT = None


@contextlib.contextmanager
def pinned_data(root, game, through, fingerprint=None, taken=None):
    """
    The folder a deep-learning backtest reads its draws from: the game's training data, or - for a record with
    `through` (Run again, 18 Dec 2026) - a copy of it cut at that date (src/BacktestPin.py), removed when the run
    ends, however it ends. fingerprint: the first run's (replay["dataSha256"]); the cut copy has to carry the same
    one, or the run fails here, before it trains (ValueError). None: a first run from before the fingerprint, so
    the data is not checked.
    taken (20 Dec 2026): replay["dataSha256From"], when the fingerprint was taken at an unchecked repeat of a first
    run that holds none - the check is the same, its words name that repeat.
    """
    data_path = os.path.join(root, "data", "trainingData", game)
    if not through:
        yield data_path
        return
    from src import BacktestPin as backtestPin
    global PINNED_ROOT
    PINNED_ROOT = root
    try:
        pinned = backtestPin.pinned_path(root, game)
        cut = backtestPin.cut_copy(data_path, pinned, through)
        backtestPin.check_fingerprint(cut["sha256"], fingerprint, through, taken)
        yield pinned
    finally:
        backtestPin.remove(root)
        PINNED_ROOT = None


def data_fingerprint(data_path, newest):
    """
    The fingerprint of the training data a deep-learning run reads, up to its newest draw (src/BacktestPin.
    fingerprint, 18 Dec 2026): written into the result, so that a repeat can tell that it reads the same data.
    None when there is no draw or it cannot be made - it never costs a run its record, and a result without one is
    repeated unchecked.
    """
    if not newest:
        return None
    try:
        from src import BacktestPin as backtestPin
        return backtestPin.fingerprint(data_path, newest)
    except Exception as error:   # noqa: BLE001 - the record matters more than its fingerprint
        print(f"The fingerprint of the training data could not be made: {error}", file=sys.stderr)
        return None


def data_marks(fingerprint, through, replay):
    """
    What a deep-learning result says about its training data: {"dataSha256"} - its fingerprint, when one could be
    made - and, decision of 20 Dec 2026, {"dataChecked": False} for a pinned run (`through`) whose record handed it
    no fingerprint to be checked against (replay["dataSha256"]): a repeat of a first run from before 18 Dec 2026.
    Its data may differ from the first run's, so the result says that it ran unchecked, and its own fingerprint is
    what the later repeats are checked against (backtests.js). A checked repeat and a first run carry no such key.
    """
    from src import BacktestPin as backtestPin
    expected = replay.get("dataSha256") if isinstance(replay, dict) else None
    unchecked = bool(through) and not backtestPin.has_fingerprint(expected)
    return {**({"dataSha256": fingerprint} if fingerprint else {}), **({"dataChecked": False} if unchecked else {})}


def gate_of(tuned, row):
    """The weekend gate's scores of this row on its own window (comparable when the windows are the same size)."""
    gate = (tuned.get("tuningGate") or {}).get(row) or {}
    return {"date": gate.get("date"), "windowDays": gate.get("window_days"), "incumbent": gate.get("incumbent"),
            "default": gate.get("default"), "decision": gate.get("decision"),
            # the deep-learning gate's aim (3 Dec 2026): a gate that scored variety is not on a backtest's scale
            "aim": gate.get("aim"),
            # the boosting gate's refit block and the ticket its scores are of (2026-12-28; None: a record from before)
            "refitEvery": gate.get("refit_every"), "ticket": gate.get("ticket")} if gate else None


def run(record, budget):
    record.data.pop("phase", None)   # the worker's word while it was starting (worker/remote-backtest.sh)
    req = record.data
    game, row, days, values = req.get("game"), req.get("row"), int(req.get("days") or 0), req.get("values", "served")
    if not 1 <= days <= days_max(row):
        raise ValueError(f"days must be 1 to {days_max(row)}")
    if row in GPU_ROWS:
        if game not in covered()[row]:
            raise ValueError(f"{game} does not run {row}")
        return run_deep_learning(record, budget, game, row, days, values)
    if req.get("through") or req.get("replay"):
        raise ValueError(f"{row} repeats the same result on the same draws: a pinned repeat is for the deep-learning rows only")
    tuner, objective, defaults_for = resolve(row, game)
    from src.Lockbox import load_or_warn
    from HyperoptStatistics import ALL_GAME_CONFIG as GAME_CONFIG

    root = os.getcwd()
    tuned, params, manual = served_params(root, game, values)
    params, tried = with_tried(params, req.get("tried"))
    # the tuner's module globals its objective reads, as its own __main__ sets them
    tuner.LOCKBOX = load_or_warn(root)
    tuner.SERVED_KENO_SUBSETS = tuner.keno_subsets_served(params) if game == "keno" else None
    tuner.TRIAL_TIMEOUT_SECONDS = max(60, int(budget))
    refit = refit_block(tuner, row, days)
    cfg = GAME_CONFIG[game]
    data_path = os.path.join(root, "data", "trainingData", game)

    captured = {}
    watch_backtests(tuner, record, captured)
    trial = make_trial(params, defaults_for(params))
    # manual: only the row's own (8 Dec 2026) - known once the objective has read its settings, so none while it runs
    record.update(status="running", startedAt=now_iso(), pid=os.getpid(), manual=[], tried=tried,
                  progress={"done": 0, "total": days, "seconds": 0, "eta": None})
    started = time.time()
    import optuna
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            score = objective(trial, game, data_path, cfg, days, None)
    except optuna.TrialPruned:
        done = (record.data.get("progress") or {}).get("done", 0)
        record.update(status="out of time", finishedAt=now_iso(), seconds=round(time.time() - started),
                      error=f"stopped after {done} of {days} days: the backtest's budget of {round(budget / 60)} min ran out "
                            "(it must end before the next scheduled run); try fewer days")
        return 4
    lines, withheld = day_lines(tuner, captured, game)
    tuning = trial.user_attrs.get("tuning") or {}
    finite = isinstance(score, (int, float)) and score == score and score not in (float("inf"), float("-inf"))
    record.update(
        status="done", finishedAt=now_iso(), seconds=round(time.time() - started), manual=own_manual(manual, trial.used),
        result={
            "score": float(score) if finite else None, "tuning": tuning, "days": lines, "lockboxWithheld": withheld,
            "values": trial.used, "fromDefault": sorted(set(trial.from_default)),
            # a tried setting the row never asked for changed nothing
            "triedUnused": sorted(line["key"] for line in tried if line["key"] not in trial.used),
            "gate": gate_of(tuned, row),
            # one fit for so many draws in this backtest (the served row is fitted every day), and the ticket scored
            **({"refitEvery": refit, "ticket": trial.user_attrs.get("ticket")} if refit else {}),
        })
    return 0


def weights_note(share):
    """
    What a deep-learning backtest's weights are, in words, for its record (tuning["weights"], 2026-12-22, the second
    audit's dl-core-and-fixes-4). A backtest starts in an empty model folder: its first draw trains from a new
    initialisation and each later draw continues from the draw before, as a tuner trial does. The served row
    continues from its stored weights every day, so it has had more training than the backtest's few draws - with a
    validation share of 0 nothing but the time budget ends a day's training, and the difference is the whole
    schedule. The record says so; the served row's own count is on its day-file entry (src/WeightsStamp.py) and in
    the Models drawer.
    """
    note = ("starts from fresh weights: the first draw trains from a new initialisation, each later draw continues "
            "from the draw before it")
    if share == 0:
        return (note + "; the served row trains on every draw and continues from its stored weights day after day, "
                       "so it has had more training than this backtest gives (its epochs since its last fresh start: Models drawer)")
    return note + "; the served row continues from its stored weights, where the warm-start guard keeps the better of the two"


def deep_learning_result(game, result, history, lockbox, share, helpers):
    """
    What a deep-learning backtest's record holds of the child's answer: (tuning, day lines, lockbox draws withheld,
    draws rebuilt). result is HyperoptDeepLearning.predict's tuple, history the rebuilt draws oldest first as
    (date, result), share the validation share the row trained with.
    """
    from src import DeepLearningTuning as dlt
    from src.Lockbox import covers

    hits, _, day_excess, day_losses, verdicts, day_variety = result
    dates = [entry[0] for entry in history]
    results = [entry[1] for entry in history]
    # the lockbox draws: retrained (the tuner does not withhold them) but left out of the score and the day lines
    # the child's lists are about the draws it read itself: the same number of draws as read here and, where the
    # child names them (since 17 Dec 2026), the same dates - a draw that came in between the two reads shifts them
    told = day_variety.get("dates")
    aligned = len(dates) == len(day_excess) and (told is None or told == [str(d)[:10] for d in dates])
    if not aligned:
        dates = [None] * len(day_excess)
    keep = [i for i, d in enumerate(dates) if not covers(lockbox, d)]
    withheld = len(day_excess) - len(keep)
    # The book (src/BacktestBook.py, 17 Dec 2026): each retrain's ticket against the draw it was made for, per draw,
    # over the draws outside the lockbox. Without it (the draws could not be lined up with the retrains) the record
    # keeps the tuner's one total - on the same pairing since 17 Dec 2026 - which cannot be split by draw, so it is
    # left out when a lockbox draw is in the window, and also when a lockbox is declared and the draws carry no
    # date to tell. The book never costs a finished run its record.
    book, totals, backtestBook = None, None, None
    try:
        from src import BacktestBook as backtestBook
        if aligned:
            book = backtestBook.book(game, day_variety["tickets"], results, helpers)
            totals = backtestBook.totals(game, [book[i] for i in keep])
    except Exception as error:   # noqa: BLE001 - the record matters more than its book
        print(f"The book of the tickets could not be made: {error}", file=sys.stderr)
        book, totals = None, None
    blind = bool(lockbox) and not aligned
    tuner_hits = None if withheld or blind else hits
    tuning = dlt.day_score([day_excess[i] for i in keep], hits=totals["hits"] if totals else tuner_hits,
                           val_losses=[day_losses[i] for i in keep], verdicts=[verdicts[i] for i in keep],
                           same_tickets=[day_variety["sameTickets"][i] for i in keep],
                           tickets=[day_variety["tickets"][i] for i in keep],
                           # each day's validation window count: no day scored for too few of them is said on the
                           # record as tuning["reason"] (21 Dec 2026; a child without the counts gives none)
                           windows=[(day_variety.get("windows") or [])[i] if i < len(day_variety.get("windows") or []) else None
                                    for i in keep])
    if totals:
        tuning.update({key: totals[key] for key in ("hits_draws", "matched", "numbers", "matched_draws", "matched_chance", "matched_p")})
    else:
        # the tuner's total: every retrain's ticket on its own draw
        # (a child from before 17 Dec 2026 totalled one ticket fewer, each on the draw after its own)
        tuning["hits_draws"] = (0 if tuner_hits is None else sum(1 for ticket in day_variety["tickets"] if ticket) if day_variety.get("hitsPairing")
                                else max(0, len(day_excess) - 1))
    # the book's own pairing, else the pairing the child reported with its total (none: a child from before 17 Dec
    # 2026, whose total set each ticket against the draw after its own)
    pairing = backtestBook.PAIRING if totals else day_variety.get("hitsPairing")
    if pairing:
        tuning["hits_pairing"] = pairing
    # the note is the tuner's, written for its 20%: said as the run was (17 Dec 2026)
    tuning["lockbox"] = ("not withheld: every draw is trained on, the lockbox period included; there is no validation loss" if share == 0
                         else dlt.LOCKBOX_NOTE.replace("20%", f"{round(share * 100)}%"))
    tuning["train_seconds"] = dlt.TRAIN_SECONDS
    tuning["validation_share"] = share
    # where the weights come from, in words (2026-12-22): never the served row's stored ones
    tuning["weights"] = weights_note(share)
    lines = [{"date": str(dates[i])[:10] if dates[i] is not None else None,
              **(backtestBook.line(book[i]) if book else {"hits": None}),
              "excess": day_excess[i], "verdict": verdicts[i], "sameTicket": day_variety["sameTickets"][i]} for i in keep]
    return tuning, lines, withheld, len(day_excess)


def run_deep_learning(record, budget, game, row, days, values):
    """
    A deep-learning row: the deep-learning tuner's trial with the served (or tuned) values - `days` retrains of the
    newest draws, each on the history before it with production's training budget, in a spawned child
    (HyperoptDeepLearning.runPredictInChild) - scored as the tuner scores (src/DeepLearningTuning.day_score).
    A record with `through` walks the draws up to that date instead of the newest ones (pinned_data).
    """
    through = record.data.get("through") or None
    replay = record.data.get("replay")
    fingerprint = replay.get("dataSha256") if isinstance(replay, dict) else None
    taken = replay.get("dataSha256From") if isinstance(replay, dict) else None
    with pinned_data(os.getcwd(), game, through, fingerprint, taken) as data_path:
        return walk_deep_learning(record, budget, game, row, days, values, data_path, through)


def walk_deep_learning(record, budget, game, row, days, values, data_path, through=None):
    """run_deep_learning on the data in data_path: the game's training data, or its copy cut at `through`."""
    import threading
    import HyperoptDeepLearning as hdl
    from src import DeepLearningTuning as dlt
    from src.Lockbox import load_or_warn
    from src.TuningGate import make_defaults

    root = os.getcwd()
    tuned, params, manual = served_params(root, game, values)
    model_type = GPU_ROWS[row]
    prefix = hdl.MODEL_PARAM_PREFIX.get(model_type)
    share_key = f"{prefix}_validationShare" if prefix else "validationShare"
    # Run again (18 Dec 2026): the first run's values in place of today's with the tried ones laid over; the record
    # keeps the first run's tried lines and manual values, which say what those values were
    replay = record.data.get("replay")
    replay = replay if isinstance(replay, dict) and isinstance(replay.get("values"), dict) else None
    if replay:
        # a default that moved since the first run is replayed with the recorded value, not refused (18 Dec 2026)
        params = with_replay(params, replay, share_key,
                             defaults_of=lambda served: make_defaults(dlt.predictor_defaults(prefix, served), served))
        tried = tried_lines(record.data.get("tried"))
        manual = [line for line in (record.data.get("manual") or []) if isinstance(line, dict) and "key" in line]
    else:
        params, tried = with_tried(params, record.data.get("tried"))
    # Predictor.py's values for a key the file lacks, as the deep-learning gate's defaults
    trial = make_trial(params, make_defaults(dlt.predictor_defaults(prefix, params), params))
    model_params = hdl.suggest_model_params(trial, model_type)
    # The row's validation share (src/ValidationSplit.py, 15 Dec 2026): not a setting the tuner searches, so it is
    # read here - a backtest trains as the row is served (or tried). With 0 no draw is held back, so no day has a
    # validation check and the backtest has no score: its hits and its tickets are what there is to read. Each day's
    # verdict on its training draws (src/LearningCheck.check_training, 20 Dec 2026) is on its line, marked as such,
    # never in the score (DeepLearningTuning.day_excess / day_verdict).
    from src import ValidationSplit as validationSplit
    share = validationSplit.clamp_share(params.get(share_key, validationSplit.DEFAULT_SHARE))
    if share_key in params:
        trial.used[share_key] = share
    model_params["validationShare"] = share
    # keno's tickets are bets on the subset sizes that are served (HyperoptDeepLearning.tuned_keno_subset_sizes reads
    # them from the settings file in the training child): not a value of the row, so the record names them
    keno_subsets = list(hdl.tuned_keno_subset_sizes(game)) if game == "keno" else None
    if replay:
        differs = replay_mismatch(trial.used, replay)
        then = replay.get("kenoSubsets")
        if isinstance(then, list) and keno_subsets is not None and sorted(then) != sorted(keno_subsets):
            differs.append(f"keno's subset sizes are {sorted(keno_subsets)} now and were {sorted(then)}")
        if differs:
            raise ValueError("this run cannot be repeated with the values of the first run: " + "; ".join(differs) + " - start a new backtest")
    model_path = os.path.join(root, "data", "hyperOptCache", "models", model_type)
    os.makedirs(model_path, exist_ok=True)
    hdl.clearFolder(model_path)
    progress_path = os.path.join(root, "data", "hyperOptCache", f"backtest-progress-{record.data.get('id')}.json")
    hdl.TRIAL_TIMEOUT_SECONDS = max(60, int(budget))
    # the draws the child rebuilds, oldest first: (date, result) - read here for the day lines and the book
    history = hdl.helpers.getLatestPrediction(data_path, dateRange=days) or []
    if through:
        # the same draws or none: exactly `days` draws that end on the pin
        from src import BacktestPin as backtestPin
        backtestPin.check(history, days, through)
    # The data's fingerprint up to the newest draw (18 Dec 2026), taken before the training reads it: a repeat is
    # checked against it. A pinned run's is that of its cut copy, which pinned_data has checked against the first run's
    # - or, without one to check against, has not: the result then says so (data_marks, 20 Dec 2026).
    newest = str(history[-1][0])[:10] if history else None
    fingerprint = data_fingerprint(data_path, newest)

    record.update(status="running", startedAt=now_iso(), pid=os.getpid(), manual=own_manual(manual, trial.used), tried=tried,
                  progress={"done": 0, "total": days, "seconds": 0, "eta": None})
    started = time.time()
    finished = threading.Event()

    def watch():
        # the child writes each rebuilt day's value to progress_path (src/DeepLearningTuning.write_progress)
        while not finished.wait(5):
            done = len(dlt.read_progress(progress_path))
            elapsed = time.time() - started
            record.update(force=False, progress={"done": done, "total": days, "seconds": round(elapsed),
                                                 "eta": round(elapsed / done * (days - done)) if done else None})

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    # The file name the tuner's predict() takes and never reads (its data fetcher takes the folder since 19 Dec 2026); a pinned run names the
    # year of its pin all the same, so that it is a file of the data it runs on (the year of today may have none).
    year_file = f"{game}-gamedata-NL-{str(through)[:4] if through else datetime.now().year}.csv"
    import optuna
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = hdl.runPredictInChild(
                None, progress_path, game, model_type, data_path, model_path, year_file,
                skipLastColumns=GPU_SKIP_LAST_COLUMNS.get(game, 0), years_back=model_params["yearsOfHistory"],
                daysToRebuild=days, modelParams=model_params, specialColumnCount=hdl.SPECIAL_COLUMN_COUNTS.get(game, 0),
                trainSeconds=dlt.TRAIN_SECONDS)
    except optuna.TrialPruned:
        finished.set()
        watcher.join()
        done = len(dlt.read_progress(progress_path))
        record.update(status="out of time", finishedAt=now_iso(), seconds=round(time.time() - started),
                      error=f"stopped after {done} of {days} draws: the backtest's budget of {round(budget / 60)} min ran out; "
                            "try fewer draws")
        return 4
    finally:
        finished.set()
        hdl.clearFolder(model_path)
        try:
            os.remove(progress_path)
        except OSError:
            pass
    watcher.join()
    if result is None:
        raise RuntimeError("no draw could be rebuilt (no history in data/trainingData, or the newest draw had a prediction already)")
    tuning, lines, withheld, rebuilt = deep_learning_result(game, result, history, load_or_warn(root), share, hdl.helpers)
    # The newest draw the run walked, lockbox or not (18 Dec 2026): what a repeat is pinned on. The child's own word
    # where it names its draws, else the history read here.
    walked = walked_through(result, history)
    if through and walked != through:
        raise RuntimeError(f"the run walked the draws up to {walked}, not up to its pin {through}")
    if walked != newest:
        # a draw came in between the read here and the child's: the fingerprint is that of the draws it walked
        fingerprint = data_fingerprint(data_path, walked)
    score = tuning.get("score")
    finite = isinstance(score, (int, float)) and math.isfinite(score)
    record.update(
        status="done", finishedAt=now_iso(), seconds=round(time.time() - started),
        progress={"done": rebuilt, "total": days, "seconds": round(time.time() - started), "eta": 0},
        result={"score": float(score) if finite else None, "tuning": tuning, "days": lines, "lockboxWithheld": withheld,
                "through": walked, **data_marks(fingerprint, through, record.data.get("replay")),
                "values": trial.used, "fromDefault": sorted(set(trial.from_default)), "gate": gate_of(tuned, row),
                "triedUnused": sorted(line["key"] for line in tried if line["key"] not in trial.used),
                **({"kenoSubsets": keno_subsets} if keno_subsets is not None else {}),
                "worker": os.uname().nodename})
    return 0


def _self_check_weights():
    """
    python3 -c "import RunBacktest; RunBacktest._self_check_weights()" (2026-12-23): a deep-learning backtest's record
    says in words where its weights come from - fresh ones, never the served row's - and, for a row that trains on
    every draw (validation share 0), that the served row has had more training than the backtest gives. On a made-up
    child answer: nothing is trained or written.
    """
    from datetime import date
    from src.Helpers import Helpers

    row = lambda ticket: [{"name": "TCN Base Model", "predictions": [ticket]}]
    history = [(date(2026, 12, 19), [1, 2, 3]), (date(2026, 12, 20), [4, 5, 6]), (date(2026, 12, 21), [7, 8, 9])]
    variety = {"sameTickets": [0.2, 0.3, 0.4], "tickets": [row([1, 2, 3]), row([4, 0, 0]), row([0, 0, 0])],
               "dates": ["2026-12-19", "2026-12-20", "2026-12-21"], "windows": [700, 701, 702], "hitsPairing": "same draw"}
    result = (0.0, None, [0.01, 0.02, 0.03], [2.31, 2.32, 2.33], ["counts-only"] * 3, variety)
    notes = {}
    for share in (0, 0.2):
        tuning, lines, withheld, rebuilt = deep_learning_result("pick3", result, history, None, share, Helpers())
        assert len(lines) == rebuilt == 3 and withheld == 0 and tuning["validation_share"] == share, (share, tuning)
        notes[share] = tuning["weights"]
        assert notes[share] == weights_note(share) and notes[share].startswith("starts from fresh weights"), notes[share]
    assert "trains on every draw" in notes[0] and "more training than this backtest" in notes[0], notes[0]
    assert "trains on every draw" not in notes[0.2] and "warm-start guard" in notes[0.2], notes[0.2]
    print("RunBacktest weights note OK: a deep-learning backtest's record says it starts from fresh weights")


def _self_check_refit():
    """
    python3 -c "import RunBacktest; RunBacktest._self_check_refit()" (2026-12-28): a boosting backtest shares its fits as
    the weekend gate does on a window of the same length - 90 draws: every 18 - and its record says so; a statistical
    row has no block. A stub Backtester and a made-up game folder: nothing is fitted, the record is a scratch file.
    """
    import tempfile
    import HyperoptBoost as boost
    import HyperoptStatistics as statistics      # before the scratch folder becomes the working one

    saved = {key: getattr(boost, key) for key in ("Backtester", "DataLoader", "REFIT_EVERY", "LOCKBOX", "SERVED_KENO_SUBSETS", "TRIAL_TIMEOUT_SECONDS")}
    seen, cwd = {}, os.getcwd()

    class StubLoader:
        dates = []

        def setDataPath(self, path): pass
        def setGameRange(self, low, high): pass
        def setDrawSize(self, size): pass
        def load_numbers(self, **kwargs):
            return [[1, 2, 3]] * 400, None, None

    try:
        with tempfile.TemporaryDirectory() as scratch:
            os.chdir(scratch)
            os.makedirs(RECORD_DIR)
            gate = {"date": "2026-12-26T12:00:00+00:00", "window_days": 90, "incumbent": 0.26, "decision": "kept", "refit_every": 18, "ticket": None}
            with open("bestParams_pick3.json", "w") as handle:
                json.dump({"tuningGate": {"LightGBM Model": gate}}, handle)
            for days, block in ((90, 18), (30, 7), (360, 72)):
                class StubBacktester:
                    def __init__(self, loader):
                        self.data_loader_model, self.models = loader, {}
                    def add_model(self, name, model):
                        self.models[name] = model
                    def backtest(self, start_index=0, end_index=None, chunksize=None, num_workers=None, **kwargs):
                        model = next(iter(self.models.values()))
                        seen[days] = (model.refit_every, model.refit_anchored, chunksize, num_workers)
                        return [{"index": i, "actual": [1, 2, 3], f"{name}_hits": 1, f"{name}_profit": -1.0} for name in self.models for i in range(start_index, end_index)]
                    def summarize(self, results):
                        return {"models": {name: {} for name in self.models}}
                boost.Backtester, boost.DataLoader = StubBacktester, StubLoader
                boost.REFIT_EVERY = 7      # what the module starts with: the block has to come from the window
                with open(os.path.join(RECORD_DIR, "x.json"), "w") as handle:
                    json.dump({"id": "x", "game": "pick3", "row": "LightGBM Model", "days": days, "values": "served"}, handle)
                record = Record(scratch, "x")
                with contextlib.redirect_stdout(sys.stderr):
                    assert run(record, 600) == 0, record.data.get("error")
                result = record.data["result"]
                assert seen[days][0] == seen[days][2] == block == result["refitEvery"] == boost.refit_block(days) and seen[days][1] is False, (days, seen, result.get("refitEvery"))
                assert result["gate"]["refitEvery"] == 18 and result["gate"]["ticket"] is None and result["ticket"] is None, result["gate"]
            assert refit_block(statistics, "Markov Model", 90) is None and not hasattr(statistics, "REFIT_EVERY")
    finally:
        os.chdir(cwd)
        for key, value in saved.items():
            setattr(boost, key, value)
    print("RunBacktest refit block OK: a boosting backtest over 90 draws is fitted every 18, as the weekend gate, and its record says so")


def walked_through(result, history):
    """The newest draw date of the data a deep-learning run walked, 'YYYY-MM-DD' (None: no draw)."""
    told = (result[5] or {}).get("dates") if isinstance(result, (list, tuple)) and len(result) > 5 and isinstance(result[5], dict) else None
    if told:
        return str(told[-1])[:10]
    return str(history[-1][0])[:10] if history else None


def main():
    parser = argparse.ArgumentParser(description="Backtest one model on one game (Admin > Parameters)")
    parser.add_argument("--id", help="the backtest's id (config/backtests/<id>.json)")
    parser.add_argument("--budget", type=float, default=3 * 3600, help="seconds the backtest may take")
    parser.add_argument("--rows", action="store_true", help="print the rows and games covered, as JSON")
    parser.add_argument("--gpu-rows", action="store_true", help="print the rows that run on the GPU worker, as JSON")
    args = parser.parse_args()
    if args.rows:
        print(json.dumps(covered(), sort_keys=True))
        return 0
    if args.gpu_rows:
        print(json.dumps(sorted(GPU_ROWS)))
        return 0
    os.chdir(ROOT)
    record = Record(ROOT, args.id)
    if not create_lock():
        record.update(status="failed", finishedAt=now_iso(), error="another pipeline run holds process.lock")
        return 3

    def stopped(signum, frame):
        # a deep-learning backtest trains in a spawned child: it goes too, or it would keep the GPU busy
        hdl = sys.modules.get("HyperoptDeepLearning")
        executor = getattr(hdl, "CURRENT_EXECUTOR", None) if hdl else None
        for child in list(getattr(executor, "_processes", {}).values()) if executor else []:
            try:
                child.kill()
            except Exception:  # noqa: BLE001 - gone already
                pass
        record.update(status="stopped", finishedAt=now_iso(), error="stopped by an administrator")
        if PINNED_ROOT:
            # a pinned run's cut copy of the training data (pinned_data): os._exit runs no finally
            try:
                from src import BacktestPin as backtestPin
                backtestPin.remove(PINNED_ROOT)
            except Exception:  # noqa: BLE001 - the next pinned run replaces it
                pass
        remove_lock()
        os._exit(130)

    signal.signal(signal.SIGTERM, stopped)
    signal.signal(signal.SIGINT, stopped)
    try:
        return run(record, args.budget)
    except Exception as e:  # noqa: BLE001 - every failure is said in the record, in words
        record.update(status="failed", finishedAt=now_iso(), error=f"{type(e).__name__}: {e}")
        print(f"Backtest failed: {e}")
        return 1
    finally:
        remove_lock()


if __name__ == "__main__":
    sys.exit(main())
