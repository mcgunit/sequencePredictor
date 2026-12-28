"""
One-time reset of the served values of the settings the tuners no longer search (decision 2026-12-22, the default
search criteria from the review of 61,788 past trials).

WHY. A setting the default search fixes is still a suggest call with a one-value range, so the gate scores the
served value as it is - but nothing searches it any more, so a value selected under the old ranges, or under a
meaning the setting no longer has (markovBayesianEnhancedMinOccurences 19 on Vikinglotto: a frequency-only row since
21 Dec 2026), stays served until a challenger happens to win. This tool sets them to the fixed values once.

WHAT IT READS. Every tuner module's FIXED_PARAMS: {bestParams key: value, or {game: value} where the value or the
row is a game's own}. A tuner without the table, or with an empty one, has nothing to reset.

The deep-learning rows only when named (2026-12-23; --tuner HyperoptDeepLearning): they are tuned by hand and never in
the weekly chain, their layer and unit sizes were chosen together with the learning rate and window that stay served,
and another size throws a row's trained weights away - nothing would tune the mixture this tool leaves behind.

THE HIGHEST SERVED VALUE (2026-12-28). A setting that is still searched has no fixed value, and one chosen before its
range was cut stays served above it: Joker+ ran its Markov row at order 3 where the tuner searches 1 and 2. A tuner's
SERVED_MAXIMA ({key: {game: highest value}}) lowers such a value to the highest one allowed.

THE ONE-TIME VALUES (2026-12-28). ONE_TIME below: the values one build changes together with the code that reads them,
each named with its game and its reason, listed apart from the fixed ones. They are written
whatever --tuner names, the deep-learning ones too: each is named here. They are values to start from, not fixed ones: after
ONE_TIME_DAYS the tuners have had their turn, and a block is only listed as past, never written again. Where a one-time
value and a maximum name the same setting, the one-time value is written.
A deep-learning row goes on from its stored weights, and a new learning rate or L2 penalty alone does not make it start
anew: such a value is served as meant only when the row's next run trains from new weights. This build's three networks do
that on their first run (the READER_METHOD in the weights' fingerprint), so --write comes before it; the tool says so.

WHAT IT WRITES. Nothing without --write (the default is a dry run that lists every change). With --write, in each
bestParams_<game>.json: the keys that are in a tuner's FIXED_PARAMS for that game and whose value differs. A key
the file does not hold is left alone unless --add-missing (the code default is served for it; the row may not exist
on that game). Nothing else in the file is touched - not the tuningGate records: the gate sees that the served
values are no longer the ones its last record left and starts the out-of-sample count anew (src/TuningGate.py).
Manual overrides (config/paramOverrides.json) are another file and stay as they are; one that hides a value this tool
sets is named, because the row keeps running on the manual value until it is removed on Admin > Parameters.

NEVER WHILE A JOB RUNS. --write refuses while process.lock is held by a live process, and holds the lock itself
while it writes, so no tuner or predictor reads a half-written file or writes over the reset.

    python3 -m src.ResetServedParams                          dry run, every tuner of the chain, every bestParams_<game>.json here
    python3 -m src.ResetServedParams --write                  apply
    python3 -m src.ResetServedParams --tuner HyperoptStatistics --game lotto,keno
    python3 -m src.ResetServedParams --add-missing            also write a fixed key the file does not hold
    python3 -m src.ResetServedParams --self-check

Exit status: 0 done (or nothing to do), 2 a tuner's table could not be read or one key is given two values (nothing is
written), 3 --write refused because a job holds process.lock.
"""
import argparse
import datetime
import glob
import importlib
import json
import os
import sys
import tempfile

try:
    from src.ParamOverrides import game_entry
except ImportError:                                  # run from src/
    from ParamOverrides import game_entry

TUNERS = ("HyperoptStatistics", "HyperoptBoost", "HyperoptRLTicket", "HyperoptEnsemble", "HyperoptQuantum",
          "HyperoptDeepLearning")
DEFAULT_TUNERS = tuple(tuner for tuner in TUNERS if tuner != "HyperoptDeepLearning")   # see the module text
LOCK_NAME = "process.lock"
PREFIX, SUFFIX = "bestParams_", ".json"

# The one-time values: [{"date": the build's day, "why": the reason, "values": {game: {key: value}}, "add": True when a key
# the file does not hold is written too (default: left alone, the code default is served for it)}]. One block per reason.
# A second --write inside those days writes the values again, over what a tuner chose in between: one --write a build.
ONE_TIME_DAYS = 28            # the tuners' turn: the weekly chain tunes every fourth week
DL_PREFIXES = ("tcn_", "unifiedLstmTcn_", "unifiedLstmGruTcn_", "transformer_", "gnn_", "autoencoder_")


def _unified(prefix):
    """The code defaults of a unified network, but its years of history (the self-check holds them to DeepLearningTuning)."""
    values = {"windowSize": 12, "learningRate": 0.0003, "l2Regularization": 0.0001, "dropout": 0.3, "batchSize": 32, "lstmUnits": 32,
              "tcnUnits": 32, "numTcnLayers": 2, "numHeads": 2, "keyDim": 16, "labelSmoothing": 0.05, "epochs": 1000,
              "earlyStopPatience": 20, "reduceLearningRatePatience": 5, "reduceLearningRateFactor": 0.5}
    if prefix == "unifiedLstmGruTcn":
        values["gruUnits"] = 32
    return {f"{prefix}_{key}": value for key, value in values.items()}


ONE_TIME = [
    {"date": "2026-12-28", "why": "Markov at order 3 read a planted repeat of the previous draw at half of what order 1 reads; the best order "
                                  "for it at every strength tried is 1",
     "values": {"jokerplus": {"markovOrder": 1}}},
    {"date": "2026-12-28", "why": "one width on every game, decided with planted signals: at 1.0 (gamma 1.5) about half of one is lost, here about 0.8 is kept",
     "values": {**{game: {"quantumKernel_encodingScale": 0.2, "quantumVqc_encodingScale": 0.2, "classicalSvm_gamma": 0.05}
                   for game in ("pick3", "jokerplus", "lotto", "euromillions", "eurodreams", "vikinglotto", "keno", "crypto")},
                "shares": {"quantumKernel_encodingScale": 0.2}}},
    {"date": "2026-12-28", "why": "the served trees were blind to a planted order of the numbers; these see it",
     "values": {"eurodreams": {"catBoostEstimators": 200, "catBoostLearningRate": 0.1, "catBoostMaxdepth": 2},
                "vikinglotto": {"catBoostEstimators": 200, "catBoostLearningRate": 0.1, "catBoostMaxdepth": 2, "catBoostPreviousDraws": 4},
                "keno": {"catBoostEstimators": 100, "catBoostLearningRate": 0.1, "catBoostMaxdepth": 2, "catBoostPreviousDraws": 4}}},
    {"date": "2026-12-28", "why": "chosen under the training rule that this build retires; back to the code default",
     "values": {"pick3": {"rlTicketLearningRate": 0.05}, "lotto": {"rlTicketLearningRate": 0.05},
                "crypto": {"rlPositionLearningRate": 0.05}, "shares": {"rlPositionLearningRate": 0.05}}},
    {"date": "2026-12-28", "why": "with the served training settings the network does not see a planted order of the numbers, with these it does",
     "values": {"keno": {"unifiedLstmTcn_learningRate": 0.0003, "unifiedLstmGruTcn_learningRate": 0.0003, "unifiedLstmGruTcn_l2Regularization": 0.0001}}},
    {"date": "2026-12-28", "why": "with the served training settings the network saw little or nothing of a planted order of the numbers; the code defaults do better (UnifiedLstmTcn on Vikinglotto still misses it)",
     "values": {"lotto": {**_unified("unifiedLstmGruTcn"),
                          "autoencoder_windowSize": 4, "autoencoder_learningRate": 0.001, "autoencoder_dropout": 0.1,
                          "autoencoder_l2Regularization": 0.00001, "autoencoder_batchSize": 32, "autoencoder_latentDim": 16, "autoencoder_numEncoderLayers": 2},
                "euromillions": {**_unified("unifiedLstmTcn"), **_unified("unifiedLstmGruTcn")},
                "vikinglotto": {**_unified("unifiedLstmTcn"), **_unified("unifiedLstmGruTcn")}}},
]


def _scalar(value):
    return value is None or isinstance(value, (bool, int, float, str))


def check_table(tuner, table):
    """The table as {key: value or {game: value}} or a ValueError that says what is wrong with it."""
    if not isinstance(table, dict):
        raise ValueError(f"{tuner}.FIXED_PARAMS is not a table")
    for key, value in table.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"{tuner}.FIXED_PARAMS: {key!r} is not a parameter name")
        if isinstance(value, dict):
            if not all(isinstance(game, str) and _scalar(v) for game, v in value.items()):
                raise ValueError(f"{tuner}.FIXED_PARAMS[{key!r}]: a per-game entry is {{game: value}}")
        elif not _scalar(value):
            raise ValueError(f"{tuner}.FIXED_PARAMS[{key!r}]: {value!r} is not a value a bestParams file holds")
    return table


def read_tables(tuners=TUNERS, log=print):
    """
    ({tuner: FIXED_PARAMS}, [what could not be read]). The tuner modules are imported from the working folder, on
    the CPU: only their tables are read. A tuner without FIXED_PARAMS fixes nothing.
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"           # the deep-learning tuner imports TensorFlow: no card for a table
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    here = os.getcwd()
    if here not in sys.path:
        sys.path.insert(0, here)
    tables, failed = {}, []
    for tuner in tuners:
        try:
            module = importlib.import_module(tuner)
        except BaseException as e:  # noqa: BLE001 - a tuner that cannot be imported is reported, never guessed
            if isinstance(e, KeyboardInterrupt):
                raise
            failed.append(f"{tuner}: could not be imported ({type(e).__name__}: {str(e)[:200]})")
            continue
        if not hasattr(module, "FIXED_PARAMS"):
            log(f"{tuner}: no FIXED_PARAMS - nothing to reset")
            continue
        try:
            tables[tuner] = check_table(tuner, module.FIXED_PARAMS)
        except ValueError as e:
            failed.append(str(e))
    return tables, failed


def read_maxima(tuners, failed):
    """{key: {game: highest value}} of the tuners' SERVED_MAXIMA (the modules read_tables imported)."""
    out = {}
    for tuner in tuners:
        for key, per_game in (getattr(sys.modules.get(tuner), "SERVED_MAXIMA", None) or {}).items():
            if not isinstance(per_game, dict) or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in per_game.values()):
                failed.append(f"{tuner}.SERVED_MAXIMA[{key!r}] is not {{game: number}}")
                continue
            out[key] = (per_game, tuner)
    return out


def check_one_time(blocks):
    """The one-time blocks, or a ValueError that says what is wrong: a block without its date or reason is no record of anything."""
    seen = {}
    for block in blocks:
        datetime.date.fromisoformat(block["date"])
        if not str(block.get("why") or "").strip():
            raise ValueError(f"ONE_TIME {block['date']}: a block names its reason")
        for game, values in block["values"].items():
            for key, value in values.items():
                if not isinstance(key, str) or not _scalar(value):
                    raise ValueError(f"ONE_TIME {game} {key!r}: {value!r} is not a value a bestParams file holds")
                if (block["date"], game, key) in seen:
                    raise ValueError(f"ONE_TIME names {key} on {game} twice on {block['date']}")
                seen[(block["date"], game, key)] = value
    return blocks


def one_time_for(blocks, game, today):
    """({key: (value, why, add)} of the blocks still in their ONE_TIME_DAYS, a later block's value over an earlier one's; [dates past])."""
    values, past = {}, []
    for block in sorted(blocks, key=lambda b: b["date"]):
        if game not in block["values"]:
            continue
        if (today - datetime.date.fromisoformat(block["date"])).days > ONE_TIME_DAYS:
            past.append(block["date"])
            continue
        for key, value in block["values"][game].items():
            values[key] = (value, block["why"], bool(block.get("add")))
    return values, sorted(set(past))


def hidden_by_override(root, game, key, value):
    """The manual value that is served instead of `value`, as (True, manual value), or (False, None)."""
    record = game_entry(root, game)["overrides"].get(key)
    if isinstance(record, dict) and "value" in record and not same(record["value"], value):
        return True, record["value"]
    return False, None


def same(a, b):
    """Whether two values are the same as a bestParams file writes them (1 and 1.0 are not, nor are true and 1)."""
    return json.dumps(a) == json.dumps(b)


def fixed_for(tables, game):
    """
    ({key: (value, tuner)} of the settings fixed on this game, [conflicts]): a plain value is every game's, a
    {game: value} entry only the games it names. Two tuners that fix one key differently on a game are a conflict.
    """
    out, conflicts = {}, []
    for tuner, table in tables.items():
        for key, value in table.items():
            if isinstance(value, dict):
                if game not in value:
                    continue
                value = value[game]
            if key in out and not same(out[key][0], value):
                conflicts.append(f"{key} on {game}: {out[key][1]} fixes {out[key][0]!r}, {tuner} fixes {value!r}")
                continue
            out.setdefault(key, (value, tuner))
    return out, conflicts


def plan(served, fixed, add_missing=False, maxima=None, one_time=None, game=None):
    """
    ([(key, old, new, tuner, why)] to write, [(key, new, tuner)] the file does not hold). why: "differs", or
    "absent" for a key the file does not hold - written only with add_missing, and then the second list is empty.
    maxima lowers a served value above the game's highest one ("above"); a one-time value ("once", its reason in the
    tuner's place) goes before a maximum on the same key.
    """
    changes, absent = [], []
    once = one_time or {}
    for key, (value, why, add) in once.items():
        if key not in served and not (add or add_missing):
            absent.append((key, value, why))
        elif key not in served or not same(served[key], value):
            changes.append((key, served.get(key), value, why, "once"))
    for key, (per_game, tuner) in (maxima or {}).items():
        value = served.get(key)
        if key in once or key in fixed or game not in per_game or isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if value > per_game[game]:
            changes.append((key, value, per_game[game], tuner, "above"))
    for key, (value, tuner) in fixed.items():
        if key in once:
            continue                     # the same value (run() refuses a clash): listed once, with its reason
        if key not in served:
            if add_missing:
                changes.append((key, None, value, tuner, "absent"))
            else:
                absent.append((key, value, tuner))
        elif not same(served[key], value):
            changes.append((key, served[key], value, tuner, "differs"))
    return changes, absent


def lock_holder(root):
    """The PID of the live process that holds process.lock, else None (no lock, or one its owner left behind)."""
    path = os.path.join(root, LOCK_NAME)
    try:
        with open(path, "r") as handle:
            pid = int(handle.read().strip())
    except (FileNotFoundError, ValueError):
        return None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return None
    except PermissionError:
        return pid
    return pid


def take_lock(root):
    """process.lock for this process (True), or False when a live process holds it. A lock left behind is replaced."""
    path = os.path.join(root, LOCK_NAME)
    for _ in range(2):
        try:
            with open(path, "x") as handle:
                handle.write(str(os.getpid()))
            return True
        except FileExistsError:
            if lock_holder(root) is not None:
                return False
            try:
                os.remove(path)          # its owner is gone
            except FileNotFoundError:
                pass
    return False


def release_lock(root):
    path = os.path.join(root, LOCK_NAME)
    try:
        with open(path, "r") as handle:
            mine = handle.read().strip() == str(os.getpid())
    except FileNotFoundError:
        return
    if mine:
        os.remove(path)


def write_params(path, data):
    """The file replaced in one step, in the tuners' own layout (indent 4, no trailing newline)."""
    folder = os.path.dirname(os.path.abspath(path))
    handle, scratch = tempfile.mkstemp(prefix=".reset-", suffix=".json", dir=folder)
    try:
        with os.fdopen(handle, "w") as out:
            json.dump(data, out, indent=4)
        os.chmod(scratch, os.stat(path).st_mode & 0o777)
        os.replace(scratch, path)
    except BaseException:
        try:
            os.remove(scratch)
        except FileNotFoundError:
            pass
        raise


def games_in(root):
    return sorted(os.path.basename(p)[len(PREFIX):-len(SUFFIX)] for p in glob.glob(os.path.join(root, f"{PREFIX}*{SUFFIX}")))


def run(root, tables, games=None, write=False, add_missing=False, log=print, maxima=None, one_time=(), today=None):
    """
    The reset over the bestParams files of `root`. Returns the exit status (see the module text) and the changes:
    (status, {game: [(key, old, new, tuner, why)]}).
    """
    today = today or datetime.date.today()
    found = games_in(root)
    wanted = [g for g in found if games is None or g in games]
    for game in sorted(set(games or []) - set(found)):
        log(f"{game}: no {PREFIX}{game}{SUFFIX} in {root} - left out")
    plans, conflicts, hidden = {}, [], {}
    for game in wanted:
        path = os.path.join(root, f"{PREFIX}{game}{SUFFIX}")
        try:
            with open(path, "r") as handle:
                served = json.load(handle)
        except (OSError, ValueError) as e:
            log(f"{game}: {os.path.basename(path)} could not be read ({e}) - left out")
            continue
        if not isinstance(served, dict):
            log(f"{game}: {os.path.basename(path)} is not a table of parameters - left out")
            continue
        fixed, clash = fixed_for(tables, game)
        conflicts.extend(clash)
        once, past = one_time_for(one_time, game, today)
        conflicts.extend(f"{key} on {game}: {fixed[key][1]} fixes {fixed[key][0]!r}, the one-time table sets {value!r}"
                         for key, (value, _why, _add) in once.items() if key in fixed and not same(fixed[key][0], value))
        for date in past:
            log(f"{game}: the one-time values of {date} are past (more than {ONE_TIME_DAYS} days old) - not written any more")
        # every value this tool answers for that a manual value hides - set now, or in place already
        wanted_values = {**{key: value for key, (value, _tuner) in fixed.items() if key in served}, **{key: value for key, (value, _why, _add) in once.items()}}
        changes, absent = plan(served, fixed, add_missing, maxima, once, game)
        wanted_values.update({key: new for key, _old, new, _tuner, _why in changes})
        for key, (per_game, _tuner) in (maxima or {}).items():       # a manual value above the highest one, whatever the file holds
            manual = (game_entry(root, game)["overrides"].get(key) or {}).get("value")
            if key not in wanted_values and game in per_game and isinstance(manual, (int, float)) and manual > per_game[game]:
                wanted_values[key] = per_game[game]
        hidden[game] = [(key, value, hidden_by_override(root, game, key, value)[1]) for key, value in wanted_values.items()
                        if hidden_by_override(root, game, key, value)[0]]
        plans[game] = (path, served, changes, absent)
    if conflicts:
        for line in conflicts:
            log(f"CONFLICT: {line}")
        log("One setting is given two values: nothing is written.")
        return 2, {}

    total = 0
    for game, (path, served, changes, absent) in plans.items():
        total += len(changes)
        log(f"{game} ({os.path.basename(path)}): {len(changes)} to reset" if changes else f"{game}: nothing to reset")
        for key, old, new, tuner, why in changes:
            if why == "once":
                continue
            was = "not in the file" if why == "absent" else json.dumps(old)
            log(f"  {key}: {was} -> {json.dumps(new)}   ({tuner}{': the highest value this game searches' if why == 'above' else ''})")
        once = [change for change in changes if change[4] == "once"]
        if once:
            log("  once, with this build:")
            for key, old, new, reason, _why in once:
                log(f"    {key}: {json.dumps(old) if key in served else 'not in the file'} -> {json.dumps(new)}   ({reason})")
        if any(key.startswith(DL_PREFIXES) or tuner == "HyperoptDeepLearning" for key, _old, _new, tuner, _why in changes):
            log("  DEEP LEARNING: a row that has already run on this build keeps the weights trained with the old values, unless its "
                "size or window changes too; to train it from new ones, set one of its settings on Admin > Parameters and remove it again")
        for key, value, manual in hidden[game]:
            log(f"  MANUAL VALUE: {key} runs on {json.dumps(manual)}, set by hand - it hides {json.dumps(value)} until it is removed on Admin > Parameters")
        if absent:
            log("  not in the file, left alone (--add-missing writes them): "
                + ", ".join(f"{key} = {json.dumps(value)}" for key, value, _tuner in absent))
    files = sum(1 for _p, _s, changes, _a in plans.values() if changes)
    done = {game: changes for game, (_p, _s, changes, _a) in plans.items() if changes}
    if not write:
        log(f"Dry run: {total} value(s) in {files} file(s) would be reset. Nothing was written (--write applies it).")
        return 0, done
    if not total:
        log("Nothing to reset: no file was written.")
        return 0, done
    if not take_lock(root):
        log(f"REFUSED: a job is running ({LOCK_NAME} is held by PID {lock_holder(root)}). Nothing was written; run "
            f"this again when no job runs.")
        return 3, {}
    try:
        for game, (path, _served, changes, _absent) in plans.items():
            if not changes:
                continue
            with open(path, "r") as handle:      # read again under the lock: nothing wrote in between
                served = json.load(handle)
            for key, _old, new, _tuner, _why in changes:
                served[key] = new
            write_params(path, served)
    finally:
        release_lock(root)
    log(f"Reset {total} value(s) in {files} file(s). Commit the bestParams files (the next job's push would carry them "
        f"too); the daily run serves the new values from its next start.")
    return 0, done


def _self_check():
    """The rules on a throwaway folder with stand-in tables, then the shape of every tuner's real table."""
    import subprocess

    tables = {
        "TunerA": {"alphaMin": 1, "window": 100, "mode": "linear", "sims": {"keno": 900}, "order": {"lotto": 1}},
        "TunerB": {"depth": 1.0, "onlyB": True},
    }
    said = []
    with tempfile.TemporaryDirectory() as root:
        lotto = {"alphaMin": 9, "mode": "linear", "depth": 1, "order": 3, "sims": 300, "other": [1, 2], "onlyB": 1,
                 "tuningGate": {"Row": {"decision": "kept"}}}
        keno = {"alphaMin": 1, "window": 300, "mode": "log", "sims": 300, "depth": 1.0}
        for game, data in (("lotto", lotto), ("keno", keno)):
            with open(os.path.join(root, f"bestParams_{game}.json"), "w") as out:
                json.dump(data, out, indent=4)
        with open(os.path.join(root, "bestParams_broken.json"), "w") as out:
            out.write("{not json")
        before = {name: open(os.path.join(root, name)).read() for name in os.listdir(root)}

        # 1. the dry run lists and writes nothing
        status, changes = run(root, tables, log=said.append)
        assert status == 0 and {name: open(os.path.join(root, name)).read() for name in os.listdir(root)} == before
        assert [(c[0], c[1], c[2]) for c in changes["lotto"]] == [("alphaMin", 9, 1), ("order", 3, 1), ("depth", 1, 1.0), ("onlyB", 1, True)], changes["lotto"]
        # sims is keno's own, order lotto's own: 300 stays on lotto, keno's order is never written
        assert [(c[0], c[1], c[2]) for c in changes["keno"]] == [("window", 300, 100), ("mode", "log", "linear"), ("sims", 300, 900)], changes["keno"]
        assert any("window = 100" in line and "left alone" in line for line in said), said     # lotto has no window key
        assert any(line.startswith("broken:") and "could not be read" in line for line in said), said
        assert any(line.startswith("Dry run: 7 value(s) in 2 file(s)") for line in said), said

        # 2. --write while a job holds the lock: refused, nothing written
        with open(os.path.join(root, LOCK_NAME), "w") as out:
            out.write(str(os.getppid() if os.getppid() > 1 else os.getpid()))
        status, changes = run(root, tables, write=True, log=said.append)
        assert status == 3 and changes == {} and open(os.path.join(root, "bestParams_lotto.json")).read() == before["bestParams_lotto.json"]
        assert os.path.exists(os.path.join(root, LOCK_NAME)), "another process's lock is never removed"
        # a lock its owner left behind (a PID that is gone) does not block
        gone = subprocess.Popen([sys.executable, "-c", "pass"])
        gone.wait()
        with open(os.path.join(root, LOCK_NAME), "w") as out:
            out.write(str(gone.pid))
        assert lock_holder(root) is None

        # 3. --write: only the fixed keys that differ, the rest of the file as it was, the lock released
        status, changes = run(root, tables, games=["lotto", "nosuch"], write=True, log=said.append)
        assert status == 0 and list(changes) == ["lotto"] and not os.path.exists(os.path.join(root, LOCK_NAME))
        written = json.load(open(os.path.join(root, "bestParams_lotto.json")))
        assert written == {**lotto, "alphaMin": 1, "order": 1, "depth": 1.0, "onlyB": True} and list(written) == list(lotto), written
        assert "window" not in written and written["sims"] == 300 and written["tuningGate"] == lotto["tuningGate"]
        text = open(os.path.join(root, "bestParams_lotto.json")).read()
        assert text == json.dumps(written, indent=4) and '"depth": 1.0' in text and '"onlyB": true' in text
        assert open(os.path.join(root, "bestParams_keno.json")).read() == before["bestParams_keno.json"], "--game lotto leaves keno alone"
        assert any(line.startswith("nosuch: no bestParams_nosuch.json") for line in said)
        assert not [name for name in os.listdir(root) if name.startswith(".reset-")], "no scratch file left"
        # a second run finds nothing
        status, changes = run(root, tables, games=["lotto"], write=True, log=said.append)
        assert status == 0 and changes == {}

        # 4. --add-missing writes a fixed key the file does not hold (a per-game key only on its game)
        status, changes = run(root, {"TunerA": tables["TunerA"]}, games=["lotto"], write=True, add_missing=True, log=said.append)
        written = json.load(open(os.path.join(root, "bestParams_lotto.json")))
        assert status == 0 and written["window"] == 100 and written["sims"] == 300 and [c[0] for c in changes["lotto"]] == ["window"]

        # 5. two tuners that fix one key differently: nothing is written
        status, changes = run(root, {**tables, "TunerC": {"mode": "log"}}, write=True, log=said.append)
        assert status == 2 and changes == {} and open(os.path.join(root, "bestParams_keno.json")).read() == before["bestParams_keno.json"]
        # ... but the same value from two tuners is no conflict
        assert fixed_for({"A": {"k": 1}, "B": {"k": 1}}, "lotto") == ({"k": (1, "A")}, [])

        # 5b. a served value above the highest one its game searches is lowered to it; a value within it, a game the table
        #     does not name and a key the file does not hold are left alone (2026-12-28: Joker+ stayed at order 3)
        maxima = {"deep": ({"lotto": 2, "keno": 3}, "TunerA"), "gone": ({"lotto": 1}, "TunerA")}
        for game, order in (("lotto", 3), ("keno", 3), ("pick3", 9)):
            with open(os.path.join(root, f"bestParams_{game}.json"), "w") as out:
                json.dump({"deep": order, "size": 64, "flag": True}, out, indent=4)
        status, changes = run(root, {}, write=True, maxima=maxima, log=said.append)
        assert status == 0 and changes == {"lotto": [("deep", 3, 2, "TunerA", "above")]}, changes
        assert json.load(open(os.path.join(root, "bestParams_lotto.json"))) == {"deep": 2, "size": 64, "flag": True}

        # 5c. the one-time values: listed apart with their reason, before a maximum on the same key, a key the file does
        #     not hold only when its block says so, never after ONE_TIME_DAYS, and a clash with a fixed value refuses
        with open(os.path.join(root, "bestParams_lotto.json"), "w") as out:
            json.dump({"deep": 3, "size": 64, "flag": True}, out, indent=4)
        once = [{"date": "2026-12-28", "why": "the reason", "values": {"lotto": {"deep": 1, "size": 32, "fresh": 7}}},
                {"date": "2026-12-28", "why": "a new setting", "values": {"lotto": {"scale": 0.2}}, "add": True}]
        day = datetime.date(2026, 12, 28)
        lines = []
        status, changes = run(root, {}, games=["lotto"], maxima=maxima, one_time=once, today=day, log=lines.append)
        assert status == 0 and changes["lotto"] == [("deep", 3, 1, "the reason", "once"), ("size", 64, 32, "the reason", "once"),
                                                    ("scale", None, 0.2, "a new setting", "once")], changes
        assert "  once, with this build:" in lines and "    size: 64 -> 32   (the reason)" in lines and "    scale: not in the file -> 0.2   (a new setting)" in lines, lines
        assert any("left alone" in line and "fresh = 7" in line for line in lines), lines
        # new values of a deep-learning row do not reach weights trained with the old ones: said for the games that have some
        assert not any("DEEP LEARNING" in line for line in lines), lines
        slow = [{"date": "2026-12-28", "why": "r", "values": {"lotto": {"autoencoder_learningRate": 0.001}}, "add": True}]
        run(root, {}, maxima={}, one_time=slow, today=day, log=lines.append)
        assert sum("DEEP LEARNING" in line for line in lines) == 1, lines
        assert json.load(open(os.path.join(root, "bestParams_lotto.json")))["size"] == 64, "a dry run writes nothing"
        assert run(root, {"T": {"size": 48}}, games=["lotto"], write=True, one_time=once, today=day, log=lines.append) == (2, {})
        lines.clear()
        status, changes = run(root, {}, games=["lotto"], write=True, one_time=once, today=day + datetime.timedelta(days=ONE_TIME_DAYS + 1), log=lines.append)
        assert status == 0 and changes == {} and any("are past" in line for line in lines), lines
        # 5d. a manual value is another file, never touched; the one that hides a value is named, also when nothing changes
        os.makedirs(os.path.join(root, "config"), exist_ok=True)
        manual_file = os.path.join(root, "config", "paramOverrides.json")
        with open(manual_file, "w") as out:
            json.dump({"version": 1, "games": {"lotto": {"overrides": {"size": {"value": 128}, "scale": {"value": 0.2}}}}}, out)
        manual_before = open(manual_file).read()
        for _ in range(2):
            lines.clear()
            status, changes = run(root, {}, games=["lotto"], write=True, one_time=once, today=day, log=lines.append)
            assert status == 0 and [line for line in lines if "MANUAL VALUE" in line] \
                == ["  MANUAL VALUE: size runs on 128, set by hand - it hides 32 until it is removed on Admin > Parameters"], lines
        assert changes == {} and json.load(open(os.path.join(root, "bestParams_lotto.json"))) == {"deep": 1, "size": 32, "flag": True, "scale": 0.2}
        assert open(manual_file).read() == manual_before
    for bad in ([{"date": "2026-12-28", "why": "", "values": {}}], [{"date": "x", "why": "y", "values": {}}],
                [{"date": "2026-12-28", "why": "y", "values": {"lotto": {"a": [1]}}}],
                [{"date": "2026-12-28", "why": "y", "values": {"lotto": {"a": 1}}}, {"date": "2026-12-28", "why": "z", "values": {"lotto": {"a": 2}}}]):
        try:
            check_one_time(bad)
        except ValueError:
            continue
        raise AssertionError(bad)

    # 6. a table that is no table is refused with its reason
    for bad in ([1], {"a": [1, 2]}, {"a": {"lotto": {"x": 1}}}, {3: 1}):
        try:
            check_table("T", bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    assert same(1, 1) and not same(1, 1.0) and not same(True, 1) and same("t", "t") and not same(None, 0)

    # 7. the tuners' real tables: every one imports and is a table of values; the statistical tuner's holds the
    #    settings this tool was built for, per game where the value is a game's own
    real, failed = read_tables(log=lambda line: None)
    assert not failed, failed
    assert set(real) == set(TUNERS), sorted(real)
    stats = real["HyperoptStatistics"]
    assert stats["markovBayesianEnhancedMinOccurences"].get("vikinglotto") == 0 and stats["hybridStatisticalModelMinOcurrences"].get("keno") == 1 \
        and "pick3" not in stats["hybridStatisticalModelMinOcurrences"] and stats["markovMinOccurences"] == 1 \
        and stats["poissonMonteCarloNumberOfRecentDraws"] == 100 and stats["markovOrder"].get("lotto") == 1 \
        and "pick3" not in stats["markovOrder"] and {"crypto", "shares", "cryptoweek", "sharesweek"} <= set(stats["garchDist"]) \
        and not {"lotto", "keno", "pick3"} & set(stats["garchDist"]), stats
    refused = []
    top = read_maxima(TUNERS, refused)
    assert not refused and top["markovOrder"][0]["jokerplus"] == 2 and top["markovMcOrder"][0]["pick3"] == 3 and top["markovOrder"][0]["lotto"] == 1, top
    # the one-time values: well formed, and none against a fixed one (a clash would refuse the whole reset)
    for game in {game for block in check_one_time(ONE_TIME) for game in block["values"]}:
        fixed_here, _ = fixed_for(real, game)
        for block in ONE_TIME:
            for key, value in block["values"].get(game, {}).items():
                assert key not in fixed_here or same(fixed_here[key][0], value), (game, key, value, fixed_here[key])
    assert any(block["values"].get("jokerplus", {}).get("markovOrder") == 1 for block in ONE_TIME)
    try:
        from src.DeepLearningTuning import predictor_defaults
    except ImportError:
        from DeepLearningTuning import predictor_defaults
    for prefix in ("unifiedLstmTcn", "unifiedLstmGruTcn"):
        defaults = predictor_defaults(prefix, {})
        assert {key: defaults.get(key) for key in _unified(prefix)} == _unified(prefix), (prefix, _unified(prefix), defaults)
    ae = predictor_defaults("autoencoder", {})
    lotto = next(block["values"]["lotto"] for block in ONE_TIME if "autoencoder_windowSize" in block["values"].get("lotto", {}))
    assert all(value == ae[key] for key, value in lotto.items() if key.startswith("autoencoder_"))
    fixed, conflicts = {}, []
    for game in ("lotto", "keno", "pick3", "crypto"):
        fixed[game], clash = fixed_for(real, game)
        conflicts += clash
    assert not conflicts, conflicts
    # the deep-learning rows are reset only when named (2026-12-23)
    assert build_parser().parse_args([]).tuner.split(",") == list(DEFAULT_TUNERS) == [t for t in TUNERS if t != "HyperoptDeepLearning"]
    assert "garchDist" in fixed["crypto"] and "garchDist" not in fixed["lotto"] and fixed["lotto"]["markovOrder"][0] == 1 \
        and "markovOrder" not in fixed["pick3"]
    print(f"ResetServedParams self-check OK: a dry run writes nothing; --write resets only the fixed keys that differ, per "
          f"game where the table says so, and keeps the rest of the file; never while process.lock is held; "
          f"--add-missing; conflicts refuse; a value above the game's highest is lowered; the one-time values once, with their "
          f"reason; a manual value that hides one is named; {len(real)} tuners' tables read ("
          + ", ".join(f"{name} {len(table)}" for name, table in real.items()) + ")")


def build_parser():
    parser = argparse.ArgumentParser(prog="ResetServedParams", description="Reset the served values of the settings "
                                     "the tuners no longer search (their FIXED_PARAMS). A dry run unless --write.")
    parser.add_argument("--write", action="store_true", help="Rewrite the bestParams files. Without it: a dry run.")
    parser.add_argument("--tuner", type=str, default=",".join(DEFAULT_TUNERS),
                        help="Comma-separated tuner modules (default: all of the weekly chain; HyperoptDeepLearning only when named).")
    parser.add_argument("--game", type=str, default="", help="Comma-separated games (default: every bestParams_<game>.json).")
    parser.add_argument("--add-missing", action="store_true",
                        help="Also write a fixed key the file does not hold (the code default is served for it now).")
    parser.add_argument("--root", type=str, default=os.getcwd(), help="The folder of the bestParams files (default: here).")
    parser.add_argument("--self-check", action="store_true")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.self_check:
        _self_check()
        return 0
    tuners = [t.strip() for t in args.tuner.split(",") if t.strip()]
    unknown = [t for t in tuners if t not in TUNERS]
    if unknown:
        print(f"Unknown tuner(s): {', '.join(unknown)} (known: {', '.join(TUNERS)})")
        return 2
    games = [g.strip() for g in args.game.split(",") if g.strip()] or None
    print(f"ResetServedParams: {'WRITE' if args.write else 'dry run'} on {args.root}")
    left = [t for t in TUNERS if t not in tuners]
    if left:
        print(f"Not read, name them with --tuner to include them: {', '.join(left)}")
    tables, failed = read_tables(tuners)
    for line in failed:
        print(f"NOT READ: {line}")
    if failed:
        print("A tuner's table could not be read: nothing is written. Fix it, or name the tuners to reset with --tuner.")
        return 2
    print("Fixed settings: " + (", ".join(f"{name} {len(table)}" for name, table in tables.items()) or "none"))
    maxima = read_maxima(tuners, failed)
    if failed:
        print("\n".join(f"NOT READ: {line}" for line in failed))
        return 2
    status, _changes = run(args.root, tables, games=games, write=args.write, add_missing=args.add_missing, maxima=maxima,
                           one_time=check_one_time(ONE_TIME))
    return status


if __name__ == "__main__":
    sys.exit(main())
