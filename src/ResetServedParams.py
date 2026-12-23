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

WHAT IT WRITES. Nothing without --write (the default is a dry run that lists every change). With --write, in each
bestParams_<game>.json: the keys that are in a tuner's FIXED_PARAMS for that game and whose value differs. A key
the file does not hold is left alone unless --add-missing (the code default is served for it; the row may not exist
on that game). Nothing else in the file is touched - not the tuningGate records: the gate sees that the served
values are no longer the ones its last record left and starts the out-of-sample count anew (src/TuningGate.py).
Manual overrides (config/paramOverrides.json) are another file and stay as they are.

NEVER WHILE A JOB RUNS. --write refuses while process.lock is held by a live process, and holds the lock itself
while it writes, so no tuner or predictor reads a half-written file or writes over the reset.

    python3 -m src.ResetServedParams                          dry run, every tuner of the chain, every bestParams_<game>.json here
    python3 -m src.ResetServedParams --write                  apply
    python3 -m src.ResetServedParams --tuner HyperoptStatistics --game lotto,keno
    python3 -m src.ResetServedParams --add-missing            also write a fixed key the file does not hold
    python3 -m src.ResetServedParams --self-check

Exit status: 0 done (or nothing to do), 2 a tuner's table could not be read or two tuners fix one key differently
(nothing is written), 3 --write refused because a job holds process.lock.
"""
import argparse
import glob
import importlib
import json
import os
import sys
import tempfile

TUNERS = ("HyperoptStatistics", "HyperoptBoost", "HyperoptRLTicket", "HyperoptEnsemble", "HyperoptQuantum",
          "HyperoptDeepLearning")
DEFAULT_TUNERS = tuple(tuner for tuner in TUNERS if tuner != "HyperoptDeepLearning")   # see the module text
LOCK_NAME = "process.lock"
PREFIX, SUFFIX = "bestParams_", ".json"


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


def plan(served, fixed, add_missing=False):
    """
    ([(key, old, new, tuner, why)] to write, [(key, new, tuner)] the file does not hold). why: "differs", or
    "absent" for a key the file does not hold - written only with add_missing, and then the second list is empty.
    """
    changes, absent = [], []
    for key, (value, tuner) in fixed.items():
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


def run(root, tables, games=None, write=False, add_missing=False, log=print):
    """
    The reset over the bestParams files of `root`. Returns the exit status (see the module text) and the changes:
    (status, {game: [(key, old, new, tuner, why)]}).
    """
    found = games_in(root)
    wanted = [g for g in found if games is None or g in games]
    for game in sorted(set(games or []) - set(found)):
        log(f"{game}: no {PREFIX}{game}{SUFFIX} in {root} - left out")
    plans, conflicts = {}, []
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
        plans[game] = (path, served, *plan(served, fixed, add_missing))
    if conflicts:
        for line in conflicts:
            log(f"CONFLICT: {line}")
        log("Two tuners fix one setting differently: nothing is written.")
        return 2, {}

    total = 0
    for game, (path, served, changes, absent) in plans.items():
        total += len(changes)
        log(f"{game} ({os.path.basename(path)}): {len(changes)} to reset" if changes else f"{game}: nothing to reset")
        for key, old, new, tuner, why in changes:
            was = "not in the file" if why == "absent" else json.dumps(old)
            log(f"  {key}: {was} -> {json.dumps(new)}   ({tuner})")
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
          f"--add-missing; conflicts refuse; {len(real)} tuners' tables read ("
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
    status, _changes = run(args.root, tables, games=games, write=args.write, add_missing=args.add_missing)
    return status


if __name__ == "__main__":
    sys.exit(main())
