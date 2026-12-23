"""
The deep-learning rows' weights stamp (2026-12-22, the second audit's dl-core-and-fixes-9 and dl-core-and-fixes-4).

Every deep-learning row keeps its weights between runs (data/models/<row>/model_<game>.keras.weights.h5, beside the
architecture fingerprint) and starts the next run from them. Two things were on no record:

  which draws the weights have seen. A rebuilt past day (Predictor.py -r, an old hole) started from the live weights,
      which were fitted on draws AFTER that day - with a validation share of 0 on the very draw the rebuilt day
      predicts - and then saved its result over them. The RL policies have a trainedThrough stamp for this since
      21 Dec 2026; the deep-learning rows had none.
  how much the weights have been trained. With a validation share of 0 nothing ends training but the time budget, and
      every day continues from the day before: the served model is a function of the days since its last fresh
      start. A backtest or a tuner trial starts from an empty folder, so it measures a row with another amount of
      training than the one served.

So the weights carry a stamp, model_<game>.keras.stamp.json, written with every save:

  fittedThrough     the newest draw ('YYYY-MM-DD') of the run that saved them: the weights were trained on, or their
                    epoch was chosen on, the draws up to it
  freshStart        the newest draw of the run that started these weights from a fresh initialisation; null when
                    that was before the stamp existed (then countedFrom is the newest draw of the first stamped run)
  cumulativeEpochs  the epochs trained since freshStart (since countedFrom when freshStart is null). A run whose
                    result the warm-start guard put back (Helpers.fit_with_warm_start_guard) adds none: the weights
                    are the ones loaded
  runs              the training runs behind cumulativeEpochs
  epochs            the epochs of the run that saved them
  savedAt           when, UTC

The rule (begin, called by each row's run() once its draws are loaded): a run whose newest draw is AT OR BEFORE the
stamp's fittedThrough is a rebuild or a hole fill. It trains from fresh weights in a temporary folder and the stored
weights, their stamp, the saved model and the performance plot stay exactly as they are; the temporary folder is
removed when run() returns (stamped_run; a folder left behind by a killed child is removed by sweep_stale at the
next deep-learning step, 2026-12-23). "At" is included: the stored weights have had this draw already, so a
day made again (a run killed after its deep-learning step, a forced rebuild of the newest day) does not train them a
second time on the same draws. Its ticket then comes from fresh weights, and the row's record says so (liveWeights
false).

Weights without a stamp (every file saved before 2026-12-22): what they were fitted on is unknown, and the file time
cannot say (the morning run of day D saves weights fitted through the draw of D-1 and the next run reads the draw
dated D: a file-time rule would start every row fresh once). They are treated as unknown = fresh for rebuilds, the
rule of the RL policies: a run that hides draws (skipRows > 0) leaves them alone and trains in a temporary folder, a
live run (skipRows 0) continues from them as before and writes the first stamp. One consequence: until that first
live run, a routine gap fill of missed days trains its older days from fresh weights.

What a run did is on the row as last_training_record (Predictor.py stores it in the day file's row entry as
"trainingRecord"; the Models drawer shows it): epochs, cumulativeEpochs, freshStart, countedFrom, runs, fittedThrough,
warmStart (it started from stored weights), liveWeights (false: trained in a temporary folder, nothing stored),
restored (the guard put the loaded weights back) and validationShare.

The training schedule itself is unchanged (training on every draw was chosen knowingly, 15 Dec 2026): this is the
record of it and the guard for rebuilt days.

    python3 -m src.WeightsStamp        # self-check (trains nothing)
"""

from __future__ import annotations

import functools
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone

STAMP_SUFFIX = ".stamp.json"
WEIGHTS_SUFFIX = ".weights.h5"
TEMP_PREFIX = "dl-past-run-"


def day_key(value):
    """'YYYY-MM-DD' of a date, datetime, timestamp or text; None when it holds none."""
    text = str(value)[:10] if value is not None else ""
    return text if len(text) == 10 and text[4] == "-" and text[7] == "-" else None


def newest_draw(loaded_dates):
    """The newest draw date of a run's loaded draws (Helpers.last_loaded_dates), 'YYYY-MM-DD' or None."""
    keys = [key for key in (day_key(d) for d in (loaded_dates if loaded_dates is not None else [])) if key]
    return max(keys) if keys else None


def model_file(folder, name):
    """The path every row saves its game's model under: <folder>/model_<game>.keras (weights, fingerprint and stamp beside it)."""
    return os.path.join(folder, f"model_{name}.keras")


def stamp_path(model_path):
    return f"{model_path}{STAMP_SUFFIX}"


def read(model_path):
    """The stamp beside model_path, or None (no file, unreadable, not an object)."""
    try:
        with open(stamp_path(model_path), "r") as infile:
            stamp = json.load(infile)
    except (OSError, ValueError):
        return None
    return stamp if isinstance(stamp, dict) else None


def is_past_run(stamp, has_weights, newest, skip_rows=0):
    """
    Whether a run must leave the folder's stored weights alone (see the module docstring): its newest draw is at or
    before the stamp's fittedThrough; or there are weights without a stamp (fitted on unknown draws) and the run hides
    draws. A folder without weights, or a run without a newest draw date, is never one.
    """
    through = day_key((stamp or {}).get("fittedThrough"))
    if through and newest:
        return newest <= through
    return bool(has_weights) and not through and int(skip_rows or 0) > 0


def begin(row, name, loaded_dates, skip_rows=0, log=print):
    """
    Called by a row's run() once its draws are loaded, before it names its model files. Reads the stored weights'
    stamp; for a past run (is_past_run) it points the row at a new temporary folder and switches the weights loading
    off for this run - the row trains from a fresh initialisation there and nothing it saves touches the stored
    files. stamped_run puts the row back and removes the folder when run() returns. Returns the run's state (also
    kept as row._weights_run), which record() reads.
    """
    end(row)   # a run that ended without the decorator's cleanup
    folder = getattr(row, "modelPath", "") or ""
    newest = newest_draw(loaded_dates)
    state = {"name": name, "newest": newest, "folder": folder, "stamp": None, "past": False, "temp": None,
             "load": bool(getattr(row, "loadModelWeights", True))}
    row._weights_run = state
    if not folder:
        return state
    model_path = model_file(folder, name)
    stamp = read(model_path)
    state["stamp"] = stamp
    has_weights = os.path.exists(model_path + WEIGHTS_SUFFIX)
    if is_past_run(stamp, has_weights, newest, skip_rows):
        through = day_key((stamp or {}).get("fittedThrough"))
        state["past"] = True
        state["temp"] = tempfile.mkdtemp(prefix=TEMP_PREFIX)
        row.modelPath = state["temp"]
        row.loadModelWeights = False
        log(f"Weights stamp ({name}, {folder}): the stored weights are fitted through "
            f"{through or 'unknown draws (no stamp)'} and this run's newest draw is {newest or 'unknown'} - a rebuilt "
            f"day: training from fresh weights in a temporary folder, the stored weights stay as they are")
    return state


def end(row):
    """Puts a row back after begin(): its model folder and weights loading as the caller set them, the temporary folder removed."""
    state = getattr(row, "_weights_run", None)
    row._weights_run = None
    if not isinstance(state, dict):
        return
    if state.get("temp"):
        row.modelPath = state["folder"]
        row.loadModelWeights = state["load"]
        shutil.rmtree(state["temp"], ignore_errors=True)


def sweep_stale(max_age_hours=24.0, root=None, log=print):
    """
    Removes the temporary folders of past runs that were never cleaned up: a deep-learning child killed at its
    deadline or by the OOM killer (Predictor.runDeepLearningStepInChild) dies without stamped_run's cleanup, and each
    such folder holds a full set of weights (2026-12-23). Only folders with this module's prefix in the system's
    temporary directory, and only those untouched for max_age_hours - far beyond any child's deadline - so a run that
    is training in one right now (another game's job, a worker) is never touched. Returns the folders removed; never
    raises.
    """
    import time
    removed = []
    root = root or tempfile.gettempdir()
    try:
        names = os.listdir(root)
    except OSError:
        return removed
    limit = time.time() - float(max_age_hours) * 3600.0
    for entry in names:
        folder = os.path.join(root, entry)
        try:
            if not entry.startswith(TEMP_PREFIX) or os.path.islink(folder) or not os.path.isdir(folder):
                continue
            newest = max([os.path.getmtime(folder)] + [os.path.getmtime(os.path.join(folder, f)) for f in os.listdir(folder)])
            if newest < limit:
                shutil.rmtree(folder, ignore_errors=True)
                removed.append(folder)
        except OSError:
            continue
    if removed:
        log(f"Weights stamp: removed {len(removed)} temporary folder(s) of past runs that ended without their cleanup")
    return removed


def stamped_run(run):
    """
    Decorator of a deep-learning row's run(): clears the row's training record before the run and undoes begin()'s
    temporary folder after it, also when the run raises (non-finite weights, a data error).
    """
    @functools.wraps(run)
    def wrapper(self, *args, **kwargs):
        self.last_training_record = None
        try:
            return run(self, *args, **kwargs)
        finally:
            end(self)
    return wrapper


def epochs_of(history):
    """The epochs a Keras History ran (0 for none)."""
    logs = getattr(history, "history", None)
    if not isinstance(logs, dict) or not logs:
        return 0
    return max(len(values) for values in logs.values() if hasattr(values, "__len__"))


def _count(value):
    return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0 else None


def record(row, model, model_path, history):
    """
    Called with every save (Helpers.save_weights_with_fingerprint): writes the stamp beside model_path - in a past
    run that is the temporary folder, so the stored stamp is never touched - and sets row.last_training_record.
    Returns the record; never raises (a stamp that cannot be written is logged: the weights then count as unstamped).
    """
    state = getattr(row, "_weights_run", None)
    state = state if isinstance(state, dict) else {}
    newest = state.get("newest")
    epochs = epochs_of(history)
    warm = bool(getattr(model, "_loaded_weights_from", None))
    restored = warm and bool(getattr(model, "_warm_start_restored", False))
    before = state.get("stamp") if warm and isinstance(state.get("stamp"), dict) else None
    if not warm:
        # a fresh initialisation: no stored weights, another architecture or weights version, a fresh retrain asked
        # on Admin > Parameters, a memorise row, or a past run
        stamp = {"fittedThrough": newest, "freshStart": newest, "cumulativeEpochs": epochs, "runs": 1}
    else:
        counted = _count((before or {}).get("cumulativeEpochs"))
        stamp = {
            "fittedThrough": newest,
            "freshStart": day_key((before or {}).get("freshStart")),
            "cumulativeEpochs": (counted or 0) + (0 if restored else epochs),
            "runs": (_count((before or {}).get("runs")) or 0) + 1,
        }
        if stamp["freshStart"] is None:
            # weights from before the stamp: their fresh start is not known, the count starts with this run
            stamp["countedFrom"] = day_key((before or {}).get("countedFrom")) or newest
    stamp["epochs"] = epochs
    stamp["savedAt"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        tmp = stamp_path(model_path) + ".tmp"
        with open(tmp, "w") as outfile:
            json.dump(stamp, outfile, indent=2)
        os.replace(tmp, stamp_path(model_path))
    except OSError as error:
        print(f"Failed to write the weights stamp for {model_path}: {error}")
    share = getattr(row, "validationShare", None)
    result = {key: stamp.get(key) for key in ("epochs", "cumulativeEpochs", "freshStart", "runs", "fittedThrough")}
    if "countedFrom" in stamp:
        result["countedFrom"] = stamp["countedFrom"]
    result["warmStart"] = warm
    result["liveWeights"] = not state.get("past", False)
    if restored:
        result["restored"] = True
    if isinstance(share, (int, float)) and not isinstance(share, bool):
        result["validationShare"] = float(share)
    row.last_training_record = result
    return result


def saved_live(row):
    """Whether the row's last run saved to its own folder (False: a past run, trained in a temporary folder)."""
    result = getattr(row, "last_training_record", None)
    return not (isinstance(result, dict) and result.get("liveWeights") is False)


# --- self-check -------------------------------------------------------------------------------------------------

def _self_check():
    from datetime import date

    class History:
        def __init__(self, epochs):
            self.history = {"loss": [1.0] * epochs, "val_loss": [1.0] * epochs}

    class Model:
        """Stands in for a Keras model: what the weights loader and the guard leave on it."""
        def __init__(self, loaded=None, restored=False):
            self._loaded_weights_from = loaded
            self._warm_start_restored = restored

    class Row:
        """A deep-learning row as far as the stamp goes: run() loads, begins, 'trains' and saves like the seven rows."""
        def __init__(self, folder):
            self.modelPath = folder
            self.loadModelWeights = True
            self.validationShare = 0.0
            self.seen = []

        @stamped_run
        def run(self, name, dates, skipRows=0, epochs=5, restored=False, fail=False):
            begin(self, name, dates, skipRows, log=lambda *a: None)
            os.makedirs(self.modelPath, exist_ok=True)
            model_path = model_file(self.modelPath, name)
            loaded = model_path + WEIGHTS_SUFFIX if self.loadModelWeights and os.path.exists(model_path + WEIGHTS_SUFFIX) else None
            self.seen.append((self.modelPath, loaded))
            if fail:
                raise RuntimeError("non-finite weights")
            with open(model_path + WEIGHTS_SUFFIX, "w") as handle:
                handle.write(f"weights through {newest_draw(dates)}")
            return record(self, Model(loaded, restored), model_path, History(epochs))

    days = [date(2026, 12, d) for d in range(1, 21)]
    with tempfile.TemporaryDirectory() as root:
        folder = os.path.join(root, "tcn_model")
        path = model_file(folder, "pick3")
        row = Row(folder)

        # an empty folder: a fresh start, stamped with the run's newest draw
        first = row.run("pick3", days[:10], epochs=7)
        assert first == {"epochs": 7, "cumulativeEpochs": 7, "freshStart": "2026-12-10", "runs": 1, "fittedThrough": "2026-12-10",
                         "warmStart": False, "liveWeights": True, "validationShare": 0.0}, first
        assert read(path)["fittedThrough"] == "2026-12-10" and row.modelPath == folder and row._weights_run is None

        # the next draw: continues from the stored weights, the epochs add up, the fresh start stays
        second = row.run("pick3", days[:11], epochs=4)
        assert second["warmStart"] and second["liveWeights"] and second["cumulativeEpochs"] == 11 and second["runs"] == 2
        assert second["freshStart"] == "2026-12-10" and second["fittedThrough"] == "2026-12-11" and "countedFrom" not in second
        assert open(path + WEIGHTS_SUFFIX).read() == "weights through 2026-12-11"

        # a run the guard put back: no epochs added, the stamp still moves to the draws it was checked on
        third = row.run("pick3", days[:12], epochs=9, restored=True)
        assert third["restored"] is True and third["cumulativeEpochs"] == 11 and third["epochs"] == 9 and third["runs"] == 3
        assert read(path)["fittedThrough"] == "2026-12-12"

        # a rebuilt day - newest draw before the stamp, and AT the stamp: fresh weights in a temporary folder, the
        # stored weights and stamp byte for byte as they were, the folder gone afterwards, the row put back
        weights, stamp = open(path + WEIGHTS_SUFFIX).read(), open(stamp_path(path)).read()
        for upto in (8, 12):
            row.seen.clear()
            past = row.run("pick3", days[:upto], skipRows=12 - upto, epochs=3)
            where, loaded = row.seen[0]
            assert where != folder and os.path.basename(where).startswith(TEMP_PREFIX) and loaded is None, row.seen
            assert not os.path.exists(where), "the temporary folder is removed"
            assert past["liveWeights"] is False and past["warmStart"] is False and past["cumulativeEpochs"] == 3
            assert past["freshStart"] == past["fittedThrough"] == day_key(days[upto - 1])
            assert not saved_live(row)
            assert open(path + WEIGHTS_SUFFIX).read() == weights and open(stamp_path(path)).read() == stamp
            assert row.modelPath == folder and row.loadModelWeights is True and row._weights_run is None
        assert sorted(os.listdir(folder)) == sorted(os.path.basename(p) for p in (path + WEIGHTS_SUFFIX, stamp_path(path)))

        # a past run that raises: the row is put back and the folder removed all the same
        row.seen.clear()
        try:
            row.run("pick3", days[:5], skipRows=7, fail=True)
            raise AssertionError("the run must raise")
        except RuntimeError:
            pass
        assert row.modelPath == folder and row.loadModelWeights is True and not os.path.exists(row.seen[0][0])
        assert row.last_training_record is None and saved_live(row)

        # a fresh retrain asked (the caller switched the loading off): on a new draw it is saved over the stored
        # weights and the count restarts; on a rebuilt day it stays in the temporary folder (saved_live False, so
        # Predictor.py keeps the request pending)
        row.loadModelWeights = False
        asked = row.run("pick3", days[:9], skipRows=3)
        assert asked["liveWeights"] is False and not saved_live(row) and row.loadModelWeights is False
        assert read(path)["fittedThrough"] == "2026-12-12"
        fresh = row.run("pick3", days[:13], epochs=6)
        assert fresh["liveWeights"] and not fresh["warmStart"] and fresh["cumulativeEpochs"] == 6 and fresh["runs"] == 1
        assert fresh["freshStart"] == "2026-12-13" and read(path)["freshStart"] == "2026-12-13" and saved_live(row)
        row.loadModelWeights = True

        # another game in the same folder has its own stamp
        other = row.run("lotto", days[:3], epochs=2)
        assert other["liveWeights"] and other["freshStart"] == "2026-12-03" and read(path)["fittedThrough"] == "2026-12-13"

        # weights from before the stamp (a file without one): a run that hides draws leaves them alone, a live run
        # continues from them and starts the count
        old = os.path.join(root, "gnn_model")
        os.makedirs(old)
        oldPath = model_file(old, "keno")
        with open(oldPath + WEIGHTS_SUFFIX, "w") as handle:
            handle.write("weights of 21 Dec")
        legacy = Row(old)
        rebuilt = legacy.run("keno", days[:15], skipRows=5, epochs=2)
        assert rebuilt["liveWeights"] is False and open(oldPath + WEIGHTS_SUFFIX).read() == "weights of 21 Dec" and read(oldPath) is None
        live = legacy.run("keno", days, skipRows=0, epochs=8)
        assert live["liveWeights"] and live["warmStart"] and live["freshStart"] is None and live["countedFrom"] == "2026-12-20"
        assert live["cumulativeEpochs"] == 8 and live["runs"] == 1 and read(oldPath)["fittedThrough"] == "2026-12-20"
        later = legacy.run("keno", days + [date(2026, 12, 21)], epochs=2)
        assert later["cumulativeEpochs"] == 10 and later["countedFrom"] == "2026-12-20" and later["freshStart"] is None and later["runs"] == 2
        # a stamp that cannot be read counts as none
        with open(stamp_path(oldPath), "w") as handle:
            handle.write("{ cut off")
        assert read(oldPath) is None and is_past_run(read(oldPath), True, "2026-12-22", 1) and not is_past_run(read(oldPath), True, "2026-12-22", 0)

    # a past run whose process was killed leaves its folder behind: the sweep removes the old ones with this module's
    # prefix and nothing else - not a recent one (a run may be training in it), not another folder, not a file
    import time
    with tempfile.TemporaryDirectory() as root:
        old_run, recent, other = (os.path.join(root, n) for n in (TEMP_PREFIX + "old", TEMP_PREFIX + "recent", "dl-tuner-check-x"))
        for made in (old_run, recent, other):
            os.makedirs(made)
            with open(os.path.join(made, "model_pick3.keras.weights.h5"), "w") as handle:
                handle.write("weights")
        stray = os.path.join(root, TEMP_PREFIX + "a-file")
        open(stray, "w").close()
        two_days_ago = time.time() - 48 * 3600
        for aged in (old_run, os.path.join(old_run, "model_pick3.keras.weights.h5"), other, stray):
            os.utime(aged, (two_days_ago, two_days_ago))
        assert sweep_stale(24, root=root, log=lambda *a: None) == [old_run]
        assert sorted(os.listdir(root)) == sorted(os.path.basename(p) for p in (recent, other, stray))
        assert sweep_stale(24, root=root, log=lambda *a: None) == [] and sweep_stale(24, root=os.path.join(root, "missing")) == []

    # The record reaches the admin pages (Helpers.generate_model_performance_report -> modelPerformance.json
    # "training_record"): each row's newest one from the day files' newPrediction rows, with that file's date; a row
    # without one, and a row whose entry is no object, get None
    try:
        from src.Helpers import Helpers
    except ImportError:  # run from within src/
        from Helpers import Helpers
    older = {"epochs": 60, "cumulativeEpochs": 60, "freshStart": "2026-12-19", "runs": 1, "fittedThrough": "2026-12-19",
             "warmStart": False, "liveWeights": True, "validationShare": 0.0}
    newer = dict(older, epochs=65, cumulativeEpochs=125, runs=2, fittedThrough="2026-12-20", warmStart=True)
    with tempfile.TemporaryDirectory() as database:
        os.makedirs(os.path.join(database, "pick3"))
        rows = lambda trained: [{"name": "TCN Base Model", "predictions": [[1, 2, 3]], **({"trainingRecord": trained} if trained else {})},
                                {"name": "Markov Model", "predictions": [[4, 5, 6]]},
                                {"name": "GNN Model", "predictions": [[7, 8, 9]], "trainingRecord": "65 epochs"}]
        for name, made, played in (("2026-12-19", older, None), ("2026-12-20", newer, older), ("2026-12-21", None, newer)):
            with open(os.path.join(database, "pick3", f"{name}.json"), "w") as handle:
                json.dump({"realResult": [1, 2, 3], "currentPrediction": rows(played) if name != "2026-12-19" else [],
                           "newPrediction": rows(made), "labels": list(range(10))}, handle)
        Helpers().generate_model_performance_report(database, combinationShuffles=0)
        with open(os.path.join(database, "modelPerformance.json")) as handle:
            models = {m["name"]: m for m in json.load(handle)["games"]["pick3"]["models"]}
        assert models["TCN Base Model"]["training_record"] == dict(newer, date="2026-12-20"), models["TCN Base Model"]["training_record"]
        assert models["Markov Model"]["training_record"] is None and models["GNN Model"]["training_record"] is None

    # the rule on its own
    assert is_past_run({"fittedThrough": "2026-12-12"}, True, "2026-12-12") and is_past_run({"fittedThrough": "2026-12-12"}, True, "2026-12-01")
    assert not is_past_run({"fittedThrough": "2026-12-12"}, True, "2026-12-13", skip_rows=4), "a gap fill ahead of the stamp continues"
    assert not is_past_run(None, False, "2026-12-13", skip_rows=4), "no weights: nothing to protect"
    assert not is_past_run({"fittedThrough": "2026-12-12"}, True, None) and not is_past_run(None, True, None, 0)
    assert newest_draw([datetime(2026, 12, 2), date(2026, 12, 9), "2026-12-05 00:00:00"]) == "2026-12-09" and newest_draw([]) is None
    assert epochs_of(None) == 0 and epochs_of(History(3)) == 3
    print("WeightsStamp self-check passed")


if __name__ == "__main__":
    _self_check()
