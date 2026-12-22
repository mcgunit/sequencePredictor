"""
A study's past trials, archived and removed: the fresh start (2026-12-22; docs/tuning.md, "History: continue or
start fresh").

A tuner's Optuna study keeps every trial it ever ran and the sampler learns from all of them. That is the point of
a study - and the wrong thing when the search changed underneath it (other ranges, another objective, another era
of the data): the old trials then steer the new search. Two things are built here, and both do the same to a
study: its trials are written to a compressed JSON file, the file is read back and compared, and only then the
study is deleted - unless a trial was added or finished while the file was written, then nothing is deleted.

1. The fresh start of a run. Every tuner takes --fresh (this run's studies start empty) and --history-from
   <stamp> (the same, once: a study that already carries this stamp or a later one continues). The Hyperopts page's
   "History: start fresh" stamps the row (config/hyperoptFresh.json on the main server) and passes the stamp to the
   run; a later run of the row passes it again, and the weekly chain reads the file itself - so the row's study is
   started fresh once on every machine that tunes it (each has its own db.sqlite3: the main server, the GPU worker,
   the DL360, the fallback folder), the first time it is opened there after the stamp. A study carries the stamp it
   was started fresh for as its user attribute "historyFrom". What is served (bestParams_<game>.json) and the
   gate's records are never touched. A fresh start that still waits in the page's queue counts for no other run
   yet: Cancel withdraws it, and the stamp it replaced counts until its run has started (load_marks).

2. The hand tool:
     python3 src/StudyArchive.py                       every study of this folder's db.sqlite3, by tuner
     python3 src/StudyArchive.py --all                 a dry run: what would be archived and removed
     python3 src/StudyArchive.py --tuner statistics    (statistics, boost, deeplearning, ensemble, quantum, rlticket, other)
     python3 src/StudyArchive.py --study lotto_Markov [--study keno_XGBoost ...]
     ... --write                                       archives and removes; refused while a job runs in the folder
                                                       (looked at again before every study: it stops when one starts)
     ... --storage sqlite:////path/to/db.sqlite3       another storage (its folder is where the archive goes)
   The file needs nothing of this checkout: `python - --all < src/StudyArchive.py` runs it on a worker over ssh.

The archive: data/hyperoptArchive/<study>-<UTC timestamp>.json.gz beside the storage, one file per study -
{format, study, archivedAt, directions, userAttrs, systemAttrs, trialCount, states, trials: [{number, state, value,
values, params, distributions, datetimeStart, datetimeComplete, userAttrs, systemAttrs, intermediateValues}]}.
A value that JSON cannot hold (inf, -inf, nan) is written as that word. The folder ignores itself for git (its own
.gitignore): the daily commit never carries the archives.
"""
import argparse
import gzip
import json
import math
import os
import re
import sys
import time
from datetime import datetime, timezone

ARCHIVE_DIR = os.path.join("data", "hyperoptArchive")
MARKS_FILE = os.path.join("config", "hyperoptFresh.json")
DEFAULT_STORAGE = "sqlite:///db.sqlite3"
ATTR = "historyFrom"
FORMAT = 1
STAMP = re.compile(r"^\d{8}T\d{6}Z$")
ROW = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,63}$")

# Which tuner a study is of, by its name (--tuner). The names are the tuners' own: <game>_<strategy> (statistics,
# boosting), <game>-<model>[-<aim>] (deep learning), <game>-<variant>[_slot_bound] (quantum), <game>-rl_ticket[_gated]
# and <game>-rl_position (RL), <game>-subset_ensemble - each with -<tag> behind it for a study of its own
# (src/SearchRanges.study_name). test/hyperopts.test.js holds these lists against the page's rows.
STATISTICS_ROWS = ("Markov", "MarkovMonteCarlo", "MarkovBayesian", "MarkovBayesianEnhanced", "PoissonMonteCarlo",
                   "PoissonMarkov", "LaPlaceMonteCarlo", "HybridStatistical", "KenoSubsetTuning", "Garch", "RegimeHmm")
BOOST_ROWS = ("XGBoost", "XGBoostMultiLabel", "LightGBM", "LightGBMMultiLabel", "CatBoost", "CatBoostMultiLabel")
DEEPLEARNING_ROWS = ("lstm_model", "tcn_model", "unified_lstm_tcn_model", "unified_lstm_gru_tcn_model",
                     "transformer_model", "gnn_model", "autoencoder_model")
QUANTUM_ROWS = ("quantum_kernel", "quantum_vqc", "classical_svm")
TUNERS = ("statistics", "boost", "deeplearning", "ensemble", "quantum", "rlticket", "other")
_TAG = r"(?:-[A-Za-z0-9]{1,24})?"
_PATTERNS = (
    ("boost", re.compile(rf"^[a-z0-9]+_(?:{'|'.join(BOOST_ROWS)}){_TAG}$")),
    ("statistics", re.compile(rf"^[a-z0-9]+_(?:{'|'.join(STATISTICS_ROWS)}){_TAG}$")),
    ("ensemble", re.compile(rf"^[a-z0-9]+-subset_ensemble{_TAG}$")),
    ("rlticket", re.compile(rf"^[a-z0-9]+-rl_(?:position|ticket|ticket_gated){_TAG}$")),
    ("quantum", re.compile(rf"^[a-z0-9]+-(?:{'|'.join(QUANTUM_ROWS)})(?:_slot_bound)?{_TAG}$")),
    ("deeplearning", re.compile(rf"^[a-z0-9]+-(?:{'|'.join(DEEPLEARNING_ROWS)})(?:-(?:skill|variety))?{_TAG}$")),
)


# the weekly chain's jobs that open the studies (jobs.js keys; test/hyperopts.test.js holds the list against it)
CHAIN_TUNERS = ("hyperoptStatistics", "hyperoptBoost", "hyperoptRLTicket", "hyperoptEnsemble", "hyperoptQuantum",
                "kenoSubsetTuning")


class ArchiveError(Exception):
    """The archive was not written or does not read back: nothing was deleted."""


def tuner_of(study_name):
    for tuner, pattern in _PATTERNS:
        if pattern.match(str(study_name)):
            return tuner
    return "other"


# --- stamps and the rows' marks ---------------------------------------------------------------------------------

def stamp_now(now=None):
    """A UTC instant as letters and digits only (20261222T101500Z): worker/remote-hyperopt.sh passes nothing else."""
    return (now or datetime.now(timezone.utc)).astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _stamp(value):
    return value if isinstance(value, str) and STAMP.match(value) else None


def latest(*stamps):
    """The latest of the stamps that are one (they sort as text); None without any."""
    real = [s for s in map(_stamp, stamps) if s]
    return max(real) if real else None


def parse_history(text):
    """
    --history-from: a stamp for every study of the run, or - a run of several rows - a stamp per row behind it
    ('20261222T101500Z', 'quantum_kernel,20261223T090000Z', '20261222T101500Z,quantum_vqc,20261223T090000Z') ->
    {'': stamp, row: stamp}. ValueError says what is wrong.
    """
    parts = [p.strip() for p in str(text or "").split(",") if p.strip()]
    out = {}
    if parts and STAMP.match(parts[0]):
        out[""] = parts.pop(0)
    if len(parts) % 2:
        raise ValueError("--history-from is a stamp (20261222T101500Z), then row,stamp for a row of its own")
    for row, stamp in zip(parts[0::2], parts[1::2]):
        if not ROW.match(row) or not STAMP.match(stamp):
            raise ValueError(f"--history-from: {row},{stamp} is not a row and a stamp (20261222T101500Z)")
        out[row] = latest(out.get(row), stamp)
    return out


def add_arguments(parser):
    """The two arguments every tuner takes (2026-12-22)."""
    parser.add_argument(
        '--fresh', action='store_true',
        help='Start this run\'s studies fresh: each one\'s trials are archived (data/hyperoptArchive/) and removed '
             'before its first trial, so this run and every later one learn from the new trials only. What is served '
             'and the gate\'s records stay. Default: continue the studies.')
    parser.add_argument(
        '--history-from', type=str, default='',
        help='The same, once: a study that was not started fresh at this stamp (20261222T101500Z) or later is '
             'archived and removed first; one that was continues. The Hyperopts page passes the stamp of the row\'s '
             'last "start fresh"; the weekly chain reads config/hyperoptFresh.json itself.')


def asked(args, now=None, log=print):
    """{'': stamp, row: stamp} from --fresh and --history-from, or None for a run that names neither."""
    history = parse_history(getattr(args, "history_from", ""))
    if getattr(args, "fresh", False):
        history[""] = stamp_now(now)
    if history and log:
        log("History: start fresh - " + ", ".join(
            f"{row or 'every study of this run'} unless started fresh at {stamp} or later" for row, stamp in sorted(history.items())))
    return history or None


def mark_key(tuner, row, game, aim="", tag=""):
    """A row's key in config/hyperoptFresh.json - hyperopts.js freshKey writes the same."""
    return f"{tuner}/{row or ''}/{game}/{aim or ''}/{tag or ''}"


def _still_waiting(root, entry):
    """
    True for a fresh start whose run still waits in the Hyperopts page's queue (config/hyperopts/<id>.json says
    "queued"). It has removed nothing yet and Cancel withdraws it, so the tuners of the weekly chain do not act on
    its stamp before the run has started (2026-12-22): a cancelled request must not have emptied a study here.
    Anything else - running, ended, no record (a worker's folder has none) - counts.
    """
    run = entry.get("hyperopt")
    if not isinstance(run, str) or not re.match(r"^[A-Za-z0-9_-]{1,80}$", run):
        return False
    try:
        with open(os.path.join(root, "config", "hyperopts", f"{run}.json")) as f:
            return json.load(f).get("status") == "queued"
    except (OSError, ValueError, AttributeError):
        return False


def load_marks(root):
    """
    {key: stamp} of config/hyperoptFresh.json under `root`; {} without a readable file. An entry is {at, by,
    hyperopt, before}: `before` is the entry it replaced (hyperopts.js markFresh), which counts while the newer
    fresh start still waits in the queue.
    """
    try:
        with open(os.path.join(root, MARKS_FILE)) as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    out = {}
    for key, value in data.items():
        entry = value if isinstance(value, dict) else {"at": value}
        for _ in range(64):
            if not isinstance(entry, dict):
                break
            stamp = _stamp(entry.get("at"))
            if stamp and not _still_waiting(root, entry):
                out[key] = stamp
                break
            entry = entry.get("before")
    return out


def mark_for(root, tuner, row, game, aim="", tag=""):
    """The row's latest fresh start on the page: its own, or one of every row of the tuner on the game."""
    marks = load_marks(root)
    return latest(marks.get(mark_key(tuner, row, game, aim, tag)), marks.get(mark_key(tuner, "", game, aim, tag)))


# --- the storage ------------------------------------------------------------------------------------------------

def sqlite_path(storage_url):
    """The file of a sqlite storage URL (None for another kind of storage)."""
    url = str(storage_url)
    if not url.startswith("sqlite:///"):
        return None
    return os.path.abspath(url[len("sqlite:///"):])


def root_of(storage_url):
    """The folder the storage's file lives in - where its archive, its marks and its lock are; the working folder
    for a storage that is not a file."""
    path = sqlite_path(storage_url)
    return os.path.dirname(path) if path else os.getcwd()


class _Storage:
    """An RDB storage of this call's own, closed at the end: a tuner forks its trial processes later, and an engine
    must not be carried across a fork (src/HyperoptRunner.make_storage)."""

    def __init__(self, url):
        self.url = url

    def __enter__(self):
        import optuna
        kwargs = {"connect_args": {"timeout": 60}} if sqlite_path(self.url) else {}
        self.storage = optuna.storages.RDBStorage(self.url, engine_kwargs=kwargs)
        return self.storage

    def __exit__(self, *exc):
        try:
            self.storage.remove_session()
            self.storage.engine.dispose()
        except Exception:  # noqa: BLE001 - closing only
            pass
        return False


def _study_id(storage, study_name):
    try:
        return storage.get_study_id_from_name(study_name)
    except KeyError:
        return None


def _states_now(storage, study_name):
    """{state: trials} of the study as the storage holds it this moment - one query, not a read of every trial."""
    from sqlalchemy import text
    with storage.engine.connect() as connection:
        rows = connection.execute(text(
            "SELECT t.state, COUNT(t.trial_id) FROM trials t JOIN studies s ON s.study_id = t.study_id "
            "WHERE s.study_name = :name GROUP BY t.state"), {"name": study_name}).fetchall()
    return {str(getattr(state, "name", state)): int(count) for state, count in rows}


# --- the archive ------------------------------------------------------------------------------------------------

def _plain(value):
    """`value` as JSON holds it: inf, -inf and nan as those words, tuples as lists, keys as text."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_plain(v) for v in value]
    if isinstance(value, datetime):
        return value.isoformat()
    try:
        return _plain(value.item())   # a numpy scalar
    except Exception:  # noqa: BLE001
        return str(value)


def _trial(trial):
    import optuna
    values = list(trial.values) if trial.values is not None else None
    return {
        "number": trial.number,
        "state": trial.state.name,
        "value": _plain(values[0]) if values and len(values) == 1 else None,
        "values": _plain(values),
        "params": _plain(trial.params),
        "distributions": {name: json.loads(optuna.distributions.distribution_to_json(d))
                          for name, d in trial.distributions.items()},
        "datetimeStart": trial.datetime_start.isoformat() if trial.datetime_start else None,
        "datetimeComplete": trial.datetime_complete.isoformat() if trial.datetime_complete else None,
        "userAttrs": _plain(trial.user_attrs),
        "systemAttrs": _plain(trial.system_attrs),
        "intermediateValues": {str(step): _plain(v) for step, v in sorted(trial.intermediate_values.items())},
    }


def study_content(storage, study_name, now=None):
    """What the archive of a study holds (None: no such study)."""
    study_id = _study_id(storage, study_name)
    if study_id is None:
        return None
    trials = sorted(storage.get_all_trials(study_id, deepcopy=False), key=lambda t: t.number)
    states = {}
    for t in trials:
        states[t.state.name] = states.get(t.state.name, 0) + 1
    return {
        "format": FORMAT,
        "study": study_name,
        "archivedAt": (now or datetime.now(timezone.utc)).astimezone(timezone.utc).isoformat(timespec="seconds"),
        # Optuna keeps a trial's times without a zone, in the machine's local time: this is that machine's offset
        "localUtcOffset": time.strftime("%z"),
        "directions": [d.name for d in storage.get_study_directions(study_id)],
        "userAttrs": _plain(storage.get_study_user_attrs(study_id)),
        "systemAttrs": _plain(storage.get_study_system_attrs(study_id)),
        "trialCount": len(trials),
        "states": states,
        "trials": [_trial(t) for t in trials],
    }


def read_archive(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def archive_folder(folder):
    """The archive's folder, made when missing - with a .gitignore of its own, so the daily `git add -A` of the
    main server never commits an archive (decided 2026-12-22: the archives are kept on the machine, not in git)."""
    os.makedirs(folder, exist_ok=True)
    ignore = os.path.join(folder, ".gitignore")
    if not os.path.exists(ignore):
        with open(ignore, "w") as f:
            f.write("*\n")
    return folder


def archive_name(study_name, now=None):
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", str(study_name))
    return f"{safe}-{stamp_now(now)}.json.gz"


def _sync_folder(folder):
    """The archive's new name written to the disk before its study is deleted (2026-12-22): the delete is a sqlite
    commit, which is synced - a power cut between the two must not leave the study gone and its file unnamed."""
    try:
        fd = os.open(folder, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def write_archive(content, folder, now=None):
    """
    `content` (study_content) as <folder>/<study>-<UTC timestamp>.json.gz: written beside its name, read back,
    compared with what was written, and only then moved into place. ArchiveError when any of that fails - the
    caller then deletes nothing.
    """
    tmp = None
    try:
        archive_folder(folder)
        path = os.path.join(folder, archive_name(content["study"], now))
        n = 1
        while os.path.exists(path):   # two archives of one study within a second
            n += 1
            path = os.path.join(folder, archive_name(content["study"], now)[:-len(".json.gz")] + f"-{n}.json.gz")
        text = json.dumps(content, allow_nan=False, sort_keys=True)
        tmp = f"{path}.{os.getpid()}.tmp"
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            f.write(text)
        with open(tmp, "rb") as f:
            os.fsync(f.fileno())
        back = read_archive(tmp)
        if back != json.loads(text) or len(back.get("trials", [])) != content["trialCount"]:
            raise ArchiveError(f"{path} does not read back as it was written")
        os.replace(tmp, path)
        tmp = None
        _sync_folder(folder)
        return path
    except ArchiveError:
        raise
    except Exception as e:  # noqa: BLE001 - a full disk, a folder that is a file, a value JSON cannot hold
        raise ArchiveError(f"the archive of {content.get('study')} could not be written ({type(e).__name__}: {e})") from e
    finally:
        if tmp:
            try:
                os.remove(tmp)
            except OSError:
                pass


def archive_and_remove(study_name, storage_url, folder=None, now=None, log=print):
    """
    The study's trials to its archive file, then the study deleted (optuna.delete_study). Returns {study, trials,
    file} - file None for a study without a trial, which is deleted without an archive - or None when there is no
    such study. ArchiveError: the archive failed and the study is as it was.
    """
    import optuna
    folder = folder or os.path.join(root_of(storage_url), ARCHIVE_DIR)
    with _Storage(storage_url) as storage:
        content = study_content(storage, study_name, now)
        if content is None:
            return None
        path = write_archive(content, folder, now) if content["trialCount"] else None
        # Reading and writing a study of thousands of trials takes up to half a minute. A trial that was added or
        # that finished meanwhile is not in the file: the study stays and the file goes (2026-12-22).
        states = _states_now(storage, study_name)
        if states != content["states"]:
            if path:
                try:
                    os.remove(path)
                except OSError:
                    pass
            raise ArchiveError(f"{study_name} changed while it was archived ({content['states']} read, {states} now): "
                               f"something is writing to it - nothing was removed")
        optuna.delete_study(study_name=study_name, storage=storage)
    if log:
        log(f"{study_name}: {content['trialCount']} trials archived to {path} and removed" if path
            else f"{study_name}: an empty study, removed")
    return {"study": study_name, "trials": content["trialCount"], "file": path}


def ensure(study_name, storage_url, history=None, tuner=None, game=None, row="", aim="", tag="", result_file=None,
           folder=None, now=None, log=print):
    """
    Called by a tuner right before it opens a study. `history` is the run's own asked() ({'': stamp, row: stamp} or
    None); beside it the row's mark in config/hyperoptFresh.json of the storage's folder counts (the weekly chain
    has no argument). With a stamp, a study that does not carry it (or a later one) as "historyFrom" is archived
    and removed, and an empty one carrying the stamp is made in its place - so the tuner's own load_if_exists opens
    that. Idempotent: the next run with the same stamp continues the study.

    Returns None when the study continues, else {from, archivedTrials, archive} - also written as "history" into
    the study's entry of the result file. ArchiveError (nothing deleted) is the caller's failed study: a run asked
    to start fresh never quietly continues on the old trials.
    """
    import optuna
    root = root_of(storage_url)
    history = history or {}
    wanted = latest(history.get(""), history.get(row) if row else None,
                    mark_for(root, tuner, row, game, aim, tag) if tuner and game else None)
    if not wanted:
        return None
    with _Storage(storage_url) as storage:
        study_id = _study_id(storage, study_name)
        if study_id is not None:
            have = _stamp(storage.get_study_user_attrs(study_id).get(ATTR))
            if have and have >= wanted:
                return None
    done = archive_and_remove(study_name, storage_url, folder, now, log=None)
    with _Storage(storage_url) as storage:
        study_id = storage.create_new_study(directions=[optuna.study.StudyDirection.MAXIMIZE], study_name=study_name)
        storage.set_study_user_attr(study_id, ATTR, wanted)
    info = {"from": wanted, "archivedTrials": done["trials"] if done else 0,
            "archive": os.path.basename(done["file"]) if done and done["file"] else None}
    if log:
        log(f"{study_name}: started fresh ({wanted}) - " + (
            f"{info['archivedTrials']} earlier trials archived to {done['file']} and removed" if info["archive"]
            else "no earlier trials"))
    if result_file:
        try:
            from src import TuningResult
            TuningResult.safe_write_result(result_file, study_name, history=info)
        except Exception as e:  # noqa: BLE001 - the page's view only
            if log:
                log(f"{study_name}: could not write the fresh start to the result file ({e})")
    return info


# --- the hand tool ----------------------------------------------------------------------------------------------

def _alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except PermissionError:
        return True
    except (OSError, ValueError, OverflowError):
        return False


def _pid_in(path):
    try:
        with open(path) as f:
            pid = int(f.read().strip())
        return pid if pid > 0 else None
    except (OSError, ValueError):
        return None


def running_job(root):
    """
    What may be using the folder's studies right now, as text - None when nothing is:
    - process.lock with a live PID: a scheduled job of the main server (a tuner of the weekly chain, the predictor,
      the retrain - they share the one lock, and Apply on the Hyperopts page refuses on the same sign);
    - hyperopt.pid with a live PID and no hyperopt.exit: a run of the Hyperopts page in a worker's folder
      (worker/remote-hyperopt.sh);
    - config/scheduler.json naming a tuner of the weekly chain as the job that runs now (jobs.js; its PID alive):
      the moment before that tuner has taken the lock.
    """
    pid = _pid_in(os.path.join(root, "process.lock"))
    if pid and _alive(pid):
        what = ""
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                what = " ".join(p.decode("utf-8", "replace") for p in f.read().split(b"\0") if p)[:120]
        except OSError:
            pass
        return f"a job holds process.lock (PID {pid}{': ' + what if what else ''})"
    pid = _pid_in(os.path.join(root, "hyperopt.pid"))
    if pid and _alive(pid) and not os.path.exists(os.path.join(root, "hyperopt.exit")):
        return f"a hyperopt of the Hyperopts page is running here (hyperopt.pid, PID {pid})"
    try:
        with open(os.path.join(root, "config", "scheduler.json")) as f:
            current = (json.load(f) or {}).get("current") or {}
        if current.get("key") in CHAIN_TUNERS and isinstance(current.get("pid"), int) and _alive(current["pid"]):
            return f"the weekly tuning is running ({current.get('name') or current['key']}, PID {current['pid']})"
    except (OSError, ValueError, AttributeError):
        pass
    return None


def list_studies(storage_url):
    """[(study name, trials)] of the storage, by name. Counted in one query: Optuna's own count reads every trial,
    minutes on the main server's 62,000."""
    from sqlalchemy import text
    with _Storage(storage_url) as storage:
        with storage.engine.connect() as connection:
            rows = connection.execute(text(
                "SELECT s.study_name, COUNT(t.trial_id) FROM studies s LEFT JOIN trials t ON t.study_id = s.study_id "
                "GROUP BY s.study_id, s.study_name")).fetchall()
    return sorted((str(name), int(count)) for name, count in rows)


def select(studies, names=None, tuner=None, everything=False):
    """The (name, trials) pairs a call names, and the names it asked for that the storage does not have."""
    if everything:
        return list(studies), []
    if tuner:
        return [s for s in studies if tuner_of(s[0]) == tuner], []
    have = dict(studies)
    wanted = list(dict.fromkeys(names or []))
    return [(n, have[n]) for n in wanted if n in have], [n for n in wanted if n not in have]


def vacuum(storage_url, log=print):
    """Gives the removed studies' space back to the disk (sqlite keeps a deleted row's pages otherwise)."""
    path = sqlite_path(storage_url)
    if not path:
        return
    import sqlite3
    before = os.path.getsize(path)
    connection = sqlite3.connect(path, timeout=60)
    try:
        connection.execute("VACUUM")
    finally:
        connection.close()
    log(f"{os.path.basename(path)}: {before / 2 ** 20:.1f} MB -> {os.path.getsize(path) / 2 ** 20:.1f} MB")


def main(argv=None, log=print):
    parser = argparse.ArgumentParser(
        prog="StudyArchive",
        description="Archives Optuna studies (data/hyperoptArchive/<study>-<UTC timestamp>.json.gz) and removes them. "
                    "A dry run unless --write; bestParams_<game>.json and the gate's records are never touched.")
    parser.add_argument('--study', action='append', default=[], help='A study by name; repeat it or separate with commas')
    parser.add_argument('--tuner', choices=TUNERS, help='Every study of one tuner')
    parser.add_argument('--all', action='store_true', help='Every study of the storage')
    parser.add_argument('--storage', default=DEFAULT_STORAGE, help=f'The Optuna storage (default {DEFAULT_STORAGE}, in this folder)')
    parser.add_argument('--archive-dir', default=None, help='Where the archives go (default data/hyperoptArchive beside the storage)')
    parser.add_argument('--write', action='store_true', help='Archive and remove (default: only say what would be)')
    parser.add_argument('--no-vacuum', action='store_true', help='Leave the sqlite file its size after removing')
    parser.add_argument('--self-check', action='store_true', help='Run the checks on a temporary storage and exit')
    args = parser.parse_args(argv)
    if args.self_check:
        _self_check()
        return 0
    names = [n.strip() for text in args.study for n in text.split(",") if n.strip()]
    chosen = sum(1 for x in (names, args.tuner, args.all) if x)
    if chosen > 1:
        log("Name one of --study, --tuner and --all")
        return 2
    path = sqlite_path(args.storage)
    if path and not os.path.exists(path):
        log(f"No storage at {path}: nothing to archive")
        return 1
    root = root_of(args.storage)
    folder = args.archive_dir or os.path.join(root, ARCHIVE_DIR)
    studies = list_studies(args.storage)
    log(f"{args.storage} ({root}): {len(studies)} studies, {sum(n for _, n in studies)} trials")
    if not chosen:
        for tuner in TUNERS:
            mine = [s for s in studies if tuner_of(s[0]) == tuner]
            if mine:
                log(f"  {tuner}: {len(mine)} studies, {sum(n for _, n in mine)} trials")
                for name, n in mine:
                    log(f"    {name}  {n}")
        log("Nothing selected: name --study, --tuner or --all (a dry run without --write)")
        return 0
    selected, missing = select(studies, names, args.tuner, args.all)
    for name in missing:
        log(f"  no study named {name}")
    if not selected:
        log("No study matches: nothing to do")
        return 1 if missing else 0
    total = sum(n for _, n in selected)
    if not args.write:
        for name, n in selected:
            log(f"  would archive and remove {name}  {n} trials" if n else f"  would remove {name}  (no trials, no archive)")
        log(f"Dry run: {len(selected)} studies with {total} trials would be archived to {folder} and removed. "
            f"Nothing was changed; --write does it.")
        return 0
    busy = running_job(root)
    if busy:
        log(f"Refused: {busy}. Nothing was changed - run this again when it has finished.")
        return 3
    removed = failed = 0
    for at, (name, _) in enumerate(selected):
        # Removing everything takes a quarter of an hour on the main server: a job that started meanwhile is seen
        # before the next study, and the rest stays (2026-12-22).
        busy = running_job(root) if at else None
        if busy:
            log(f"Refused: {busy}. Stopped after {removed} of {len(selected)} studies - the others are as they were; "
                f"run this again when it has finished.")
            return 3
        try:
            if archive_and_remove(name, args.storage, folder, log=lambda text: log("  " + text)):
                removed += 1
        except ArchiveError as e:
            failed += 1
            log(f"  {name}: {e} - not removed")
    log(f"{removed} of {len(selected)} studies archived to {folder} and removed"
        + (f"; {failed} kept because their archive failed" if failed else ""))
    if removed and not args.no_vacuum:
        try:
            vacuum(args.storage, log=log)
        except Exception as e:  # noqa: BLE001 - the space only
            log(f"The sqlite file keeps its size (VACUUM failed: {e})")
    return 1 if failed else 0


# --- self-check -------------------------------------------------------------------------------------------------

def _self_check():
    import subprocess
    import tempfile
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    quiet = lambda *a, **k: None

    assert tuner_of("lotto_Markov") == "statistics" and tuner_of("keno_KenoSubsetTuning") == "statistics"
    assert tuner_of("cryptoweek_RegimeHmm-r0123456789") == "statistics" and tuner_of("lotto_XGBoostMultiLabel") == "boost"
    assert tuner_of("pick3-lstm_model-variety") == "deeplearning" and tuner_of("jokerplus-lstm_model") == "deeplearning"
    assert tuner_of("lotto-gnn_model-skill-rabc") == "deeplearning" and tuner_of("lotto-subset_ensemble") == "ensemble"
    assert tuner_of("pick3-quantum_vqc_slot_bound") == "quantum" and tuner_of("crypto-classical_svm") == "quantum"
    assert tuner_of("keno-rl_ticket_gated") == "rlticket" and tuner_of("shares-rl_position") == "rlticket"
    assert tuner_of("lotto-rl_ticket") == "rlticket" and tuner_of("something else") == "other"

    assert stamp_now(datetime(2026, 12, 22, 10, 15, 0, tzinfo=timezone.utc)) == "20261222T101500Z"
    assert latest(None, "x", "20261222T101500Z", "20261223T000000Z") == "20261223T000000Z" and latest(None, "") is None
    assert parse_history("") == {} and parse_history("20261222T101500Z") == {"": "20261222T101500Z"}
    assert parse_history("20261222T101500Z,quantum_vqc,20261223T090000Z") == {"": "20261222T101500Z", "quantum_vqc": "20261223T090000Z"}
    assert parse_history("quantum_kernel,20261223T090000Z") == {"quantum_kernel": "20261223T090000Z"}
    for bad in ("2026-12-22", "20261222T101500Z,quantum_vqc", "a b,20261222T101500Z"):
        try:
            parse_history(bad)
            raise AssertionError(bad)
        except ValueError:
            pass
    assert mark_key("statistics", "Markov", "lotto") == "statistics/Markov/lotto//"
    assert mark_key("deeplearning", "gnn_model", "lotto", "variety", "rabc") == "deeplearning/gnn_model/lotto/variety/rabc"
    parser = argparse.ArgumentParser()
    add_arguments(parser)
    assert asked(parser.parse_args([]), log=None) is None
    assert asked(parser.parse_args(["--fresh"]), now=datetime(2026, 12, 22, 10, 15, tzinfo=timezone.utc), log=None) == {"": "20261222T101500Z"}
    assert asked(parser.parse_args(["--history-from", "20261201T000000Z"]), log=None) == {"": "20261201T000000Z"}

    # in memory when the machine offers it: every trial is a sqlite commit, and a disk makes that half a minute
    with tempfile.TemporaryDirectory(dir="/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else None) as root:
        url = f"sqlite:///{os.path.join(root, 'db.sqlite3')}"
        assert root_of(url) == root and sqlite_path("postgresql://x/y") is None
        folder = os.path.join(root, ARCHIVE_DIR)

        def run(name, trials, seed=1):
            study = optuna.create_study(study_name=name, storage=url, direction="maximize", load_if_exists=True,
                                        sampler=optuna.samplers.TPESampler(seed=seed))

            def objective(trial):
                x = trial.suggest_float("x", -1.0, 1.0)
                k = trial.suggest_int("k", 1, 5)
                mode = trial.suggest_categorical("mode", ["linear", "log", None])
                trial.set_user_attr("tuning", {"score": x, "se": float("inf"), "tickets": [[1, 2], [3, 4]]})
                trial.report(x, 0)
                if trial.number % 4 == 3:
                    raise optuna.TrialPruned()
                if trial.number % 5 == 4:
                    return float("-inf")
                return x * k + (1.0 if mode == "log" else 0.0)
            study.optimize(objective, n_trials=trials)
            return study

        study = run("lotto_Markov", 12)
        study.set_user_attr("note", "kept")
        run("lotto_XGBoost", 3)
        run("lotto-gnn_model-variety", 2)
        before = study.get_trials(deepcopy=True)
        assert [t.number for t in before] == list(range(12))
        served = os.path.join(root, "bestParams_lotto.json")
        with open(served, "w") as f:
            json.dump({"markovAlpha": 0.5, "tuningGate": {"Markov Model": {"decision": "kept"}}}, f)
        servedBefore = open(served).read()

        # a dry run changes nothing and says what it would do
        lines = []
        assert main(["--storage", url, "--all"], log=lines.append) == 0
        text = "\n".join(lines)
        assert "3 studies, 17 trials" in text and "would archive and remove lotto_Markov  12 trials" in text and "Dry run" in text, text
        assert not os.path.exists(folder) and dict(list_studies(url)) == {"lotto_Markov": 12, "lotto_XGBoost": 3, "lotto-gnn_model-variety": 2}
        lines = []
        assert main(["--storage", url], log=lines.append) == 0 and any("statistics: 1 studies, 12 trials" in l for l in lines), lines
        lines = []
        assert main(["--storage", url, "--tuner", "boost"], log=lines.append) == 0
        assert any("lotto_XGBoost" in l for l in lines) and not any("lotto_Markov" in l for l in lines), lines
        assert main(["--storage", url, "--all", "--tuner", "boost"], log=quiet) == 2
        assert main(["--storage", url, "--study", "nope"], log=quiet) == 1

        # a failed archive write deletes nothing: the archive folder cannot be made (a file is in its place) ...
        blocked = os.path.join(root, "blocked")
        with open(blocked, "w") as f:
            f.write("a file where the folder would be")
        try:
            archive_and_remove("lotto_Markov", url, os.path.join(blocked, "archive"), log=None)
            raise AssertionError("an archive that cannot be written must raise")
        except ArchiveError:
            pass
        lines = []
        assert main(["--storage", url, "--study", "lotto_Markov", "--archive-dir", os.path.join(blocked, "archive"), "--write"], log=lines.append) == 1
        assert any("not removed" in l for l in lines), lines
        # ... and an archive that does not read back as written
        global read_archive
        real = read_archive
        read_archive = lambda path: {"trials": []}
        try:
            archive_and_remove("lotto_Markov", url, folder, log=None)
            raise AssertionError("an archive that does not read back must raise")
        except ArchiveError:
            pass
        finally:
            read_archive = real
        assert [n for n in os.listdir(folder) if n != ".gitignore"] == [], os.listdir(folder)
        assert dict(list_studies(url))["lotto_Markov"] == 12, "a failed archive leaves the study as it was"
        # ... and a study that changed while it was archived (2026-12-22): a trial added after the read is in no
        # file, so nothing is deleted and the file that misses it does not stay
        global write_archive
        realWrite = write_archive

        def meanwhile(content, where, now=None):
            path = realWrite(content, where, now)
            run(content["study"], 1, seed=3)   # a tuner finishes a trial between the read and the delete
            return path
        run("keno_Markov", 3)
        write_archive = meanwhile
        try:
            archive_and_remove("keno_Markov", url, folder, log=None)
            raise AssertionError("a study that changed while it was archived must not be deleted")
        except ArchiveError as e:
            assert "changed while it was archived" in str(e), e
        finally:
            write_archive = realWrite
        assert dict(list_studies(url))["keno_Markov"] == 4, "the study stays, with the trial that came meanwhile"
        assert [n for n in os.listdir(folder) if n != ".gitignore"] == [], os.listdir(folder)
        done = archive_and_remove("keno_Markov", url, folder, log=None)
        assert done["trials"] == 4 and read_archive(done["file"])["trialCount"] == 4 and "keno_Markov" not in dict(list_studies(url))
        os.remove(done["file"])
        # the archive's name is synced to the disk before the study is deleted
        synced = []
        realSync = os.fsync
        os.fsync = lambda fd: (synced.append(os.path.isdir(f"/proc/self/fd/{fd}")), realSync(fd))[1]
        try:
            run("keno_Markov", 1)
            os.remove(archive_and_remove("keno_Markov", url, folder, log=None)["file"])
        finally:
            os.fsync = realSync
        assert synced == [False, True] or not os.path.isdir("/proc/self/fd"), synced
        kept = optuna.load_study(study_name="lotto_Markov", storage=url).get_trials(deepcopy=True)
        assert [(t.number, t.state, t.value, t.params) for t in kept] == [(t.number, t.state, t.value, t.params) for t in before]

        # --write refuses while a job runs in the folder: process.lock with a live PID, a worker run's hyperopt.pid
        with open(os.path.join(root, "process.lock"), "w") as f:
            f.write(str(os.getpid()))
        lines = []
        assert main(["--storage", url, "--all", "--write"], log=lines.append) == 3 and any("Refused" in l and "process.lock" in l for l in lines), lines
        assert dict(list_studies(url))["lotto_Markov"] == 12
        assert main(["--storage", url, "--all"], log=quiet) == 0, "the dry run is not refused"
        gone = subprocess.Popen([sys.executable, "-c", "pass"])
        gone.wait()
        with open(os.path.join(root, "process.lock"), "w") as f:
            f.write(str(gone.pid))
        assert running_job(root) is None, "a lock left by a dead process holds nothing"
        os.remove(os.path.join(root, "process.lock"))
        with open(os.path.join(root, "hyperopt.pid"), "w") as f:
            f.write(str(os.getpid()))
        assert "hyperopt.pid" in running_job(root)
        with open(os.path.join(root, "hyperopt.exit"), "w") as f:
            f.write("0")
        assert running_job(root) is None, "a finished worker run holds nothing"
        os.remove(os.path.join(root, "hyperopt.pid"))
        os.remove(os.path.join(root, "hyperopt.exit"))
        os.makedirs(os.path.join(root, "config"))
        scheduler = os.path.join(root, "config", "scheduler.json")
        for current, held in (({"key": "hyperoptBoost", "name": "Boosting tuner", "pid": os.getpid()}, True),
                              ({"key": "cryptoPredictor", "name": "Crypto", "pid": os.getpid()}, False),
                              ({"key": "hyperoptBoost", "pid": gone.pid}, False), (None, False)):
            with open(scheduler, "w") as f:
                json.dump({"current": current, "queue": []}, f)
            assert bool(running_job(root)) is held, current
            if held:
                assert main(["--storage", url, "--all", "--write"], log=quiet) == 3 and "weekly tuning" in running_job(root)
        os.remove(scheduler)
        assert dict(list_studies(url))["lotto_Markov"] == 12

        # the archive: its content equals the study, the study is gone, the file ignores itself for git
        when = datetime(2026, 12, 22, 10, 15, 0, tzinfo=timezone.utc)
        done = archive_and_remove("lotto_Markov", url, now=when, log=None)
        assert done["trials"] == 12 and done["file"] == os.path.join(folder, "lotto_Markov-20261222T101500Z.json.gz"), done
        assert open(os.path.join(folder, ".gitignore")).read() == "*\n"
        data = read_archive(done["file"])
        assert data["format"] == FORMAT and data["study"] == "lotto_Markov" and data["trialCount"] == 12 == len(data["trials"])
        assert data["directions"] == ["MAXIMIZE"] and data["userAttrs"] == {"note": "kept"} and data["archivedAt"] == "2026-12-22T10:15:00+00:00"
        assert data["states"] == {"COMPLETE": 9, "PRUNED": 3}, data["states"]
        for t, a in zip(before, data["trials"]):
            assert a["number"] == t.number and a["state"] == t.state.name
            assert a["value"] == (None if t.value is None else str(t.value) if math.isinf(t.value) else t.value), (a["value"], t.value)
            assert a["params"] == t.params
            assert {k: optuna.distributions.json_to_distribution(json.dumps(v)) for k, v in a["distributions"].items()} == t.distributions
            assert a["datetimeStart"] == t.datetime_start.isoformat() and a["datetimeComplete"] == t.datetime_complete.isoformat()
            assert a["userAttrs"] == {"tuning": {"score": t.params["x"], "se": "inf", "tickets": [[1, 2], [3, 4]]}}
            assert a["intermediateValues"] == {"0": t.params["x"]}
        assert any(a["value"] == "-inf" for a in data["trials"]) and any(a["state"] == "PRUNED" for a in data["trials"])
        assert "lotto_Markov" not in dict(list_studies(url)) and dict(list_studies(url))["lotto_XGBoost"] == 3, "only the named study goes"
        assert archive_and_remove("lotto_Markov", url, log=None) is None, "no such study: nothing to do"
        # a rerun starts at trial 0, and what is served is as it was
        again = run("lotto_Markov", 2, seed=2)
        assert [t.number for t in again.get_trials()] == [0, 1]
        assert open(served).read() == servedBefore
        # a second archive of the same study within the same second gets a name of its own
        second = archive_and_remove("lotto_Markov", url, now=when, log=None)
        assert second["file"].endswith("lotto_Markov-20261222T101500Z-2.json.gz") and read_archive(second["file"])["trialCount"] == 2

        # ensure(): what a tuner calls before it opens a study
        run("lotto_Markov", 4)
        assert ensure("lotto_Markov", url, None, tuner="statistics", game="lotto", row="Markov", log=None) is None, "no stamp: continue"
        assert dict(list_studies(url))["lotto_Markov"] == 4
        result = os.path.join(root, "results", "run.json")
        info = ensure("lotto_Markov", url, {"": "20261222T120000Z"}, tuner="statistics", game="lotto", row="Markov", result_file=result, log=None)
        assert info["from"] == "20261222T120000Z" and info["archivedTrials"] == 4 and info["archive"].startswith("lotto_Markov-"), info
        assert dict(list_studies(url))["lotto_Markov"] == 0
        if os.path.exists(result):   # src.TuningResult is there in a checkout; a file run alone on a worker has none
            assert json.load(open(result))["studies"]["lotto_Markov"]["history"] == info
        fresh = run("lotto_Markov", 3)   # the tuner's own load_if_exists opens the fresh study
        assert [t.number for t in fresh.get_trials()] == [0, 1, 2] and fresh.user_attrs[ATTR] == "20261222T120000Z"
        assert ensure("lotto_Markov", url, {"": "20261222T120000Z"}, log=None) is None, "the same stamp again: continue"
        assert ensure("lotto_Markov", url, {"": "20261201T000000Z"}, log=None) is None, "an older stamp: continue"
        assert dict(list_studies(url))["lotto_Markov"] == 3
        later = ensure("lotto_Markov", url, {"": "20261223T000000Z"}, log=None)
        assert later["archivedTrials"] == 3 and dict(list_studies(url))["lotto_Markov"] == 0
        made = ensure("lotto_New", url, {"": "20261223T000000Z"}, log=None)
        assert made == {"from": "20261223T000000Z", "archivedTrials": 0, "archive": None} and dict(list_studies(url))["lotto_New"] == 0
        # a stamp of one row of a run of several: only that row's study
        run("lotto-quantum_vqc", 2)
        run("lotto-classical_svm", 2)
        rows = {"quantum_vqc": "20261224T000000Z"}
        assert ensure("lotto-classical_svm", url, rows, tuner="quantum", game="lotto", row="classical_svm", log=None) is None
        assert ensure("lotto-quantum_vqc", url, rows, tuner="quantum", game="lotto", row="quantum_vqc", log=None)["archivedTrials"] == 2
        assert dict(list_studies(url))["lotto-classical_svm"] == 2
        # the page's mark (config/hyperoptFresh.json of the storage's folder): what the weekly chain reads itself
        with open(os.path.join(root, MARKS_FILE), "w") as f:
            json.dump({"boost/XGBoost/lotto//": {"at": "20261225T000000Z", "by": "admin"},
                       "quantum//lotto//": {"at": "20261226T000000Z"}, "boost/CatBoost/lotto//": {"at": "not a stamp"},
                       "deeplearning/gnn_model/lotto/variety/": "20261225T000000Z"}, f)
        assert load_marks(root) == {"boost/XGBoost/lotto//": "20261225T000000Z", "quantum//lotto//": "20261226T000000Z",
                                    "deeplearning/gnn_model/lotto/variety/": "20261225T000000Z"}
        assert mark_for(root, "quantum", "classical_svm", "lotto") == "20261226T000000Z" and mark_for(root, "boost", "LightGBM", "lotto") is None
        assert ensure("lotto_XGBoost", url, None, tuner="boost", game="lotto", row="XGBoost", log=None)["archivedTrials"] == 3
        assert ensure("lotto_XGBoost", url, None, tuner="boost", game="lotto", row="XGBoost", log=None) is None
        assert ensure("lotto-classical_svm", url, None, tuner="quantum", game="lotto", row="classical_svm", log=None)["archivedTrials"] == 2
        assert ensure("lotto-gnn_model-skill", url, None, tuner="deeplearning", game="lotto", row="gnn_model", aim="skill", log=None) is None, "the other aim's study is not this row's"
        assert ensure("lotto-gnn_model-variety", url, None, tuner="deeplearning", game="lotto", row="gnn_model", aim="variety", log=None)["archivedTrials"] == 2
        # a fresh start that still waits in the page's queue (2026-12-22) has not happened: Cancel withdraws it, so the
        # weekly chain does not act on its stamp - the one it replaced counts - until the run has started
        os.makedirs(os.path.join(root, "config", "hyperopts"))

        def record(run, status):
            with open(os.path.join(root, "config", "hyperopts", f"{run}.json"), "w") as f:
                json.dump({"id": run, "status": status}, f)
        with open(os.path.join(root, MARKS_FILE), "w") as f:
            json.dump({"statistics/Poisson/lotto//": {"at": "20261228T000000Z", "hyperopt": "run-2",
                                                      "before": {"at": "20261227T000000Z", "hyperopt": "run-1"}},
                       "statistics/Garch/lotto//": {"at": "20261228T000000Z", "hyperopt": "run-3"},
                       "boost/XGBoost/lotto//": {"at": "20261225T000000Z", "by": "admin"}}, f)
        record("run-1", "done")
        record("run-2", "queued")
        record("run-3", "queued")
        assert load_marks(root) == {"statistics/Poisson/lotto//": "20261227T000000Z", "boost/XGBoost/lotto//": "20261225T000000Z"}, load_marks(root)
        run("lotto_Garch", 2)
        assert ensure("lotto_Garch", url, None, tuner="statistics", game="lotto", row="Garch", log=None) is None
        assert dict(list_studies(url))["lotto_Garch"] == 2, "a fresh start that still waits removes nothing here"
        record("run-2", "cancelled")   # cancelled and still the row's mark: a run queued behind it carries the stamp
        record("run-3", "running")
        assert load_marks(root)["statistics/Poisson/lotto//"] == "20261228T000000Z"
        assert ensure("lotto_Garch", url, None, tuner="statistics", game="lotto", row="Garch", log=None)["archivedTrials"] == 2
        os.remove(os.path.join(root, "config", "hyperopts", "run-3.json"))   # a deleted record: the fresh start ran
        assert load_marks(root)["statistics/Garch/lotto//"] == "20261228T000000Z"
        # a fresh start whose archive fails raises and leaves the study
        run("lotto_Markov", 2)
        try:
            ensure("lotto_Markov", url, {"": "20261231T000000Z"}, folder=os.path.join(blocked, "archive"), log=None)
            raise AssertionError("a fresh start without its archive must raise")
        except ArchiveError:
            pass
        assert dict(list_studies(url))["lotto_Markov"] == 2

        # a job that starts while the hand tool works (2026-12-22): seen before the next study, the rest stays
        left = dict(list_studies(url))
        assert len(left) >= 3, left
        lines = []

        def started(text):
            lines.append(text)
            if "archived to" in text or "an empty study, removed" in text:   # the first study is done: a tuner starts
                with open(os.path.join(root, "process.lock"), "w") as f:
                    f.write(str(os.getpid()))
        assert main(["--storage", url, "--all", "--write"], log=started) == 3, lines
        assert len(list_studies(url)) == len(left) - 1 and any("Stopped after 1 of" in l for l in lines), (list_studies(url), lines)
        os.remove(os.path.join(root, "process.lock"))

        # the hand tool, for real: everything archived and removed, the file shrunk, bestParams untouched
        lines = []
        assert main(["--storage", url, "--all", "--write"], log=lines.append) == 0, lines
        assert list_studies(url) == [] and any("MB ->" in l for l in lines), lines
        assert open(served).read() == servedBefore
        archives = sorted(n for n in os.listdir(folder) if n.endswith(".json.gz"))
        assert all(read_archive(os.path.join(folder, n))["trialCount"] > 0 for n in archives) and len(archives) >= 8, archives
    print("StudyArchive self-check passed")


if __name__ == "__main__":
    # line by line, also into a file: removing everything on the main server takes half an hour
    sys.exit(main(log=lambda *a: print(*a, flush=True)))
