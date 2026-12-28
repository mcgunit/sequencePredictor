#!/usr/bin/env python3
"""
The backtest record of the lottery rows (roadmap item 13, decided 21 and 22 Nov 2026): for every row a backtest
covers, how each of ten past calendar months ended had its ticket been played on every draw.

Per game one file, data/backtestRecord/<game>.json: the months, per row each month's draws, bets, stake and profit
with the settings that were backtested, and the same months played by random tickets (src/BacktestMonths.py). The
pages read it through backtestRecord.js: "profit in 3 of 10 backtested months; a random ticket: 2.1 on average".

  the backtest    the weekend tuner's own evaluation of the row with the served settings (RunBacktest.py: the tuned
                  file with the manual overrides), walked over whole months instead of the newest days. Each draw is
                  fitted on the history before it. The boosting rows are fitted once for every REFIT_EVERY draws and
                  not for every one as they are served (REFIT_EVERY below): the row's entry says so (`refitEvery`),
                  and so does the page.
  the months      the ten newest complete calendar months outside the lockbox (its days stay shut).
  kept            a month backtested with the settings a row still runs on is not backtested again: a normal week
                  adds the month that ended and the rows whose settings changed. A row whose settings changed is
                  backtested anew, all ten months.
  not covered     the quantum rows, the ensembles, the meta-learners, the RL rows, the Council rows and - until they
                  run on the workers - the deep-learning rows: they have no entry, and the pages say "not tested yet".
  what counts     a month whose draws the row's settings were chosen on says how well they fit, not what the row would
                  have earned (decision 2026-12-22, built 2026-12-23): every month is marked clean, tuned on or unknown
                  (src/BacktestMonths.py, tuned_on), and only the clean ones count. For a tuned row that is read
                  forward: the months after the tuning that chose its settings. The marks are written on every run,
                  without a backtest.

Runs last in the weekend chain (jobs.js), behind the tuners, and holds process.lock like every pipeline script. With
--budget it starts no new row once the time is up; the next run goes on where this one stopped.

    python3 BacktestRecord.py [-g lotto,keno] [--rows "Markov Model,XGBoost Model"] [--budget SECONDS] [--today YYYY-MM-DD]
    python3 BacktestRecord.py --self-check      (in npm test: two rows of one game on a copy of the history)
"""
import argparse
import json
import os
import sys
import tempfile
import time
import warnings
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.abspath(__file__))
RECORD_DIR = os.path.join("data", "backtestRecord")
VERSION = 1
# How a game's money is booked, where that changed: a record booked the old way is thrown away and built anew.
# vikinglotto 2: a grid costs 10.00 EUR, five times the base price (PrizeTables.GRID_PLAYS, 23 Nov 2026).
MONEY = {"vikinglotto": 2}
# A row whose backtest ran out of time (27 Nov 2026: Keno's XGBoost row needs about 4.5 hours, the job has two; it was
# started, cut off and started again every day, with the other Keno boosting rows waiting behind it). Such a row is
# marked `slow` with the settings it ran on and is not started again until those settings change. Only a row that had
# nearly all of the job's two hours counts (SLOW_SECONDS; an hour until 28 Nov 2026, when Keno's LightGBMMultiLabel was
# marked after 70 minutes behind a row that took 50): one cut off with less is left for the next run, and a mark
# given with less is not honoured.
SLOW_SECONDS = 6600
# The method the rows' months were backtested with (2026-12-23). A row's months stand as long as its settings are the
# served ones, but a row can change without a setting changing: PoissonMarkov's blend, PoissonMonteCarlo's window, the
# Markov rows' per-number mass on the set games and the code defaults of the settings a file does not hold all changed
# on 21-23 Dec 2026, and months backtested before that are another method's. An entry of an older method is backtested
# anew, all its months, as if its settings had changed; the entries from before this number carry none. Raise it when
# the code of a covered row changes what it plays. 3 (2026-12-28): the per-position boosting rows' tickets on the set
# games, the boosting rows' refit blocks (REFIT_EVERY) and the statistical rows' changes of the same day.
METHOD = 3
# The draws that share one fit of a boosting row (2026-12-28). A block starts at every REFIT_EVERY-th draw of the
# game's history, counted from the oldest one (BoostingBase.setRefitEvery, anchored), so a draw's ticket depends on the
# draws before it and a month stays what it was when new draws come in. Until then the blocks were counted from the
# newest draw: one draw more and pick3 CatBoost's November 2026 went from -120 to +41 EUR. A fit for every draw, as the
# row is served, would be right and is not affordable after a change of METHOD: keno's XGBoost row alone took the
# DL360 2.8 hours on 27 Dec 2026, a month a process at six fits at most, so about 14 at one fit a draw; the other
# boosting rows together would take it about 5 on its 20 processes, where they take under one.
REFIT_EVERY = 7
WORKER_DIR = "worker"   # data/backtestRecord/worker/: the files copied back from the CPU worker's weekly run
CATBOOST_SHARE = 8        # run_parallel: the threads a CatBoost month gets at most (HyperoptBoost.CATBOOST_MAX_THREADS)
TASK_SECONDS = 48 * 3600   # run_parallel: one row's month has no limit worth the name


def log(text):
    print(f"{datetime.now(timezone.utc).strftime('%H:%M:%S')} {text}", flush=True)


def record_path(root, game):
    return os.path.join(root, RECORD_DIR, f"{game}.json")


def read_record(path, game):
    try:
        with open(path) as handle:
            data = json.load(handle)
        return data if data.get("version") == VERSION and data.get("money", 1) == MONEY.get(game, 1) else {}
    except (OSError, ValueError):
        return {}


def newer_months(mine, other):
    """True when `other` (a row's entry in the CPU worker's file) is to be read instead of `mine`."""
    if not (other or {}).get("months"):
        return False
    mine = mine or {}
    # a `slow` mark given after the worker's backtest stands: the settings changed since, and the daily job tried
    stamp = max(str(mine.get("testedAt") or "") if mine.get("months") else "", str((mine.get("slow") or {}).get("at") or ""))
    return str(other.get("testedAt") or "") > stamp


def load_record(root, game):
    """The game's record, with the rows the CPU worker backtested since (30 Nov 2026).

    Two files, two writers: <game>.json is this server's daily job's, worker/<game>.json is copied back from the
    weekly run on the DL360 (worker/remote-control.sh) and written by nothing else. Per row the entry with months
    that was backtested last is read; the daily job then keeps it like its own."""
    data = read_record(record_path(root, game), game)
    far = read_record(os.path.join(root, RECORD_DIR, WORKER_DIR, f"{game}.json"), game)
    rows = dict(data.get("rows") or {})
    for name, entry in (far.get("rows") or {}).items():
        if newer_months(rows.get(name), entry):
            rows[name] = entry
    if rows and not data:
        data = {key: value for key, value in far.items() if key != "rows"}
    return {**data, "rows": rows} if data else {}


def write_record(root, game, data):
    path = record_path(root, game)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
    with os.fdopen(fd, "w") as handle:
        json.dump(data, handle, separators=(",", ":"), sort_keys=True)
    os.replace(temp, path)


def served_now(values, from_default, params):
    """True when the settings a row was backtested with are the ones it is served with now."""
    for key, value in (values or {}).items():
        if key in params:
            if params[key] != value:
                return False
        elif key not in (from_default or []):
            return False   # it had a tuned or manual value then, and has none now
    return True


def refit_note(rb, row):
    """{"refitEvery": draws} for a boosting row's entry: how many draws share a fit in its months; {} for another row."""
    return {"refitEvery": REFIT_EVERY} if row in rb.BOOSTING_ROWS else {}


def stands(entry, params):
    """True when a row's backtested months are still its own: this method's, on the settings it is served with now."""
    return bool(entry) and entry.get("method", 1) == METHOD and served_now(entry.get("values"), entry.get("fromDefault"), params)


def fixed_by_search(rb, row, game):
    """{name: value} the row's tuner fixes on this game by the default search (its FIXED_PARAMS); None: it cannot be read."""
    try:
        table = getattr(rb.resolve(row, game)[0], "FIXED_PARAMS", None) or {}
    except Exception as error:  # noqa: BLE001 - the marks must not cost the run: every value is then taken for a fixed one
        log(f"  {game} {row}: the tuner's fixed values could not be read ({type(error).__name__}: {error})")
        return None
    return {name: value[game] if isinstance(value, dict) else value for name, value in table.items()
            if not isinstance(value, dict) or game in value}


def mark_row(root, game, row, entry, months, tuned, params, context, lockbox, today=None, earlier=None):
    """
    Writes entry["tunedOn"]: which of the months the row's settings were chosen on (2026-12-23, BacktestMonths.tuned_on).
    The marks belong to the settings that were backtested, so they are renewed only while those are the served ones; a
    row whose settings changed since keeps the marks it has. One without marks then says "unknown" up to its backtest.
    `earlier`: the marks of the run before, for the same settings (default: the entry's own).
    """
    import RunBacktest as rb
    from src import BacktestMonths as bm
    from src import ParamOverrides
    if not entry.get("months"):
        entry.pop("tunedOn", None)
        return entry
    today = today or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    values, from_default = entry.get("values") or {}, entry.get("fromDefault") or []
    if served_now(values, from_default, params):
        fixed = fixed_by_search(rb, row, game)
        entry["tunedOn"] = bm.tuned_on(
            months, values, from_default, tuned, (tuned.get("tuningGate") or {}).get(row),
            ParamOverrides.game_entry(root, game)["overrides"], values if fixed is None else fixed,
            [day for day, _ in context["draws"]], today, lockbox, earlier if earlier is not None else entry.get("tunedOn"))
    elif not entry.get("tunedOn"):
        sources = [{"kind": bm.UNKNOWN, "from": None, "through": str(entry.get("testedAt") or today)[:10]}]
        marks, first = bm.month_marks(months, sources, lockbox)
        entry["tunedOn"] = {"marks": marks, "firstClean": first, "through": sources[0]["through"],
                            "why": "the settings have been replaced since, and how they were chosen was not kept"}
    return entry


def said(entry):
    """The log's words for a row's count: the clean months, and the ones left out."""
    from src import BacktestMonths as bm
    won, played = bm.profit_months(bm.clean_months(entry))
    left_out = bm.profit_months(entry.get("months") or {})[1] - played
    if not played:
        return (f"no month outside the tuning window yet, the first clean one is {(entry.get('tunedOn') or {}).get('firstClean')}"
                f" ({left_out} left out)")
    return f"profit in {won} of {played}" + (f" ({left_out} left out: tuned on)" if left_out else "")


def full_draws(root, game, config):
    """[(ISO day, the draw's full row in drawn order)] - with Lotto's bonus number, which the backtest leaves out."""
    from src.DataLoader import DataLoader
    loader = DataLoader()
    loader.setDataPath(os.path.join(root, "data", "trainingData", game))
    loader.setGameRange(config["min"], config["max"])
    loader.setDrawSize(config["draw_size"])
    numbers, _, _ = loader.load_numbers(skipLastColumns=0)
    return [(str(day)[:10], [int(v) for v in row]) for day, row in zip(loader.dates, numbers)]


SIDE_BY_SIDE = 0   # in a process of run_parallel (run_task): the threads a CatBoost fit may use (1 or more)
SPAN = {}       # the days the patched Backtester walks: {"first": ISO day, "last": ISO day}, and what it captured


def patch_backtester(tuner):
    """The tuner's Backtester walks SPAN's days instead of the newest ones, and keeps its rows, names and dates."""
    cls = tuner.Backtester
    if getattr(cls, "_backtest_record_patched", False):
        return
    original = cls.backtest

    def backtest(self, *args, **kwargs):
        dates = [str(day)[:10] for day in (getattr(self.data_loader_model, "dates", []) or [])]
        inside = [i for i, day in enumerate(dates) if SPAN["first"] <= day <= SPAN["last"]]
        SPAN.update(names=list(self.models), dates=dates, results=[])
        if not inside:
            return []
        kwargs["start_index"], kwargs["end_index"] = inside[0], inside[-1] + 1
        out = original(self, *args, **kwargs)
        SPAN["results"] = out
        return out

    cls.backtest = backtest
    cls._backtest_record_patched = True


def backtest_span(root, game, row, first, last, params, seconds):
    """(result rows, model name, dates, values used, values from the code default) of `row` over the days first..last."""
    import RunBacktest as rb
    from HyperoptStatistics import GAME_CONFIG
    from src.Lockbox import load_or_warn
    tuner, objective, defaults_for = rb.resolve(row, game)
    tuner.LOCKBOX = load_or_warn(root, out=lambda *_: None)
    tuner.SERVED_KENO_SUBSETS = tuner.keno_subsets_served(params) if game == "keno" else None
    tuner.TRIAL_TIMEOUT_SECONDS = max(60, int(seconds))
    if SIDE_BY_SIDE and hasattr(tuner, "CATBOOST_MAX_THREADS"):
        tuner.CATBOOST_MAX_THREADS = max(1, int(SIDE_BY_SIDE))   # the processors are shared by the months beside this one
    if hasattr(tuner, "REFIT_ANCHORED"):
        tuner.REFIT_EVERY, tuner.REFIT_ANCHORED = REFIT_EVERY, True
    patch_backtester(tuner)
    SPAN.clear()
    SPAN.update(first=first, last=last, results=[], names=[], dates=[])
    trial = rb.make_trial(params, defaults_for(params))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            objective(trial, game, os.path.join(root, "data", "trainingData", game), GAME_CONFIG[game], 1, None)
        except Exception as error:  # noqa: BLE001 - the score is not what is read here; the walked days are
            if not SPAN.get("results"):
                # the settings it ran on travel with the failure: a row out of time is marked with them
                error.backtest_values, error.backtest_default = dict(trial.used), sorted(set(trial.from_default))
                raise
            log(f"    (the tuner's own score failed after the walk: {type(error).__name__}: {error})")
    scored = tuner.withhold_lockbox(SPAN.get("results") or [], SPAN.get("dates") or [])
    name = (SPAN.get("names") or [None])[0]
    return scored, name, SPAN.get("dates") or [], dict(trial.used), sorted(set(trial.from_default))


def run_row(root, game, row, months, params, context, seconds):
    """A row's months, backtested: ({month: totals}, plays, values, from default). `seconds` is for all of them."""
    from src import BacktestMonths as bm
    lines, plays, values, from_default = [], set(), {}, []
    until = time.time() + seconds
    for first, last, _run in bm.segments(months):
        results, name, dates, values, from_default = backtest_span(root, game, row, first, last, params, until - time.time())
        for result in results:
            index = result.get("index")
            day = dates[index] if isinstance(index, int) and 0 <= index < len(dates) else None
            if day is None:
                continue
            money = bm.draw_money(game, context["helpers"], name, result, context["prizes"].get(day), context["typical"],
                                  context["bonus"].get(day))
            if money is not None:
                plays.update(money[3])
            lines.append((day, money))
    return bm.month_totals(lines, months), sorted(plays, key=lambda p: (len(p), p)), values, from_default


def game_context(root, game, config):
    """What a game's draws need to be turned into money: helpers, prize tables, Lotto's bonus numbers, the draws."""
    from src import BacktestMonths as bm
    from src import PrizeTables
    from src.Helpers import Helpers
    draws = full_draws(root, game, config)
    prizes = PrizeTables.load(os.path.join(root, "data", "trainingData", game), game) if game in bm.PRIZE_GAMES else {}
    prizes = {PrizeTables.day_key(day) or day: entry for day, entry in prizes.items()}
    return {
        "helpers": Helpers(), "draws": draws, "prizes": prizes, "typical": PrizeTables.typical_amounts(prizes),
        "bonus": {day: values[-1] for day, values in draws} if game == "lotto" else {},
        # today's rules, not the recent draws (21 Dec 2026): the last 300 draws still held VikingLotto's vikings of 6-8
        # from before 9 Jun 2021, and the random players picked their viking from 1-8 instead of 1-5
        "specials": bm.special_rule_range(game),
    }


def kept_random(old, context):
    """
    The stored random months that still stand: those simulated with the special range the game's random players pick
    from now (context["specials"], kept in the record's random section since 21 Dec 2026). A record without it, or
    with another range, has its random months simulated again - the VikingLotto months simulated with a viking of 1-8;
    a game whose range did not change gets the same players again (seeded by game and month).
    """
    random = (old or {}).get("random") or {}
    specials = context.get("specials")
    if specials is not None and list(random.get("specials") or []) != list(specials):
        return {}
    return random.get("months")


def random_section(game, months, config, context, old, sims):
    """The record's random section: the players, the special range they pick from and their months."""
    from src import BacktestMonths as bm
    specials = context.get("specials")
    return {"sims": sims or bm.SIMS, "specials": list(specials) if specials is not None else None,
            "months": random_months(game, months, config, context, kept_random(old, context), sims or bm.SIMS)}


def random_months(game, months, config, context, kept, sims):
    """{month: {play: [each random player's total]}} - a month simulated before with as many players is kept."""
    from src import BacktestMonths as bm
    out = {}
    for month in months:
        before = (kept or {}).get(month)
        if before and all(len(series) == sims for series in before.values()):
            out[month] = before
            continue
        first, last = bm.month_span(month)
        draws = [(day, values) for day, values in context["draws"] if first <= day <= last]
        out[month] = bm.random_month(game, context["helpers"], month, draws, config, context["prizes"], context["typical"],
                                     context["specials"], sims)
    return out


def run_game(root, game, months, lockbox, only_rows=None, deadline=None, sims=None, today=None):
    """Brings one game's record up to date; returns (rows backtested, rows kept, rows left for the next run)."""
    import RunBacktest as rb
    from HyperoptStatistics import GAME_CONFIG
    from src import BacktestMonths as bm
    config = GAME_CONFIG[game]
    record = load_record(root, game)
    context = game_context(root, game, config)
    tuned, params, _manual = rb.served_params(root, game, "served")
    rows = [row for row in list(rb.STATISTICS_ROWS) + list(rb.BOOSTING_ROWS)
            if game in rb.games_for(row) and (not only_rows or row in only_rows)]
    old_rows = record.get("rows") or {}
    record = {"version": VERSION, "money": MONEY.get(game, 1), "game": game, "months": months, "lockbox": lockbox or None,
              "random": random_section(game, months, config, context, record, sims),
              "rows": {name: entry for name, entry in old_rows.items() if name in rb.covered() and game in rb.games_for(name)}}
    done = kept = left = 0

    def mark(name, entry, earlier=None):
        return mark_row(root, game, name, entry, months, tuned, params, context, lockbox, today, earlier)
    for name, entry in record["rows"].items():   # the kept rows too, and those this run does not get to
        mark(name, entry)
    # a row that failed before goes behind the others: it cannot hold them up again
    rows = sorted(rows, key=lambda name: 1 if (record["rows"].get(name) or {}).get("error") else 0)
    for row in rows:
        entry = record["rows"].get(row) or {}
        same = stands(entry, params)
        if (entry.get("slow") or {}).get("allowed", 0) >= SLOW_SECONDS and same:
            kept += 1   # too slow on these settings: not started again until they change
            continue
        have = {m: t for m, t in (entry.get("months") or {}).items() if m in months} if same else {}
        missing = [m for m in months if m not in have]
        if not missing:
            if entry.get("months") != have:
                entry["months"] = have
            kept += 1
            continue
        if deadline is not None and time.time() >= deadline:
            left += 1
            continue
        started = time.time()
        try:
            allowed = (deadline - time.time()) if deadline else 6 * 3600
            totals, plays, values, from_default = run_row(root, game, row, missing, params, context, allowed)
        except Exception as error:  # noqa: BLE001 - one row's failure is said on the row; the others go on
            failed = {"error": f"{type(error).__name__}: {error}", "errorAt": now_iso(), "method": METHOD}
            if type(error).__name__ == "TrialPruned":   # the walk was cut off at its time limit
                if allowed >= SLOW_SECONDS and hasattr(error, "backtest_values"):
                    failed.update(slow={"at": now_iso(), "seconds": round(time.time() - started), "allowed": round(allowed)},
                                  values=error.backtest_values, fromDefault=error.backtest_default)
                    log(f"  {game} {row}: too slow ({round(time.time() - started)} s was not enough) - not started again until its settings change")
                else:
                    left += 1
                    log(f"  {game} {row}: cut off after {round(time.time() - started)} s, the job's time was up - left for the next run")
            else:
                log(f"  {game} {row}: failed ({type(error).__name__}: {error})")
            # months backtested on the same settings stand; an older failure's marks do not
            base = {k: v for k, v in entry.items() if k not in ("error", "errorAt", "slow")} if same else {}
            record["rows"][row] = {**base, **failed}
            write_record(root, game, {**record, "updatedAt": now_iso()})
            continue
        if not served_now(values, from_default, params) or (same and entry.get("values") != values):
            have = {}   # the settings asked for differ from the ones kept: nothing of the old months stands
        all_months = {**have, **totals}
        if len(all_months) < len(months):   # the kept months were dropped just above: the next run backtests them
            left += 1
        record["rows"][row] = {"method": METHOD, "values": values, "fromDefault": from_default, "plays": plays or entry.get("plays") or [],
                               "months": {m: all_months[m] for m in months if m in all_months},
                               "testedAt": now_iso(), "seconds": round(time.time() - started), **refit_note(rb, row)}
        # the marks of the run before are of these settings only when the settings are the same
        mark(row, record["rows"][row], (entry.get("tunedOn") if entry.get("values") == values else None) or {})
        log(f"  {game} {row}: {len(missing)} month(s) backtested in {round(time.time() - started)} s - {said(record['rows'][row])}")
        done += 1
        write_record(root, game, {**record, "updatedAt": now_iso()})
    write_record(root, game, {**record, "updatedAt": now_iso()})
    return done, kept, left


def catboost_threads(slots, months):
    """The threads each CatBoost month gets when `months` of them share `slots` processors."""
    return max(1, min(CATBOOST_SHARE, slots // months)) if months else 1


def run_task(root, game, row, months, out, threads=1):
    """One row's months in a process of its own (run_parallel): the result as JSON in `out`."""
    import RunBacktest as rb
    from HyperoptStatistics import GAME_CONFIG
    globals()["SIDE_BY_SIDE"] = max(1, int(threads))
    context = game_context(root, game, GAME_CONFIG[game])
    _tuned, params, _manual = rb.served_params(root, game, "served")
    started = time.time()
    totals, plays, values, from_default = run_row(root, game, row, months, params, context, TASK_SECONDS)
    with open(out, "w") as handle:
        json.dump({"months": totals, "plays": plays, "values": values, "fromDefault": from_default,
                   "seconds": round(time.time() - started)}, handle)
    return 0


def run_parallel(root, games, workers, only_rows=None, today=None, sims=None, launch=None, budget=None):
    """The record brought up to date with `workers` processes side by side, one per row and month (30 Nov 2026).

    For the CPU worker. A row's backtest keeps one processor busy (measured on 30 Nov 2026, here and on the
    DL360), and Keno's boosting rows take one to five hours for the ten months that way; the DL360 has 24
    processors, each 3.2 times slower than one here. A month is backtested on its own - as the month that ends is,
    every month - so a row's ten months run beside each other and beside the other rows', and what is done when
    the time is up stands. No
    `slow` mark: this is the run for the rows the daily job cannot fit. After `budget` seconds no new month is started;
    the months done stand, and the next run does the others. `launch(game, row, month)` returns the task's result
    (the self-check's stand-in for the process)."""
    import subprocess
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import RunBacktest as rb
    from HyperoptStatistics import GAME_CONFIG
    from src import BacktestMonths as bm
    try:
        with open(os.path.join(root, "lockbox.json")) as handle:
            lockbox = {k: v for k, v in json.load(handle).items() if k in ("from", "to", "declared")}
    except (OSError, ValueError):
        lockbox = None
    today = today or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    months = bm.wanted_months(today, lockbox)
    log(f"Backtest record over {months[0]} .. {months[-1]} ({len(months)} months), {workers} processes side by side")

    def process(game, row, month, threads=1):
        fd, out = tempfile.mkstemp(prefix="backtest-task-", suffix=".json")
        os.close(fd)
        try:
            done = subprocess.run([sys.executable, os.path.abspath(__file__), "--task-game", game, "--task-row", row,
                                   "--task-months", month, "--task-out", out, "--task-threads", str(threads)], cwd=root, capture_output=True, text=True,
                                  env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
            if done.returncode != 0:
                tail = (done.stderr or done.stdout or "").strip().splitlines()[-1:] or ["no output"]
                raise RuntimeError(f"exit {done.returncode}: {tail[0][:200]}")
            with open(out) as handle:
                return json.load(handle)
        finally:
            if os.path.exists(out):
                os.remove(out)

    class NotStarted(Exception):
        pass

    deadline = time.time() + budget if budget else None
    inner = launch or process

    # The processors (30 Nov 2026). A task takes one, except a CatBoost month when the CatBoost months are few: the
    # first run on the DL360 ended with ten CatBoost months on ten processors and fourteen idle, and CatBoost is
    # the one library here that gets faster with threads (four threads: 3.1 times, HyperoptBoost). So the CatBoost
    # months go last, each with as many threads as the processors divided by their number allow (CATBOOST_SHARE at
    # most), and a task waits until that many processors are free.
    import threading
    slots = max(1, int(workers))
    free, gate = [slots], threading.Condition()

    def launch(game, row, month):   # noqa: F811 - the budget and the processors in front of the task
        threads = cat_threads if row.startswith("CatBoost") else 1
        with gate:
            while free[0] < threads:
                gate.wait()
            free[0] -= threads
        try:
            if deadline is not None and time.time() >= deadline:
                raise NotStarted()
            return inner(game, row, month, threads) if inner is process else inner(game, row, month)
        finally:
            with gate:
                free[0] += threads
                gate.notify_all()
    records, params_of, plan = {}, {}, []   # plan: (game, row, month)
    marked = {}   # game -> what mark_row reads
    kept = 0
    for game in games:
        config = GAME_CONFIG[game]
        old = load_record(root, game)
        context = game_context(root, game, config)
        tuned, params, _manual = rb.served_params(root, game, "served")
        params_of[game] = params
        marked[game] = (months, tuned, params, context, lockbox, today)
        rows = [row for row in list(rb.STATISTICS_ROWS) + list(rb.BOOSTING_ROWS)
                if game in rb.games_for(row) and (not only_rows or row in only_rows)]
        old_rows = old.get("rows") or {}
        records[game] = {"version": VERSION, "money": MONEY.get(game, 1), "game": game, "months": months, "lockbox": lockbox or None,
                         "random": random_section(game, months, config, context, old, sims),
                         "rows": {name: entry for name, entry in old_rows.items() if name in rb.covered() and game in rb.games_for(name)}}
        for row in rows:
            entry = records[game]["rows"].get(row) or {}
            same = stands(entry, params)
            have = {m: t for m, t in (entry.get("months") or {}).items() if m in months} if same else {}
            if same and entry.get("months") is not None:
                entry["months"] = have
            else:   # other settings, or a failed row: nothing of it stands
                records[game]["rows"].pop(row, None)
            missing = [m for m in months if m not in have]
            if missing:
                plan.extend((game, row, month) for month in missing)
            else:
                kept += 1
        for name, entry in records[game]["rows"].items():
            mark_row(root, game, name, entry, *marked[game])
        write_record(root, game, {**records[game], "updatedAt": now_iso()})
    plan.sort(key=lambda task: task[1].startswith("CatBoost"))   # stable: the CatBoost months behind the others
    cat = sum(1 for _g, row, _m in plan if row.startswith("CatBoost"))
    cat_threads = catboost_threads(slots, cat)
    log(f"{kept} row(s) kept, {len(plan)} month(s) of {len({(g, r) for g, r, _ in plan})} row(s) to backtest"
        + (f"; {cat} CatBoost month(s) with {cat_threads} thread(s) each" if cat else ""))
    left = {}
    for game, row, _month in plan:
        left[(game, row)] = left.get((game, row), 0) + 1
    got, failed, late, started_at = {}, {}, {}, time.time()
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        futures = {pool.submit(launch, game, row, month): (game, row, month) for game, row, month in plan}
        for future in as_completed(futures):
            game, row, month = futures[future]
            key = (game, row)
            try:
                got.setdefault(key, []).append(future.result())
            except NotStarted:
                late[key] = late.get(key, 0) + 1
            except Exception as error:  # noqa: BLE001 - a month's failure is said on the row; the others go on
                failed.setdefault(key, []).append(f"{month}: {type(error).__name__}: {error}")
            left[key] -= 1
            if left[key]:
                continue
            params = params_of[game]
            entry = records[game]["rows"].get(row) or {}
            parts = got.get(key) or []
            values = parts[0]["values"] if parts else None
            agree = bool(parts) and all(p["values"] == values for p in parts) and served_now(values, parts[0]["fromDefault"], params) \
                and (not entry or entry.get("values") == values)
            if not parts and not failed.get(key):
                continue   # out of time before any of its months: the row stays as it was
            if not agree and parts:
                failed.setdefault(key, []).append("the months were backtested on settings that differ from the served ones")
            if agree:
                all_months, before = dict(entry.get("months") or {}), entry.get("tunedOn") or {}
                plays = set(entry.get("plays") or [])
                for part in parts:
                    all_months.update(part["months"])
                    plays.update(part["plays"])
                entry = {"method": METHOD, "values": values, "fromDefault": parts[0]["fromDefault"], "plays": sorted(plays, key=lambda p: (len(p), p)),
                         "months": {m: all_months[m] for m in months if m in all_months}, "testedAt": now_iso(),
                         "seconds": sum(p.get("seconds", 0) for p in parts) + (entry.get("seconds") or 0 if entry.get("months") else 0),
                         "worker": True, **refit_note(rb, row)}
                mark_row(root, game, row, entry, *marked[game], before)
            if failed.get(key):
                entry = {**entry, "error": "; ".join(failed[key])[:500], "errorAt": now_iso(), "method": METHOD}
            records[game]["rows"][row] = entry
            log(f"  {game} {row}: {len(parts)} month(s) backtested ({sum(p.get('seconds', 0) for p in parts)} s of processor time)"
                + (f" - {said(entry)}" if entry.get("months") else "")
                + (f" - {len(failed[key])} failed: {failed[key][0]}" if failed.get(key) else "")
                + (f" - {late[key]} month(s) not started, out of time" if late.get(key) else ""))
            write_record(root, game, {**records[game], "updatedAt": now_iso()})
    log(f"done in {round(time.time() - started_at)} s: {len(left) - len(failed)} row(s) backtested, {len(failed)} with a failure"
        + (f"; out of time: {sum(late.values())} month(s) of {len(late)} row(s) left for the next run" if late else ""))
    return 0


def now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run(root, games, only_rows=None, budget=None, today=None, sims=None):
    from src import BacktestMonths as bm
    try:
        with open(os.path.join(root, "lockbox.json")) as handle:
            lockbox = {k: v for k, v in json.load(handle).items() if k in ("from", "to", "declared")}
    except (OSError, ValueError):
        lockbox = None
    today = today or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    months = bm.wanted_months(today, lockbox)
    deadline = time.time() + budget if budget else None
    log(f"Backtest record over {months[0]} .. {months[-1]} ({len(months)} months"
        + (f", outside the lockbox {lockbox['from']} to {lockbox['to']}" if lockbox else "") + ")")
    left_total = 0
    for game in games:
        started = time.time()
        done, kept, left = run_game(root, game, months, lockbox, only_rows, deadline, sims, today)
        left_total += left
        log(f"{game}: {done} row(s) backtested, {kept} kept, {left} left for the next run ({round(time.time() - started)} s)")
    if left_total:
        log(f"out of time: {left_total} row(s) left for the next run")
    return 0


def _special_range_check():
    """
    The random players' special range (21 Dec 2026): a VikingLotto history whose last 300 draws still hold vikings of
    6-8 from before 9 Jun 2021 gives the random players today's 1-5, and the random months stored with another range
    (or with none, as every record before this) are simulated again while a record with today's range is kept.
    """
    import shutil
    from datetime import date as _date, timedelta as _timedelta
    from HyperoptStatistics import GAME_CONFIG
    scratch = tempfile.mkdtemp(prefix="backtest-record-specials-")
    try:
        folder = os.path.join(scratch, "data", "trainingData", "vikinglotto")
        os.makedirs(folder)
        days = [_date(2021, 3, 24) + _timedelta(days=7 * i) for i in range(40)]
        by_year = {}
        for i, day in enumerate(days):
            viking = 6 + i % 3 if day < _date(2021, 6, 9) else 1 + i % 5
            by_year.setdefault(day.year, []).append(f"{day.isoformat()};1;2;3;4;5;{6 + i % 40};{viking}")
        for year, lines in by_year.items():
            with open(os.path.join(folder, f"vikinglotto-gamedata-NL-{year}.csv"), "w", encoding="utf-8") as handle:
                handle.write("Datum;Nummer 1;Nummer 2;Nummer 3;Nummer 4;Nummer 5;Nummer 6;Viking\n" + "\n".join(lines) + "\n")
        context = game_context(scratch, "vikinglotto", GAME_CONFIG["vikinglotto"])
        assert max(values[-1] for _, values in context["draws"]) == 8, "the fixture holds vikings of 6-8 before 9 Jun 2021"
        assert context["specials"] == (1, 5), context["specials"]
        old_months = {"2026-10": {"ticket": [1.0, 2.0]}}
        assert kept_random({"random": {"sims": 2, "months": old_months}}, context) == {}, "a record without its range is simulated again"
        assert kept_random({"random": {"sims": 2, "specials": [1, 8], "months": old_months}}, context) == {}
        assert kept_random({"random": {"sims": 2, "specials": [1, 5], "months": old_months}}, context) == old_months
        assert kept_random({"random": {"months": old_months}}, {"specials": None}) == old_months, "no special column: kept as before"
        section = random_section("vikinglotto", [], GAME_CONFIG["vikinglotto"], context, {}, 2)
        assert section == {"sims": 2, "specials": [1, 5], "months": {}}, section
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    print("BacktestRecord special range check OK: random vikings from today's 1-5, stale random months simulated again")


def _refit_check():
    """
    A boosting month does not depend on the day it is backtested (2026-12-28): the same month of Pick3 on a history that
    ends one draw later gives the same tickets. The control: with the blocks counted from the newest draw (METHOD 2)
    the tickets differ. A few years of the history and small fits: seconds.
    """
    import contextlib
    import io
    import shutil
    import HyperoptBoost as boost
    import RunBacktest as rb

    saved = {key: getattr(boost, key) for key in ("REFIT_EVERY", "REFIT_ANCHORED", "LOCKBOX", "SERVED_KENO_SUBSETS", "TRIAL_TIMEOUT_SECONDS")}
    scratch = tempfile.mkdtemp(prefix="backtest-record-refit-")
    try:
        params = {"lightGbmEstimators": 10, "lightGbmLearningRate": 0.1, "lightGbmMaxdepth": 3, "lightGbmPreviousDraws": 2}

        def tickets(cut, anchored=True):
            """{day: ticket} of Pick3's November 2026 on the draws up to `cut`."""
            root = os.path.join(scratch, f"{cut}-{anchored}")
            folder = os.path.join(root, "data", "trainingData", "pick3")
            os.makedirs(folder, exist_ok=True)
            for year in (2024, 2025, 2026):
                name = f"pick3-gamedata-NL-{year}.csv"
                with open(os.path.join(ROOT, "data", "trainingData", "pick3", name), encoding="utf-8") as handle:
                    head, *lines = handle.read().splitlines()
                with open(os.path.join(folder, name), "w", encoding="utf-8") as handle:
                    handle.write("\n".join([head] + [line for line in lines if line[:10] <= cut]) + "\n")
            set_block = [base for base in boost.LightGBMPredictor.__mro__ if "setRefitEvery" in base.__dict__][0]
            plain = set_block.setRefitEvery
            if not anchored:
                set_block.setRefitEvery = lambda self, days, anchored=False: plain(self, days)
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    rows, name, dates, _, _ = backtest_span(root, "pick3", "LightGBM Model", "2026-11-01", "2026-11-30", params, 600)
            finally:
                set_block.setRefitEvery = plain
            return {dates[row["index"]]: tuple(row[f"{name}_prediction"]) for row in rows}

        first, later = tickets("2026-12-15"), tickets("2026-12-16")
        assert len(first) == 30 and first == later, [(day, first[day], later[day]) for day in first if first[day] != later.get(day)]
        assert boost.REFIT_ANCHORED is True and boost.REFIT_EVERY == REFIT_EVERY
        moved = [tickets("2026-12-15", False), tickets("2026-12-16", False)]
        assert moved[0] != moved[1], "the control: counted from the newest draw the month's tickets depend on the day"
        assert refit_note(rb, "LightGBM Model") == {"refitEvery": 7} and refit_note(rb, "Markov Model") == {}
    finally:
        for key, value in saved.items():
            setattr(boost, key, value)
        shutil.rmtree(scratch, ignore_errors=True)
    print("BacktestRecord refit check OK: a boosting month's tickets are the same one draw later; counted from the newest draw they were not")


def _self_check():
    """Two cheap rows of Pick3 on a copy of its history: a first run, a kept second run, a changed setting."""
    import shutil
    _special_range_check()
    _refit_check()
    scratch = tempfile.mkdtemp(prefix="backtest-record-")
    try:
        for part in (os.path.join("data", "trainingData", "pick3"),):
            shutil.copytree(os.path.join(ROOT, part), os.path.join(scratch, part))
        for name in ("bestParams_pick3.json", "lockbox.json"):
            if os.path.exists(os.path.join(ROOT, name)):
                shutil.copy(os.path.join(ROOT, name), os.path.join(scratch, name))
        cwd = os.getcwd()
        os.chdir(scratch)
        try:
            rows = ["Markov Model", "PoissonMonteCarlo Model"]
            quiet = globals()["log"]
            globals()["log"] = lambda text: None
            run(scratch, ["pick3"], rows, None, "2026-11-22", 40)
            first = load_record(scratch, "pick3")
            assert first["months"][0] == "2025-10" and first["months"][-1] == "2026-10" and len(first["months"]) == 10, first["months"]
            assert sorted(first["rows"]) == sorted(rows), sorted(first["rows"])
            entry = first["rows"]["Markov Model"]
            assert sorted(entry["months"]) == sorted(first["months"]) and entry["plays"] == ["ticket"], entry
            october = entry["months"]["2026-10"]
            assert october["draws"] == 31 and october["bets"] == 31 and 93 <= october["stake"] <= 124 and october["unscored"] == 0, october
            assert all(len(first["random"]["months"][m]["ticket"]) == 40 for m in first["months"])
            assert not any("2025-12" <= m <= "2026-02" for m in first["months"]), "no lockbox month"
            load_rows_first = {name: dict(first["rows"][name]) for name in rows}
            # a second run keeps every month: nothing is backtested again
            stamp = entry["testedAt"]
            done, kept, left = run_game(scratch, "pick3", first["months"], first["lockbox"], rows, None, 40)
            assert (done, kept, left) == (0, 2, 0), (done, kept, left)
            assert load_record(scratch, "pick3")["rows"]["Markov Model"]["testedAt"] == stamp
            # months of an older method (2026-12-23): the settings are the served ones, the code that played them is not -
            # that row alone is backtested anew, by the daily run and by the worker's
            stale = load_record(scratch, "pick3")
            other, dated = stale["rows"][rows[1]], stale["rows"][rows[1]]["months"]
            assert other.pop("method") == METHOD and entry["method"] == METHOD
            other["months"] = {m: {**t, "profit": 9999.0} for m, t in dated.items()}
            write_record(scratch, "pick3", stale)
            assert run_game(scratch, "pick3", first["months"], first["lockbox"], rows, None, 40) == (1, 1, 0), "the stale row alone"
            fresh = load_record(scratch, "pick3")["rows"]
            assert fresh[rows[1]]["months"] == dated and fresh[rows[1]]["method"] == METHOD and fresh[rows[0]]["testedAt"] == stamp, fresh[rows[1]]
            assert not stands({"months": dated}, {}) and not stands({}, {}) and stands({"months": dated, "method": METHOD}, {})
            # the marks (2026-12-23): written on every run without a backtest - a record written before them gets them,
            # and a new decision of the gate moves them; the settings' own months stay as they were backtested
            path = os.path.join(scratch, "bestParams_pick3.json")
            served = json.load(open(path)) if os.path.exists(path) else {}
            old = load_record(scratch, "pick3")
            for name in rows:
                assert sorted(old["rows"][name]["tunedOn"]["marks"]) == first["months"], old["rows"][name].get("tunedOn")
                del old["rows"][name]["tunedOn"]
            write_record(scratch, "pick3", old)
            decided = {"date": "2026-11-21T12:00:00+00:00", "decision": "replaced", "window_days": 60, "run_trials": 8, "study_trials": 8}
            with open(path, "w") as handle:
                json.dump({**served, **{k: v for k, v in entry["values"].items()}, "tuningGate": {"Markov Model": decided}}, handle)
            before = globals()["fixed_by_search"]
            globals()["fixed_by_search"] = lambda *_: {}   # the search's fixed values have a check of their own below
            try:
                assert run_game(scratch, "pick3", first["months"], first["lockbox"], rows, None, 40, today="2026-11-22")[0] == 0
                marks = load_record(scratch, "pick3")["rows"]["Markov Model"]
                assert marks["testedAt"] == stamp and marks["months"] == entry["months"], "nothing backtested again"
                assert [m for m in first["months"] if marks["tunedOn"]["marks"][m] != "clean"] == ["2026-09", "2026-10"], marks["tunedOn"]
                assert marks["tunedOn"]["firstClean"] == "2026-12" and said(marks).endswith("(2 left out: tuned on)"), (marks["tunedOn"], said(marks))
                with open(path, "w") as handle:   # tuned on the default search's 360 draws
                    json.dump({**served, **entry["values"], "tuningGate": {"Markov Model": {**decided, "window_days": 500}}}, handle)
                run_game(scratch, "pick3", first["months"], first["lockbox"], rows, None, 40, today="2026-11-22")
                marks = load_record(scratch, "pick3")["rows"]["Markov Model"]
                assert set(marks["tunedOn"]["marks"].values()) == {"tuned"} and said(marks).startswith("no month outside the tuning window yet, the first clean one is 2026-12"), said(marks)
            finally:
                globals()["fixed_by_search"] = before
            import RunBacktest as _marks_rb
            assert fixed_by_search(_marks_rb, "Markov Model", "pick3").get("markovMinOccurences") == 1 and "markovBayesianMinOccurences" not in fixed_by_search(_marks_rb, "Markov Model", "pick3")
            assert fixed_by_search(_marks_rb, "No Model", "pick3") is None
            # settings replaced since, on a record without marks: nothing of it counts up to its backtest
            gone = mark_row(scratch, "pick3", "Markov Model", {"months": dict(entry["months"]), "values": {"markovAlpha": -1}, "testedAt": "2026-11-02T10:00:00Z"},
                            first["months"], {}, {"markovAlpha": 5}, {"draws": []}, first["lockbox"])
            assert set(gone["tunedOn"]["marks"].values()) == {"unknown"} and gone["tunedOn"]["firstClean"] == "2026-12", gone["tunedOn"]
            kept_marks = mark_row(scratch, "pick3", "Markov Model", {**gone, "tunedOn": {"marks": {"2026-10": "clean"}}}, first["months"], {}, {"markovAlpha": 5}, {"draws": []}, None)
            assert kept_marks["tunedOn"] == {"marks": {"2026-10": "clean"}}, "and marks it has stay with the settings they are of"
            with open(path, "w") as handle:
                json.dump(served, handle)
            # a changed setting: that row alone is backtested anew, all its months
            path = os.path.join(scratch, "bestParams_pick3.json")
            params = json.load(open(path)) if os.path.exists(path) else {}
            key = next(k for k in entry["values"] if isinstance(entry["values"][k], (int, float)) and not isinstance(entry["values"][k], bool))
            params[key] = entry["values"][key] * 2 + 1
            json.dump(params, open(path, "w"))
            others = load_record(scratch, "pick3")["rows"]["PoissonMonteCarlo Model"]
            shared = key in others["values"]
            done, kept, left = run_game(scratch, "pick3", first["months"], first["lockbox"], rows, None, 40)
            assert done >= 1 and done + kept == 2 and left == 0 and (shared or done == 1), (done, kept, left, shared)
            again = load_record(scratch, "pick3")["rows"]["Markov Model"]
            assert again["values"][key] == params[key] and len(again["months"]) == 10, again["values"]
            # out of time before the first row: everything is left, the file stays readable
            params[key] = entry["values"][key]
            json.dump(params, open(path, "w"))
            done, kept, left = run_game(scratch, "pick3", first["months"], first["lockbox"], ["Markov Model"], time.time() - 1, 40)
            assert (done, left) == (0, 1), (done, kept, left)
            # side by side (the CPU worker's run): a process per row and month gives the months the serial run gave
            os.remove(record_path(scratch, "pick3"))
            from HyperoptStatistics import GAME_CONFIG as _config
            import RunBacktest as _rb
            _context = game_context(scratch, "pick3", _config["pick3"])

            def in_process(game, row, month):
                _t, row_params, _m = _rb.served_params(scratch, game, "served")
                totals, plays, values, from_default = run_row(scratch, game, row, [month], row_params, _context, 600)
                return {"months": totals, "plays": plays, "values": values, "fromDefault": from_default, "seconds": 1}
            run_parallel(scratch, ["pick3"], 1, rows, "2026-11-22", 40, launch=in_process)
            beside = load_record(scratch, "pick3")
            assert all(sorted(beside["rows"][name]["tunedOn"]["marks"]) == beside["months"] for name in rows), "the worker's run marks its months too"
            assert sorted(beside["rows"]) == sorted(rows) and beside["rows"]["Markov Model"].get("worker") is True, sorted(beside["rows"])
            for name in rows:
                serial, apart = load_rows_first[name]["months"], beside["rows"][name]["months"]
                assert sorted(serial) == sorted(apart), (name, sorted(apart))
                assert all(serial[m]["draws"] == apart[m]["draws"] and serial[m]["stake"] == apart[m]["stake"] for m in serial), name
                same_money = [m for m in serial if serial[m]["profit"] == apart[m]["profit"]]
                print(f"  side by side, {name}: {len(same_money)} of {len(serial)} months with the serial run's result")
            done, kept, left = run_game(scratch, "pick3", first["months"], first["lockbox"], rows, None, 40)
            assert (done, kept, left) == (0, 2, 0), ("the daily job keeps what the worker's run wrote", done, kept, left)
            # a row cut off at its time limit: with an hour or more of its own it is marked slow and passed over until
            # its settings change, and it goes behind the other rows; cut off with less, it is left for the next run
            class TrialPruned(Exception):
                pass
            real_row = globals()["run_row"]
            asked = []

            def cut_off(root, game, row, months, row_params, context, seconds):
                asked.append(row)
                if row != "Markov Model":
                    return real_row(root, game, row, months, row_params, context, seconds)
                error = TrialPruned()
                error.backtest_values, error.backtest_default = dict(entry["values"]), list(entry.get("fromDefault") or [])
                raise error
            globals()["run_row"] = cut_off
            try:
                os.remove(record_path(scratch, "pick3"))
                done, kept, left = run_game(scratch, "pick3", first["months"], first["lockbox"], rows, time.time() + 4000, 40)
                marked = load_record(scratch, "pick3")["rows"]["Markov Model"]
                assert (done, left) == (1, 1) and "slow" not in marked and marked.get("error"), (done, kept, left, marked)
                asked.clear()
                done, kept, left = run_game(scratch, "pick3", first["months"], first["lockbox"], rows, time.time() + 7200, 40)
                marked = load_record(scratch, "pick3")["rows"]["Markov Model"]
                assert (done, kept, left) == (0, 1, 0) and marked["slow"]["allowed"] >= SLOW_SECONDS and not marked.get("months"), (done, kept, left, marked)
                assert asked == ["Markov Model"], asked
                asked.clear()
                done, kept, left = run_game(scratch, "pick3", first["months"], first["lockbox"], rows, time.time() + 7200, 40)
                assert (done, kept, left) == (0, 2, 0) and asked == [], ("a slow row is not started again", done, kept, left, asked)
                params[key] = entry["values"][key] * 2 + 1
                json.dump(params, open(path, "w"))
                run_game(scratch, "pick3", first["months"], first["lockbox"], rows, time.time() + 7200, 40)
                assert asked and asked[-1] == "Markov Model", ("changed settings: tried again, behind the others", asked)
                params[key] = entry["values"][key]
                json.dump(params, open(path, "w"))
            finally:
                globals()["run_row"] = real_row
            assert [catboost_threads(20, n) for n in (0, 1, 4, 10, 20, 30)] == [1, 8, 5, 2, 1, 1], "CatBoost months share the processors"
            assert served_now({"a": 1}, [], {"a": 1}) and not served_now({"a": 1}, [], {"a": 2})
            assert served_now({"a": 1}, ["a"], {}) and not served_now({"a": 1}, [], {}), "a value that was tuned then and is gone now is a change"
            globals()["log"] = quiet
        finally:
            os.chdir(cwd)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    print("BacktestRecord self-check OK")


def main():
    import RunBacktest as rb
    parser = argparse.ArgumentParser(description="The lottery rows' backtest record over ten calendar months")
    parser.add_argument("-g", "--games", default=",".join(rb.LOTTERY_GAMES))
    parser.add_argument("--rows", default="", help="only these rows (display names, comma separated)")
    parser.add_argument("--budget", type=float, default=None, help="seconds after which no new row is started")
    parser.add_argument("--today", default=None, help="the day the months are counted back from (default: today, UTC)")
    parser.add_argument("--workers", type=int, default=0, help="processes side by side, one per row and month (the CPU worker); no budget")
    parser.add_argument("--task-game"), parser.add_argument("--task-row"), parser.add_argument("--task-months"), parser.add_argument("--task-out")
    parser.add_argument("--task-threads", type=int, default=1)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.task_game:   # one process of run_parallel: no lock (the parent holds it), the result into --task-out
        os.chdir(ROOT)
        globals()["log"] = lambda text: None
        return run_task(ROOT, args.task_game, args.task_row, args.task_months.split(","), args.task_out, args.task_threads)
    if args.self_check:
        _self_check()
        return 0
    games = [g for g in args.games.split(",") if g in rb.LOTTERY_GAMES]
    os.chdir(ROOT)
    if not rb.create_lock():
        print("another pipeline run holds process.lock")
        return 3
    try:
        only = [r.strip() for r in args.rows.split(",") if r.strip()] or None
        if args.workers > 0:
            return run_parallel(ROOT, games, args.workers, only, args.today, budget=args.budget)
        return run(ROOT, games, only, args.budget, args.today)
    finally:
        rb.remove_lock()


if __name__ == "__main__":
    sys.exit(main())
