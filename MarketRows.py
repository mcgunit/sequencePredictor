#!/usr/bin/env python3
"""
The market rows under a proper score (README roadmap item 4, phase M3).

The Regime HMM row is interesting only if it carries information beyond
GARCH - the variance part of a regime model is volatility clustering, which
GARCH already captures - and a proper scoring rule has to decide that before
any hit rate or paper P&L is read: tuning or judging on the P&L of the fixed
rule would quietly turn the row back into the allocator this track does not
build. So this script backtests the market rows (GARCH, Regime HMM and its
two ablations) together with the positional base rows the market games run,
walk-forward over the newest -d game days, exactly as TrainMetaLearner
collects its table (src/Backtester with the per-slot probabilities), and
scores every row by the MEAN LOG-SCORE of the probability it gave the bin
that then happened - higher is better, log(1/K) = -2.303 is the uniform
forecast, and a row below it is worse than saying nothing.

Every difference to the GARCH reference (and to uniform) comes with a 95%
paired interval over days, so "adds information beyond GARCH" is a claim
about the interval's lower bound, not about a point estimate. The interval
is Student's t on the means of blocks of consecutive days sized by the
game's cadence (block_length: the daily score differences are serially
dependent, and days taken singly made the intervals too narrow; until
2026-12-28 the blocks were resampled, block_interval), and the record states, per interval column, how many rows were
held against it next to the "better" readings chance alone gives. Hit
rates (exact, adjacent, direction), the reliability of each row's
probabilities bin by bin, and the P&L of the fixed rule with the real
returns are reported next to it - as information, after the score.

The three baseline rows are scored the same way (26 Oct 2026; until then
they carried tickets but no probabilities, so the table could not say
whether a row beat them): random gives every bin 1/K; column_frequency
gives each position its bins' counts over the game days STRICTLY BEFORE
the scored day - the history the Backtester builds the baseline tickets
from - plus one per bin (add-one, so no bin is impossible; the smoothing
is stated in the record); global_frequency the same counts pooled over the
positions. Beating uniform is not skill on its own: the bins are equally
likely over the whole history, not within every stretch of it (see
src/MarketGame.py), and a row that only knows which bins the period
favours beats uniform without forecasting anything. So every row also
gets vs_frequency - the paired interval of its daily log-score minus
column_frequency's. A row is credited for more than the frequencies only
when it beats uniform too (vs_baselines, 2026-12-21): on non-stationary
data the frequencies can score below uniform, and beating them alone is
then no more than saying nothing; such a report carries
frequency_below_uniform.

The lockbox days (lockbox.json) leave the table before scoring, as
everywhere else. A probability below 1e-4 is scored as 1e-4 (a proper score
needs a finite log; the floor is stated in the record).

A row that puts ZERO on a bin is not a probability forecast and is not read
as one (2026-12-22). The Markov row with pair scoring names four candidate
bins per slot and gives the other six exactly 0 (src/Markov.py); the Monte
Carlo row gives 0 to a bin no simulation landed on. Every realised bin
outside the candidates then scores log(1e-4) = -9.21: a row naming four
bins at 0.25 reads -6.08 when the realised bin is among them 4 days in 10
(no skill) and still -4.53 at 6 days in 10, against -2.303 for uniform -
its log-score measures the floor, not what it knows, and "worse than
saying nothing" was a wrong reading of it (production, 20 Dec 2026: Markov
-6.41 on crypto with an exact rate of 12.6%). Such a row is marked
probability_forecast false, its log-score and the three log-score
intervals are left out (the mean the floor gives is kept as
log_score_at_floor, with the count of zero bins), and it is judged
on what it does give, a ticket: vs_frequency_exact is the paired
interval, over the days both have a ticket, of its daily exact hit rate minus the column_frequency ticket's. A report from before
has no mark: its rows read as they were written.

    python3 -c "import MarketRows; MarketRows._self_check()"   # the scoring on synthetic days, no backtest

    python3 MarketRows.py                            # crypto and shares, newest 250 game days
    python3 MarketRows.py -g crypto -d 60 --market-only
    python3 MarketRows.py --root /elsewhere/checkout

Takes process.lock (it is a full backtest); writes
data/controls/markets/<market>-rows.json, which the market pages read.
"""

import os
# One BLAS thread per process, set before numpy loads: the Backtester forks a
# worker per core, and a numpy-heavy row (the HMM's EM) in fifteen workers
# each spinning sixteen OpenBLAS threads put the load average at 230 and the
# run at a crawl (measured 30 Sept 2026). The tuners pin it the same way.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone

import numpy as np
from scipy.stats import t as student_t

from src.Backtester import Backtester
from src.DataLoader import DataLoader
from src.Helpers import Helpers
from src.HyperoptRunner import install_sigterm_handler
from src.Lockbox import load as load_lockbox, split_rows as lockbox_split, describe as describe_lockbox, as_json as lockbox_json
from src.MarketGame import K_BINS, direction_of, quantile_edges
from src.MarketModels import GARCH_NAME, LOG_FLOOR, MARKET_MODEL_NAMES, MarketHistory, build_market_models
from src.MarketSettle import FEE
from src.ModelFactory import build_models, prepare_foundation_scores, with_defaults
from HyperoptStatistics import GAME_CONFIG, is_running, create_lock, remove_lock

helpers = Helpers()

DEFAULT_DAYS = 250
# The interval's blocks by game cadence (2026-12-21, block_length): about two
# trading weeks for a daily game, a month for a week game, two months for a
# month game.
BLOCK_DAILY = 10
BLOCK_WEEKLY = 4
BLOCK_MONTHLY = 2
# The chance of one interval reading "better" (or "worse") when the row is
# no different: 2.5% per side of a 95% interval. A report holds many rows
# against each baseline, uncorrected (2026-12-21): the record states each
# comparison's count and how many "better" readings chance alone gives.
SIDE_ALPHA = 0.025
BASELINE_ROWS = ("random", "global_frequency", "column_frequency")
# The baselines' probabilities (26 Oct 2026): add-one smoothing on the bin
# counts, and the row every other row is held against for "more than the
# frequencies" (vs_frequency) - the per-position one, as specific as the
# per-slot forecast every row gives.
FREQUENCY_SMOOTHING = 1.0
FREQUENCY_REFERENCE = "column_frequency"
RESULT_DIR = os.path.join("data", "controls", "markets")


def result_path(root, market):
    return os.path.join(root, RESULT_DIR, f"{market}-rows.json")


# --- scoring one row ------------------------------------------------------------
def day_edges(history, upto):
    """The edges the game day at returns-row `upto` was cut with: quantiles of the rows before it."""
    return [quantile_edges(history[:upto, pos], K_BINS) for pos in range(history.shape[1])]


def baseline_position_scores(draws_before, positions, k=K_BINS, smoothing=FREQUENCY_SMOOTHING):
    """
    The three baseline rows' per-slot probabilities ({bin: p} per position)
    for one game day, from `draws_before` - the game's draws STRICTLY BEFORE
    that day, drawn order (numbers[:i], the rows the Backtester counts the
    baseline tickets over: every earlier day, no window):
      random:           1/K per bin, the forecast behind a uniform pick;
      column_frequency: each position's own bin counts, plus `smoothing`
                        per bin, normalised;
      global_frequency: the counts pooled over the positions, the same
                        distribution in every slot.
    With the smoothing no bin gets probability 0, so a baseline never needs
    the log floor. An empty history leaves every slot uniform (the
    Backtester's tickets fall back to bin 0 there; a forecast has no
    reason to). A value outside 0..k-1 is not a bin and is not counted.
    """
    draws = np.asarray(draws_before, dtype=int)
    draws = draws[:, :positions] if draws.ndim == 2 and len(draws) else np.zeros((0, positions), dtype=int)

    def distribution(values):
        values = values[(values >= 0) & (values < k)]
        counts = np.bincount(values, minlength=k)[:k].astype(float) + smoothing
        total = counts.sum()
        return {b: (float(counts[b] / total) if total > 0 else 1.0 / k) for b in range(k)}

    pooled = distribution(draws.ravel())
    return {
        "random": [{b: 1.0 / k for b in range(k)} for _ in range(positions)],
        "global_frequency": [dict(pooled) for _ in range(positions)],
        "column_frequency": [distribution(draws[:, pos]) for pos in range(positions)],
    }


def block_length(dates, n=None):
    """
    The interval's block for a game's scored days (2026-12-21): daily
    log-score differences on market data are serially dependent (volatility
    clustering), so days are taken in blocks of consecutive days, sized by the game's cadence - the median calendar gap between consecutive
    scored dates: up to 4 days (a daily game, weekends included) gives
    BLOCK_DAILY, up to 10 days (a week game) BLOCK_WEEKLY, longer (a month
    game) BLOCK_MONTHLY. The block never exceeds sqrt(n) of the n days, so
    a short series keeps enough blocks to vary. Fewer than two dates, or
    dates that do not parse, give 1 (days taken singly).
    """
    keys = sorted({str(d)[:10] for d in dates})
    n = len(keys) if n is None else int(n)
    if len(keys) < 2 or n < 2:
        return 1
    try:
        parsed = [datetime.strptime(k, "%Y-%m-%d") for k in keys]
    except ValueError:
        return 1
    gap = float(np.median([(b - a).days for a, b in zip(parsed, parsed[1:])]))
    block = BLOCK_DAILY if gap <= 4 else (BLOCK_WEEKLY if gap <= 10 else BLOCK_MONTHLY)
    return max(1, min(block, int(math.isqrt(n))))


def block_interval(values, block=1):
    """
    The mean over days with its 95% interval: {mean, lo, hi, days}. `values`
    are in day order. The days are cut into n // block runs of consecutive
    days (as equal as they go, none dropped) and the interval is Student's t
    on the runs' means (2026-12-28): mean +/- t(runs - 1) x sd of the runs'
    means / sqrt(runs). Serial dependence inside a run stays inside it, and
    the t pays for the few runs there are. Until then it was a percentile
    block bootstrap, which is too narrow at these lengths: a worthless row
    read "better" in 3.0 to 4.6% of reports where the report counts on 2.5%
    (SIDE_ALPHA). block = 1 is the plain paired t on days. Fewer than 3 days
    or 2 runs: the mean alone, no interval to read a verdict from.
    """
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n == 0:
        return None
    mean = float(values.mean())
    runs = n // max(1, min(int(block or 1), n))
    if n < 3 or runs < 2:
        return {"mean": mean, "lo": None, "hi": None, "days": n}
    means = np.array([part.mean() for part in np.array_split(values, runs)])
    half = float(student_t.ppf(1 - SIDE_ALPHA, runs - 1) * means.std(ddof=1) / math.sqrt(runs))
    return {"mean": mean, "lo": mean - half, "hi": mean + half, "days": n}


def verdict(interval):
    if interval is None:
        return "no days"
    if interval["lo"] is None:
        return "no difference"      # too few days for an interval (block_interval)
    if interval["lo"] > 0:
        return "better"
    if interval["hi"] < 0:
        return "worse"
    return "no difference"


def baselines_verdict(vs_uniform, vs_frequency):
    """
    The one verdict a row is credited on against the baselines (2026-12-21):
    "better" only when it beats uniform AND the column frequencies. On
    non-stationary market data the frequencies can score below uniform, and
    a row about as good as uniform then "beat the frequencies" without
    knowing anything (sharesweek, 20 Dec 2026). "worse" when it is below
    either, "no difference" otherwise, None when either interval is missing
    (the frequency row itself, a report without the frequencies, no days).
    markets.js describeRows computes the same from the two fields for a
    record written before vs_baselines.
    """
    if not vs_uniform or not vs_frequency:
        return None
    a, b = vs_uniform.get("verdict"), vs_frequency.get("verdict")
    if a == "better" and b == "better":
        return "better"
    if a == "worse" or b == "worse":
        return "worse"
    return "no difference"


def frequency_below_uniform(rows, frequency=FREQUENCY_REFERENCE):
    """True when the frequency row's interval against uniform lies below zero (2026-12-21): its bar is then lower than saying nothing."""
    row = next((r for r in rows if r.get("name") == frequency), None)
    return bool(row and row.get("vs_uniform") and row["vs_uniform"].get("verdict") == "worse")


def comparisons(rows):
    """
    Per interval column, how many model rows were held against it and how
    many read "better", next to the "better" readings chance alone gives at
    SIDE_ALPHA per comparison (2026-12-21; no adjustment of the verdicts).
    Baseline rows are left out, as in the pages' credit lists (markets.js
    comparisonsOf counts the same).
    """
    out = {}
    models = [r for r in rows if r.get("kind") != "baseline"]
    # vs_frequency_exact (2026-12-22) is held by the rows that are no probability forecast only; they have none of the others
    for key in ("vs_uniform", "vs_reference", "vs_frequency", "vs_baselines", "vs_frequency_exact"):
        held = [r for r in models if r.get(key)]
        verdict_of = (lambda r: r[key]) if key == "vs_baselines" else (lambda r: r[key].get("verdict"))
        better = sum(1 for r in held if verdict_of(r) == "better")
        out[key] = {"rows": len(held), "better": better, "chance_better": round(len(held) * SIDE_ALPHA, 2)}
    return out


def score_rows(results, dates, history, day_index, model_names, k=K_BINS, fee=FEE, floor=LOG_FLOOR, game_numbers=None):
    """
    Per row: the daily mean log-score, hit rates, direction, the fixed
    rule's P&L with the real returns, and the reliability by bin. `day_index`
    maps a game date to its row in the returns history. `game_numbers` is
    the game history the Backtester ran on (the same load, oldest first):
    the baselines' probabilities are counted from its rows before each day
    (baseline_position_scores); without it they get none, as before 26 Oct
    2026.
    """
    per_row = {}
    names = list(model_names) + list(BASELINE_ROWS)
    for name in names:
        per_row[name] = {"log": {}, "exact": 0, "adjacent": 0, "direction": 0, "positions": 0, "days": 0,
                         "trades": 0, "pnl": 0.0, "predicted_mass": np.zeros(k), "realised": np.zeros(k), "scored_positions": 0,
                         "history_mismatch": 0,
                         # 2026-12-22: the day's exact hit rate (for the paired interval of a row that is no
                         # probability forecast), the bin probabilities at exactly zero over the scored slots, and
                         # the realised bins scored at the floor
                         "exact_days": {}, "zero_bins": 0, "floored": 0}
    for row in results:
        i = row.get("index")
        date = dates[i] if isinstance(i, int) and 0 <= i < len(dates) else None
        key = None if date is None else str(date)[:10]
        if key not in day_index:
            continue
        upto = day_index[key]
        edges = day_edges(history, upto)
        real_returns = history[upto]
        actual = [int(v) for v in row.get("actual_ordered") or row.get("actual") or []]
        if len(actual) != history.shape[1]:
            continue
        baseline_slots = {}
        if game_numbers is not None and 0 <= i < len(game_numbers):
            # The day's own draw has to be row i of the history the counts come
            # from: if the two loads disagreed, the counts would be off by a day
            # and could hold the day itself. Then the baselines get no
            # probability that day, and the count goes into the record's errors.
            if [int(v) for v in game_numbers[i][:len(actual)]] == actual:
                baseline_slots = baseline_position_scores(game_numbers[:i], len(actual), k)
            else:
                for name in BASELINE_ROWS:
                    per_row[name]["history_mismatch"] += 1
        for name in names:
            entry = per_row[name]
            prediction = row.get(f"{name}_prediction")
            if prediction and len(prediction) == len(actual):
                entry["days"] += 1
                entry["exact_days"][key] = sum(int(int(p) == int(a)) for p, a in zip(prediction, actual)) / len(actual)
                for pos, (p, a) in enumerate(zip(prediction, actual)):
                    p, a = int(p), int(a)
                    entry["positions"] += 1
                    entry["exact"] += int(p == a)
                    entry["adjacent"] += int(abs(p - a) <= 1)
                    predicted_direction = direction_of(p, edges[pos])
                    real_direction = 1 if real_returns[pos] > 0 else (-1 if real_returns[pos] < 0 else 0)
                    entry["direction"] += int(predicted_direction == real_direction and real_direction != 0)
                    if p >= k / 2:
                        entry["trades"] += 1
                        entry["pnl"] += float(real_returns[pos]) - fee
            slots = row.get(f"{name}_position_scores") or baseline_slots.get(name)
            if slots and len(slots) == len(actual):
                probabilities = helpers.normalize_position_scores(slots)
                logs = []
                for pos, a in enumerate(actual):
                    slot = probabilities[pos] if pos < len(probabilities) else {}
                    if not slot:
                        continue
                    p_actual = float(slot.get(a, slot.get(str(a), 0.0)))
                    logs.append(math.log(max(p_actual, floor)))
                    entry["floored"] += int(p_actual < floor)
                    for b in range(k):
                        p_bin = float(slot.get(b, slot.get(str(b), 0.0)))
                        entry["predicted_mass"][b] += p_bin
                        entry["zero_bins"] += int(not p_bin > 0.0)    # a missing bin, a zero and a nan all count
                    entry["realised"][a] += 1
                    entry["scored_positions"] += 1
                if logs:
                    entry["log"][key] = float(np.mean(logs))
    return per_row


def summarise(per_row, reference, k=K_BINS, frequency=FREQUENCY_REFERENCE, block=None):
    """
    One record per row: the mean log-score and three paired intervals over
    days - vs_uniform (log 1/K), vs_reference (GARCH) and vs_frequency (the
    column_frequency baseline, 26 Oct 2026: beating uniform can be knowing
    the period's bins, beating this is more than that) - and vs_baselines,
    the one verdict a row is credited on (baselines_verdict: better than
    uniform and the frequencies both, 2026-12-21). A difference is taken
    only over the days both rows scored. `block`: the interval's block in
    days (block_interval); None derives it from the scored dates' cadence
    (block_length, 2026-12-21).

    A row that put zero on any bin of a scored slot (score_rows' zero_bins)
    is no probability forecast (2026-12-22, module docstring): its record
    says probability_forecast false, log_score and the three log-score
    intervals stay None (so no reader lists a verdict for it), the mean its
    floored logs give is kept as log_score_at_floor, and vs_frequency_exact
    judges it - the paired interval of its daily exact hit rate minus the
    frequency row's ticket's, over the days both have a ticket. A marked row is no reference either: if
    the reference itself is marked, no row gets vs_reference.
    """
    uniform = math.log(1.0 / k)
    marked = {name for name, entry in per_row.items() if entry.get("zero_bins", 0) > 0}
    reference_log = {} if reference in marked else per_row.get(reference, {}).get("log", {})
    frequency_log = {} if frequency in marked else per_row.get(frequency, {}).get("log", {})
    frequency_exact = per_row.get(frequency, {}).get("exact_days", {})
    if block is None:
        scored = {d for entry in per_row.values() for d in entry.get("log", {})}
        block = block_length(scored)
    out = []
    for name, entry in per_row.items():
        if entry["days"] == 0 and not entry["log"]:
            continue
        logs = entry["log"]
        days = sorted(logs)
        common = [d for d in days if d in reference_log]
        common_frequency = [d for d in days if d in frequency_log]
        record = {
            "name": name,
            "kind": "market" if name in MARKET_MODEL_NAMES else ("baseline" if name in BASELINE_ROWS else "base"),
            "days": int(entry["days"]), "scored_days": len(days),
            "log_score": float(np.mean([logs[d] for d in days])) if days else None,
            "log_score_se": float(np.std([logs[d] for d in days], ddof=1) / math.sqrt(len(days))) if len(days) > 1 else None,
            "vs_uniform": None, "vs_reference": None, "vs_frequency": None, "vs_baselines": None,
            "exact_rate": entry["exact"] / entry["positions"] if entry["positions"] else None,
            "adjacent_rate": entry["adjacent"] / entry["positions"] if entry["positions"] else None,
            "direction_rate": entry["direction"] / entry["positions"] if entry["positions"] else None,
            "trades": int(entry["trades"]), "pnl_return": float(entry["pnl"]),
            "pnl_per_trade": float(entry["pnl"] / entry["trades"]) if entry["trades"] else None,
            "reliability": None,
            # 2026-12-22: None when the row gave no probabilities at all, False when it put zero on a bin (zero_bins of
            # scored_bins bin probabilities; floored = realised bins scored at the floor), True otherwise
            "probability_forecast": (name not in marked) if days else None,
            "zero_bins": int(entry.get("zero_bins", 0)), "scored_bins": int(entry["scored_positions"]) * k,
            "floored": int(entry.get("floored", 0)),
            "log_score_at_floor": None, "vs_frequency_exact": None,
        }
        if days:
            record["vs_uniform"] = block_interval([logs[d] - uniform for d in days], block)
            record["vs_uniform"]["verdict"] = verdict(record["vs_uniform"])
        if common and name != reference:
            record["vs_reference"] = block_interval([logs[d] - reference_log[d] for d in common], block)
            record["vs_reference"]["verdict"] = verdict(record["vs_reference"])
        if common_frequency and name != frequency:
            record["vs_frequency"] = block_interval([logs[d] - frequency_log[d] for d in common_frequency], block)
            record["vs_frequency"]["verdict"] = verdict(record["vs_frequency"])
        record["vs_baselines"] = baselines_verdict(record["vs_uniform"], record["vs_frequency"])
        if name in marked:
            # not a probability forecast (2026-12-22): no log-score reading, judged on the exact hit rate
            record["log_score_at_floor"] = record["log_score"]
            for key in ("log_score", "log_score_se", "vs_uniform", "vs_reference", "vs_frequency", "vs_baselines"):
                record[key] = None
            own = entry.get("exact_days", {})
            paired = [d for d in sorted(own) if d in frequency_exact]
            if paired and name != frequency:
                record["vs_frequency_exact"] = block_interval([own[d] - frequency_exact[d] for d in paired], block)
                record["vs_frequency_exact"]["verdict"] = verdict(record["vs_frequency_exact"])
        n = entry["scored_positions"]
        if n:
            record["reliability"] = {"predicted": [float(v / n) for v in entry["predicted_mass"]],
                                     "realised": [float(v / n) for v in entry["realised"]]}
        out.append(record)
    out.sort(key=lambda r: (r["log_score"] is None, -(r["log_score"] if r["log_score"] is not None else 0), -(r["exact_rate"] or 0)))
    return out


# --- one market -----------------------------------------------------------------
def run_market(market, cfg, root, days, market_only, lockbox):
    dataPath = os.path.join(root, "data", "trainingData", market)
    bestParams = {}
    bestParamsPath = os.path.join(root, f"bestParams_{market}.json")
    if os.path.exists(bestParamsPath):
        with open(bestParamsPath) as handle:
            bestParams = json.load(handle)

    loader = DataLoader()
    loader.setDataPath(dataPath)
    loader.setGameRange(cfg["min"], cfg["max"])
    loader.setDrawSize(cfg["draw_size"])
    numbers, _, _ = loader.load_numbers(skipLastColumns=cfg["skip_last_columns"])
    total_rows = len(numbers)
    if total_rows == 0:
        print(f"{market}: no game history, skipping")
        return None
    dates = list(getattr(loader, "dates", []))
    # A game shorter than the window (a week game: 221 weeks against 250 days)
    # keeps a history floor rather than starting at week 0, where every row
    # fails for want of history (8 Oct 2026).
    start_index = max(min(100, total_rows // 2), total_rows - days)

    history_source = MarketHistory(dataPath)
    history_days, history = history_source.visible(0)
    day_index = {d: i for i, d in enumerate(history_days)}

    if market_only:
        # over the served defaults, as build_models and Predictor.py read the file (2026-12-23): a key it does not hold
        # (a month game has no file at all) ran the HMM rows on the old expanding window and three features here
        models = build_market_models(dataPath, with_defaults(bestParams))
    else:
        models = build_models(dataPath, bestParams, is_positional=True, game=market)
    model_names = list(models)

    # The foundation rows (Chronos by default, TimesFM when enabled) forecast
    # here, in the parent, before the Backtester forks: a foundation model
    # carried into a forked worker refuses to start a worker of its own and
    # the row then scores nothing. Until 5 Oct 2026 this call was missing
    # and every Sunday report lacked the Chronos row - thirty "unavailable"
    # lines in the log, no row, no error (see errors below).
    foundation = prepare_foundation_scores(models, start_index, total_rows,
                                           skipLastColumns=cfg["skip_last_columns"],
                                           specialColumnCount=cfg["special_column_count"],
                                           label=f"{market}: ")

    backtester = Backtester(loader)
    for name, model in models.items():
        backtester.add_model(name, model)
    print(f"\n{market}: backtesting {total_rows - start_index} game days with {len(models)} rows "
          f"({', '.join(n.replace(' Model', '') for n in model_names)})...")
    started = time.time()
    results = backtester.backtest(start_index=start_index, end_index=total_rows, skipLastColumns=cfg["skip_last_columns"],
                                  special_column_count=cfg["special_column_count"], include_baselines=True,
                                  collect_scores=True, verbose=True, game=market)
    elapsed = time.time() - started
    results, locked = lockbox_split(results, dates, lockbox)
    if lockbox:
        print(f"{market}: {describe_lockbox(lockbox)} - {len(locked)} day(s) withheld, {len(results)} scored")
    if not results:
        print(f"{market}: nothing to score")
        return None
    errors = {}
    for row in results:
        for key, value in row.items():
            if key.endswith("_error"):
                errors[key[:-6]] = errors.get(key[:-6], 0) + 1
    for name, count in errors.items():
        print(f"{market}: {name} failed on {count} day(s): "
              f"{next(r[f'{name}_error'] for r in results if f'{name}_error' in r)}")

    # `numbers` is the load the Backtester made its own of (same loader, same
    # columns): the baselines' frequencies are counted from it day by day
    per_row = score_rows(results, dates, history, day_index, model_names, game_numbers=numbers)
    # the interval's block from the game's cadence (2026-12-21): the same one summarise would derive, kept for the record
    block = block_length({d for entry in per_row.values() for d in entry["log"]})
    rows = summarise(per_row, GARCH_NAME, block=block)
    for name in BASELINE_ROWS:
        if per_row[name]["history_mismatch"]:
            errors[name] = per_row[name]["history_mismatch"]
            print(f"{market}: {name} got no probability on {errors[name]} day(s) - the backtest's draw was not the game history's row")
    # The reference itself without a probability forecast (2026-12-22): no row is held against it, said in errors.
    if any(r["name"] == GARCH_NAME and r.get("probability_forecast") is False for r in rows):
        errors[GARCH_NAME] = "no probability forecast (zero on a bin): no row is held against it"
        print(f"{market}: {GARCH_NAME} put zero on a bin - no row is held against it in this report")
    # A row that scored no day at all is a defect, not a quiet absence: it
    # goes into errors (the page lists those names) and into the log.
    reported = {r["name"] for r in rows}
    for name in model_names:
        if name not in reported:
            why = "no forecast succeeded before the backtest" if foundation.get(name) == 0 else "no scored day"
            if isinstance(errors.get(name), int):      # it raised on every day: keep that count
                why = f"failed on {errors[name]} day(s), {why}"
            errors[name] = why
            print(f"{market}: {name} scored no day - {why}")
    scored_dates = sorted({str(dates[r['index']])[:10] for r in results if isinstance(r.get('index'), int)})
    record = {
        "market": market, "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "days_requested": days, "days_scored": len(results), "first_day": scored_dates[0] if scored_dates else None,
        "last_day": scored_dates[-1] if scored_dates else None, "k": K_BINS, "uniform_log_score": math.log(1.0 / K_BINS),
        "probability_floor": LOG_FLOOR, "reference": GARCH_NAME, "fee": FEE,
        # the intervals: Student's t on the means of blocks of consecutive game days (2026-12-28; before, a percentile
        # bootstrap of such blocks, and days singly until 2026-12-21). The key keeps its name for the pages
        "interval_method": "student t on block means", "bootstrap_block": block,
        # the baselines' probabilities (26 Oct 2026): counts over every game day before the scored one, plus this per bin;
        # vs_frequency holds each row against frequency_reference
        "frequency_reference": FREQUENCY_REFERENCE, "frequency_smoothing": FREQUENCY_SMOOTHING,
        # vs_baselines credits a row only above uniform and the frequencies both; the flag marks a report whose
        # frequencies score below uniform, so a row "above the frequencies" alone has shown nothing (2026-12-21)
        "frequency_below_uniform": frequency_below_uniform(rows),
        # per interval column: rows held against it, how many read "better", and how many chance alone gives (2026-12-21)
        "comparisons": comparisons(rows), "side_alpha": SIDE_ALPHA,
        # rows that put zero on a bin (2026-12-22): no log-score reading, judged on vs_frequency_exact - the paired
        # interval of the daily exact hit rate against the frequency_reference ticket's
        "not_probability_forecast": [r["name"] for r in rows if r.get("probability_forecast") is False],
        "market_only": bool(market_only), "rows": rows, "errors": errors, "foundation_days": foundation,
        "lockbox": lockbox_json(lockbox), "lockbox_days_withheld": len(locked),
        "backtest_seconds": round(elapsed, 1), "instruments": history_source.symbols,
        # the feature set the three Regime HMM rows ran on (one tuned set, shared): what the ablations compare depends on it
        "hmm_features": str(with_defaults(bestParams)["regimeHmmFeatures"]),
    }
    os.makedirs(os.path.dirname(result_path(root, market)), exist_ok=True)
    with open(result_path(root, market), "w") as handle:
        json.dump(record, handle, indent=1)

    print(f"\n{market}: {len(results)} days scored in {elapsed:.0f}s; uniform = {record['uniform_log_score']:.3f}; "
          f"intervals over blocks of {block} day(s)")
    if record["frequency_below_uniform"]:
        print(f"{market}: the column frequencies score BELOW uniform - a row above them alone has shown nothing; "
              f"only vs_baselines (above uniform too) credits a row")
    held = record["comparisons"]["vs_baselines"]
    print(f"{market}: {held['better']} of {held['rows']} rows above uniform and the frequencies both "
          f"(chance alone gives about {held['chance_better']:.1f} 'better' at {SIDE_ALPHA:.1%} a comparison)")
    if record["not_probability_forecast"]:
        print(f"{market}: no probability forecast (zero on a bin; read on the exact hit rate against the {FREQUENCY_REFERENCE} "
              f"ticket, not on the log-score): {', '.join(record['not_probability_forecast'])}")
    print(f"{'row':<30}{'log-score':>10}{'vs GARCH':>42}{'vs column frequency':>42}{'exact':>8}{'adjacent':>10}{'direction':>10}{'trades':>8}{'P&L':>9}")
    interval_text = lambda x: f"{x['mean']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}] {x['verdict']}" if x and x["lo"] is not None else "-"
    for r in rows:
        ref_text = "reference" if r["name"] == GARCH_NAME else interval_text(r["vs_reference"])
        frequency_text = "reference" if r["name"] == FREQUENCY_REFERENCE else interval_text(r["vs_frequency"])
        if r.get("probability_forecast") is False:
            # the hit-rate reading in the frequency column, in points of exact rate (2026-12-22)
            ref_text = f"no probability forecast ({r['zero_bins']}/{r['scored_bins']} bins at 0)"
            frequency_text = "exact rate " + interval_text(r["vs_frequency_exact"])
        pct = lambda v: f"{v * 100:5.1f}%" if v is not None else "    -"
        log_text = f"{r['log_score']:+.3f}" if r["log_score"] is not None else "-"
        print(f"{r['name']:<30}{log_text:>10}{ref_text:>42}{frequency_text:>42}"
              f"{pct(r['exact_rate']):>8}{pct(r['adjacent_rate']):>10}{pct(r['direction_rate']):>10}{r['trades']:>8}{r['pnl_return']:>+9.4f}")
    print(f"Record written to {os.path.relpath(result_path(root, market), root)}")
    return record


def _self_check():
    """
    The scoring on a synthetic game, no backtest and no data/ (26 Oct 2026):
    the baselines' probabilities are counted from the days before each day
    only, with the add-one floor; every row gets vs_frequency against
    column_frequency; and the intervals a model row had before keep their
    values whatever other row is scored beside it.
        python3 -c "import MarketRows; MarketRows._self_check()"
    """
    from datetime import timedelta
    k = K_BINS

    # the counts on a hand-sized history: 2 slots, add-one, no bin at zero
    tiny = baseline_position_scores([[0, 1], [0, 2], [1, 1], [12, 1]], 2, k=3)   # 12 is no bin: not counted
    close = lambda a, b: abs(a - b) < 1e-12
    assert all(close(tiny["column_frequency"][0][b], p) for b, p in {0: 3 / 6, 1: 2 / 6, 2: 1 / 6}.items()), tiny["column_frequency"][0]
    assert all(close(tiny["column_frequency"][1][b], p) for b, p in {0: 1 / 7, 1: 4 / 7, 2: 2 / 7}.items()), tiny["column_frequency"][1]
    assert all(close(tiny["global_frequency"][s][b], p) for s in (0, 1) for b, p in {0: 3 / 10, 1: 5 / 10, 2: 2 / 10}.items()), tiny["global_frequency"]
    assert all(close(p, 1 / 3) for slot in tiny["random"] for p in slot.values())
    empty = baseline_position_scores([], 2, k=3)
    assert all(close(p, 1 / 3) for name in BASELINE_ROWS for slot in empty[name] for p in slot.values()), "no history: uniform"

    # A game whose slot 0 sits in bins 4-5 and slot 1 in bin 7 - except on the
    # scored day 35, when slot 1 draws bin 2 for the first time. Its own day
    # must not be in its counts: column_frequency then gives bin 2 exactly
    # the add-one share 1/(35 + K), not 2/(36 + K).
    n, first = 40, 30
    rng = np.random.default_rng(0)
    numbers = np.array([[4 + (d % 2), 7] for d in range(n)])
    numbers[35, 1] = 2
    returns = rng.normal(0, 0.02, size=(n, 2))
    dates = [f"2026-01-{d + 1:02d}" if d < 31 else f"2026-02-{d - 30:02d}" for d in range(n)]
    day_index = {d: i for i, d in enumerate(dates)}
    uniform_slot = {b: 1.0 / k for b in range(k)}
    results = []
    for i in range(first, n):
        actual = [int(v) for v in numbers[i]]
        oracle = [{b: (0.9 if b == a else 0.1 / (k - 1)) for b in range(k)} for a in actual]
        copy = baseline_position_scores(numbers[:i], 2)["column_frequency"]
        row = {"index": i, "actual_ordered": actual,
               GARCH_NAME + "_position_scores": [uniform_slot, uniform_slot], GARCH_NAME + "_prediction": [5, 5],
               "Oracle Model_position_scores": oracle, "Oracle Model_prediction": actual,
               "Copy Model_position_scores": copy, "Copy Model_prediction": [4, 7]}
        for name in BASELINE_ROWS:
            row[f"{name}_prediction"] = [4, 7]          # tickets only, as the Backtester stores them
        results.append(row)
    names = [GARCH_NAME, "Oracle Model", "Copy Model"]

    per_row = score_rows(results, dates, returns, day_index, names, game_numbers=numbers)
    day35 = dates[35]
    expected35 = (math.log(baseline_position_scores(numbers[:35], 2)["column_frequency"][0][int(numbers[35, 0])]) + math.log(1.0 / (35 + k))) / 2
    assert close(per_row["column_frequency"]["log"][day35], expected35), (per_row["column_frequency"]["log"][day35], expected35)
    assert all(close(v, math.log(1.0 / k)) for v in per_row["random"]["log"].values()), "random is uniform every day"
    assert len(per_row["column_frequency"]["log"]) == n - first and per_row["column_frequency"]["history_mismatch"] == 0

    # ten scored days: taken singly here (block 1), for the scoring is what is under test - in runs of three they give a
    # t on two degrees of freedom, which credits nothing
    rows = {r["name"]: r for r in summarise(per_row, GARCH_NAME, block=1)}
    assert all(rows[b]["kind"] == "baseline" and rows[b]["log_score"] is not None for b in BASELINE_ROWS)
    assert rows[FREQUENCY_REFERENCE]["vs_frequency"] is None and rows[GARCH_NAME]["vs_reference"] is None
    assert rows[FREQUENCY_REFERENCE]["vs_uniform"]["verdict"] == "better", "a concentrated game: the frequencies beat uniform"
    assert rows[GARCH_NAME]["vs_frequency"]["verdict"] == "worse", "uniform forecasts lose to the frequencies"
    assert rows["Oracle Model"]["vs_frequency"]["verdict"] == "better"
    assert close(rows["Copy Model"]["vs_frequency"]["mean"], 0.0) and rows["Copy Model"]["vs_frequency"]["verdict"] == "no difference"
    assert rows["random"]["vs_frequency"]["verdict"] == "worse" and close(rows["random"]["vs_uniform"]["mean"], 0.0)

    # the model rows' other intervals do not move with the baselines scored beside them
    before = {r["name"]: r for r in summarise(score_rows(results, dates, returns, day_index, names), GARCH_NAME, block=1)}
    assert all(before[b]["log_score"] is None for b in BASELINE_ROWS), "without the game history the baselines carry no probability"
    for name in names:
        assert before[name]["vs_uniform"] == rows[name]["vs_uniform"] and before[name]["vs_reference"] == rows[name]["vs_reference"], name

    # a backtest draw that is not the history's row: no baseline probability that day, counted
    shifted = numbers.copy()
    shifted[33, 0] = 9
    off = score_rows(results, dates, returns, day_index, names, game_numbers=shifted)
    assert off["column_frequency"]["history_mismatch"] == 1 and dates[33] not in off["column_frequency"]["log"]
    assert len(off["column_frequency"]["log"]) == n - first - 1

    # vs_baselines on the concentrated game: the frequencies beat uniform, so only the oracle is credited
    assert rows["Oracle Model"]["vs_baselines"] == "better" and rows[GARCH_NAME]["vs_baselines"] == "worse"
    assert rows[FREQUENCY_REFERENCE]["vs_baselines"] is None and not frequency_below_uniform(list(rows.values()))

    # --- 2026-12-21: frequencies below uniform. Slot 0 sits in bin 0 for the
    # first 30 days and moves through bins 1-9 on the scored days, slot 1
    # cycles through every bin: the counts then put each scored bin below
    # 1/K, column_frequency scores worse than uniform, and a row that
    # forecasts uniform "beats the frequencies" without knowing anything.
    # vs_baselines must not credit it; the report is flagged. GARCH here
    # gives the day's slot-0 bin 0.5: above uniform and the frequencies both.
    shift = np.array([[0 if d < first else 1 + d % (k - 1), d % k] for d in range(n)])
    shift_results = []
    for i in range(first, n):
        actual = [int(v) for v in shift[i]]
        shift_results.append({"index": i, "actual_ordered": actual,
                              GARCH_NAME + "_position_scores": [{b: (0.5 if b == actual[0] else 0.5 / (k - 1)) for b in range(k)}, uniform_slot],
                              GARCH_NAME + "_prediction": [actual[0], 5],
                              "Uniform Model_position_scores": [uniform_slot, uniform_slot], "Uniform Model_prediction": [5, 5],
                              **{f"{name}_prediction": [0, 0] for name in BASELINE_ROWS}})
    shifted_rows = summarise(score_rows(shift_results, dates, returns, day_index, [GARCH_NAME, "Uniform Model"], game_numbers=shift),
                             GARCH_NAME, block=1)
    srows = {r["name"]: r for r in shifted_rows}
    assert srows[FREQUENCY_REFERENCE]["vs_uniform"]["verdict"] == "worse", srows[FREQUENCY_REFERENCE]["vs_uniform"]
    assert frequency_below_uniform(shifted_rows), "a report whose frequencies score below uniform is flagged"
    assert srows["Uniform Model"]["vs_frequency"]["verdict"] == "better", "beats the weak frequencies"
    assert srows["Uniform Model"]["vs_uniform"]["verdict"] == "no difference"
    assert srows["Uniform Model"]["vs_baselines"] == "no difference", "about as good as uniform: no credit"
    assert srows[GARCH_NAME]["vs_baselines"] == "better", "above uniform and the frequencies both: credited"
    counted = comparisons(shifted_rows)
    assert counted["vs_frequency"]["better"] == 2 and counted["vs_baselines"]["better"] == 1, counted
    assert counted["vs_baselines"]["rows"] == 2 and counted["vs_reference"]["rows"] == 1, "model rows only, GARCH not against itself"
    assert close(counted["vs_uniform"]["chance_better"], round(counted["vs_uniform"]["rows"] * SIDE_ALPHA, 2))
    assert baselines_verdict({"verdict": "worse"}, {"verdict": "better"}) == "worse" and baselines_verdict(None, {"verdict": "better"}) is None

    # --- 2026-12-23: --market-only builds the market rows on the served defaults, as the full report does: without a
    # bestParams file (a month game) the HMM rows run on the 1500-day window and the returns alone, and a value the
    # file holds wins. run_market itself, up to the build.
    import tempfile
    from types import SimpleNamespace
    held = {name: globals()[name] for name in ("DataLoader", "MarketHistory", "build_market_models")}
    asked = []

    class Built(Exception):
        pass

    def stop(dataPath, params):
        asked.append(held["build_market_models"](dataPath, params)["Regime HMM Model"])
        raise Built()
    quiet = lambda *_args, **_kw: None
    try:
        globals()["DataLoader"] = lambda: SimpleNamespace(setDataPath=quiet, setGameRange=quiet, setDrawSize=quiet, dates=[],
                                                          load_numbers=lambda **_kw: ([[0] * 5] * 300, None, None))
        globals()["MarketHistory"] = lambda _path: SimpleNamespace(visible=lambda _skip: ([], None))
        globals()["build_market_models"] = stop
        with tempfile.TemporaryDirectory() as root:
            for stored in (None, {"regimeHmmWindow": 0, "regimeHmmFeatures": "returns,vol"}):
                if stored is not None:
                    with open(os.path.join(root, "bestParams_cryptomonth.json"), "w") as handle:
                        json.dump(stored, handle)
                try:
                    run_market("cryptomonth", {"min": 0, "max": 9, "draw_size": 5, "skip_last_columns": 0}, root, 250, True, None)
                except Built:
                    pass
    finally:
        globals().update(held)
    assert [(row.window, tuple(row.features)) for row in asked] == [(1500, ("returns",)), (0, ("returns", "vol"))], [(row.window, row.features) for row in asked]

    # --- 2026-12-22: a row that puts zero on a bin is no probability forecast.
    # 180 days of two slots drawn uniformly from the ten bins, the last 120
    # scored. "Truncated Model" names four bins per slot at 0.25 and gives
    # the other six exactly 0 (the Markov row with pair scoring); its ticket
    # is the day's bin on 6 slots in 10. With the floor its log-score is
    # about -3.5, far under uniform - "worse than saying nothing" until this
    # date - while its exact rate is 60% against the frequencies' 10%. It is
    # marked, loses its log-score reading and is credited on the hit rate.
    # "Blind Model" names four bins the same way and knows nothing: marked,
    # no difference. "Sparse Model" gives the same tickets as the truncated
    # row as counts with a missing key (the Monte Carlo row): marked too.
    gen8 = np.random.default_rng(8)
    n8, first8 = 180, 60
    game8 = gen8.integers(0, k, size=(n8, 2))
    returns8 = gen8.normal(0, 0.02, size=(n8, 2))
    dates8 = [(datetime(2026, 1, 1) + timedelta(days=d)).strftime("%Y-%m-%d") for d in range(n8)]
    index8 = {d: i for i, d in enumerate(dates8)}

    def four_bins(ticket_bin):
        others = [int(b) for b in gen8.permutation([b for b in range(k) if b != ticket_bin])[:3]]
        return {b: (0.25 if b == ticket_bin or b in others else 0.0) for b in range(k)}

    results8 = []
    for i in range(first8, n8):
        actual = [int(v) for v in game8[i]]
        known = [a if gen8.random() < 0.6 else int((a + 1 + gen8.integers(0, k - 1)) % k) for a in actual]
        blind = [int(gen8.integers(0, k)) for _ in actual]
        frequency_ticket = [int(np.bincount(game8[:i, pos], minlength=k).argmax()) for pos in range(2)]
        results8.append({"index": i, "actual_ordered": actual,
                         GARCH_NAME + "_position_scores": [uniform_slot, uniform_slot], GARCH_NAME + "_prediction": [5, 5],
                         "Truncated Model_position_scores": [four_bins(b) for b in known], "Truncated Model_prediction": known,
                         "Blind Model_position_scores": [four_bins(b) for b in blind], "Blind Model_prediction": blind,
                         "Sparse Model_position_scores": [{b: 400 for b in range(k) if b != (t + 5) % k} for t in known], "Sparse Model_prediction": known,
                         "random_prediction": blind, "global_frequency_prediction": frequency_ticket, "column_frequency_prediction": frequency_ticket})
    names8 = [GARCH_NAME, "Truncated Model", "Blind Model", "Sparse Model"]
    per_row8 = score_rows(results8, dates8, returns8, index8, names8, game_numbers=game8)
    listed8 = summarise(per_row8, GARCH_NAME)
    rows8 = {r["name"]: r for r in listed8}
    cut = rows8["Truncated Model"]
    assert per_row8["Truncated Model"]["zero_bins"] == 6 * 2 * (n8 - first8) and cut["scored_bins"] == k * 2 * (n8 - first8)
    assert cut["probability_forecast"] is False and cut["zero_bins"] == per_row8["Truncated Model"]["zero_bins"] and cut["floored"] > 0
    assert cut["log_score_at_floor"] < math.log(1.0 / k) - 0.5, "the floor still gives it a mean under uniform: that number is kept, not read"
    assert all(cut[key] is None for key in ("log_score", "log_score_se", "vs_uniform", "vs_reference", "vs_frequency", "vs_baselines")), cut
    assert cut["exact_rate"] > 0.5 and cut["vs_frequency_exact"]["verdict"] == "better" and cut["vs_frequency_exact"]["lo"] > 0.3, cut["vs_frequency_exact"]
    assert cut["vs_frequency_exact"]["days"] == n8 - first8
    paired8 = np.mean([per_row8["Truncated Model"]["exact_days"][d] - per_row8["column_frequency"]["exact_days"][d] for d in dates8[first8:]])
    assert close(cut["vs_frequency_exact"]["mean"], float(paired8)), "the paired daily difference in exact rate"
    blind8 = rows8["Blind Model"]
    assert blind8["probability_forecast"] is False and blind8["vs_uniform"] is None and blind8["vs_frequency_exact"]["verdict"] == "no difference", blind8
    sparse8 = rows8["Sparse Model"]
    assert sparse8["probability_forecast"] is False and sparse8["zero_bins"] == 2 * (n8 - first8) and sparse8["log_score"] is None, "a missing bin is a zero"
    assert sparse8["vs_frequency_exact"]["verdict"] == "better"
    assert rows8[GARCH_NAME]["probability_forecast"] is True and rows8[GARCH_NAME]["zero_bins"] == 0 and rows8[GARCH_NAME]["vs_frequency_exact"] is None
    assert all(rows8[b]["probability_forecast"] is True and rows8[b]["log_score"] is not None for b in BASELINE_ROWS), "add-one: a baseline has no zero"
    assert {r["name"] for r in listed8[-3:]} == {"Truncated Model", "Sparse Model", "Blind Model"}, "rows without a log-score sort last"
    counted8 = comparisons(listed8)
    assert counted8["vs_frequency_exact"] == {"rows": 3, "better": 2, "chance_better": round(3 * SIDE_ALPHA, 2)}, counted8
    assert counted8["vs_uniform"]["rows"] == 1 and counted8["vs_baselines"]["rows"] == 1, "marked rows are held against no log-score column"
    # the rows that are forecasts keep their intervals whatever is marked beside them
    plain8 = {r["name"]: r for r in summarise({name: {**entry, "zero_bins": 0} for name, entry in per_row8.items()}, GARCH_NAME)}
    assert plain8["Truncated Model"]["vs_uniform"]["verdict"] == "worse" and plain8["Truncated Model"]["vs_baselines"] == "worse", "the reading until 2026-12-22"
    assert close(plain8["Truncated Model"]["log_score"], cut["log_score_at_floor"])
    for name in (GARCH_NAME,) + BASELINE_ROWS:
        assert all(plain8[name][key] == rows8[name][key] for key in ("vs_uniform", "vs_reference", "vs_frequency", "vs_baselines")), name
    # a marked reference: nobody is held against it
    no_reference = {r["name"]: r for r in summarise(per_row8, "Truncated Model")}
    assert all(r["vs_reference"] is None for r in no_reference.values())
    # a row from a report written before the mark (no probability_forecast, no zero_bins) still counts as it did
    stored = [{key: value for key, value in r.items() if key not in ("probability_forecast", "zero_bins", "scored_bins", "floored", "log_score_at_floor", "vs_frequency_exact")}
              for r in plain8.values()]
    assert comparisons(stored)["vs_uniform"]["rows"] == 4 and comparisons(stored)["vs_frequency_exact"]["rows"] == 0
    assert frequency_below_uniform(stored) == frequency_below_uniform(listed8), "the flag reads the frequency row, marked rows or not"
    # per_row tables built before the counters existed summarise as forecasts
    legacy = {name: {key: value for key, value in entry.items() if key not in ("exact_days", "zero_bins", "floored")} for name, entry in per_row8.items()}
    assert all(r["probability_forecast"] is True for r in summarise(legacy, GARCH_NAME))

    monday = datetime(2026, 1, 5)
    day = lambda s: (monday + timedelta(days=s)).strftime("%Y-%m-%d")
    weekdays = [day(s) for s in range(400) if (monday + timedelta(days=s)).weekday() < 5][:250]
    assert block_length([day(s) for s in range(250)]) == BLOCK_DAILY and block_length(weekdays) == BLOCK_DAILY, "daily games, weekends or not"
    assert block_length([day(7 * s) for s in range(120)]) == BLOCK_WEEKLY and block_length([day(30 * s) for s in range(60)]) == BLOCK_MONTHLY
    assert block_length([day(s) for s in range(40)]) == 6 and block_length([day(0)]) == 1 and block_length([day(s) for s in range(10)]) == 3, "capped at sqrt(n)"
    # --- 2026-12-28: the interval is Student's t on the means of the day runs (block_interval). By hand on 12 days in
    # runs of 4; a remainder goes into the runs, no day is dropped; a constant series stays a point.
    series = np.random.default_rng(5).normal(size=60)
    runs = series[:12].reshape(3, 4).mean(axis=1)
    by_hand = 4.302652729749464 * runs.std(ddof=1) / math.sqrt(3)
    iv = block_interval(series[:12], 4)
    assert close(iv["mean"], float(series[:12].mean())) and abs(iv["mean"] - iv["lo"] - by_hand) < 1e-8 and abs(iv["hi"] - iv["mean"] - by_hand) < 1e-8, (iv, by_hand)
    assert close(block_interval(series[:14], 4)["mean"], float(series[:14].mean())), "every day counts in the mean"
    daily = block_interval(series)
    assert close(daily["hi"] - daily["mean"], float(student_t.ppf(0.975, 59)) * series.std(ddof=1) / math.sqrt(60)), "block 1 = the paired t on days"
    flat = block_interval(np.full(30, 0.2), 5)
    assert close(flat["lo"], 0.2) and close(flat["hi"], 0.2)
    assert block_interval([], 5) is None and block_interval([0.4, 0.5], 1)["lo"] is None and verdict(block_interval([0.4, 0.5], 1)) == "no difference"
    # A worthless row reads "better" as often as SIDE_ALPHA says, and the interval covers on serially dependent days:
    # an AR(1) series of mean 0 at the report's lengths. Days taken singly ignore the dependence (at phi 0.3 the variance
    # of the mean is 1.86 times what independent days give) and ring twice as often as stated, and the block bootstrap
    # until this date rang in 3.0-4.6% a side.
    gen = np.random.default_rng(2026)
    reps = 4000

    def worthless(length, phi):
        noise = gen.normal(size=(reps, length + 50))
        x = noise.copy()
        for t in range(1, length + 50):
            x[:, t] = phi * x[:, t - 1] + noise[:, t]
        return x[:, 50:]

    def side_rate(table, block):
        ivs = [block_interval(row, block) for row in table]
        return sum((iv["lo"] > 0) + (iv["hi"] < 0) for iv in ivs) / (2 * len(ivs))

    rates = {}
    for length, block, phi in ((250, BLOCK_DAILY, 0.0), (250, BLOCK_DAILY, 0.15), (120, BLOCK_WEEKLY, 0.0)):
        rates[(length, block, phi)] = side_rate(worthless(length, phi), block)
        # one standard error is 0.17 points on 8,000 sides
        assert 0.020 <= rates[(length, block, phi)] <= 0.031, rates
    singly = side_rate(worthless(250, 0.3), 1)
    assert singly > 0.05, singly

    print(f"MarketRows self-check OK: baselines scored from the days before each day (add-one), "
          f"column frequency {rows[FREQUENCY_REFERENCE]['log_score']:+.3f} vs uniform {math.log(1.0 / k):+.3f}, "
          f"vs_frequency credits only the row that beats it; vs_baselines needs uniform too (frequencies below uniform flagged); "
          f"a row with zero on a bin is no probability forecast (log-score at the floor {cut['log_score_at_floor']:+.2f} left out, "
          f"exact rate {cut['exact_rate']:.0%} vs the frequencies {cut['vs_frequency_exact']['mean']:+.2f} "
          f"[{cut['vs_frequency_exact']['lo']:+.2f}, {cut['vs_frequency_exact']['hi']:+.2f}] {cut['vs_frequency_exact']['verdict']}); "
          f"a worthless row reads better in {min(rates.values()):.1%} to {max(rates.values()):.1%} of reports (stated {SIDE_ALPHA:.1%}), "
          f"{singly:.1%} with days taken singly")


def main():
    parser = argparse.ArgumentParser(prog="Market rows",
                                     description="Score the market rows under a proper scoring rule against GARCH (README roadmap item 4, M3)")
    parser.add_argument("-g", "--games", default="crypto,shares", help="Comma-separated market games (default both)")
    parser.add_argument("-d", "--days", type=int, default=DEFAULT_DAYS, help=f"Newest game days to backtest (default {DEFAULT_DAYS})")
    parser.add_argument("--market-only", action="store_true", help="Only the four market rows (fast); default adds the positional base rows")
    parser.add_argument("--root", default=os.getcwd(), help="Checkout whose data/ is read and written (default: the working directory)")
    args = parser.parse_args()

    games = [g.strip() for g in args.games.split(",") if g.strip()]
    unknown = [g for g in games if g not in GAME_CONFIG or not helpers.is_market_game(g)]
    if unknown:
        print(f"Not a market game: {', '.join(unknown)} (markets: {', '.join(sorted(Helpers.MARKET_GAMES))})")
        return 1
    if is_running():
        print("Another instance is already running. Exiting.")
        return 1
    if not create_lock():
        print("Failed to create lock file. Exiting.")
        return 1
    install_sigterm_handler()
    started = time.time()
    try:
        try:
            lockbox = load_lockbox(args.root)
        except ValueError as e:
            print(f"LOCKBOX ERROR: {e}")
            return 1
        if lockbox:
            print(f"Under the {describe_lockbox(lockbox)}: its days are withheld from every score")
        failures = 0
        for game in games:
            try:
                if run_market(game, GAME_CONFIG[game], args.root, args.days, args.market_only, lockbox) is None:
                    failures += 1
            except Exception as e:
                failures += 1
                print(f"{game}: report failed - {e}")
    finally:
        remove_lock()
    print(f"\nDone in {time.time() - started:.0f}s")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
