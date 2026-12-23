#!/usr/bin/env python3
"""
Q0 null controls (README roadmap item 6): how good does the BEST row look on
data that is known to carry no signal?

Every ranking on the History page is a maximum over rows, and the maximum of
N noisy estimates sits above their mean even when every single row is
worthless. Roughly twenty-five rows are tracked today, so "the best model
averaged 1.1 hits a draw" is unreadable until the same pipeline has been run
against data where the true answer is known to be "nothing". That number is
what this script produces, and it is the precondition for reading any
quantum-versus-classical comparison (Q2) or any foundation-model row.

TWO CONTROLS, both through the production evaluation path (src/ModelFactory.py
builds the same models, src/Backtester.py scores them the same way, with the
same random/global-frequency/column-frequency baselines):

  synthetic  draws generated under the game's own rules, uniformly at random.
             No structure of any kind exists to be found: not a trend, not a
             bias, not a repeat. Anything a row scores above the random
             baseline here is the selection effect and nothing else.

  shuffled   the real draws, reordered. Every marginal is preserved exactly -
             number frequencies, co-occurrence, how "hot" each number looks -
             and only the time order is destroyed. A row that beats this
             control is using time, which is the one thing a fair draw cannot
             offer. A row that does not is reading frequencies that a fair
             process reproduces anyway. A market game's shuffled control
             reorders whole days of returns and, since 26 Oct 2026, re-cuts
             their bins by the causal rule (src/ControlHistories.py): the
             returns' marginal is preserved, the bin frequencies move a little.

WHAT THIS VERSION DOES NOT DO. The full control the roadmap describes also
re-runs the hyperopt on the control history, which measures the selection
effect of TUNING on top of the selection effect over rows. That costs hours
per game per seed, so this runs the models on their untuned defaults - which
is the honest choice for a control, since parameters tuned on the real
history mean nothing on a synthetic one. The gap this measures is therefore a
LOWER bound on the real one. Same reason the foundation rows are off by
default (--foundation turns them on): they cost a precompute per seed.

REFIT CADENCE (7 Dec 2026). A boosting row is fitted once per block of 7
consecutive days (--refit-every, the tuner's cadence: BoostingBase.setRefitEvery,
block-aligned, never leaky), not once per day as the morning run does. A day's
ticket then comes from a fit up to 6 draws older, which on a history with
nothing in it changes no expectation. Fitting per day made keno's XGBoost row
(70 classifiers a fit) about 96% of the run: 4.3 hours per history on the
worker, 26 hours for the six. Records carry "refit_every"; a record without it
was fitted every day.

  python3 NullControls.py -g lotto -m both -n 3 -d 120
"""

import argparse
import json
import os
import shutil
import statistics
import sys
import time
from datetime import datetime

import numpy as np
from dateutil.parser import parse as parse_date

from src.Backtester import Backtester
from src.BoostingBase import BoostingPredictorBase
from src.DataLoader import DataLoader
from src.Helpers import Helpers
from src.ControlHistories import build_control_dataset, CONTROL_ROOT, control_seed, repetitions_for
from src.ModelFactory import build_models, prepare_foundation_scores
from HyperoptStatistics import GAME_CONFIG, is_running, create_lock, remove_lock

helpers = Helpers()

RESULT_DIR = os.path.join(CONTROL_ROOT, "results")
BASELINE_ROWS = ("random", "global_frequency", "column_frequency")
REFIT_EVERY = 7  # days per boosting fit, the tuner's cadence (HyperoptBoost.REFIT_EVERY); 1 = a fit for every day


def leaderboard_row(name):
    """
    Whether a scored row is one the History page ranks: not a baseline, and
    not a special-number row ("<row>_special": the bonus, the stars, the
    dream number - scored on another column and another scale). The report
    and the per-seed winner use the same test (14 Oct 2026).
    """
    return name not in BASELINE_ROWS and not name.endswith("_special")


def set_refit_cadence(models, refit_every):
    """
    Gives every boosting row the refit cadence and returns their names. The
    other rows have no fit to share: a frequency or transition count per day.
    """
    refit_every = max(1, int(refit_every))
    names = []
    for name, model in models.items():
        if isinstance(model, BoostingPredictorBase):
            model.setRefitEvery(refit_every)
            names.append(name)
    return names


# --- scoring it exactly like production --------------------------------------
def evaluate(game, dataPath, days, foundation=False, refit_every=REFIT_EVERY):
    cfg = GAME_CONFIG[game]
    positional = helpers.is_positional_game(game)

    loader = DataLoader()
    loader.setDataPath(dataPath)
    loader.setGameRange(cfg["min"], cfg["max"])
    loader.setDrawSize(cfg["draw_size"])
    numbers, _, _ = loader.load_numbers(skipLastColumns=cfg["skip_last_columns"])
    total_rows = len(numbers)
    start_index = max(0, total_rows - days)

    # Untuned defaults on purpose - see the header. The foundation rows are
    # off unless asked for, and then they need the same pre-fork precompute
    # every other collector does.
    bestParams = {"useChronosFeature": bool(foundation), "useTimesFmFeature": False}
    models = build_models(dataPath, bestParams, is_positional=positional, game=game)
    if foundation:
        prepare_foundation_scores(models, start_index, total_rows,
                                  skipLastColumns=cfg["skip_last_columns"],
                                  specialColumnCount=cfg["special_column_count"],
                                  label=f"{game} control: ")

    # One fit per block of refit_every days for the boosting rows (see the
    # header, 7 Dec 2026). The days of a block share that fit, so they run on
    # one worker: the Backtester's chunksize, cut on the same slices.
    refit_every = max(1, int(refit_every))
    boosting = set_refit_cadence(models, refit_every)

    backtester = Backtester(loader)
    for name, model in models.items():
        backtester.add_model(name, model)

    results = backtester.backtest(
        chunksize=refit_every if boosting else 1,
        start_index=start_index,
        end_index=total_rows,
        skipLastColumns=cfg["skip_last_columns"],
        special_column_count=cfg["special_column_count"],
        include_baselines=True,
        collect_scores=False,
        verbose=False,
        game=game if (positional or game == "keno") else None,
    )
    summary = backtester.summarize(results)
    # Backtester.summarize: models[name]["main"]["hits"] is the mean hits of
    # the row's main ticket, which is the number the History page ranks on.
    scores = {}
    for name, entry in (summary.get("models") or {}).items():
        value = (entry.get("main") or {}).get("hits", entry.get("hits_avg"))
        if value is not None:
            scores[name] = float(value)
    # Pick3 (22 Dec 2026): digits in place, as the report's avg_hits and the
    # row test read it since that day (Helpers.generate_model_performance_report,
    # src/RowChance.py) and as the tuners always did. The Backtester's "_hits"
    # is the distinct digits shared, whichever their place (a box counts three)
    # - the currency of both until then - so the rows' tickets are counted
    # again here, slot by slot. A series break for pick3's band: a record
    # written before carries metric "hits per draw", this one PICK3_METRIC, and
    # the page reads only the new one (controls.js). Joker+ is runs on both sides.
    if "pick3" in game:
        in_place = pick3_slot_scores(results)
        scores = {name: in_place[name] for name in scores if name in in_place}
    return scores, len(results)


# what a pick3 record's numbers are since 22 Dec 2026 (the page's band label; controls.js holds the same text)
PICK3_METRIC = "digits in place per draw"


def pick3_slot_scores(results):
    """{row: mean digits in place} over a pick3 backtest's rows: each "<row>_prediction" against the draw in drawn
    order ("actual_ordered"), a digit counting only in its own position. A row without a ticket that day is left out
    of its mean, as the Backtester's own average leaves it."""
    totals, counts = {}, {}
    for row in results or []:
        actual = row.get("actual_ordered")
        if not actual:
            continue
        for key, ticket in row.items():
            if not key.endswith("_prediction") or not isinstance(ticket, (list, tuple)) or not ticket:
                continue
            name = key[:-len("_prediction")]
            totals[name] = totals.get(name, 0) + sum(1 for p, a in zip(ticket, actual) if int(p) == int(a))
            counts[name] = counts.get(name, 0) + 1
    return {name: totals[name] / counts[name] for name in totals}


# --- the number this exists for ----------------------------------------------
def selection_report(per_seed):
    """
    per_seed: [{row name: hits_avg}, ...], one dict per repetition.

    The headline is the gap between the best row and the average row on data
    with nothing in it. That gap is what a leaderboard buys you for free.
    """
    # The special-number rows ("<row>_special": the bonus, stars, dream number - scored on another column and
    # another scale) are not leaderboard rows: the History page ranks main tickets. Until 14 Oct 2026 they were
    # counted (16 rows instead of 8 on euromillions, eurodreams and vikinglotto, 10 instead of 5 on Joker+), which
    # halved the row mean and inflated the selection gain; per_row_mean still lists them.
    special_rows = sorted({name for seed in per_seed for name in seed if name.endswith("_special")})
    model_rows = sorted({name for seed in per_seed for name in seed if leaderboard_row(name)})
    winners, means, spreads = [], [], []
    for seed in per_seed:
        values = [seed[name] for name in model_rows if name in seed]
        if not values:
            continue
        winners.append(max(values))
        means.append(sum(values) / len(values))
        spreads.append(max(values) - min(values))
    baseline = [seed["random"] for seed in per_seed if "random" in seed]
    report = {
        "rows_compared": len(model_rows),
        "special_rows_excluded": len(special_rows),
        "row_mean": round(statistics.fmean(means), 4) if means else None,
        "best_row_mean": round(statistics.fmean(winners), 4) if winners else None,
        "selection_gain": round(statistics.fmean(winners) - statistics.fmean(means), 4) if winners else None,
        "best_to_worst_spread": round(statistics.fmean(spreads), 4) if spreads else None,
        "random_baseline": round(statistics.fmean(baseline), 4) if baseline else None,
        "per_row_mean": {name: round(statistics.fmean([s[name] for s in per_seed if name in s]), 4)
                         for name in model_rows + special_rows + [b for b in BASELINE_ROWS if any(b in s for s in per_seed)]},
    }
    if winners and len(winners) > 1:
        report["best_row_sd_across_seeds"] = round(statistics.stdev(winners), 4)
    return report


def prune_control_folders(game, mode, seeds, root=None):
    """
    Removes this game's <mode>-seed<N> control folders of other seeds: with the
    weekly seeds of the Sunday plan (13 Oct 2026) every week writes new
    folders, a few MB a week that nothing reads again. Returns what was removed.
    """
    folder = os.path.join(root or CONTROL_ROOT, game)
    keep = {f"{mode}-seed{seed}" for seed in seeds}
    removed = []
    if os.path.isdir(folder):
        for name in sorted(os.listdir(folder)):
            if name.startswith(f"{mode}-seed") and name not in keep and os.path.isdir(os.path.join(folder, name)):
                shutil.rmtree(os.path.join(folder, name), ignore_errors=True)
                removed.append(name)
    return removed


def run(game, mode, seeds, days, foundation, recent=None, refit_every=REFIT_EVERY):
    removed = prune_control_folders(game, mode, seeds)
    if removed:
        print(f"  {game} {mode}: removed {len(removed)} control folder(s) of earlier seeds")
    per_seed, winners = [], []
    for seed in seeds:
        started = time.time()
        directory, rows_written = build_control_dataset(game, mode, seed, recent=recent)
        scores, scored_days = evaluate(game, directory, days, foundation, refit_every)
        per_seed.append(scores)
        best = max(((v, k) for k, v in scores.items() if leaderboard_row(k)), default=(0, "-"))
        winners.append(best[1])
        print(f"  {game} {mode} seed {seed}: {scored_days} days, {sum(1 for k in scores if leaderboard_row(k))} rows, "
              f"best {best[1]} at {best[0]:.3f} hits/draw, random baseline "
              f"{scores.get('random', float('nan')):.3f} ({time.time() - started:.0f}s)")

    report = selection_report(per_seed)
    report.update({"game": game, "mode": mode, "seeds": list(seeds), "days": days, "recent": recent or 0,
                   "foundation_rows": bool(foundation),
                   # days per boosting fit (7 Dec 2026); a record without it was fitted every day
                   "refit_every": max(1, int(refit_every)),
                   # what the numbers are, for the History page's band label:
                   # the same count the page's "Avg hits" column uses (pick3:
                   # digits in place since 22 Dec 2026, a series break)
                   "metric": PICK3_METRIC if "pick3" in game else "hits per draw",
                   "winner_per_seed": winners, "generated_at": datetime.now().isoformat(timespec="seconds")})
    os.makedirs(RESULT_DIR, exist_ok=True)
    with open(os.path.join(RESULT_DIR, f"{game}-{mode}.json"), "w") as handle:
        json.dump({"report": report, "per_seed": per_seed}, handle, indent=2)
    return report


def _self_check():
    """selection_report on a hand-made per_seed: python3 -c 'import NullControls; NullControls._self_check()' (npm test)."""
    per_seed = [{"A Model": 1.0, "A Model_special": 0.2, "B Model": 0.8, "B Model_special": 0.1,
                 "random": 0.7, "global_frequency": 0.72, "column_frequency": 0.71},
                {"A Model": 0.9, "A Model_special": 1.5, "B Model": 1.1, "B Model_special": 0.3,
                 "random": 0.75, "global_frequency": 0.7, "column_frequency": 0.7}]
    report = selection_report(per_seed)
    assert report["rows_compared"] == 2 and report["special_rows_excluded"] == 2, report
    assert abs(report["row_mean"] - 0.95) < 1e-9 and abs(report["best_row_mean"] - 1.05) < 1e-9, report
    assert abs(report["selection_gain"] - 0.1) < 1e-9 and abs(report["best_to_worst_spread"] - 0.2) < 1e-9, report
    assert abs(report["random_baseline"] - 0.725) < 1e-9
    # a special row that outscores every main row (1.5) is neither the best row nor in the spread
    assert set(report["per_row_mean"]) == {"A Model", "B Model", "A Model_special", "B Model_special",
                                           "random", "global_frequency", "column_frequency"}, sorted(report["per_row_mean"])
    assert leaderboard_row("A Model") and not leaderboard_row("A Model_special") and not leaderboard_row("random")
    # the refit cadence reaches the boosting rows only, and an untouched model keeps a fit per day
    class _Boost(BoostingPredictorBase):
        def __init__(self):
            self.refit_every = 1
    class _Plain:
        pass
    models = {"XGBoost Model": _Boost(), "Markov Model": _Plain()}
    assert set_refit_cadence(models, REFIT_EVERY) == ["XGBoost Model"] and models["XGBoost Model"].refit_every == 7
    assert not hasattr(models["Markov Model"], "refit_every")
    assert set_refit_cadence(models, 0) == ["XGBoost Model"] and models["XGBoost Model"].refit_every == 1
    # pick3 is scored on digits in place (22 Dec 2026): a ticket holding the drawn digits in another order scores 0,
    # where the Backtester's set count gave it 3; a day without a ticket is left out of the row's mean
    rows = [{"actual_ordered": [1, 2, 3], "A Model_prediction": [3, 1, 2], "A Model_hits": 3, "random_prediction": [1, 2, 9], "random_hits": 2},
            {"actual_ordered": [4, 4, 5], "A Model_prediction": [4, 5, 5], "A Model_hits": 2, "random_prediction": [], "B Model_error": "x"}]
    assert pick3_slot_scores(rows) == {"A Model": 1.0, "random": 2.0}, pick3_slot_scores(rows)
    assert pick3_slot_scores([]) == {} and PICK3_METRIC == "digits in place per draw"
    print("NullControls self-check OK: the selection report ranks the main rows only, the special rows stay listed; pick3 counts digits in place")


def main():
    parser = argparse.ArgumentParser(
        prog="Null controls",
        description="How good the best tracked row looks on data known to carry no signal (README roadmap item 6, Q0)")
    parser.add_argument("-g", "--games", default="lotto",
                        help='Comma-separated games, e.g. "lotto,pick3" (default lotto)')
    parser.add_argument("-m", "--mode", default="both", choices=["synthetic", "shuffled", "both"])
    parser.add_argument("-n", "--repetitions", type=int, default=3, help="How many control histories per game/mode")
    parser.add_argument("-d", "--days", type=int, default=120, help="Days to backtest in each control history")
    parser.add_argument("--seed", default="1",
                        help='First seed; repetitions count up from it. "weekly" = a fresh block of seeds every ISO week '
                             '(the Sunday plan, since 13 Oct 2026); a number reproduces a run')
    parser.add_argument("--market-repetitions", type=int, default=0,
                        help="Control histories per game/mode for the market games (crypto, shares and their week games); 0 = -n")
    parser.add_argument("--recent", type=int, default=0,
                        help="Build the control from the newest N draws only, where the game's rules have "
                             "not changed (0 = the whole history). Matters most for the shuffled control: "
                             "permuting thirty years and then scoring its tail mixes every rule era.")
    parser.add_argument("--refit-every", type=int, default=REFIT_EVERY,
                        help=f"Days that share one boosting fit (default {REFIT_EVERY}, block-aligned, never leaky); "
                             "1 = a fit for every day, as the records before 7 Dec 2026")
    parser.add_argument("--foundation", action="store_true",
                        help="Include the Chronos row (costs a forecast pass per control history)")
    args = parser.parse_args()

    games = [g.strip() for g in args.games.split(",") if g.strip()]
    unknown = [g for g in games if g not in GAME_CONFIG]
    if unknown:
        print(f"Unknown games: {', '.join(unknown)} (known: {', '.join(GAME_CONFIG)})")
        return 1
    modes = ["synthetic", "shuffled"] if args.mode == "both" else [args.mode]
    first_seed = control_seed(args.seed)

    reports = []
    for game in games:
        seeds = list(range(first_seed, first_seed + repetitions_for(game, args.repetitions, args.market_repetitions)))
        for mode in modes:
            print(f"\n{game} / {mode}: {len(seeds)} control histories, {args.days} days each, "
                  f"a boosting fit per {max(1, args.refit_every)} day(s)")
            reports.append(run(game, mode, seeds, args.days, args.foundation, args.recent, args.refit_every))

    print("\n" + "=" * 108)
    print(f"{'game':<14}{'control':<11}{'rows':>5}{'avg row':>10}{'best row':>10}{'selection':>11}"
          f"{'spread':>9}{'random':>9}   winners")
    for report in reports:
        if report.get("best_row_mean") is None:
            print(f"{report['game']:<14}{report['mode']:<11}{'-':>5}   no row produced a score - see the log above")
            continue
        number = lambda key: f"{report[key]:>10.3f}" if report.get(key) is not None else f"{'-':>10}"
        print(f"{report['game']:<14}{report['mode']:<11}{report['rows_compared']:>5}"
              f"{number('row_mean')}{number('best_row_mean')}{report['selection_gain']:>11.3f}"
              f"{report['best_to_worst_spread']:>9.3f}{report['random_baseline']:>9.3f}   "
              f"{', '.join(sorted(set(report['winner_per_seed'])))}")
    print("=" * 108)
    print("selection = what the BEST row scores above the AVERAGE row on data with nothing in it.")
    print(f"Records written to {os.path.relpath(RESULT_DIR)}/<game>-<control>.json")
    return 0


if __name__ == "__main__":
    # The same process.lock every other entry point takes (imported from
    # HyperoptStatistics so the rule lives in one place): the scheduler and a
    # hand-run runPredictor.sh both decide from it whether the box is busy, and
    # a control run is a full backtest per history. A live lock means exit, as
    # for the tuners - the scheduler queues the job behind the holder.
    if is_running():
        print("Another instance is already running. Exiting.")
        sys.exit(1)
    if not create_lock():
        print("Failed to create lock file. Exiting.")
        sys.exit(1)
    try:
        sys.exit(main())
    finally:
        remove_lock()
