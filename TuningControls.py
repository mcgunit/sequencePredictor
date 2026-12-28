#!/usr/bin/env python3
"""
Q0, second benchmark (README roadmap item 6): the selection effect of TUNING,
measured on data with nothing in it.

NullControls.py measures what the best of the tracked rows scores on a
history that carries no signal - the selection effect over rows. This script
measures the layer on top of it: what the hyperopt itself gains on such a
history. The statistical tuner's own objectives (HyperoptStatistics.STRATEGIES,
the same robust score of src/TuningScore.py, the same served Keno subset
sizes) are run for -t trials on a control history, and the best trial's value
is compared with the untuned defaults scored on the same history - exactly
the comparison the champion/challenger gate makes on the real history every
week (src/TuningGate.py, bestParams_<game>.json["tuningGate"]).

The number this exists for: on a fair synthetic history the tuned best CANNOT
be better than the defaults for any real reason, so whatever it gains there is
the selection effect of picking the best of -t trials on a window. The gate's
real-history gain (challenger minus default, read from the game's bestParams
file) is put next to it: a tuning gain that does not exceed the control band
is the effect of choosing, not of finding. The band is the one-sided 97.7%
bound for one further gain on nothing, from the control histories' own gains:
their mean + k standard deviations, k from their count
(RandomnessDiscrimination.band_factor: 5.23 at 3 histories, 2.43 at 10, 2.19
at 20). Until 22 Dec 2026 it was mean + 2 sd whatever the count - the rule Q2
dropped on 27 Oct 2026: from 3 histories a further fair gain exceeds it one
time in nine - and a single history, which has no spread at all, still gave
a verdict (the band was that one gain). Under 2 histories there is no band
and no verdict now.

Like with like, or not at all: the maximum of n trials grows with n, so the
band is only comparable when the control studies ran the same number of
trials on the same window as the gate record was made with. Without -t and -d
each row therefore runs what the tuner runs by itself since the default search
of 22 Dec 2026 (decision 2026-12-23): the points of its fixed design
(HyperoptStatistics.row_trials, fixed_design) on its game's scored draws
(scored_days) - one 15 x 90 for every row until then. A record made with
other values gets no verdict, and says why. The lockbox days are withheld here as
in the tuner (HyperoptStatistics.LOCKBOX, 26 Oct 2026 - the control keeps the
real dates, so they are the same days), and a gate record that withheld
another number of them - one made before that date withheld none - gets no
verdict either. A record from before 22 Dec 2026 was chosen by a warm study,
whose sampler was guided by every completed trial of earlier weeks (the
record's study_trials): for such a record the band is a FLOOR on the selection
effect. Since then the tuner scores the same fixed points as the control.

A row whose design has one point (PoissonMonteCarlo, Laplace, Hybrid) chooses
nothing: its gain is that one configuration against the defaults.

Costs one study per strategy per control history, in-process (statistical
trials are seconds to a minute), so the defaults are modest: lotto, both
controls, ten histories each (DEFAULT_REPETITIONS, 22 Dec 2026; one until
then). Records go to data/controls/tuning/<game>-<mode>.json. Run by hand:
no schedule calls it.

  python3 TuningControls.py -g lotto -m both -n 10
"""

import argparse
import json
import math
import os
import statistics
import sys
import time
import warnings
from datetime import datetime

# HyperoptStatistics first: it pins the BLAS/OpenMP thread pools before numpy
# is imported (optuna imports numpy), and every forked Backtester worker
# inherits that pin.
import HyperoptStatistics as HS
import optuna

from RandomnessDiscrimination import band_factor, BAND_COVERAGE
from src.ControlHistories import build_control_dataset, CONTROL_ROOT
from src.HyperoptRunner import install_sigterm_handler
from src.Lockbox import load_or_warn as load_lockbox, describe_withheld as describe_lockbox_withheld
from src.TuningGate import make_defaults, reference_params
from src.TuningScore import describe

RESULT_DIR = os.path.join(CONTROL_ROOT, "tuning")
SKIPPED_STRATEGIES = ("KenoSubsetTuning",)   # tunes the ensemble subset on a precomputed table, not a row
# Control histories per game and mode when -n is not given (22 Dec 2026): ten, where k is 2.43. One, the default
# until then, gives no band at all, and three a band a further fair gain clears one time in nine.
DEFAULT_REPETITIONS = 10
# The fewest control gains that have a spread, hence a band and a verdict
MIN_SEEDS = 2


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def strategies_for(game, wanted):
    names = []
    positional = HS.helpers.is_positional_game(game)
    for name in wanted:
        strategy = HS.STRATEGIES.get(name)
        if strategy is None or name in SKIPPED_STRATEGIES:
            continue
        if positional and name in HS.DISABLED_FOR_POSITIONAL:
            continue
        games = strategy.get("games")
        if games and game not in games:
            continue
        names.append(name)
    return names


def plan_for(name, game, trials=None, days=None):
    """(trials, scored draws) of one row's control study: -t and -d where given, else the tuner's own tables."""
    return (int(trials) if trials is not None else HS.row_trials(name),
            int(days) if days is not None else HS.scored_days(name, game))


def tune_on_control(game, name, control_dir, cfg, days, trials, seed, served):
    """
    One in-memory Optuna study of the row's fixed design (`trials` points of
    it, as the tuner enqueues them) of the strategy's own
    objective on the control history, then the untuned defaults through the
    same objective (a FixedTrial, as the gate scores them). Returns the record
    for this seed, or None when no trial produced a finite value.
    """
    objective = HS.STRATEGIES[name]["objective"]

    def wrapped(trial):
        return objective(trial, game, control_dir, cfg, days, None)

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    points, _distributions = HS.fixed_design(name, game, trials)
    HS.enqueue_design(study, points, key=f"{game}_{name}")
    started = time.time()
    study.optimize(wrapped, n_trials=len(points), catch=(Exception,))
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE and _finite(t.value)]
    if not done:
        return None
    best = max(done, key=lambda t: t.value)

    default_params = reference_params(list(best.params), {}, make_defaults(HS.served_defaults(game), served))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # a default outside the search range is still the default
        try:
            default_value = wrapped(optuna.trial.FixedTrial(default_params))
        except Exception as exc:  # noqa: BLE001 - a pruned/failed default is "no default"
            print(f"    defaults could not be scored: {exc}")
            default_value = None
    if not _finite(default_value):
        default_value = None
    return {
        "seed": seed, "trials": len(done), "seconds": round(time.time() - started, 1),
        "best": float(best.value), "default": default_value,
        "gain": (float(best.value) - default_value) if default_value is not None else None,
        "best_params": best.params, "best_tuning": best.user_attrs.get("tuning"),
    }


def real_gain(served, display_name):
    """The gate's own real-history comparison for this row, when it has run."""
    record = (served.get("tuningGate") or {}).get(display_name) or {}
    challenger, default = record.get("challenger"), record.get("default")
    if _finite(challenger) and _finite(default):
        tuning = record.get("challenger_tuning") or {}
        return {"challenger": challenger, "default": default, "incumbent": record.get("incumbent"),
                "decision": record.get("decision"), "date": record.get("date"), "gain": challenger - default,
                "window_days": record.get("window_days") or tuning.get("days"),
                # None: a record from before 26 Oct 2026, when the tuner still scored the window's lockbox days
                "lockbox_days_withheld": record.get("lockbox_days_withheld"),
                "run_trials": record.get("run_trials"), "study_trials": record.get("study_trials")}
    return None


def comparable(real, days, trials, withheld=0):
    """
    Why the real gain may not be held against this band, or None when it may.
    `withheld`: the lockbox days the control studies did not score (the
    tuner's own LOCKBOX rule - the control histories keep the real dates, so
    the same days). The gate record must have withheld as many, or the two
    gains are bounds over different numbers of days (26 Oct 2026).
    """
    if not real:
        return "no gate record for this row"
    reasons = []
    if real.get("window_days") and int(real["window_days"]) != int(days):
        reasons.append(f"window {days} here vs {real['window_days']} in the gate record")
    real_withheld = real.get("lockbox_days_withheld")
    if int(real_withheld or 0) != int(withheld or 0):
        reasons.append(f"{int(withheld or 0)} lockbox day(s) withheld here vs {int(real_withheld or 0)} in the gate record"
                       + (" (made before the tuner withheld them, 26 Oct 2026)" if real_withheld is None else ""))
    if real.get("run_trials") and int(trials) < int(real["run_trials"]):
        reasons.append(f"{trials} trials here vs {real['run_trials']} in the gate run")
    return "; ".join(reasons) or None


def summarise(per_seed, real, days, trials, withheld=0):
    """
    The control band of one strategy and the real gain held against it. band = gain_mean + band_k x gain_sd, with
    band_k = RandomnessDiscrimination.band_factor(seeds): the one-sided BAND_COVERAGE bound for one further gain on
    nothing (22 Dec 2026; a fixed 2 until then). Under MIN_SEEDS control gains there is no spread: band, band_k and
    gain_sd are None, above_band is None and reason says why - one history never gives a verdict. A record written
    before that date has no band_k and may hold a band of one seed: read its band as mean + 2 sd of `seeds` gains.
    """
    gains = [r["gain"] for r in per_seed if r and r.get("gain") is not None]
    real_gain_value = real["gain"] if real else None
    real_rounded = round(real_gain_value, 4) if real_gain_value is not None else None
    if not gains:
        return {"gain_mean": None, "gain_sd": None, "band": None, "band_k": None, "seeds": 0, "real": real,
                "real_gain": None, "above_band": None, "reason": "no control gain"}
    mean = statistics.fmean(gains)
    if len(gains) < MIN_SEEDS:
        return {"gain_mean": round(mean, 4), "gain_sd": None, "band": None, "band_k": None, "seeds": len(gains),
                "real": real, "real_gain": real_rounded, "above_band": None,
                "reason": f"{len(gains)} control history: no spread, so no band (at least {MIN_SEEDS}; "
                          f"-n {DEFAULT_REPETITIONS} is the default)"}
    sd = statistics.stdev(gains)
    k = band_factor(len(gains))
    band = mean + k * sd
    reason = comparable(real, days, trials, withheld)
    return {"gain_mean": round(mean, 4), "gain_sd": round(sd, 4), "band": round(band, 4), "band_k": round(k, 3),
            "band_coverage": round(BAND_COVERAGE, 5), "seeds": len(gains),
            "real": real, "real_gain": real_rounded,
            "above_band": (real_gain_value > band) if real_gain_value is not None and reason is None else None,
            "reason": reason}


def summary_line(game, mode, display, s):
    """One strategy's line of the closing table; a summary without a band (one history) prints '-' for it."""
    sd = "" if s["gain_sd"] is None else f" +/- {s['gain_sd']:.4f}"
    gain = f"{s['gain_mean']:+.4f}{sd} (n={s['seeds']})"
    band = "-" if s["band"] is None else f"{s['band']:+.4f}"
    real = f"{s['real_gain']:+.4f}" if s["real_gain"] is not None else "no gate record"
    verdict = (f"no verdict: {s['reason']}" if s["above_band"] is None else
               "real gain ABOVE the control band" if s["above_band"] else "within what choosing alone gives")
    return f"{game:<13}{mode:<11}{display:<30}{gain:>24}{band:>9}{real:>11}   {verdict}"


def run(game, mode, seeds, days, trials, wanted, recent, path):
    cfg = HS.GAME_CONFIG[game]
    served_path = os.path.join(path, f"bestParams_{game}.json")
    served = {}
    if os.path.exists(served_path):
        with open(served_path, "r") as handle:
            served = json.load(handle)
    HS.SERVED_KENO_SUBSETS = HS.keno_subsets_served(served) if "keno" in game else None

    names = strategies_for(game, wanted)
    # days, trials: what the run was asked for (None: each row its own, kept with its summary)
    plans = {name: plan_for(name, game, trials, days) for name in names}
    record = {"game": game, "mode": mode, "days": days, "trials": trials, "seeds": list(seeds), "recent": recent or 0,
              "generated_at": datetime.now().isoformat(timespec="seconds"), "strategies": {}}
    per_strategy = {name: [] for name in names}
    withheld = {}   # window -> the lockbox days in it
    for seed in seeds:
        directory, rows = build_control_dataset(game, mode, seed, recent=recent)
        print(f"\n{game} / {mode} / seed {seed}: control history of {rows} draws at {os.path.relpath(directory)}")
        if HS.LOCKBOX:
            # the tuner's objective withholds the lockbox days of the window (HS.LOCKBOX), here as on the real
            # history - the control keeps the real dates, so the band is a bound over the gate's own days
            for window in sorted({window for _count, window in plans.values()}):
                withheld[window], scored = HS.lockbox_days(directory, cfg, window)
                print("  " + describe_lockbox_withheld(game, HS.LOCKBOX, withheld[window], scored))
        for name in names:
            count, window = plans[name]
            print(f"  {name}: {count} trials on {window} days")
            result = tune_on_control(game, name, directory, cfg, window, count, seed, served)
            if result is None:
                print("    no trial produced a finite value")
                continue
            per_strategy[name].append(result)
            gain = f"{result['gain']:+.4f}" if result["gain"] is not None else "n/a"
            default = "n/a" if result["default"] is None else f"{result['default']:+.4f}"
            print(f"    best {result['best']:+.4f} | default {default} | tuning gain {gain} "
                  f"({result['seconds']}s) | {describe(result['best_tuning'])}")
    record["lockbox_days_withheld"] = max(withheld.values(), default=0)

    for name in names:
        display = HS.STRATEGY_DISPLAY_NAMES.get(name, name)
        count, window = plans[name]
        summary = summarise(per_strategy[name], real_gain(served, display), window, count, withheld.get(window, 0))
        summary.update(trials=count, days=window, lockbox_days_withheld=withheld.get(window, 0), per_seed=per_strategy[name])
        record["strategies"][display] = summary

    os.makedirs(RESULT_DIR, exist_ok=True)
    with open(os.path.join(RESULT_DIR, f"{game}-{mode}.json"), "w") as handle:
        json.dump(record, handle, indent=2)
    return record


def build_parser():
    parser = argparse.ArgumentParser(
        prog="Tuning controls",
        description="What the hyperopt gains on a history with nothing in it - the selection effect of tuning (README roadmap item 6, Q0)")
    parser.add_argument("-g", "--games", default="lotto", help='Comma-separated games (default lotto)')
    parser.add_argument("-m", "--mode", default="both", choices=["synthetic", "shuffled", "both"])
    parser.add_argument("-n", "--repetitions", type=int, default=DEFAULT_REPETITIONS,
                        help=f"Control histories per game/mode (default {DEFAULT_REPETITIONS}; under {MIN_SEEDS} there is no "
                             "band and no verdict, and the band widens by itself when they are few)")
    parser.add_argument("-t", "--trials", type=int, default=None,
                        help="Trials per study, points of the row's fixed design. Default: the tuner's own count per row "
                             "(HyperoptStatistics.ROW_TRIALS; fewer trials give a narrower band than the gate's own "
                             "choosing and the verdict is then withheld)")
    parser.add_argument("-d", "--days", type=int, default=None,
                        help="Backtest window per trial. Default: the tuner's own per game (HyperoptStatistics.SCORED_DAYS; "
                             "another window is not comparable with the gate record and the verdict is withheld)")
    parser.add_argument("-s", "--strategies", default=",".join(HS.STRATEGIES.keys()),
                        help="Comma-separated HyperoptStatistics strategies (default all that apply)")
    parser.add_argument("--seed", type=int, default=1, help="First control seed; repetitions count up from it")
    parser.add_argument("--recent", type=int, default=0,
                        help="Build the control from the newest N draws only (0 = the whole history)")
    return parser


def main():
    args = build_parser().parse_args()

    games = [g.strip() for g in args.games.split(",") if g.strip()]
    unknown = [g for g in games if g not in HS.GAME_CONFIG]
    if unknown:
        print(f"Unknown games: {', '.join(unknown)} (known: {', '.join(HS.GAME_CONFIG)})")
        return 1
    modes = ["synthetic", "shuffled"] if args.mode == "both" else [args.mode]
    seeds = list(range(args.seed, args.seed + max(1, args.repetitions)))
    wanted = [s.strip() for s in args.strategies.split(",") if s.strip()]
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    # The weekly tuner's lockbox rule (26 Oct 2026): its objective scores only the window's days outside the lockbox,
    # so the control studies do the same - set once here, inherited by every objective call (HyperoptStatistics.LOCKBOX)
    HS.LOCKBOX = load_lockbox(os.getcwd())

    records = []
    for game in games:
        for mode in modes:
            records.append(run(game, mode, seeds, args.days, args.trials, wanted, args.recent, os.getcwd()))

    print("\n" + "=" * 120)
    print(f"{'game':<13}{'control':<11}{'strategy':<30}{'tuning gain on nothing':>24}{'band':>9}{'real gain':>11}   verdict")
    for record in records:
        for display, s in record["strategies"].items():
            if s["gain_mean"] is None:
                print(f"{record['game']:<13}{record['mode']:<11}{display:<30}{'-':>24}")
                continue
            print(summary_line(record["game"], record["mode"], display, s))
    print("=" * 120)
    print(f"band = mean + k sd of the control gains, k from their count ({BAND_COVERAGE:.1%} for one further gain on nothing); "
          f"none under {MIN_SEEDS} histories.")
    print("tuning gain = best of the trials minus the untuned defaults, both scored with the tuner's own objective on the same history.")
    print("Each control study scores the row's fixed design, the points the tuner scores. Against a gate record from before 22 Dec 2026 "
          "(a warm study, guided by earlier weeks' trials) the band is a floor.")
    print(f"Records written to {os.path.relpath(RESULT_DIR)}/<game>-<control>.json")
    return 0


def _self_check():
    """
    summarise and the closing table on hand-made gains, no study run:
    python3 -c 'import TuningControls as T; T._self_check()' (npm test).
    """
    real = {"gain": 0.05, "window_days": 120, "lockbox_days_withheld": 0, "run_trials": 15}

    def seeds(*gains):
        return [{"seed": i + 1, "gain": g} for i, g in enumerate(gains)]

    def summary(per_seed, real_record=real, days=120, trials=15, withheld=0):
        s = summarise(per_seed, real_record, days, trials, withheld)
        json.dumps(s, allow_nan=False)
        assert isinstance(summary_line("lotto", "synthetic", "Markov", s), str) if s["gain_mean"] is not None else True
        return s

    # one control history: no spread, so no band and no verdict - whatever the real gain. Until 22 Dec 2026 the band
    # was that one gain and the real gain read "ABOVE the control band"
    one = summary(seeds(0.01))
    assert one["seeds"] == 1 and one["band"] is None and one["band_k"] is None and one["gain_sd"] is None, one
    assert one["above_band"] is None and "no band" in one["reason"] and one["gain_mean"] == 0.01 and one["real_gain"] == 0.05, one
    assert "no verdict" in summary_line("lotto", "synthetic", "Markov", one)
    # a failed seed (None) and one without a gain do not count as histories
    assert summary([None, {"seed": 2, "gain": None}, {"seed": 3, "gain": 0.01}])["above_band"] is None
    # three histories: k is 5.227, not 2 - a real gain of 0.05 against gains of 0.01, 0.02, 0.03 cleared mean + 2 sd
    # (0.04) and stays under the bound (0.0723)
    three = summary(seeds(0.01, 0.02, 0.03))
    assert three["band_k"] == 5.227 and abs(three["band"] - (0.02 + 5.2267 * 0.01)) < 1e-4 and three["gain_sd"] == 0.01, three
    assert three["above_band"] is False and three["reason"] is None and 0.02 + 2 * 0.01 < real["gain"] < three["band"], three
    assert summary(seeds(0.01, 0.02, 0.03), {**real, "gain": 0.08})["above_band"] is True
    # two are the least that give a band (k 17.1); ten the default (k 2.433), twenty Q2's (2.193)
    two = summary(seeds(0.01, 0.03))
    assert two["band"] is not None and two["band_k"] > 17 and two["above_band"] is False, two
    ten = summary(seeds(*[0.02 + 0.01 * (i - 4.5) / 3.0277 for i in range(10)]))
    assert ten["band_k"] == 2.433 and ten["seeds"] == 10 and abs(ten["band"] - (0.02 + 2.4333 * ten["gain_sd"])) < 1e-4, ten
    assert ten["band_coverage"] == round(BAND_COVERAGE, 5) == 0.97725 and round(band_factor(20), 3) == 2.193
    # gains that all agree: the band is their mean, and a real gain that only touches it has not cleared it
    flat = summary(seeds(0.05, 0.05, 0.05))
    assert flat["band"] == 0.05 and flat["above_band"] is False, flat
    # a gate record that is not comparable keeps the band and gets no verdict; so does a row without a gate record
    other = summary(seeds(0.01, 0.02, 0.03), {**real, "window_days": 60})
    assert other["band"] is not None and other["above_band"] is None and "window" in other["reason"], other
    none = summary(seeds(0.01, 0.02, 0.03), None)
    assert none["above_band"] is None and none["real_gain"] is None and none["reason"] == "no gate record for this row", none
    empty = summarise([], real, 120, 15)
    assert empty["seeds"] == 0 and empty["band"] is None and empty["above_band"] is None and empty["reason"] == "no control gain", empty
    # a record written before 22 Dec 2026 (no band_k, a one-seed band) still prints
    old = {"gain_mean": 0.0113, "gain_sd": 0.0, "band": 0.0113, "seeds": 1, "real": None, "real_gain": None,
           "above_band": None, "reason": "no gate record for this row"}
    assert "+0.0113" in summary_line("lotto", "synthetic", "Markov", old)
    # ten histories unless -n says otherwise
    assert build_parser().parse_args([]).repetitions == DEFAULT_REPETITIONS == 10
    assert build_parser().parse_args(["-n", "3"]).repetitions == 3
    # without -t and -d each row runs what the tuner runs by itself (2026-12-23); given, they are every row's
    args = build_parser().parse_args([])
    assert args.trials is None and args.days is None
    assert plan_for("Markov", "lotto") == (8, 300) and plan_for("PoissonMarkov", "keno") == (2, 360) and plan_for("RegimeHmm", "cryptoweek") == (10, 100)
    assert all(plan_for(name, game) == (HS.row_trials(name), HS.scored_days(name, game)) for name in HS.STRATEGIES for game in HS.GAME_CONFIG)
    assert plan_for("Markov", "lotto", 15, 90) == (15, 90) and plan_for("Markov", "lotto", days=90) == (8, 90)
    # and the study scores the design's points, the same for every control history: the tuner's own, never sampled ones
    seen, saved = [], (HS.run_backtest, HS.finish_trial)
    HS.run_backtest = lambda *args, **kwargs: {}
    HS.finish_trial = lambda trial, _summary: (seen.append(dict(trial.params)), float(len(seen)))[1]
    verbosity = optuna.logging.get_verbosity()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    try:
        for seed in (1, 2):
            result = tune_on_control("lotto", "Markov", "/nonexistent", HS.GAME_CONFIG["lotto"], 300, 8, seed, {})
            assert result["trials"] == 8 and result["gain"] is not None, result
        points = HS.fixed_design("Markov", "lotto", 8)[0]
    finally:
        HS.run_backtest, HS.finish_trial = saved
        optuna.logging.set_verbosity(verbosity)
    # eight points, then the defaults (a FixedTrial), per seed
    assert len(points) == 8 and len(seen) == 18 and all(
        {key: trial[key] for key in point} == point for run_seen in (seen[:8], seen[9:17]) for point, trial in zip(points, run_seen)), (points, seen)
    print("TuningControls self-check OK: no band and no verdict from one control history, k from the number of "
          "histories (5.227 at 3, 2.433 at 10), ten histories by default, each row the tuner's own trials and draws")


if __name__ == "__main__":
    # The same process.lock every other entry point takes: a study here is a
    # backtest per trial, and the scheduler and a hand-run predictor decide
    # from the lock whether the box is busy. SIGTERM releases it like the
    # tuners do (the handler turns the signal into SystemExit).
    install_sigterm_handler()
    if HS.is_running():
        print("Another instance is already running. Exiting.")
        sys.exit(1)
    if not HS.create_lock():
        print("Failed to create lock file. Exiting.")
        sys.exit(1)
    try:
        sys.exit(main())
    finally:
        HS.remove_lock()
