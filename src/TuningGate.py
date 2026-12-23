"""
Champion/challenger gate for the Hyperopt* tuners.

Until September 2026 every run wrote study.best_params - the best trial the
study had EVER seen - into bestParams_<game>.json. With the profit objective
of the time that was the trial that had caught the biggest payout, and it
stayed served until a later window happened to beat it: keno LightGBM's 5.0
of 10 Sept 2026 was never approached again (2.13, 1.26 on the next runs), so
its parameters stayed. Two things change here:

  1. The challenger is THIS run's best completed trial, scored on the same
     window as everything it is compared with. Older trials stay in the
     study as sampler history, nothing more.
  2. It replaces the served parameters only if it beats the incumbent (the
     parameters in bestParams_<game>.json today, re-scored on this run's
     window with this run's objective) and the untuned defaults (what
     Predictor.py serves when the keys are missing). A reference that could
     not be scored - timeout, error - cannot block; the tuner then behaves as
     before for that comparison and says so in the log and the record.
  3. When the untuned defaults beat both the challenger and the incumbent,
     the defaults are written back: the row is reverted. The first
     production run found three such rows (lotto LaplaceMonteCarlo's served
     parameters scored 0.77 against the code default's 0.82) - a gate that
     only ever writes challengers would have kept serving the worse set.

The challenger's margin is taken in standard errors (se_margin) by every
tuner since 27 Oct 2026, the statistical and RL ones included: on games no
parameter can predict, a run's best of 15 trials sits above the references
by selection alone (the statistical tuner replaced 30 of 73 rows on 24 Oct,
every one by less than one standard error). The revert has a margin of its
own (revert_margin): the untuned default is not picked from trials, so
where the tuner says so it is served back whenever it scores above the
incumbent, without the challenger's margin.

Since 2026-12-22 the margin knows how much choosing went into the challenger
(decision of the second audit, finding controls-eval-3: with one standard
error of the challenger's own score the best of 7 / 10 / 15 worthless trials
replaced in 39% / 47% / 56% of runs, and production's boosting rows were
replaced in 39% of 324 row-weeks - the pure-noise rate):

    margin against a reference = (E[max of N standard normals] + se_margin)
                                 x the standard error of the paired
                                   day-by-day difference challenger - reference

N is the number of scored trials the challenger is the best of (n_trials,
else this run's finitely scored trials), the first term what the best of N
equal candidates gains by being chosen (0 for N = 1, 1.03 for 4, 1.42 for 8,
1.74 for 15: expected_max_normal), and the standard error is the one of the
difference on the days both were scored (the per-day series of
src/TuningScore.py: day_keys / day_values) - two candidates on the same
draws share most of their luck, and the difference is what the comparison is
about. Without the series on both sides the margin falls back to the
unpaired sqrt(se_c^2 + se_ref^2), and to the challenger's own standard error
when the reference has none (the record's "margins" name the basis per
reference). The tuners' se_margin numbers are unchanged; they sit on top of
the selection term. On a short window the paired margin is widened: the sum
is a distance on the normal scale, and a standard error estimated from d
days makes the difference a Student-t with d - 1 degrees of freedom, so the
margin is the t value with the same tail (small_sample_se: 2.03 becomes 2.06
at 84 days, 2.30 at 12, 4.70 at 3 - measured without it, worthless trials
replaced in 3-10% of runs on 3 to 8 scored days; "se_factor" in the record's
"margins"). The self-check measures the rule on worthless trials
(replacements at or under about 2% for N = 4, 8, 15, on 83 scored days and
on short windows) and on a planted improvement.

The scores of a decision are in-sample, the incumbent's included (finding
controls-eval-4): the window it is re-scored on is 92-98% the window it was
picked on, so it keeps its luck and stands above the untuned default without
being better (statistical incumbents +1.46 SE above their defaults in 98% of
325 records, on rows that test at chance on the live record). The record
says so ("sample": "in-sample") and carries, apart from it, the incumbent's
score on the draws dated after the record that installed it
("incumbent_oos"), as "servedScoreOos" once OOS_MIN_DAYS of them were scored
and the incumbent is kept (null until then, and after every replacement or
revert). The install is followed through the records themselves
("installed", "served_params"): a record written before 2026-12-22 has
neither, so the count starts at the first record that does ("first seen") -
the out-of-sample score can only be read forward from there. It is the score
of a set that is still served: a set the gate replaced or reverted in the
meantime has no such score, so the figure is out-of-sample for the choice of
the parameters, not free of the survival of the incumbent (a revert without
margin removes the sets whose newest draws went badly).

The references are scored by the strategy's own Optuna objective driven by an
optuna.trial.FixedTrial, so the incumbent goes through exactly the code that
scored the trials (same model configuration, subsets, timeout and
TuningScore objective), and each reference runs in a forked child
(HyperoptRunner.run_isolated): the coordinator must never run a library fit
itself before it forks the next study's trials.

Every decision is recorded under bestParams_<game>.json["tuningGate"][row]
- challenger, incumbent and default scores, each one's diagnostics (raw
profit per bet, lucky strikes, days), the window - so a reader of the file
can see why a row's parameters did or did not change, and whether what
stayed served was itself a hijack.

    python3 -m src.TuningGate       # self-check with a fake study
"""

import functools
import math
import os
import re
import sys
from datetime import datetime, timezone

import optuna

try:
    from src.HyperoptRunner import run_isolated
    from src.TuningScore import CONFIDENCE_PENALTY, attrs_for_trial, describe, iso_day, json_safe, without_series
except ImportError:  # imported from inside src/
    from HyperoptRunner import run_isolated
    from TuningScore import CONFIDENCE_PENALTY, attrs_for_trial, describe, iso_day, json_safe, without_series

# Scored draws dated after the record that installed the served parameters before their out-of-sample score is given
# (servedScoreOos; decision 2026-12-22). Twenty: about three weeks of a daily game (one run of the tuners' four-weekly
# cadence), ten weeks of a game with two draws a week, twenty weeks of a weekly one. The standard error of a 20-day
# mean is about twice that of the 68-90 day window scores, and the record carries it ("incumbent_oos").
OOS_MIN_DAYS = 20
# A paired difference needs this share of the shorter series' days on both sides (a reference that timed out on half
# its days is not compared day by day)
PAIRED_MIN_SHARE = 0.8

# The tuners' per-model Keno subset flags ("markov_use_5", "lightgbm_use_10").
KENO_USE_KEY = re.compile(r"^(?P<model>.+)_use_(?P<size>\d+)$")


def prune_keno_flags(served):
    """
    Removes the per-model Keno flags from a bestParams dict and returns how
    many went. No tuner has suggested them since September 2026 (the
    statistical and boosting tuners score every row on the game's global
    use_<n> sizes, served_keno_subsets) and Predictor never read them
    (getKenoSubsetSizes reads the global flags only), so the 84 of them in
    production's bestParams_keno.json were inert; the tuners drop them when
    they write the file (15 Oct 2026). make_defaults keeps understanding the
    name for the old studies' trials.
    """
    stale = [name for name in list(served) if KENO_USE_KEY.match(name)]
    for name in stale:
        del served[name]
    return len(stale)


def make_defaults(table, served):
    """
    What Predictor.py serves for a tuned key that bestParams_<game>.json does
    not have: `table` maps the tuner's parameter names to the code defaults;
    a per-model Keno subset flag "<model>_use_<size>" defaults to the game's
    global "use_<size>" flag (Predictor.getKenoSubsetSizes reads only those),
    True when even that is missing. Returns a callable(name) that raises
    KeyError for a name it knows nothing about.
    """
    def default_for(name):
        if name in table:
            return table[name]
        match = KENO_USE_KEY.match(name)
        if match:
            return bool(served.get(f"use_{match.group('size')}", True))
        raise KeyError(name)
    return default_for


def reference_params(param_names, served, defaults):
    """
    {name: the served value, else its default} for every parameter a trial of
    this strategy suggests. `defaults` is a dict or a callable(name); a
    KeyError names the first parameter that has neither.
    """
    lookup = defaults if callable(defaults) else (lambda name: defaults[name])
    return {name: served[name] if name in served else lookup(name) for name in param_names}


def is_tuned(param_names, served):
    """Whether bestParams_<game>.json carries any of this strategy's keys."""
    return any(name in served for name in param_names)


def _caller_script():
    """
    The running script's name without ".py" ("HyperoptStatistics"): which tuner wrote a gate record, so a reader
    of bestParams_<game>.json does not have to infer it from the row's name or the record's time (21 Oct 2026; the
    admin pages attribute older records by row family, confirmed by the tuner's commit, or not at all). None when
    Python runs no script file (python3 -c, an interactive session).
    """
    stem, ext = os.path.splitext(os.path.basename(sys.argv[0] if sys.argv and sys.argv[0] else ""))
    return stem if ext == ".py" and stem else None


def _fmt(score):
    if score is None:
        return "unscored"
    return f"{score:+.4f}" if math.isfinite(score) else str(score)


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


# The variety rule (challenge(variety=True), 11 Nov 2026), as the record states it
VARIETY_RULE = ("a candidate that gives the same ticket on 95% or more of its validation windows on at least half "
                "of its days, or on 95% or more of its backtested draws (input-blind), is neither written nor served "
                "back, and blocks nothing")


def _blind(tuning):
    """A candidate's tuning record says input_blind (src/DeepLearningTuning.variety); unknown counts as not blind."""
    return bool(isinstance(tuning, dict) and tuning.get("input_blind") is True)


@functools.lru_cache(maxsize=None)
def expected_max_normal(n):
    """
    The expected maximum of n independent standard normals: what the best of n equally good candidates stands above
    their common mean by being chosen, in standard errors. 0 for n <= 1; 0.564, 1.029, 1.424, 1.736, 2.043 for
    n = 2, 4, 8, 15, 30. The integral of x n phi(x) Phi(x)^(n-1), by Simpson's rule on [-10, 10].
    """
    n = int(n)
    if n <= 1:
        return 0.0
    steps, low, high = 4000, -10.0, 10.0
    h = (high - low) / steps
    total = 0.0
    for i in range(steps + 1):
        x = low + i * h
        density = math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)
        cumulative = 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))
        weight = 1 if i in (0, steps) else (4 if i % 2 else 2)
        total += weight * x * n * density * cumulative ** (n - 1)
    return total * h / 3.0


def margin_in_se(n_trials, se_margin):
    """
    (selection term, total): the gate's margin in standard errors of the paired difference for a challenger that is
    the best of n_trials scored trials - expected_max_normal(n_trials) + se_margin (2026-12-22). A tuner that asks for
    no margin in standard errors (se_margin 0: any gain, the gate's `margin` in score units alone) gets no selection
    term either.
    """
    k = float(se_margin or 0.0)
    if k <= 0:
        return 0.0, 0.0
    selection = expected_max_normal(max(1, int(n_trials or 1)))
    return selection, selection + k


def _beta_fraction(a, b, x):
    """The continued fraction of the incomplete beta function (modified Lentz)."""
    tiny = 1e-300
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1.0)
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 400):
        for numerator in (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
                          -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))):
            d = 1.0 + numerator * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + numerator / c
            c = c if abs(c) > tiny else tiny
            step = d * c
            h *= step
        if abs(step - 1.0) < 1e-14:
            break
    return h


def student_t_tail(t, df):
    """P(T > t) for a Student-t with df degrees of freedom, t >= 0: half the regularised incomplete beta at df/(df+t^2)."""
    if t <= 0:
        return 0.5
    a, b, x = df / 2.0, 0.5, df / (df + t * t)
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return 0.5 * front * _beta_fraction(a, b, x) / a
    return 0.5 * (1.0 - front * _beta_fraction(b, a, 1.0 - x) / b)


@functools.lru_cache(maxsize=None)
def small_sample_se(z, days):
    """
    The margin in standard errors for a difference whose standard error was estimated from `days` paired days
    (decision 2026-12-22): the Student-t value with days - 1 degrees of freedom that is as unlikely as z is for a
    standard normal. z itself without a day count or from 1000 days on; 2.03 -> 2.06 at 84 days, 2.30 at 12, 4.70 at
    3. The margin's (selection term + k) is a distance on the normal scale; with few days the estimated standard error
    is itself uncertain and the same distance is reached by chance far more often (measured on worthless trials with
    the plain z: 3-10% replaced on 3 to 8 scored days against under 2% on 83).
    """
    z = float(z)
    if z <= 0 or days is None or int(days) < 2 or int(days) >= 1000:
        return z
    df = int(days) - 1
    tail = 0.5 * math.erfc(z / math.sqrt(2.0))
    low, high = z, max(2.0 * z, 1.0)
    while student_t_tail(high, df) > tail and high < 1e9:
        high *= 2.0
    for _ in range(200):
        middle = 0.5 * (low + high)
        if student_t_tail(middle, df) > tail:
            low = middle
        else:
            high = middle
        if high - low < 1e-10 * max(1.0, high):
            break
    return 0.5 * (low + high)


def _series(tuning):
    """{day key (as text): value} from a tuning record's day_keys / day_values (src/TuningScore), or None."""
    if not isinstance(tuning, dict):
        return None
    keys, values = tuning.get("day_keys"), tuning.get("day_values")
    if not isinstance(keys, (list, tuple)) or not isinstance(values, (list, tuple)) or len(keys) != len(values) or len(keys) < 2:
        return None
    if not all(_finite(v) for v in values):
        return None
    out = {str(k): float(v) for k, v in zip(keys, values)}
    return out if len(out) == len(keys) else None


def paired_difference(a_tuning, b_tuning):
    """
    {"days", "mean", "se"} of a - b over the days both series scored, or None when either has no series or they share
    too few days (under two, or under PAIRED_MIN_SHARE of the shorter one).
    """
    a, b = _series(a_tuning), _series(b_tuning)
    if a is None or b is None:
        return None
    common = [k for k in a if k in b]
    if len(common) < 2 or len(common) < PAIRED_MIN_SHARE * min(len(a), len(b)):
        return None
    diffs = [a[k] - b[k] for k in common]
    n = len(diffs)
    mean = sum(diffs) / n
    variance = sum((d - mean) ** 2 for d in diffs) / (n - 1)
    return {"days": n, "mean": mean, "se": math.sqrt(variance / n)}


def _own_se(tuning):
    se = (tuning or {}).get("score_se") if isinstance(tuning, dict) else None
    return float(se) if _finite(se) and se > 0 else None


def comparison_se(a_tuning, b_tuning, own=True):
    """
    (se, basis, paired) - the standard error the difference of two scores is judged in:
      "paired"    of the day-by-day difference, when both carry a series and it has a spread (a difference without
                  one - two candidates equal on every day, apart from a tie-breaker - is not a measurement)
      "unpaired"  sqrt(se_a^2 + se_b^2) from the two scores' own standard errors: right for independent scores, too
                  wide for two candidates on the same draws (their luck is shared), so it errs towards keeping
      "own"       a's own standard error when b has none (own=True; the rule until 2026-12-22)
    (None, None, None) when nothing measures it.
    """
    paired = paired_difference(a_tuning, b_tuning)
    if paired is not None and paired["se"] > 0:
        return paired["se"], "paired", paired
    se_a, se_b = _own_se(a_tuning), _own_se(b_tuning)
    if se_a is not None and se_b is not None:
        return math.hypot(se_a, se_b), "unpaired", None
    if own and se_a is not None:
        return se_a, "own", None
    return None, None, None


def _margin_of(margin, name):
    """The margin against one reference: `margin` is a number for both, or {"incumbent": m, "default": m}."""
    if isinstance(margin, dict):
        return float(margin.get(name) or 0.0)
    return float(margin or 0.0)


def decide(challenger, incumbent, default=None, margin=0.0):
    """
    (replace, reason). A reference given as None could not be scored and
    cannot block; with both unscored a finitely scored challenger is written,
    as before the gate existed. A challenger without a finite score (-inf: an
    objective that declined the trial, or a backtest that produced nothing)
    is never written. `margin` is how much better the challenger must be: one
    number, or {"incumbent": m, "default": m} - each reference has its own
    since 2026-12-22 (the paired difference's standard error differs per
    reference).
    """
    if challenger is None:
        return False, "no scored challenger"
    if not _finite(challenger):
        return False, f"challenger {_fmt(challenger)} has no finite score"
    references = [(name, score) for name, score in (("incumbent", incumbent), ("default", default))
                  if score is not None]
    blocking = [(name, score) for name, score in references if not challenger > score + _margin_of(margin, name)]
    if blocking:
        if isinstance(margin, dict) and len({_margin_of(margin, name) for name, _ in blocking}) > 1:
            return False, (f"challenger {_fmt(challenger)} does not beat "
                           + " or ".join(f"{name} {_fmt(score)} by {_margin_of(margin, name):g}" for name, score in blocking))
        by = _margin_of(margin, blocking[0][0])
        return False, (f"challenger {_fmt(challenger)} does not beat " + " or ".join(f"{name} {_fmt(score)}" for name, score in blocking)
                       + (f" by {by:g}" if by else ""))
    if not references:
        return True, f"challenger {_fmt(challenger)} written - no reference could be scored"
    return True, f"challenger {_fmt(challenger)} beats " + " and ".join(f"{n} {_fmt(s)}" for n, s in references)


def previous_record(served, row=None, label=None):
    """
    The gate record this row had before this run, from bestParams' "tuningGate": by the row's name when the caller
    gives it, else the one record that carries this study's label (records name their label since 2026-12-22). None
    when there is none or the label is not unique.
    """
    gates = served.get("tuningGate") if isinstance(served, dict) else None
    if not isinstance(gates, dict):
        return None
    if row is not None:
        found = gates.get(row)
        return found if isinstance(found, dict) else None
    if label is None:
        return None
    named = [r for r in gates.values() if isinstance(r, dict) and r.get("label") == label]
    return named[0] if len(named) == 1 else None


def _same_params(stored, now):
    """Whether the parameters a record says it left served are the ones served now, on the names both know."""
    if not isinstance(stored, dict) or not isinstance(now, dict):
        return False
    common = [name for name in stored if name in now]
    return bool(common) and all(stored[name] == now[name] for name in common)


def served_score_oos(served, row):
    """
    The out-of-sample score of what bestParams_<game>.json serves for `row` now: its gate record's "servedScoreOos",
    given only while the file still holds the parameters that record left served ("served_params" - a name the file
    does not carry was served from its default then and is now). None when the record has none yet, is from before
    2026-12-22, or the parameters were changed since (an applied run, a hand edit, a reset): the figure belongs to
    the parameters it was measured on. What a vote weight reads instead of the in-sample served_score.
    """
    record = previous_record(served, row)
    if not isinstance(record, dict) or not _finite(record.get("servedScoreOos")):
        return None
    stored = record.get("served_params")
    if not isinstance(stored, dict) or not stored:
        return None
    if any(name in served and served[name] != value for name, value in stored.items()):
        return None
    return float(record["servedScoreOos"])


def _through(*tunings):
    """{"through_key", "through_date"}: the newest day any of these series scored (None where unknown)."""
    keys, dates = [], []
    for tuning in tunings:
        if not isinstance(tuning, dict):
            continue
        keys += [k for k in (tuning.get("day_keys") or []) if isinstance(k, int) and not isinstance(k, bool)]
        dates += [d for d in (tuning.get("day_dates") or []) if isinstance(d, str)]
    return {"through_key": max(keys) if keys else None, "through_date": max(dates) if dates else None}


def out_of_sample(tuning, installed, needed=OOS_MIN_DAYS, penalty=CONFIDENCE_PENALTY):
    """
    The score of `tuning`'s per-day series on the draws after `installed` - a record's "installed" ({"date", "kind",
    "through_key", "through_date"}): by date when the series has dates (a draw dated after both the installing
    record's own day and the newest draw that run scored), else by the rows' index (a draw beyond the newest index
    the installing run scored - right while the history only grows at its end; rows inserted into the past shift the
    index, which is why the dates are preferred). Returns {"score", "mean", "se", "days", "needed", "since", "kind",
    "basis"} plus "reason" when there is no score: `score` is mean - penalty x se like the window scores, None until
    `needed` days were scored.
    """
    out = {"score": None, "mean": None, "se": None, "days": 0, "needed": int(needed),
           "since": (installed or {}).get("date"), "kind": (installed or {}).get("kind"), "basis": None}
    if not isinstance(installed, dict) or not installed.get("date"):
        out["reason"] = "the record that installed the served parameters is not known"
        return out
    keys = tuning.get("day_keys") if isinstance(tuning, dict) else None
    values = tuning.get("day_values") if isinstance(tuning, dict) else None
    if not isinstance(keys, (list, tuple)) or not isinstance(values, (list, tuple)) or len(keys) != len(values) or not keys:
        out["reason"] = "no per-day series in the score"
        return out
    dates = tuning.get("day_dates")
    if isinstance(dates, (list, tuple)) and len(dates) == len(values):
        known = [d for d in (iso_day(installed.get("date")), iso_day(installed.get("through_date"))) if d]
        since = max(known) if known else None
        if since is None:
            out["reason"] = "the installing record has no date"
            return out
        after = [float(v) for v, d in zip(values, dates) if isinstance(d, str) and d > since and _finite(v)]
        out["basis"] = "dates"
    else:
        through = installed.get("through_key")
        numbered = [k for k in keys if isinstance(k, int) and not isinstance(k, bool)]
        if not isinstance(through, int) or isinstance(through, bool) or len(numbered) != len(keys):
            out["reason"] = "no dates in the series and no row index to count from"
            return out
        if max(numbered) < through:
            out["reason"] = "the row index moved back since the install (a shorter history): not counted"
            return out
        after = [float(v) for v, k in zip(values, keys) if k > through and _finite(v)]
        out["basis"] = "index"
    out["days"] = len(after)
    if len(after) < max(2, int(needed)):
        out["reason"] = f"{len(after)} of the {int(needed)} scored draws needed after the install"
        return out
    n = len(after)
    mean = sum(after) / n
    se = math.sqrt(sum((v - mean) ** 2 for v in after) / (n - 1) / n)
    out.update({"mean": mean, "se": se, "score": mean - float(penalty) * se})
    return out


def run_trials(study, known_numbers):
    """
    The finitely scored, completed trials this run added: everything not in
    known_numbers. A -inf trial (an objective that declined it - a Keno mask
    selecting no subset - or a backtest that produced no result) is not a
    candidate: it never measured anything, so it can never be written.
    """
    return [t for t in study.get_trials(deepcopy=False)
            if t.state == optuna.trial.TrialState.COMPLETE and t.number not in known_numbers
            and _finite(t.value)]


def evaluate_reference(objective, params, timeout_seconds, label):
    """
    Scores `params` with the strategy's own objective, driven by a FixedTrial,
    in a forked child. Returns (score, diagnostics): the float and the
    "tuning" attribute the objective set on the trial (TuningScore.attrs_for_
    trial), or (None, None) when it could not be scored (timeout, exception,
    a pruned/skipped evaluation, a non-numeric result).
    """
    def run():
        import warnings
        with warnings.catch_warnings():
            # A served value outside the search range (an older default, a
            # hand-edited file) makes FixedTrial warn; it is still used as
            # is, which is exactly the point of scoring what is served.
            warnings.simplefilter("ignore")
            trial = optuna.trial.FixedTrial(dict(params))
            value = objective(trial)
            return value, trial.user_attrs.get("tuning")

    status, payload = run_isolated(run, timeout_seconds, label)
    value, tuning = payload if status == "ok" and isinstance(payload, tuple) and len(payload) == 2 else (None, None)
    if status == "ok" and isinstance(value, (int, float)) and not isinstance(value, bool) \
            and not (isinstance(value, float) and math.isnan(value)):
        return float(value), tuning
    detail = f": {payload}" if payload and status != "ok" else ""
    print(f"  {label}: could not be scored ({status}{detail})")
    return None, None


def _scored(result):
    """(score, diagnostics) from an evaluate() result that may be a bare float (tests, older callers)."""
    if isinstance(result, tuple):
        return result[0], (result[1] if len(result) > 1 else None)
    return result, None


def _carried(previous):
    """What a record without a decision on scores keeps of the one before it: the install it was following."""
    out = {}
    if isinstance(previous, dict):
        for key in ("installed", "served_params"):
            if isinstance(previous.get(key), dict):
                out[key] = previous[key]
    return out


def challenge(study, known_numbers, objective, served, defaults, timeout_seconds, label,
              margin=0.0, enabled=True, window_days=None, evaluate=None, se_margin=0.0, tuner=None,
              lockbox_withheld=None, revert_margin=None, variety=False, variety_rule=None,
              n_trials=None, row=None):
    """
    Runs the gate for one strategy after its study was optimised.

      n_trials       the number of scored trials the challenger is the best of (2026-12-22), for the margin's
                     selection term: margin against a reference = (expected_max_normal(N) + se_margin) x the standard
                     error of the paired day-by-day difference (see the module text and "margins" below). A tuner
                     passes its own count (a fixed design's points, the combinations an exhaustive search scored);
                     without it N is this run's finitely scored trials that are not input-blind - what the gate
                     itself chooses among - and a count below that is raised to it. Recorded as "n_trials".
      row            the row's name under bestParams["tuningGate"], to find the record this row had before
                     (previous_record) - the install the out-of-sample score counts from. Without it the record is
                     found by `label`, which every record carries since 2026-12-22.

      study          the reopened Optuna study
      known_numbers  trial numbers that existed before this run's optimize
      objective      the callable the trials ran (trial -> score)
      served         the game's bestParams_<game>.json contents
      defaults       dict or callable(name) - see make_defaults
      evaluate       (params, role) -> (float|None, diagnostics|None), or a
                     bare float; tests inject one, the tuners use
                     evaluate_reference through run_isolated
      se_margin      a margin in standard errors: of the challenger's own
                     score (its trial's "score_se", src/TuningScore) until
                     2026-12-22, since then of the paired day-by-day
                     difference against each reference, on top of the
                     selection term for n_trials (see n_trials; the fallbacks
                     are comparison_se's). The margin used is the larger of
                     `margin` and that. The boosting tuner sets 1 since 13 Oct 2026 -
                     outside keno (whose scores moved to the fair-ticket scale
                     on 7 Oct) its winners of 3 Oct lost 0.07 on average when
                     re-scored a week later, more than 11 of its 20 winning
                     margins outside keno on 10 Oct. Every tuner sets one
                     since 27 Oct 2026 (statistical, RL and ensemble 1, quantum
                     2.5). Recorded as the record's "margin_se". With
                     se_margin > 0 a challenger without a standard error (None:
                     a one-day score; 0: no spread at all) cannot have its
                     margin measured and is never written (fail closed, 27 Oct
                     2026; until then the margin silently fell back to
                     `margin`, 0 for most tuners, so any gain replaced). The
                     default is still served back when it beats the incumbent
                     by revert_margin (30 Oct 2026): that comparison does not
                     involve the challenger.
      revert_margin  the margin of the revert's default-over-incumbent
                     comparison. None (boosting, quantum): se_margin standard
                     errors of the paired difference default - incumbent
                     (widened for a short window like the challenger's),
                     without a selection term - neither was picked from this
                     run's trials (2026-12-22; the challenger's margin as before
                     27 Oct 2026 when the two references carry no standard
                     error to measure it in). 0 (statistical, RL ticket,
                     RL position, ensemble): the default is served back
                     whenever it scores above the incumbent - it is not picked
                     from trials, so it carries no selection luck, and on a row
                     without skill reverting to the unselected default costs
                     nothing in expectation. Recorded as "revert_margin" (the
                     value used).
      tuner          the name recorded as the record's "tuner"; by default
                     the running script's ("HyperoptStatistics"), which is
                     how every tuner calls this
      lockbox_withheld  how many of the window_days the objective withheld
                     as lockbox days (src/Lockbox.py), recorded as the
                     record's "lockbox_days_withheld" - every score here,
                     the references' included, is then on the other days.
                     None (an older caller) leaves the key out. The quantum
                     tuner passes its score table's count instead (taken out
                     before its holdout was cut) and marks the record
                     lockbox_withheld_from "table" (26 Oct 2026).
      variety        the deep-learning tuner sets True (11 Nov 2026: a usable parameter set predicts new
                     sequences): a candidate whose "tuning" says input_blind (src/DeepLearningTuning.variety - the
                     same argmax ticket on 95% or more of the validation windows on at least half of its days, or,
                     since 13 Nov 2026, the same ticket on 95% or more of its backtested days) can
                     be neither written nor served back, and it blocks nothing: the challenger is this run's best
                     trial that is not blind (none: kept), a blind default is never reverted to and a blind
                     incumbent or default does not count as a reference the challenger must beat. Recorded as the
                     record's "variety" (the rule, the blind trials, the blind references). Every tuner sets it
                     since 12 Nov 2026 (the same gate everywhere, the weekly chain included); the other rows'
                     measure is the share of the scored backtest draws that got the same ticket (src/TuningResult
                     .variety_of_tickets), against the variety line. A tuning record without "input_blind" (a market
                     row, RL stakes) is never blind, so the rule changes nothing there.
      variety_rule   the rule's text for the record (src/TuningResult.variety_rule: the line and the measure);
                     VARIETY_RULE without one

    Returns a dict: decision ("replaced" | "reverted" | "kept"), replace and
    reverted (bools), reason, params (the dict to write - the challenger's
    trial params, the untuned defaults, or None), challenger / incumbent /
    default scores (None = unscored),
    served_score (the score of what is served after this decision on this
    run's window - in-sample: the window the decision was taken on; None when
    unknown), servedScoreOos (the served parameters' score on the draws
    dated after the record that installed them, once OOS_MIN_DAYS of them
    were scored and the incumbent is kept; None until then - the figure a
    vote weight should read), served_tuning (that side's diagnostics -
    its score_se, a position study's mean_size; None when there are none or
    no trial was scored), trial (the challenger's number), record (for
    bestParams["tuningGate"]) and summary (log lines).

    The record's fields of 2026-12-22: "n_trials", "selection_se" (the
    selection term), "margin_total_se" (selection + margin_se), "margins"
    ({"incumbent" | "default": {"margin", "basis", "se", "days", "mean_diff",
    "se_factor"}} - the margin against each counted reference in score units,
    the standard error it was taken in, its basis: paired | unpaired | own,
    and the standard errors it is: margin_total_se, widened for a short
    paired window - small_sample_se), "margin"
    (the largest of them), "sample" ("in-sample": what challenger, incumbent
    and default scores are), "label", "served_params" and "installed" (what
    is served after this decision and the record that installed it: {"date",
    "kind": "installed" | "first seen", "through_key", "through_date"}),
    "incumbent_oos" (out_of_sample of the incumbent) and "servedScoreOos".
    A record written before that date has none of them and loads as before.
    """
    if evaluate is None:
        def evaluate(params, role):
            return evaluate_reference(objective, params, timeout_seconds, f"{label} {role}")

    before = previous_record(served, row, label)
    record = {"date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "tuner": tuner or _caller_script(),
              # the study this record is the gate of: how the next run finds it again (previous_record, 2026-12-22)
              "label": label,
              "window_days": window_days,
              # the margin the tuner asked for, in standard errors (27 Oct 2026): "margin" is the one used, in score
              # units; an admin page reads k from here rather than inferring it. Since 2026-12-22 it sits on top of
              # the selection term ("selection_se"), in standard errors of the paired difference ("margins")
              "margin_se": json_safe(float(se_margin or 0.0)),
              # every score of a decision is on the window the decision is taken on, the incumbent's included: it
              # was picked on a window that shares most of these draws (2026-12-22; "servedScoreOos" is the other kind)
              "sample": "in-sample",
              "servedScoreOos": None}
    if lockbox_withheld is not None:
        # the row tuners score only the window's days outside the lockbox (26 Oct 2026): window_days minus these
        # is what the challenger and both references were scored on (their *_tuning "days" say it per side)
        record["lockbox_days_withheld"] = int(lockbox_withheld)
    try:
        record["study_best"] = json_safe(float(study.best_value))
    except Exception:  # no completed trial in the whole study
        record["study_best"] = None

    trials = run_trials(study, known_numbers)
    blind_trials = []
    if variety:
        blind_trials = [t.number for t in trials if _blind(t.user_attrs.get("tuning"))]
        record["variety"] = {"rule": variety_rule or VARIETY_RULE, "blind_trials": blind_trials}
        if trials and len(blind_trials) == len(trials):
            reason = (f"every trial this run is input-blind ({', '.join(str(n) for n in blind_trials)}): "
                      f"nothing usable to write")
            record.update({"decision": "kept", "reason": reason, "trial": None,
                           "challenger": None, "incumbent": None, "default": None,
                           "challenger_tuning": None, "incumbent_tuning": None, "default_tuning": None})
            # nothing was scored against the served parameters: the install the last record followed stays the one
            # the next run counts from (2026-12-22)
            record.update(_carried(before))
            return {"replace": False, "reverted": False, "decision": "kept", "reason": reason, "params": None,
                    "challenger": None, "incumbent": None, "default": None, "served_score": None,
                    "servedScoreOos": None, "served_tuning": None, "trial": None, "record": record,
                    "summary": f"  {label}: {reason} - parameters kept"}
        trials = [t for t in trials if t.number not in blind_trials]
    if not trials:
        record.update({"decision": "kept", "reason": "no finitely scored trial this run", "trial": None,
                       "challenger": None, "incumbent": None, "default": None,
                       "challenger_tuning": None, "incumbent_tuning": None, "default_tuning": None})
        record.update(_carried(before))
        return {"replace": False, "reverted": False, "decision": "kept", "reason": record["reason"], "params": None,
                "challenger": None, "incumbent": None, "default": None, "served_score": None, "servedScoreOos": None,
                "served_tuning": None, "trial": None, "record": record,
                "summary": f"  {label}: no finitely scored trial this run - parameters kept"}

    best = max(trials, key=lambda t: t.value)
    notes = []
    if blind_trials:
        notes.append(f"input-blind trial{'s' if len(blind_trials) > 1 else ''} "
                     f"{', '.join(str(n) for n in blind_trials)} not considered")
    challenger = float(best.value)
    param_names = list(best.params)
    tuning = best.user_attrs.get("tuning")
    score_se = (tuning or {}).get("score_se")
    has_se = _finite(score_se) and score_se > 0
    # The margin (2026-12-22): k standard errors on top of the selection term for the N trials the challenger is the
    # best of, each in standard errors of the difference against the reference it is compared with (comparison_se:
    # paired day by day, else unpaired, else the challenger's own). `floor` is the tuner's margin in score units.
    floor = float(margin or 0.0)
    k = float(se_margin or 0.0)
    counted = len(trials)
    n_selected = max(counted, int(n_trials)) if _finite(n_trials) and n_trials >= 1 else counted
    selection, total_se = margin_in_se(n_selected, k)
    record["n_trials"] = n_selected
    record["selection_se"] = json_safe(round(selection, 4))
    record["margin_total_se"] = json_safe(round(total_se, 4))

    def margin_against(reference_tuning):
        """
        (margin in score units or None when it cannot be measured, basis, the standard error, the paired detail, the
        standard errors taken): total_se, widened on the paired basis for the days the difference was measured on
        (small_sample_se). The fallbacks keep total_se: the unpaired one is already too wide for candidates on the
        same draws, and neither says on how many days both sides were scored.
        """
        if k <= 0:
            return floor, None, None, None, None
        se, basis, paired = comparison_se(tuning, reference_tuning)
        if se is None:
            return None, None, None, None, None
        factor = small_sample_se(total_se, paired["days"]) if paired else total_se
        return max(floor, factor * se), basis, se, paired, factor

    incumbent_tuning = default_tuning = None
    incumbent_blind = default_blind = False
    incumbent_params = default_params = None
    margins = {}
    no_se = False
    m_inc = m_def = floor
    if not enabled:
        incumbent = default = None
        replace, reason = True, "gate disabled - this run's best trial is written"
        rm = floor if revert_margin is None else float(revert_margin)
    else:
        try:
            incumbent_params = reference_params(param_names, served, defaults)
        except KeyError as e:
            incumbent_params = None
            notes.append(f"incumbent not scorable: no served value or default for {e}")
        try:
            default_params = reference_params(param_names, {}, defaults)
        except KeyError as e:
            default_params = None
            notes.append(f"default not scorable: no default for {e}")

        incumbent, incumbent_tuning = _scored(evaluate(incumbent_params, "incumbent")) \
            if incumbent_params is not None else (None, None)
        if not is_tuned(param_names, served):
            # nothing of this strategy was ever written: the served parameters
            # ARE the defaults, one reference covers both
            default, default_tuning = incumbent, incumbent_tuning
            notes.append("untuned so far - the incumbent is the default")
        elif default_params is None:
            default = None
        elif incumbent_params is not None and default_params == incumbent_params:
            default, default_tuning = incumbent, incumbent_tuning
        else:
            default, default_tuning = _scored(evaluate(default_params, "default"))
        # variety: a blind reference blocks nothing (and a blind default is never served back, below)
        incumbent_blind = bool(variety and _blind(incumbent_tuning))
        default_blind = bool(variety and _blind(default_tuning))
        if variety:
            record["variety"]["blind_references"] = [n for n, b in (("incumbent", incumbent_blind),
                                                                    ("default", default_blind)) if b]
        for name, score, b in (("incumbent", incumbent, incumbent_blind), ("default", default, default_blind)):
            if b:
                notes.append(f"{name} {_fmt(score)} is input-blind: it does not count"
                             + (" and is not served back" if name == "default" else ""))
        # the margin against each reference that counts (scored, not input-blind)
        counts = {"incumbent": incumbent is not None and not incumbent_blind,
                  "default": default is not None and not default_blind}
        for name, reference_tuning in (("incumbent", incumbent_tuning), ("default", default_tuning)):
            if not counts[name]:
                continue
            m, basis, se, paired, factor = margin_against(reference_tuning)
            margins[name] = {"margin": json_safe(m), "basis": basis, "se": json_safe(se),
                             "days": paired["days"] if paired else None,
                             "mean_diff": json_safe(paired["mean"]) if paired else None,
                             # the standard errors the margin is: margin_total_se, widened for a short paired window
                             "se_factor": json_safe(round(factor, 4)) if factor is not None else None}
        # asked for a margin in standard errors that nothing measures (fail closed, 27 Oct 2026): a challenger without
        # a standard error and without a day series it shares with the reference - the incumbent stays, whatever the
        # scores (see se_margin above)
        no_se = bool(k > 0 and (any(entry["margin"] is None for entry in margins.values())
                                or (not margins and not has_se)))
        m_inc = margins.get("incumbent", {}).get("margin")
        m_def = margins.get("default", {}).get("margin")
        m_inc = floor if m_inc is None else m_inc
        m_def = floor if m_def is None else m_def
        if k > 0 and margins and not no_se:
            said = "; ".join(f"against the {name} {entry['margin']:.4f} ("
                             + (f"{entry['se_factor']:.2f} x the " if entry["days"] and abs(entry["se_factor"] - total_se) >= 0.005 else "")
                             + f"{entry['basis']} standard error {entry['se']:.4f}"
                             + (f" over {entry['days']} days" if entry["days"] else "") + ")" for name, entry in margins.items())
            notes.append(f"margin {total_se:.2f} standard errors of the difference = {selection:.2f} for the best of "
                         f"{n_selected} trial{'' if n_selected == 1 else 's'} + {k:g}: {said}")
        # the revert's default-over-incumbent margin: the tuner's own (0: none), else k standard errors of the paired
        # difference of the two references - no selection term, neither is one of this run's trials (2026-12-22) - and
        # the challenger's margin against the incumbent when nothing measures that difference (the rule until then)
        if revert_margin is not None:
            rm = float(revert_margin)
        else:
            between, _, between_days = comparison_se(default_tuning, incumbent_tuning, own=False) if k > 0 else (None, None, None)
            rm = max(floor, small_sample_se(k, between_days["days"] if between_days else None) * between) if between is not None else m_inc
        replace, reason = decide(challenger, None if incumbent_blind else incumbent,
                                 None if default_blind else default, {"incumbent": m_inc, "default": m_def})
        if replace and (incumbent_blind or default_blind) and not (
                (incumbent is not None and not incumbent_blind) or (default is not None and not default_blind)):
            reason = f"challenger {_fmt(challenger)} written - every reference it was scored against is input-blind"
        if no_se:
            # the references are still scored above: the record shows them, and the kept incumbent's score is
            # what modelScores carries
            replace = False
            reason = (f"no standard error - kept: challenger {_fmt(challenger)} has "
                      + ("none" if score_se is None else f"score_se {score_se!r}")
                      + f", so its margin of {se_margin:g} standard error{'' if se_margin == 1 else 's'} cannot be measured")
    # the margin used, in score units: the largest against a counted reference; with none counted, what the
    # challenger's own standard error gives (nothing was compared, the record still says what it would have taken)
    used = [entry["margin"] for entry in margins.values() if entry["margin"] is not None]
    record["margin"] = json_safe(float(max(used) if used else (max(floor, total_se * score_se) if k > 0 and has_se else floor)))
    record["margins"] = margins
    record["revert_margin"] = json_safe(float(rm))

    # The third outcome: the untuned defaults beat the incumbent and the
    # challenger did not beat them, so they are served. Only when something
    # of this strategy IS tuned (otherwise the incumbent already is the
    # default) and the default's parameters are known; an unscored incumbent
    # cannot block here either. Served too when the challenger clears the
    # incumbent by the margin but not the default (then the default, at most a
    # margin below the challenger, also beats the incumbent): with the boosting
    # tuner's margin of one standard error that state is reachable, and
    # keeping the incumbent there served the lowest of the three (euromillions
    # XGBoost and LightGBMMultiLabel, pick3 LightGBM on the 10 Oct scores).
    # "Did not beat" includes an exact tie: until
    # 13 Oct 2026 the default had to beat the challenger too, so a run whose
    # best trial scored exactly the default's score (mostly other parameters
    # scoring exactly the same - a flat objective; once TPE re-drawing a
    # default value) kept an incumbent worse than both - three rows a week
    # on 3 and 10 Oct 2026. On a tie the default is served: the challenger
    # did not earn its replacement, and both beat what was served.
    # The default-over-incumbent comparison takes revert_margin (rm) since 27 Oct 2026: 0 for the tuners whose
    # challengers now need a margin of one standard error, so a default that scores above the incumbent is served
    # back as before - it is not a selected trial; the other clauses keep the challenger's margin. A default that
    # only ties the incumbent never reverts it. A challenger without a standard error under se_margin is never
    # written (no_se: fail closed), but the revert does not need it: the default against the incumbent is a comparison
    # of two fixed references, so it is judged on them alone (30 Oct 2026; 27-30 Oct no_se reverted nothing).
    # Each reference has its own margin since 2026-12-22 (m_def against the default, m_inc against the incumbent), so
    # "the challenger clears the incumbent but not the default" no longer implies the default is above the incumbent:
    # that clause asks it outright - the default is served only when it scores above what was served. Nor does "the
    # challenger clears the default" rule the revert out any more (2026-12-23): with a wide margin against the incumbent
    # and a narrow one against the default it can clear the default, fail the incumbent and leave incumbent < default <
    # challenger - asking "not above the default by m_def" here kept the lowest of the three served.
    revert = False
    if not replace and enabled and default_params is not None and is_tuned(param_names, served) and _finite(default) \
            and not default_blind \
            and (incumbent is None or incumbent_blind or default > incumbent + rm
                 or (not no_se and challenger > incumbent + m_inc and default > incumbent)):
        revert = True
        by = f" by {m_def:g}" if m_def else ""
        if no_se:
            versus = f"(challenger {_fmt(challenger)} has no standard error and is not written)"
        elif default > challenger + m_def:
            versus = f"beats challenger {_fmt(challenger)}"
        elif challenger > default + m_def:
            versus = f"is beaten by challenger {_fmt(challenger)}, which does not clear the incumbent by its margin {m_inc:g},"
        elif default == challenger:
            versus = f"ties challenger {_fmt(challenger)}"
        else:
            versus = f"is not beaten by challenger {_fmt(challenger)}{by}"
        if incumbent is None:
            versus_incumbent = " (incumbent unscored)"
        elif incumbent_blind:
            versus_incumbent = f" and the incumbent {_fmt(incumbent)} is input-blind"
        elif default > incumbent + rm and revert_margin is not None and not rm:
            versus_incumbent = f" and scores above incumbent {_fmt(incumbent)} (no margin: the default is not picked from trials)"
        elif default > incumbent + rm:
            versus_incumbent = f" and beats incumbent {_fmt(incumbent)}" + (f" by {rm:g}" if rm else "")
        else:
            versus_incumbent = f" - the challenger beats incumbent {_fmt(incumbent)}" + (f" by {m_inc:g}" if m_inc else "")
        reason = f"default {_fmt(default)} {versus}{versus_incumbent} - reverted to the untuned defaults"

    served_score = challenger if replace else (default if revert else incumbent)
    if served_score is not None and not math.isfinite(served_score):
        served_score = None  # a -inf weight would reach modelScores and the JSON file
    # what is served now, with its standard error and (a position study) its mean size - the RL position sit-out
    # reads both (HyperoptRLTicket.position_sit_out); a copy, so a caller cannot change the record through it; without
    # the per-day series (2026-12-22: they are the gate's working material, not a diagnostic to store)
    served_tuning = attrs_for_trial(without_series(tuning if replace else (default_tuning if revert else incumbent_tuning)))

    # In-sample and out-of-sample (2026-12-22, finding controls-eval-4). The incumbent's score above is on the window
    # it was picked on, give or take the newest draws. Its score on the draws dated after the record that installed it
    # is taken apart from that: the install is the last record's "installed" when that record left served exactly the
    # parameters this run found served (a hand edit, an applied run or a reset in between ends the count), and the
    # count restarts with every replacement or revert. A record from before this date has no "installed": the first
    # record that does starts the count ("first seen" - today's window was just used to keep or pick what is served, so
    # only the draws after today are clean), which is why the figure can only be read forward from that record.
    now = record["date"]
    through = _through(tuning, incumbent_tuning, default_tuning)
    followed = None
    if isinstance(before, dict) and isinstance(before.get("installed"), dict) and incumbent_params is not None \
            and _same_params(before.get("served_params"), incumbent_params):
        followed = before["installed"]
    incumbent_oos = out_of_sample(incumbent_tuning, followed) if enabled else out_of_sample(None, None)
    if replace or revert:
        installed = {"date": now, "kind": "installed", **through}
        served_params = dict(best.params) if replace else dict(default_params)
        served_oos = None
    else:
        installed = dict(followed) if followed else {"date": now, "kind": "first seen", **through}
        served_params = dict(incumbent_params) if incumbent_params is not None else None
        served_oos = incumbent_oos["score"]
    record.update({
        "installed": installed,
        "served_params": served_params,
        "incumbent_oos": {key: json_safe(value) for key, value in incumbent_oos.items()},
        "servedScoreOos": json_safe(served_oos),
    })
    record.update({
        "decision": "replaced" if replace else ("reverted" if revert else "kept"),
        # how much choosing went into the challenger: this run's finite
        # trials, and the study's completed trials the sampler was guided by
        "run_trials": len(trials),
        "study_trials": sum(1 for t in study.get_trials(deepcopy=False) if t.state == optuna.trial.TrialState.COMPLETE),
        "reason": reason + (" (" + "; ".join(notes) + ")" if notes else ""),
        "trial": best.number,
        "challenger": json_safe(challenger),
        "incumbent": json_safe(incumbent),
        "default": json_safe(default),
        # what each score was made of - raw profit per bet, lucky strikes, days (without the per-day series)
        "challenger_tuning": attrs_for_trial(without_series(tuning)),
        "incumbent_tuning": attrs_for_trial(without_series(incumbent_tuning)),
        "default_tuning": attrs_for_trial(without_series(default_tuning)),
    })
    lines = [f"  {label}: this run's best is trial {best.number} at {_fmt(challenger)}"
             f" (study's all-time best {_fmt(record['study_best'])}) | {describe(tuning)}",
             f"  {label}: incumbent {_fmt(incumbent)} ({describe(incumbent_tuning)}), default {_fmt(default)} -> "
             f"{'REPLACED' if replace else ('REVERTED TO DEFAULTS' if revert else 'KEPT')}: {record['reason']}",
             f"  {label}: these scores are in-sample (the window the decision is taken on); what is served, out of "
             f"sample: " + (f"{_fmt(served_oos)} over {incumbent_oos['days']} draws since {installed['date']}"
                            if served_oos is not None else
                            ("not yet - " + (incumbent_oos.get("reason") or "no score") if not (replace or revert)
                             else f"not yet - installed by this decision, {OOS_MIN_DAYS} scored draws needed"))]
    params = dict(best.params) if replace else (dict(default_params) if revert else None)
    return {"replace": replace, "reverted": revert, "decision": record["decision"], "reason": record["reason"],
            "params": params,
            "challenger": challenger, "incumbent": incumbent, "default": default,
            "served_score": served_score, "servedScoreOos": served_oos, "served_tuning": served_tuning,
            "trial": best.number, "record": record,
            "summary": "\n".join(lines)}


if __name__ == "__main__":
    import json

    failures = []

    def check(condition, message):
        if not condition:
            failures.append(message)

    class FakeTrial:
        def __init__(self, number, value, params, state=optuna.trial.TrialState.COMPLETE, attrs=None):
            self.number, self.value, self.params, self.state = number, value, params, state
            self.user_attrs = attrs or {}

    class FakeStudy:
        def __init__(self, trials):
            self._trials = trials

        def get_trials(self, deepcopy=False, states=None):
            return list(self._trials)

        @property
        def best_value(self):
            done = [t.value for t in self._trials if t.state == optuna.trial.TrialState.COMPLETE]
            if not done:
                raise ValueError("no trials")
            return max(done)

    P = optuna.trial.TrialState.PRUNED
    old = [FakeTrial(0, 5.0, {"xEstimators": 10, "xDepth": 2, "m_use_5": True, "m_use_6": True}),  # the lucky one, kept as history
           FakeTrial(1, -0.5, {"xEstimators": 100, "xDepth": 3, "m_use_5": True, "m_use_6": False})]
    new = [FakeTrial(2, -0.7, {"xEstimators": 200, "xDepth": 4, "m_use_5": True, "m_use_6": True}),
           FakeTrial(3, -0.4, {"xEstimators": 150, "xDepth": 5, "m_use_5": False, "m_use_6": True},
                     attrs={"tuning": {"score": -0.4, "kind": "capped_profit", "days": 90, "bets": 90,
                                       "profit_per_bet": -0.6, "lucky_strikes": 0, "hits_mean": None}}),
           FakeTrial(4, 9.0, {"xEstimators": 1, "xDepth": 1, "m_use_5": True, "m_use_6": True}, state=P)]
    study = FakeStudy(old + new)
    known = {0, 1}
    table = {"xEstimators": 100, "xDepth": 3}
    served = {"xEstimators": 10, "xDepth": 2, "m_use_5": True, "m_use_6": True, "use_5": True, "use_6": False}
    pruned = dict(served)
    check(prune_keno_flags(pruned) == 2 and pruned == {"xEstimators": 10, "xDepth": 2, "use_5": True, "use_6": False}, f"prune_keno_flags drops the per-model flags only: {pruned}")

    calls = []

    def scorer(scores, diagnostics=None):
        def evaluate(params, role):
            calls.append((role, dict(params)))
            if diagnostics is not None:
                return scores.get(role), diagnostics.get(role)
            return scores.get(role)
        return evaluate

    # V. the variety rule (11 Nov 2026) on the 11 Nov pick3 LSTM run: default +0.0015 input-blind, challenger
    #    trial 3 +0.0014 (not blind), incumbent +0.0003 (not blind). Without the rule the blind default is served back;
    #    with it the default counts for nothing, and the challenger is judged against the incumbent alone.
    seeing = {"score": 0.0014, "kind": "skill_vs_counts", "days": 10, "score_se": 0.00003, "input_blind": False}
    blind = dict(seeing, input_blind=True)
    vt = [FakeTrial(2, 0.0010, new[0].params, attrs={"tuning": dict(seeing, score=0.0010)}),
          FakeTrial(3, 0.0014, new[1].params, attrs={"tuning": seeing}),
          FakeTrial(5, 0.0020, {"xEstimators": 7, "xDepth": 7, "m_use_5": True, "m_use_6": True}, attrs={"tuning": dict(blind, score=0.0020)})]
    vs = FakeStudy(old + vt)
    vdiag = {"incumbent": dict(seeing, score=0.0003), "default": dict(blind, score=0.0015)}
    vscores = {"incumbent": 0.0003, "default": 0.0015}
    out = challenge(vs, known, None, served, make_defaults(table, served), 10, "t", evaluate=scorer(vscores, vdiag),
                    se_margin=1.0, revert_margin=0.0)
    check(out["decision"] == "replaced" and out["trial"] == 5, f"no variety: the blind trial 5 wins: {out['reason']}")
    out = challenge(vs, known, None, served, make_defaults(table, served), 10, "t", evaluate=scorer(vscores, vdiag),
                    se_margin=1.0, revert_margin=0.0, variety=True)
    check(out["decision"] == "replaced" and out["trial"] == 3 and out["params"] == new[1].params
          and out["record"]["variety"]["blind_trials"] == [5] and out["record"]["variety"]["blind_references"] == ["default"]
          and "input-blind" in out["reason"], f"variety: trial 3 replaces, the blind default blocks nothing: {out['reason']}")
    # a challenger inside the margin against a seeing incumbent: kept, and the blind default is still not served back
    out = challenge(vs, known, None, served, make_defaults(table, served), 10, "t",
                    evaluate=scorer({"incumbent": 0.00139, "default": 0.0015}, vdiag), se_margin=1.0, revert_margin=0.0, variety=True)
    check(out["decision"] == "kept" and out["params"] is None, f"variety: blind default never reverted: {out['reason']}")
    # a blind incumbent and a seeing default the challenger does not beat: the default is served back
    out = challenge(vs, known, None, served, make_defaults(table, served), 10, "t",
                    evaluate=scorer({"incumbent": 0.0016, "default": 0.0014}, {"incumbent": dict(blind, score=0.0016), "default": dict(seeing, score=0.0014)}),
                    se_margin=1.0, revert_margin=0.0, variety=True)
    check(out["decision"] == "reverted" and "input-blind" in out["reason"], f"variety: blind incumbent gives way to the default: {out['reason']}")
    # every reference blind: the challenger is written
    out = challenge(vs, known, None, served, make_defaults(table, served), 10, "t",
                    evaluate=scorer({"incumbent": 0.0016, "default": 0.0017}, {"incumbent": dict(blind, score=0.0016), "default": dict(blind, score=0.0017)}),
                    se_margin=1.0, revert_margin=0.0, variety=True)
    check(out["decision"] == "replaced" and out["trial"] == 3 and "every reference" in out["reason"], f"variety: all references blind: {out['reason']}")
    # every trial blind: kept, nothing scored
    allblind = FakeStudy(old + [FakeTrial(5, 0.002, vt[2].params, attrs={"tuning": blind})])
    n_calls = len(calls)
    out = challenge(allblind, known, None, served, make_defaults(table, served), 10, "t", evaluate=scorer(vscores, vdiag),
                    se_margin=1.0, revert_margin=0.0, variety=True)
    check(out["decision"] == "kept" and out["params"] is None and out["trial"] is None and len(calls) == n_calls
          and "every trial" in out["reason"], f"variety: all trials blind -> kept: {out['reason']}")

    # 0. the margin in standard errors: trial 3 (-0.4) carries score_se 0.05 - against an incumbent at -0.43 it
    #    wins by 0.03 < 1 x 0.05 and is kept; at -0.5 it wins by 0.10 and replaces; se_margin 0 leaves it to `margin`
    #    (one scored trial this run: no selection term - the margin is the challenger's own standard error against
    #    references that carry none, as before 2026-12-22)
    se_trial = FakeTrial(3, -0.4, new[1].params, attrs={"tuning": dict(new[1].user_attrs["tuning"], score_se=0.05)})
    se_study = FakeStudy(old + [se_trial, new[2]])
    out = challenge(se_study, known, None, served, make_defaults(table, served), 10, "t",
                    evaluate=scorer({"incumbent": -0.43, "default": -0.9}), se_margin=1.0)
    check(not out["replace"] and out["record"]["margin"] == 0.05 and "standard error" in out["reason"], f"inside one SE -> kept: {out['reason']}")
    out = challenge(se_study, known, None, served, make_defaults(table, served), 10, "t",
                    evaluate=scorer({"incumbent": -0.5, "default": -0.9}), se_margin=1.0)
    check(out["replace"], f"beyond one SE -> replaced: {out['reason']}")
    out = challenge(se_study, known, None, served, make_defaults(table, served), 10, "t",
                    evaluate=scorer({"incumbent": -0.43, "default": -0.9}))
    check(out["replace"] and out["record"]["margin"] == 0.0, "no se_margin: any improvement")
    # the challenger clears the incumbent by one SE but not the default, which itself is within one SE of the
    # incumbent: the default is served, not the incumbent - the lowest of the three
    out = challenge(se_study, known, None, served, make_defaults(table, served), 10, "t",
                    evaluate=scorer({"incumbent": -0.47, "default": -0.43}), se_margin=1.0)
    check(out["decision"] == "reverted" and out["served_score"] == -0.43 and "the challenger beats incumbent" in out["reason"], out["reason"])
    check(out["record"]["margin_se"] == 1.0 and out["record"]["revert_margin"] == 0.05, f"k and the revert's margin recorded: {out['record']}")
    check(out["record"]["n_trials"] == 1 and out["record"]["selection_se"] == 0.0 and out["record"]["margin_total_se"] == 1.0
          and out["record"]["margins"]["incumbent"] == {"margin": 0.05, "basis": "own", "se": 0.05, "days": None, "mean_diff": None, "se_factor": 1.0},
          f"one trial: no selection term, the challenger's own SE: {out['record']['margins']}")

    # 0a. the selection term (2026-12-22, finding controls-eval-3): the challenger is the best of N scored trials, so
    #     its margin is expected_max_normal(N) + k standard errors. The same challenger (-0.4, SE 0.05) against an
    #     incumbent at -0.5 replaces as the only trial (gain 0.10 > 1 x 0.05) and is kept as the best of 8
    #     (gain 0.10 < (1.4236 + 1) x 0.05 = 0.1212) - until this date it replaced whatever N was
    check(expected_max_normal(1) == 0.0 and expected_max_normal(0) == 0.0
          and [round(expected_max_normal(n), 3) for n in (2, 4, 7, 8, 10, 15, 30)] == [0.564, 1.029, 1.352, 1.424, 1.539, 1.736, 2.043],
          f"expected maximum of N standard normals: {[round(expected_max_normal(n), 3) for n in (2, 4, 7, 8, 10, 15, 30)]}")
    check(margin_in_se(8, 1.0) == (expected_max_normal(8), expected_max_normal(8) + 1.0) and margin_in_se(8, 0.0) == (0.0, 0.0)
          and margin_in_se(None, 2.5) == (0.0, 2.5), "margin_in_se: selection + k; no k, no selection term")
    out = challenge(se_study, known, None, served, dse_ := make_defaults(table, served), 10, "t",
                    evaluate=scorer({"incumbent": -0.5, "default": -0.9}), se_margin=1.0, n_trials=8)
    check(out["decision"] == "kept" and out["record"]["n_trials"] == 8 and abs(out["record"]["selection_se"] - 1.4236) < 1e-4
          and abs(out["record"]["margin"] - (expected_max_normal(8) + 1.0) * 0.05) < 1e-12 and "best of 8 trials" in out["reason"],
          f"best of 8: the gain of 2 own SE no longer replaces: {out['reason']}")
    out = challenge(se_study, known, None, served, dse_, 10, "t", evaluate=scorer({"incumbent": -0.53, "default": -0.9}), se_margin=1.0, n_trials=8)
    check(out["decision"] == "replaced", f"best of 8, a gain of 2.6 own SE replaces: {out['reason']}")
    # without n_trials N is what the gate chose among: this run's finitely scored trials (here 3); a count below
    # that is raised to it; a tuner that asks no margin in standard errors gets no selection term
    three = FakeStudy(old + [FakeTrial(2, -0.7, new[0].params, attrs={"tuning": {"score": -0.7, "score_se": 0.05}}), se_trial,
                             FakeTrial(6, -0.6, new[0].params, attrs={"tuning": {"score": -0.6, "score_se": 0.05}}), new[2]])
    out = challenge(three, known, None, served, dse_, 10, "t", evaluate=scorer({"incumbent": -0.48, "default": -0.9}), se_margin=1.0)
    check(out["decision"] == "kept" and out["record"]["n_trials"] == 3 and out["record"]["run_trials"] == 3
          and abs(out["record"]["margin"] - (expected_max_normal(3) + 1.0) * 0.05) < 1e-12, f"N from the run's trials: {out['record']['n_trials']}")
    out = challenge(three, known, None, served, dse_, 10, "t", evaluate=scorer({"incumbent": -0.48, "default": -0.9}), se_margin=1.0, n_trials=1)
    check(out["record"]["n_trials"] == 3, "a count below the trials the gate chose among is raised to it")
    out = challenge(three, known, None, served, dse_, 10, "t", evaluate=scorer({"incumbent": -0.41, "default": -0.9}), n_trials=15)
    check(out["decision"] == "replaced" and out["record"]["margin"] == 0.0 and out["record"]["selection_se"] == 0.0, "se_margin 0: any gain, no selection term")

    # 0a2. the paired difference. Forty days on which challenger and incumbent share their luck (a common day effect of
    #      +/-1) and differ by a steady 0.05 +/- 0.02: each score's own SE is about 0.16, the difference's 0.003. The
    #      gain of 0.05 is a third of the challenger's own SE (kept until 2026-12-22) and sixteen SE of the difference
    day_effect = [1.0 if i % 2 else -1.0 for i in range(40)]
    def with_series(values, dates=None, keys=None, **extra):
        n = len(values)
        mean = sum(values) / n
        se = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1) / n)
        out = {"score": mean - se, "kind": "hits", "days": n, "score_se": se,
               "day_keys": list(keys if keys is not None else range(100, 100 + n)), "day_values": list(values)}
        if dates is not None:
            out["day_dates"] = list(dates)
        out.update(extra)
        return out
    inc_days = list(day_effect)
    cha_days = [v + 0.05 + (0.02 if i % 3 == 0 else -0.01) for i, v in enumerate(day_effect)]
    def_days = [v - 0.5 for v in day_effect]
    t_inc, t_cha, t_def = with_series(inc_days), with_series(cha_days), with_series(def_days)
    pair_study = FakeStudy(old + [FakeTrial(3, t_cha["score"], new[1].params, attrs={"tuning": t_cha})])
    diags = {"incumbent": t_inc, "default": t_def}
    out = challenge(pair_study, known, None, served, dse_, 10, "t", se_margin=1.0,
                    evaluate=scorer({"incumbent": t_inc["score"], "default": t_def["score"]}, diags))
    pd_ = paired_difference(t_cha, t_inc)
    check(pd_["days"] == 40 and abs(pd_["mean"] - (sum(cha_days) - sum(inc_days)) / 40) < 1e-12 and 0 < pd_["se"] < 0.01 < t_cha["score_se"],
          f"paired difference: {pd_}")
    check(out["decision"] == "replaced" and out["record"]["margins"]["incumbent"]["basis"] == "paired"
          and out["record"]["margins"]["incumbent"]["days"] == 40
          and abs(out["record"]["margins"]["incumbent"]["margin"] - small_sample_se(1.0, 40) * pd_["se"]) < 1e-12
          and out["record"]["margins"]["incumbent"]["se_factor"] == round(small_sample_se(1.0, 40), 4) == 1.013
          and t_cha["score"] - t_inc["score"] < t_cha["score_se"], f"a steady gain on shared days replaces: {out['reason']}")
    # the record and served_tuning carry the diagnostics, not the series
    check(not any(key in (out["record"][side] or {}) for side in ("challenger_tuning", "incumbent_tuning", "default_tuning") for key in ("day_keys", "day_values", "day_dates"))
          and "day_keys" not in out["served_tuning"] and out["record"]["challenger_tuning"]["score_se"] == t_cha["score_se"]
          and len(json.dumps(out["record"])) < 4000, "no per-day series in the record")
    # the other way round: a challenger whose days are its own (no shared luck) and that scores 0.05 above - inside the margin
    alone = with_series([(-1.0 if i % 2 else 1.0) + 0.05 for i in range(40)])
    out = challenge(FakeStudy(old + [FakeTrial(3, alone["score"], new[1].params, attrs={"tuning": alone})]), known, None, served, dse_, 10, "t",
                    se_margin=1.0, evaluate=scorer({"incumbent": t_inc["score"], "default": t_def["score"]}, diags))
    check(out["decision"] == "kept" and out["record"]["margins"]["incumbent"]["basis"] == "paired"
          and out["record"]["margins"]["incumbent"]["se"] > t_cha["score_se"], f"opposite luck: the difference is wide: {out['reason']}")
    # a reference without a series: unpaired, sqrt(se_c^2 + se_ref^2); without a standard error either: the challenger's own
    bare_inc = {"score": t_inc["score"], "score_se": t_inc["score_se"]}
    out = challenge(pair_study, known, None, served, dse_, 10, "t", se_margin=1.0,
                    evaluate=scorer({"incumbent": t_inc["score"], "default": t_def["score"]}, {"incumbent": bare_inc, "default": None}))
    check(out["decision"] == "kept" and out["record"]["margins"]["incumbent"]["basis"] == "unpaired" and out["record"]["margins"]["default"]["basis"] == "own"
          and abs(out["record"]["margins"]["incumbent"]["se"] - math.hypot(t_cha["score_se"], t_inc["score_se"])) < 1e-12,
          f"no series on the reference: unpaired: {out['record']['margins']}")
    # equal on every day (a positional tie-breaker apart): a difference without a spread measures nothing - never margin 0
    twin = dict(t_inc, score=t_inc["score"] + 0.0001)
    out = challenge(FakeStudy(old + [FakeTrial(3, twin["score"], new[1].params, attrs={"tuning": twin})]), known, None, served, dse_, 10, "t",
                    se_margin=1.0, evaluate=scorer({"incumbent": t_inc["score"], "default": t_def["score"]}, diags))
    check(out["decision"] == "kept" and out["record"]["margins"]["incumbent"]["basis"] == "unpaired", f"identical days: not margin 0: {out['record']['margins']}")
    # too few shared days (under PAIRED_MIN_SHARE of the shorter series): not paired
    check(paired_difference(t_cha, with_series(inc_days[:20], keys=range(125, 145))) is None and paired_difference(t_cha, None) is None
          and paired_difference(t_cha, {"day_keys": [1], "day_values": [1.0]}) is None, "paired needs shared days")
    # the short window (2026-12-22): the margin's standard errors are a distance on the normal scale; a standard error
    # estimated from d paired days makes it the Student-t value with the same tail. Exact tails for 1 and 2 degrees of
    # freedom, the table's 2.228 (97.5%, 10 df), and no change without a day count or on a long window
    check(abs(student_t_tail(2.0, 1) - (0.5 - math.atan(2.0) / math.pi)) < 1e-12 and abs(student_t_tail(3.0, 2) - (0.5 - 3.0 / (2.0 * math.sqrt(11.0)))) < 1e-12
          and abs(student_t_tail(2.228139, 10) - 0.025) < 1e-6 and student_t_tail(0.0, 5) == 0.5, "Student-t upper tail")
    check([round(small_sample_se(2.03, d), 2) for d in (3, 12, 84)] == [4.70, 2.30, 2.06] and small_sample_se(2.03, None) == 2.03
          and small_sample_se(2.03, 1) == 2.03 and small_sample_se(2.03, 5000) == 2.03 and small_sample_se(0.0, 10) == 0.0
          and abs(small_sample_se(1.959964, 11) - 2.228139) < 1e-5, f"small_sample_se: {[round(small_sample_se(2.03, d), 2) for d in (3, 12, 84)]}")
    # five shared days, a steady gain of 2.5 paired standard errors as the best of 4: over the plain 2.03, under the
    # 2.94 five days ask - kept (the plain rule replaced); the same gain on forty days (2.10) replaces
    def steady(days, gain_se, wobble=0.01):
        """(incumbent, challenger, their means): the same days, the challenger above by gain_se standard errors of the difference"""
        base = [1.0 if i % 2 else -1.0 for i in range(days)]
        noise = [wobble if i % 3 else -wobble for i in range(days)]
        mean = sum(noise) / days
        noise_se = math.sqrt(sum((v - mean) ** 2 for v in noise) / (days - 1) / days)
        above = [b + v - mean + gain_se * noise_se for b, v in zip(base, noise)]
        return with_series(base), with_series(above), sum(base) / days, sum(above) / days
    for days, expected in ((5, "kept"), (40, "replaced")):
        s_inc, s_cha, m_inc_, m_cha_ = steady(days, 2.5)
        # scored by their means here, so the gain is the planted one exactly
        out = challenge(FakeStudy(old + [FakeTrial(3, m_cha_, new[1].params, attrs={"tuning": s_cha})]), known, None, served, dse_, 10, "t",
                        se_margin=1.0, n_trials=4, evaluate=scorer({"incumbent": m_inc_, "default": m_inc_ - 5.0}, {"incumbent": s_inc, "default": None}))
        entry = out["record"]["margins"]["incumbent"]
        wide = small_sample_se(expected_max_normal(4) + 1.0, days)
        check(out["decision"] == expected and entry["basis"] == "paired" and entry["days"] == days and entry["se_factor"] == round(wide, 4)
              and abs(entry["margin"] - wide * entry["se"]) < 1e-12 and abs((m_cha_ - m_inc_) / entry["se"] - 2.5) < 1e-6
              and abs(out["record"]["margin_total_se"] - (expected_max_normal(4) + 1.0)) < 1e-4
              and f"{wide:.2f} x the paired standard error" in out["reason"],
              f"a gain of 2.5 paired SE on {days} days as the best of 4 -> {expected}: {out['reason']}")
    # the revert at revert_margin None: k SE of the paired difference default - incumbent, no selection term. The
    # default is a steady 0.03 above the incumbent on the same days (SE of the difference 0.002) and the challenger
    # (best of 8) is level with the default: it does not clear it, and the default is served back
    def2_days = [v + 0.03 + (0.02 if i % 4 == 0 else -0.01) for i, v in enumerate(day_effect)]
    t_def2 = with_series(def2_days)
    t_cha3 = with_series([v + 0.03 + (0.02 if i % 3 == 0 else -0.01) for i, v in enumerate(day_effect)])
    out = challenge(FakeStudy(old + [FakeTrial(3, t_cha3["score"], new[1].params, attrs={"tuning": t_cha3})]), known, None, served, dse_, 10, "t",
                    se_margin=1.0, n_trials=8, margin=0.0,
                    evaluate=scorer({"incumbent": t_inc["score"], "default": t_def2["score"]}, {"incumbent": t_inc, "default": t_def2}))
    between = paired_difference(t_def2, t_inc)
    check(out["decision"] == "reverted" and abs(out["record"]["revert_margin"] - small_sample_se(1.0, 40) * between["se"]) < 1e-12
          and out["record"]["revert_margin"] < out["record"]["margins"]["incumbent"]["margin"], f"revert on the references' own paired difference: {out['reason']}")

    # 0a3. in-sample and out-of-sample (2026-12-22, finding controls-eval-4). The record marks its scores in-sample and
    #      follows the install: a file from before this date has no record to count from, so the first run starts the
    #      count ("first seen") and gives no out-of-sample score; later runs score the incumbent's days dated after it
    def dated(first_day, n, values=None):
        from datetime import date, timedelta
        start = date.fromisoformat(first_day)
        return [(start + timedelta(days=i)).isoformat() for i in range(n)]
    file = dict(served, tuningGate={"Row": {"date": "2026-12-12T05:00:00+00:00", "decision": "kept", "incumbent": 0.9}})   # an older record
    win1 = with_series(inc_days, dates=dated("2026-11-01", 40))
    cha1 = with_series([v - 0.2 for v in inc_days], dates=dated("2026-11-01", 40))
    run1 = challenge(FakeStudy(old + [FakeTrial(3, cha1["score"], new[1].params, attrs={"tuning": cha1})]), known, None, file,
                     make_defaults(table, file), 10, "game_row", se_margin=1.0, revert_margin=0.0, row="Row",
                     evaluate=scorer({"incumbent": win1["score"], "default": t_def["score"]}, {"incumbent": win1, "default": dict(t_def, day_dates=dated("2026-11-01", 40))}))
    r1 = run1["record"]
    check(run1["decision"] == "kept" and r1["sample"] == "in-sample" and r1["servedScoreOos"] is None and run1["servedScoreOos"] is None
          and r1["installed"]["kind"] == "first seen" and r1["installed"]["date"] == r1["date"] and r1["installed"]["through_date"] == "2026-12-10"
          and r1["installed"]["through_key"] == 139 and r1["served_params"] == {"xEstimators": 10, "xDepth": 2, "m_use_5": True, "m_use_6": True}
          and r1["label"] == "game_row" and "not known" in r1["incumbent_oos"]["reason"] and "in-sample" in run1["summary"],
          f"first record: the count starts here: {r1['installed']} {r1['incumbent_oos']}")
    # four weeks on: the same parameters served, 15 scored draws dated after the install - not enough yet (20)
    r1_then = dict(r1, installed=dict(r1["installed"], date="2026-12-10T06:00:00+00:00"))    # the install, as if it was then
    def later(n_after, record=r1_then, served_now=None, **kwargs):
        days = dated("2026-12-11", n_after)                                                 # after the install's day
        window = dated("2026-11-21", 20) + days                                              # 20 older days + the new ones
        values = [1.0 if i % 2 else 0.0 for i in range(20)] + [0.5 + (0.25 if i % 2 else -0.25) for i in range(n_after)]
        inc = with_series(values, dates=window, keys=range(120, 140 + n_after))
        cha = with_series([v - 0.3 for v in values], dates=window, keys=range(120, 140 + n_after))
        now = dict(served_now or served, tuningGate={"Row": record})
        return challenge(FakeStudy(old + [FakeTrial(3, cha["score"], new[1].params, attrs={"tuning": cha})]), known, None, now,
                         make_defaults(table, now), 10, "game_row", se_margin=1.0, revert_margin=0.0,
                         evaluate=scorer({"incumbent": inc["score"], "default": inc["score"] - 1.0}, {"incumbent": inc, "default": None}), **kwargs), values[20:]
    run2, _ = later(15, row="Row")
    check(run2["decision"] == "kept" and run2["servedScoreOos"] is None and run2["record"]["incumbent_oos"]["days"] == 15
          and run2["record"]["incumbent_oos"]["basis"] == "dates" and "15 of the 20" in run2["record"]["incumbent_oos"]["reason"]
          and run2["record"]["installed"] == r1_then["installed"], f"15 draws after the install: not yet: {run2['record']['incumbent_oos']}")
    # 25 draws after it: the incumbent's score on those days alone (mean - 1 SE), found by the label without the row's name
    run3, after = later(25)
    mean_after = sum(after) / 25
    se_after = math.sqrt(sum((v - mean_after) ** 2 for v in after) / 24 / 25)
    oos = run3["record"]["incumbent_oos"]
    check(run3["decision"] == "kept" and abs(run3["servedScoreOos"] - (mean_after - se_after)) < 1e-12 and run3["record"]["servedScoreOos"] == run3["servedScoreOos"]
          and oos["days"] == 25 and oos["needed"] == OOS_MIN_DAYS == 20 and abs(oos["mean"] - mean_after) < 1e-12 and oos["kind"] == "first seen"
          and oos["since"] == "2026-12-10T06:00:00+00:00" and run3["served_score"] != run3["servedScoreOos"] and "out of sample: +" in run3["summary"],
          f"25 draws after the install: {oos}")
    # a draw dated the install's own day, or up to the newest draw the installing run scored, is not after it
    check(out_of_sample({"day_keys": [1, 2, 3], "day_values": [1.0, 2.0, 3.0], "day_dates": ["2026-12-10", "2026-12-11", "2026-12-12"]},
                        {"date": "2026-12-10T06:00:00+00:00", "through_date": "2026-12-11"}, needed=1)["days"] == 1, "strictly after the install")
    # a replacement installs: no out-of-sample score for what is served now, the old incumbent's stays in the record
    cha_days_ = dated("2026-11-21", 20) + dated("2026-12-11", 25)
    def replaced_run():
        values = [1.0 if i % 2 else 0.0 for i in range(20)] + [0.5 + (0.25 if i % 2 else -0.25) for i in range(25)]
        inc = with_series(values, dates=cha_days_, keys=range(120, 165))
        cha = with_series([v + 0.4 for v in values], dates=cha_days_, keys=range(120, 165))
        now = dict(served, tuningGate={"Row": r1_then})
        return challenge(FakeStudy(old + [FakeTrial(3, cha["score"], new[1].params, attrs={"tuning": cha})]), known, None, now,
                         make_defaults(table, now), 10, "game_row", se_margin=1.0, revert_margin=0.0, row="Row",
                         evaluate=scorer({"incumbent": inc["score"], "default": inc["score"] - 1.0}, {"incumbent": inc, "default": None}))
    run4 = replaced_run()
    check(run4["decision"] == "replaced" and run4["servedScoreOos"] is None and run4["record"]["servedScoreOos"] is None
          and run4["record"]["incumbent_oos"]["days"] == 25 and run4["record"]["incumbent_oos"]["score"] is not None
          and run4["record"]["installed"]["kind"] == "installed" and run4["record"]["installed"]["date"] == run4["record"]["date"]
          and run4["record"]["installed"]["through_date"] == "2027-01-04" and run4["record"]["served_params"] == new[1].params,
          f"replaced: the count restarts: {run4['record']['installed']}")
    # served parameters that are not the ones the last record left (a hand edit, an applied run, a reset): the count restarts
    run5, _ = later(25, served_now=dict(served, xDepth=7), row="Row")
    check(run5["decision"] == "kept" and run5["servedScoreOos"] is None and run5["record"]["installed"]["kind"] == "first seen"
          and run5["record"]["installed"]["date"] == run5["record"]["date"] and run5["record"]["served_params"]["xDepth"] == 7,
          f"changed outside the gate: counted from this record: {run5['record']['installed']}")
    # a run without a scored trial decides nothing and keeps the install the next run counts from
    idle_file = dict(served, tuningGate={"Row": r1_then})
    idle = challenge(FakeStudy(old + [new[2]]), known, None, idle_file, make_defaults(table, idle_file), 10, "game_row", se_margin=1.0, row="Row", evaluate=scorer({}))
    check(idle["record"]["installed"] == r1_then["installed"] and idle["record"]["served_params"] == r1_then["served_params"]
          and idle["servedScoreOos"] is None and idle["record"]["sample"] == "in-sample", f"no trial: the install is carried: {idle['record']}")
    run6, _ = later(25, record=idle["record"], row="Row")
    check(run6["servedScoreOos"] is not None and run6["record"]["incumbent_oos"]["days"] == 25, "counted through a run without a trial")
    # the figure a vote weight reads (served_score_oos): the record's, while the file still serves the parameters it
    # was measured on - not after an applied run or a hand edit, not from a record without one
    after3 = dict(served, tuningGate={"Row": run3["record"]})
    check(served_score_oos(after3, "Row") == run3["servedScoreOos"] and served_score_oos(dict(after3, xDepth=9), "Row") is None
          and served_score_oos(dict(served, tuningGate={"Row": run2["record"]}), "Row") is None and served_score_oos(file, "Row") is None
          and served_score_oos(after3, "Other") is None and served_score_oos({}, "Row") is None, "served_score_oos follows the served parameters")
    # two records with the same label, or none: no record to follow without the row's name
    check(previous_record({"tuningGate": {"A": {"label": "x"}, "B": {"label": "x"}}}, None, "x") is None
          and previous_record({"tuningGate": {"A": {"label": "x"}}}, None, "x") == {"label": "x"}
          and previous_record({"tuningGate": {"A": {"label": "x"}}}, "B", "x") is None and previous_record({}, "A", "x") is None, "previous_record")
    # no dates in the series: counted by the rows' index beyond the newest the installing run scored
    by_index = {"day_keys": list(range(130, 160)), "day_values": [float(i % 3) for i in range(30)]}
    got = out_of_sample(by_index, {"date": "2026-12-10T06:00:00+00:00", "kind": "installed", "through_key": 139, "through_date": None})
    check(got["basis"] == "index" and got["days"] == 20 and got["score"] is not None, f"by index: {got}")
    got = out_of_sample(by_index, {"date": "2026-12-10T06:00:00+00:00", "kind": "installed", "through_key": 400, "through_date": None})
    check(got["score"] is None and "moved back" in got["reason"], f"an index that moved back is not counted: {got}")
    check(out_of_sample({"score": 1.0}, {"date": "2026-12-10T06:00:00+00:00"})["reason"] == "no per-day series in the score"
          and "no dates" in out_of_sample(by_index, {"date": "2026-12-10T06:00:00+00:00", "through_key": None})["reason"], "nothing to count with")
    json.dumps(run3["record"])
    json.dumps(run4["record"])

    # 0b. the revert's own margin (27 Oct 2026). The challenger (-0.4, SE 0.05) does not clear the incumbent (-0.45) by
    #     one SE, and the default (-0.43) scores above the incumbent by less than one: with the challenger's margin
    #     (revert_margin None, boosting and quantum) that is kept; with revert_margin 0 the default is served back
    dse = make_defaults(table, served)
    out = challenge(se_study, known, None, served, dse, 10, "t", evaluate=scorer({"incumbent": -0.45, "default": -0.43}), se_margin=1.0)
    check(out["decision"] == "kept" and out["record"]["revert_margin"] == 0.05, f"revert at the challenger's margin -> kept: {out['reason']}")
    out = challenge(se_study, known, None, served, dse, 10, "t", evaluate=scorer({"incumbent": -0.45, "default": -0.43}), se_margin=1.0, revert_margin=0.0)
    check(out["decision"] == "reverted" and out["served_score"] == -0.43 and out["record"]["revert_margin"] == 0.0
          and "scores above incumbent -0.4500 (no margin: the default is not picked from trials)" in out["reason"], f"revert_margin 0 -> reverted: {out['reason']}")
    check(out["params"] == {"xEstimators": 100, "xDepth": 3, "m_use_5": True, "m_use_6": False}, f"the defaults are written: {out['params']}")
    # ... also when the challenger clears the default but not the incumbent, whose own margin is the wider one
    #     (2026-12-23): incumbent -0.45 (SE 0.1: margin 0.112) < default -0.43 (SE 0.01: 0.051) < challenger -0.37
    wide, narrow = {"score": -0.45, "score_se": 0.1}, {"score": -0.43, "score_se": 0.01}
    above = FakeStudy([FakeTrial(3, -0.37, {"xEstimators": 50, "xDepth": 4}, attrs={"tuning": {"score": -0.37, "score_se": 0.05}})])
    out = challenge(above, set(), None, served, dse, 10, "t", se_margin=1.0, revert_margin=0.0,
                    evaluate=lambda params, role: (-0.45, wide) if role == "incumbent" else (-0.43, narrow))
    check(-0.37 > -0.43 + out["record"]["margins"]["default"]["margin"] and -0.37 < -0.45 + out["record"]["margins"]["incumbent"]["margin"]
          and out["decision"] == "reverted" and out["served_score"] == -0.43 and "does not clear the incumbent by its margin" in out["reason"],
          f"the lowest of the three is not kept served: {out['decision']}: {out['reason']}")
    # ... a default that only ties the incumbent never reverts it, margin or not; the challenger still needs its margin
    out = challenge(se_study, known, None, served, dse, 10, "t", evaluate=scorer({"incumbent": -0.45, "default": -0.45}), se_margin=1.0, revert_margin=0.0)
    check(out["decision"] == "kept", f"default tying the incumbent -> kept: {out['reason']}")
    out = challenge(se_study, known, None, served, dse, 10, "t", evaluate=scorer({"incumbent": -0.47, "default": -0.9}), se_margin=1.0, revert_margin=0.0)
    check(out["decision"] == "replaced", f"the challenger's own margin is unchanged by revert_margin: {out['reason']}")

    # 0c. fail closed (27 Oct 2026): asked for a margin in standard errors, a challenger without one (None: a one-day
    #     score; 0: no spread) is never written - the references are still scored and recorded; since 30 Oct 2026 the
    #     default still reverts an incumbent it beats (that comparison does not involve the challenger)
    for no_se in (None, 0.0):
        bare = FakeStudy(old + [new[0], FakeTrial(3, -0.4, new[1].params, attrs={"tuning": dict(new[1].user_attrs["tuning"], score_se=no_se)}), new[2]])
        out = challenge(bare, known, None, served, dse, 10, "t", evaluate=scorer({"incumbent": -1.0, "default": -1.2}), se_margin=1.0, revert_margin=0.0)
        check(out["decision"] == "kept" and out["params"] is None and out["reason"].startswith("no standard error - kept")
              and out["incumbent"] == -1.0 and out["default"] == -1.2 and out["served_score"] == -1.0, f"score_se {no_se!r} -> kept: {out['reason']}")
        out = challenge(bare, known, None, served, dse, 10, "t", evaluate=scorer({"incumbent": -1.0, "default": -0.2}), se_margin=1.0, revert_margin=0.0)
        check(out["decision"] == "reverted" and out["served_score"] == -0.2 and "has no standard error and is not written" in out["reason"],
              f"score_se {no_se!r}, the default beats the incumbent -> reverted: {out['reason']}")
        out = challenge(bare, known, None, served, dse, 10, "t", evaluate=scorer({"incumbent": -1.0, "default": -1.0}), se_margin=1.0, revert_margin=0.0)
        check(out["decision"] == "kept", f"score_se {no_se!r}, a default tying the incumbent -> kept: {out['reason']}")
        out = challenge(bare, known, None, served, dse, 10, "t", evaluate=scorer({"incumbent": -1.0, "default": -0.9}))
        check(out["decision"] == "replaced", f"score_se {no_se!r} without se_margin: any gain, as before")
        out = challenge(bare, known, None, served, dse, 10, "t", enabled=False, evaluate=scorer({}), se_margin=1.0)
        check(out["replace"], f"score_se {no_se!r}, gate disabled: written as the disabled gate always writes")

    # 0d. served_tuning: the diagnostics of what is served after the decision (the RL position sit-out reads its
    #     score_se and mean size); None on a run without a scored trial
    dg = {"incumbent": {"score": -0.45, "score_se": 0.02, "mean_size": 0.3}, "default": {"score": -0.43, "score_se": 0.04, "mean_size": 0.2}}
    out = challenge(se_study, known, None, served, dse, 10, "t", evaluate=scorer({"incumbent": -0.45, "default": -0.43}, dg), se_margin=1.0)
    check(out["decision"] == "kept" and out["served_tuning"] == dg["incumbent"] and out["served_tuning"] is not out["record"]["incumbent_tuning"], f"kept -> the incumbent's: {out['served_tuning']}")
    out = challenge(se_study, known, None, served, dse, 10, "t", evaluate=scorer({"incumbent": -0.45, "default": -0.43}, dg), se_margin=1.0, revert_margin=0.0)
    check(out["decision"] == "reverted" and out["served_tuning"] == dg["default"], f"reverted -> the default's: {out['served_tuning']}")
    out = challenge(se_study, known, None, served, dse, 10, "t", evaluate=scorer({"incumbent": -0.6, "default": -0.9}, dg), se_margin=1.0)
    check(out["decision"] == "replaced" and out["served_tuning"]["score"] == -0.4 and out["served_tuning"]["score_se"] == 0.05, f"replaced -> the challenger's: {out['served_tuning']}")
    out = challenge(FakeStudy(old + [new[2]]), known, None, served, dse, 10, "t", evaluate=scorer({}), se_margin=1.0)
    check(out["served_tuning"] is None and out["record"]["margin_se"] == 1.0, "no scored trial: nothing served is described")
    calls.clear()

    # 1. the challenger is this run's best COMPLETED trial, not the study's all-time best
    out = challenge(study, known, None, served, make_defaults(table, served), 10, "t",
                    evaluate=scorer({"incumbent": -1.0, "default": -0.9}))
    check(out["trial"] == 3 and out["challenger"] == -0.4, f"challenger should be trial 3: {out['trial']}")
    check(out["replace"] and out["params"] == new[1].params, "beats both -> replaced with trial 3's params")
    check(out["served_score"] == -0.4 and out["record"]["decision"] == "replaced", "served score is the challenger's")
    check(out["record"]["study_best"] == 5.0 and out["record"]["challenger_tuning"]["days"] == 90, "record carries context")
    # which tuner wrote it: the running script by default (here this file, run as python3 -m src.TuningGate), or as given
    check(out["record"]["tuner"] == _caller_script() and _caller_script() in ("TuningGate", None), f"the record names its script: {out['record']['tuner']}")
    named = challenge(study, known, None, served, make_defaults(table, served), 10, "t", tuner="HyperoptBoost",
                      evaluate=scorer({"incumbent": -1.0, "default": -0.9}))
    check(named["record"]["tuner"] == "HyperoptBoost", f"an explicit tuner is recorded as given: {named['record']['tuner']}")
    calls.clear()
    out = challenge(study, known, None, served, make_defaults(table, served), 10, "t",
                    evaluate=scorer({"incumbent": -1.0, "default": -0.9}))
    # incumbent = served values, default = table + global keno flags
    roles = dict(calls)
    check(roles["incumbent"] == {"xEstimators": 10, "xDepth": 2, "m_use_5": True, "m_use_6": True}, roles["incumbent"])
    check(roles["default"] == {"xEstimators": 100, "xDepth": 3, "m_use_5": True, "m_use_6": False}, roles["default"])

    # 2. a better incumbent blocks - and its diagnostics are recorded next to the challenger's
    inc_diag = {"score": -0.3, "kind": "capped_profit", "days": 90, "bets": 180, "profit_per_bet": 4.1, "lucky_strikes": 1}
    out = challenge(study, known, None, served, make_defaults(table, served), 10, "t",
                    evaluate=scorer({"incumbent": -0.3, "default": -0.9}, {"incumbent": inc_diag, "default": None}))
    check(not out["replace"] and out["params"] is None and out["served_score"] == -0.3, "incumbent blocks")
    check("does not beat incumbent" in out["reason"], out["reason"])
    check(out["record"]["incumbent_tuning"] == inc_diag and out["record"]["challenger_tuning"]["days"] == 90
          and out["record"]["default_tuning"] is None, "each side's diagnostics are recorded")
    check("1 lucky strike" in out["summary"], out["summary"])

    # 3. a better default blocks even when the incumbent is worse
    out = challenge(study, known, None, served, make_defaults(table, served), 10, "t",
                    evaluate=scorer({"incumbent": -1.0, "default": -0.2}))
    check(not out["replace"] and "default" in out["reason"], "default blocks")

    # 3b. the untuned default beats both -> the defaults are written back
    out = challenge(study, known, None, served, make_defaults(table, served), 10, "t",
                    evaluate=scorer({"incumbent": -1.0, "default": -0.2}))
    check(out["decision"] == "reverted" and out["reverted"] and not out["replace"], f"default wins -> reverted: {out['decision']}")
    check(out["params"] == {"xEstimators": 100, "xDepth": 3, "m_use_5": True, "m_use_6": False}, f"defaults written: {out['params']}")
    check(out["served_score"] == -0.2 and out["record"]["decision"] == "reverted" and "REVERTED" in out["summary"], out["summary"])
    # a tie with the challenger, both above the incumbent: the default is served (until 13 Oct 2026 the weaker
    # incumbent was kept); a tie that does not beat the incumbent keeps it; an untuned row cannot revert
    out = challenge(study, known, None, served, make_defaults(table, served), 10, "t",
                    evaluate=scorer({"incumbent": -1.0, "default": -0.4}))
    check(out["decision"] == "reverted" and out["params"] == {"xEstimators": 100, "xDepth": 3, "m_use_5": True, "m_use_6": False}
          and out["served_score"] == -0.4, f"default tying the challenger above the incumbent -> reverted: {out['decision']}")
    check("ties challenger" in out["reason"] and "beats incumbent" in out["reason"], out["reason"])
    out = challenge(study, known, None, served, make_defaults(table, served), 10, "t",
                    evaluate=scorer({"incumbent": -0.4, "default": -0.4}))
    check(out["decision"] == "kept" and out["params"] is None, f"a three-way tie keeps the incumbent: {out['decision']}")
    out = challenge(study, known, None, {"use_5": True}, make_defaults(table, {"use_5": True}), 10, "t",
                    evaluate=scorer({"incumbent": -0.1}))
    check(out["decision"] == "kept", f"untuned row: incumbent is the default, nothing to revert to: {out['decision']}")
    # default beats the challenger while the incumbent is unscored -> reverted too
    out = challenge(study, known, None, served, make_defaults(table, served), 10, "t",
                    evaluate=scorer({"incumbent": None, "default": -0.2}))
    check(out["decision"] == "reverted" and "incumbent unscored" in out["reason"], out["reason"])

    # 4. an unscorable reference cannot block
    out = challenge(study, known, None, served, make_defaults(table, served), 10, "t",
                    evaluate=scorer({"incumbent": None, "default": -0.9}))
    check(out["replace"] and out["incumbent"] is None, "unscored incumbent cannot block")
    out = challenge(study, known, None, served, make_defaults(table, served), 10, "t", evaluate=scorer({}))
    check(out["replace"] and "no reference could be scored" in out["reason"], out["reason"])

    # 5. untuned strategy: incumbent == default, scored once
    calls.clear()
    out = challenge(study, known, None, {"use_5": True}, make_defaults(table, {"use_5": True}), 10, "t",
                    evaluate=scorer({"incumbent": -0.5}))
    check([r for r, _ in calls] == ["incumbent"], f"one reference for an untuned strategy: {calls}")
    check(out["default"] == -0.5 and out["replace"] and "untuned" in out["reason"], out["reason"])
    check(calls[0][1] == {"xEstimators": 100, "xDepth": 3, "m_use_5": True, "m_use_6": True}, calls[0][1])

    # 6. margin
    out = challenge(study, known, None, served, make_defaults(table, served), 10, "t", margin=0.5,
                    evaluate=scorer({"incumbent": -0.7, "default": -0.9}))
    check(not out["replace"] and "by 0.5" in out["reason"], out["reason"])

    # 7. nothing completed this run
    out = challenge(FakeStudy(old + [new[2]]), known, None, served, make_defaults(table, served), 10, "t",
                    evaluate=scorer({}))
    check(not out["replace"] and out["params"] is None and out["trial"] is None
          and out["record"]["decision"] == "kept", "no new trial -> kept")
    check("tuner" in out["record"], "a record without a scored trial still names its tuner")

    # 7b. the lockbox days the objective withheld are recorded (26 Oct 2026), also when nothing was scored this run;
    #     an older caller that does not pass them gets no key rather than a misleading 0
    out = challenge(study, known, None, served, make_defaults(table, served), 10, "t", window_days=90, lockbox_withheld=22,
                    evaluate=scorer({"incumbent": -1.0, "default": -0.9}))
    check(out["record"]["lockbox_days_withheld"] == 22 and out["record"]["window_days"] == 90, f"withheld days recorded: {out['record']}")
    out = challenge(FakeStudy(old + [new[2]]), known, None, served, make_defaults(table, served), 10, "t", lockbox_withheld=0,
                    evaluate=scorer({}))
    check(out["record"].get("lockbox_days_withheld") == 0 and out["record"]["decision"] == "kept", "recorded without a scored trial too")
    out = challenge(study, known, None, served, make_defaults(table, served), 10, "t", evaluate=scorer({"incumbent": -1.0}))
    check("lockbox_days_withheld" not in out["record"], "no count given, no key")

    # 8. gate disabled
    calls.clear()
    out = challenge(study, known, None, served, make_defaults(table, served), 10, "t", enabled=False,
                    evaluate=scorer({}))
    check(out["replace"] and not calls and out["incumbent"] is None, "disabled: write this run's best, score nothing")

    # 8b. a run whose only completed trial is -inf (a Keno mask that selected no
    # subset, an all-error backtest) writes nothing - gate on or off, references or not
    inf_only = FakeStudy(old + [FakeTrial(5, float("-inf"), {"xEstimators": 7, "xDepth": 9, "m_use_5": False, "m_use_6": False})])
    for enabled in (False, True):
        out = challenge(inf_only, known, None, served, make_defaults(table, served), 10, "t", enabled=enabled,
                        evaluate=scorer({}))
        check(not out["replace"] and out["params"] is None and out["trial"] is None
              and "no finitely scored trial" in out["reason"], f"-inf-only run, enabled={enabled}: {out['reason']}")

    # 9. a parameter with neither served value nor default
    out = challenge(study, known, None, served, make_defaults({"xEstimators": 100}, served), 10, "t",
                    evaluate=scorer({"incumbent": -1.0}))
    check(out["incumbent"] == -1.0 and out["default"] is None and "xDepth" in out["reason"], out["reason"])

    # decide() on its own
    check(decide(1.0, 0.5) == (True, "challenger +1.0000 beats incumbent +0.5000"), decide(1.0, 0.5))
    check(decide(0.5, 0.5)[0] is False, "equal does not replace")
    check(decide(None, 0.5) == (False, "no scored challenger"), "no challenger")
    check(decide(1.0, None, None)[0] is True, "nothing scorable -> replace")
    check(decide(float("-inf"), -3.0)[0] is False, "a -inf challenger never replaces a scored incumbent")
    check(decide(float("-inf"), None, None)[0] is False, "a -inf challenger is never written, even with nothing scorable")
    check(decide(float("nan"), None, None)[0] is False, "a NaN challenger is never written")

    # the decision record and summary survive JSON, also with non-finite scores
    json.dumps(out["record"])
    try:
        from src.TuningScore import score_rows as _score_rows
    except ImportError:
        from TuningScore import score_rows as _score_rows
    stored = attrs_for_trial(_score_rows([{"index": 0, "m_error": "boom"}], "m", payout=True))
    out = challenge(FakeStudy([FakeTrial(9, -2.0, {"xEstimators": 5, "xDepth": 1}, attrs={"tuning": stored})]), set(), None,
                    {}, make_defaults(table, {}), 10, "t", evaluate=scorer({"incumbent": float("-inf")}))
    check(out["replace"] and out["served_score"] == -2.0 and out["record"]["incumbent"] is None
          and "-Infinity" not in json.dumps(out["record"]), "non-finite scores never reach the JSON file")
    check("score -inf" in out["summary"], "a stored all-error diagnostics block describes instead of raising")
    check("KEPT" in out["summary"] or "REPLACED" in out["summary"], out["summary"])

    # 10. The rule measured (2026-12-22, finding controls-eval-3), through challenge() itself. Worthless candidates on
    #      lotto's scale: 83 scored draws, every candidate, the incumbent and the default hold a random 6-of-45 ticket
    #      per draw (hits are hypergeometric; on a share of the draws a candidate plays the incumbent's ticket, so its
    #      luck is partly shared), the gate as the statistical tuner calls it (se_margin 1, revert_margin 0). Nothing
    #      here is better than anything else, so every replacement is selection alone: at or under about 2% with the
    #      margin of this date; the rule until then (one standard error of the challenger's own score) replaced in
    #      20-55%. Then one candidate that IS better by a planted amount per draw: how often it gets through.
    import numpy as np
    rng = np.random.default_rng(20261222)
    DAYS = 83
    sim_served = {"knob": 3}
    sim_defaults = make_defaults({"knob": 1}, sim_served)
    day_keys = list(range(DAYS))

    def tuned(values):
        days = len(values)
        spread = float(values.std(ddof=1))
        se = spread / math.sqrt(days)
        # a score without a spread (a short window of equal hits) has no standard error, as TuningScore gives it
        return {"score": float(values.mean()) - se, "kind": "hits", "days": days, "score_se": se if spread > 0 else None,
                "day_keys": day_keys[:days], "day_values": values.tolist()}

    def simulate(n, share, runs, plant=0.0, unit="difference", days=DAYS):
        """Shares of the runs: replaced, replaced by the rule until 2026-12-22, replaced with the planted trial as challenger."""
        replaced = old_rule = planted = 0
        for _ in range(runs):
            hits = rng.hypergeometric(6, 39, 6, size=(n + 2, days)).astype(float)
            same = rng.random((n + 1, days)) < share                     # the default and the candidates, against the incumbent
            hits[1:] = np.where(same, hits[0], hits[1:])
            if plant:
                # the planted candidate (trial 0) gains `plant` standard errors per run: of its paired difference
                # against the incumbent, or of its own score
                spread = (hits[2] - hits[0]).std(ddof=1) if unit == "difference" else hits[2].std(ddof=1)
                hits[2] = hits[2] + plant * spread / math.sqrt(days)
            incumbent, default, candidates = tuned(hits[0]), tuned(hits[1]), [tuned(h) for h in hits[2:]]
            trials = [FakeTrial(i, c["score"], {"knob": 10 + i}, attrs={"tuning": c}) for i, c in enumerate(candidates)]
            references = {"incumbent": (incumbent["score"], incumbent), "default": (default["score"], default)}
            result = challenge(FakeStudy(trials), set(), None, sim_served, sim_defaults, 10, "sim", se_margin=1.0, revert_margin=0.0,
                               evaluate=lambda params, role: references[role])
            replaced += result["decision"] == "replaced"
            planted += result["decision"] == "replaced" and result["trial"] == 0
            top = max(candidates, key=lambda c: c["score"])
            old_rule += bool(top["score_se"]) and decide(top["score"], incumbent["score"], default["score"], margin=top["score_se"])[0]
        return replaced / runs, old_rule / runs, planted / runs

    noise_lines = []
    for share in (0.0, 0.5):
        for n in (4, 8, 15):
            now_rate, old_rate, _ = simulate(n, share, 1000)
            noise_lines.append(f"    best of {n:2d} worthless trials, {share:.0%} of the draws on the incumbent's ticket: replaced {now_rate:.1%}"
                               f" (one SE of the challenger's own score, the rule until 2026-12-22: {old_rate:.1%})")
            check(now_rate <= 0.03, f"worthless trials, N={n}, shared {share}: replaced {now_rate:.1%} - over the ~2% the margin is meant to hold")
            check(old_rate >= 0.15, f"worthless trials, N={n}, shared {share}: the old rule replaced only {old_rate:.1%}?")
    # The short window: the same worthless trials on 5 and on 12 scored draws. With the plain (selection + k) standard
    # errors these replaced in 4-5% and 1-3% of runs (3-10% on normal scores of 3 to 8 days); with the margin widened
    # for the days the difference was measured on (small_sample_se) they stay under the same line
    short_lines = []
    for short_days in (5, 12):
        rates = []
        for n in (4, 8, 15):
            now_rate, _, _ = simulate(n, 0.0, 1000, days=short_days)
            rates.append(now_rate)
            check(now_rate <= 0.03, f"worthless trials on {short_days} scored draws, N={n}: replaced {now_rate:.1%}")
        short_lines.append(f"    {short_days:2d} scored draws: replaced " + " / ".join(f"{r:.1%}" for r in rates) + " for N = 4 / 8 / 15")
    power_lines = []
    # What the margin costs: an improvement of 2 standard errors of the paired difference is NOT through most of the
    # time (it cannot be: the bar is expected_max_normal(N) + 1, above 2 from N = 4 on) - it takes about 4, or 2 of
    # the challenger's own score when nine draws in ten are played alike (the paired difference is then that narrow).
    # The floor asserted (half the runs, at every N) is under the measured rates by an allowance for 600 runs, not a target.
    for plant, unit, share, floor_rate in ((2.0, "difference", 0.5, None), (3.0, "difference", 0.5, None), (4.0, "difference", 0.5, 0.5),
                                           (2.0, "own", 0.9, 0.5)):
        rates = []
        for n in (4, 8, 15):
            _, _, through_rate = simulate(n, share, 600, plant=plant, unit=unit)
            rates.append(through_rate)
            if floor_rate is not None:
                check(through_rate >= floor_rate, f"a planted {plant:g} SE ({unit}), N={n}: through only {through_rate:.1%}")
        what = "of the paired difference" if unit == "difference" else "of the challenger's own score"
        power_lines.append(f"    a real improvement of {plant:g} SE {what} ({share:.0%} of the draws shared): through in "
                           + " / ".join(f"{r:.0%}" for r in rates) + " of runs for N = 4 / 8 / 15")

    for message in failures:
        print("FAIL:", message)
    print(f"TuningGate self-check: {'ok' if not failures else f'{len(failures)} failure(s)'}")
    print("  the margin of 2026-12-22 on worthless trials (83 scored draws, 1000 runs each):")
    print("\n".join(noise_lines))
    print("  on a short window (1000 runs each; the margin widened to the Student-t value for the paired days):")
    print("\n".join(short_lines))
    print("  and on one trial that is really better (600 runs each):")
    print("\n".join(power_lines))
    raise SystemExit(1 if failures else 0)
