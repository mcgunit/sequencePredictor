"""
Turning a continuous quantile forecast into a distribution over the discrete
labels of a game - the one place where a naive implementation invents signal,
so both foundation-model workers (chronos_forecast.py, timesfm_forecast.py)
share this single implementation.

Binning each quantile sample to its nearest label piles mass at the ends of
the range. Instead the quantile curve is read as an empirical CDF and each
label gets the mass between its half-open bounds [label - 0.5, label + 0.5].

THE TAILS ARE THE TRAP, and how they are handled depends on how coarse the
model's grid is. A quantile curve says nothing below its lowest level or
above its highest, so the mass outside has to go somewhere. Dumping it on
the first and last label - the obvious choice - is nearly harmless for
Chronos-2, whose outermost levels are 0.01 and 0.99 (measured 2026-09-21:
0.005 of mass per side, no argmax changed), and catastrophic for TimesFM-3,
which publishes only the nine deciles: it put a flat 0.100 on the lowest
label of every series, which made label 1 the argmax of four lotto positions
purely as an artefact.

So the curve is anchored at the bounds of the game's own support instead:
the points (first label - 0.5, 0.0) and (last label + 0.5, 1.0) are added to
it, and the interpolation spreads each tail uniformly over the stretch
between the outermost quantile and that bound. Uniform is the maximum-
entropy choice given the only thing the model actually told us about the
tail - how much mass is in it - and it invents no peak.

Measured on 2026-09-21: a grid of 199 in-range levels gives the same
distribution to three decimals as Chronos-2's own 21 native levels, so the
fine grid is interpolation, not resolution. Whatever a model publishes is
what it is read at; nothing here manufactures precision.

WHAT THIS READ IS FOR, AND WHAT IT IS NOT FOR (decision of 2026-12-22). The
read above assumes the labels are ORDINAL: a value between two labels means
something. That holds for one kind of series only - a position of a sorted
set game, which is an order statistic. A digit of pick3 or Joker+, a return
bin of a market game or a lone special number is a CATEGORY: read through
this curve, the ticket was an artefact of the read-out. Both models keep
their quantiles inside the data range, so the curve is compressed near both
ends while the first and the last label own a full unit cell: on fair
digits Chronos-2 put its largest mass on 1 or 8 (146 of 150 slot forecasts
in {0, 1, 8, 9}; every production pick3 pick of 10 Oct - 21 Dec 2026 was one
of those four), TimesFM-3 on 3, 4 or 9, and a digit planted at 30% was read
as its neighbour (digit 7: found on 3 of 24). Dividing the masses by a
fair-reference read-out did not repair it (measured the same day).

A category is therefore read through INDICATOR series instead: for every
label the 0/1 series "the value was this label", forecast like any other
series, and quantile_mean() below turns each forecast into the expected
value of the indicator, i.e. the label's probability. Every label is read
by the same rule, so no label is favoured by where it sits in the range.
src/FoundationModel.py decides which read a game gets.
"""

import numpy as np


def label_probabilities(quantile_values, quantile_levels, labels):
    """
    Probability per label from one position's quantile curve.

    quantile_values must be non-decreasing (they come from the models that
    way); ties are handled by the interpolation below, which reads the curve
    as the inverse CDF and evaluates F at each label boundary.
    """
    lo, hi = float(labels[0]), float(labels[-1])
    floor, ceiling = lo - 0.5, hi + 0.5
    # The game's support is bounded, so a forecast below the lowest or above
    # the highest label is out-of-range mass that belongs inside: clip it in
    # before it is read, rather than letting it stretch the curve.
    # Sorted, not merely assumed sorted: np.interp needs an increasing x and
    # silently returns nonsense otherwise, and quantile crossing is a known
    # artefact of these models (Chronos-2 even has a fix_quantile_crossing
    # option that is off by default). Clipping is monotone, so the order of
    # the two operations does not matter.
    values = np.sort(np.clip(np.asarray(quantile_values, dtype=float), floor, ceiling))
    levels = np.asarray(quantile_levels, dtype=float)

    # F(x) by interpolating the inverse CDF, anchored at (floor, 0) and
    # (ceiling, 1) - see the header: that anchoring is what spreads each tail
    # over its stretch instead of spiking the edge label.
    xs = np.concatenate(([floor], values, [ceiling]))
    ys = np.concatenate(([0.0], levels, [1.0]))

    def cdf(x):
        return float(np.interp(x, xs, ys, left=0.0, right=1.0))

    masses = []
    for label in labels:
        left = max(floor, label - 0.5)
        right = min(ceiling, label + 0.5)
        masses.append(max(0.0, cdf(right) - cdf(left)))

    masses = np.asarray(masses, dtype=float)
    # Safety net for a degenerate curve (every quantile identical, so the
    # anchors carry everything): whatever the loop above did not account for
    # still has to land on a label rather than vanish.
    masses[0] += max(0.0, cdf(floor))
    masses[-1] += max(0.0, 1.0 - cdf(ceiling))

    total = masses.sum()
    if total <= 0:
        masses = np.full(len(labels), 1.0 / len(labels))   # no information -> uniform
    else:
        masses = masses / total
    return {str(int(label)): float(round(mass, 6)) for label, mass in zip(labels, masses)}


def levels_within(count, low, high):
    """
    `count` evenly spaced quantile levels inside [low, high] - the range the
    model was actually trained on. Asking outside it buys nothing: the
    libraries clamp to their nearest trained level and warn.
    """
    count = max(2, int(count))
    return [round(low + i * (high - low) / (count - 1), 6) for i in range(count)]


def quantile_mean(quantile_values, quantile_levels, low=0.0, high=1.0):
    """
    The expected value of one forecast, from its quantile curve: the integral
    of the curve over the levels 0..1 (E[X] is the area under the inverse
    CDF), each value first clipped to [low, high] - the bounds of what the
    series can be, 0 and 1 for an indicator series.

    Neither library publishes a mean: what Chronos-2 and TimesFM-3 return as
    the point forecast is the median, which is 0 for every indicator whose
    label comes up less than half the time.

    THE TAILS, as in label_probabilities above: the curve is anchored at
    (level 0, low) and (level 1, high) and read straight between an anchor
    and the outermost published level. For an indicator that is not an
    assumption about the model: a 0/1 series that holds both values has a
    quantile curve that starts at 0 and ends at 1 (the caller answers a
    constant series itself and never sends it here). It matters for
    TimesFM-3, whose highest level is 0.9: a label that comes up one draw in
    ten has its whole step from 0 to 1 at or above that level, and a curve
    read flat beyond it gave such a label a mean of almost nothing (measured
    2026-12-22 on fair digits: lowest normalized probability 0.0003 read
    flat, 0.046 anchored; log score -2.39 against -2.33, uniform -2.30; a
    digit planted at 30% read as 0.38 flat and 0.27 anchored). Chronos-2
    publishes up to 0.99 and reads the same either way (-2.36).

    The same rule for every series, so the bias it leaves (ten fair digit
    indicators sum to about 0.75 with Chronos-2, not 1) is the same for every
    label and goes away when the caller normalizes over the labels of a slot.
    """
    values = np.sort(np.clip(np.asarray(quantile_values, dtype=float), low, high))
    levels = np.asarray(quantile_levels, dtype=float)
    if values.size == 0 or values.size != levels.size:
        raise ValueError(f"{values.size} quantile values for {levels.size} levels")
    xs = np.concatenate(([0.0], levels, [1.0]))
    ys = np.concatenate(([float(low)], values, [float(high)]))
    # The trapezoid rule by hand: numpy renamed its own between the 1.26 of
    # the pipeline and the 2.x of the workers.
    return float(np.sum((xs[1:] - xs[:-1]) * (ys[1:] + ys[:-1]) / 2.0))


def _self_check():
    """
    python3 src/foundation/quantile_labels.py

    The two reads on curves whose answer is known, no model needed.
    """
    levels = levels_within(199, 0.01, 0.99)

    # 1. quantile_mean: a Bernoulli(p) indicator has the curve 0 below level 1 - p and 1 above it, and its mean is p.
    for p in (0.05, 0.1, 0.3, 0.5, 0.9):
        curve = [1.0 if level > 1 - p else 0.0 for level in levels]
        assert abs(quantile_mean(curve, levels) - p) < 0.01, (p, quantile_mean(curve, levels))
    # out-of-range forecasts are clipped to what an indicator can be, and the order of the values does not matter
    assert quantile_mean([-0.4] * 100 + [1.7] * 99, levels) == quantile_mean([1.7] * 99 + [-0.4] * 100, levels)
    assert 0.0 <= quantile_mean([-0.4] * 100 + [1.7] * 99, levels) <= 1.0
    # the tails are anchored at the bounds: half of what lies beyond the outermost level, 0.005 with levels to 0.99
    assert abs(quantile_mean([0.0] * 199, levels) - 0.005) < 1e-9 and abs(quantile_mean([1.0] * 199, levels) - 0.995) < 1e-9
    # the nine deciles of TimesFM-3: a label whose step lies beyond the top decile still gets a mean (0.05), and the
    # mean moves with the curve
    deciles = [round((i + 1) / 10, 6) for i in range(9)]
    assert abs(quantile_mean([0] * 9, deciles) - 0.05) < 1e-9
    assert abs(quantile_mean([0, 0, 0, 0, 0, 0, 0, 0, 1], deciles) - 0.15) < 1e-9
    assert abs(quantile_mean([0, 0, 0, 0, 0, 0, 0, 1, 1], deciles) - 0.25) < 1e-9
    try:
        quantile_mean([0.0, 1.0], levels)
        raise AssertionError("a curve that does not match its levels must be refused")
    except ValueError:
        pass

    # 2. label_probabilities, the ordinal read: a distribution over the labels; a curve that is flat across the
    #    range gives equal mass to equal cells.
    labels = list(range(1, 46))
    flat = label_probabilities([0.5 + 45 * level for level in levels], levels, labels)
    assert abs(sum(flat.values()) - 1.0) < 1e-4 and max(flat.values()) - min(flat.values()) < 1e-3, flat
    spike = label_probabilities([7.0] * 199, levels, labels)
    assert spike["7"] > 0.97, spike["7"]

    # 3. why a category is not read that way: a model that keeps its quantiles inside the data range (0..9 for a
    #    digit) gives the two end labels half a cell each, so on a FAIR digit the ordinal read never picks 0 or 9...
    digits = list(range(10))
    inside = label_probabilities([9 * level for level in levels], levels, digits)
    assert inside["0"] < 0.07 and inside["9"] < 0.07 and all(inside[str(d)] > 0.1 for d in range(1, 9)), inside
    #    ...while ten indicator curves of the same fair digit give ten equal means.
    means = [quantile_mean([1.0 if level > 0.9 else 0.0 for level in levels], levels) for _ in digits]
    assert max(means) - min(means) < 1e-12 and abs(sum(means) - 1.0) < 0.05, means
    print("quantile_labels self-check: OK (the indicator mean, the ordinal label read, and why a category is not "
          "read through the ordinal one)")


if __name__ == "__main__":
    _self_check()
