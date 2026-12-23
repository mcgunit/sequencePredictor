# Chronos Model - Amazon's pretrained time-series foundation model as a
# per-position predictor (README roadmap item 5). All of the machinery lives
# in src/FoundationModel.py, which TimesFM-3 shares; this file is the model's
# identity and the honest reading of its row.
#
# Every drawn position is treated as its own univariate series (position 1 of
# lotto over time, position 2, ...) and amazon/chronos-2 is asked, zero-shot,
# for the next value's distribution; that distribution over the game's labels
# is the per-position score shape every positional consumer here already
# understands, so this plugs in as one more tracked row and as a feature for
# the positional meta-learner (src/ModelFactory.py).
#
# HOW TO READ THIS ROW. For the sorted set games the per-position series are
# order statistics - position 1 is the minimum of the draw, so its
# distribution is genuinely predictable without the draw being predictable at
# all. The row must therefore be compared against the OrderStatistics
# Baseline row, never against chance. Which numbers of that ticket come first
# (the keno subsets, the stored order) follows another read: each number's
# own "was it drawn" series.
#
# For the positional games (pick3, Joker+, the market games) a slot holds a
# category, and since 2026-12-22 it is read as one: per slot, one 0/1 series
# per digit or bin, and the row plays the one with the largest forecast mean
# (src/FoundationModel.py, HOW A GAME IS READ). On an honest process that
# makes the row a negative control that leans on recent frequency: on fair
# digits its pick is spread over all ten digits and follows whatever the
# model makes of each digit's recent run, and a digit that really comes up
# more often is found (measured with the pinned revision, see
# `python3 src/FoundationModel.py --worker-check chronos`). Its
# probabilities are more spread than a count of the window would give (log
# score on fair digits -2.36, uniform -2.30, the window's frequencies
# -2.32): against uniform, expect "worse" on a fair game. A deviation that
# is both large and stable across weeks would be the finding.
#
# WHAT THIS HEADER SAID UNTIL 2026-12-22, and why it was wrong: that the
# pick3 masses "peak on whichever digit was over-represented in the last
# hundred draws", and that the repeated-digit tickets ([9, 9, 9], [8, 8, 8])
# were that result. They were the read-out: the digit was read as an ordered
# value off the quantile curve, which put the largest mass on 1 or 8 on every
# fair series (the pick matched the most frequent digit of the last hundred
# draws on 26 of 150 forecasts, and every production pick3 pick of 10 Oct -
# 21 Dec 2026 was 0, 1, 8 or 9). The row's record on the positional and
# market games before that date is the record of that artefact.

import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

from FoundationModel import FoundationModel


class ChronosModel(FoundationModel):
    WORKER_SCRIPT = "chronos_forecast.py"
    NAME = "Chronos Model"
    # The worker's own default is amazon/chronos-2; CHRONOS_MODEL overrides it
    # for an experiment without touching the code. CHRONOS_REVISION overrides
    # the revision the worker pins, and FOUNDATION_ALLOW_DOWNLOAD=1 is the one
    # switch that lets the worker reach the hub (18 Dec 2026: it loads from
    # the local cache only otherwise; no scheduled run sets the switch).
    PASSTHROUGH_ENV = ("CHRONOS_MODEL", "CHRONOS_DEVICE", "CHRONOS_THREADS", "CHRONOS_REVISION",
                       "FOUNDATION_ALLOW_DOWNLOAD")
