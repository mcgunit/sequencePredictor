# TimesFM Model - Google's pretrained time-series foundation model as a
# per-position predictor, the second entry of README roadmap item 5 and a
# control on the first: Chronos-2 and TimesFM-3 are different models from
# different labs trained on different corpora, so what they agree on is a
# property of the data and what only one of them sees is a property of that
# model. Run through the identical protocol (src/FoundationModel.py, same
# worker contract, same label mapping), which is the point - a second
# foundation model is a second reading, not a second pipeline.
#
# HOW TO READ THIS ROW. Exactly like the Chronos row (see src/ChronosModel.py):
# against the OrderStatistics Baseline for the sorted set games, and as a
# negative control on pick3/Joker+ and the market games, where a slot is read
# through one 0/1 series per digit or bin since 2026-12-22 (until then the
# ordinal read put this row's picks on 3, 4 or 9: 124 of 159 production pick3
# picks). One difference is worth knowing when comparing the two: the
# checkpoint publishes a coarser quantile grid than Chronos-2 (deciles rather
# than 21 levels). A sorted position's label distribution is read off fewer
# knots, and a digit's probability - an event of one draw in ten - sits at
# the edge of what nine deciles can show (src/foundation/quantile_labels.py,
# quantile_mean). That makes its fine structure less trustworthy than
# Chronos's, never more.

import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

from FoundationModel import FoundationModel


class TimesFmModel(FoundationModel):
    WORKER_SCRIPT = "timesfm_forecast.py"
    NAME = "TimesFM Model"
    # TIMESFM_REVISION overrides the revision the worker pins, and
    # FOUNDATION_ALLOW_DOWNLOAD=1 is the one switch that lets the worker reach
    # the hub (18 Dec 2026: it loads from the local cache only otherwise; no
    # scheduled run sets the switch).
    PASSTHROUGH_ENV = ("TIMESFM_MODEL", "TIMESFM_DEVICE", "TIMESFM_THREADS", "TIMESFM_REVISION",
                       "FOUNDATION_ALLOW_DOWNLOAD")
