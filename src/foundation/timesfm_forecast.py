"""
Zero-shot per-position forecasts from Google's pretrained time-series
foundation model (google/timesfm-3.0-pytorch), for src/TimesFmModel.py.

Same contract as chronos_forecast.py - one JSON object per line in, one per
line out - so the two foundation models are interchangeable from the
pipeline's side and can be compared without a second code path:

  ->  {"series": [[float, ...], ...], "labels": [int, ...]}
  <-  {"ok": true, "scores": [{"1": 0.03, ...}, ...], "seconds": 0.21}
  <-  {"ok": false, "error": "..."}

The second read of chronos_forecast.py is answered here too (2026-12-22, see
quantile_labels.py): 0/1 indicator series in, the expected value of each
forecast out - the read for the series that are categories.

  ->  {"series": [[0.0, 1.0, ...], ...], "read": "mean"}
  <-  {"ok": true, "means": [0.097, ...], "seconds": 0.75}

The mean is read off the nine deciles (what the library calls its point
forecast is the median, which is 0 for every label that comes up less than
half the time). Measured with the pinned revision on 2026-12-22, see
src/FoundationModel.py --worker-check: that read spreads over all ten digits
on fair series and finds a planted digit.

Two honest differences from the Chronos worker, both reported in the reply:

  * the checkpoint publishes a FIXED grid of nine quantiles (the deciles), so
    the request's "quantiles" resolution is ignored - a label distribution
    here is read off nine knots instead of Chronos-2's twenty-one. Finer
    structure is therefore less trustworthy, never more.
  * it is a bigger model: ~2.8 GB resident against Chronos-2's ~0.8 GB, from
    a 1.32 GB weight file.

This script runs in its OWN interpreter environment (FOUNDATION_LIBS), not
the pipeline's - see src/FoundationModel.py. Nothing here may be imported by
the pipeline.

WHERE THE WEIGHTS COME FROM (decision of 18 Dec 2026): the local Hugging Face
cache only, exactly as in chronos_forecast.py, whose header has the reasons.
The hub is offline unless FOUNDATION_ALLOW_DOWNLOAD=1; the pinned revision
(PINNED_REVISION, override TIMESFM_REVISION) is loaded when the cache holds
it, otherwise the cache's refs/main with ONE line naming the revision; a
cache without the model is one clear line and no download attempt. The warm
line and every forecast reply name the revision that was loaded.

The block that finds the snapshot is repeated from chronos_forecast.py: each
worker is a stand-alone script. Change both together.
"""

import contextlib
import json
import os
import sys
import time

# Before anything imports huggingface_hub: it reads these once, at import.
ALLOW_DOWNLOAD = os.environ.get("FOUNDATION_ALLOW_DOWNLOAD", "") == "1"
if not ALLOW_DOWNLOAD:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

LIBS = os.environ.get("FOUNDATION_LIBS", "/root/.foundation-libs")
if os.path.isdir(LIBS) and LIBS not in sys.path:
    sys.path.insert(0, LIBS)

from quantile_labels import label_probabilities, quantile_mean

DEFAULT_MODEL = "google/timesfm-3.0-pytorch"
# The snapshot in use on the main server on 18 Dec 2026 (its cache's refs/main
# since 27 Nov 2026). The older snapshot there, 43046b85ec22d584a13f8098c2ed39c889e129c2
# of 21 Sep 2026, links to the same config and the same 1,322,898,824-byte
# weight file, so the two give the same model.
PINNED_REVISION = "297aa8f81ab7e152fa70c00de64e2da596d50572"
MODEL = os.environ.get("TIMESFM_MODEL", DEFAULT_MODEL)
# The pin belongs to the default repository: another TIMESFM_MODEL is loaded
# at its cache's main unless TIMESFM_REVISION names a revision for it.
REVISION = os.environ.get("TIMESFM_REVISION") or (PINNED_REVISION if MODEL == DEFAULT_MODEL else "")
# Everything a start reads from the repository: the main server's cache holds
# these two files per snapshot and nothing else.
WEIGHT_FILES = ("config.json", "model.safetensors")
DEVICE = os.environ.get("TIMESFM_DEVICE", "cpu")
# Same reasoning as the Chronos worker: a lottery position series is
# stationary by construction, so a few hundred draws carry whatever structure
# exists and a longer context only costs time.
MAX_CONTEXT = int(os.environ.get("TIMESFM_CONTEXT") or os.environ.get("FOUNDATION_CONTEXT") or "512")
THREADS = int(os.environ.get("TIMESFM_THREADS", "4"))

_forecaster = None
_loaded = {}                      # revision, pinned, line - what the replies report


class WeightsMissing(RuntimeError):
    """The model is not in the local cache. Its text is the one line to log."""


def _snapshot(folder, revision):
    """The snapshot folder of `revision` when it holds every weight file, else None."""
    if not revision:
        return None
    ref = os.path.join(folder, "refs", revision)          # a branch or tag name
    if os.path.isfile(ref):
        with open(ref) as handle:
            revision = handle.read().strip()
    path = os.path.join(folder, "snapshots", revision)
    return path if all(os.path.isfile(os.path.join(path, name)) for name in WEIGHT_FILES) else None


def locate_weights():
    """
    (folder to load, revision, pinned, line to log) - see the header. Reads
    the cache's folders only; the network is touched in one case, a missing
    revision with FOUNDATION_ALLOW_DOWNLOAD=1.
    """
    if os.path.isdir(MODEL):
        return MODEL, "local folder", False, f"{MODEL} loaded from that folder"

    from huggingface_hub import constants
    folder = os.path.join(constants.HF_HUB_CACHE, "models--" + MODEL.replace("/", "--"))

    path = _snapshot(folder, REVISION)
    if path:
        revision = os.path.basename(path)
        return path, revision, True, f"{MODEL} revision {revision} loaded from the local cache"

    fetch_failed = ""
    if ALLOW_DOWNLOAD:
        try:
            from huggingface_hub import snapshot_download
            path = snapshot_download(repo_id=MODEL, revision=REVISION or None, allow_patterns=list(WEIGHT_FILES))
            if all(os.path.isfile(os.path.join(path, name)) for name in WEIGHT_FILES):
                revision = os.path.basename(path)
                return path, revision, revision == REVISION, (
                    f"{MODEL} revision {revision} fetched from the hub (FOUNDATION_ALLOW_DOWNLOAD=1) and loaded")
            fetch_failed = "; the hub's snapshot lacks a weight file"
        except Exception as exc:
            fetch_failed = f"; fetching it failed ({type(exc).__name__})"

    path = _snapshot(folder, "main")
    if path:
        revision = os.path.basename(path)
        if REVISION:
            return path, revision, False, (
                f"{MODEL}: revision {REVISION} is not in the local cache ({folder}){fetch_failed}; "
                f"loaded the cache's main revision {revision} instead")
        return path, revision, False, f"{MODEL} revision {revision} (the local cache's main) loaded"

    raise WeightsMissing(
        f"{MODEL} is not in the local Hugging Face cache ({folder} holds no snapshot with "
        f"{' and '.join(WEIGHT_FILES)}){fetch_failed}. "
        f"{'Fetch' if ALLOW_DOWNLOAD else 'The worker does not download it: fetch'} "
        f"{'revision ' + REVISION if REVISION else 'it'} beforehand under the rate limit, "
        f"see docs/models.md 'Fetching the weights'")


def forecaster():
    global _forecaster
    if _forecaster is None:
        # Before the heavy imports: a machine without the weights answers at once.
        path, revision, pinned, line = locate_weights()
        if not pinned:
            # A direct call sees it here; src/FoundationModel.py discards
            # stderr and logs the same line from the warm reply.
            print(line, file=sys.stderr, flush=True)
        import torch
        import timesfm
        torch.set_num_threads(THREADS)
        if DEVICE == "cpu":
            os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
        # stdout is the protocol: huggingface_hub prints "Loading weights from
        # local directory" there when it is given a folder, which the caller
        # would read as a broken first reply.
        with contextlib.redirect_stdout(sys.stderr):
            _forecaster = timesfm.TimesFM3Forecaster.from_pretrained(path)
        _loaded.update(revision=revision, pinned=pinned, line=line)
    return _forecaster


def error_text(exc):
    return str(exc) if isinstance(exc, WeightsMissing) else f"{type(exc).__name__}: {exc}"


# What the pinned checkpoint publishes: the nine deciles. Only read when a
# request held nothing but constant series, so no forecast gave the width.
DECILES = 9


def quantile_levels(count):
    """
    The levels behind the checkpoint's quantile outputs. TimesFM publishes
    evenly spaced interior quantiles - nine of them, i.e. the deciles - so
    (i + 1) / (count + 1) is the grid, derived from the array's own width
    rather than hardcoded, in case a future checkpoint widens it.
    """
    return [round((i + 1) / (count + 1), 6) for i in range(count)]


def forecast(request):
    import numpy as np

    series = request.get("series") or []
    labels = [int(v) for v in (request.get("labels") or [])]
    # "mean": the expected value of each forecast, for 0/1 indicator series
    # (2026-12-22, see the header). Anything else is the label read.
    mean_read = request.get("read") == "mean"
    if not series or not (labels or mean_read):
        return {"ok": False, "error": "series and labels are required"}

    contexts = []
    for values in series:
        window = [float(v) for v in values][-MAX_CONTEXT:]
        if len(window) < 8:
            return {"ok": False, "error": f"a position has only {len(window)} draws of history"}
        contexts.append(np.asarray(window, dtype=np.float32))

    started = time.time()
    # In the mean read a constant series is not shown to the model (no
    # variation to scale by): its forecast is the constant at every level,
    # read by the same rule as any other curve further down.
    constant = [mean_read and bool((context == context[0]).all()) for context in contexts]
    asked = [index for index, skip in enumerate(constant) if not skip]
    outputs = list(forecaster().predict_batch([contexts[index] for index in asked], horizon=1,
                                              return_quantiles=True)) if asked else []
    if len(outputs) != len(asked):
        return {"ok": False, "error": f"asked for {len(asked)} series, got {len(outputs)} forecasts"}

    scores = []
    means = [None] * len(contexts)
    levels = None
    for index, output in zip(asked, outputs):
        quantiles = np.asarray(output.quantiles, dtype=float)
        if quantiles.ndim != 2 or quantiles.shape[0] < 1:
            return {"ok": False, "error": f"unexpected quantile shape {quantiles.shape}"}
        row = np.sort(quantiles[0])          # the horizon-1 step, non-decreasing
        if levels is None:
            levels = quantile_levels(len(row))
        if mean_read:
            means[index] = quantile_mean(row, levels)
        else:
            scores.append(label_probabilities(row, levels, labels))

    if mean_read:
        forecaster()                     # the reply names the revision either way
        # An indicator of a label that never came up in the window gets the
        # small mean the anchored tail gives (0.05 with nine deciles), never
        # an exact zero: a row that puts zero on a label is not a probability
        # forecast (MarketRows.py reads it that way).
        levels = levels or quantile_levels(DECILES)
        for index, skip in enumerate(constant):
            if skip:
                means[index] = quantile_mean([float(contexts[index][0])] * len(levels), levels)
        if not all(value == value and 0.0 <= value <= 1.0 for value in means):
            return {"ok": False, "error": "a forecast is not a number"}
        return {"ok": True, "means": [round(value, 9) for value in means],
                "seconds": round(time.time() - started, 3), "model": MODEL, "revision": _loaded.get("revision"),
                "levels": len(levels), "context": min(MAX_CONTEXT, max(len(s) for s in series))}
    return {"ok": True, "scores": scores, "seconds": round(time.time() - started, 3),
            "model": MODEL, "revision": _loaded.get("revision"), "levels": len(levels or []),
            "context": min(MAX_CONTEXT, max(len(s) for s in series))}


def main():
    # Warm the model before the first reply so the caller's request timeout
    # applies to the forecast, not to reading the 1.32 GB weight file from the
    # local cache (18 Dec 2026: no download here any more - see the header).
    if "--warm" in sys.argv:
        try:
            forecaster()
            print(json.dumps({"ok": True, "warm": True, "model": MODEL, **_loaded}), flush=True)
        except Exception as exc:
            print(json.dumps({"ok": False, "error": error_text(exc)}), flush=True)
            return 1

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            reply = forecast(json.loads(line))
        except Exception as exc:
            reply = {"ok": False, "error": error_text(exc)}
        print(json.dumps(reply), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
