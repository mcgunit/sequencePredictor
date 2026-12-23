"""
Zero-shot per-position forecasts from a pretrained time-series foundation
model (amazon/chronos-2), for src/ChronosModel.py.

This script runs in its OWN interpreter environment, not the pipeline's: the
foundation stack wants numpy 2.x while the pipeline runs TensorFlow 2.16 on
numpy 1.26, so the libraries live in a separate directory (default
/root/.foundation-libs, override with FOUNDATION_LIBS) that only this process
puts on its path. Nothing here may be imported by the pipeline.

Protocol - one JSON object per line on stdin, one per line on stdout, so the
caller can keep one warm process for a whole backtest instead of paying the
model load per day:

  ->  {"series": [[float, ...], ...], "labels": [int, ...], "quantiles": 199}
  <-  {"ok": true, "scores": [{"1": 0.03, ...}, ...], "seconds": 0.16}
  <-  {"ok": false, "error": "..."}

`series[i]` is the history of drawn values at position i, oldest first.
`labels` is the game's value range. The reply gives, per position, a
probability for every label.

A second read, for the series that are categories and not ordered values
(2026-12-22, see quantile_labels.py): the caller sends 0/1 indicator series
and asks for each forecast's expected value.

  ->  {"series": [[0.0, 1.0, ...], ...], "read": "mean", "quantiles": 199}
  <-  {"ok": true, "means": [0.097, ...], "seconds": 0.35}

`means[i]` is the mean of the forecast of series i, each forecast clipped to
0..1. No labels are needed. A series that is constant is not shown to the
model: its forecast is that constant at every level, read by the same rule.

The mapping from a quantile curve to label probabilities, and to a mean,
lives in quantile_labels.py, shared with the TimesFM worker so both models
are read exactly the same way.

WHERE THE WEIGHTS COME FROM (decision of 18 Dec 2026): the local Hugging Face
cache only. Until that day the model was loaded by repository name, with no
revision and no offline mode, so every worker start asked the hub, and a
weight file changed upstream would have been downloaded with no rate limit
inside a nightly run - on a line that carries 1 MB/s in total, behind the
caller's 300 s start timeout. Now:

  * the hub is offline (HF_HUB_OFFLINE=1, set below before any library reads
    it) unless FOUNDATION_ALLOW_DOWNLOAD=1 is in the environment. No scheduled
    run sets that switch.
  * the model is loaded from a snapshot folder of the cache: the pinned
    revision (PINNED_REVISION, override CHRONOS_REVISION) when the cache
    holds it; otherwise whatever the cache's refs/main names, with ONE line
    saying which revision was loaded, so a machine whose cache holds another
    snapshot keeps working.
  * a cache without the model is one clear line - the folder, and where the
    way to fetch it beforehand under the rate limit is written down - and no
    download attempt. The caller drops the row, as with a missing library.

The warm line and every forecast reply name the revision that was loaded:

  <-  {"ok": true, "warm": true, "model": "amazon/chronos-2",
       "revision": "915ec436...", "pinned": true, "line": "..."}

The block that finds the snapshot is repeated in timesfm_forecast.py: each
worker is a stand-alone script. Change both together.
"""

import contextlib
import json
import os
import sys
import time

# Before anything imports huggingface_hub or transformers: both read these
# once, at import.
ALLOW_DOWNLOAD = os.environ.get("FOUNDATION_ALLOW_DOWNLOAD", "") == "1"
if not ALLOW_DOWNLOAD:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

LIBS = os.environ.get("FOUNDATION_LIBS", "/root/.foundation-libs")
if os.path.isdir(LIBS) and LIBS not in sys.path:
    sys.path.insert(0, LIBS)

from quantile_labels import label_probabilities, levels_within, quantile_mean

DEFAULT_MODEL = "amazon/chronos-2"
# The snapshot in use on the main server on 18 Dec 2026 (its cache's refs/main
# since that day). The older snapshot there, 29ec3766d36d6f73f0696f85560a422f50e8498c
# of 20 Sep 2026, links to the same config and the same 477,930,472-byte
# weight file, so the two give the same model.
PINNED_REVISION = "915ec4364a8c2ad819c5cbfaf17fb092943969b0"
MODEL = os.environ.get("CHRONOS_MODEL", DEFAULT_MODEL)
# The pin belongs to the default repository: another CHRONOS_MODEL is loaded
# at its cache's main unless CHRONOS_REVISION names a revision for it.
REVISION = os.environ.get("CHRONOS_REVISION") or (PINNED_REVISION if MODEL == DEFAULT_MODEL else "")
# Everything a start reads from the repository: the main server's cache holds
# these two files per snapshot and nothing else.
WEIGHT_FILES = ("config.json", "model.safetensors")
DEVICE = os.environ.get("CHRONOS_DEVICE", "cpu")
# Longer contexts cost time and add nothing here: a lottery position series is
# stationary by construction, so a few hundred draws already carry whatever
# structure exists (for sorted games, the order statistics).
MAX_CONTEXT = int(os.environ.get("CHRONOS_CONTEXT") or os.environ.get("FOUNDATION_CONTEXT") or "512")
THREADS = int(os.environ.get("CHRONOS_THREADS", "4"))
# What amazon/chronos-2 was trained on; anything outside is clamped by the
# library to these ends.
TRAINED_QUANTILE_RANGE = (0.01, 0.99)

_pipeline = None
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


def pipeline():
    global _pipeline
    if _pipeline is None:
        # Before the heavy imports: a machine without the weights answers at once.
        path, revision, pinned, line = locate_weights()
        if not pinned:
            # A direct call sees it here; src/FoundationModel.py discards
            # stderr and logs the same line from the warm reply.
            print(line, file=sys.stderr, flush=True)
        import torch
        from chronos import BaseChronosPipeline
        torch.set_num_threads(THREADS)
        # stdout is the protocol: nothing a library prints while it loads from
        # a folder may reach it (huggingface_hub does print there for the
        # TimesFM worker).
        with contextlib.redirect_stdout(sys.stderr):
            _pipeline = BaseChronosPipeline.from_pretrained(path, device_map=DEVICE)
        _loaded.update(revision=revision, pinned=pinned, line=line)
    return _pipeline


def error_text(exc):
    return str(exc) if isinstance(exc, WeightsMissing) else f"{type(exc).__name__}: {exc}"


def forecast(request):
    import torch

    series = request.get("series") or []
    labels = [int(v) for v in (request.get("labels") or [])]
    # "mean": the expected value of each forecast, for 0/1 indicator series
    # (2026-12-22, see the header). Anything else is the label read.
    mean_read = request.get("read") == "mean"
    if not series or not (labels or mean_read):
        return {"ok": False, "error": "series and labels are required"}

    count = int(request.get("quantiles") or 199)
    count = max(9, min(count, 999))
    # Chronos-2 is trained on 21 quantile levels (0.01, 0.05 ... 0.95, 0.99).
    # A finer in-range grid is pure interpolation between those knots, kept
    # only because reading the curve at every label boundary is what the
    # caller needs - see quantile_labels.py.
    levels = levels_within(count, *TRAINED_QUANTILE_RANGE)

    contexts = []
    for values in series:
        window = [float(v) for v in values][-MAX_CONTEXT:]
        if len(window) < 8:
            return {"ok": False, "error": f"a position has only {len(window)} draws of history"}
        contexts.append(torch.tensor(window, dtype=torch.float32))

    started = time.time()
    if mean_read:
        # A constant series is not shown to the model (no variation to scale
        # by): its forecast is the constant at every level, read by the same
        # rule as any other curve - so an indicator of a label that never
        # came up in the window gets the small mean the anchored tail gives
        # (0.005 here), never an exact zero. A row that puts zero on a label
        # is not a probability forecast (MarketRows.py reads it that way).
        means = [quantile_mean([float(context[0])] * len(levels), levels) if bool((context == context[0]).all()) else None
                 for context in contexts]
        asked = [index for index, value in enumerate(means) if value is None]
        if asked:
            # The second value the library returns is the median, not a mean
            # (its own note says so): the mean is read off the curve.
            quantiles, _ = pipeline().predict_quantiles([contexts[index] for index in asked], prediction_length=1,
                                                        quantile_levels=levels)
            for place, index in enumerate(asked):
                means[index] = quantile_mean(quantiles[place][0, 0].numpy(), levels)
        else:
            pipeline()                   # the reply names the revision either way
        if not all(value == value and 0.0 <= value <= 1.0 for value in means):
            return {"ok": False, "error": "a forecast is not a number"}
        return {"ok": True, "means": [round(value, 9) for value in means],
                "seconds": round(time.time() - started, 3), "model": MODEL, "revision": _loaded.get("revision"),
                "context": min(MAX_CONTEXT, max(len(s) for s in series))}
    quantiles, _ = pipeline().predict_quantiles(contexts, prediction_length=1, quantile_levels=levels)
    scores = [label_probabilities(quantiles[i][0, 0].numpy(), levels, labels) for i in range(len(contexts))]
    return {"ok": True, "scores": scores, "seconds": round(time.time() - started, 3),
            "model": MODEL, "revision": _loaded.get("revision"),
            "context": min(MAX_CONTEXT, max(len(s) for s in series))}


def main():
    # Warm the model before the first reply so the caller's request timeout
    # applies to the forecast, not to reading the 478 MB weight file from the
    # local cache (18 Dec 2026: no download here any more - see the header).
    if "--warm" in sys.argv:
        try:
            pipeline()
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
