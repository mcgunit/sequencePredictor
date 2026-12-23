"""
The nulls of the three daily watches (2026-12-22, second audit): what fair draws alone give each of them, so that a
watch rings at a stated rate instead of at a fixed number no game reaches.

Until 2026-12-22 the Randomness watch rang on "entropy under 0.95" or "KL against the stored draws above 0.1", the
same two numbers for every game: a fair Lotto window sits 13 standard deviations from the first, a fair Keno window
56, so neither could ring on the set games whatever the draws did; the autoencoder's watch rang on "lowest z of the
last 30 draws under -3", which holds one crossing for 30 draws and cannot be reached on a sorted draw; and the
phase-shift z was read as "near 1 = flat" while the highest of 30 flat lags gives about 2.

1. THE FAIR-COUNT TESTS (Helpers.generate_model_performance_report, "randomnessWatch"), each ringing on FALSE_ALARM
   of the fair looks:
     window_vs_fair    the newest window's number counts against the fair expectation: sees a new, sharp bias
     history_vs_fair   the whole training history of today's rules against it: sees a bias that is always there,
                       the one a comparison of the window with the game's own history can never see
     window_vs_before  the window against the training history before it (never a base that contains the window):
                       sees a change, whatever the long-run frequencies are
   A set game (k of N without replacement) is one chi-square over the N numbers, scaled by (N-1)/(N-k) because a
   draw without replacement spreads less than N independent cells; pick3 and Joker+ are one chi-square per digit
   position and the smallest p of them, Sidak-corrected over the positions, so one position's anomaly is not averaged
   away. The chi-square p is held to simulated fair histories by the self-check below (0.9-1.2% at 1%, 20,000 fair
   windows per game on 2026-12-22). "sees" is the smallest bias of ONE number (one digit in one position) the test
   rings on in half of the looks, in times its fair chance: the number that says what a silent test has not ruled out.
   A market game has no fair draw (its bins are cut from the returns before them and its days hang together): no test.

2. THE PHASE-SHIFT z (Helpers, "lagAnalysis"): z = (highest lag average - mean) / sd over a row's own lag profile is
   the z of a MAXIMUM. flat_peak() says where it falls among flat profiles of as many independent lags, simulated
   once per lag count: the median flat z (about 2.05 for 30 lags, 1.8 for 15) and the share of flat profiles below.

3. THE AUTOENCODER'S WATCH (Predictor.py, the day file's "anomalyWatch"; Helpers for the dated record): the newest
   draw alone is judged, by rank and on both sides - it rings when its NLL is the lowest or the highest of the
   scored draws (anomaly_watch) - so 2 draws in the pool ring by chance on every game, 1 in 100 on 200 scored
   draws, the sorted games included, where a fixed -3 is out of reach. A crossing belongs to its draw: counted once,
   dated (anomaly_record), never held; a history that does not continue the one before it (a re-cut) restarts the
   count.

    python3 -m src.WatchNulls         # the self-check
"""

import bisect
import hashlib
import math
import os
from datetime import datetime
from functools import lru_cache

import numpy as np
import scipy.special

# What each test and the autoencoder's watch ring on by chance alone: 1 look in 100 (decision 2026-12-22). A game
# carries three count tests a day and consecutive windows share all but one draw, so a ring by chance stays for days.
FALSE_ALARM = 0.01
MIN_BASE = 30           # the fewest draws before the window that make a base

FLAT_SIMS = 20000
FLAT_SEED = 20261222

ANOMALY_RULE = 2        # 1 (no "rule" in the record): lowest z of the last 30 draws under -3, until 2026-12-22
ANOMALY_POOL_MIN = 100  # the fewest scored draws the newest is ranked among: it then rings on 2 fair draws in 100 at most
ANOMALY_TAIL = 30       # the newest draws whose fingerprints a day file keeps, to tell a continued history
ANOMALY_OVERLAP = 5     # consecutive fingerprints two day files must share to be one history


def _sig(value, digits=3):
    """A p-value as stored: three significant digits, None for none."""
    if value is None or not math.isfinite(float(value)):
        return None
    return float(f"{float(value):.{digits}g}")


def _positional(spec):
    return spec[0] != "set"


# ---------------------------------------------------------------------------
# 1. the fair-count tests
# ---------------------------------------------------------------------------
def valid_draw(result, spec):
    """The draw's main numbers as ints when they are a draw of this game (count, range, a set without repeats), else None."""
    _, low, high, drawn = spec
    try:
        values = [int(v) for v in list(result)[:drawn]]
    except (TypeError, ValueError):
        return None
    if len(values) < drawn or any(v < low or v > high for v in values):
        return None
    if not _positional(spec) and len(set(values)) != drawn:
        return None
    return values


def counts_of(results, spec):
    """
    (counts, draws, skipped) of a list of draws: counts[position][number - low] for pick3 and Joker+, one pooled row
    for a set game; a result that is no draw of this game (an older rule, a short row) is skipped and counted.
    """
    _, low, high, drawn = spec
    span = high - low + 1
    positional = _positional(spec)
    counts = np.zeros((drawn if positional else 1, span))
    draws = skipped = 0
    for result in results:
        values = valid_draw(result, spec)
        if values is None:
            skipped += 1
            continue
        draws += 1
        for position, value in enumerate(values):
            counts[position if positional else 0, value - low] += 1
    return counts, draws, skipped


class Tally:
    """
    The dated training history of a game as prefix counts, so the counts of any stretch - everything before a
    window, the whole era - cost one subtraction: the trend tests a dozen windows against the draws before each.
    """

    def __init__(self, dated, spec):
        self.spec = spec
        _, low, high, drawn = spec
        span = high - low + 1
        positional = _positional(spec)
        rows, self.dates, self.skipped = [], [], 0
        for date, result in dated:
            values = valid_draw(result, spec)
            if values is None:
                self.skipped += 1
                continue
            self.dates.append(date)
            rows.append(values)
        self.draws = len(rows)
        each = np.zeros((self.draws, drawn if positional else 1, span), dtype=np.int32)
        if rows:
            table = np.asarray(rows, dtype=int) - low
            index = np.arange(self.draws)
            for position in range(drawn):
                each[index, position if positional else 0, table[:, position]] += 1
        self.cum = np.concatenate([np.zeros((1,) + each.shape[1:], dtype=np.int64), np.cumsum(each, axis=0)], axis=0)

    def before(self, date):
        """How many of the history's draws are dated before `date`."""
        return bisect.bisect_left(self.dates, date)

    def counts(self, start, end):
        return (self.cum[end] - self.cum[start]).astype(float), end - start


def _parse_day(text):
    text = str(text).strip().lstrip("\ufeff")
    try:
        return datetime.strptime(text[:10], "%Y-%m-%d")
    except ValueError:
        from dateutil.parser import parse
        return parse(text)


def read_history(folder, drawn, era_start=None):
    """
    [(date, [the first `drawn` columns as written])] of a game's training folder (data/trainingData/<game>), oldest
    first, one row per date (the last one read wins), the rows before `era_start` (Helpers.era_start: Lotto 1-42
    until October 2011, Keno 1-80 until March 2008) left out. A folder that is not there gives no rows: the caller
    then has no base and says so. The cells stay text: valid_draw decides what is a draw of the game.
    """
    if not folder or not os.path.isdir(folder):
        return []
    rows = {}
    for name in sorted(os.listdir(folder)):
        if not name.endswith(".csv"):
            continue
        try:
            with open(os.path.join(folder, name), "r", encoding="utf-8-sig") as handle:
                lines = [line.strip() for line in handle if line.strip()]
        except OSError:
            continue
        for line in lines:
            parts = line.split(";")
            if len(parts) < drawn + 1:
                continue
            try:
                day = _parse_day(parts[0])
            except Exception:
                continue        # the header, or a line that is no draw
            if era_start is not None and day < era_start:
                continue
            rows[day] = parts[1:drawn + 1]
    return sorted(rows.items())


def smallest_bias(spec, draws, alpha=FALSE_ALARM, power=0.5):
    """
    The smallest bias of one number the fair test of `draws` draws rings on with probability `power`: how many times
    its fair chance the number (a set game: a ball drawn that many times as readily; pick3 and Joker+: one digit in
    one position) must be. From the noncentral chi-square of the test's own statistic; None when even a number that
    always comes is not seen, or there are no draws. A window of 60 Lotto draws sees a ball from about 3 times its
    weight on, the whole history since 2011 from about 1.4: the figure that says what a silent test has not ruled out.
    """
    kind, low, high, drawn = spec
    span = high - low + 1
    if draws < 1 or span < 2:
        return None
    df = span - 1
    level = alpha if not _positional(spec) else -math.expm1(math.log1p(-alpha) / drawn)
    critical = float(scipy.special.chdtri(df, level))
    need = float(scipy.special.chndtrinc(critical, df, 1.0 - power))
    fair = (drawn / span) if not _positional(spec) else 1.0 / span

    def per_draw(weight):
        if _positional(spec):
            one, rest = weight / (span - 1 + weight), 1.0 / (span - 1 + weight)
            return ((one - fair) ** 2 + (span - 1) * (rest - fair) ** 2) / fair
        missed = 1.0
        for taken in range(drawn):      # the ball is passed over at each of the `drawn` picks
            missed *= (span - 1 - taken) / (span - 1 - taken + weight)
        one = 1.0 - missed
        rest = (drawn - one) / (span - 1)
        return ((one - fair) ** 2 + (span - 1) * (rest - fair) ** 2) / fair * (span - 1) / (span - drawn)

    lowest, highest = 1.0, 1000.0
    if not math.isfinite(need) or draws * per_draw(highest) < need:
        return None
    for _ in range(60):
        middle = (lowest + highest) / 2
        if draws * per_draw(middle) < need:
            lowest = middle
        else:
            highest = middle
    return round(highest, 2)


def fair_test(counts, draws, spec, alpha=FALSE_ALARM):
    """
    The counts of `draws` draws against the game's fair expectation. {"draws", "stat", "df", "p", "most", "sees"}:
    a set game's one chi-square (scaled for drawing without replacement); pick3 and Joker+ the chi-square of the
    position with the smallest p ("position", 1-based), p Sidak-corrected over the positions, every position's own p
    in "positions". "most": the number furthest from its expected count, in standard deviations. None without draws.
    """
    kind, low, high, drawn = spec
    span = high - low + 1
    if draws < 1 or span < 2:
        return None
    if not _positional(spec):
        chance = drawn / span
        expected = draws * chance
        row = counts[0]
        stat = float(((row - expected) ** 2 / expected).sum() * (span - 1) / (span - drawn))
        df = span - 1
        p = float(scipy.special.chdtrc(df, stat))
        z = (row - expected) / math.sqrt(draws * chance * (1 - chance))
        at = int(np.argmax(np.abs(z)))
        out = {"draws": int(draws), "stat": round(stat, 2), "df": df, "p": _sig(p),
               "most": {"number": low + at, "count": int(row[at]), "expected": round(expected, 1), "z": round(float(z[at]), 2)}}
    else:
        expected = draws / span
        stats = ((counts - expected) ** 2 / expected).sum(axis=1)
        each = scipy.special.chdtrc(span - 1, stats)
        worst = int(np.argmin(each))
        p = float(-math.expm1(len(each) * math.log1p(-min(float(each[worst]), 1 - 1e-16))))
        z = (counts - expected) / math.sqrt(draws * (1 / span) * (1 - 1 / span))
        position, at = np.unravel_index(int(np.argmax(np.abs(z))), z.shape)
        out = {"draws": int(draws), "stat": round(float(stats[worst]), 2), "df": span - 1, "p": _sig(p), "position": worst + 1,
               "positions": [_sig(x) for x in each],
               "most": {"position": int(position) + 1, "number": low + int(at), "count": int(counts[position, at]),
                        "expected": round(expected, 1), "z": round(float(z[position, at]), 2)}}
    out["sees"] = smallest_bias(spec, draws, alpha)
    return out


def drift_test(window_counts, window_draws, base_counts, base_draws, spec):
    """
    The window against the draws before it: the two samples' counts against their pooled frequencies (the
    homogeneity chi-square, scaled like fair_test for a set game; per position and Sidak-corrected for pick3 and
    Joker+). It asks whether the window differs from its own past, whatever that past's frequencies are, and the
    base never contains the window: against a base of 56 draws that held it, a fair Lotto window read "KL above 0.1"
    in half of the looks. None when the base has fewer than MIN_BASE draws.
    """
    kind, low, high, drawn = spec
    span = high - low + 1
    if window_draws < 1 or base_draws < MIN_BASE:
        return None
    stats, dfs = [], []
    for a, b in zip(window_counts, base_counts):
        seen = (a + b) > 0
        pooled = (a + b)[seen] / (window_draws + base_draws)
        stat = float((((a[seen] - window_draws * pooled) ** 2) / (window_draws * pooled)).sum()
                     + (((b[seen] - base_draws * pooled) ** 2) / (base_draws * pooled)).sum())
        if not _positional(spec):
            stat *= (span - 1) / (span - drawn)
        stats.append(stat)
        dfs.append(int(seen.sum()) - 1)
    each = [float(scipy.special.chdtrc(df, stat)) if df > 0 else 1.0 for stat, df in zip(stats, dfs)]
    worst = int(np.argmin(each))
    p = each[worst] if len(each) == 1 else float(-math.expm1(len(each) * math.log1p(-min(each[worst], 1 - 1e-16))))
    out = {"draws": int(window_draws), "base_draws": int(base_draws), "stat": round(stats[worst], 2), "df": dfs[worst], "p": _sig(p)}
    if _positional(spec):
        out["position"] = worst + 1
        out["positions"] = [_sig(x) for x in each]
    return out


def as_dists(counts, spec):
    """Prefix counts as the report's own count dicts ({number: count} per position, or one pooled dict)."""
    low = spec[1]
    return [{low + i: int(c) for i, c in enumerate(row) if c > 0} for row in counts]


# ---------------------------------------------------------------------------
# 2. the phase-shift z among flat profiles
# ---------------------------------------------------------------------------
@lru_cache(maxsize=64)
def _flat_peaks(lags):
    rng = np.random.default_rng(FLAT_SEED + int(lags))
    profile = rng.standard_normal((FLAT_SIMS, int(lags)))
    return np.sort((profile.max(axis=1) - profile.mean(axis=1)) / profile.std(axis=1))


def flat_peak(z, lags):
    """
    Where a row's phase-shift z - (highest lag average - mean) / sd over its `lags` scored lags - falls among flat
    profiles of as many independent, equally noisy lags: {"lags", "flat": the median z of a flat profile (2.05 for
    30 lags, 1.8 for 15, 1.4 for 5 - never "about 1"), "quantile": the share of flat profiles with a lower z}.
    None under 3 lags (two lags give z = 1 whatever they hold) or without a z. The lags of one row share its
    tickets, so a row that repeats one ticket has a smoother profile than this null: read a high quantile as "worth
    a look", the recurring peak across runs stays the evidence.
    """
    if z is None or lags is None or int(lags) < 3:
        return None
    null = _flat_peaks(int(lags))
    return {"lags": int(lags), "flat": round(float(np.median(null)), 2),
            "quantile": round(float(np.searchsorted(null, float(z), side="left")) / len(null), 3)}


# ---------------------------------------------------------------------------
# 3. the autoencoder's watch
# ---------------------------------------------------------------------------
def draw_tail(numbers, keep=ANOMALY_TAIL):
    """Fingerprints of the newest `keep` draws, oldest first: what tells tomorrow's history from a re-cut one."""
    if numbers is None:
        return None
    try:
        rows = np.asarray(numbers)[-keep:]
        return [hashlib.sha1(",".join(str(int(v)) for v in row).encode()).hexdigest()[:8] for row in rows]
    except Exception:
        return None


def continues(previous, tail, overlap=ANOMALY_OVERLAP):
    """
    How many draws `tail` adds to the history `previous` was cut from (0: the same newest draw), or None when it
    does not continue it: a re-cut history (the shares' switch of 2 Nov 2026), or more new draws than a tail holds.
    """
    if not previous or not tail:
        return None
    for added in range(0, len(tail)):
        shared = min(len(previous), len(tail) - added)
        if shared < min(overlap, len(previous)):
            break
        if tail[len(tail) - added - shared:len(tail) - added] == previous[len(previous) - shared:]:
            return added
    return None


def anomaly_watch(scores, numbers=None, kept=120):
    """
    The day file's "anomalyWatch" from AutoencoderAnomaly.computeAnomalyScores' scores (oldest first) - rule 2,
    2026-12-22: the NEWEST draw alone is judged, by rank, on both sides: "crossing" is 'low' when its NLL is the
    lowest of the scored draws (the easiest to reconstruct of the last 200: the predictability spike), 'high' when
    it is the highest (a draw unlike any of them), else None, and "alert" says the same thing and no more. Draws
    that carry no order ring 2 times in "pool" whatever the NLL's shape - 1 fair draw in 100 on 200 scored draws,
    the "false_alarm" written beside it - where a z against a fixed number fits no game: a sorted draw's NLL has a
    short left tail (z under -3 was out of reach), a market's a long one. Thresholds on the z itself cannot be
    taken from 200 NLLs: their 1-in-200 tail IS the lowest of them (tried 2026-12-22: one earlier spike in the
    pool moved the low threshold from -2.7 to -6.3). Ties do not ring. "rank": 1 = the lowest NLL of the pool.
    Until 2026-12-22 "alert" was "the lowest z of the last 30 draws is under -3": one crossing held for 30 draws
    (the shares read "alert" on 34 days in a row) and 7% of the days on fair draws. "latest_z" and "min_z_recent"
    are still written, for what they are. Under ANOMALY_POOL_MIN scored draws nothing is judged ("judged" False).
    "tail": the newest draws' fingerprints (draw_tail), None when the draws are not given.
    """
    if not scores:
        return None
    recent = [entry["z"] for entry in scores[-30:] if entry.get("z") is not None]
    nlls = [entry.get("nll") for entry in scores]
    newest = nlls[-1]
    others = [v for v in nlls[:-1] if v is not None and math.isfinite(v)]
    judged = newest is not None and math.isfinite(newest) and len(others) + 1 >= ANOMALY_POOL_MIN
    crossing = rank = None
    if judged:
        below = sum(1 for v in others if v < newest)
        above = sum(1 for v in others if v > newest)
        rank = below + 1
        crossing = "low" if above == len(others) else ("high" if below == len(others) else None)
    return {
        "model": "Autoencoder Model",
        "rule": ANOMALY_RULE,
        "latest_z": scores[-1].get("z"),
        "min_z_recent": round(min(recent), 3) if recent else None,
        "judged": bool(judged),
        "pool": len(others) + 1,
        "rank": rank,
        "false_alarm": round(2.0 / (len(others) + 1), 4) if judged else None,
        "crossing": crossing,
        "alert": crossing is not None,
        "tail": draw_tail(numbers),
        "scores": scores[-kept:],
    }


def anomaly_record(days):
    """
    The report's "anomalyWatch" of a game from its day files' watches, [(date 'YYYY-MM-DD', watch)] oldest first.
    The newest watch gives date, latest_z, min_z_recent and alert as before. When it is a rule-2 watch the record
    adds its rule, judged, pool, rank, false_alarm and crossing, and the dated count: "looks" (draws judged, each
    draw once - a second day file on the same newest draw replaces the first), "crossings" (the newest ten,
    {"date", "side", "z"}), "crossings_total", "expected" (the looks' false-alarm rates summed) and "since". A watch
    whose tail does not continue the one before it restarts the count there ("reset": that date): the scores of a
    re-cut history say nothing about the crossings of the old one. A day file written before rule 2 is not
    counted - its "alert" was another rule's - so the count starts with the first rule-2 day.
    """
    days = [(date, watch) for date, watch in days if watch]
    if not days:
        return None
    date, newest = days[-1]
    out = {"date": date, "latest_z": newest.get("latest_z"), "min_z_recent": newest.get("min_z_recent"), "alert": bool(newest.get("alert"))}
    if int(newest.get("rule") or 1) < ANOMALY_RULE:
        return out
    since = reset = previous = pending = None
    looks, expected, crossings = 0, 0.0, []

    def settle():
        nonlocal looks, expected
        if pending is not None and pending["judged"]:
            looks += 1
            expected += pending["chance"]
            if pending["side"]:
                crossings.append({"date": pending["date"], "side": pending["side"], "z": pending["z"]})

    for day, watch in days:
        if int(watch.get("rule") or 1) < ANOMALY_RULE:
            continue
        tail = watch.get("tail")
        added = continues(previous, tail) if previous and tail else (1 if previous is None or not tail else None)
        if added is None:           # not the history the count was kept on: start again here
            pending = None
            looks, expected, crossings, since, reset = 0, 0.0, [], day, day
        elif added > 0:
            settle()
            pending = None
        if since is None:
            since = day
        z = watch.get("latest_z")
        look = {"date": pending["date"] if pending else day, "judged": bool(watch.get("judged")), "chance": watch.get("false_alarm") or 0.0,
                "side": watch.get("crossing") or None, "z": round(float(z), 2) if z is not None else None}
        pending = look
        previous = tail or previous
    settle()
    out.update({
        "rule": int(newest.get("rule")), "judged": bool(newest.get("judged")), "pool": newest.get("pool"), "pool_min": ANOMALY_POOL_MIN,
        "rank": newest.get("rank"), "false_alarm": newest.get("false_alarm"), "crossing": newest.get("crossing") or None,
        "since": since, "reset": reset, "looks": looks, "crossings": crossings[-10:], "crossings_total": len(crossings),
        "expected": round(expected, 2),
    })
    return out


# ---------------------------------------------------------------------------
# the self-check
# ---------------------------------------------------------------------------
def _fair_draws(rng, spec, draws, histories=1, weights=None):
    """(histories, draws, drawn) draws of the game; `weights` (per number, or per position x number) biases them."""
    kind, low, high, drawn = spec
    span = high - low + 1
    if _positional(spec):
        if weights is None:
            return rng.integers(low, high + 1, size=(histories, draws, drawn))
        table = np.asarray(weights, dtype=float)
        table = np.broadcast_to(table, (drawn, span)) if table.ndim == 1 else table
        out = np.empty((histories, draws, drawn), dtype=int)
        for position in range(drawn):
            out[:, :, position] = rng.choice(span, size=(histories, draws), p=table[position] / table[position].sum()) + low
        return out
    keys = rng.random((histories, draws, span))
    if weights is not None:
        keys = keys ** (1.0 / np.asarray(weights, dtype=float))     # the largest keys are a weighted draw without replacement
    return np.sort(np.argpartition(-keys, drawn - 1, axis=2)[:, :, :drawn], axis=2) + low


def _old_tripwires(window, stored, spec):
    """The rule until 2026-12-22 on the same draws: entropy of the window under 0.95, or KL against `stored` above 0.1."""
    window_counts, _, _ = counts_of(window, spec)
    stored_counts, _, _ = counts_of(stored, spec)
    kls, entropies = [], []
    for recent, base in zip(window_counts, stored_counts):
        k = len(recent)
        pr = (recent + 0.5) / (recent.sum() + 0.5 * k)
        pb = (base + 0.5) / (base.sum() + 0.5 * k)
        kls.append(float((pr * np.log(pr / pb)).sum()))
        entropies.append(float(-(pr * np.log(pr)).sum() / math.log(k)))
    return (sum(entropies) / len(entropies)) < 0.95 or (sum(kls) / len(kls)) > 0.1


def _rolling_z(matrix):
    """AutoencoderAnomaly.computeAnomalyScores' own z rule on rows of NLLs: each against its (up to) 60 preceding, NaN under 10."""
    matrix = np.asarray(matrix, dtype=float)
    z = np.full(matrix.shape, np.nan)
    for i in range(10, matrix.shape[1]):
        preceding = matrix[:, max(0, i - 60):i]
        spread = preceding.std(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            z[:, i] = np.where(spread > 0, (matrix[:, i] - preceding.mean(axis=1)) / spread, np.nan)
    return z


def _rolling_scores(nlls):
    """The scores computeAnomalyScores would give a series of NLLs (its last 200), oldest first."""
    nlls = np.asarray(nlls, dtype=float)[-200:]
    z = _rolling_z(nlls[None, :])[0]
    return [{"index": len(nlls) - 1 - i, "nll": float(nlls[i]), "z": None if math.isnan(z[i]) else float(z[i])} for i in range(len(nlls))]


def _self_check():
    """
    python3 -m src.WatchNulls - the watches ring on what they should and at the rate they state:
    (1) fair histories ring each count test on about FALSE_ALARM of the looks (Lotto, Keno, pick3, Joker+), where
        the rule until 2026-12-22 never rang on Lotto or Keno, fair or not;
    (2) planted biases ring: five Lotto numbers drawn 3 times as readily in the newest 60 draws (the window tests),
        one Lotto ball and one Keno ball at twice their weight throughout (the history test - and the window against
        its own past stays silent, which is why that test exists), two digits never drawn in pick3's second position;
    (3) "sees" is the bias the window test rings on in about half of the looks;
    (4) the phase-shift z of a flat profile: about 2 for 30 lags, never about 1, and its quantile is a quantile;
    (5) the autoencoder's rule 2: 1 fair draw in 100 rings whatever the NLL's shape (the old rule: 7% of the days
        on a normal NLL, never on a sorted game's low side), a crossing is counted once and dated, a second file on
        the same draw is no second look, a re-cut history restarts the count, a day file of the old rule is read as
        it was and not counted; Predictor.py writes the day file's watch by this rule;
    (6) the report itself (Helpers.generate_model_performance_report on a temporary folder) carries all of it.
    """
    failures = []

    def check(condition, message):
        if not condition:
            failures.append(message)

    rng = np.random.default_rng(20261222)
    lotto, keno, pick3, joker = ("set", 1, 45, 6), ("set", 1, 70, 20), ("pick3", 0, 9, 3), ("joker", 0, 9, 6)
    window, base = 60, 400

    def looks(spec, histories, weights=None, recent=None):
        """Per history the three tests' p and the old rule's verdict; `recent` biases the newest window only."""
        draws = _fair_draws(rng, spec, base + window, histories, weights)
        if recent is not None:
            draws[:, base:] = _fair_draws(rng, spec, window, histories, recent)
        out = []
        for history in draws:
            tally = Tally(list(enumerate(history)), spec)
            w_counts, w_draws = tally.counts(base, base + window)
            b_counts, b_draws = tally.counts(0, base)
            out.append((fair_test(w_counts, w_draws, spec)["p"], fair_test(*tally.counts(0, base + window), spec)["p"],
                        drift_test(w_counts, w_draws, b_counts, b_draws, spec)["p"],
                        _old_tripwires(history[base:], history[-116:], spec)))
        return np.array(out, dtype=float)

    # (1) fair histories: each test at its stated rate; the old rule silent on the set games
    for name, spec, histories in (("lotto", lotto, 1500), ("keno", keno, 800), ("pick3", pick3, 1500), ("jokerplus", joker, 1500)):
        found = looks(spec, histories)
        rates = (found[:, :3] < FALSE_ALARM).mean(axis=0)
        check(all(0.002 <= rate <= 0.022 for rate in rates),
              f"{name}: fair histories ring window/history/before on {rates.round(4).tolist()} of the looks, stated {FALSE_ALARM}")
        if spec[0] == "set":
            check(found[:, 3].sum() == 0, f"{name}: the old tripwires rang on {int(found[:, 3].sum())} fair histories (they never did)")

    # (2) planted biases
    hot = np.ones(45)
    hot[:5] = 3.0
    found = looks(lotto, 200, recent=hot)
    check((found[:, 0] < FALSE_ALARM).mean() > 0.9 and (found[:, 2] < FALSE_ALARM).mean() > 0.9 and found[:, 3].sum() == 0,
          f"lotto, five numbers 3x in the newest 60: window {np.mean(found[:, 0] < FALSE_ALARM):.2f}, before "
          f"{np.mean(found[:, 2] < FALSE_ALARM):.2f}, the old rule {int(found[:, 3].sum())} of 200")
    for name, spec, draws in (("lotto", lotto, 1500), ("keno", keno, 2000)):
        ball = np.ones(spec[2])
        ball[6] = 2.0
        history = _fair_draws(rng, spec, draws, 1, ball)[0]
        tally = Tally(list(enumerate(history)), spec)
        whole = fair_test(*tally.counts(0, draws), spec)
        w_counts, w_draws = tally.counts(draws - window, draws)
        before = drift_test(w_counts, w_draws, *tally.counts(0, draws - window), spec)
        check(whole["p"] < 1e-6 and whole["most"]["number"] == 7 and whole["most"]["z"] > 5,
              f"{name}, ball 7 at twice its weight over {draws} draws: the history test {whole}")
        check(not _old_tripwires(history[-window:], history[-116:], spec), f"{name}, ball 7 at twice its weight: the old rule rang")
        check(before["p"] > 1e-4, f"{name}: a standing bias is no change - the window against its past read {before}")
    never = np.ones((3, 10))
    never[1, [3, 8]] = 0.0
    history = _fair_draws(rng, pick3, 3000, 1, never)[0]
    tally = Tally(list(enumerate(history)), pick3)
    whole = fair_test(*tally.counts(0, 3000), pick3)
    check(whole["p"] < 1e-10 and whole["position"] == 2 and whole["positions"][0] > 1e-4 and whole["most"]["position"] == 2
          and whole["most"]["number"] in (3, 8) and whole["most"]["count"] == 0,
          f"pick3, two digits never drawn in position 2: {whole}")
    windows = _fair_draws(rng, pick3, window, 400, never)
    rang = np.mean([fair_test(*counts_of(w, pick3)[:2], pick3)["p"] < FALSE_ALARM for w in windows])
    check(rang > 0.3, f"pick3, two digits never drawn in position 2: the newest 60 alone ring on {rang:.2f} of the looks")

    # (3) "sees": the window test rings on about half of the looks at that bias, and a longer record sees less
    for name, spec in (("lotto", lotto), ("pick3", pick3)):
        weight = smallest_bias(spec, window)
        table = np.ones(spec[2] - spec[1] + 1)
        table[2] = weight
        biased = np.ones((spec[3], len(table))) if _positional(spec) else table
        if _positional(spec):
            biased[0, 2] = weight
        windows = _fair_draws(rng, spec, window, 600, biased)
        rang = np.mean([fair_test(*counts_of(w, spec)[:2], spec)["p"] < FALSE_ALARM for w in windows])
        check(weight is not None and 0.35 <= rang <= 0.65, f"{name}: at {weight}x the window test rings on {rang:.2f} of the looks, stated half")
        check(1 < smallest_bias(spec, 1500) < weight, f"{name}: 1500 draws see a smaller bias than 60 ({smallest_bias(spec, 1500)} vs {weight})")
    check(smallest_bias(lotto, 60) > 3 and smallest_bias(lotto, 0) is None, f"lotto, 60 draws: a ball is seen from {smallest_bias(lotto, 60)}x on")

    # the readers: a draw that is not this game's is skipped, a base never holds the window
    counts, draws, skipped = counts_of([[1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 46], [1, 1, 2, 3, 4, 5], [1, 2, 3], ["x"] * 6, [7, 8, 9, 10, 11, 12, 13]], lotto)
    check(draws == 2 and skipped == 4 and counts.sum() == 12, f"counts_of: {draws} draws, {skipped} skipped")
    tally = Tally([(datetime(2026, 1, d), [d, d + 1, d + 2, d + 3, d + 4, d + 5]) for d in range(1, 21)], lotto)
    check(tally.before(datetime(2026, 1, 11)) == 10 and tally.counts(0, 10)[0].sum() == 60 and tally.counts(0, 10)[1] == 10, "Tally: the draws before a day")
    check(drift_test(*tally.counts(10, 20), *tally.counts(0, 10), lotto) is None, f"a base under {MIN_BASE} draws is no base")
    check(as_dists(tally.counts(0, 1)[0], lotto) == [{1: 1, 2: 1, 3: 1, 4: 1, 5: 1, 6: 1}], "as_dists")

    # (4) the phase-shift z among flat profiles
    thirty, fifteen = flat_peak(2.0, 30), flat_peak(2.0, 15)
    check(1.9 <= thirty["flat"] <= 2.2 and 1.6 <= fifteen["flat"] <= 1.9, f"a flat profile's z: {thirty['flat']} for 30 lags, {fifteen['flat']} for 15")
    check(flat_peak(1.0, 30)["quantile"] < 0.001, f"z = 1 on 30 lags is under every flat profile, not 'flat': {flat_peak(1.0, 30)}")
    check(flat_peak(3.6, 30)["quantile"] > 0.99 > flat_peak(2.6, 30)["quantile"] > flat_peak(2.0, 30)["quantile"], "the quantile rises with z")
    check(flat_peak(None, 30) is None and flat_peak(1.0, 2) is None, "no z, or two lags: no quantile")
    fresh = rng.standard_normal((4000, 30))
    quantiles = [flat_peak(float(z), 30)["quantile"] for z in (fresh.max(axis=1) - fresh.mean(axis=1)) / fresh.std(axis=1)]
    check(0.47 <= float(np.mean(quantiles)) <= 0.53 and 0.03 <= float(np.mean(np.array(quantiles) > 0.95)) <= 0.07,
          f"fresh flat profiles spread evenly over the quantile: mean {np.mean(quantiles):.3f}")

    # (5) the autoencoder's rule 2
    shapes = {"normal": lambda n: rng.normal(11.5, 0.22, n),
              "sorted game (short left tail)": lambda n: 18.0 + rng.gamma(3.0, 0.6, n),
              "market (short right tail)": lambda n: 12.0 - rng.gamma(3.0, 0.4, n),
              "few distinct values (ties)": lambda n: rng.integers(0, 40, n).astype(float)}
    for name, draw in shapes.items():
        low = high = 0
        matrix = np.array([draw(200) for _ in range(4000)])
        z = _rolling_z(matrix)
        old, old_low = int((np.nanmin(z[:, -30:], axis=1) < -3.0).sum()), int((z[:, -1] < -3.0).sum())
        for row, zs in zip(matrix, z):
            watch = anomaly_watch([{"nll": float(v), "z": None if math.isnan(x) else float(x)} for v, x in zip(row, zs)])
            low += watch["crossing"] == "low"
            high += watch["crossing"] == "high"
        if name.startswith("few"):
            check(low + high <= 40, f"anomaly, {name}: {low + high} of 4000 fair draws ring - ties must not ring more than the stated 1 in 100")
        else:
            check(22 <= low + high <= 62 and low >= 6 and high >= 6,
                  f"anomaly, {name}: {low + high} of 4000 fair draws ring (low {low}, high {high}), stated 40")
        if name == "normal":
            check(old > 150, f"anomaly, {name}: the old rule held an alert on {old} of 4000 fair days (about 280)")
        if name.startswith("sorted"):
            check(old_low == 0 and low >= 6, f"anomaly, {name}: z under -3 on {old_low} of 4000 draws (out of reach), the rank rule's low side on {low}")
    watch = anomaly_watch(_rolling_scores(rng.normal(0, 1, 200)))
    check(watch["rule"] == ANOMALY_RULE and watch["judged"] is True and watch["pool"] == 200 and watch["false_alarm"] == 0.01
          and 1 <= watch["rank"] <= 200 and len(watch["scores"]) == 120 and watch["tail"] is None, f"the watch of 200 scored draws: {dict(watch, scores=None)}")

    check(continues(list("abcdef"), list("bcdefg")) == 1 and continues(list("abcdef"), list("abcdef")) == 0
          and continues(list("abcdef"), list("defghi")) is None and continues(list("abcdef"), list("uvwxyz")) is None
          and continues(list("abcdefgh"), list("defghijk")) == 3 and continues(list("abc"), list("abcd")) == 1
          and continues(None, list("abc")) is None, "continues: the draws a tail adds, None for another history")

    series = list(rng.normal(11.5, 0.22, 400))
    draws_a = rng.integers(0, 10, size=(400, 5))
    draws_b = rng.integers(0, 10, size=(400, 5))
    spike_at, recut_at, days = 340, 370, []
    series[spike_at - 1] = 11.5 - 6 * 0.22
    for upto in range(290, 400):
        numbers = draws_a[:upto] if upto < recut_at else draws_b[:upto]
        days.append((f"2026-{1 + (upto - 290) // 28:02d}-{1 + (upto - 290) % 28:02d}", anomaly_watch(_rolling_scores(series[:upto]), numbers=numbers)))
    spike_day, recut_day = days[spike_at - 290][0], days[recut_at - 290][0]
    watch = days[spike_at - 290][1]
    check(watch["crossing"] == "low" and watch["alert"] is True and watch["rank"] == 1 and watch["latest_z"] < -4 and len(watch["tail"]) == ANOMALY_TAIL,
          f"the day of the spike: {dict(watch, scores=None)}")
    held = [day for day, w in days if w["min_z_recent"] is not None and w["min_z_recent"] < -3.0]
    alerts = [day for day, w in days if w["crossing"] == "low"]
    check(len(held) >= 30 and alerts == [spike_day], f"one spike: the old rule's alert held {len(held)} days, rule 2 rings on its day only ({alerts})")
    upto_spike = anomaly_record(days[:spike_at - 290 + 1])
    later = anomaly_record(days[:spike_at - 290 + 20])
    check(upto_spike["alert"] is True and upto_spike["crossing"] == "low" and upto_spike["crossings"][-1] == {"date": spike_day, "side": "low", "z": round(watch["latest_z"], 2)}
          and upto_spike["looks"] == spike_at - 290 + 1 and upto_spike["since"] == days[0][0] and upto_spike["reset"] is None
          and upto_spike["judged"] is True and upto_spike["pool"] == 200 and upto_spike["rank"] == 1 and upto_spike["false_alarm"] == 0.01,
          f"the record on the spike's day: {upto_spike}")
    check(sum(1 for c in later["crossings"] if c["date"] == spike_day and c["side"] == "low") == 1 and later["looks"] == spike_at - 290 + 20
          and later["expected"] == round(later["looks"] * 0.01, 2) and later["crossings_total"] == len(later["crossings"])
          and (later["alert"] is False or later["crossings"][-1]["date"] == later["date"]),
          f"twenty days later the crossing is counted once, dated, and no longer rings: {later}")
    # a second day file on the same newest draw (no new draw came in) is no second look
    again = anomaly_record(days[:spike_at - 290 + 1] + [("2026-12-30", days[spike_at - 290][1])])
    check(again["looks"] == upto_spike["looks"] and again["crossings_total"] == upto_spike["crossings_total"] and again["crossings"][-1]["date"] == spike_day
          and again["date"] == "2026-12-30", "the same newest draw in two day files is one look, dated by the first")
    recut = anomaly_record(days)
    check(recut["reset"] == recut_day and recut["since"] == recut_day and recut["looks"] == 400 - recut_at
          and not any(c["date"] < recut_day for c in recut["crossings"]),
          f"a history that does not continue the last one restarts the count: {recut}")
    # the old rule's day files: read as they were, never counted; a short history is not judged
    old_watch = {"model": "Autoencoder Model", "latest_z": -3.4, "min_z_recent": -3.4, "alert": True, "scores": []}
    check(anomaly_record([("2026-11-04", old_watch)]) == {"date": "2026-11-04", "latest_z": -3.4, "min_z_recent": -3.4, "alert": True},
          "a day file of the old rule gives the old record, no more")
    mixed = anomaly_record([("2025-12-01", old_watch), ("2025-12-02", old_watch)] + days[:5])
    check(mixed["looks"] == 5 and mixed["since"] == days[0][0] and mixed["crossings_total"] == 0, f"old days before rule 2 are not counted: {mixed}")
    low_series = list(rng.normal(0, 1, 60))
    low_series[-1] = -9.0
    short = anomaly_watch(_rolling_scores(low_series), numbers=draws_a[:60])
    check(short["judged"] is False and short["crossing"] is None and short["alert"] is False and short["pool"] == 60 and short["false_alarm"] is None
          and anomaly_record([("2026-01-01", short)])["looks"] == 0 and anomaly_record([("2026-01-01", short)])["pool_min"] == ANOMALY_POOL_MIN,
          f"under {ANOMALY_POOL_MIN} scored draws nothing is judged: {dict(short, scores=None)}")
    check(anomaly_watch([]) is None and anomaly_record([]) is None and draw_tail(None) is None, "no scores, no days, no draws: nothing")
    # the day file's watch is written by this rule, with the scored draws for the tail: Predictor.py's own lines
    # (read as text - importing Predictor loads the models)
    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Predictor.py"), "r", encoding="utf-8") as handle:
        predictor = handle.read()
    check("anomaly_watch(scores, numbers=scoredDraws)" in predictor and "min(recent) < -3.0" not in predictor,
          "Predictor.py does not write the day file's anomalyWatch by rule 2 (WatchNulls.anomaly_watch)")

    failures.extend(_report_check(rng))
    for message in failures:
        print("FAIL:", message)
    if failures:
        raise SystemExit(1)
    print("WatchNulls self-check passed: the count tests ring on about 1 fair look in 100 and on the planted biases the old "
          "tripwires never saw; the phase-shift z is read among flat profiles; the autoencoder's watch rings at its stated "
          "rate on every NLL shape, counts a crossing once and restarts on a re-cut history; the report carries all of it")


def _report_check(rng):
    """(6) Helpers.generate_model_performance_report on a temporary repository: the fields the pages read."""
    import json
    import shutil
    import sys
    import tempfile
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.Helpers import Helpers
    failures = []

    def check(condition, message):
        if not condition:
            failures.append(message)

    root = tempfile.mkdtemp(prefix="watchnulls-")
    try:
        database = os.path.join(root, "data", "database")
        stored = 70

        def write_game(game, header, rows, watches=None, training=True, extra=lambda row: [], stored=stored):
            """`rows`: every draw's main numbers, oldest first, one a day; the newest `stored` are day files too."""
            first = datetime(2022, 1, 1)
            dates = [first.replace(year=2022 + i // 336, month=1 + (i % 336) // 28, day=1 + i % 28) for i in range(len(rows))]
            if training:
                folder = os.path.join(root, "data", "trainingData", game)
                os.makedirs(folder)
                with open(os.path.join(folder, f"{game}-gamedata-NL-2026.csv"), "w", encoding="utf-8") as handle:
                    handle.write("\ufeff" + header + "\n")
                    for date, row in reversed(list(zip(dates, rows))):        # newest first, as the exports are
                        handle.write(";".join([date.strftime("%Y-%m-%d")] + [str(v) for v in list(row) + extra(row)]) + "\n")
            os.makedirs(os.path.join(database, game))
            kept = list(zip(dates, rows))[-stored:]
            for index, (date, row) in enumerate(kept):
                ticket = [{"name": "A Model", "predictions": [[int(v) for v in kept[(index * 7) % stored][1]] + extra(row)]}]
                day = {"realResult": [int(v) for v in row] + extra(row), "currentPrediction": ticket, "newPrediction": ticket}
                if watches and index in watches:
                    day["anomalyWatch"] = watches[index]
                with open(os.path.join(database, game, f"{date.year}-{date.month}-{date.day}.json"), "w") as handle:
                    json.dump(day, handle)
            return [date.strftime("%Y-%m-%d") for date, _ in kept]

        ball = np.ones(45)
        ball[6] = 2.0
        lotto_rows = _fair_draws(rng, ("set", 1, 45, 6), 1200, 1, ball)[0]
        series = list(rng.normal(11.5, 0.22, 1200))
        series[1200 - 20 - 1] = 11.5 - 6 * 0.22        # the draw of the day file 20 before the newest
        watches = {index: anomaly_watch(_rolling_scores(series[:1200 - stored + index + 1]), numbers=lotto_rows[:1200 - stored + index + 1])
                   for index in range(stored - 40, stored)}
        watches[stored - 41] = {"model": "Autoencoder Model", "latest_z": -3.2, "min_z_recent": -3.2, "alert": True, "scores": []}
        lotto_days = write_game("lotto", "Datum;Nummer 1;Nummer 2;Nummer 3;Nummer 4;Nummer 5;Nummer 6;Bonus", lotto_rows, watches,
                                extra=lambda row: [next(n for n in range(1, 46) if n not in set(int(v) for v in row))])
        never = np.ones((3, 10))
        never[1, [3, 8]] = 0.0
        write_game("pick3", "Datum;Nummer 1;Nummer 2;Nummer 3", _fair_draws(rng, ("pick3", 0, 9, 3), 1500, 1, never)[0])
        write_game("eurodreams", "Datum;Nummer 1;Nummer 2;Nummer 3;Nummer 4;Nummer 5;Nummer 6;DreamNumber",
                   _fair_draws(rng, ("set", 1, 40, 6), stored, 1)[0], training=False, extra=lambda row: [1])
        write_game("crypto", "Datum;Nummer 1;Nummer 2;Nummer 3;Nummer 4;Nummer 5", rng.integers(0, 10, size=(400, 5)))
        viking = np.ones(48)
        viking[11] = 2.0
        write_game("vikinglotto", "Datum;Nummer 1;Nummer 2;Nummer 3;Nummer 4;Nummer 5;Nummer 6;Viking",
                   _fair_draws(rng, ("set", 1, 48, 6), 900, 1, viking)[0], extra=lambda row: [3], stored=25)
        write_game("cryptoweek", "Datum;Nummer 1;Nummer 2;Nummer 3;Nummer 4;Nummer 5", rng.integers(0, 10, size=(200, 5)), stored=25)

        Helpers().generate_model_performance_report(database, combinationShuffles=0)
        with open(os.path.join(database, "modelPerformance.json"), "r") as handle:
            games = json.load(handle)["games"]

        watch = games["lotto"]["randomnessWatch"]
        tests = watch.get("tests") or {}
        check(watch.get("false_alarm") == FALSE_ALARM and watch.get("base") == "training" and watch.get("base_draws") == 1200 - 60
              and watch.get("no_test") is None and watch["entropy_norm"] is not None and watch["kl_vs_history"] is not None,
              f"lotto: the base is the training history before the window: {dict(watch, trend=None, tests=None)}")
        history = tests.get("history_vs_fair") or {}
        check(history.get("p") is not None and history["p"] < 1e-4 and history["draws"] == 1200 and history["most"]["number"] == 7
              and history["source"] == "training" and history["from"] == "2022-01-01" and 1 < history["sees"] < 2,
              f"lotto, ball 7 at twice its weight: the report's history test {history}")
        check((tests.get("window_vs_fair") or {}).get("draws") == 60 and tests["window_vs_fair"]["df"] == 44 and tests["window_vs_fair"]["sees"] > 3
              and (tests.get("window_vs_before") or {}).get("base_draws") == 1200 - 60 and tests["window_vs_before"]["p"] is not None,
              f"lotto: the window's two tests {tests.get('window_vs_fair')} {tests.get('window_vs_before')}")
        check(len(watch["trend"]) == 2 and all(0 <= point["p_fair"] <= 1 and point["kl_vs_history"] is not None for point in watch["trend"])
              and watch["trend"][-1]["p_fair"] == tests["window_vs_fair"]["p"], f"lotto: every trend point carries its window's p: {watch['trend']}")
        pick = games["pick3"]["randomnessWatch"]["tests"]
        check(pick["history_vs_fair"]["p"] < 1e-10 and pick["history_vs_fair"]["position"] == 2 and len(pick["history_vs_fair"]["positions"]) == 3
              and pick["window_vs_fair"]["df"] == 9 and len(pick["window_vs_before"]["positions"]) == 3,
              f"pick3, two digits never drawn in position 2: {pick['history_vs_fair']}")
        dreams = games["eurodreams"]["randomnessWatch"]
        check(dreams["base"] is None and dreams["kl_vs_history"] is None and dreams["tests"]["window_vs_before"] is None
              and dreams["tests"]["history_vs_fair"]["source"] == "stored" and dreams["tests"]["history_vs_fair"]["draws"] == stored
              and dreams["tests"]["window_vs_fair"]["p"] is not None and dreams["kl_vs_uniform"] is not None,
              f"no training folder and 10 stored draws before the window: no base, no KL against it, the fair tests stay: {dict(dreams, trend=None)}")
        crypto = games["crypto"]["randomnessWatch"]
        check(crypto["tests"] is None and crypto["false_alarm"] is None and "market" in (crypto["no_test"] or "") and crypto["base"] == "training"
              and crypto["base_draws"] == 400 - 60 and crypto["entropy_norm"] is not None and crypto["kl_vs_history"] is not None
              and "p_fair" not in crypto["trend"][-1], f"a market: figures and no test: {dict(crypto, trend=None)}")

        short = games["vikinglotto"].get("randomnessWatch") or {}
        found = (short.get("tests") or {}).get("history_vs_fair") or {}
        check(short.get("window") is None and short.get("draws_total") == 25 and short.get("entropy_norm") is None and short.get("false_alarm") == FALSE_ALARM
              and short["tests"]["window_vs_fair"] is None and short["tests"]["window_vs_before"] is None and short.get("trend") == []
              and found.get("draws") == 900 and found.get("p") is not None and found["p"] < 1e-4 and found["most"]["number"] == 12 and found["source"] == "training",
              f"25 stored draws (no window yet): the training history is still tested, ball 12 at twice its weight rings: {dict(short, tests=found)}")
        check("randomnessWatch" not in games["cryptoweek"], "a market with fewer stored draws than a window has no watch")

        peak = games["lotto"]["lagAnalysis"]["A Model"]["peak"]
        last = games["lotto"]["lagAnalysis"]["A Model"]["history"][-1]
        check(peak["lags"] == 30 and 1.9 <= peak["z_flat"] <= 2.2 and 0 <= peak["z_quantile"] <= 1
              and peak["z_quantile"] == flat_peak(peak["z"], 30)["quantile"] and last["z_quantile"] == peak["z_quantile"]
              and "z_flat" not in last and "lags" not in last and last["z"] == peak["z"],
              f"the phase-shift peak carries its quantile among flat profiles, the kept run the quantile alone: {peak} / {last}")

        record = games["lotto"]["anomalyWatch"]
        check(record.get("rule") == ANOMALY_RULE and record["false_alarm"] == 0.01 and record["pool"] == 200 and record["judged"] is True
              and record["looks"] == 40 and record["since"] == lotto_days[stored - 40] and record["reset"] is None and record["date"] == lotto_days[-1]
              and [c["date"] for c in record["crossings"] if c["side"] == "low" and c["z"] < -4] == [lotto_days[stored - 21]]
              and record["crossings_total"] == len(record["crossings"]) <= 4 and record["expected"] == 0.4
              and (record["alert"] is False or record["crossings"][-1]["date"] == record["date"]),
              f"the autoencoder's record: one dated crossing in 40 looks, the old day before them not counted: {record}")
        check("anomalyWatch" not in games["pick3"] and "scores" not in record and "tail" not in record, "no watch without day files that carry one; no raw series in the report")
    except Exception as e:      # a crash is a failure of the check, with its reason
        import traceback
        failures.append(f"the report check crashed: {e.__class__.__name__}: {e}\n{traceback.format_exc()}")
    finally:
        shutil.rmtree(root, ignore_errors=True)
    return failures


if __name__ == "__main__":
    _self_check()
