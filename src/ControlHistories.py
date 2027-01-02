"""
Control histories: the data behind both Q0 (NullControls.py) and Q2
(RandomnessDiscrimination.py), in one place so the two experiments cannot
disagree about what "a fair draw" means.

Three kinds of history, all with the real calendar:

  real       what actually happened.
  synthetic  draws generated under the game's own rules, uniformly at
             random. No structure of any kind - not a trend, not a bias, not
             a repeat beyond chance.
  shuffled   the real draws, reordered as whole rows. Every marginal is
             preserved exactly (number frequencies, co-occurrence, how hot a
             number looks) and only the time order is destroyed. Where a
             game's special columns changed rule while its main numbers did
             not (Helpers.SPECIAL_ERA_START: the Euromillions stars on 27 Sep
             2016, the VikingLotto viking on 9 Jun 2021) the rows are
             reordered inside each rule era, never across the date (22 Dec
             2026, era_blocks): until then stars drawn from 1-9 and 1-11
             landed on today's dates and star 12 took 57% of its fair share
             there, so "every marginal" did not hold for the special columns
             inside the era a special-only fit reads.

The synthetic rules come from HyperoptStatistics.GAME_CONFIG for the main
numbers (the authoritative range and draw size), from today's special range
(Helpers.special_rule_labels) for the special columns - the Euromillions
stars, the EuroDreams dream number, the VikingLotto viking, the Joker+ zodiac
code - and from the real history for Lotto's unplayed bonus. Until 21 Dec
2026 the special columns took the range observed over the history too, which
gave the VikingLotto viking 1-8 though it is drawn from 1-5 since 9 Jun 2021
(Helpers.SPECIAL_ERA_START).

CAVEAT the README's own interpretation list already names: a synthetic
history reproduces TODAY's rules over the whole calendar, so where a game's
rules changed mid-history the two differ for that reason alone. Any
discrimination result has to be checked against the rule-change dates before
it is called evidence of anything.

THE MARKET GAMES (README roadmap item 4, M3) have no drawing rule to
simulate: their draws are return bins cut from prices (src/MarketGame.py), so
their "fair process" is the efficient-market prior - a geometric random walk.
  synthetic  per instrument, independent log returns drawn from a Gaussian
             with the instrument's own mean and standard deviation over the
             real history (matched volatility, no clustering, no cross-
             section, no drift beyond the mean), cut into bins by the game's
             own causal quantile rule - the same rule, so only the dynamics
             differ. Drifting volatility is one of them: the walk's bins are
             equally likely in every stretch, the real ones only over the
             history each day is cut from (src/MarketGame.py; until 25 Oct
             2026 this called the two "as equiprobable" as each other).
  shuffled   the real game days' returns reordered (the returns before the
             first kept game day - the warm-up, and with `recent` the game
             days before the window - stay in place) and cut into bins by the
             same causal rule: the returns' marginal and the cross-section of
             a day survive, volatility clustering, momentum and the drift of
             volatility across the game days die with the order. The bin
             frequencies are not kept: a market's are made by the order of
             its volatility. Until 26 Oct 2026 the days were reordered bins
             AND returns together, each day keeping the bins its returns were
             cut with in their original place, which the shuffled past's own
             edges disagreed with on a seventh to over a quarter of the slots
             (control_market says more). With `split` (28 Dec 2026, used by
             RandomnessDiscrimination.py alone) the kept days are reordered
             on either side of one draw and never across it.
Both carry their own <market>-returns.tsv next to the bins, so the rows that
model returns (src/MarketModels.py) run on a control as they run on the real
history.
"""

import os

import numpy as np
from dateutil.parser import parse as parse_date

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, os.pardir))

from src.Helpers import Helpers
from src.MarketGame import MIN_HISTORY, K_BINS, cut_game, read_returns_file, write_returns_file, history_needed
from HyperoptStatistics import GAME_CONFIG

helpers = Helpers()

CONTROL_ROOT = os.path.join(parent_dir, "data", "controls")


def training_path(game):
    return os.path.join(parent_dir, "data", "trainingData", game)


def _as_int(value):
    """CSV cell -> int, encoding Joker+'s zodiac name to its 0..11 code."""
    text = str(value).strip()
    return int(text) if text.lstrip("-").isdigit() else int(helpers.encode_zodiac(text))


def read_real_rows(game):
    """
    (header line, [(date string, [column values as written]), ...]) oldest
    first. The header is reused verbatim by the control files, so a control
    directory is indistinguishable in format from a real one.
    """
    path = training_path(game)
    rows, header = [], None
    for name in sorted(os.listdir(path)):
        if not name.endswith(".csv"):
            continue
        with open(os.path.join(path, name), "r", encoding="utf-8-sig") as handle:
            lines = [line.strip() for line in handle if line.strip()]
        if not lines:
            continue
        if header is None:
            header = lines[0]
        for line in lines[1:]:
            parts = line.split(";")
            if len(parts) < 2:
                continue
            try:
                parse_date(parts[0])
            except Exception:
                continue
            rows.append((parts[0], parts[1:]))
    rows.sort(key=lambda row: parse_date(row[0]))
    return header, current_era(game, rows)


_ERA_NOTED = set()      # games whose dropped era this process has already reported

# The first draw under today's rules, for a game that once had other rules
# which the number range alone does not always betray: a 20-of-80 keno draw
# lies wholly inside 1-70 about one time in twenty, and two of the 58 old
# draws do. Rows dated before this are dropped together with the ones whose
# numbers fall outside the configured range. One table for the models and
# the controls: Helpers.GAME_ERA_START (Helpers.load_data applies it too).
ERA_START = Helpers.GAME_ERA_START


def control_seed(value, today=None):
    """
    The first seed of a control run, from the scripts' --seed: an integer, or
    "weekly" - (ISO year x 100 + ISO week of the weekend's Saturday) x 10000
    + 1, a fresh block of seeds every week that no other week shares (13 Oct
    2026). The week is the Saturday on or before the day, so the Sunday plan's
    catch-up (jobs.js, to Tuesday 09:00) and a run past midnight keep their
    weekend's block; a midweek hand run given "weekly" shares that weekend's
    block, so give a hand run a number. A block is 10,000 seeds wide: Q2's
    +1000 null side and the feature control's +1000 x (repeat + 1) noise
    seeds stay inside it (up to 9 repeats). With a fixed first
    seed the Sunday plan rebuilt the same synthetic histories every week and
    only appended the newest draws, so "watch it next week" re-ran one test
    instead of drawing a new one, and the Q2 null band of the long games came
    out byte-identical week after week. A hand run keeps the reproducible
    default (1); the seeds used are in every record.
    """
    if str(value).strip().lower() == "weekly":
        from datetime import date as _date, timedelta as _timedelta
        day = today or _date.today()
        saturday = day - _timedelta(days=(day.weekday() - 5) % 7)
        year, week, _ = saturday.isocalendar()
        return (year * 100 + week) * 10000 + 1
    return int(value)


def repetitions_for(game, repetitions, market_repetitions=0):
    """How many control histories a game gets: --market-repetitions for the market games when set (their histories cost minutes, and three seeds left the shuffled band to the luck of one seed), else -n."""
    if market_repetitions and helpers.is_market_game(game):
        return max(1, int(market_repetitions))
    return max(1, int(repetitions))


def current_era(game, rows):
    """
    The rows of today's game only. A draw dated before the game's ERA_START,
    or whose main numbers fall outside the configured range, belongs to an
    earlier version of the game and is dropped. Keno drew 20 of 1-80 until
    8 March 2008 and 20 of 1-70 since: 58 draws in the 2008 file, 56 of them
    with numbers above 70. Carried into a control, the old draws would get
    synthetic replacements generated under today's rules on their dates, and
    the shuffled control would scatter 1-80 draws across the window the rows
    are scored on. Lotto drew 6 of 1-42 until 1 October 2011 and 6 of 1-45
    since: its 1747 earlier draws are dropped by date (13 Oct 2026; their
    numbers all lie inside 1-42, so the range check alone would keep them).
    Says what it dropped, once per game and process; the other games lose
    nothing (checked 5 Oct 2026, again 13 Oct 2026).
    """
    cfg = GAME_CONFIG.get(game)
    if not cfg:
        return rows
    low, high, size = cfg["min"], cfg["max"], cfg["draw_size"]
    since = parse_date(ERA_START[game]) if game in ERA_START else None
    kept, dropped = [], []
    for date, columns in rows:
        if since is not None and parse_date(date) < since:
            dropped.append(date)
            continue
        try:
            main = [_as_int(value) for value in columns[:size]]
        except Exception:
            kept.append((date, columns))      # not this function's business
            continue
        if main and all(low <= value <= high for value in main):
            kept.append((date, columns))
        else:
            dropped.append(date)
    if dropped and game not in _ERA_NOTED:
        _ERA_NOTED.add(game)
        rule = f"before {ERA_START[game]} or " if game in ERA_START else ""
        print(f"{game}: {len(dropped)} draw(s) {rule}with numbers outside {low}-{high} dropped as an earlier version "
              f"of the game ({dropped[0]} .. {dropped[-1]})")
    return kept


def column_ranges(rows, first, count):
    """Observed [min, max] per trailing column over the real history."""
    ranges = []
    for offset in range(count):
        values = []
        for _, columns in rows:
            if first + offset < len(columns):
                try:
                    values.append(_as_int(columns[first + offset]))
                except Exception:
                    continue
        ranges.append((min(values), max(values)) if values else (0, 0))
    return ranges


def trailing_ranges(game, rows, cfg):
    """
    [low, high] per trailing column of a synthetic draw: Lotto's bonus as observed over the real history
    (column_ranges), the special columns from today's rules (Helpers.special_rule_labels, 21 Dec 2026). The observed
    range gave the VikingLotto viking 1-8 - eleven draws until 2 Jun 2021 - while every draw since 9 Jun 2021 is 1-5.
    """
    skip_last, special_count = cfg["skip_last_columns"], cfg["special_column_count"]
    ranges = column_ranges(rows, cfg["draw_size"], skip_last + special_count)
    if special_count > 0:
        labels = helpers.special_rule_labels(game)
        ranges[skip_last:skip_last + special_count] = [(int(min(labels)), int(max(labels)))] * special_count
    return ranges


def synthetic_row(rng, cfg, positional, trailing, special_count, skip_last):
    """One draw under the game's own rules and nothing else."""
    low, high = cfg["min"], cfg["max"]
    if positional:
        # Digits drawn with replacement, in drawn order: repeats are normal
        # and the order is what pays.
        main = [int(v) for v in rng.integers(low, high + 1, size=cfg["draw_size"])]
    else:
        main = sorted(int(v) for v in rng.choice(range(low, high + 1), size=cfg["draw_size"], replace=False))
    return main + synthetic_extra(rng, cfg, main, trailing, special_count, skip_last)


def synthetic_extra(rng, cfg, main, trailing, special_count, skip_last):
    """
    The columns behind the main numbers of one fair draw: Lotto's bonus, then
    the special number(s). Taken out of synthetic_row on 2 Jan 2027 so that a
    history whose main numbers come from elsewhere (a planted history,
    src/PlantedControl.write_history) gets its trailing columns from the one
    fair generator there is and not from a second copy of the rules.
    synthetic_row draws them through here in the same order as before, so
    every seed gives the draws it always gave (the self-check holds seven
    games against their values of before the change).
    """
    low, high = cfg["min"], cfg["max"]
    extra = []
    if skip_last > 0:
        # Lotto's bonus: same pool, never one of the six.
        pool = [n for n in range(low, high + 1) if n not in set(main)]
        extra.extend(int(v) for v in rng.choice(pool, size=skip_last, replace=False))
    if special_count > 0:
        specials = trailing[skip_last:skip_last + special_count]
        if special_count > 1:
            # Euromillions' two stars: distinct, from one shared range.
            lo = min(r[0] for r in specials)
            hi = max(r[1] for r in specials)
            extra.extend(sorted(int(v) for v in rng.choice(range(lo, hi + 1), size=special_count, replace=False)))
        else:
            lo, hi = specials[0]
            extra.append(int(rng.integers(lo, hi + 1)))
    return extra


# The seven lottery games, and the band a fair history's counts must stay in (2 Jan 2027): a chi-square between the
# 0.1% and the 99.9% point of its distribution. Two-sided on purpose: counts that are too even (a generator that
# walks through the numbers) are as unfair as counts that are too uneven.
LOTTERY_GAMES = ("lotto", "euromillions", "eurodreams", "vikinglotto", "keno", "pick3", "jokerplus")
FAIR_TAIL = 0.001


def rule_faults(game, draws):
    """
    What breaks the game's drawing rule in `draws` (every column of the game's files, as control_draws gives them):
    [(index, words), ...], empty for a legal history (2 Jan 2027). The rules a fair generator has to keep and a
    written history has to carry: the game's number of columns; the main numbers inside the game's range; on a set
    game all different and stored ascending, as the year files are; Lotto's bonus inside the range and never one
    of the six; the special number(s) inside today's range (Helpers.special_rule_labels: stars 1-12, dream number
    1-5, viking 1-5, sign 0-11) and Euromillions' two stars different, stored ascending. One fault per draw, the
    first it meets.
    """
    cfg = GAME_CONFIG[game]
    low, high, size = cfg["min"], cfg["max"], cfg["draw_size"]
    skip_last, special_count = cfg["skip_last_columns"], cfg["special_column_count"]
    positional = helpers.is_positional_game(game)
    labels = set(int(v) for v in helpers.special_rule_labels(game)) if special_count else set()
    faults = []
    for index, draw in enumerate(draws):
        row = [int(v) for v in draw]
        main, bonus, special = row[:size], row[size:size + skip_last], row[size + skip_last:]
        said = None
        if len(row) != size + skip_last + special_count:
            said = f"{len(row)} columns, the game has {size + skip_last + special_count}"
        elif any(not low <= v <= high for v in main):
            said = f"a main number outside {low}-{high}"
        elif not positional and len(set(main)) != size:
            said = "a main number twice"
        elif not positional and main != sorted(main):
            said = "the main numbers are not stored ascending"
        elif any(not low <= v <= high for v in bonus):
            said = f"a bonus outside {low}-{high}"
        elif set(bonus) & set(main) or len(set(bonus)) != len(bonus):
            said = "the bonus is one of the numbers drawn"
        elif any(v not in labels for v in special):
            said = f"a special number outside {min(labels)}-{max(labels)}"
        elif special_count > 1 and len(set(special)) != special_count:
            said = "a special number twice"
        elif special_count > 1 and special != sorted(special):
            said = "the special numbers are not stored ascending"
        if said:
            faults.append((index, said))
    return faults


def frequency_reading(game, draws):
    """
    How far the counts of `draws` lie from a fair draw's, per part of the row: {"main" | "bonus" | "special":
    (chi-square, degrees of freedom)} (2 Jan 2027). A positional game: the digit counts of each position, summed
    over the positions (positions x (K - 1) degrees). A set of k different numbers out of K: the counts of the K
    numbers, times (K - 1) / (K - k) - numbers drawn without putting them back spread less than independent ones,
    by exactly that factor - on K - 1 degrees; the two stars the same way. A value outside the range is not counted
    here: rule_faults names it.
    """
    cfg = GAME_CONFIG[game]
    low, high, size = cfg["min"], cfg["max"], cfg["draw_size"]
    skip_last, special_count = cfg["skip_last_columns"], cfg["special_column_count"]
    rows = np.asarray([[int(v) for v in draw] for draw in draws], dtype=int)
    n = len(rows)

    def chi(values, labels, drawn):
        counts = np.array([int(np.sum(values == v)) for v in labels], dtype=float)
        expected = n * drawn / len(labels)
        return float(np.sum((counts - expected) ** 2 / expected)) * (len(labels) - 1) / (len(labels) - drawn), len(labels) - 1

    numbers = list(range(low, high + 1))
    reading = {}
    if helpers.is_positional_game(game):
        parts = [chi(rows[:, p], numbers, 1) for p in range(size)]
        reading["main"] = (sum(stat for stat, _ in parts), sum(df for _, df in parts))
    else:
        reading["main"] = chi(rows[:, :size], numbers, size)
    if skip_last:
        reading["bonus"] = chi(rows[:, size:size + skip_last], numbers, skip_last)
    if special_count:
        reading["special"] = chi(rows[:, size + skip_last:size + skip_last + special_count],
                                 sorted(int(v) for v in helpers.special_rule_labels(game)), special_count)
    return reading


def chi_square_band(df, tail=FAIR_TAIL):
    """(low, high): the `tail` and 1 - `tail` points of a chi-square on df degrees of freedom."""
    from scipy.stats import chi2
    return float(chi2.ppf(tail, df)), float(chi2.ppf(1.0 - tail, df))


def unfair_counts(game, draws, tail=FAIR_TAIL):
    """The parts of frequency_reading outside the band: {part: (chi-square, low, high)}, empty for counts a fair draw gives."""
    out = {}
    for part, (stat, df) in frequency_reading(game, draws).items():
        low, high = chi_square_band(df, tail)
        if not low <= stat <= high:
            out[part] = (round(stat, 1), round(low, 1), round(high, 1))
    return out


def repeat_share(game, draws=None):
    """
    How often a draw of a positional game shows a digit twice: counted on `draws` (the main digits), or - without
    them - what digits drawn with replacement give, 1 - K! / ((K - k)! K^k): 0.28 on Pick3, 0.8488 on Joker+'s six.
    """
    cfg = GAME_CONFIG[game]
    size, classes = cfg["draw_size"], cfg["max"] - cfg["min"] + 1
    if draws is None:
        different = 1.0
        for taken in range(size):
            different *= (classes - taken) / classes
        return 1.0 - different
    return float(np.mean([len(set(int(v) for v in draw[:size])) < size for draw in draws]))


def control_market(game, mode, seed, recent=None, source=None, split=None):
    """
    A market game's control history: (dates, draws, returns days, returns
    matrix, symbols). The draws are the kept game days' bins (real, or cut
    by the game's causal rule from a geometric random walk or from the real
    returns reordered - causal_bins), the returns are the
    matching <market>-returns.tsv content - every aligned day, the warm-up
    before the first game day included, so the market rows can be fitted on
    the control exactly as on the real history.

    split (shuffled only, 2026-12-28): a function of the number of kept game
    days giving the first index of the second part; the days are then
    reordered inside each part and never across it. Q2 cuts its training and
    its held-out windows there: the bin mix of a market drifts, and one
    permutation over both parts removed that drift from the control only, so
    the reordered history separated better than the real one (shares, 27 Dec
    2026: 0.738 against 0.636) and set a bar serial structure could not
    clear. Without it a seed draws the one permutation it always drew: every
    other control stays what it was, seed for seed.
    """
    if split is not None and mode != "shuffled":
        raise ValueError(f"split is the shuffled control's, not the {mode} one's")
    folder = source or training_path(game)
    _, rows = read_real_rows(game) if source is None else _read_rows_from(folder)
    found = read_returns_file(folder, game)
    if found is None:
        raise FileNotFoundError(f"{folder}: no {game}-returns.tsv - a market control needs the returns the bins were cut from")
    days, matrix, symbols = found
    matrix = np.asarray(matrix, dtype=float)
    if recent:
        rows = rows[-int(recent):]
    kept_dates = [date for date, _ in rows]
    rng = np.random.default_rng(seed)
    index = {d: i for i, d in enumerate(days)}

    if mode == "real":
        draws = [[_as_int(v) for v in columns] for _, columns in rows]
        return kept_dates, draws, list(days), matrix, list(symbols)

    if mode == "synthetic":
        mean, sd = matrix.mean(axis=0), matrix.std(axis=0)
        synthetic = rng.normal(0.0, 1.0, size=matrix.shape) * sd + mean
        return kept_dates, causal_bins(game, days, synthetic, kept_dates), list(days), synthetic, list(symbols)

    if mode == "shuffled":
        # The permutation is still the seed's only draw, so a seed reorders
        # the same days it did before 26 Oct 2026; only the bins changed.
        order = parts_order(len(rows), split, rng)
        shuffled = matrix.copy()
        for target_date, source_i in zip(kept_dates, order):
            source_date = rows[source_i][0]
            if target_date not in index or source_date not in index:
                raise ValueError(f"{game}: game day {target_date} or {source_date} is missing from the returns file")
            shuffled[index[target_date]] = matrix[index[source_date]]
        # Re-cut from the shuffled returns, as the synthetic walk is (26 Oct
        # 2026). Until then each day carried the bins its returns had been cut
        # with in their ORIGINAL place - edges from the returns before the
        # original date - so a shuffled day's bins disagreed with the edges
        # its own shuffled past gives: agreement with a causal re-cut over the
        # last 120 game days was 0.72-0.76 on crypto, 0.82-0.86 on shares,
        # 0.73-0.84 on cryptoweek and 0.82-0.86 on sharesweek (the 25 Oct
        # run's five seeds; the synthetic control 1.000). The rows that turn
        # returns into bins (GARCH, the Regime HMM rows:
        # MarketModels.edges_for_next_day) were scored against edges they
        # never saw; the frequency rows read bins only and were not hurt.
        # What survives now is the returns' marginal, exactly; the bin
        # frequencies do not, and should not: a market's bin frequencies are
        # made by the ORDER of its volatility (a calm stretch binned against a
        # wild past over-fills the middle bins, src/MarketGame.py), which is
        # what this control exists to destroy. Q2 reads the bins only, so its
        # market "marginals control" moved with them (over its 1000-draw
        # window the bin shares by a total variation of 0.006-0.035).
        return kept_dates, causal_bins(game, days, shuffled, kept_dates), list(days), shuffled, list(symbols)

    raise ValueError(f"unknown control mode {mode}")


def parts_order(count, split, rng):
    """The shuffled market control's order over `count` days: one permutation, or with `split` one per part (control_market)."""
    if split is None:
        return rng.permutation(count)
    at = int(split(count))
    if not 0 < at < count:
        raise ValueError(f"the split {at} leaves an empty part of {count} days")
    return np.concatenate([rng.permutation(at), at + rng.permutation(count - at)])


def causal_bins(game, days, matrix, kept_dates):
    """
    The kept game days' bins cut from `matrix` by the game's own causal rule
    (MarketGame.cut_game: day t's edges are the quantiles of the returns
    before t, from history_needed(game) on - MIN_WEEK_HISTORY weeks for a
    week game, MIN_HISTORY days for a daily market). The one cut both
    generated market controls go through, so a control's bins are always
    what its own returns file says they are, as on the real history.
    """
    cut = {day["date"]: day["bins"] for day in cut_game(days, matrix, k=K_BINS, min_history=history_needed(game))}
    missing = [d for d in kept_dates if d not in cut]
    if missing:
        raise ValueError(f"{game}: {len(missing)} game day(s) have no cut under the returns file (first {missing[0]}) - "
                         "the game files and the returns file disagree; MarketsDaily.py --no-fetch rewrites both")
    return [list(cut[d]) for d in kept_dates]


def _read_rows_from(folder):
    """read_real_rows for an explicit folder (the self-check's temporary market)."""
    rows, header = [], None
    for name in sorted(os.listdir(folder)):
        if not name.endswith(".csv"):
            continue
        with open(os.path.join(folder, name), "r", encoding="utf-8-sig") as handle:
            lines = [line.strip() for line in handle if line.strip()]
        if not lines:
            continue
        if header is None:
            header = lines[0]
        for line in lines[1:]:
            parts = line.split(";")
            if len(parts) >= 2:
                rows.append((parts[0], parts[1:]))
    rows.sort(key=lambda row: parse_date(row[0]))
    return header, rows


def era_blocks(game, dates):
    """
    [(start, stop), ...]: the index ranges of `dates` (oldest first) inside which the game's special columns were
    drawn under one rule (Helpers.SPECIAL_ERA_START) - one range for a game whose special rule never changed, and
    for a window cut wholly on one side of the date.
    """
    since = Helpers.SPECIAL_ERA_START.get(game)
    if not since:
        return [(0, len(dates))]
    first = parse_date(since)
    split = sum(1 for date in dates if parse_date(date) < first)
    return [(start, stop) for start, stop in ((0, split), (split, len(dates))) if stop > start]


def shuffled_order(game, dates, rng):
    """
    The shuffled control's order: for each date, the index of the real row that lands on it. Whole rows are
    permuted inside each special-rule era (era_blocks) and never across it, so the special columns of every era
    keep their own frequencies on their own dates (22 Dec 2026). Until then one permutation ran over the whole
    history: Euromillions stars drawn from 1-9 and 1-11 landed on dates after 27 Sep 2016, where star 12 then took
    4.6-4.7% of the star slots against 8.7% in the real draws, and ten VikingLotto vikings above 5 landed after
    9 Jun 2021. A game with one era draws the single permutation it always drew, so its shuffled histories are
    unchanged seed for seed; Euromillions and VikingLotto get other orders than before for the same seed (a series
    break for their shuffled control, in law nothing changes for the main numbers of a fair draw).
    """
    order = []
    for start, stop in era_blocks(game, dates):
        order.extend(start + int(index) for index in rng.permutation(stop - start))
    return order


def control_draws(game, mode, seed, recent=None, split=None):
    """
    (dates, draws) for one control history, in memory: every column, ints,
    oldest first, the real calendar. `mode` is "real", "synthetic" or
    "shuffled". A market game's history comes from control_market.

    `recent` keeps only the newest N draws, and it is applied BEFORE the mode,
    which is load-bearing for the shuffled control. Permuting the whole
    history and then taking its newest N gives a random sample of every era
    the game ever had - measured on lotto's last 600: per-number counts with
    a standard deviation of 13.5 against the real 9.1, chi-square p < 0.0001,
    i.e. a control that no longer shares the marginals it exists to preserve.
    Cutting first and shuffling inside the window keeps "same draws, same
    frequencies, different order" true - for a lottery game, whose rows are
    reordered inside each special-rule era of the window (shuffled_order,
    22 Dec 2026); a market's
    shuffled control reorders the window's returns and re-cuts their bins
    (control_market, 26 Oct 2026), so its bin frequencies move a little.

    `split`: a market's shuffled control reordered in two parts
    (control_market, 2026-12-28); a lottery game takes none.
    """
    if helpers.is_market_game(game):
        dates, draws, _, _, _ = control_market(game, mode, seed, recent=recent, split=split)
        return dates, draws
    if split is not None:
        raise ValueError(f"{game}: only a market's shuffled control is reordered in parts")
    cfg = GAME_CONFIG[game]
    _, rows = read_real_rows(game)
    if recent:
        rows = rows[-int(recent):]
    positional = helpers.is_positional_game(game)
    skip_last, special_count = cfg["skip_last_columns"], cfg["special_column_count"]
    trailing = trailing_ranges(game, rows, cfg)
    rng = np.random.default_rng(seed)

    if mode == "synthetic":
        draws = [synthetic_row(rng, cfg, positional, trailing, special_count, skip_last) for _ in rows]
    elif mode == "shuffled":
        # whole rows, reordered inside each special-rule era (22 Dec 2026, shuffled_order)
        draws = [[_as_int(v) for v in rows[index][1]] for index in shuffled_order(game, [date for date, _ in rows], rng)]
    elif mode == "real":
        draws = [[_as_int(v) for v in columns] for _, columns in rows]
    else:
        raise ValueError(f"unknown control mode {mode}")
    return [date for date, _ in rows], draws


def main_numbers(game, draws):
    """Just the played numbers - trailing bonus/special columns dropped."""
    return [draw[:GAME_CONFIG[game]["draw_size"]] for draw in draws]


def build_control_dataset(game, mode, seed, root=None, recent=None):
    """
    Writes one control history as CSVs that Helpers.load_data reads exactly
    like the real ones, and returns (directory, number of draws). Same dates
    in the same order: only the numbers are replaced (synthetic) or reordered
    (shuffled; for a market the returns are reordered and the bins re-cut
    from them, control_market), so anything date-derived is identical and
    each control differs from the real history in exactly one respect.
    """
    header, rows = read_real_rows(game)
    if recent:
        rows = rows[-int(recent):]
    returns = None
    if helpers.is_market_game(game):
        _, draws, days, matrix, symbols = control_market(game, mode, seed, recent=recent)
        returns = (days, matrix, symbols)
    else:
        _, draws = control_draws(game, mode, seed, recent=recent)
    directory = os.path.join(root or CONTROL_ROOT, game, f"{mode}-seed{seed}")
    os.makedirs(directory, exist_ok=True)
    for stale in os.listdir(directory):
        os.remove(os.path.join(directory, stale))
    with open(os.path.join(directory, f"{game}-control.csv"), "w", encoding="utf-8") as handle:
        handle.write(header + "\n")
        for (date, _), draw in zip(rows, draws):
            handle.write(";".join([date] + [str(value) for value in draw]) + "\n")
    if returns is not None:
        # the market rows model these; the control carries its own
        write_returns_file(*returns, directory, game)
    return directory, len(rows)


# What synthetic_row gave for seed 20270102 on its first 500 draws before its trailing columns moved into
# synthetic_extra (2 Jan 2027, commit cd2c8578): the first 16 hex digits of the SHA-256 of the draws as JSON. A
# change here is a change of every synthetic control history of that game, seed for seed - a series break to decide
# on, never a side effect.
_SYNTHETIC_BEFORE = {"lotto": "a0ed0ff092e865f6", "euromillions": "65a2915c532accae", "eurodreams": "84dd65dcb4835b12",
                     "vikinglotto": "e11b1c5bb416b720", "keno": "dfc2eabb937dde88", "pick3": "e5f560bab271f7c6",
                     "jokerplus": "6fda91d2c311e613"}


def _self_check_fair_rules():
    """
    The rules of the fair generators, game by game (2 Jan 2027). Until then the self-check held the special ranges and
    nothing else of a synthetic draw: a generator that drew a star twice, a bonus among the six or digits without
    repeats would have passed, and every 'at chance' read against it would have been read against another game.
    4,000 draws per game from one fixed seed:
      - every draw legal (rule_faults): Euromillions' two stars different and inside 1-12, Lotto's bonus never one
        of the six, Keno 20 different numbers of 1-70, the viking inside 1-5, the sign inside 0-11
      - Pick3 and Joker+ digits come with replacement: a digit shows twice in a draw at the fair rate (0.28 and
        0.8488), within 4 standard errors
      - the counts of the main numbers, the bonus and the special numbers are a fair draw's: chi-square between
        the 0.1% and the 99.9% point (FAIR_TAIL)
      - every seed gives the draws it gave before synthetic_extra was taken out (_SYNTHETIC_BEFORE)
    Each pin is shown to fail on the generator it guards against, built here.
    """
    import hashlib
    import json
    import math
    assert set(LOTTERY_GAMES) == {g for g in GAME_CONFIG if not helpers.is_market_game(g)}, "the seven lottery games of the tuner's table"
    count = 4000
    fair = {}
    for game in LOTTERY_GAMES:
        cfg = GAME_CONFIG[game]
        positional = helpers.is_positional_game(game)
        skip_last, special_count, size = cfg["skip_last_columns"], cfg["special_column_count"], cfg["draw_size"]
        trailing = trailing_ranges(game, [], cfg)
        rng = np.random.default_rng(20270102)
        rows = [synthetic_row(rng, cfg, positional, trailing, special_count, skip_last) for _ in range(count)]
        fair[game] = rows
        assert hashlib.sha256(json.dumps(rows[:500]).encode()).hexdigest()[:16] == _SYNTHETIC_BEFORE[game], f"{game}: a seed no longer gives the draws it gave"
        # the trailing columns alone, behind main numbers that are given: the same generator, the same rules
        again = np.random.default_rng(7)
        behind = [synthetic_extra(again, cfg, row[:size], trailing, special_count, skip_last) for row in rows[:500]]
        assert all(len(extra) == skip_last + special_count for extra in behind) and rule_faults(game, [row[:size] + extra for row, extra in zip(rows, behind)]) == [], game
        assert rule_faults(game, rows) == [], (game, rule_faults(game, rows)[:3])
        assert unfair_counts(game, rows) == {}, (game, unfair_counts(game, rows))
        reading = frequency_reading(game, rows)
        assert set(reading) == {"main"} | ({"bonus"} if skip_last else set()) | ({"special"} if special_count else set()), (game, sorted(reading))
        values = np.array(rows)
        assert values[:, :size].min() == cfg["min"] and values[:, :size].max() == cfg["max"], f"{game}: both ends of the range are drawn"
        if special_count:
            labels = [int(v) for v in helpers.special_rule_labels(game)]
            assert sorted(set(values[:, -special_count:].ravel().tolist())) == labels, f"{game}: every special value of today's range is drawn, none outside"
        if positional:
            expected, seen = repeat_share(game), repeat_share(game, rows)
            assert abs(seen - expected) < 4 * math.sqrt(expected * (1 - expected) / count), (game, seen, expected)
    assert abs(repeat_share("pick3") - 0.28) < 1e-12 and abs(repeat_share("jokerplus") - 0.8488) < 1e-12
    assert chi_square_band(44)[0] < 44 < chi_square_band(44)[1] and abs(chi_square_band(1, 0.05)[1] - 3.841) < 0.001
    # the ranges by name, as the rules state them
    em, lotto, keno, viking, joker = (np.array(fair[g]) for g in ("euromillions", "lotto", "keno", "vikinglotto", "jokerplus"))
    assert em.shape == (count, 7) and (em[:, 5] < em[:, 6]).all() and em[:, 5:].min() == 1 and em[:, 5:].max() == 12
    assert lotto.shape == (count, 7) and all(row[6] not in row[:6] and 1 <= row[6] <= 45 for row in lotto.tolist())
    assert keno.shape == (count, 20) and all(len(set(row)) == 20 for row in keno.tolist()) and keno.min() == 1 and keno.max() == 70
    assert set(viking[:, 6].tolist()) == {1, 2, 3, 4, 5} and set(joker[:, 6].tolist()) == set(range(12)) and joker[:, :6].max() == 9
    assert set(np.array(fair["eurodreams"])[:, 6].tolist()) == {1, 2, 3, 4, 5}
    # a synthetic history carries today's special range on every date, also before the special era began (the
    # caveat at the top): the range does not come from the dates or the rows it is given
    old_rows = [("2012-05-04", ["1", "2", "3", "4", "5", "2", "9"])]
    assert trailing_ranges("euromillions", old_rows, GAME_CONFIG["euromillions"]) == [(1, 12), (1, 12)]
    assert trailing_ranges("vikinglotto", [("2020-01-01", ["1", "2", "3", "4", "5", "6", "8"])], GAME_CONFIG["vikinglotto"]) == [(1, 5)]

    # --- each pin fails on the generator it guards against ---
    def broken(game, change):
        rows = [list(row) for row in fair[game]]
        change(rows[17])
        return rule_faults(game, rows)

    def put(index, value):
        return lambda row: row.__setitem__(index, value(row) if callable(value) else value)
    for game, change, words in (
            ("euromillions", put(6, lambda row: row[5]), "a special number twice"),                     # a star drawn twice
            ("euromillions", put(6, 13), "a special number outside 1-12"),
            ("euromillions", lambda row: row.__setitem__(slice(5, 7), [9, 4]), "the special numbers are not stored ascending"),
            ("lotto", put(6, lambda row: row[2]), "the bonus is one of the numbers drawn"),
            ("lotto", put(6, 46), "a bonus outside 1-45"),
            ("lotto", put(5, lambda row: row[4]), "a main number twice"),
            ("keno", put(19, lambda row: row[18]), "a main number twice"),
            ("keno", put(19, 71), "a main number outside 1-70"),                                        # the 1-80 game of before 2008
            ("keno", lambda row: row.pop(), "19 columns, the game has 20"),
            ("keno", lambda row: row.__setitem__(slice(0, 2), [row[1], row[0]]), "the main numbers are not stored ascending"),
            ("vikinglotto", put(6, 6), "a special number outside 1-5"),                                 # the viking of before 9 June 2021
            ("eurodreams", put(6, 0), "a special number outside 1-5"),
            ("jokerplus", put(6, 12), "a special number outside 0-11"),
            ("jokerplus", put(0, 10), "a main number outside 0-9"),
            ("pick3", put(2, -1), "a main number outside 0-9")):
        assert broken(game, change) == [(17, words)], (game, words, broken(game, change))
    # the synthetic viking as it was drawn until 21 Dec 2026, from the range the history shows (1-8): not today's game
    old_viking = np.random.default_rng(3)
    drawn = [synthetic_row(old_viking, GAME_CONFIG["vikinglotto"], False, [(1, 8)], 1, 0) for _ in range(200)]
    assert rule_faults("vikinglotto", drawn) and {words for _, words in rule_faults("vikinglotto", drawn)} == {"a special number outside 1-5"}
    # digits drawn WITHOUT replacement: every draw is legal and every digit as frequent as it should be - only the
    # repeats say it, there are none
    for game in ("pick3", "jokerplus"):
        cfg = GAME_CONFIG[game]
        no_repeat = np.random.default_rng(5)
        rows = [[int(v) for v in no_repeat.choice(10, size=cfg["draw_size"], replace=False)] + ([int(no_repeat.integers(0, 12))] if game == "jokerplus" else [])
                for _ in range(count)]
        expected = repeat_share(game)
        assert rule_faults(game, rows) == [] and repeat_share(game, rows) == 0.0
        assert abs(repeat_share(game, rows) - expected) > 4 * math.sqrt(expected * (1 - expected) / count), game
    # counts that are not a fair draw's: Lotto with 45 left out (the 6-of-42 game's kind of fault), a number drawn half
    # again as often, and counts that are too even (every number in turn)
    rng = np.random.default_rng(9)
    short_pool = [sorted(int(v) for v in rng.choice(range(1, 45), size=6, replace=False)) + [45] for _ in range(count)]
    assert "main" in unfair_counts("lotto", short_pool) and "bonus" in unfair_counts("lotto", short_pool)
    weights = np.ones(45)
    weights[6] = 1.5
    tilted = [sorted(int(v) + 1 for v in rng.choice(45, size=6, replace=False, p=weights / weights.sum())) for _ in range(count)]
    tilted = [row + [next(n for n in range(1, 46) if n not in row)] for row in tilted]
    assert rule_faults("lotto", tilted) == [] and "main" in unfair_counts("lotto", tilted), frequency_reading("lotto", tilted)
    in_turn = [[(t + p) % 10 for p in range(3)] for t in range(count)]
    assert rule_faults("pick3", in_turn) == [] and unfair_counts("pick3", in_turn)["main"][0] < chi_square_band(27)[0], "too even is outside the band too"
    tilted_star = [row[:5] + sorted(int(v) + 1 for v in rng.choice(12, size=2, replace=False, p=np.array([2.0] + [1.0] * 11) / 13.0)) for row in fair["euromillions"]]
    assert rule_faults("euromillions", tilted_star) == [] and set(unfair_counts("euromillions", tilted_star)) == {"special"}
    # the factor for numbers drawn without putting them back: on Keno (20 of 70) the plain chi-square of a fair history
    # averages 50, below its 69 degrees - unscaled, the band would sit 19 too high, a fair history would read nearer
    # to 'too even' than it is and a real tilt would partly hide
    whole = frequency_reading("keno", fair["keno"])["main"][0]
    plain = whole * (70 - 20) / (70 - 1)
    assert plain < whole and abs(plain - 50) < 25, plain
    # ... one history cannot show the factor (this one reads 42.6 unscaled, inside the band of 38.3 to 111.1), so it is
    # held on the mean over the 20 blocks of 200 draws (2 Jan 2027): 69 with the factor, within 4 standard errors
    # (sqrt(2 x 69 / 20) = 2.6 each); 50 without it, more than 4 of them away
    blocks = [frequency_reading("keno", fair["keno"][start:start + 200])["main"][0] for start in range(0, count, 200)]
    spread = math.sqrt(2 * 69 / len(blocks))
    assert len(blocks) == 20 and abs(np.mean(blocks) - 69) < 4 * spread, np.mean(blocks)
    assert abs(np.mean(blocks) * (70 - 20) / (70 - 1) - 69) > 4 * spread, "without the factor the blocks average near 50"

    # --- through the year files: a written fair history is a source the controls read as they read the real draws ---
    import tempfile
    try:
        from src import PlantedControl as planted
    except ImportError:  # run from src/
        import PlantedControl as planted
    global training_path
    real_training_path = training_path
    with tempfile.TemporaryDirectory() as tmp:
        training_path = lambda game: os.path.join(tmp, game)     # noqa: E731 - read_real_rows reads it by name
        try:
            for game in LOTTERY_GAMES:
                cfg = GAME_CONFIG[game]
                shape = dict(planted.SPECIAL_SHAPES[game]) if game in planted.SPECIAL_SHAPES else dict(planted.SHAPES[game])
                history = planted.planted_history(shape, "null", 0.0, 21, 300)
                planted.write_history(os.path.join(tmp, game), history, shape)
                dates, real = control_draws(game, "real", 0)
                width = cfg["draw_size"] + cfg["skip_last_columns"] + cfg["special_column_count"]
                assert len(real) == 300 and dates == [day.isoformat() for day in planted.history_days(300, shape)], (game, len(real))
                assert all(len(row) == width for row in real) and main_numbers(game, real) == [[int(v) for v in row] for row in history], game
                assert rule_faults(game, real) == [], (game, rule_faults(game, real)[:3])
                s_dates, synthetic = control_draws(game, "synthetic", 4)
                assert s_dates == dates and rule_faults(game, synthetic) == [] and synthetic != real, game
                assert control_draws(game, "synthetic", 4)[1] == synthetic and control_draws(game, "synthetic", 5)[1] != synthetic
                _, shuffled = control_draws(game, "shuffled", 4)
                assert sorted(shuffled) == sorted(real) and shuffled != real and rule_faults(game, shuffled) == [], game
                # the main numbers alone, as the year files were written until 2 Jan 2027: not the game's row
                planted.write_history(os.path.join(tmp, game), history, shape, complete=False)
                bare = control_draws(game, "real", 0)[1]
                assert bool(rule_faults(game, bare)) == (game not in ("pick3", "keno")), (game, rule_faults(game, bare)[:1])
        finally:
            training_path = real_training_path


if __name__ == "__main__":
    # Self-check on a temporary market (no real data touched): the synthetic
    # control is a random walk with the real volatility and equiprobable bins,
    # the shuffled control reorders whole days of returns and re-cuts their
    # bins by the causal rule (26 Oct 2026), both round-trip through the
    # control folder with their returns file.
    #   python3 -m src.ControlHistories
    import tempfile
    from src.MarketGame import write_game_csv, read_game_csv, bin_of, quantile_edges, MIN_WEEK_HISTORY
    rng = np.random.default_rng(5)
    with tempfile.TemporaryDirectory() as tmp:
        n_days, n_pos = 600, 4
        vol = np.where((np.arange(n_days) // 50) % 2 == 0, 0.01, 0.03)
        matrix = rng.standard_normal((n_days, n_pos)) * vol[:, None] + 0.0005
        from datetime import date, timedelta
        days = [(date(2024, 1, 1) + timedelta(days=i)).isoformat() for i in range(n_days)]
        source = os.path.join(tmp, "shares")
        game = cut_game(days, matrix, k=K_BINS, min_history=MIN_HISTORY)
        write_game_csv(game, source, "shares")
        write_returns_file(days, matrix, ["A", "B", "C", "D"], source, "shares")
        real_dates, real_draws, _, real_matrix, _ = control_market("shares", "real", 0, source=source)
        assert real_draws == [d["bins"] for d in game] and np.allclose(real_matrix, matrix)

        s_dates, s_draws, s_days, s_matrix, symbols = control_market("shares", "synthetic", 1, source=source)
        assert s_dates == real_dates and s_days == days and symbols == ["A", "B", "C", "D"]
        assert np.allclose(s_matrix.std(axis=0), matrix.std(axis=0), rtol=0.1) and np.allclose(s_matrix.mean(axis=0), matrix.mean(axis=0), atol=0.003)
        flat = np.array(s_draws)
        shares = np.bincount(flat.ravel(), minlength=10) / flat.size
        assert shares.min() > 0.05 and shares.max() < 0.16, shares
        # no volatility clustering: |r_t| and |r_{t-1}| are uncorrelated on the walk, correlated on the real history
        real_ac = np.corrcoef(np.abs(matrix[1:, 0]), np.abs(matrix[:-1, 0]))[0, 1]
        syn_ac = np.corrcoef(np.abs(s_matrix[1:, 0]), np.abs(s_matrix[:-1, 0]))[0, 1]
        assert real_ac > 0.15 and abs(syn_ac) < 0.1, (real_ac, syn_ac)
        # the synthetic bins are the synthetic returns under the causal edges
        idx = {d: i for i, d in enumerate(days)}
        t = idx[s_dates[-1]]
        assert [bin_of(s_matrix[t, p], quantile_edges(s_matrix[:t, p], 10)) for p in range(n_pos)] == s_draws[-1]
        assert control_market("shares", "synthetic", 1, source=source)[1] == s_draws and control_market("shares", "synthetic", 2, source=source)[1] != s_draws

        # the shuffled control (26 Oct 2026): the window's game days reordered as whole days, their bins re-cut from the
        # reordered returns by the game's causal rule - not carried over from the real cut
        h_dates, h_draws, h_days, h_matrix, _ = control_market("shares", "shuffled", 3, source=source, recent=200)
        assert len(h_dates) == 200 and h_dates == real_dates[-200:] and h_days == days
        first = idx[h_dates[0]]
        assert np.allclose(h_matrix[:first], matrix[:first]), "the warm-up and the game days before the window stay in place"
        order = np.random.default_rng(3).permutation(200)
        assert np.allclose(h_matrix[first:], matrix[first:][order]), "the permutation is the seed's only draw: a seed reorders the days it always did"
        assert np.allclose(np.sort(h_matrix[:, 0]), np.sort(matrix[:, 0])), "the returns' marginal survives"
        recut = {d["date"]: d["bins"] for d in cut_game(h_days, h_matrix, k=K_BINS, min_history=MIN_HISTORY)}
        assert h_draws == [recut[d] for d in h_dates], "the shuffled bins are the causal re-cut of the shuffled returns"
        t = idx[h_dates[-1]]
        assert [bin_of(h_matrix[t, p], quantile_edges(h_matrix[:t, p], 10)) for p in range(n_pos)] == h_draws[-1]
        # the construction before 26 Oct 2026 - each day kept the bins its returns were cut with in their real place -
        # disagrees with that re-cut on this market's alternating volatility (on 8% of the slots; on the production
        # markets 14-28% over the last 120 days)
        carried = [real_draws[-200:][i] for i in order]
        assert np.mean(np.array(carried) == np.array(h_draws)) < 0.97, np.mean(np.array(carried) == np.array(h_draws))
        assert h_draws != real_draws[-200:] and control_market("shares", "shuffled", 3, source=source, recent=200)[1] == h_draws
        # in two parts (2026-12-28, Q2's own): each part keeps its own days, the bins are still the causal re-cut, and
        # without a split a seed gives what it always gave (above)
        p_dates, p_draws, p_days, p_matrix, _ = control_market("shares", "shuffled", 3, source=source, recent=200, split=lambda count: count - 50)
        cut_at = first + 150
        assert p_dates == h_dates and np.allclose(p_matrix[:first], matrix[:first])
        for a, b in ((first, cut_at), (cut_at, len(days))):
            assert np.allclose(np.sort(p_matrix[a:b, 0]), np.sort(matrix[a:b, 0])) and not np.allclose(p_matrix[a:b], matrix[a:b]), (a, b)
        assert not np.allclose(np.sort(h_matrix[cut_at:, 0]), np.sort(matrix[cut_at:, 0])), "one permutation carries days across"
        recut = {d["date"]: d["bins"] for d in cut_game(p_days, p_matrix, k=K_BINS, min_history=MIN_HISTORY)}
        assert p_draws == [recut[d] for d in p_dates] and p_draws != h_draws
        for bad in (lambda: control_market("shares", "real", 0, source=source, split=lambda count: 10),
                    lambda: control_market("shares", "shuffled", 0, source=source, split=lambda count: count),
                    lambda: control_draws("lotto", "shuffled", 0, split=lambda count: 10)):
            try:
                bad()
            except ValueError:
                continue
            raise AssertionError("a split where none belongs must be refused")
        # the whole history shuffled: every game day re-cut against its shuffled past, the warm-up untouched
        a_dates, a_draws, a_days, a_matrix, _ = control_market("shares", "shuffled", 4, source=source)
        recut = {d["date"]: d["bins"] for d in cut_game(a_days, a_matrix, k=K_BINS, min_history=MIN_HISTORY)}
        assert a_dates == real_dates and a_draws == [recut[d] for d in a_dates]
        assert np.allclose(a_matrix[:MIN_HISTORY], matrix[:MIN_HISTORY]) and not np.allclose(a_matrix, matrix)
        # a week game re-cuts after MIN_WEEK_HISTORY weeks (history_needed), as its real cut does: with the daily
        # MIN_HISTORY its first game days would have no cut and causal_bins would raise
        week_source = os.path.join(tmp, "sharesweek")
        write_game_csv(cut_game(days[:300], matrix[:300], k=K_BINS, min_history=MIN_WEEK_HISTORY), week_source, "sharesweek")
        write_returns_file(days[:300], matrix[:300], ["A", "B", "C", "D"], week_source, "sharesweek")
        w_dates, w_draws, w_days, w_matrix, _ = control_market("sharesweek", "shuffled", 5, source=week_source)
        recut = {d["date"]: d["bins"] for d in cut_game(w_days, w_matrix, k=K_BINS, min_history=MIN_WEEK_HISTORY)}
        assert len(w_dates) == 300 - MIN_WEEK_HISTORY and w_draws == [recut[d] for d in w_dates]

        # through the folder, as NullControls builds it
        directory = os.path.join(tmp, "controls", "shares", "synthetic-seed1")
        os.makedirs(directory)
        header, rows = _read_rows_from(source)
        with open(os.path.join(directory, "shares-control.csv"), "w") as handle:
            handle.write(header + "\n")
            for (date, _), draw in zip(rows, s_draws):
                handle.write(";".join([date] + [str(v) for v in draw]) + "\n")
        write_returns_file(s_days, s_matrix, symbols, directory, "shares")
        back = read_game_csv(directory)
        assert [b for _, b in back] == s_draws and read_returns_file(directory)[2] == symbols
        assert sorted(os.listdir(directory)) == ["shares-control.csv", "shares-returns.tsv"]
    # the era of today's game: lotto's 6-of-42 draws before 1 Oct 2011 are dropped by date (their numbers all lie
    # inside today's 1-45, so only the date can tell them apart); vikinglotto keeps its rows
    era_rows = [("2011-09-28", ["1", "2", "3", "4", "5", "42", "7"]), ("2011-10-01", ["1", "2", "3", "4", "5", "42", "7"]),
                ("2011-10-15", ["25", "27", "29", "31", "42", "44", "3"])]
    assert [d for d, _ in current_era("lotto", era_rows)] == ["2011-10-01", "2011-10-15"], current_era("lotto", era_rows)
    assert ERA_START.get("vikinglotto") is None
    # the special columns of a synthetic draw follow today's rules (21 Dec 2026): VikingLotto's history holds vikings
    # of 6-8 until 2 Jun 2021 and the observed range says 3-8 on these rows, the synthetic vikings are 1-5 - all five
    viking_rows = [("2021-05-26", ["1", "2", "3", "4", "5", "6", "7"]), ("2021-06-02", ["1", "2", "3", "4", "5", "6", "8"]),
                   ("2021-06-09", ["1", "2", "3", "4", "5", "6", "3"])]
    assert column_ranges(viking_rows, 6, 1) == [(3, 8)], "the observed range, what the synthetic viking was drawn from"
    viking_cfg = GAME_CONFIG["vikinglotto"]
    viking_trailing = trailing_ranges("vikinglotto", viking_rows, viking_cfg)
    assert viking_trailing == [(1, 5)], viking_trailing
    viking_rng = np.random.default_rng(11)
    vikings = [synthetic_row(viking_rng, viking_cfg, False, viking_trailing, 1, 0)[-1] for _ in range(2000)]
    assert set(vikings) == {1, 2, 3, 4, 5}, sorted(set(vikings))
    # Euromillions' stars: 1-12 whatever the rows held (here 2-9 only); EuroDreams 1-5, Joker+'s sign 0-11; Lotto's
    # bonus keeps the range the history shows
    star_rows = [("2016-09-23", ["1", "2", "3", "4", "5", "2", "9"])]
    assert trailing_ranges("euromillions", star_rows, GAME_CONFIG["euromillions"]) == [(1, 12), (1, 12)]
    assert trailing_ranges("eurodreams", [("2026-01-01", ["1", "2", "3", "4", "5", "6", "2"])], GAME_CONFIG["eurodreams"]) == [(1, 5)]
    assert trailing_ranges("jokerplus", [("2026-01-01", ["1", "2", "3", "4", "5", "6", "Ram"])], GAME_CONFIG["jokerplus"]) == [(0, 11)]
    assert trailing_ranges("lotto", era_rows, GAME_CONFIG["lotto"]) == [(3, 7)]
    # the weekly seeds: a fresh block per ISO week, never shared; an integer stays itself
    from datetime import date as _d
    assert control_seed("weekly", _d(2026, 10, 17)) == 2026420001 and control_seed("weekly", _d(2026, 10, 18)) == 2026420001
    assert control_seed("weekly", _d(2026, 10, 19)) == 2026420001 and control_seed("weekly", _d(2026, 10, 20)) == 2026420001, "a catch-up keeps its weekend"
    assert control_seed("weekly", _d(2026, 10, 24)) == 2026430001 and control_seed("weekly", _d(2026, 10, 25)) == 2026430001
    assert control_seed("weekly", _d(2027, 1, 4)) == 2026530001, "a Monday catch-up across the new year keeps 2026-W53"
    assert control_seed("weekly", _d(2026, 10, 18)) + 1000 < control_seed("weekly", _d(2026, 10, 25)), "the +1000 offsets stay inside the week's block"
    assert control_seed("7") == 7 and control_seed(3) == 3
    assert repetitions_for("crypto", 3, 5) == 5 and repetitions_for("cryptoweek", 3, 5) == 5 and repetitions_for("lotto", 3, 5) == 3 and repetitions_for("crypto", 3) == 3
    # the shuffled control keeps the special columns inside their own rule era (22 Dec 2026): whole rows are reordered
    # on either side of the date, never across it. A small Euromillions history through control_draws: 60 draws with
    # stars from 1-11 before 27 Sep 2016, 80 with stars from 1-12 since.
    _real_training_path = training_path
    with tempfile.TemporaryDirectory() as tmp:
        def _write_history(game, header, rows):
            folder = os.path.join(tmp, game)
            os.makedirs(folder, exist_ok=True)
            with open(os.path.join(folder, f"{game}-gamedata-NL-2000.csv"), "w", encoding="utf-8") as handle:
                handle.write(header + "\n")
                for day, numbers in rows:
                    handle.write(";".join([day] + [str(n) for n in numbers]) + "\n")

        from datetime import date as _day, timedelta as _delta
        star_rng = np.random.default_rng(21)
        before = [((_day(2016, 9, 23) - _delta(days=7 * i)).isoformat(),
                   sorted(int(v) for v in star_rng.choice(range(1, 51), 5, replace=False))
                   + sorted(int(v) for v in star_rng.choice(range(1, 12), 2, replace=False))) for i in range(60)][::-1]
        since = [((_day(2016, 9, 27) + _delta(days=7 * i)).isoformat(),
                  sorted(int(v) for v in star_rng.choice(range(1, 51), 5, replace=False))
                  + sorted(int(v) for v in star_rng.choice(range(1, 13), 2, replace=False))) for i in range(80)]
        _write_history("euromillions", "Datum;Nummer 1;Nummer 2;Nummer 3;Nummer 4;Nummer 5;Ster 1;Ster 2", before + since)
        lotto_rows = [((_day(2020, 1, 1) + _delta(days=3 * i)).isoformat(),
                       sorted(int(v) for v in star_rng.choice(range(1, 46), 6, replace=False)) + [int(star_rng.integers(1, 46))])
                      for i in range(50)]
        _write_history("lotto", "Datum;Nummer 1;Nummer 2;Nummer 3;Nummer 4;Nummer 5;Nummer 6;Bonus", lotto_rows)
        training_path = lambda game: os.path.join(tmp, game)     # noqa: E731 - the functions above read it by name
        try:
            em_dates, em_real = control_draws("euromillions", "real", 0)
            assert em_dates == [d for d, _ in before + since] and em_real == [n for _, n in before + since]
            assert era_blocks("euromillions", em_dates) == [(0, 60), (60, 140)], era_blocks("euromillions", em_dates)
            assert era_blocks("lotto", em_dates) == [(0, 140)] and era_blocks("euromillions", em_dates[60:]) == [(0, 80)]
            assert era_blocks("euromillions", em_dates[:60]) == [(0, 60)] and era_blocks("euromillions", []) == []
            assert any(12 in row[5:] for row in em_real[60:]) and not any(12 in row[5:] for row in em_real[:60])
            for seed in (3, 7, 8):
                _, em_shuffled = control_draws("euromillions", "shuffled", seed)
                # every era keeps its own rows: the same draws, hence the same star (and main) frequencies, on its dates
                assert sorted(em_shuffled[:60]) == sorted(em_real[:60]) and sorted(em_shuffled[60:]) == sorted(em_real[60:]), seed
                assert em_shuffled[:60] != em_real[:60] and em_shuffled[60:] != em_real[60:], "and another order inside each"
                assert not any(12 in row[5:] for row in em_shuffled[:60])
                assert sum(row[5:].count(12) for row in em_shuffled[60:]) == sum(row[5:].count(12) for row in em_real[60:])
                # the construction until 22 Dec 2026 - one permutation over the whole history - carries pre-2016 rows
                # onto today's dates and thins star 12 there
                mixed = [em_real[i] for i in np.random.default_rng(seed).permutation(140)]
                assert sorted(mixed[60:]) != sorted(em_real[60:]), seed
                assert sum(row[5:].count(12) for row in mixed[60:]) < sum(row[5:].count(12) for row in em_real[60:]), seed
            assert control_draws("euromillions", "shuffled", 3)[1] == control_draws("euromillions", "shuffled", 3)[1]
            # a window inside one era, and a game whose special rule never changed, draw the one permutation they always
            # drew: unchanged seed for seed
            _, em_recent = control_draws("euromillions", "shuffled", 5, recent=70)
            assert em_recent == [em_real[70:][i] for i in np.random.default_rng(5).permutation(70)]
            _, lotto_shuffled = control_draws("lotto", "shuffled", 5)
            assert lotto_shuffled == [lotto_rows[i][1] for i in np.random.default_rng(5).permutation(50)]
            # through the control folder, as NullControls builds it: the dates stay, the rows on them are their era's
            directory, count = build_control_dataset("euromillions", "shuffled", 3, root=os.path.join(tmp, "controls"))
            _, written = _read_rows_from(directory)
            assert count == 140 and [d for d, _ in written] == em_dates
            assert sorted([int(v) for v in columns] for _, columns in written[60:]) == sorted(em_real[60:])
        finally:
            training_path = _real_training_path
    # VikingLotto's vikings above 5 stay before 9 Jun 2021
    viking_dates = ["2021-05-19", "2021-05-26", "2021-06-02", "2021-06-09", "2021-06-16", "2021-06-23", "2021-06-30"]
    assert era_blocks("vikinglotto", viking_dates) == [(0, 3), (3, 7)]
    for seed in range(20):
        viking_order = shuffled_order("vikinglotto", viking_dates, np.random.default_rng(seed))
        assert sorted(viking_order[:3]) == [0, 1, 2] and sorted(viking_order[3:]) == [3, 4, 5, 6], viking_order
    _self_check_fair_rules()
    print("ControlHistories self-check OK: a market's synthetic control is a matched random walk with equiprobable bins and no "
          "volatility clustering, its shuffled control reorders whole days of returns and its bins are their causal re-cut "
          "(for Q2 inside two parts of the window, never across), "
          "both carry their returns file; "
          "lotto's controls start at the 6-of-45 game; synthetic specials follow today's rules (vikings 1-5); a shuffled "
          "lottery control reorders whole rows inside each special-rule era (Euromillions stars, VikingLotto viking); the fair "
          "generators of the seven lottery games keep the game's rules and draw every number as often as a fair draw does "
          "(4,000 draws each, chi-square inside the 0.1%-99.9% band), seed for seed what they drew before")
