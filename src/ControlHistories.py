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
    return main + extra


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
    print("ControlHistories self-check OK: a market's synthetic control is a matched random walk with equiprobable bins and no "
          "volatility clustering, its shuffled control reorders whole days of returns and its bins are their causal re-cut "
          "(for Q2 inside two parts of the window, never across), "
          "both carry their returns file; "
          "lotto's controls start at the 6-of-45 game; synthetic specials follow today's rules (vikings 1-5); a shuffled "
          "lottery control reorders whole rows inside each special-rule era (Euromillions stars, VikingLotto viking)")
