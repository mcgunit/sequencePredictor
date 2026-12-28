"""
Settlement and export for the market games (README roadmap item 4, phase M2).

Predictor.py tracks a market like any game: one day file per game day under
data/database/<market>/ with the real result (the day's return bins) and
every model's prediction for it, made the day before. This module turns
those files into what the design asks for and the lottery machinery cannot
express, because it only ever sees bins:

  results        per model, instrument and day: the predicted bin, the actual
                 bin and return, hit exact / adjacent / direction, and the
                 paper P&L of the fixed rule - long when the predicted bin is
                 in the upper half, otherwise flat, minus a fee - with the
                 REAL return of the day (table `results` in the store)
  predictions    the same predictions with the price they stood for (table
                 `predictions`)
  exports        data/markets/<market>/results-<year>.csv - the tracked text
                 record (the store is gitignored) - and
                 data/markets/<market>.json, everything the Crypto and Shares
                 pages draw: closes, the predicted course per model, the
                 next day's predictions as prices, per-model accuracy against
                 chance, the daily accuracy series

Chance levels for K = 10 bins: exact 1/K = 10%, adjacent (|p - a| <= 1)
(3K - 2)/K^2 = 28%, direction about 50%. They are the design target and
approximately true (25 Oct 2026; until then this said "equiprobable bins"):
the bins are equally likely over the history each day is cut from, not
within every stretch of it (src/MarketGame.py) - crypto's two middle bins
each held 12.6% of its game days, and about 19% of the 30 days up to
23 Oct 2026. Exact 1/K holds for a call made at random whatever the
stretch; a call that keeps naming a bin its stretch over-fills beats it
without skill. A model has shown something when it sits above those over
many days - and, as everywhere in this project, only after the controls
have had their say.

Self-check: python3 -m src.MarketSettle (part of npm test; no network).
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import bisect
from datetime import date, datetime, timedelta, timezone

try:
    from src.MarketData import closes, instruments, base_instrument_id, is_week_game, is_month_game, is_period_game, base_market, history_symbol, dividends, dividend_between, DIVIDENDS_FROM
    from src.MarketGame import (EURONEXT_CLOSED, euronext_close, euronext_open, week_closed_by, week_of, K_BINS, GAME_SCHEMA, bin_interval, direction_of, latest_edges, load_game_day,
                                predicted_price, price_interval, representative_return)
except ImportError:  # imported from within src/
    from MarketData import closes, instruments, base_instrument_id, is_week_game, is_month_game, is_period_game, base_market, history_symbol, dividends, dividend_between, DIVIDENDS_FROM
    from MarketGame import (EURONEXT_CLOSED, euronext_close, euronext_open, week_closed_by, week_of, K_BINS, GAME_SCHEMA, bin_interval, direction_of, latest_edges, load_game_day,
                            predicted_price, price_interval, representative_return)

FEE = 0.001            # 0.1% per position taken - a taker fee on a large exchange; shares are cheaper, this is the conservative one
# Paper trading in money (2 Oct 2026, the request: "for each prediction 1 is
# bought and the next day sold"): a fixed stake per position in the quote
# currency, bought at the previous game day's close when a model's bin says up
# (the upper half), sold at the day's close, a fee on each leg; flat otherwise.
# A fixed stake rather than one coin or one share, because one BTC and one XRP
# are not comparable positions. Holding across days and shorts are the later
# extensions named then; this is the first, simplest rule.
STAKE = 100.0          # per position, in USDT: crypto's stake (stake_for: the shares' since 31 Oct 2026 is SHARES_STAKE)
MIN_RANK_DAYS = 10     # a model with fewer settled days ranks after the others (the page's "best" and the drawn models follow this order)
FEE_PER_LEG = 0.001    # 0.1% on the buy and 0.1% on the sell (crypto; the shares pay Bolero's costs - Costs)
# The shares as a Belgian private investor would trade them (the decision of 31 Oct 2026, when the five
# shares moved to Euronext): 1,000 EUR a position in WHOLE shares - the number of shares the stake buys at the entry
# price, rounded down, so a little of the stake stays unspent - at Bolero's costs on every buy and every sell: the
# broker's fee by order value (BOLERO_TIERS: 2.50 EUR up to 250, 5.00 up to 1,000, 7.50 up to 2,500, then 15.00 per
# started 10,000 - the tiers above 1,000 only matter for a sale after a large rise, and are as remembered, not
# re-read from Bolero's tariff sheet) plus the Belgian stock exchange tax TOB, 0.35% of the order value (its cap of
# 1,600 EUR is out of reach at this stake). About 0.85% a leg at 1,000 EUR, eight times crypto's 0.1%.
SHARES_STAKE = 1000.0
BOLERO_TIERS = ((250.0, 2.50), (1000.0, 5.00), (2500.0, 7.50))
BOLERO_PER_10K = 15.00
TOB = 0.0035
# The shares' bars are price-only, so an ex-dividend drop is in every return. Since 2026-12-23 every share book pays the
# dividend to a position held over the ex-date (MarketData.dividends: ex-dates from DIVIDENDS_FROM on, a SERIES BREAK of
# the share books; the days before it stay price-only, so the rows the plan picked from them stand). A long position
# gets it after this one tax rate: Belgium's 30% on dividends. A simplification: a foreign company's country can
# withhold its own tax first (the Netherlands 15% on ING; none on Shell plc), which leaves a Belgian holder less than 70%,
# and no exemption or refund is counted. A paper short pays the gross amount, as a borrower of the share does.
DIVIDEND_WITHHOLDING = 0.30
# The markets whose page carries the OPEN-TO-CLOSE book (ledger: "open"): the
# stake bought at the session's open and sold at its close - the one rule a
# reader of the page can follow when the ticket is up before the session opens
# (asked for on 4 Oct 2026, when the shares were New York's; since 31 Oct 2026
# the session is Euronext's, 09:00-17:30 Brussels time - entry_instant). Crypto's UTC day opens at the previous
# close, so its open book would repeat the daily one and is not exported.
OPEN_RULE_MARKETS = ("shares", "sharesweek", "sharesmonth")
# the markets that carry the crypto ORDER BOOK (trading["orders"], src/MarketOrders.py - 30 Oct 2026); the same
# tuple as MarketOrders.ORDER_MARKETS, kept here so this module never imports that one at load (it imports this)
ORDER_MARKETS = ("crypto", "cryptoweek")
CHART_DAYS = 365       # closes and predicted course the page draws (a year; the chart zooms)
TOP_MODELS = 3         # models whose predicted course is drawn (plus every model in the next-day table)
DAY_RECORDS = 30       # settled days the page lists day by day, newest first
PLAN_MIN_TRADES = 10   # positions a book needs before Today's plan follows it (markets.js MIN_PLAN_TRADES)
WEEK_PLAN_MIN_TRADES = 5   # the same for the Week ahead card (markets.js MIN_WEEK_TRADES)
# Which book the plan follows (decision 2026-12-22, a SERIES BREAK of the followed record). Until then the plan
# followed the highest total money among the rows with the minimum positions; every position pays costs, so that
# total belonged to the row that traded least (production, 22 Dec 2026: the followed row had the fewest positions of
# 29-30 rows in three of four games) and a newcomer's short record headed a book. From PLAN_RULE_FROM on - the first
# game day, or the first day of the week or month, the pick is made for - a book is ranked on a figure that neither
# costs nor record length move (book_edge): per position, the row's money minus the market's on the same instruments
# and days, mean minus PLAN_MARGIN_SE standard errors, over the last PLAN_WINDOW settled days (the same stretch for
# every row), among the rows with MIN_RANK_DAYS scored days and the minimum positions inside it. The plan follows
# the row with the highest bound only when that bound is above zero; otherwise no book is ahead and the plan WAITS:
# the point's row is None, picked_by "wait" - no call, nothing bought. Days before PLAN_RULE_FROM keep the old rule's
# pick (what the page said then); markets.js pickPlan / pickWeek apply the same two rules by the same date.
PLAN_RULE_FROM = "2026-12-28"
# A row's hit rate is marked above its line (frequency_calls) only beyond a one-sided binomial margin at CHANCE_ALPHA,
# CHANCE_Z standard errors of the line's rate over the row's scored slots, and only with MIN_RANK_DAYS days (decision
# 2026-12-22; a bare rate > 1/K marked nearly every row). The slots of one day move together, so the margin is the
# least a row has to clear, not a test. markets.js describeMarket applies it.
CHANCE_ALPHA = 0.05
CHANCE_Z = 1.6449
PLAN_WINDOW = 60       # settled days (weeks, months) of the game the ranking reads, the newest ones
# Standard errors under the mean a book's bound sits at: three (decision 2026-12-23; one in the build of 22 Dec, never
# served). The margin allows for the number of rows the best bound is the best of: with about thirty rows without any
# skill the best one clears a one-SE bound in nearly every window (placebo of 22 Dec 2026, 29 rows over 60 days x 5
# instruments: 297 of 300 windows; 156 at two standard errors, 14 at three). At three the plan mostly waits; it follows
# a row only on a lead that luck alone rarely gives. markets.js reads the exported bound, so this is the one place.
PLAN_MARGIN_SE = 3.0
PLAN_RULE_TEXT = ("per position, the row's money minus the market's on the same instruments and days (both pay the same costs), "
                  "mean minus three standard errors over the last settled days; followed only above zero, otherwise the plan waits")
DAY_FILE = re.compile(r"^(\d{4})-(\d{1,2})-(\d{1,2})\.json$")

# Rows that do not predict on their own: aggregates of the others, never
# settled as models of their own on the market pages (they still are on the
# History page, like everywhere).
AGGREGATE_ROWS = ()


def day_file_date(name):
    """'2026-9-9.json' -> '2026-09-09', or None."""
    match = DAY_FILE.match(name)
    if not match:
        return None
    year, month, day = (int(v) for v in match.groups())
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None


def chance_levels(k=K_BINS):
    return {"exact": 1.0 / k, "adjacent": (3 * k - 2) / (k * k), "direction": 0.5}


def cash_pnl(ret, stake=STAKE, fee=FEE_PER_LEG):
    """
    Money made by one position: `stake` bought at the previous close with a
    fee on it, sold at the close (stake x exp(ret)) with a fee on the
    proceeds. Negative when the move does not cover the two fees.
    """
    proceeds = stake * math.exp(float(ret))
    return proceeds * (1.0 - fee) - stake * (1.0 + fee)


def stake_for(market):
    """The stake of one position in the market's currency: 100 USDT for crypto, 1,000 EUR for the shares."""
    return SHARES_STAKE if base_market(market) == "shares" else STAKE


def bolero_fee(value):
    """Bolero's broker fee for one order of `value` EUR on Euronext (BOLERO_TIERS)."""
    for upto, fee in BOLERO_TIERS:
        if value <= upto:
            return fee
    return BOLERO_PER_10K * math.ceil(value / 10000.0)


class Costs:
    """
    How a position is sized and what each leg costs, per market: crypto buys
    the stake itself (fractional units) at `fee` of the order value a leg; the
    shares buy whole shares at Bolero's fee plus TOB a leg (SHARES_STAKE).
    Every book prices its positions through this, so a rule's money means the
    same everywhere. `whole` is False for crypto: its money needs no price and
    stays exactly cash_pnl / short_pnl.
    """

    def __init__(self, market=None, fee=FEE_PER_LEG):
        self.whole = market is not None and base_market(market) == "shares"
        self.fee = fee

    def units(self, money, price):
        """What `money` buys at `price`: the fraction for crypto, the whole shares for the shares (rounded down)."""
        if not self.whole:
            return money / price
        return math.floor(money / price + 1e-9)

    def leg(self, value):
        """The cost of one order of `value`: the fee rate for crypto, Bolero's fee plus TOB for the shares."""
        if not self.whole:
            return value * self.fee
        return bolero_fee(value) + TOB * value if value > 0 else 0.0

    def dividend(self, amount, units, side=1):
        """What a dividend of `amount` gross per share does to a position of `units` shares: the net amount for a long, minus the gross one for a short; nothing for crypto."""
        if not self.whole or not amount:
            return 0.0
        return units * amount * (1.0 - DIVIDEND_WITHHOLDING) if side > 0 else -units * amount

    def position(self, ret, money, side=1, entry=None, dividend=0.0):
        """
        Money made by one position of `money` (the stake, scaled by a sized
        row's size) over a log move `ret`: long (side 1) bought at `entry` and
        sold at entry x exp(ret), short (side -1) sold at `entry` and bought
        back there, one cost a leg. Crypto: cash_pnl / short_pnl, no price
        needed. Shares: None when the entry price is unknown or the money
        buys no whole share - no position, not a position that made nothing.
        `dividend` (2026-12-23) is the gross amount per share of the ex-dates
        the position was held over.
        """
        if not self.whole:
            return cash_pnl(ret, money, self.fee) if side > 0 else short_pnl(ret, money, self.fee)
        if entry is None or not entry > 0:
            return None
        n = self.units(money, entry)
        if n <= 0:
            return None
        bought, sold = n * entry, n * entry * math.exp(float(ret))
        return side * (sold - bought) - self.leg(bought) - self.leg(sold) + self.dividend(dividend, n, side)


def costs_for(market, fee=FEE_PER_LEG):
    return Costs(market, fee)


def leg_rate(market):
    """
    The market's cost of one leg as a share of the order value at its stake:
    crypto's 0.1%, the shares' Bolero fee plus TOB on 1,000 EUR (0.85%). For
    the learners that price a position from its return alone (the RL Position
    Model's reward, its tuner's money), at their own 100-unit scale.
    """
    if not costs_for(market).whole:
        return FEE_PER_LEG
    return Costs(market).leg(SHARES_STAKE) / SHARES_STAKE


def cost_terms(market):
    """The market's Costs as the page record carries them."""
    if not costs_for(market).whole:
        return {"kind": "percent", "whole_units": False, "fee_per_leg": FEE_PER_LEG,
                "text": f"{stake_for(market):.0f} USDT a position, {FEE_PER_LEG:.1%} of the order value on each buy and each sell"}
    return {"kind": "bolero", "whole_units": True, "tob": TOB, "broker": [list(t) for t in BOLERO_TIERS], "broker_per_10k": BOLERO_PER_10K,
            "text": (f"{stake_for(market):,.0f} EUR a position in whole shares (what the stake buys at the entry price, rounded down); "
                     f"on each buy and each sell Bolero's fee (2.50 EUR up to 250 EUR, 5.00 EUR up to 1,000 EUR, 7.50 EUR up to 2,500 EUR) "
                     f"and the stock exchange tax (TOB) of {TOB:.2%}. "
                     f"A dividend with an ex-date from {date.fromisoformat(DIVIDENDS_FROM):%-d %b %Y} on is added to a position held over it, after {DIVIDEND_WITHHOLDING:.0%} tax; "
                     "the moves shown are the price's"),
            "dividends": dividend_terms()}


def dividend_terms():
    """How the share books count dividends, as a record carries it; a record without it is from before 2026-12-23 (price-only)."""
    return {"from": DIVIDENDS_FROM, "withholding": DIVIDEND_WITHHOLDING}


def dividend_reader(conn, market):
    """
    (paid, day_paid): the gross dividend per share of the market's instruments. paid(symbol, after, upto) over the ex-dates
    later than `after` up to `upto` - bought on `after` (or at its close) and still held when `upto` opened; day_paid(symbol,
    day) over the window a settled game day spans, from the game day before it. Always 0 for crypto.
    """
    if not costs_for(market).whole:
        return (lambda symbol, after, upto: 0.0), (lambda symbol, day: 0.0)
    tables = {i["symbol"]: dividends(conn, base_instrument_id(conn, i)) for i in instruments(conn, market, active_only=False)}
    game_dates = [r[0] for r in conn.execute("SELECT DISTINCT date FROM game_days WHERE market = ? ORDER BY date", (market,)).fetchall()] if any(tables.values()) else []

    def paid(symbol, after, upto):
        return dividend_between(tables.get(symbol), after, upto)

    def day_paid(symbol, day):
        if not tables.get(symbol):
            return 0.0
        g = bisect.bisect_left(game_dates, day) - 1
        return paid(symbol, game_dates[g] if g >= 0 else (date.fromisoformat(day) - timedelta(days=1)).isoformat(), day)
    return paid, day_paid


def move_pct(ret):
    """A log move as the percentage the pages show."""
    return round((math.exp(float(ret)) - 1.0) * 100.0, 4)


def entry_closes(conn, market):
    """
    entry(symbol, day, ret): the price a position settled on `day` was bought
    at under the daily rule - the close before the day's window, read back as
    the day's close x exp(-ret) from the stored bars (the base market's for a
    week game, whose return spans the week): None without a bar.
    """
    bars = {i["symbol"]: bars_by_date(conn, base_instrument_id(conn, i)) for i in instruments(conn, market, active_only=False)}

    def entry(symbol, day, ret):
        bar = bars.get(symbol, {}).get(day)
        if not bar or ret is None or not bar[1] > 0:
            return None
        return bar[1] * math.exp(-float(ret))
    return entry


def position_of(bin_value, meta, k=K_BINS):
    """
    (long, scale) of one stored prediction: a SIZED row (the RL Position
    Model - meta carries "size", src/RLPositionModel.py) is long when its
    size is above zero and scales the stake by it; every other row is long
    when its bin is in the upper half, scale one. Every book and the models
    table read a position through this, so a size means the same everywhere.
    """
    size = size_of(meta)
    if size is not None:
        return size > 0, size
    return (bin_value is not None and int(bin_value) >= k / 2), 1.0


def size_of(meta):
    """The finite size a stored prediction's meta carries, else None - the ONE reading position_of and signed_position share."""
    if not meta:
        return None
    try:
        data = json.loads(meta) if isinstance(meta, str) else meta
        size = data.get("size") if isinstance(data, dict) else None
        size = float(size) if size is not None and not isinstance(size, bool) else None
    except (TypeError, ValueError, AttributeError):
        return None
    return size if size is not None and math.isfinite(size) else None


def short_pnl(ret, stake=STAKE, fee=FEE_PER_LEG):
    """
    Money made by one SHORT position: `stake` of the instrument sold at the
    previous close (proceeds stake x (1 - fee)) and bought back at the day's
    close (stake x exp(ret) x (1 + fee)). Paper only: selling what one does not
    own needs a margin or derivatives account, which the pages say.
    """
    return stake * (1.0 - fee) - stake * math.exp(float(ret)) * (1.0 + fee)


def short_open_close_pnl(open_price, close_price, stake=STAKE, fee=FEE_PER_LEG):
    """One short position sold at the session's open and bought back at its close, a fee on each leg."""
    return short_pnl(math.log(float(close_price) / float(open_price)), stake, fee)


def signed_position(bin_value, meta, k=K_BINS):
    """
    (direction, scale) with shorts on: a plain row is +1 (long) on an upper-half
    bin and -1 (short) on a lower-half bin; a sized row (the RL Position Model)
    is +size when its size is above zero and 0 otherwise - it sizes longs and
    never shorts. position_of is the long-only reading of the same prediction.
    """
    long, scale = position_of(bin_value, meta, k)
    if size_of(meta) is not None:
        return (1 if long else 0), scale
    if bin_value is None:
        return 0, 1.0
    return (1 if long else -1), 1.0


def open_close_pnl(open_price, close_price, stake=STAKE, fee=FEE_PER_LEG):
    """Money made by one position bought at the open and sold at the close of the same session, a fee on each leg."""
    return cash_pnl(math.log(float(close_price) / float(open_price)), stake, fee)


def bars_by_date(conn, instrument_id):
    """{date: (open, close)} of every stored bar of the instrument."""
    rows = conn.execute("SELECT date, open, close FROM bars WHERE instrument_id = ? ORDER BY date", (instrument_id,)).fetchall()
    return {r["date"]: (float(r["open"]), float(r["close"])) for r in rows}


def utc_now():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


# ---------------------------------------------------------------------------
# Settlement
# ---------------------------------------------------------------------------

def settle_day(conn, market, day, real_result, rows, symbol_ids, fee=FEE, k=K_BINS, settled_at=None):
    """
    Settles one game day: `rows` are the predictions made for it (the day
    file's currentPrediction), `real_result` its bins. Needs the day's
    stored game day (returns and edges) - without it nothing is settled.
    Returns the number of (model, instrument) results written.
    """
    game_day = load_game_day(conn, market, day)
    if game_day is None:
        return 0
    stamp = settled_at or utc_now()
    written = 0
    half = k / 2
    for row in rows:
        model = row.get("name")
        tickets = row.get("predictions") or []
        if not model or not tickets or not tickets[0] or model in AGGREGATE_ROWS:
            continue
        ticket = [int(v) for v in tickets[0]]
        sizes = row.get("positions") if isinstance(row.get("positions"), list) else None   # the RL Position Model's size per slot
        for pos, symbol in enumerate(game_day["symbols"]):
            if pos >= len(ticket) or pos >= len(real_result) or symbol not in symbol_ids:
                continue
            predicted = ticket[pos]
            actual = int(real_result[pos])
            ret = float(game_day["returns"][pos])
            edges = game_day["edges"][pos]
            direction = direction_of(predicted, edges)
            actual_direction = 1 if ret > 0 else (-1 if ret < 0 else 0)
            size = None
            if sizes is not None and pos < len(sizes) and sizes[pos] is not None:
                try:
                    size = float(sizes[pos])
                except (TypeError, ValueError):
                    size = None
            long, scale = (size > 0, size) if size is not None else (predicted >= half, 1.0)
            pnl = scale * (ret - fee) if long else 0.0
            conn.execute(
                "INSERT INTO results (model, instrument_id, for_date, settled_at, actual_bin, actual_return, hit_exact, hit_adjacent, "
                "hit_direction, pnl) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(model, instrument_id, for_date) DO UPDATE SET settled_at = excluded.settled_at, actual_bin = excluded.actual_bin, "
                "actual_return = excluded.actual_return, hit_exact = excluded.hit_exact, hit_adjacent = excluded.hit_adjacent, "
                "hit_direction = excluded.hit_direction, pnl = excluded.pnl",
                (model, symbol_ids[symbol], day, stamp, actual, ret, int(predicted == actual), int(abs(predicted - actual) <= 1),
                 int(direction == actual_direction and direction != 0), pnl))
            conn.execute(
                "INSERT INTO predictions (model, instrument_id, for_date, made_at, bin, direction, confidence, probabilities, meta) "
                "VALUES (?, ?, ?, ?, ?, ?, NULL, NULL, ?) "
                "ON CONFLICT(model, instrument_id, for_date) DO UPDATE SET bin = excluded.bin, direction = excluded.direction, meta = excluded.meta",
                (model, symbol_ids[symbol], day, "before " + day, predicted, direction,
                 json.dumps({"representative_return": representative_return(predicted, edges), "long": long, **({"size": size} if size is not None else {})})))
            written += 1
    conn.commit()
    return written


def settle_market(conn, path, market, fee=FEE, k=K_BINS, log=print):
    """Settles every day file of the market that has a stored game day. Returns (days settled, results written)."""
    conn.executescript(GAME_SCHEMA)
    folder = os.path.join(path, "data", "database", market)
    if not os.path.isdir(folder):
        return 0, 0
    symbol_ids = {i["symbol"]: i["id"] for i in instruments(conn, market, active_only=False)}
    days = written = 0
    for name in sorted(os.listdir(folder)):
        day = day_file_date(name)
        if not day:
            continue
        try:
            with open(os.path.join(folder, name)) as handle:
                data = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            log(f"{market}: {name} unreadable - {exc}")
            continue
        real = data.get("realResult")
        rows = data.get("currentPrediction") or []
        if not real or not rows:
            continue
        count = settle_day(conn, market, day, real, rows, symbol_ids, fee=fee, k=k)
        if count:
            days += 1
            written += count
    return days, written


# ---------------------------------------------------------------------------
# Reading back
# ---------------------------------------------------------------------------

def frequency_calls(conn, market, k=K_BINS, since=None):
    """
    The frequency baseline's call per instrument and game day, the line a
    row's hit rates are read against (decision 2026-12-22): the instrument's
    most frequent bin over every stored game day strictly before the day
    (ties to the lowest bin) - MarketRows' column_frequency ticket
    (Baselines.positional_column_frequency_ticket). The bins are equally
    likely over the history each day is cut from, not within a stretch of
    it, so a row that keeps naming a crowded bin clears 1/K without reading
    anything (production, 22 Dec 2026: crypto's best constant bin 14.9%
    exact and 41.9% within one, against the design's 10% and 28%); this
    baseline does exactly that, so its own hit rate on a row's scored days
    is the level that row has to beat. Returns {(symbol, date): (bin,
    direction)}; no entry on an instrument's first game day. `since` limits
    the entries (not the counts) to the dates from it on.
    """
    conn.executescript(GAME_SCHEMA)
    counts, out = {}, {}
    for r in conn.execute("SELECT date, symbol, bin, edges FROM game_days WHERE market = ? ORDER BY date, position", (market,)):
        seen = counts.setdefault(r["symbol"], [0] * k)
        if sum(seen) and (since is None or r["date"] >= since):
            call = max(range(k), key=lambda b: (seen[b], -b))
            out[(r["symbol"], r["date"])] = (call, direction_of(call, json.loads(r["edges"])))
        if 0 <= int(r["bin"]) < k:
            seen[int(r["bin"])] += 1
    return out


def _result_rows(conn, market):
    """Every settled result of the market with the bin that was played, oldest first."""
    return conn.execute(
        "SELECT r.model, r.for_date, i.symbol, i.position, r.actual_bin, r.actual_return, r.hit_exact, r.hit_adjacent, r.hit_direction, r.pnl, p.bin, p.meta "
        "FROM results r JOIN instruments i ON i.id = r.instrument_id "
        "LEFT JOIN predictions p ON p.model = r.model AND p.instrument_id = r.instrument_id AND p.for_date = r.for_date "
        "WHERE i.market = ? ORDER BY r.for_date, r.model, i.position", (market,)).fetchall()


def model_summary(conn, market, k=K_BINS, stake=None, fee_per_leg=FEE_PER_LEG):
    """
    Per model over every settled result of the market, sorted by exact rate
    then P&L: hit rates, the fixed rule's P&L in return units (pnl_total),
    and the same positions in money (pnl_cash_total: `stake` per position,
    the market's costs on each leg - see Costs), with trades, wins and the
    win rate. chance_exact / chance_adjacent / chance_direction (2026-12-22)
    are the frequency baseline's hit rates on the row's own scored slots
    (frequency_calls) - the level the row's rates are read against, over
    chance_positions slots; None when the baseline had no call there.
    """
    stake = stake_for(market) if stake is None else stake
    costs = costs_for(market, fee_per_leg)
    entry = entry_closes(conn, market) if costs.whole else None
    _paid, day_paid = dividend_reader(conn, market)
    results = _result_rows(conn, market)
    baseline = frequency_calls(conn, market, k, since=min((r["for_date"] for r in results), default=None)) if results else {}
    per = {}
    for r in results:
        m = per.setdefault(r["model"], {"n": 0, "days": set(), "exact": 0, "adjacent": 0, "direction": 0, "trades": 0, "pnl": 0.0,
                                        "cash": 0.0, "wins": 0, "first": r["for_date"], "last": r["for_date"],
                                        "base_n": 0, "base_exact": 0, "base_adjacent": 0, "base_direction": 0})
        m["n"] += 1
        base = baseline.get((r["symbol"], r["for_date"]))
        if base is not None and r["actual_bin"] is not None and r["actual_return"] is not None:
            actual_direction = 1 if r["actual_return"] > 0 else (-1 if r["actual_return"] < 0 else 0)
            m["base_n"] += 1
            m["base_exact"] += int(base[0] == int(r["actual_bin"]))
            m["base_adjacent"] += int(abs(base[0] - int(r["actual_bin"])) <= 1)
            m["base_direction"] += int(base[1] == actual_direction and base[1] != 0)
        m["days"].add(r["for_date"])
        m["exact"] += int(r["hit_exact"] or 0)
        m["adjacent"] += int(r["hit_adjacent"] or 0)
        m["direction"] += int(r["hit_direction"] or 0)
        m["pnl"] += float(r["pnl"] or 0.0)
        m["last"] = max(m["last"], r["for_date"])
        m["first"] = min(m["first"], r["for_date"])
        long, scale = position_of(r["bin"], r["meta"], k)
        made = None
        if long and r["actual_return"] is not None:
            made = costs.position(r["actual_return"], scale * stake, 1, entry(r["symbol"], r["for_date"], r["actual_return"]) if entry else None,
                                  day_paid(r["symbol"], r["for_date"]))
        if made is not None:
            m["trades"] += 1
            m["cash"] += made
            m["wins"] += int(made > 0)
    out = []
    for name, m in per.items():
        n, trades, base_n = m["n"], m["trades"], m["base_n"]
        out.append({
            "name": name, "days": len(m["days"]), "positions": n,
            "exact_rate": m["exact"] / n if n else None,
            "adjacent_rate": m["adjacent"] / n if n else None,
            "direction_rate": m["direction"] / n if n else None,
            "chance_exact": m["base_exact"] / base_n if base_n else None,
            "chance_adjacent": m["base_adjacent"] / base_n if base_n else None,
            "chance_direction": m["base_direction"] / base_n if base_n else None,
            "chance_positions": base_n,
            "trades": trades, "pnl_total": m["pnl"],
            "pnl_per_trade": (m["pnl"] / trades) if trades else None,
            "pnl_cash_total": m["cash"], "pnl_cash_per_trade": (m["cash"] / trades) if trades else None,
            "wins": m["wins"], "win_rate": (m["wins"] / trades) if trades else None,
            "first_day": m["first"], "last_day": m["last"],
        })
    # young rows last: a model with one or two settled days can post 25% exact by luck and
    # would otherwise head the table, be drawn on every chart and be named "best"
    out.sort(key=lambda m: ((m["days"] or 0) < MIN_RANK_DAYS, -(m["exact_rate"] or 0), -m["pnl_total"], m["name"]))
    return out


def hold_book(dates, calls, returns, stake=STAKE, fee=FEE_PER_LEG, sizes=None, costs=None, entries=None, paid=None):
    """
    One instrument under the HOLD rule: a position is opened at the previous
    close on the first day the call is up and kept while the calls stay up,
    then sold at the close of the last up day (the morning after, when the
    next call is not up, the position is gone - we only have closes, so the
    sale is booked at that close); a position still open at the end is
    sold at the last close. The buy cost is paid once on entry, the sell cost
    once on exit, and the position's value follows the price while held.
    `calls[i]` is True when the model called day i up, False or None
    otherwise; `returns[i]` is the day's log return (None when unknown);
    `sizes[i]`, when given, scales the stake of a position opened on day i (a
    sized row). `costs` (Costs, default crypto's at `fee`) sizes and prices
    the legs; for whole shares `entries[i]` is the price a position opened on
    day i is bought at, and a day whose money buys no whole share opens
    nothing. `paid[i]` is the gross dividend per share with an ex-date inside
    day i's return (dividend_reader), booked on that day. Returns (daily
    money per date, number of positions, positions that made money).
    """
    costs = costs or Costs(None, fee)
    daily = [0.0] * len(dates)
    value, units, received = None, 0, 0.0
    entry_cost = 0.0
    trades = wins = 0
    for i in range(len(dates)):
        up = bool(calls[i]) and returns[i] is not None
        if up:
            if value is None:
                money = stake * (float(sizes[i]) if sizes is not None and sizes[i] else 1.0)
                if costs.whole:
                    price = entries[i] if entries is not None else None
                    units = costs.units(money, price) if price and price > 0 else 0
                    if units <= 0:
                        continue
                    money = units * price
                value, received = money, 0.0
                entry_cost = money + costs.leg(money)
                daily[i] -= costs.leg(money)
                trades += 1
            grown = value * math.exp(float(returns[i]))
            daily[i] += grown - value
            value = grown
            if paid is not None and paid[i]:
                got = costs.dividend(paid[i], units, 1)
                daily[i] += got
                received += got
            last = i + 1 >= len(dates) or not (bool(calls[i + 1]) and returns[i + 1] is not None)
            if last:
                daily[i] -= costs.leg(value)
                wins += int(value - costs.leg(value) + received - entry_cost > 0)
                value = None
    return daily, trades, wins


def hold_book_ls(dates, direction, returns, stake=STAKE, fee=FEE_PER_LEG, sizes=None, costs=None, entries=None, paid=None):
    """
    The HOLD rule with shorts: `direction[i]` is +1 (long), -1 (short) or 0 /
    None (flat). A position is opened at the previous close on the first day
    of a run of equal directions and kept while the direction holds; it is
    closed at the close of the last day of the run (a flip opens the other
    way the next day). The notional follows the price for both sides - a
    long's value, a short's buy-back cost - so a day's money is direction x
    notional x (exp(return) - 1); the market's cost on the notional at entry
    and at exit (`costs`, `entries` as in hold_book: whole shares are sold
    short as they are bought). `sizes[i]` scales the stake of a position
    opened on day i; `paid[i]` as in hold_book, a short pays it. Returns
    (daily money per date, positions, positions that made money).
    """
    costs = costs or Costs(None, fee)
    n = len(dates)
    daily = [0.0] * n
    side, notional, net, units = 0, None, 0.0, 0
    trades = wins = 0
    for i in range(n):
        d = int(direction[i]) if direction[i] and returns[i] is not None else 0
        if d == 0:
            continue
        if notional is None:
            money = stake * (float(sizes[i]) if sizes is not None and sizes[i] else 1.0)
            if costs.whole:
                price = entries[i] if entries is not None else None
                units = costs.units(money, price) if price and price > 0 else 0
                if units <= 0:
                    continue
                money = units * price
            notional, side, net = money, d, -costs.leg(money)
            daily[i] -= costs.leg(money)
            trades += 1
        growth = math.exp(float(returns[i]))
        change = side * notional * (growth - 1.0) + (costs.dividend(paid[i], units, side) if paid is not None else 0.0)
        notional *= growth
        daily[i] += change
        net += change
        following = int(direction[i + 1]) if i + 1 < n and direction[i + 1] and returns[i + 1] is not None else 0
        if following != side:
            daily[i] -= costs.leg(notional)
            net -= costs.leg(notional)
            wins += int(net > 0)
            notional, side = None, 0
    return daily, trades, wins


def ledger(conn, market, k=K_BINS, stake=None, fee_per_leg=FEE_PER_LEG):
    """
    The paper-trading book, day by day, under three rules. DAILY: every long
    call is a round trip - the stake bought at the previous close, sold at
    the day's close, a fee on each leg. HOLD: a position is kept while the
    calls stay up and sold when they stop, so consecutive up days cost one
    fee pair and compound (hold_book). OPEN: every long call bought at the
    session's own open and sold at its close (open_close_pnl) - the rule a
    reader can follow; exported for OPEN_RULE_MARKETS only. Per model the
    money made each settled day (zero when it sat out, None when it had no
    result) and the running total; and the market benchmark for each rule -
    buying every instrument every day with the same stake and fees (daily,
    and open to close), or buying everything on the first day and holding to
    the last (hold): what the instruments themselves gave over the same days.
    Dates are the settled days, oldest first. Every position is sized and
    priced by the market's Costs (whole shares at Bolero's costs for the
    shares since 31 Oct 2026); a share position whose money buys no whole
    share is not taken.
    """
    stake = stake_for(market) if stake is None else stake
    costs = costs_for(market, fee_per_leg)
    rows = _result_rows(conn, market)
    dates = sorted({r["for_date"] for r in rows})
    index = {d: i for i, d in enumerate(dates)}
    n = len(dates)
    bars = {i["symbol"]: bars_by_date(conn, base_instrument_id(conn, i)) for i in instruments(conn, market, active_only=False)}
    bar_dates = {symbol: sorted(b) for symbol, b in bars.items()}
    # the game's own days from the store: the window a settled day spans starts after the GAME day before it
    # (not the previous SETTLED day - an unsettled day in between must not stretch a daily position over two sessions)
    game_dates = [r[0] for r in conn.execute("SELECT DISTINCT date FROM game_days WHERE market = ? ORDER BY date", (market,)).fetchall()]
    paid, day_paid = dividend_reader(conn, market)      # the shares' dividends (2026-12-23), in every rule's money and in the market's

    def session(symbol, i):
        """
        (open, close, first session) of the window settled day i spans: the close of the
        instrument's bar on the day and the open of its first bar after the
        game day before it - the day's own bar for a daily game, the week's
        first session for a week game (a day with no game day before it in
        the store uses its own bar). None when a price is missing.
        """
        b = bars.get(symbol, {})
        last = b.get(dates[i])
        if not last or last[1] <= 0:
            return None
        ds = bar_dates.get(symbol, [])
        g = bisect.bisect_left(game_dates, dates[i]) - 1
        previous = game_dates[g] if g >= 0 else None
        j = bisect.bisect_right(ds, previous) if previous is not None else bisect.bisect_left(ds, dates[i])
        opened = ds[j] if j < len(ds) and ds[j] <= dates[i] else dates[i]
        first = b.get(opened)
        return (first[0], last[1], opened) if first and first[0] > 0 else None
    def entry_at(symbol, i, ret):
        """The previous close a daily position on settled day i is bought at: the day's close x exp(-ret)."""
        bar = bars.get(symbol, {}).get(dates[i])
        return bar[1] * math.exp(-ret) if bar and bar[1] > 0 and ret is not None else None

    def priced(ret, money, side, entry, dividend=0.0):
        """One position's money under the market's costs (Costs.position); crypto needs no price."""
        return costs.position(ret, money, side, entry, dividend)

    def entries_of(symbol, ret):
        return [entry_at(symbol, i, ret[i]) for i in range(n)] if costs.whole else None
    # per model and instrument: the call (up or not) and the return per date
    calls, rets, seen, scales, sides = {}, {}, {}, {}, {}
    market_ret = {}
    for r in rows:
        i = index[r["for_date"]]
        key = (r["model"], r["symbol"])
        long, scale = position_of(r["bin"], r["meta"], k)
        calls.setdefault(key, [None] * n)[i] = long
        scales.setdefault(key, [1.0] * n)[i] = scale
        sides.setdefault(key, [0] * n)[i] = signed_position(r["bin"], r["meta"], k)[0]   # with shorts on
        rets.setdefault(key, [None] * n)[i] = None if r["actual_return"] is None else float(r["actual_return"])
        seen.setdefault(r["model"], set()).add(i)
        if r["actual_return"] is not None:
            market_ret.setdefault(r["symbol"], [None] * n)[i] = float(r["actual_return"])

    def series(daily, model_seen=None):
        running, out = 0.0, []
        for i, d in enumerate(dates):
            if model_seen is not None and i not in model_seen:
                out.append([d, None, None])
                continue
            running += daily[i]
            out.append([d, round(daily[i], 4), round(running, 4)])
        return out

    daily_models, hold_models, hold_stats, open_models, open_stats = {}, {}, {}, {}, {}
    daily_counts, open_counts = {}, {}   # positions per model per day under the daily and the open rule (followed_plan's thresholds)
    daily_by, open_by = {}, {}           # per model, per day, the money per instrument under each rule (followed_plan's positions, 15 Oct 2026)
    daily_move, open_move = {}, {}       # the same positions' moves in percent (the cards show them; whole shares and fixed fees hide them in the money)
    # the plan's ranking figure (book_edge, 2026-12-22): per model and day under each rule, over the slots the row was
    # scored on and the market could buy - S the slots, M the market's money on them (one stake each), C the row's
    # exposure (its positions' sizes; a count for an unsized row), R the row's money on them
    edge = {"daily": {}, "open": {}}
    # the market itself per day under each rule: its positions (instruments it could buy) - the matched-exposure yardstick
    market_counts = {"daily": [0] * n, "open": [0] * n}
    # the same rules with shorts on (a lower-half bin is a short): money per model and the position counts
    ls_daily, ls_daily_stats, ls_hold, ls_hold_stats, ls_open, ls_open_stats = {}, {}, {}, {}, {}, {}
    for (model, symbol), call in calls.items():
        ret = rets[(model, symbol)]
        size = scales[(model, symbol)]
        side = sides[(model, symbol)]
        day = daily_models.setdefault(model, [0.0] * n)
        oday = open_models.setdefault(model, [0.0] * n)
        ostat = open_stats.setdefault(model, {"trades": 0, "wins": 0})
        lday = ls_daily.setdefault(model, [0.0] * n)
        lstat = ls_daily_stats.setdefault(model, {"trades": 0, "wins": 0})
        loday = ls_open.setdefault(model, [0.0] * n)
        lostat = ls_open_stats.setdefault(model, {"trades": 0, "wins": 0})
        dcount = daily_counts.setdefault(model, [0] * n)
        ocount = open_counts.setdefault(model, [0] * n)
        dby = daily_by.setdefault(model, {})
        oby = open_by.setdefault(model, {})
        dmv = daily_move.setdefault(model, {})
        omv = open_move.setdefault(model, {})
        dedge = edge["daily"].setdefault(model, {key: [0.0] * n for key in "SMCR"})
        oedge = edge["open"].setdefault(model, {key: [0.0] * n for key in "SMCR"})
        for i in range(n):
            if ret[i] is None:
                continue
            bar = session(symbol, i)
            entry = entry_at(symbol, i, ret[i]) if costs.whole else None
            oret = math.log(bar[1] / bar[0]) if bar else None
            # the dividends each rule's position is held over: from the close before the window, or from its first open
            ddiv, odiv = day_paid(symbol, dates[i]), paid(symbol, bar[2], dates[i]) if bar else 0.0
            # the market's own position on this slot under each rule (None: nothing it could buy there)
            dmarket = priced(ret[i], stake, 1, entry, ddiv)
            omarket = priced(oret, stake, 1, bar[0], odiv) if bar else None
            if dmarket is not None:
                dedge["S"][i] += 1
                dedge["M"][i] += dmarket
            if omarket is not None:
                oedge["S"][i] += 1
                oedge["M"][i] += omarket
            if call[i]:
                pnl = priced(ret[i], size[i] * stake, 1, entry, ddiv)
                if pnl is not None:
                    day[i] += pnl
                    dby.setdefault(dates[i], {})[symbol] = round(pnl, 4)
                    dmv.setdefault(dates[i], {})[symbol] = move_pct(ret[i])
                    dcount[i] += 1
                    if dmarket is not None:
                        dedge["C"][i] += size[i]
                        dedge["R"][i] += pnl
                pnl = priced(oret, size[i] * stake, 1, bar[0], odiv) if bar else None
                if pnl is not None:
                    oday[i] += pnl
                    oby.setdefault(dates[i], {})[symbol] = round(pnl, 4)
                    omv.setdefault(dates[i], {})[symbol] = move_pct(oret)
                    ocount[i] += 1
                    ostat["trades"] += 1
                    ostat["wins"] += int(pnl > 0)
                    if omarket is not None:
                        oedge["C"][i] += size[i]
                        oedge["R"][i] += pnl
            if side[i]:
                pnl = priced(ret[i], size[i] * stake, side[i], entry, ddiv)
                if pnl is not None:
                    lday[i] += pnl
                    lstat["trades"] += 1
                    lstat["wins"] += int(pnl > 0)
                pnl = priced(oret, size[i] * stake, side[i], bar[0], odiv) if bar else None
                if pnl is not None:
                    loday[i] += pnl
                    lostat["trades"] += 1
                    lostat["wins"] += int(pnl > 0)
        entries = entries_of(symbol, ret)
        dividend = [day_paid(symbol, d) for d in dates] if costs.whole else None
        held, trades, wins = hold_book(dates, call, ret, stake, fee_per_leg, sizes=size, costs=costs, entries=entries, paid=dividend)
        hday = hold_models.setdefault(model, [0.0] * n)
        for i in range(n):
            hday[i] += held[i]
        stat = hold_stats.setdefault(model, {"trades": 0, "wins": 0})
        stat["trades"] += trades
        stat["wins"] += wins
        held, trades, wins = hold_book_ls(dates, side, ret, stake, fee_per_leg, sizes=size, costs=costs, entries=entries, paid=dividend)
        lhday = ls_hold.setdefault(model, [0.0] * n)
        for i in range(n):
            lhday[i] += held[i]
        lhstat = ls_hold_stats.setdefault(model, {"trades": 0, "wins": 0})
        lhstat["trades"] += trades
        lhstat["wins"] += wins
    bench_daily, bench_hold, bench_open = [0.0] * n, [0.0] * n, [0.0] * n
    # and what SELLING everything gave - the yardstick of the long-and-short views next to the buying line
    sold_daily, sold_hold, sold_open = [0.0] * n, [0.0] * n, [0.0] * n
    for symbol, ret in market_ret.items():
        for i in range(n):
            if ret[i] is not None:
                entry = entry_at(symbol, i, ret[i]) if costs.whole else None
                ddiv = day_paid(symbol, dates[i])
                bought = priced(ret[i], stake, 1, entry, ddiv)
                bench_daily[i] += bought or 0.0
                market_counts["daily"][i] += int(bought is not None)
                sold_daily[i] += priced(ret[i], stake, -1, entry, ddiv) or 0.0
                bar = session(symbol, i)
                if bar:
                    oret, odiv = math.log(bar[1] / bar[0]), paid(symbol, bar[2], dates[i])
                    bought = priced(oret, stake, 1, bar[0], odiv)
                    bench_open[i] += bought or 0.0
                    market_counts["open"][i] += int(bought is not None)
                    sold_open[i] += priced(oret, stake, -1, bar[0], odiv) or 0.0
        entries = entries_of(symbol, ret)
        dividend = [day_paid(symbol, d) for d in dates] if costs.whole else None
        held, _, _ = hold_book(dates, [r is not None for r in ret], ret, stake, fee_per_leg, costs=costs, entries=entries, paid=dividend)
        sold, _, _ = hold_book_ls(dates, [-1 if r is not None else 0 for r in ret], ret, stake, fee_per_leg, costs=costs, entries=entries, paid=dividend)
        for i in range(n):
            bench_hold[i] += held[i]
            sold_hold[i] += sold[i]
    return {
        "dates": dates,
        # internal: positions per model per day; export_page_json reads it for followed_plan and drops it from the page record
        "_counts": {"daily": daily_counts, "open": open_counts, "seen": {m: sorted(v) for m, v in seen.items()},
                    "by_instrument": {"daily": daily_by, "open": open_by}, "moves": {"daily": daily_move, "open": open_move},
                    "edge": edge, "market": market_counts},
        "models": {m: series(day, seen[m]) for m, day in daily_models.items()},
        "benchmark": series(bench_daily),
        # the positions each market line is made of (2026-12-22): a book's total is read next to the market's with both counts
        "market_positions": {"daily": sum(market_counts["daily"]), "open": sum(market_counts["open"])},
        "hold": {"models": {m: series(day, seen[m]) for m, day in hold_models.items()}, "benchmark": series(bench_hold),
                 "stats": {m: {"trades": st["trades"], "wins": st["wins"], "total": round(sum(hold_models[m]), 4),
                               "win_rate": (st["wins"] / st["trades"]) if st["trades"] else None,
                               "per_trade": (sum(hold_models[m]) / st["trades"]) if st["trades"] else None}
                           for m, st in hold_stats.items()}},
        "open": {"models": {m: series(day, seen[m]) for m, day in open_models.items()}, "benchmark": series(bench_open),
                 "stats": {m: {"trades": st["trades"], "wins": st["wins"], "total": round(sum(open_models[m]), 4),
                               "win_rate": (st["wins"] / st["trades"]) if st["trades"] else None,
                               "per_trade": (sum(open_models[m]) / st["trades"]) if st["trades"] else None}
                           for m, st in open_stats.items()}},
        # the same three rules with shorts on; "benchmark" is what SELLING everything gave (the buying lines above stay the other yardstick)
        "short": {rule: {"models": {m: series(day, seen[m]) for m, day in books.items()}, "benchmark": series(sold),
                         "stats": {m: {"trades": st["trades"], "wins": st["wins"], "total": round(sum(books[m]), 4),
                                       "win_rate": (st["wins"] / st["trades"]) if st["trades"] else None,
                                       "per_trade": (sum(books[m]) / st["trades"]) if st["trades"] else None}
                                   for m, st in stats.items()}}
                  for rule, books, stats, sold in (("daily", ls_daily, ls_daily_stats, sold_daily), ("hold", ls_hold, ls_hold_stats, sold_hold), ("open", ls_open, ls_open_stats, sold_open))},
    }


def daily_series(conn, market, k=K_BINS):
    """
    Per settled day: mean exact / direction rate over every model and position, and the best model's exact rate.
    chance_exact (2026-12-22): the frequency baseline's exact rate that day over the day's instruments
    (frequency_calls) - the line the day's mean is drawn against; None on a day it had no call.
    """
    rows = conn.execute(
        "SELECT r.for_date AS day, r.model, AVG(r.hit_exact) AS exact, AVG(r.hit_direction) AS direction, SUM(r.pnl) AS pnl "
        "FROM results r JOIN instruments i ON i.id = r.instrument_id WHERE i.market = ? GROUP BY r.for_date, r.model ORDER BY r.for_date",
        (market,)).fetchall()
    by_day = {}
    for r in rows:
        by_day.setdefault(r["day"], []).append(r)
    baseline = frequency_calls(conn, market, k, since=min(by_day)) if by_day else {}
    line = {}
    for r in conn.execute("SELECT date, symbol, bin FROM game_days WHERE market = ? AND date >= ?", (market, min(by_day) if by_day else "")):
        base = baseline.get((r["symbol"], r["date"]))
        if base is not None:
            hit = line.setdefault(r["date"], [0, 0])
            hit[0] += int(base[0] == int(r["bin"]))
            hit[1] += 1
    series = []
    for day in sorted(by_day):
        group = by_day[day]
        best = max(group, key=lambda g: g["exact"])
        series.append({"date": day, "models": len(group),
                       "chance_exact": (line[day][0] / line[day][1]) if day in line else None,
                       "exact_mean": sum(g["exact"] for g in group) / len(group),
                       "direction_mean": sum(g["direction"] for g in group) / len(group),
                       "best_exact": best["exact"], "best_model": best["model"],
                       "pnl_mean": sum(g["pnl"] for g in group) / len(group)})
    return series


def chart_series(conn, market, member, dates):
    """
    What an instrument's chart needs for the dates it draws, aligned to
    them: the game day's return and bin edges (None on a date that is not a
    game day of this market), and per model the bin it predicted for the
    date (None where it had none). The page turns a bin back into a price
    from the previous GAME day's close - close x exp(-return), exactly as the
    settlement does - which is not the instrument's own previous bar when
    another instrument lacked a day in between.
    """
    if not dates:
        return {"edges": [], "moves": [], "course": {}}
    since = dates[0]
    index = {d: i for i, d in enumerate(dates)}
    edges = [None] * len(dates)
    moves = [None] * len(dates)
    for r in conn.execute("SELECT date, ret, edges FROM game_days WHERE market = ? AND symbol = ? AND date >= ? ORDER BY date",
                          (market, member["symbol"], since)).fetchall():
        i = index.get(r["date"])
        if i is None:
            continue
        edges[i] = [round(float(e), 6) for e in json.loads(r["edges"])]    # 1e-6 of a return: nothing the page shows resolves finer, and it halves the record
        moves[i] = round(float(r["ret"]), 8)
    course = {}
    for r in conn.execute("SELECT model, for_date, bin FROM predictions WHERE instrument_id = ? AND for_date >= ? ORDER BY for_date",
                          (member["id"], since)).fetchall():
        i = index.get(r["for_date"])
        # a ticket for a date that is no game day (any more) has no edges to
        # stand on - a re-cut dropped the day but the settled rows stay - so
        # it is not drawn
        if i is None or r["bin"] is None or edges[i] is None:
            continue
        course.setdefault(r["model"], [None] * len(dates))[i] = int(r["bin"])
    return {"edges": edges, "moves": moves, "course": course}


def plan_rule(market):
    """The rule the page's plan follows a book under: open to close for the markets that have it (a reader can follow it), else the daily round trip."""
    return "open" if market in OPEN_RULE_MARKETS else "daily"


def close_instant(market, day):
    """
    The moment a game day's call is judged, as a UTC datetime: a crypto day
    (and a crypto week, dated by its Sunday) closes at the next 00:00 UTC; a
    share session (and a share week, dated by its last session) at the
    Euronext close of that date: 17:30 Brussels time, 14:00 on a half day.
    """
    d = date.fromisoformat(day)
    if str(market).startswith("shares"):
        return euronext_close(d.isoformat())
    nxt = d + timedelta(days=1)
    return datetime(nxt.year, nxt.month, nxt.day, 0, 0, tzinfo=timezone.utc)


def ticket_written(file_path):
    """
    When a day file's ticket (its newPrediction) was made, as a UTC datetime:
    the file's "madeAt" (Predictor.stampTicket, since 13 Oct 2026), else - a
    file written before that - its modification time, which
    Predictor.update_matching_numbers keeps when it re-links the files.
    None when neither can be read.
    """
    try:
        with open(file_path) as handle:
            made = json.load(handle).get("madeAt")
        if made:
            stamp = datetime.fromisoformat(str(made))
            return stamp if stamp.tzinfo else stamp.replace(tzinfo=timezone.utc)
    except (OSError, ValueError, TypeError, AttributeError, json.JSONDecodeError):
        pass
    try:
        return datetime.fromtimestamp(os.path.getmtime(file_path), tz=timezone.utc)
    except OSError:
        return None


def ticket_times(path, market):
    """
    {game day: when its ticket was made}. A day's ticket is the newPrediction
    of the day file before it, so it was made when that file was written
    (ticket_written: its "madeAt", else its modification time - the same
    reading as next_day_predictions' made_at). A day whose ticket was made
    too late to be followed (entry_instant) was back-built - the history the
    market games were started with on 1 and 5 Oct 2026, or a missed run's day
    rebuilt the morning after.
    """
    folder = os.path.join(path, "data", "database", market) if path else None
    if not folder or not os.path.isdir(folder):
        return {}
    dated = sorted((d, n) for d, n in ((day_file_date(n), n) for n in os.listdir(folder)) if d)
    out = {}
    for (prev_day, prev_name), (day, _name) in zip(dated, dated[1:]):
        stamp = ticket_written(os.path.join(folder, prev_name))
        if stamp is not None:
            out[day] = stamp
    return out


def entry_instant(market, day, previous_game_day=None):
    """
    The last moment a day's ticket can be up for the plan's book to be
    followable as it is booked, as a UTC datetime (followed_plan's live test).
    Open-to-close markets: the window's first open (ledger.session) - the
    day's own session for shares; for a share week the first session after
    the previous game day (next_session, as followed_plan books it; until
    2026-12-28 the first weekday, so a ticket made in the weekend after a
    closed Friday read not live) - at the Euronext open of that date, 09:00
    Brussels time. A crypto week: the end of the week's first UTC day (the
    Week ahead card still says "a market order now" until then). A crypto
    day: its close (close_instant) - its daily book buys at 00:00 UTC, before
    any ticket can be up, which the page says. Without a game day before it
    a share week uses its own date, as ledger.session does.
    """
    d = date.fromisoformat(day)
    prev = date.fromisoformat(previous_game_day) if previous_game_day else None
    if plan_rule(market) == "open":
        first = d
        if is_period_game(market) and prev is not None:
            first = min(date.fromisoformat(next_session(market, previous_game_day)), d)
        return euronext_open(first.isoformat())
    if is_period_game(market):
        # a month game without a game day before it starts on the 1st of its month, a week game six days before its Sunday
        start = prev + timedelta(days=1) if prev is not None else (d.replace(day=1) if is_month_game(market) else d - timedelta(days=6))
        end = start + timedelta(days=1)
        return datetime(end.year, end.month, end.day, 0, 0, tzinfo=timezone.utc)
    return close_instant(market, day)


def book_edge(per_day, positions, lo, hi, margin=PLAN_MARGIN_SE):
    """
    The plan's ranking figure for one row over the settled days lo..hi-1
    (decision 2026-12-22): how much more one position of the row made than
    one position of the market on the same instruments and days. `per_day`
    holds, per settled day, over the slots the row was scored on and the
    market could buy: S the slots, M the market's money on them (one stake
    each, the same costs), C the row's exposure (its positions' sizes: a
    count for an unsized row), R the row's money on them; `positions` the
    row's positions per day.

    With c the row's size on a slot (0 when flat) and m the market's money
    there, the edge is the covariance form sum((c - mean c) x (m - mean m))
    over the slots, divided by the exposure: the mean money of the row's
    positions minus the market's mean position on the same slots. Costs
    cancel (both sides pay them on every position), a row that is always
    long or never long has an edge of exactly zero, and trading less earns
    nothing. The standard error treats a day as one observation (the
    instruments of a day move together): the day sums g_d of the products,
    se = sqrt(D / (D - 1) x sum((g_d - mean g)^2)) / exposure. The bound is
    mean - margin x se. Returns {days, positions, exposure, mean, se, bound,
    market_mean}; mean, se and bound are None without two scored days or
    without a position.
    """
    S, M, C, R = (per_day[key][lo:hi] for key in "SMCR")
    slots, exposure = sum(S), sum(C)
    days = sum(1 for v in S if v > 0)
    taken = int(sum(positions[lo:hi]))
    out = {"days": days, "positions": taken, "exposure": round(exposure, 4), "mean": None, "se": None, "bound": None,
           "market_mean": (sum(M) / slots) if slots else None}
    if days < 2 or not exposure > 0:
        return out
    mbar, cbar = sum(M) / slots, exposure / slots
    g = [R[j] - C[j] * mbar - cbar * (M[j] - S[j] * mbar) for j in range(len(S)) if S[j] > 0]
    total = sum(g)
    centre = total / days
    se = math.sqrt(days / (days - 1.0) * sum((v - centre) ** 2 for v in g)) / exposure
    mean = total / exposure
    out.update({"mean": mean, "se": se, "bound": mean - margin * se})
    return out


def plan_pick(edges, min_days, min_trades, order=None):
    """
    The plan's rule on the rows' edges ({row: book_edge}): among the rows
    with `min_days` scored days and `min_trades` positions in the window the
    highest bound, ties to `order` (the page's model order) then the name -
    followed only when that bound is above zero. Returns (row, "book") or
    (None, "wait"). markets.js pickByEdge is the same rule on the exported
    figures (a test holds the two to the same answer).
    """
    rank = {m: j for j, m in enumerate(order or [])}
    ranked = sorted((m for m, e in edges.items() if e["bound"] is not None and e["days"] >= min_days and e["positions"] >= min_trades),
                    key=lambda m: (-edges[m]["bound"], rank.get(m, len(rank)), m))
    if ranked and edges[ranked[0]]["bound"] > 0:
        return ranked[0], "book"
    return None, "wait"


def followed_plan(conn, market, book, path=None, k=K_BINS, rule_from=None):
    """
    What following the page's own plan would have made, settled day by settled
    day (Today's plan for a daily market, the Week ahead card for a week game).

    On every settled day the row is picked the way the page picks it, from the
    record as it stood after the PREVIOUS settled day - nothing of the day
    itself is used. For a day (a week or month by its first day) before
    PLAN_RULE_FROM, the old rule: the best book under the plan's rule (open
    to close where the market has it, else the daily round trip) among the
    rows with at least PLAN_MIN_TRADES positions (WEEK_PLAN_MIN_TRADES for a
    week game), ties to the page's model order; while no book has that many
    positions the page fell back to the best exact rate (rows with fewer than
    MIN_RANK_DAYS days last), and so does this. From PLAN_RULE_FROM on
    (`rule_from` moves it for a test or a what-if): the book with the highest
    edge bound above zero (book_edge, plan_pick), else no row - picked_by
    "wait", nothing bought. The followed row's money on the day under the
    same rule is what a follower made; a picked row without a call that day
    made nothing. The market under the same rule - every instrument, the same
    stake and fees - is the yardstick.

    Each point says whether the day's ticket was made before the plan's
    entry (ticket_times against entry_instant: the open for shares, the end
    of the week's first day for a crypto week, the close for a crypto day):
    only those days could have been followed as booked; the others show what
    the rule would have done, not a record.

    Returns {rule, min_trades, points: [[date, model, picked_by, positions,
    pnl, total, live, market_pnl, by_symbol, moves, market_positions,
    exposure]], first_live, totals} or None without settled days. by_symbol
    (15 Oct 2026) is {symbol: money} of the followed row's positions that day
    under the rule - the user page's positions, per coin or share; moves
    (31 Oct 2026) the same positions' moves in percent, which whole shares
    and fixed fees hide in the money. market_positions and exposure
    (2026-12-22): the positions the market's money that day is made of, and
    the followed positions' sizes added up (their count for an unsized row) -
    what the pages need to hold the plan against the SAME exposure (exposure
    x the day's mean market position) instead of against buying everything.

    What the readers of this record get when no book is ahead (2026-12-22):
    the point's model is None and its picked_by "wait"; next_pick is None and
    next_picked_by "wait". src/MarketTrader.py and src/MarketOrders.py read
    the model (points[i][1], next_pick) and a missing model has no call - the
    state they already met on the first settled day. `edges` are the rows'
    figures the next pick was made on ({row: book_edge}), `rule_from` the
    first day of the new rule, `pick_rule` its text.
    """
    dates = book.get("dates") or []
    if not dates:
        return None
    rule = plan_rule(market)
    min_trades = WEEK_PLAN_MIN_TRADES if is_period_game(market) else PLAN_MIN_TRADES
    series = book["open"]["models"] if rule == "open" else book["models"]
    bench = book["open"]["benchmark"] if rule == "open" else book["benchmark"]
    counts = book["_counts"]["open" if rule == "open" else "daily"]
    by_symbol = (book["_counts"].get("by_instrument") or {}).get("open" if rule == "open" else "daily", {})
    moves_by = (book["_counts"].get("moves") or {}).get("open" if rule == "open" else "daily", {})
    pnl_by = {m: {p[0]: p[1] for p in pts} for m, pts in series.items()}
    bench_by = {p[0]: p[1] for p in bench}
    # the exact-rate fallback, per model and day: hits, positions, days, P&L in return units (model_summary's order)
    per_day = {}
    for r in _result_rows(conn, market):
        e = per_day.setdefault(r["for_date"], {}).setdefault(r["model"], [0, 0, 0.0])
        e[0] += int(r["hit_exact"] or 0)
        e[1] += 1
        e[2] += float(r["pnl"] or 0.0)
    made = ticket_times(path, market)
    game_dates = [r[0] for r in conn.execute("SELECT DISTINCT date FROM game_days WHERE market = ? ORDER BY date", (market,)).fetchall()]
    cum_money, cum_trades, cum_exact, cum_pos, cum_days, cum_ret = {}, {}, {}, {}, {}, {}
    points, total, first_live = [], 0.0, None
    live_total = live_market = 0.0
    live_days = live_positions = 0
    rule_from = PLAN_RULE_FROM if rule_from is None else rule_from
    edge_by = (book["_counts"].get("edge") or {}).get("open" if rule == "open" else "daily", {})
    market_counts = (book["_counts"].get("market") or {}).get("open" if rule == "open" else "daily", [])
    base = base_market(market)

    def model_order():
        def summary_key(m):
            rate = cum_exact[m] / cum_pos[m] if cum_pos.get(m) else 0.0
            return (cum_days[m] < MIN_RANK_DAYS, -rate, -cum_ret[m], m)
        return sorted(cum_days, key=summary_key)

    def edges_at(upto):
        """
        Every row's book_edge over the PLAN_WINDOW settled days before index `upto`, rounded to six decimals: the
        figures the record exports, so the pick here and markets.js pickByEdge on the record read the same numbers.
        """
        lo = max(0, upto - PLAN_WINDOW)
        return {m: {key: (round(v, 6) if isinstance(v, float) else v)
                    for key, v in book_edge(per_day, counts.get(m, [0] * len(dates)), lo, upto).items()}
                for m, per_day in edge_by.items()}

    def first_day(target, previous):
        """The day a pick is made for: the game day itself, a week's or month's first session after the game day before it."""
        if not is_period_game(market) or previous is None:
            return target
        return next_session(base, previous)

    def pick(upto, start):
        """The plan's row for the day at index `upto`, from the record before it; `start` decides which rule applies."""
        if start is not None and start >= rule_from:
            return plan_pick(edges_at(upto), MIN_RANK_DAYS, min_trades, model_order())
        order = model_order()
        rank = {m: j for j, m in enumerate(order)}
        books = sorted((m for m in cum_days if cum_trades.get(m, 0) >= min_trades), key=lambda m: (-cum_money.get(m, 0.0), rank[m]))
        if books:
            return books[0], "book"
        if order:
            return order[0], "exact"
        return None, None

    for i, d in enumerate(dates):
        g = bisect.bisect_left(game_dates, d) - 1
        model, picked_by = pick(i, first_day(d, game_dates[g] if g >= 0 else None))
        pnl = pnl_by.get(model, {}).get(d) if model else None
        positions = counts.get(model, [0] * len(dates))[i] if model else 0
        exposure = edge_by.get(model, {}).get("C", [0.0] * len(dates))[i] if model and pnl is not None else 0.0
        per_symbol = dict(by_symbol.get(model, {}).get(d, {})) if model and pnl is not None else {}
        moves = {sym: v for sym, v in moves_by.get(model, {}).get(d, {}).items() if sym in per_symbol}
        if pnl is None:
            pnl, positions = 0.0, 0          # no call from the picked row that day: nothing bought
        total += pnl
        stamp = made.get(d)
        live = stamp is not None and stamp < entry_instant(market, d, game_dates[g] if g >= 0 else None)
        market_pnl = bench_by.get(d)
        if live:
            first_live = first_live or d
            live_total += pnl
            live_market += market_pnl or 0.0
            live_days += 1
            live_positions += positions
        points.append([d, model, picked_by, positions, round(pnl, 4), round(total, 4), live, None if market_pnl is None else round(market_pnl, 4), per_symbol, moves,
                       market_counts[i] if i < len(market_counts) else None, round(exposure, 4)])
        # the day settles: it enters the record the NEXT day's pick reads
        for m, pts in pnl_by.items():
            v = pts.get(d)
            if v is not None:
                cum_money[m] = cum_money.get(m, 0.0) + v
                cum_trades[m] = cum_trades.get(m, 0) + counts.get(m, [0] * len(dates))[i]
        for m, (hits, pos, ret) in per_day.get(d, {}).items():
            cum_exact[m] = cum_exact.get(m, 0) + hits
            cum_pos[m] = cum_pos.get(m, 0) + pos
            cum_days[m] = cum_days.get(m, 0) + 1
            cum_ret[m] = cum_ret.get(m, 0.0) + ret
    market_total = sum(v or 0.0 for v in bench_by.values())
    # the row the plan follows next, picked from the whole settled record (the page's pick for the coming day or week)
    next_start = next_session(base, dates[-1])
    next_model, next_picked_by = pick(len(dates), next_start)
    edges = edges_at(len(dates))
    return {"rule": rule, "min_trades": min_trades, "points": points, "first_live": first_live, "next_pick": next_model, "next_picked_by": next_picked_by,
            # the plan's rule (2026-12-22): the first day it picks for, the rows' figures the next pick stands on, its thresholds
            "rule_from": rule_from, "next_rule": "edge" if next_start >= rule_from else "total", "pick_rule": PLAN_RULE_TEXT,
            "min_days": MIN_RANK_DAYS, "window": PLAN_WINDOW, "margin_se": PLAN_MARGIN_SE, "edges": edges,
            "total": round(total, 4), "market_total": round(market_total, 4),
            "live_total": round(live_total, 4), "live_market": round(live_market, 4), "live_days": live_days, "live_positions": live_positions}


GUARD_RULE = ("the week call is the permission, the daily call the trigger: a coin the week's followed row calls up is bought "
              "at the entry of the first day of the week whose daily call for it is up, held while the daily call does not turn "
              "flat or down (a day without a daily call keeps a held position and buys nothing), sold at the close of the first "
              "day whose daily call is flat or down, bought again on the next up call, sold at the week's close at the latest; "
              "consecutive held days are one position, one fee pair, the stake scaled by a sized week row's size")


# The guard rule was chosen on 16 Oct 2026 and booked from 17 Oct; the first week it ran forward - every decision
# made after the rule existed - is the week of 19 Oct. Weeks closing before this date are in the guarded book
# too, but booked after the fact: the Admin market page marks them. The user pages count this book only from the
# first full week they showed it (markets.GUARD_SHOWN_FROM, 26 Oct) and the plain week before it.
GUARD_FORWARD_FROM = "2026-10-19"
# When a guarded position is SOLD (decision 2026-12-22, a SERIES BREAK of the guarded week book). The rule above held
# a position through the day its daily call named flat or down and sold at that day's close, while the call is known
# before the day starts: an up call was used on its own day, a flat or down call only from the next day on, so a
# right daily call lost about 40% of what it was worth on crypto and could not end ahead on shares. From the week
# whose first day is GUARD_ENTRY_SELL_FROM on, the sale is at the ENTRY of the first day called flat or down:
#   shares  that day's open - the ticket is up the evening before, and the buy is at an open too;
#   crypto  both legs at the reader's hour, 09:00 Brussels time (src/MarketTrader.py Prices.exec_price): the buy on
#           the first up day, the sale on the first flat or down day, a position held to the week's end on the
#           morning after it. The close before the day (00:00 UTC) precedes the 00:05 ticket, so mirroring the old
#           buy would have made both legs unfollowable. Without the hour's bar a leg falls back to the close before
#           its day and the week is not live.
# Weeks before it keep the old rule and their money; every point says which rule booked it (index 10: "close" or
# "entry") and carries the week's money under the old rule (index 11), so the old series stays its own line.
GUARD_ENTRY_SELL_FROM = "2026-12-28"
GUARD_RULE_ENTRY = ("from the week of 28 Dec 2026: the same permission and trigger, but a held position is sold at the entry of "
                    "the first day whose daily call is flat or down - that day's open for a share; for a coin both the buy and "
                    "the sale are booked at 09:00 Brussels time, and a position held to the week's end is sold the morning "
                    "after it - so a day called flat or down is never held")


def guard_held(days, entry, exit_day, reason, sell="close"):
    """
    The game days one guarded position is held over: from its entry day to
    its exit day inclusive under the old rule (sold at that day's close) and
    for a week-end sale; under the entry-sell rule (GUARD_ENTRY_SELL_FROM) a
    guard sale happens at the START of the exit day, so that day is not held.
    """
    held = [d for d in days if entry <= d < exit_day]
    return held if (sell == "entry" and reason == "guard") else held + [exit_day]


def guard_trades(days, verdict):
    """
    The guarded week's positions for one instrument, from its daily calls
    (16-17 Oct 2026). `days` are the week's game days in order,
    `verdict(day)` True (up), False (flat or down) or None (no daily call).
    Out at the start; on a day whose call is True the position is bought at
    the day's entry (or kept); on a day whose call is False a held position
    is sold at that day's close (the call is known during the day, the sell
    is at its close) and nothing is bought; a day without a call keeps a
    held position and buys nothing (the daily book holds nothing on a
    missing call either). Returns
    ([(entry_day, exit_day, reason)], open_entry_day): reason "guard" for a
    sale on a flat or down call, "week end" for the week's close; an
    open_entry_day when a position is still held after the last day given.
    """
    trades, entry = [], None
    for d in days:
        call = verdict(d)
        if entry is None and call is True:
            entry = d
        if entry is not None and call is False:
            trades.append((entry, d, "guard"))
            entry = None
    return trades, entry


def call_word(bin_value, size, k=K_BINS):
    """'up', 'flat' or 'down' of one call, the way the pages say it; None without a call."""
    if size is not None:
        return "up" if size > 0 else "flat"
    if bin_value is None:
        return None
    b = int(bin_value)
    return "up" if b >= k / 2 else ("down" if b < k / 2 - 1 else "flat")


def next_session(market, day):
    """The next game day after `day`: the next calendar day for crypto, the next Euronext session for shares."""
    d = date.fromisoformat(str(day)[:10]) + timedelta(days=1)
    if base_market(market) == "crypto":
        return d.isoformat()
    while d.weekday() >= 5 or d.isoformat() in EURONEXT_CLOSED:
        d += timedelta(days=1)
    return d.isoformat()


def guarded_week(conn, market, path, week_followed, k=K_BINS, stake=None, fee=FEE_PER_LEG, sell_from=None):
    """
    The week game played with the daily guard (GUARD_RULE) - the rule the
    user page follows for its week positions since 17 Oct 2026; the plain
    week book (followed_plan) stays the Admin view's. Per settled week: the
    week's followed row (the week followed_plan's pick), its up calls, and per
    game day of that week the daily followed row's call for the instrument
    (the base market's followed_plan pick for the day). Money per position
    under the week game's rule: the daily round trip compounding over the
    held days for crypto (bought at the previous close), open to close for
    shares (the entry day's open to the exit day's close); one fee pair per
    position, the stake scaled by a sized week row's size (position_of). A
    week is live when its week ticket was (week_followed) and every daily
    ticket of its days was. Each position belongs to its week: the page
    books it at the week's close W, with the market it is measured against.

    `now` is the week in progress: the held and sold-out positions after the
    settled days of this week, and for the running day (the day the newest
    daily ticket is for) what the rule does: "hold", "sell" (at the running
    day's close: a flat or down call, or the week's last day), "buy" (on an
    up call: the week's start, a first up call later in the week, or a
    re-entry after a sale) or "out". Each sold position of this week comes as
    [entry_day, exit_day, reason, money, log_move, entry_price, exit_price].
    Each position of a settled week is [symbol, entry_day, exit_day, money,
    reason, move in percent]; the money under the market's Costs (whole
    shares at Bolero's costs for the shares), 0 for a share position whose
    money buys no whole share.

    The sale of a guarded position follows the week's sell rule
    (GUARD_ENTRY_SELL_FROM, `sell_from` for a test or a what-if): "close"
    for the weeks before it, "entry" from it on. A point is [week, row,
    positions, money, total, live, market, by_symbol, trades, guarded, sell
    rule, money under the old rule]; a record from before 2026-12-22 ends at
    `guarded` and is all "close".
    """
    if not week_followed or not week_followed.get("points"):
        return None
    sell_from = GUARD_ENTRY_SELL_FROM if sell_from is None else sell_from
    stake = stake_for(market) if stake is None else stake
    costs = costs_for(market, fee)
    base = base_market(market)
    rule = plan_rule(market)
    day_book = ledger(conn, base, k)
    day_followed = followed_plan(conn, base, day_book, path=path, k=k) or {"points": [], "next_pick": None}
    day_model = {p[0]: p[1] for p in day_followed["points"]}
    day_live = {p[0]: bool(p[6]) for p in day_followed["points"]}
    calls, rets, words = {}, {}, {}
    for r in _result_rows(conn, base):
        size = size_of(r["meta"])
        if r["bin"] is None and size is None:
            continue
        calls[(r["model"], r["symbol"], r["for_date"])] = position_of(r["bin"], r["meta"], k)[0]
        words[(r["model"], r["symbol"], r["for_date"])] = call_word(r["bin"], size, k)
        if r["actual_return"] is not None:
            rets[(r["symbol"], r["for_date"])] = float(r["actual_return"])
    base_days = sorted({d for (_s, d) in rets})
    week_up = {}
    for r in _result_rows(conn, market):
        if r["bin"] is None and size_of(r["meta"]) is None:
            continue
        long, scale = position_of(r["bin"], r["meta"], k)
        week_up[(r["model"], r["symbol"], r["for_date"])] = scale if long else 0.0     # the stake scale of an up call, 0 when not up
    symbols = [i["symbol"] for i in instruments(conn, market, active_only=False)]
    bars = {i["symbol"]: bars_by_date(conn, base_instrument_id(conn, i)) for i in instruments(conn, base, active_only=False)}
    bar_days = {symbol: sorted(b) for symbol, b in bars.items()}
    paid, _day_paid = dividend_reader(conn, base)     # a share position is bought at an open: every ex-date after its entry day up to its exit day is its

    def entry_price(symbol, day):
        """The price a position bought on `day` is booked from: the day's open for shares, the close before it for crypto."""
        b = bars.get(symbol, {})
        if rule == "open":
            return b[day][0] if day in b else None
        ds = bar_days.get(symbol, [])
        j = bisect.bisect_left(ds, day) - 1
        return b[ds[j]][1] if j >= 0 else None

    def exit_price(symbol, day):
        """The price a position sold at the close of `day` is booked at: that day's close."""
        bar = bars.get(symbol, {}).get(day)
        return bar[1] if bar else None

    def money(symbol, held, scale=1.0):
        """
        One position over the held days at `scale` times the stake: (money, log move) - None when a price is
        missing. The move runs from entry_price of the first held day to exit_price of the last: the open to
        the close for shares, the close before to the close for crypto - the sum of the daily game's returns,
        which are close to close on the same bars (equal on every settled crypto day, 17 Oct 2026), so a day
        missing from the daily record inside a held span still counts and the money matches the prices shown.
        """
        if not held:
            return None
        a, z = entry_price(symbol, held[0]), exit_price(symbol, held[-1])
        if a is None or z is None or a <= 0 or z <= 0:
            return None
        ret = math.log(z / a)
        return costs.position(ret, scale * stake, 1, a, paid(symbol, held[0], held[-1])) or 0.0, ret

    def verdict_for(symbol):
        def verdict(d):
            m = day_model.get(d)
            return calls.get((m, symbol, d)) if m else None
        return verdict

    hour = {}

    def hour_prices(symbol):
        """The instrument's prices at the reader's hour (MarketTrader.Prices), read once; None when they cannot be."""
        if "prices" not in hour:
            try:
                try:
                    from src.MarketTrader import Prices, _bars, _hourly, exec_instant
                except ImportError:
                    from MarketTrader import Prices, _bars, _hourly, exec_instant
                hour["prices"] = {i["symbol"]: Prices(base, _bars(conn, base_instrument_id(conn, i)), _hourly(conn, base_instrument_id(conn, i)))
                                  for i in instruments(conn, base, active_only=False)}
                hour["instant"] = exec_instant
            except Exception as exc:      # the trader's module is not this one's to break on
                print(f"{market}: the reader's-hour prices could not be read - {type(exc).__name__}: {exc}")
                hour["prices"], hour["instant"] = {}, None
        return hour["prices"].get(symbol)

    def legs(symbol, e, x, reason, sell):
        """
        (entry price, exit price, followable) of one position bought on day `e` and sold on day `x` under the
        week's sell rule. "close": the book's old prices (entry_price, exit_price). "entry" (GUARD_ENTRY_SELL_FROM):
        a share is bought at e's open and sold at x's open on a guard sale (x's close at the week's end); a coin's
        legs are both at the reader's hour (Prices.exec_price) - the sale on x for a guard sale, on the morning
        after x at the week's end - followable only when both hours' bars are stored.
        """
        if sell != "entry":
            return entry_price(symbol, e), exit_price(symbol, x), True
        if rule == "open":
            b = bars.get(symbol, {})
            return (b[e][0] if e in b else None), ((b[x][0] if x in b else None) if reason == "guard" else exit_price(symbol, x)), True
        p = hour_prices(symbol)
        if p is None:
            return None, None, False
        out_day = x if reason == "guard" else next_session(base, x)
        return p.exec_price(e), p.exec_price(out_day), p.followable(e) and p.followable(out_day)

    def trade_money(symbol, e, x, reason, scale, sell):
        """One position at `scale` times the stake under the sell rule: (money, log move, followable) - None when a price is missing."""
        a, z, ok = legs(symbol, e, x, reason, sell)
        if a is None or z is None or a <= 0 or z <= 0:
            return None
        ret = math.log(z / a)
        return costs.position(ret, scale * stake, 1, a, paid(symbol, e, x)) or 0.0, ret, ok

    def run_week(symbol, days, scale, close_day, sell="close"):
        """
        The positions of one instrument over the week's days in the daily record; a position still held after
        them runs to the week's close (`close_day`, its last game day: a last day missing from the daily record
        has no call and keeps the position) when that day has a price, else to the last day present. A position
        whose price is missing keeps its place with money None (the week is then not live). Returns (positions,
        every leg followable).
        """
        trades, entry = guard_trades(days, verdict_for(symbol))
        end = close_day if close_day and exit_price(symbol, close_day) is not None else (days[-1] if days else None)
        out, followable = [], True
        for e, x, reason in trades + ([(entry, end, "week end")] if entry is not None and end else []):
            got = trade_money(symbol, e, x, reason, scale, sell)
            followable = followable and (got is None or got[2])
            out.append([symbol, e, x, None if got is None else round(got[0], 4), reason, None if got is None else move_pct(got[1])])
        return out, followable

    made = ticket_times(path, base)

    def in_time(days):
        """Every day's daily ticket was up before the reader's hour of that day (the entry-sell rule's test for a coin)."""
        hour_prices(None)
        instant = hour.get("instant")
        return instant is not None and all(made.get(d) is not None and made[d] < instant(d, base) for d in days)

    def expected_days(w):
        """The game days of the ISO week ending on `w`: Monday to `w` for crypto, the Euronext sessions among them for shares."""
        end = date.fromisoformat(w)
        if base == "crypto":
            return [(end - timedelta(days=j)).isoformat() for j in range(end.weekday(), -1, -1)]
        out = []
        for j in range(end.weekday(), -1, -1):
            d = end - timedelta(days=j)
            if d.weekday() < 5 and d.isoformat() not in EURONEXT_CLOSED:
                out.append(d.isoformat())
        return out

    points, total = [], 0.0
    first_live, live_total, live_market, live_weeks, live_positions = None, 0.0, 0.0, 0, 0
    settled_base = set(base_days)
    first_base = base_days[0] if base_days else None
    for p in week_followed["points"]:
        w, model, wlive, market_pnl = p[0], p[1], bool(p[6]), p[7]
        # the guard runs over the week's days the daily record has: a week that starts inside the daily record is
        # guarded even when a day is missing from it (an unscheduled closure, a day file not rebuilt yet) - that day
        # has no daily call, as guarded_now sees it; a week from before the daily record carries the plain week
        expected = expected_days(w)
        days = [d for d in expected if d in settled_base]
        guarded = bool(expected) and first_base is not None and expected[0] >= first_base
        # a day missing from the daily record on which the market traded (a bar exists) is a gap the follower had a
        # call for: the week cannot be vouched for as followed; a day without a bar was no game day (a closure)
        gap = any(d in bars.get(sym, {}) for d in expected if d not in settled_base for sym in symbols)
        trades = []
        sell = "entry" if guarded and expected[0] >= sell_from else "close"
        followable, old_pnl = True, None
        if model and guarded:
            old_trades = []
            for symbol in symbols:
                scale = week_up.get((model, symbol, w)) or 0.0
                if scale > 0:
                    got, ok = run_week(symbol, days, scale, expected[-1], sell)
                    trades.extend(got)
                    followable = followable and ok
                    if sell == "entry":       # the same week under the old rule: the old series' own line
                        old_trades.extend(run_week(symbol, days, scale, expected[-1], "close")[0])
            if sell == "entry":
                old_pnl = round(sum(t[3] for t in old_trades if t[3] is not None), 4)
                # a coin's legs are at the reader's hour: the daily tickets had to be up before it
                followable = followable and (rule == "open" or in_time(days))
        elif model:
            # a week from before the daily game's record (the week history goes back further): no daily call to
            # guard with, so the plain week - each up call held from the week's start to its close
            plain = p[8] if len(p) > 8 and isinstance(p[8], dict) else {}
            plain_moves = p[9] if len(p) > 9 and isinstance(p[9], dict) else {}
            trades = [[sym, expected[0] if expected else w, w, round(v, 4), "week end", plain_moves.get(sym)] for sym, v in plain.items() if v is not None]
        priced = all(t[3] is not None for t in trades)
        pnl = sum(t[3] for t in trades if t[3] is not None)
        by_symbol = {}
        for t in trades:
            if t[3] is not None:
                by_symbol[t[0]] = round(by_symbol.get(t[0], 0.0) + t[3], 4)
        total += pnl
        live = wlive and guarded and priced and followable and not gap and all(day_live.get(d, False) for d in days)
        if live:
            first_live = first_live or w
            live_total += pnl
            live_market += market_pnl or 0.0
            live_weeks += 1
            live_positions += len(trades)
        points.append([w, model, len(trades), round(pnl, 4), round(total, 4), live, market_pnl, by_symbol, trades, guarded,
                       sell if guarded else None, round(pnl, 4) if old_pnl is None else old_pnl])

    def now_legs(sell):
        """guarded_now's prices under the running week's sell rule: (trade, entry price of a day)."""
        def trade(symbol, e, x, reason, scale):
            got = trade_money(symbol, e, x, reason, scale, sell)
            return None if got is None else got[:2]

        def entry_of(symbol, day):
            return legs(symbol, day, day, "week end", sell)[0]
        return trade, entry_of

    return {"rule": GUARD_RULE, "rule_entry": GUARD_RULE_ENTRY, "sell_from": sell_from,
            "forward_from": GUARD_FORWARD_FROM, "points": points, "first_live": first_live, "total": round(total, 4),
            "live_total": round(live_total, 4), "live_market": round(live_market, 4), "live_weeks": live_weeks,
            "live_positions": live_positions,
            "now": guarded_now(conn, market, path, week_followed.get("next_pick"), day_followed.get("next_pick"),
                               base_days, verdict_for, words, week_of, k, money=money, entry_price=entry_price,
                               exit_price=exit_price, sell_from=sell_from, legs_for=now_legs)}


def guarded_now(conn, market, path, week_model, day_model_next, base_days, verdict_for, words, week_of_fn, k=K_BINS, money=None, entry_price=None,
                exit_price=None, sell_from=None, legs_for=None):
    """
    The week in progress under the guard (guarded_week's `now`), or None when the tickets do not line up.
    `sell_at` says when the running week's sales are booked: "close" (the running day's close, the rule until
    GUARD_ENTRY_SELL_FROM) or "entry" (the entry of the day called flat or down: a "sell" is then that day's open for
    a share, 09:00 Brussels time for a coin; the week's end stays the close for a share and is the morning after for
    a coin). `legs_for(sell)` gives the rule's prices (guarded_week); without it the old prices are used.
    """
    base = base_market(market)
    week_next = next_day_predictions(conn, market, path)
    day_next = next_day_predictions(conn, base, path)
    if not week_next or not day_next or not week_model:
        return None
    running = next_session(base, day_next["made_on"])
    first_day = next_session(base, week_next["made_on"])
    if week_of_fn(running) != week_of_fn(first_day):
        return None          # the week ticket is not this week's (a run missed it, or the week has closed): no guard to apply
    sell = "entry" if first_day >= (GUARD_ENTRY_SELL_FROM if sell_from is None else sell_from) else "close"
    trade, entry_of = legs_for(sell) if (legs_for and sell == "entry") else (None, None)
    settled = [d for d in base_days if week_of_fn(d) == week_of_fn(running) and d < running]
    is_last = (date.fromisoformat(running).weekday() == 6) if base == "crypto" else week_closed_by("sharesweek", running)
    out = {}
    for symbol, inst in (week_next.get("instruments") or {}).items():
        wp = next((q for q in inst.get("predictions") or [] if q["model"] == week_model), None)
        if wp is None or call_word(wp.get("bin"), wp.get("size"), k) != "up":
            continue
        scale = float(wp["size"]) if wp.get("size") is not None else 1.0
        trades, entry = guard_trades(settled, verdict_for(symbol))
        dp = next((q for q in (day_next.get("instruments") or {}).get(symbol, {}).get("predictions") or [] if q["model"] == day_model_next), None)
        word = call_word(dp.get("bin"), dp.get("size"), k) if dp else None
        today_up = None if word is None else word == "up"
        if entry is not None:
            action = "sell" if (today_up is False or is_last) else "hold"
            reason = "guard" if today_up is False else ("week end" if is_last else None)
        else:
            # a day without a daily call buys nothing, as in guard_trades
            action = "buy" if today_up is True else "out"
            if action == "buy":
                reason = "start" if not settled else ("re-enter" if trades else "first up call")
            else:
                reason = "guard" if trades else "call"
        closed = []
        for e, x, r in trades:
            if trade:
                got = trade(symbol, e, x, r, scale)
                ratio = math.exp(got[1]) if got is not None else None
                a = entry_of(symbol, e)
                closed.append([e, x, r, None if got is None else round(got[0], 4), None if got is None else round(got[1], 6),
                               a, None if a is None or ratio is None else a * ratio])
                continue
            got = money(symbol, [d for d in settled if e <= d <= x], scale) if money else None
            closed.append([e, x, r, None if got is None else round(got[0], 4), None if got is None else round(got[1], 6),
                           entry_price(symbol, e) if entry_price else None, exit_price(symbol, x) if exit_price else None])
        held_from = entry if entry is not None else (running if action == "buy" else None)
        price_of = entry_of or entry_price
        out[symbol] = {"action": action, "reason": reason, "entry": held_from, "scale": scale,
                       "entry_price": (price_of(symbol, held_from) if price_of and held_from else None),
                       "call": word, "sold_on": trades[-1][1] if trades and entry is None else None,
                       # None unless every sale's money is known: a partial sum would read as the whole
                       "realized": round(sum(c[3] for c in closed), 4) if closed and all(c[3] is not None for c in closed) else None,
                       "trades": closed}
    return {"running_day": running, "first_day": first_day, "last_day": is_last, "week_model": week_model, "day_model": day_model_next,
            "settled_days": settled, "symbols": out, "sell_at": sell}


def day_records(conn, market, days=CHART_DAYS, k=K_BINS):
    """
    The newest settled game days, newest first, in market terms - what the
    History page shows as digits, here as returns: per instrument the real
    return and its bin with the edges the day was cut with, and per model
    the predicted bin per instrument with the day's hits and P&L. This is
    the market's day-by-day record; the day files stay the game view.
    """
    conn.executescript(GAME_SCHEMA)
    # only dates that still have a stored game day count towards `days`: a
    # re-cut can remove a day's game day while its settled results stay
    dates = [r[0] for r in conn.execute(
        "SELECT DISTINCT r.for_date FROM results r JOIN instruments i ON i.id = r.instrument_id "
        "JOIN game_days g ON g.market = i.market AND g.date = r.for_date "
        "WHERE i.market = ? ORDER BY r.for_date DESC LIMIT ?", (market, int(days))).fetchall()]
    costs = costs_for(market)
    stake = stake_for(market)
    entry_of = entry_closes(conn, market) if costs.whole else (lambda *_: None)
    _paid, day_paid = dividend_reader(conn, market)
    out = []
    for day in dates:
        game_day = load_game_day(conn, market, day)
        if game_day is None:
            continue
        # game slots are dense over the ACTIVE instruments of the cut, by symbol;
        # instruments.position is the table's column and need not be dense
        slot_of = {symbol: pos for pos, symbol in enumerate(game_day["symbols"])}
        rows = conn.execute(
            "SELECT r.model, i.position, i.symbol, r.actual_bin, r.actual_return, r.hit_exact, r.hit_adjacent, r.hit_direction, r.pnl, p.bin, p.meta "
            "FROM results r JOIN instruments i ON i.id = r.instrument_id "
            "LEFT JOIN predictions p ON p.model = r.model AND p.instrument_id = r.instrument_id AND p.for_date = r.for_date "
            "WHERE i.market = ? AND r.for_date = ? ORDER BY r.model, i.position", (market, day)).fetchall()
        per_model = {}
        for r in rows:
            pos = slot_of.get(r["symbol"])
            if pos is None:
                continue        # a result for an instrument the day's cut does not hold (retired since): not part of this draw
            entry = per_model.setdefault(r["model"], {"name": r["model"], "bins": [None] * len(game_day["symbols"]),
                                                      "sizes": [None] * len(game_day["symbols"]),
                                                      "exact": 0, "adjacent": 0, "direction": 0, "positions": 0, "pnl": 0.0, "pnl_cash": 0.0, "trades": 0})
            entry["bins"][pos] = None if r["bin"] is None else int(r["bin"])
            entry["sizes"][pos] = size_of(r["meta"])     # a sized row's (RL Position Model) size per slot, None for every other row
            entry["exact"] += int(r["hit_exact"] or 0)
            entry["adjacent"] += int(r["hit_adjacent"] or 0)
            entry["direction"] += int(r["hit_direction"] or 0)
            entry["positions"] += 1
            entry["pnl"] += float(r["pnl"] or 0.0)
            # the position through position_of, like every book and the models table: a sized row is long when its
            # size is above zero and scales the stake by it (until 13 Oct 2026 this used the bin rule at full stake,
            # so the Day by day table showed the RL Position Model trading on days it sat out)
            long, scale = position_of(r["bin"], r["meta"], k)
            made = costs.position(r["actual_return"], scale * stake, 1, entry_of(r["symbol"], day, r["actual_return"]), day_paid(r["symbol"], day)) if long and r["actual_return"] is not None else None
            if made is not None:
                entry["trades"] += 1
                entry["pnl_cash"] += made
        for entry in per_model.values():
            if all(v is None for v in entry["sizes"]):
                del entry["sizes"]
        models = sorted(per_model.values(), key=lambda m: (-m["exact"], -m["direction"], m["name"]))
        # the same definition as daily_series (the chart): the mean over models of each model's own exact rate
        rates = [m["exact"] / m["positions"] for m in models if m["positions"]]
        out.append({
            "date": day,
            "instruments": [{"symbol": symbol, "return": float(game_day["returns"][pos]), "bin": int(game_day["bins"][pos]),
                             "edges": [float(e) for e in game_day["edges"][pos]]}
                            for pos, symbol in enumerate(game_day["symbols"])],
            "models": models,
            "best": models[0]["name"] if models else None,
            "exact_mean": (sum(rates) / len(rates)) if rates else None,
        })
    return out


def next_day_predictions(conn, market, path):
    """
    The newest day file's newPrediction (for the day after it) as prices:
    per instrument, per model the bin, its interval as prices, direction and
    the price the bin stands for, from the newest close and the newest edges.
    """
    folder = os.path.join(path, "data", "database", market)
    if not os.path.isdir(folder):
        return None
    dated = [(day_file_date(n), n) for n in os.listdir(folder)]
    dated = [(d, n) for d, n in dated if d]
    if not dated:
        return None
    newest_day, newest_name = max(dated)
    try:
        with open(os.path.join(folder, newest_name)) as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None
    rows = data.get("newPrediction") or []
    edges_day = latest_edges(conn, market)
    if not rows or edges_day is None:
        return None
    # by symbol: game slots are dense over the cut's active instruments, the
    # table's position need not be (a retired instrument keeps its column)
    members = {i["symbol"]: i for i in instruments(conn, market, active_only=False)}
    # made_at: when the ticket was made - the day file's "madeAt", else its
    # modification time (ticket_written; the export's generated_at is
    # rewritten by every run, also one that made no new ticket)
    made = ticket_written(os.path.join(folder, newest_name))
    made_at = made.isoformat(timespec="seconds") if made is not None else None
    out = {"made_on": newest_day, "made_at": made_at, "for": "the next month" if is_month_game(market) else ("the next week" if is_week_game(market) else "the next trading day"), "instruments": {}}
    for pos, symbol in enumerate(edges_day["symbols"]):
        member = members.get(symbol)
        if member is None:
            continue
        dates, values = closes(conn, base_instrument_id(conn, member))
        close_by_date = dict(zip(dates, values))
        # the prediction stood on the newest GAME day's close; an instrument
        # may hold a newer bar already (the others lagging), which is then
        # said, not silently used as the base
        last_date = edges_day["date"]
        last_close = close_by_date.get(last_date)
        if last_close is None:
            continue
        traded_since = [d for d in dates if d > last_date]
        edges = edges_day["edges"][pos]
        predictions = []
        for row in rows:
            tickets = row.get("predictions") or []
            if not tickets or not tickets[0] or pos >= len(tickets[0]) or row.get("name") in AGGREGATE_ROWS:
                continue
            b = int(tickets[0][pos])
            low, high = price_interval(last_close, b, edges)
            sizes = row.get("positions") if isinstance(row.get("positions"), list) else None
            size = None
            if sizes is not None and pos < len(sizes) and sizes[pos] is not None:
                try:
                    size = float(sizes[pos])
                except (TypeError, ValueError):
                    size = None
            predictions.append({"model": row["name"], "bin": b, "direction": direction_of(b, edges),
                                "price": round(predicted_price(last_close, b, edges), 6),
                                "low": None if low is None else round(low, 6), "high": None if high is None else round(high, 6),
                                "size": size})
        out["instruments"][symbol] = {"last_close": last_close, "last_date": last_date, "predictions": predictions,
                                      "traded_since": traded_since[-1] if traded_since else None}
    return out


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

def export_results_csv(conn, path, market):
    """data/markets/<market>/results-<year>.csv, rewritten from the store (the tracked text record)."""
    rows = conn.execute(
        "SELECT r.for_date, r.model, i.symbol, p.bin AS predicted_bin, r.actual_bin, r.actual_return, r.hit_exact, r.hit_adjacent, "
        "r.hit_direction, r.pnl, p.meta FROM results r JOIN instruments i ON i.id = r.instrument_id "
        "LEFT JOIN predictions p ON p.model = r.model AND p.instrument_id = r.instrument_id AND p.for_date = r.for_date "
        "WHERE i.market = ? ORDER BY r.for_date, r.model, i.position", (market,)).fetchall()
    costs = costs_for(market)
    stake = stake_for(market)
    entry_of = entry_closes(conn, market) if costs.whole else (lambda *_: None)
    _paid, day_paid = dividend_reader(conn, market)
    folder = os.path.join(path, "data", "markets", market)
    os.makedirs(folder, exist_ok=True)
    by_year = {}
    for r in rows:
        by_year.setdefault(r["for_date"][:4], []).append(r)
    files = []
    for year, group in sorted(by_year.items()):
        file = os.path.join(folder, f"results-{year}.csv")
        with open(file, "w", newline="") as handle:
            writer = csv.writer(handle, delimiter=";")
            writer.writerow(["date", "model", "symbol", "predicted_bin", "actual_bin", "return", "hit_exact", "hit_adjacent", "hit_direction", "pnl", "pnl_cash"])
            for r in group:
                # pnl_cash through position_of, as every book reads it: a sized row's size decides long and scales the stake
                # (the bin rule at full stake until 13 Oct 2026, which contradicted the sized "pnl" column next to it)
                long, scale = position_of(r["predicted_bin"], r["meta"])
                made = costs.position(r["actual_return"], scale * stake, 1, entry_of(r["symbol"], r["for_date"], r["actual_return"]), day_paid(r["symbol"], r["for_date"])) if long else None
                writer.writerow([r["for_date"], r["model"], r["symbol"], r["predicted_bin"], r["actual_bin"], f"{r['actual_return']:.8f}",
                                 r["hit_exact"], r["hit_adjacent"], r["hit_direction"], f"{r['pnl']:.8f}",
                                 f"{made or 0.0:.4f}"])
        files.append(file)
    return files


def export_page_json(conn, path, market, chart_days=CHART_DAYS, top_models=TOP_MODELS, fee=FEE, k=K_BINS, plan_rule_from=None):
    """data/markets/<market>.json: everything the market page draws. `plan_rule_from` moves the plan's break (PLAN_RULE_FROM) for a test."""
    models = model_summary(conn, market, k)
    book = ledger(conn, market, k)
    # what following the page's own plan made, picked day by day from the record before each day (before the
    # open book is dropped for the markets without one: followed_plan reads the rule's own book)
    followed = followed_plan(conn, market, book, path=path, k=k, rule_from=plan_rule_from)
    # the week game played with the daily guard - the user page's week positions (GUARD_RULE)
    guarded = guarded_week(conn, market, path, followed, k) if is_week_game(market) else None
    upcoming = next_day_predictions(conn, market, path)
    # the crypto ORDER BOOK (src/MarketOrders.py, 30 Oct 2026): the card's publication is stamped on its first export
    # (first seen only: the export whose old page did not show it yet; PUBLISH_RECORD_WINDOW when the old page is unreadable), then the books are built - an
    # Admin-only block until the user pages switch (markets.js ORDERS_SHOWN_FROM). Never allowed to break the page.
    orders = None
    if market in ORDER_MARKETS:
        try:
            try:
                from src.MarketOrders import orders_record, record_publication
            except ImportError:
                from MarketOrders import orders_record, record_publication
            if upcoming and upcoming.get("made_on"):
                # 31 Oct 2026 (review): whether the page being replaced already showed this ticket - only the first
                # showing is its publication (record_publication); None when the old page cannot be read
                shown_before = None
                try:
                    with open(os.path.join(path, "data", "markets", f"{market}.json")) as handle:
                        shown_before = ((json.load(handle).get("next") or {}).get("made_on") == upcoming["made_on"])
                except (OSError, ValueError, AttributeError):
                    shown_before = None       # no page yet (a fresh root) or unreadable: the 3-hour window decides
                record_publication(conn, market, upcoming["made_on"], upcoming.get("made_at"), shown_before=shown_before)
            orders = orders_record(conn, path, market, followed=followed)
        except Exception as exc:
            print(f"{market}: order book not exported - {type(exc).__name__}: {exc}")
            orders = None
    book.pop("_counts", None)
    if market not in OPEN_RULE_MARKETS:
        book.pop("open", None)
        book["short"].pop("open", None)
        book["market_positions"].pop("open", None)
    for m in models:
        # the plan's ranking figures of the row (book_edge over the window before the next pick, 2026-12-22):
        # markets.js pickPlan / pickWeek pick from these by the same rule as plan_pick
        edge = ((followed or {}).get("edges") or {}).get(m["name"]) or {}
        m["plan_days"] = edge.get("days")
        m["plan_positions"] = edge.get("positions")
        m["plan_edge"] = edge.get("mean")
        m["plan_edge_se"] = edge.get("se")
        m["plan_bound"] = edge.get("bound")
        st = book["hold"]["stats"].get(m["name"])
        m["hold_total"] = st["total"] if st else None
        m["hold_trades"] = st["trades"] if st else None
        m["hold_wins"] = st["wins"] if st else None
        m["hold_win_rate"] = st["win_rate"] if st else None
        m["hold_per_trade"] = st["per_trade"] if st else None
        ost = book["open"]["stats"].get(m["name"]) if "open" in book else None
        m["open_total"] = ost["total"] if ost else None
        m["open_trades"] = ost["trades"] if ost else None
        m["open_wins"] = ost["wins"] if ost else None
        m["open_win_rate"] = ost["win_rate"] if ost else None
        m["open_per_trade"] = ost["per_trade"] if ost else None
        sst = book["short"]["daily"]["stats"].get(m["name"])
        m["short_total"] = sst["total"] if sst else None
        m["short_trades"] = sst["trades"] if sst else None
        m["short_win_rate"] = sst["win_rate"] if sst else None
        m["short_per_trade"] = sst["per_trade"] if sst else None
        shs = book["short"]["hold"]["stats"].get(m["name"])
        m["short_hold_total"] = shs["total"] if shs else None
        sos = book["short"]["open"]["stats"].get(m["name"]) if "open" in book["short"] else None
        m["short_open_total"] = sos["total"] if sos else None
    drawn = [m["name"] for m in models[:top_models]]
    members = instruments(conn, market, active_only=False)
    instruments_out = []
    for member in members:
        dates, values = closes(conn, base_instrument_id(conn, member))
        window = dates[-chart_days:]
        series = chart_series(conn, market, member, window)
        instruments_out.append({
            "symbol": member["symbol"], "name": member["name"], "position": member["position"], "quote": member["quote"],
            "active": bool(member["active"]),
            # the Yahoo listing of a Euronext share: where api.js reads the live price (Euronext's own quote is encrypted)
            "quote_symbol": history_symbol(market, member["symbol"]),
            "last_close": values[-1] if values else None, "last_date": dates[-1] if dates else None,
            "closes": [[d, v] for d, v in zip(window, values[-chart_days:])],
            # aligned to "closes": the game day's edges and return, and every model's predicted bin
            "edges": series["edges"], "moves": series["moves"], "course": series["course"],
        })
    newest = latest_edges(conn, market)
    record = {
        "market": market, "generated_at": utc_now(), "k": k, "fee": fee, "chance": chance_levels(k),
        # the line a row's rates are read against (2026-12-22): per row in models[].chance_*, per day in daily[].chance_exact;
        # "chance" above stays the design's levels, which the stored days do not hold to
        "chance_line": {"kind": "column_frequency", "alpha": CHANCE_ALPHA, "z": CHANCE_Z, "min_days": MIN_RANK_DAYS,
                        "text": "each instrument's most frequent bin over the game days before the day: its hit rate on the row's own scored days"},
        "newest_game_day": newest["date"] if newest else None,
        "instruments": instruments_out, "models": models, "drawn_models": drawn, "best_model": drawn[0] if drawn else None,
        "trading": {"stake": stake_for(market), "fee_per_leg": None if costs_for(market).whole else FEE_PER_LEG,
                    "currency": members[0]["quote"] if members else "",
                    # how a position is sized and charged (Costs): the pages say it, and a fee_per_leg of None means the
                    # money cannot be read back into a move (whole shares, fixed fees) - the books export the moves
                    "costs": cost_terms(market),
                    "rule": "long when the predicted bin is in the upper half: the stake bought at the previous close, sold at the day's close, a fee on each leg; flat otherwise",
                    "hold_rule": "the same calls, but a position is kept while the calls stay up and sold at the close of the last up day: one fee pair per run, the stake compounds",
                    **({"open_rule": "the same calls, but the stake is bought at the session's open and sold at its close, a fee on each leg: the rule a reader of the page can follow"} if "open" in book else {}),
                    "short_rule": "with shorts on, a bin in the lower half is a short: sold at the previous close and bought back at the day's close (daily), kept while the call stays down (hold), sold at the open and bought back at the close (open to close); paper only - selling what one does not own needs a margin or derivatives account",
                    **book, "followed": followed, **({"guarded": guarded} if guarded is not None else {}),
                    **({"orders": orders} if orders is not None else {})},
        "next": upcoming,
        "daily": daily_series(conn, market)[-chart_days:],
        "days": day_records(conn, market, days=DAY_RECORDS, k=k),
    }
    os.makedirs(os.path.join(path, "data", "markets"), exist_ok=True)
    out = os.path.join(path, "data", "markets", f"{market}.json")
    with open(out, "w") as handle:
        json.dump(record, handle, indent=1)
    return out, record


def settle_and_export(path, market, db_path=None, log=print, fee=FEE, fetch=True):
    """
    Predictor.py's hook after a market game's day: settle what can be settled, export the page and the CSVs.
    For the crypto order markets with fetch on (30 Oct 2026; MarketsDaily.py --no-fetch passes False) the
    intraday bars are brought up to date first - the 1h bars and the 1m windows of the cards of the last
    days, the card being published included: a day order's deadline is the publication of this very run's
    card, after the morning's daily_refresh. Without them a position is pending, never guessed.
    """
    try:
        from src.MarketData import DEFAULT_DB, connect
    except ImportError:
        from MarketData import DEFAULT_DB, connect
    conn = connect(db_path or os.path.join(path, DEFAULT_DB))
    try:
        days, written = settle_market(conn, path, market, fee=fee, log=log)
        if fetch and market in ORDER_MARKETS:
            # 31 Oct 2026 (review): guarded as a whole - refresh_intraday never raises, but its import could, and
            # an intraday failure must never cost the page its settlement and export
            try:
                try:
                    from src.MarketOrders import refresh_intraday
                except ImportError:
                    from MarketOrders import refresh_intraday
                refresh_intraday(conn, path, log=log)
            except Exception as exc:
                log(f"{market}: intraday refresh skipped - {type(exc).__name__}: {exc}")
        files = export_results_csv(conn, path, market)
        out, record = export_page_json(conn, path, market, fee=fee)
        # the paper trader (src/MarketTrader.py, roadmap item 11, 18 Nov 2026): its decision for the day the card is
        # for is stored with every export - the market's own and its week game's, whose ticket is the trader's second
        # input and is made after the market's export. Never allowed to cost the page its settlement and export.
        try:
            try:
                from src.MarketTrader import trader_export
            except ImportError:
                from MarketTrader import trader_export
            trader_export(conn, path, market, log=log, fetch=fetch)
        except Exception as exc:
            log(f"{market}: paper trader not exported - {type(exc).__name__}: {exc}")
        log(f"{market}: {written} result(s) settled over {days} day(s); {len(record['models'])} model(s) summarised; "
            f"page json {out}, {len(files)} results file(s)")
        return {"days": days, "results": written, "models": len(record["models"]), "json": out, "csv": files}
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Self-check (no network)
# ---------------------------------------------------------------------------

def _guard_check():
    """guard_trades and call_word on hand-made calls: python3 -c 'from src.MarketSettle import _guard_check; _guard_check()'."""
    days = ["d1", "d2", "d3", "d4", "d5"]
    v = lambda calls: (lambda d: calls[days.index(d)])
    assert guard_trades(days, v([True, True, True, True, True])) == ([], "d1"), "all up: one position from the start, still held"
    assert guard_trades(days, v([None, None, None, None, None])) == ([], None), "no daily calls: nothing bought"
    assert guard_trades(days, v([True, None, None, False, None])) == ([("d1", "d4", "guard")], None), "a day without a call keeps a held position"
    assert guard_trades(days, v([None, False, None, True, True])) == ([], "d4"), "a day without a call buys nothing"
    assert guard_trades(days, v([True, False, True, True, False])) == ([("d1", "d2", "guard"), ("d3", "d5", "guard")], None), "sold at the close of a down day, bought again on the next up call"
    assert guard_trades(days, v([False, False, True, None, True])) == ([], "d3"), "a down first day buys nothing; the first up call enters"
    assert guard_trades(days, v([True, True, False, False, False])) == ([("d1", "d3", "guard")], None), "out after the guard, no re-entry without an up call"
    assert guard_trades([], v([])) == ([], None)
    assert call_word(7, None) == "up" and call_word(4, None) == "flat" and call_word(2, None) == "down" and call_word(None, None) is None
    assert call_word(3, 1.5) == "up" and call_word(8, 0.0) == "flat"
    assert next_session("crypto", "2026-10-17") == "2026-10-18" and next_session("shares", "2026-10-16") == "2026-10-19"
    assert next_session("sharesweek", "2026-04-02") == "2026-04-07" and next_session("shares", "2026-11-25") == "2026-11-26", "Easter is skipped, Thanksgiving no longer"
    print("guard rule: bought on an up daily call, held until a flat or down one (sold at that day's close), bought again on the next up call")
    # 2026-12-22 (GUARD_ENTRY_SELL_FROM): with a daily call that is always right, the entry-sell rule holds no day with a
    # negative return; the old rule held every day it sold on, which such a call had named down
    import random
    rng = random.Random(5)
    held_down_old = positions = 0
    for _ in range(400):
        rets = {d: rng.gauss(0.0, 1.0) for d in days}
        trades, open_entry = guard_trades(days, lambda d: rets[d] > 0)
        for e, x, reason in trades + ([(open_entry, days[-1], "week end")] if open_entry else []):
            positions += 1
            new_held = guard_held(days, e, x, reason, "entry")
            assert new_held and all(rets[d] > 0 for d in new_held), ("entry-sell rule: a held day with a negative return", e, x, reason, rets)
            assert guard_held(days, e, x, reason) == [d for d in days if e <= d <= x]
            held_down_old += sum(1 for d in guard_held(days, e, x, reason, "close") if rets[d] <= 0)
    assert positions > 300 and held_down_old > 100, (positions, held_down_old)
    assert guard_held(days, "d1", "d3", "guard", "entry") == ["d1", "d2"] and guard_held(days, "d1", "d3", "guard", "close") == ["d1", "d2", "d3"]
    assert guard_held(days, "d2", "d5", "week end", "entry") == ["d2", "d3", "d4", "d5"], "a position held to the week's end holds its last day under both rules"
    print(f"guard sale at the entry of the flat or down day: no held day called down over {positions} positions (the old rule held {held_down_old})")


def _self_check():
    import tempfile
    import numpy as np
    try:
        from src.MarketData import connect, install_universe, upsert_bars, base_instrument_id, is_week_game
        from src.MarketGame import build_game, store_game_days
    except ImportError:
        from MarketData import connect, install_universe, upsert_bars, base_instrument_id, is_week_game
        from MarketGame import build_game, store_game_days

    assert day_file_date("2026-9-9.json") == "2026-09-09" and day_file_date("2026-12-31.json") == "2026-12-31"
    assert day_file_date("notes.json") is None and day_file_date("2026-13-1.json") is None
    levels = chance_levels(10)
    assert abs(levels["exact"] - 0.1) < 1e-12 and abs(levels["adjacent"] - 0.28) < 1e-12
    print("day files parse, chance levels 10% / 28% / 50%")

    rng = np.random.default_rng(21)
    conn = connect(":memory:")
    install_universe(conn)
    crypto = instruments(conn, "crypto")
    days = [(date(2024, 1, 1) + timedelta(days=i)).isoformat() for i in range(400)]
    for member in crypto:
        walk = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.03, size=len(days))))
        upsert_bars(conn, member["id"], [{"date": d, "open": c, "high": c, "low": c, "close": c, "volume": 1.0} for d, c in zip(days, walk)], fetched_at="t")
    game_days, symbols = build_game(conn, "crypto", k=10, min_history=250)
    store_game_days(conn, "crypto", game_days, symbols)
    assert len(game_days) == 149

    with tempfile.TemporaryDirectory() as root:
        folder = os.path.join(root, "data", "database", "crypto")
        os.makedirs(folder)
        # day files: the predictions for day t were "made" on t-1; make the
        # first model right on slot 0 always, the second always long and wrong
        for i, day in enumerate(game_days[-30:]):
            d = date.fromisoformat(day["date"])
            actual = day["bins"]
            perfect = list(actual)
            long_wrong = [9 if a < 5 else 0 for a in actual]
            data = {"realResult": actual,
                    "currentPrediction": [{"name": "Perfect Model", "predictions": [perfect]},
                                          {"name": "Contrarian Model", "predictions": [long_wrong]},
                                          # sized rows (the RL Position Model's shape): the size decides the position, not the bin
                                          {"name": "Sized Model", "predictions": [perfect], "positions": [2.0] * len(actual)},
                                          {"name": "Flat Model", "predictions": [perfect], "positions": [0.0] * len(actual)}],
                    "newPrediction": [{"name": "Perfect Model", "predictions": [[5, 6, 7, 8, 9]]},
                                      {"name": "Contrarian Model", "predictions": [[0, 0, 0, 0, 0]]},
                                      {"name": "Sized Model", "predictions": [[5, 6, 7, 8, 9]], "positions": [1.5, 0.0, 1.0, 2.0, 0.5]}]}
            with open(os.path.join(folder, f"{d.year}-{d.month}-{d.day}.json"), "w") as handle:
                json.dump(data, handle)
        # a day file without a stored game day is skipped
        with open(os.path.join(folder, "2019-1-1.json"), "w") as handle:
            json.dump({"realResult": [1, 2, 3, 4, 5], "currentPrediction": [{"name": "Perfect Model", "predictions": [[1, 2, 3, 4, 5]]}]}, handle)

        settled_days, written = settle_market(conn, root, "crypto", log=lambda *_: None)
        assert settled_days == 30 and written == 30 * 4 * 5, (settled_days, written)
        assert settle_market(conn, root, "crypto", log=lambda *_: None) == (30, 600), "settling again rewrites the same rows"
        assert conn.execute("SELECT COUNT(*) FROM results").fetchone()[0] == 600
        summary = {m["name"]: m for m in model_summary(conn, "crypto")}
        perfect, contrarian = summary["Perfect Model"], summary["Contrarian Model"]
        assert perfect["exact_rate"] == 1.0 and perfect["adjacent_rate"] == 1.0 and perfect["days"] == 30 and perfect["positions"] == 150
        assert contrarian["exact_rate"] == 0.0 and contrarian["adjacent_rate"] == 0.0
        # the contrarian goes long exactly when the actual bin is in the lower half: its P&L is those days' returns minus the fee
        expected = sum(day["returns"][p] - FEE for day in game_days[-30:] for p in range(5) if day["bins"][p] < 5)
        assert abs(contrarian["pnl_total"] - expected) < 1e-9, (contrarian["pnl_total"], expected)
        assert contrarian["trades"] == sum(1 for day in game_days[-30:] for p in range(5) if day["bins"][p] < 5)
        assert perfect["direction_rate"] > 0.5, perfect["direction_rate"]
        # the money: a fixed stake per long position, a fee on each leg; the perfect model is long exactly on the days the bin was in the upper half
        longs = [day["returns"][p] for day in game_days[-30:] for p in range(5) if day["bins"][p] >= 5]
        assert perfect["trades"] == len(longs) and abs(perfect["pnl_cash_total"] - sum(cash_pnl(r) for r in longs)) < 1e-9
        assert perfect["wins"] == sum(1 for r in longs if cash_pnl(r) > 0) and abs(perfect["win_rate"] - perfect["wins"] / perfect["trades"]) < 1e-12
        assert abs(cash_pnl(0.0) + 2 * STAKE * FEE_PER_LEG) < 1e-9 and cash_pnl(0.01) > 0 > cash_pnl(-0.01), "a flat day costs the two fees"
        book = ledger(conn, "crypto")
        assert len(book["dates"]) == 30 and abs(book["models"]["Perfect Model"][-1][2] - perfect["pnl_cash_total"]) < 1e-3
        assert abs(book["benchmark"][-1][2] - sum(cash_pnl(day["returns"][p]) for day in game_days[-30:] for p in range(5))) < 1e-3, "the benchmark buys everything every day"
        assert abs(sum(x[1] for x in book["models"]["Contrarian Model"]) - contrarian["pnl_cash_total"]) < 1e-3
        # the hold rule: one instrument by hand - up, up, down, up: two positions, the first compounding two days with one fee pair
        held, trades, wins = hold_book(["a", "b", "c", "d"], [True, True, False, True], [0.01, 0.02, -0.03, 0.005])
        first = STAKE * math.exp(0.03) * (1 - FEE_PER_LEG) - STAKE * (1 + FEE_PER_LEG)
        second = STAKE * math.exp(0.005) * (1 - FEE_PER_LEG) - STAKE * (1 + FEE_PER_LEG)
        assert trades == 2 and wins == 2 and abs(sum(held) - first - second) < 1e-9 and held[2] == 0.0, (held, trades, wins)
        assert abs(held[0] + held[1] - first) < 1e-9 and held[0] < held[1], "the sell fee lands on the last up day"
        assert hold_book(["a"], [True], [None]) == ([0.0], 0, 0) and hold_book(["a", "b"], [False, False], [0.01, 0.01])[1] == 0
        # the open-to-close rule: 100 bought at 100.0, sold at 102.0, a fee on each leg
        assert abs(open_close_pnl(100.0, 102.0) - (102.0 * 0.999 - 100.1)) < 1e-9
        # in this fixture every bar opens at its close, so an open-to-close position costs the two fees and nothing else:
        # the market line (five instruments a day) is exactly five times cash_pnl(0)
        book = ledger(conn, "crypto")
        assert book["open"]["benchmark"] and all(abs(p[1] - 5 * cash_pnl(0.0)) < 1e-9 for p in book["open"]["benchmark"]), book["open"]["benchmark"][:3]
        assert all(st["wins"] == 0 for st in book["open"]["stats"].values())
        # ...and in the book: the perfect model's hold total is the sum over its runs of up days, per instrument
        expected_hold = 0.0
        for p in range(5):
            run = []
            for day in game_days[-30:] + [None]:
                if day is not None and day["bins"][p] >= 5:
                    run.append(day["returns"][p])
                elif run:
                    expected_hold += STAKE * math.exp(sum(run)) * (1 - FEE_PER_LEG) - STAKE * (1 + FEE_PER_LEG)
                    run = []
        assert abs(book["hold"]["stats"]["Perfect Model"]["total"] - expected_hold) < 1e-3, (book["hold"]["stats"]["Perfect Model"], expected_hold)
        assert abs(book["hold"]["models"]["Perfect Model"][-1][2] - expected_hold) < 1e-3
        # the hold benchmark buys everything on the first settled day and sells on the last: one fee pair per instrument
        whole = sum(STAKE * math.exp(sum(day["returns"][p] for day in game_days[-30:])) * (1 - FEE_PER_LEG) - STAKE * (1 + FEE_PER_LEG) for p in range(5))
        assert abs(book["hold"]["benchmark"][-1][2] - whole) < 1e-3, (book["hold"]["benchmark"][-1], whole)
        print(f"money: {STAKE:.0f} per position, {FEE_PER_LEG:.1%} a leg - the perfect model's book {perfect['pnl_cash_total']:+.2f} daily, "
              f"{book['hold']['stats']['Perfect Model']['total']:+.2f} holding; the market's {book['benchmark'][-1][2]:+.2f} daily, "
              f"{book['hold']['benchmark'][-1][2]:+.2f} buy-and-hold; win rate {perfect['win_rate']:.0%}")
        # a direction hit needs the representative return and the real return to share a sign
        one = conn.execute("SELECT r.hit_direction, r.actual_return, p.meta FROM results r JOIN predictions p "
                           "ON p.model = r.model AND p.instrument_id = r.instrument_id AND p.for_date = r.for_date "
                           "WHERE r.model = 'Perfect Model' LIMIT 20").fetchall()
        for r in one:
            rep = json.loads(r["meta"])["representative_return"]
            assert r["hit_direction"] == int((rep > 0) == (r["actual_return"] > 0) and rep != 0 and r["actual_return"] != 0) or \
                   r["hit_direction"] == int((rep < 0) == (r["actual_return"] < 0) and rep != 0 and r["actual_return"] != 0)
        print(f"settlement: 30 days x 4 models x 5 instruments; a perfect model reads 100%/100%, "
              f"the long-and-wrong model {contrarian['direction_rate']:.0%} direction and its P&L is the real returns minus the fee")

        series = daily_series(conn, "crypto")
        # three rows are right everywhere (Perfect, Sized, Flat - the sized rows share Perfect's bins), one is always wrong
        assert len(series) == 30 and series[-1]["best_model"] in ("Perfect Model", "Sized Model", "Flat Model") and series[-1]["best_exact"] == 1.0 \
            and abs(series[-1]["exact_mean"] - 0.75) < 1e-12, series[-1]
        files = export_results_csv(conn, root, "crypto")
        years = sorted({day["date"][:4] for day in game_days[-30:]})
        assert [os.path.basename(f) for f in files] == [f"results-{y}.csv" for y in years], files
        total_lines = 0
        for f in files:
            with open(f) as handle:
                lines = handle.read().strip().splitlines()
            assert lines[0].startswith("date;model;symbol;predicted_bin")
            total_lines += len(lines) - 1
        assert total_lines == 600, total_lines
        records = day_records(conn, "crypto", days=10)
        assert len(records) == 10 and records[0]["date"] == game_days[-1]["date"] and records[0]["date"] > records[-1]["date"], "newest first"
        first = records[0]
        assert [i["symbol"] for i in first["instruments"]] == symbols and first["instruments"][0]["bin"] == game_days[-1]["bins"][0]
        assert abs(first["instruments"][0]["return"] - game_days[-1]["returns"][0]) < 1e-12 and len(first["instruments"][0]["edges"]) == 9
        assert first["best"] in ("Perfect Model", "Sized Model", "Flat Model") and first["models"][0]["exact"] == 5 and first["models"][0]["bins"] == game_days[-1]["bins"]
        contrarian_day = [m for m in first["models"] if m["name"] == "Contrarian Model"][0]
        assert contrarian_day["exact"] == 0 and abs(first["exact_mean"] - 0.75) < 1e-12, first["exact_mean"]
        # the followed plan: the first 20 tickets back-built (their day files written after the day they predict had
        # closed), the last ten made in time (each file written the morning after its own day closed)
        names = sorted(n for n in os.listdir(folder) if day_file_date(n) and day_file_date(n) >= game_days[-30]["date"])
        names.sort(key=day_file_date)
        late = close_instant("crypto", game_days[-1]["date"]) + timedelta(days=3)
        for j, name in enumerate(names):
            stamp = late if j < 20 else close_instant("crypto", day_file_date(name)) + timedelta(hours=8)
            os.utime(os.path.join(folder, name), (stamp.timestamp(), stamp.timestamp()))
        out, record = export_page_json(conn, root, "crypto", chart_days=40)
        assert "_counts" not in record["trading"], "the internal position counts stay out of the page record"
        fol = record["trading"]["followed"]
        perfect_rows_names = {"Perfect Model", "Sized Model", "Flat Model"}
        pts = fol["points"]
        tdates = record["trading"]["dates"]
        assert [p[0] for p in pts] == tdates and fol["rule"] == "daily" and fol["min_trades"] == PLAN_MIN_TRADES
        # day one: no settled record yet, so the page had no plan to follow; day two falls back to the best exact rate
        assert pts[0][1] is None and pts[0][2] is None and pts[0][3] == 0 and pts[0][4] == 0.0, pts[0]
        assert pts[1][2] == "exact" and pts[1][1] in perfect_rows_names, pts[1]
        # no lookahead: every pick is the best book over the days BEFORE it among rows with PLAN_MIN_TRADES positions
        book_series = {m: {p_[0]: p_[1] for p_ in v} for m, v in record["trading"]["models"].items()}
        trades_before = {m: 0 for m in book_series}
        for i, pt in enumerate(pts):
            before = {m: sum(v for d_, v in book_series[m].items() if d_ < pt[0] and v is not None) for m in book_series}
            eligible = [m for m in book_series if trades_before[m] >= PLAN_MIN_TRADES]
            if eligible:
                best_total = max(before[m] for m in eligible)
                assert pt[2] == "book" and abs(before[pt[1]] - best_total) < 1e-6, (i, pt, before)
            assert abs(pt[4] - (book_series.get(pt[1], {}).get(pt[0]) or 0.0)) < 1e-4, "the follower makes the picked row's money that day"
            day_rec = [m for m in day_records(conn, "crypto", days=60) if m["date"] == pt[0]]
            for m in book_series:
                rec_m = [x for x in day_rec[0]["models"] if x["name"] == m] if day_rec else []
                trades_before[m] += rec_m[0]["trades"] if rec_m else 0
        assert pts[-1][1] == "Perfect Model" and pts[-1][2] == "book", "the perfect model's book leads once it has its positions"
        assert abs(fol["total"] - sum(p_[4] for p_ in pts)) < 1e-3 and abs(fol["market_total"] - record["trading"]["benchmark"][-1][2]) < 1e-2
        # live: the 21st day on (its ticket is the 20th file, written in time); the twenty before are back-built
        assert [p_[6] for p_ in pts] == [False] * 21 + [True] * 9, [p_[6] for p_ in pts]
        assert fol["first_live"] == tdates[21] and fol["live_days"] == 9
        assert abs(fol["live_total"] - sum(p_[4] for p_ in pts[21:])) < 1e-3 and abs(fol["live_market"] - sum(p_[7] for p_ in pts[21:])) < 1e-3
        assert close_instant("shares", "2026-10-09") == datetime(2026, 10, 9, 15, 30, tzinfo=timezone.utc) and close_instant("shares", "2026-12-24") == datetime(2026, 12, 24, 13, 0, tzinfo=timezone.utc)
        assert close_instant("cryptoweek", "2026-10-11") == datetime(2026, 10, 12, 0, 0, tzinfo=timezone.utc)
        # the plan's entry: the Euronext open for shares (09:00 Brussels), the week's first open for a share week (Monday after the
        # previous Friday), the end of the week's first day for a crypto week, the close for a crypto day
        assert entry_instant("shares", "2026-10-09") == datetime(2026, 10, 9, 7, 0, tzinfo=timezone.utc) and entry_instant("shares", "2026-11-09") == datetime(2026, 11, 9, 8, 0, tzinfo=timezone.utc)
        assert entry_instant("sharesweek", "2026-10-09", "2026-10-02") == datetime(2026, 10, 5, 7, 0, tzinfo=timezone.utc)
        # the week's first session, not its first weekday (2026-12-28): New Year's Day, Good Friday and Easter Monday are closed
        assert entry_instant("sharesweek", "2027-01-08", "2026-12-31") == datetime(2027, 1, 4, 8, 0, tzinfo=timezone.utc)
        assert entry_instant("sharesweek", "2027-04-02", "2027-03-25") == datetime(2027, 3, 30, 7, 0, tzinfo=timezone.utc)
        assert entry_instant("cryptoweek", "2026-10-11", "2026-10-04") == datetime(2026, 10, 6, 0, 0, tzinfo=timezone.utc)
        assert entry_instant("crypto", "2026-10-11") == close_instant("crypto", "2026-10-11")
        # "madeAt" in the file wins over its modification time; a file without it falls back to the time
        late_name = names[25]
        late_path = os.path.join(folder, late_name)
        with open(late_path) as handle:
            late_data = json.load(handle)
        late_data["madeAt"] = (close_instant("crypto", day_file_date(names[26])) + timedelta(hours=2)).isoformat(timespec="seconds")
        keep = os.stat(late_path)
        with open(late_path, "w") as handle:
            json.dump(late_data, handle)
        os.utime(late_path, ns=(keep.st_atime_ns, keep.st_mtime_ns))
        assert ticket_written(late_path) == datetime.fromisoformat(late_data["madeAt"])
        relived = followed_plan(conn, "crypto", ledger(conn, "crypto"), path=root)
        for _p in relived["points"]:   # the per-symbol money of a point adds up to its day, one entry per position
            assert len(_p) == 12 and isinstance(_p[8], dict) and set(_p[9]) == set(_p[8]) and abs(sum(_p[8].values()) - _p[4]) < 1e-3, ("per-symbol money", _p)
            assert len(_p[8]) == _p[3], ("one entry per position", _p)
            # the market's positions that day and the followed positions' exposure (2026-12-22): five coins, and the sizes added up
            assert _p[10] == 5 and (_p[11] == _p[3] if _p[1] != "Sized Model" else _p[11] == 2 * _p[3]), ("market positions and exposure", _p)
        flags = [p_[6] for p_ in relived["points"]]
        assert flags[26] is False and flags[21:26] == [True] * 5 and flags[27:] == [True] * 3, flags
        assert relived["first_live"] == tdates[21] and relived["live_days"] == 8, "a late ticket after the live start is left out of the live total"
        print("followed plan: picked from the record before each day (book from", PLAN_MIN_TRADES, "positions, else the exact rate),",
              "the picked row's money that day, live only when the ticket was written before the day closed")
        assert len(record["days"]) == 30 and record["days"][0]["date"] == game_days[-1]["date"]
        assert os.path.exists(out) and record["market"] == "crypto" and record["k"] == 10
        assert [i["symbol"] for i in record["instruments"]] == symbols and len(record["instruments"][0]["closes"]) == 40
        perfect_rows = {"Perfect Model", "Sized Model", "Flat Model"}
        assert len(record["drawn_models"]) == TOP_MODELS and set(record["drawn_models"]) <= perfect_rows and record["best_model"] == record["drawn_models"][0], record["drawn_models"]
        btc = record["instruments"][0]
        last_day = game_days[-1]
        assert len(btc["edges"]) == 40 and len(btc["moves"]) == 40 and set(btc["course"]) == perfect_rows | {"Contrarian Model"}
        assert sum(1 for b in btc["course"]["Perfect Model"] if b is not None) == 30, "every settled day carries the model's bin"
        assert btc["closes"][-1][0] == last_day["date"] and btc["course"]["Perfect Model"][-1] == last_day["bins"][0]
        assert all(abs(a - b) < 1e-6 for a, b in zip(btc["edges"][-1], last_day["edges"][0])) and abs(btc["moves"][-1] - last_day["returns"][0]) < 1e-8
        assert btc["course"]["Perfect Model"][0] is None and btc["edges"][0] is not None and btc["moves"][0] is not None, \
            "a game day without a ticket carries the edges and the move but no bin"
        # the page's base for a bin is close x exp(-move), the previous GAME day's close: the one the settlement's return spans
        btc_dates, btc_closes = closes(conn, crypto[0]["id"])
        base = btc["closes"][-1][1] * math.exp(-btc["moves"][-1])
        assert abs(base - btc_closes[btc_dates.index(last_day["date"]) - 1]) < 1e-6
        # ... also when another instrument lacked the day before: the base is the day before THAT, as the return spans it
        gap_day = game_days[-3]["date"]
        conn.execute("DELETE FROM bars WHERE instrument_id = ? AND date = ?", (crypto[4]["id"], gap_day))
        conn.commit()
        game_days2, symbols2 = build_game(conn, "crypto", k=10, min_history=250)
        store_game_days(conn, "crypto", game_days2, symbols2)
        after_gap = [d for d in game_days2 if d["date"] > gap_day][0]
        # re-settle so the predictions carry the re-cut bins for the day after the gap
        with open(os.path.join(folder, f"{date.fromisoformat(after_gap['date']).year}-{date.fromisoformat(after_gap['date']).month}-{date.fromisoformat(after_gap['date']).day}.json"), "w") as handle:
            json.dump({"realResult": after_gap["bins"], "currentPrediction": [{"name": "Perfect Model", "predictions": [after_gap["bins"]]}],
                       "newPrediction": [{"name": "Perfect Model", "predictions": [[5, 6, 7, 8, 9]]}]}, handle)
        settle_market(conn, root, "crypto", log=lambda *_: None)
        _, record2 = export_page_json(conn, root, "crypto", chart_days=40)
        # 31 Oct 2026 (review): the order book never breaks the page - a failing orders_record drops only
        # trading["orders"], every other key of the export is the same
        try:
            import src.MarketOrders as _orders_module
        except ImportError:
            import MarketOrders as _orders_module
        assert "orders" in record2["trading"] and record2["trading"]["orders"]["market"] == "crypto"
        _real = _orders_module.orders_record
        def _broken(*_a, **_k):
            raise RuntimeError("simulated order book failure")
        _orders_module.orders_record = _broken
        try:
            import contextlib, io
            with contextlib.redirect_stdout(io.StringIO()):
                _, record_broken = export_page_json(conn, root, "crypto", chart_days=40)
        finally:
            _orders_module.orders_record = _real
        assert "orders" not in record_broken["trading"]
        assert {k: v for k, v in record2["trading"].items() if k != "orders"} == record_broken["trading"]
        assert {k: v for k, v in record2.items() if k not in ("trading", "generated_at")} == {
            k: v for k, v in record_broken.items() if k not in ("trading", "generated_at")}
        btc2 = record2["instruments"][0]
        chart_dates = [p[0] for p in btc2["closes"]]
        i_gap, i_after = chart_dates.index(gap_day), chart_dates.index(after_gap["date"])
        assert btc2["edges"][i_gap] is None and btc2["moves"][i_gap] is None and btc2["course"]["Perfect Model"][i_gap] is None, "the gap day is no game day"
        idx = btc_dates.index(after_gap["date"])
        base_after = btc2["closes"][i_after][1] * math.exp(-btc2["moves"][i_after])
        assert abs(base_after - btc_closes[idx - 2]) < 1e-6, "the base must be the previous game day's close, two bars back across the gap"
        assert abs(base_after - btc_closes[idx - 1]) > 1e-9
        assert btc2["course"]["Perfect Model"][i_after] == after_gap["bins"][0] and all(abs(a - b) < 1e-6 for a, b in zip(btc2["edges"][i_after], after_gap["edges"][0]))
        # the next-day price stands on the newest game day's close; a newer bar is reported, not used
        upsert_bars(conn, crypto[0]["id"], [{"date": "2025-12-31", "open": 1, "high": 1, "low": 1, "close": 999.0, "volume": 1}], fetched_at="t")
        nxt2 = next_day_predictions(conn, "crypto", root)
        assert nxt2["instruments"]["BTC"]["last_close"] == btc_closes[-1] and nxt2["instruments"]["BTC"]["traded_since"] == "2025-12-31"
        conn.execute("DELETE FROM bars WHERE instrument_id = ? AND date = '2025-12-31'", (crypto[0]["id"],))
        conn.commit()
        nxt = record["next"]
        assert nxt["made_on"] == last_day["date"] and set(nxt["instruments"]) == set(symbols)
        assert nxt["made_at"] and nxt["made_at"].endswith("+00:00"), nxt["made_at"]
        # crypto's page does not carry the open-to-close book (its UTC day opens at the previous close); the models carry no open fields
        assert "open" not in record["trading"] and "open_rule" not in record["trading"]
        assert all(m["open_total"] is None for m in record["models"])
        print("open to close: a position bought at the open and sold at the close; computed for every market, exported for", OPEN_RULE_MARKETS)
        # sized rows: Sized Model is long everywhere at twice the stake, so its daily book is twice the market line, its hold
        # book twice buy-and-hold and its open book twice the open benchmark; Flat Model never takes a position
        by_name = {m["name"]: m for m in record["models"]}
        sized, flat = by_name["Sized Model"], by_name["Flat Model"]
        trading = record["trading"]
        assert sized["trades"] == 30 * 5 and flat["trades"] == 0 and flat["pnl_cash_total"] == 0.0, (sized["trades"], flat["trades"])
        # the series are rounded to 4 decimals per day, so the running totals agree to a hundredth over 30 days
        assert abs(sized["pnl_cash_total"] - 2 * trading["benchmark"][-1][2]) < 1e-2, (sized["pnl_cash_total"], trading["benchmark"][-1])
        assert abs(sized["hold_total"] - 2 * trading["hold"]["benchmark"][-1][2]) < 1e-2, (sized["hold_total"], trading["hold"]["benchmark"][-1])
        full_book = ledger(conn, "crypto")
        assert abs(full_book["open"]["stats"]["Sized Model"]["total"] - 2 * full_book["open"]["benchmark"][-1][2]) < 1e-2
        assert sized["exact_rate"] == 1.0 and sized["pnl_total"] != by_name["Perfect Model"]["pnl_total"], "the bins score hits; the size decides the position"
        assert position_of(7, None) == (True, 1.0) and position_of(2, None) == (False, 1.0) and position_of(2, json.dumps({"size": 1.5})) == (True, 1.5) \
            and position_of(8, json.dumps({"size": 0})) == (False, 0.0) and position_of(8, "garbage") == (True, 1.0)
        sized_next = [p for p in record["next"]["instruments"]["BTC"]["predictions"] if p["model"] == "Sized Model"][0]
        plain_next = [p for p in record["next"]["instruments"]["BTC"]["predictions"] if p["model"] == "Perfect Model"][0]
        assert sized_next["size"] == 1.5 and plain_next["size"] is None
        # the Day by day records and the results CSV read the same position: Sized Model trades every slot at twice the
        # stake, Flat Model (size 0, upper-half bins on the up days) never trades, and the sizes ride along for the page
        for rec in record["days"]:
            day_sized = [m for m in rec["models"] if m["name"] == "Sized Model"][0]
            day_flat = [m for m in rec["models"] if m["name"] == "Flat Model"][0]
            day_market = sum(cash_pnl(i["return"]) for i in rec["instruments"])
            assert day_sized["trades"] == len(rec["instruments"]) and abs(day_sized["pnl_cash"] - 2 * day_market) < 1e-9, (rec["date"], day_sized)
            assert day_flat["trades"] == 0 and day_flat["pnl_cash"] == 0.0 and day_flat["sizes"] == [0.0] * len(rec["instruments"]), day_flat
            assert day_sized["sizes"] == [2.0] * len(rec["instruments"]) and "sizes" not in [m for m in rec["models"] if m["name"] == "Perfect Model"][0]
        csv_rows = list(csv.reader(open(export_results_csv(conn, root, "crypto")[-1]), delimiter=";"))[1:]
        csv_flat = [float(r[10]) for r in csv_rows if r[1] == "Flat Model"]
        csv_sized = {(r[0], r[2]): float(r[10]) for r in csv_rows if r[1] == "Sized Model"}
        assert csv_flat and all(v == 0.0 for v in csv_flat), "a size-0 row books nothing in the CSV"
        assert all(abs(v - 2 * cash_pnl(float(r[5]))) < 1e-3 for r in csv_rows if r[1] == "Sized Model" for v in [csv_sized[(r[0], r[2])]])
        print("sized rows: the size decides long and scale in every book, the models table, the day records and the results CSV; the next-day call carries it")
        # shorts: 100 sold at the previous close and bought back 2% lower, a fee on each leg
        assert abs(short_pnl(-0.02) - (99.9 - 100.0 * math.exp(-0.02) * 1.001)) < 1e-9 and abs(short_pnl(0.0) - (-0.2)) < 1e-9
        assert abs(short_open_close_pnl(100.0, 98.0) - short_pnl(math.log(0.98))) < 1e-12
        assert signed_position(7, None) == (1, 1.0) and signed_position(2, None) == (-1, 1.0) and signed_position(None, None) == (0, 1.0)
        assert signed_position(2, json.dumps({"size": 1.5})) == (1, 1.5) and signed_position(8, json.dumps({"size": 0})) == (0, 0.0), "a sized row never shorts"
        # the perfect model shorts the down days and gains; the contrarian model is wrong both ways and loses more; a sized row's books do not change
        perfect, contrarian = by_name["Perfect Model"], by_name["Contrarian Model"]
        assert perfect["short_total"] > perfect["pnl_cash_total"] and perfect["short_trades"] == 150, (perfect["short_total"], perfect["pnl_cash_total"])
        assert contrarian["short_total"] < contrarian["pnl_cash_total"], (contrarian["short_total"], contrarian["pnl_cash_total"])
        assert abs(sized["short_total"] - sized["pnl_cash_total"]) < 1e-3 and abs(sized["short_hold_total"] - sized["hold_total"]) < 1e-3 and flat["short_trades"] == 0, (sized["short_total"], sized["pnl_cash_total"])
        assert "short" in trading and set(trading["short"]) == {"daily", "hold"} and trading["short"]["daily"]["models"]["Perfect Model"][-1][2] == round(perfect["short_total"], 4)
        assert all(m["short_open_total"] is None for m in record["models"])
        # the hold rule with shorts, by hand: long two days, flip to short for one, flat, long again
        held, trades, wins = hold_book_ls(["a", "b", "c", "d", "e"], [1, 1, -1, 0, 1], [0.01, 0.02, -0.03, 0.01, 0.005])
        assert trades == 3, trades
        first = -100 * 0.001 + 100 * (math.exp(0.01) - 1) + 100 * math.exp(0.01) * (math.exp(0.02) - 1) - 100 * math.exp(0.03) * 0.001
        assert abs(held[0] + held[1] - first) < 1e-9, (held, first)
        assert abs(held[2] - (-0.1 - 100 * (math.exp(-0.03) - 1) - 100 * math.exp(-0.03) * 0.001)) < 1e-9 and held[3] == 0.0, held
        assert hold_book_ls(["a", "b"], [0, 0], [0.01, 0.01]) == ([0.0, 0.0], 0, 0) and hold_book_ls(["a"], [-1], [None]) == ([0.0], 0, 0)
        # a short held three days is the proceeds minus the final buy-back minus both fees; a None return splits the run
        r1, r2, r3 = 0.01, -0.03, 0.004
        held3, trades3, _ = hold_book_ls(["a", "b", "c"], [-1, -1, -1], [r1, r2, r3])
        assert trades3 == 1 and abs(sum(held3) - (100 * (1 - 0.001) - 100 * math.exp(r1 + r2 + r3) * (1 + 0.001))) < 1e-9, (sum(held3), trades3)
        split, trades_split, _ = hold_book_ls(["a", "b", "c"], [-1, -1, -1], [r1, None, r3])
        assert trades_split == 2 and split[1] == 0.0, (split, trades_split)
        # with every direction up the hold rule with shorts is the hold rule
        probe = np.random.default_rng(5)
        for _ in range(200):
            m = int(probe.integers(1, 12))
            rr = [None if probe.random() < 0.15 else float(v) for v in probe.normal(0, 0.03, size=m)]
            cc = [bool(probe.random() < 0.6) for _ in range(m)]
            a = hold_book(["d%d" % i for i in range(m)], cc, rr)
            b = hold_book_ls(["d%d" % i for i in range(m)], [1 if c else 0 for c in cc], rr)
            assert a[1] == b[1] and a[2] == b[2] and all(abs(x - y) < 1e-9 for x, y in zip(a[0], b[0])), (cc, rr, a, b)
        # the selling lines: the daily one is the short of every instrument-day; the sized row's open book with shorts equals its open book
        assert len(full_book["short"]["daily"]["benchmark"]) == 30 and all(p[1] < 0 or p[1] > 0 for p in full_book["short"]["daily"]["benchmark"])
        assert abs(full_book["short"]["daily"]["benchmark"][-1][2] - sum(5 * short_pnl(0.0) + sum(short_pnl(r) - short_pnl(0.0) for r in d["returns"]) for d in game_days[-30:])) < 1e-2
        assert "open" in full_book["short"] and abs(full_book["short"]["open"]["stats"]["Sized Model"]["total"] - full_book["open"]["stats"]["Sized Model"]["total"]) < 1e-6
        assert size_of(json.dumps({"size": 1.5})) == 1.5 and size_of(json.dumps({"size": "abc"})) is None and size_of(json.dumps({"size": float("nan")})) is None \
            and size_of("garbage") is None and size_of(None) is None and size_of({"size": 0}) == 0.0
        assert signed_position(2, json.dumps({"size": float("nan")})) == (-1, 1.0) and position_of(2, json.dumps({"size": float("nan")})) == (False, 1.0), "an unusable size is no size, in both readings"
        print("shorts: a lower-half bin sold and bought back; the perfect model gains on its down calls, the contrarian loses twice; sized rows never short")
        btc_next = nxt["instruments"]["BTC"]
        assert btc_next["last_close"] == btc_closes[-1] and len(btc_next["predictions"]) == 3
        top = [p for p in btc_next["predictions"] if p["model"] == "Perfect Model"][0]
        assert top["bin"] == 5 and top["direction"] in (1, -1) and top["low"] < top["price"] < top["high"]
        assert len(record["daily"]) == 30 and record["chance"]["exact"] == 0.1
        assert record["trading"]["stake"] == STAKE and record["trading"]["currency"] == "USDT" and len(record["trading"]["dates"]) == 30
        assert record["models"][0]["hold_total"] is not None and len(record["trading"]["hold"]["benchmark"]) == 30
        assert record["days"][0]["models"][0]["pnl_cash"] is not None
        json.dumps(record)
        print("export: yearly results CSV, page json with closes, every model's bins with the day's edges and return, next-day prices and the daily series")

        # Day records after the re-cut: the gap day lost its game day but keeps
        # its settled results, so it is not listed and does not eat a slot of
        # the requested count.
        gap_records = day_records(conn, "crypto", days=5)
        assert len(gap_records) == 5 and all(r["date"] != gap_day for r in gap_records), [r["date"] for r in gap_records]
        assert conn.execute("SELECT COUNT(*) FROM results WHERE for_date = ?", (gap_day,)).fetchone()[0] > 0, "the results of the gap day stay"
        # A retired instrument: BTC (table position 0) goes inactive, the game is
        # re-cut over the four others (slots 0..3 by symbol, table positions
        # 1..4), the day re-settled - a model's bins must land under ETH, BNB,
        # XRP, SOL and not shift by the dead position.
        conn.execute("UPDATE instruments SET active = 0 WHERE id = ?", (crypto[0]["id"],))
        conn.commit()
        game_days3, symbols3 = build_game(conn, "crypto", k=10, min_history=250)
        assert symbols3 == ["ETH", "BNB", "XRP", "SOL"]
        store_game_days(conn, "crypto", game_days3, symbols3)
        newest3 = game_days3[-1]
        d3 = date.fromisoformat(newest3["date"])
        with open(os.path.join(folder, f"{d3.year}-{d3.month}-{d3.day}.json"), "w") as handle:
            json.dump({"realResult": newest3["bins"], "currentPrediction": [{"name": "Perfect Model", "predictions": [list(newest3["bins"])]}],
                       "newPrediction": [{"name": "Perfect Model", "predictions": [[1, 2, 3, 4]]}]}, handle)
        settle_market(conn, root, "crypto", log=lambda *_: None)
        retired = day_records(conn, "crypto", days=1)[0]
        assert [i["symbol"] for i in retired["instruments"]] == symbols3 and retired["date"] == newest3["date"]
        perfect3 = [m for m in retired["models"] if m["name"] == "Perfect Model"][0]
        assert perfect3["bins"] == newest3["bins"] and perfect3["exact"] == 4 and perfect3["positions"] == 4, perfect3
        # exact_mean is the mean of per-model rates, as the daily chart draws it
        rates = [m["exact"] / m["positions"] for m in retired["models"] if m["positions"]]
        assert abs(retired["exact_mean"] - sum(rates) / len(rates)) < 1e-12
        # the next-day prices stand on each slot's own instrument, found by symbol: ETH's on ETH's close, not on the retired column's
        nxt3 = next_day_predictions(conn, "crypto", root)
        assert set(nxt3["instruments"]) == set(symbols3), nxt3["instruments"].keys()
        eth_dates, eth_closes = closes(conn, crypto[1]["id"])
        assert nxt3["instruments"]["ETH"]["last_close"] == dict(zip(eth_dates, eth_closes))[newest3["date"]]
        assert nxt3["instruments"]["ETH"]["predictions"][0]["bin"] == 1, nxt3["instruments"]["ETH"]["predictions"]
        print("day records: newest first, a day without a game day is skipped without shortening the list, a retired instrument keeps every bin in its own slot")

    # --- the shares' costs (31 Oct 2026): 1,000 EUR in whole shares, Bolero's fee and TOB on each leg -----------------
    assert stake_for("shares") == stake_for("sharesweek") == 1000.0 and stake_for("crypto") == stake_for("cryptoweek") == 100.0
    assert bolero_fee(250.0) == 2.5 and bolero_fee(250.01) == 5.0 and bolero_fee(1000.0) == 5.0 and bolero_fee(1000.01) == 7.5 and bolero_fee(2600.0) == 15.0
    sc = costs_for("shares")
    assert sc.whole and not costs_for("crypto").whole and sc.units(1000.0, 101.0) == 9 and sc.units(1000.0, 100.0) == 10 and sc.units(1000.0, 1001.0) == 0
    # 9 shares at 101 = 909 EUR, sold at 103.02: (927.18 - 909) - (5 + 3.1815) - (5 + 3.24513)
    got = sc.position(math.log(103.02 / 101.0), 1000.0, 1, 101.0)
    assert abs(got - (927.18 - 909.0 - 5.0 - 909.0 * TOB - 5.0 - 927.18 * TOB)) < 1e-9, got
    assert sc.position(0.01, 1000.0, 1, 1200.0) is None and sc.position(0.01, 1000.0, 1, None) is None, "no whole share, or no price: no position"
    # a flat day costs two legs: about 17 EUR on 1,000 - eight times crypto's 0.2 EUR on 100 per 100
    assert abs(sc.position(0.0, 1000.0, 1, 50.0) + 2 * (5.0 + 1000.0 * TOB)) < 1e-9
    short = sc.position(math.log(0.98), 1000.0, -1, 50.0)
    assert abs(short - (20 * 50.0 * 0.02 - 2 * 5.0 - 1000.0 * TOB - 980.0 * TOB)) < 1e-9, short
    # crypto's money is untouched by the cost model
    assert costs_for("crypto").position(0.02, 100.0) == cash_pnl(0.02) and costs_for("crypto").position(0.02, 100.0, -1) == short_pnl(0.02)
    assert cost_terms("shares")["kind"] == "bolero" and cost_terms("crypto")["fee_per_leg"] == FEE_PER_LEG
    assert abs(leg_rate("sharesweek") - 0.0085) < 1e-12 and leg_rate("cryptoweek") == FEE_PER_LEG

    # the books on a synthetic Euronext market: four affordable shares and one near 3,000 EUR that 1,000 EUR cannot buy
    sconn = connect(":memory:")
    install_universe(sconn)
    shares = instruments(sconn, "shares")
    assert len(shares) == 5
    sessions = []
    d = date(2024, 1, 1)
    while len(sessions) < 400:
        if d.weekday() < 5 and d.isoformat() not in EURONEXT_CLOSED:
            sessions.append(d.isoformat())
        d += timedelta(days=1)
    levels = [30.0, 20.0, 55.0, 400.0, 3000.0]
    for member, level in zip(shares, levels):
        walk = level * np.exp(np.cumsum(rng.normal(0.0, 0.015, size=len(sessions))))
        upsert_bars(sconn, member["id"], [{"date": dd, "open": c * 0.999, "high": c, "low": c, "close": c, "volume": 1.0} for dd, c in zip(sessions, walk)], fetched_at="t")
    s_days, s_symbols = build_game(sconn, "shares", k=10, min_history=250)
    store_game_days(sconn, "shares", s_days, s_symbols)
    with tempfile.TemporaryDirectory() as root:
        folder = os.path.join(root, "data", "database", "shares")
        os.makedirs(folder)
        for day in s_days[-30:]:
            dd = date.fromisoformat(day["date"])
            with open(os.path.join(folder, f"{dd.year}-{dd.month}-{dd.day}.json"), "w") as handle:
                json.dump({"realResult": day["bins"], "currentPrediction": [{"name": "Perfect Model", "predictions": [list(day["bins"])]}]}, handle)
        settle_market(sconn, root, "shares", log=lambda *_: None)
        closes_of = {sym: dict(zip(*closes(sconn, m["id"]))) for sym, m in zip(s_symbols, shares)}
        expected, trades, moves = 0.0, 0, {}
        for day in s_days[-30:]:
            for p, sym in enumerate(s_symbols):
                if day["bins"][p] < 5:
                    continue
                entry = closes_of[sym][day["date"]] * math.exp(-day["returns"][p])
                n = math.floor(1000.0 / entry + 1e-9)
                if n == 0:
                    continue
                bought, sold = n * entry, n * closes_of[sym][day["date"]]
                expected += sold - bought - (bolero_fee(bought) + TOB * bought) - (bolero_fee(sold) + TOB * sold)
                trades += 1
        sbook = ledger(sconn, "shares")
        summary_s = {m["name"]: m for m in model_summary(sconn, "shares")}["Perfect Model"]
        assert abs(sbook["models"]["Perfect Model"][-1][2] - expected) < 1e-2 and abs(summary_s["pnl_cash_total"] - expected) < 1e-6, (sbook["models"]["Perfect Model"][-1], expected)
        assert summary_s["trades"] == trades and trades > 0
        pricey = shares[4]["symbol"]
        assert min(closes(sconn, shares[4]["id"])[1]) > 1000.0
        assert not any(pricey in v for v in sbook["_counts"]["by_instrument"]["daily"]["Perfect Model"].values()), "1,000 EUR buys no share near 3,000 EUR: no position"
        assert not any(pricey in v for v in sbook["_counts"]["by_instrument"]["open"]["Perfect Model"].values())
        assert all(set(sbook["_counts"]["moves"]["daily"]["Perfect Model"][dd]) == set(v) for dd, v in sbook["_counts"]["by_instrument"]["daily"]["Perfect Model"].items())
        # the hold book's whole shares, by hand for the first share: each run of up days buys n shares at the close
        # before its first day and sells them at its last day's close, one Bolero leg each way
        sym0 = s_symbols[0]
        by_date = {x["date"]: x for x in s_days}
        dates_s = sbook["dates"]
        ups = [by_date[dd]["bins"][0] >= 5 for dd in dates_s]
        rets0 = [by_date[dd]["returns"][0] for dd in dates_s]
        entries0 = [closes_of[sym0][dd] * math.exp(-r) for dd, r in zip(dates_s, rets0)]
        by_hand, runs, i = 0.0, 0, 0
        while i < len(dates_s):
            if not ups[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(dates_s) and ups[j + 1]:
                j += 1
            n0 = math.floor(1000.0 / entries0[i] + 1e-9)
            bought, sold = n0 * entries0[i], n0 * closes_of[sym0][dates_s[j]]
            by_hand += sold - bought - (bolero_fee(bought) + TOB * bought) - (bolero_fee(sold) + TOB * sold)
            runs += 1
            i = j + 1
        hold0, hold_trades, _ = hold_book(dates_s, ups, rets0, 1000.0, costs=sc, entries=entries0)
        assert abs(sum(hold0) - by_hand) < 1e-6 and hold_trades == runs > 0, (sum(hold0), by_hand, hold_trades, runs)
        terms = cost_terms("shares")
        print(f"shares costs: {terms['text']}; the perfect model's daily book {expected:+.2f} EUR over {trades} positions, the 3,000 EUR share never bought")
    print("MarketSettle self-check OK")


def _plan_fixture(root, thin=False, rule_from=None, game="crypto"):
    """
    A falling synthetic crypto market with three rows, exported like a page (2026-12-22; the plan's rule in
    _plan_check and in test/markets.test.js, which holds markets.js pickPlan and pickWeek to this record's own pick):
      Edge Model    names every bin right, so it is long on the better half of the slots - its positions lose less
                    than the market's, but in a falling market they lose, and it has many of them;
      Idle Model    one position every second day in turn, without skill - few costs, the highest total;
                    `thin`: one every fifth day instead (under the minimum positions) and no Edge Model;
      Always Model  long everywhere: the market itself.
    `game` "cryptoweek": the same three rows on the week game (its last 20 weeks) - the week card's pick.
    Returns the page record (export_page_json; `rule_from` moves the plan's break).
    """
    import numpy as np
    try:
        from src.MarketData import connect, install_universe, upsert_bars
        from src.MarketGame import build_game, store_game_days
    except ImportError:
        from MarketData import connect, install_universe, upsert_bars
        from MarketGame import build_game, store_game_days
    rng = np.random.default_rng(11)
    conn = connect(":memory:")
    install_universe(conn)
    days = [(date(2024, 1, 1) + timedelta(days=i)).isoformat() for i in range(400 if game == "crypto" else 420)]
    for member in instruments(conn, "crypto"):
        walk = 100.0 * np.exp(np.cumsum(rng.normal(-0.015, 0.01, size=len(days))))
        upsert_bars(conn, member["id"], [{"date": d, "open": c, "high": c, "low": c, "close": c, "volume": 1.0} for d, c in zip(days, walk)], fetched_at="t")
    game_days, symbols = build_game(conn, game, k=10, min_history=250 if game == "crypto" else 30)
    store_game_days(conn, game, game_days, symbols)
    folder = os.path.join(root, "data", "database", game)
    os.makedirs(folder)
    every = 5 if thin else 2
    for j, day in enumerate(game_days[-(40 if game == "crypto" else 20):]):
        d = date.fromisoformat(day["date"])
        idle = [9 if (j % every == 0 and p == (j // every) % 5) else 0 for p in range(5)]
        rows = [{"name": "Idle Model", "predictions": [idle]}, {"name": "Always Model", "predictions": [[9] * 5]}]
        if not thin:
            rows.insert(0, {"name": "Edge Model", "predictions": [list(day["bins"])]})
        with open(os.path.join(folder, f"{d.year}-{d.month}-{d.day}.json"), "w") as handle:
            json.dump({"realResult": day["bins"], "currentPrediction": rows, "newPrediction": [dict(r, predictions=[[9, 0, 9, 0, 9]]) for r in rows]}, handle)
    settle_market(conn, root, game, log=lambda *_: None)
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):       # the order book's notes are not this fixture's
        _out, record = export_page_json(conn, root, game, chart_days=45, plan_rule_from=rule_from)
    conn.close()
    return record


def _plan_check():
    """The plan's rule, the chance line and the matched yardstick's inputs (2026-12-22): python3 -m src.MarketSettle."""
    import tempfile
    # book_edge by hand: two days, two slots a day. The market made [1, -3] and [-1, -5]; a row long on the first slot
    # of each day holds the better half: its positions' mean 0 against the market's -2 on the same slots
    hand = {"S": [2, 2], "M": [-2.0, -6.0], "C": [1.0, 1.0], "R": [1.0, -1.0]}
    edge = book_edge(hand, [1, 1], 0, 2)
    assert edge["days"] == 2 and edge["positions"] == 2 and abs(edge["mean"] - 2.0) < 1e-12 and abs(edge["market_mean"] + 2.0) < 1e-12, edge
    assert abs(edge["se"]) < 1e-12 and abs(edge["bound"] - 2.0) < 1e-12, "both days gave the same excess: no spread"
    always = book_edge({"S": [2, 2], "M": [-2.0, -6.0], "C": [2.0, 2.0], "R": [-2.0, -6.0]}, [2, 2], 0, 2)
    assert abs(always["mean"]) < 1e-12 and always["bound"] <= 1e-12, "a row that is always long is the market: no edge, whatever the market did"
    never = book_edge({"S": [2, 2], "M": [-2.0, -6.0], "C": [0.0, 0.0], "R": [0.0, 0.0]}, [0, 0], 0, 2)
    assert never["mean"] is None and never["bound"] is None and never["positions"] == 0, "a row that never trades has no edge: not trading earns nothing"
    # doubling every position's size leaves the per-position edge where it is
    sized = book_edge({"S": [2, 2], "M": [-2.0, -6.0], "C": [2.0, 2.0], "R": [2.0, -2.0]}, [1, 1], 0, 2)
    assert abs(sized["mean"] - 2.0) < 1e-12, sized
    assert plan_pick({"A": {"bound": 0.4, "days": 12, "positions": 20}, "B": {"bound": 0.9, "days": 9, "positions": 30},
                      "C": {"bound": 0.7, "days": 12, "positions": 4}}, 10, 10) == ("A", "book"), "too few days or positions: not ranked"
    assert plan_pick({"A": {"bound": 0.0, "days": 12, "positions": 20}, "B": {"bound": -0.2, "days": 30, "positions": 90}}, 10, 10) == (None, "wait")
    assert plan_pick({"A": {"bound": None, "days": 12, "positions": 20}}, 10, 10) == (None, "wait") and plan_pick({}, 10, 10) == (None, "wait")
    assert plan_pick({"B": {"bound": 0.5, "days": 12, "positions": 20}, "A": {"bound": 0.5, "days": 12, "positions": 20}}, 10, 10, ["B", "A"]) == ("B", "book")

    with tempfile.TemporaryDirectory() as root:
        old = _plan_fixture(root, rule_from="2999-01-01")
    fol = old["trading"]["followed"]
    by = {m["name"]: m for m in old["models"]}
    edge_m, idle_m, always_m = by["Edge Model"], by["Idle Model"], by["Always Model"]
    # the defect: the old rule's book is the row with the FEWEST positions and no edge; the row whose positions beat
    # the market's has the lower total only because it trades more
    assert fol["next_pick"] == "Idle Model" and fol["next_picked_by"] == "book" and fol["next_rule"] == "total", (fol["next_pick"], fol["next_picked_by"])
    assert idle_m["trades"] == 20 < edge_m["trades"] < always_m["trades"] == 200 and idle_m["pnl_cash_total"] > edge_m["pnl_cash_total"] > always_m["pnl_cash_total"]
    assert edge_m["pnl_cash_per_trade"] > idle_m["pnl_cash_per_trade"], "per position the busy row did better"
    assert edge_m["plan_bound"] > 0 and edge_m["plan_edge"] > 2 * edge_m["plan_edge_se"] and edge_m["plan_days"] == 40 and edge_m["plan_positions"] == edge_m["trades"]
    assert abs(always_m["plan_edge"]) < 1e-9 and always_m["plan_bound"] <= 1e-9 and idle_m["plan_bound"] is not None, (always_m, idle_m)
    assert all(p[2] in ("book", "exact", None) for p in fol["points"]), "before the break no point waits"

    with tempfile.TemporaryDirectory() as root:
        new = _plan_fixture(root, rule_from="2000-01-01")
    fol_new = new["trading"]["followed"]
    assert fol_new["next_pick"] == "Edge Model" and fol_new["next_picked_by"] == "book" and fol_new["next_rule"] == "edge", (fol_new["next_pick"], fol_new["next_picked_by"])
    assert fol_new["rule_from"] == "2000-01-01" and fol_new["window"] == PLAN_WINDOW and fol_new["min_days"] == MIN_RANK_DAYS and fol_new["margin_se"] == PLAN_MARGIN_SE
    pts = fol_new["points"]
    # no row has MIN_RANK_DAYS scored days before the eleventh day: the plan waits - no row, no position, no money
    assert all(p[1] is None and p[2] == "wait" and p[3] == 0 and p[4] == 0.0 and p[8] == {} and p[11] == 0.0 for p in pts[:MIN_RANK_DAYS]), pts[:MIN_RANK_DAYS]
    assert all(p[1] == "Edge Model" and p[2] == "book" for p in pts[MIN_RANK_DAYS:]), [p[:3] for p in pts[MIN_RANK_DAYS:]]
    # no lookahead: each pick's figures are the record BEFORE the day - rebuilt by hand for one day from the per-slot results
    assert [p[0] for p in pts] == new["trading"]["dates"]

    # the dated break in one record: the old rule's picks before it stay what they were, the new rule's follow from it
    dates = old["trading"]["dates"]
    with tempfile.TemporaryDirectory() as root:
        mixed = _plan_fixture(root, rule_from=dates[30])
    mpts = mixed["trading"]["followed"]["points"]
    assert [p[:5] for p in mpts[:30]] == [p[:5] for p in fol["points"][:30]], "the days before the break keep the old rule's row and money"
    assert [p[:5] for p in mpts[30:]] == [p[:5] for p in pts[30:]] and mixed["trading"]["followed"]["rule_from"] == dates[30]
    assert any(p[1] == "Idle Model" for p in mpts[:30]) and all(p[1] == "Edge Model" for p in mpts[30:])

    with tempfile.TemporaryDirectory() as root:
        wait = _plan_fixture(root, thin=True, rule_from="2000-01-01")
    fol_wait = wait["trading"]["followed"]
    # no book ahead: the market itself has no edge and the idle row is under the minimum positions. What the readers
    # of the record get: no row on any point and no next pick - src/MarketTrader.py reads that as no call
    assert fol_wait["next_pick"] is None and fol_wait["next_picked_by"] == "wait" and all(p[1] is None and p[2] == "wait" for p in fol_wait["points"])
    assert fol_wait["total"] == 0.0 and fol_wait["live_positions"] == 0 and {m["name"]: m["plan_positions"] for m in wait["models"]}["Idle Model"] == 8
    # the week game: the same two rules on the weeks, from WEEK_PLAN_MIN_TRADES positions on (the Week ahead card's pick)
    week = {}
    for name, thin_rows, start in (("old", False, "2999-01-01"), ("edge", False, "2000-01-01"), ("wait", True, "2000-01-01")):
        with tempfile.TemporaryDirectory() as root:
            week[name] = _plan_fixture(root, thin=thin_rows, rule_from=start, game="cryptoweek")["trading"]["followed"]
    assert week["old"]["min_trades"] == WEEK_PLAN_MIN_TRADES and (week["old"]["next_pick"], week["old"]["next_rule"]) == ("Idle Model", "total"), week["old"]["next_pick"]
    assert (week["edge"]["next_pick"], week["edge"]["next_picked_by"], week["edge"]["next_rule"]) == ("Edge Model", "book", "edge"), week["edge"]["next_pick"]
    assert (week["wait"]["next_pick"], week["wait"]["next_picked_by"]) == (None, "wait") and week["wait"]["edges"]["Idle Model"]["positions"] == 4 < WEEK_PLAN_MIN_TRADES
    assert all(p[2] == "wait" for p in week["edge"]["points"][:MIN_RANK_DAYS]) and all(p[1] == "Edge Model" for p in week["edge"]["points"][MIN_RANK_DAYS:])
    print(f"plan rule: the old rule followed the idle row ({idle_m['trades']} positions, {idle_m['pnl_cash_total']:+.2f}) over the row whose positions beat the market's "
          f"({edge_m['trades']} positions, {edge_m['pnl_cash_total']:+.2f}, edge {edge_m['plan_edge']:+.3f} a position, bound {edge_m['plan_bound']:+.3f}); "
          "the edge rule follows that row, waits when no bound is above zero, and the days before the break keep their row")

    # --- the chance line (2026-12-22): the frequency baseline's hit rate on each row's own scored slots ------------------
    try:
        from src.MarketData import connect
    except ImportError:
        from MarketData import connect
    toy = connect(":memory:")
    toy.executescript(GAME_SCHEMA)
    edges9 = json.dumps([-0.04, -0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03, 0.04])
    for j, b in enumerate([3, 3, 5, 5, 5, 2]):
        toy.execute("INSERT INTO game_days (market, date, position, symbol, ret, bin, edges) VALUES ('toy', ?, 0, 'A', 0.0, ?, ?)", (f"2026-01-0{j + 1}", b, edges9))
    calls = frequency_calls(toy, "toy")
    assert ("A", "2026-01-01") not in calls and [calls[("A", f"2026-01-0{j}")][0] for j in range(2, 7)] == [3, 3, 3, 3, 5], calls
    assert calls[("A", "2026-01-06")][1] == 1 and calls[("A", "2026-01-02")][1] == -1, "the call's direction is its bin's side of zero"
    assert set(frequency_calls(toy, "toy", since="2026-01-05")) == {("A", "2026-01-05"), ("A", "2026-01-06")}, "since limits the entries, not the counts"
    toy.close()
    # on the fixture every row is scored on the same 200 slots, so all three read the same line - and it is the
    # baseline's own rate there, not 1/K; the per-day line averages to it
    lines = {(m["chance_exact"], m["chance_adjacent"], m["chance_direction"], m["chance_positions"]) for m in old["models"]}
    assert len(lines) == 1 and edge_m["chance_positions"] == 200 and 0.0 < edge_m["chance_exact"] < 0.5 and edge_m["chance_exact"] <= edge_m["chance_adjacent"], lines
    per_day = [d["chance_exact"] for d in old["daily"]]
    assert len(per_day) == 40 and all(v is not None for v in per_day) and abs(sum(per_day) / 40 - edge_m["chance_exact"]) < 1e-9
    assert old["chance"]["exact"] == 0.1 and old["chance_line"]["kind"] == "column_frequency" and old["chance_line"]["min_days"] == MIN_RANK_DAYS
    print(f"chance line: the frequency baseline's own hit rate on a row's scored slots ({edge_m['chance_exact']:.1%} exact, "
          f"{edge_m['chance_adjacent']:.1%} within one bin on the fixture, where the design says 10% and 28%)")


def _guard_week_check():
    """
    The guarded week on a synthetic Euronext market under both sell rules (2026-12-22): a week row that calls every
    share up, a daily row whose call is always right (up exactly on the days that rose). python3 -m src.MarketSettle.
    """
    import tempfile
    import numpy as np
    try:
        from src.MarketData import connect, install_universe, upsert_bars
        from src.MarketGame import build_game, store_game_days
    except ImportError:
        from MarketData import connect, install_universe, upsert_bars
        from MarketGame import build_game, store_game_days
    rng = np.random.default_rng(3)
    conn = connect(":memory:")
    install_universe(conn)
    shares = instruments(conn, "shares")
    sessions, d = [], date(2024, 1, 1)
    while len(sessions) < 420:
        if d.weekday() < 5 and d.isoformat() not in EURONEXT_CLOSED:
            sessions.append(d.isoformat())
        d += timedelta(days=1)
    for member, level in zip(shares, [30.0, 20.0, 55.0, 40.0, 80.0]):
        walk = level * np.exp(np.cumsum(rng.normal(0.0, 0.015, size=len(sessions))))
        gaps = np.exp(rng.normal(0.0, 0.004, size=len(sessions)))      # the open is not the close before it
        upsert_bars(conn, member["id"], [{"date": dd, "open": (walk[j - 1] if j else c) * gaps[j], "high": c, "low": c, "close": c, "volume": 1.0}
                                         for j, (dd, c) in enumerate(zip(sessions, walk))], fetched_at="t")
    day_game, symbols = build_game(conn, "shares", k=10, min_history=250)
    store_game_days(conn, "shares", day_game, symbols)
    week_game, week_symbols = build_game(conn, "sharesweek", k=10, min_history=60)
    store_game_days(conn, "sharesweek", week_game, week_symbols)
    assert symbols == week_symbols and len(week_game) >= 8, len(week_game)
    weeks = week_game[-6:]
    first = (date.fromisoformat(weeks[0]["date"]) - timedelta(days=10)).isoformat()
    with tempfile.TemporaryDirectory() as root:
        for game, rows_of, picked in (("shares", lambda g: [9 if r > 0 else 0 for r in g["returns"]], [g for g in day_game if g["date"] >= first]),
                                      ("sharesweek", lambda g: [9] * len(g["bins"]), weeks)):
            folder = os.path.join(root, "data", "database", game)
            os.makedirs(folder)
            for g in picked:
                dd = date.fromisoformat(g["date"])
                with open(os.path.join(folder, f"{dd.year}-{dd.month}-{dd.day}.json"), "w") as handle:
                    json.dump({"realResult": g["bins"], "currentPrediction": [{"name": "Call Model", "predictions": [rows_of(g)]}]}, handle)
            settle_market(conn, root, game, log=lambda *_: None)
        week_followed = followed_plan(conn, "sharesweek", ledger(conn, "sharesweek"), path=root)
        old = guarded_week(conn, "sharesweek", root, week_followed, sell_from="2999-01-01")
        new = guarded_week(conn, "sharesweek", root, week_followed, sell_from="2000-01-01")
        dated = guarded_week(conn, "sharesweek", root, week_followed, sell_from=(date.fromisoformat(weeks[3]["date"]) - timedelta(days=4)).isoformat())
        default = guarded_week(conn, "sharesweek", root, week_followed)
    bars = {m["symbol"]: bars_by_date(conn, m["id"]) for m in shares}
    rets = {(sym, g["date"]): g["returns"][p] for g in day_game for p, sym in enumerate(symbols)}
    game_dates = [g["date"] for g in day_game]
    guards = held_down_old = 0
    for po, pn in zip(old["points"], new["points"]):
        assert po[9] == pn[9] and (po[10], pn[10]) == (("close", "entry") if po[9] else (None, None)), (po[:2], po[9:], pn[9:])
        assert pn[11] == po[3] == po[11], "the week's money under the old rule rides along: the old series stays its own line"
        assert [t[:3] + t[4:5] for t in po[8]] == [t[:3] + t[4:5] for t in pn[8]], "the same positions, the same days: only the sale's moment moved"
        for to, tn in zip(po[8], pn[8]):
            sym, e, x, _money, reason, move = tn
            week_days = [dd for dd in game_dates if e <= dd <= x]
            held = guard_held(week_days, e, x, reason, "entry")
            # an always-right daily call: under the entry-sell rule no held day has a negative return
            assert held and all(rets[(sym, dd)] > 0 for dd in held), (tn, [rets[(sym, dd)] for dd in held])
            held_down_old += sum(1 for dd in guard_held(week_days, e, x, reason, "close") if rets[(sym, dd)] <= 0)
            if reason == "guard":
                guards += 1
                assert abs(move - move_pct(math.log(bars[sym][x][0] / bars[sym][e][0]))) < 1e-9, "bought at an open, sold at the open of the day called down"
                assert abs(to[5] - move_pct(math.log(bars[sym][x][1] / bars[sym][e][0]))) < 1e-9, "the old rule sold at that day's close"
                assert rets[(sym, x)] <= 0, "the day the guard sells on was called down, rightly"
            else:
                assert tn[3] == to[3] and tn[5] == to[5], "a position held to the week's end is the same under both rules"
    assert guards >= 10 and held_down_old == guards, (guards, held_down_old)
    # the dated break: the weeks before it keep the old rule's money, the weeks from it the new rule's
    rules = [p[10] for p in dated["points"] if p[9]]
    assert "close" in rules and "entry" in rules and rules == sorted(rules), rules
    for pd_, po, pn in zip(dated["points"], old["points"], new["points"]):
        assert pd_[3] == (pn[3] if pd_[10] == "entry" else po[3]) and pd_[11] == po[3]
    assert new["sell_from"] == "2000-01-01" and new["rule"] == GUARD_RULE and new["rule_entry"] == GUARD_RULE_ENTRY
    # the fixture's weeks are from before GUARD_ENTRY_SELL_FROM: as the book stands they are the old rule's, to the cent
    assert default["sell_from"] == GUARD_ENTRY_SELL_FROM and [p[:10] for p in default["points"]] == [p[:10] for p in old["points"]]
    conn.close()
    print(f"guarded week, sale at the open of the day called down: {guards} guard sales, none holding a falling day "
          f"(the old rule held {held_down_old}); the old rule's money stays in every point, the weeks before the break keep it")


def _guard_hour_check():
    """
    The guarded crypto week under the entry-sell rule (2026-12-22): both legs at the reader's hour, 09:00 Brussels
    time (src/MarketTrader.py Prices.exec_price) - the buy on the first up day, the sale on the first day called flat
    or down, a position held to the week's end sold the morning after it. A week row that calls every coin up, a daily
    row whose call is always right. python3 -m src.MarketSettle.
    """
    import tempfile
    import numpy as np
    try:
        from src.MarketData import connect, install_universe, upsert_bars, upsert_intraday
        from src.MarketGame import build_game, store_game_days
        from src.MarketTrader import Prices, _bars, _hourly, exec_instant
    except ImportError:
        from MarketData import connect, install_universe, upsert_bars, upsert_intraday
        from MarketGame import build_game, store_game_days
        from MarketTrader import Prices, _bars, _hourly, exec_instant
    rng = np.random.default_rng(7)
    conn = connect(":memory:")
    install_universe(conn)
    coins = instruments(conn, "crypto")
    days = [(date(2024, 1, 1) + timedelta(days=i)).isoformat() for i in range(420)]      # a Monday to a Sunday
    assert date.fromisoformat(days[-1]).weekday() == 6
    hourly_from = len(days) - 60
    for member in coins:
        walk = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, size=len(days))))
        upsert_bars(conn, member["id"], [{"date": d, "open": (walk[j - 1] if j else c), "high": c, "low": c, "close": c, "volume": 1.0}
                                         for j, (d, c) in enumerate(zip(days, walk))], fetched_at="t")
        hours = []
        for j in range(hourly_from, len(days) + 1):       # one morning past the last day: the week-end sale of the last week
            d = date.fromisoformat(days[-1]) + timedelta(days=1) if j == len(days) else date.fromisoformat(days[j])
            start, end = walk[j - 1], (walk[j] if j < len(days) else walk[j - 1] * 1.01)
            for h in range(24 if j < len(days) else 12):
                # the hour's open on the straight line of the day, off it by a little: never the day's open or close
                px = (start + (end - start) * h / 24.0) * float(np.exp(rng.normal(0.0, 0.003)))
                hours.append({"start": datetime(d.year, d.month, d.day, h, tzinfo=timezone.utc).isoformat(), "open": px, "high": px, "low": px, "close": px, "volume": 1.0})
        upsert_intraday(conn, member["id"], "1h", hours, fetched_at="t")
    day_game, symbols = build_game(conn, "crypto", k=10, min_history=250)
    store_game_days(conn, "crypto", day_game, symbols)
    week_game, week_symbols = build_game(conn, "cryptoweek", k=10, min_history=30)
    store_game_days(conn, "cryptoweek", week_game, week_symbols)
    weeks = week_game[-6:]
    assert symbols == week_symbols and len(weeks) == 6 and weeks[-1]["date"] == days[-1], (len(week_game), weeks[-1]["date"] if weeks else None)
    first = (date.fromisoformat(weeks[0]["date"]) - timedelta(days=10)).isoformat()

    def at_five_past(day_text):
        """00:05 UTC of the day after: when the run that closes `day_text` writes its file and the next ticket."""
        nxt = date.fromisoformat(day_text) + timedelta(days=1)
        return datetime(nxt.year, nxt.month, nxt.day, 0, 5, tzinfo=timezone.utc).isoformat()

    with tempfile.TemporaryDirectory() as root:
        for game, rows_of, picked in (("crypto", lambda g: [9 if r > 0 else 0 for r in g["returns"]], [g for g in day_game if g["date"] >= first]),
                                      ("cryptoweek", lambda g: [9] * len(g["bins"]), week_game[-7:])):
            folder = os.path.join(root, "data", "database", game)
            os.makedirs(folder)
            for g in picked:
                dd = date.fromisoformat(g["date"])
                with open(os.path.join(folder, f"{dd.year}-{dd.month}-{dd.day}.json"), "w") as handle:
                    json.dump({"realResult": g["bins"], "madeAt": at_five_past(g["date"]), "currentPrediction": [{"name": "Call Model", "predictions": [rows_of(g)]}]}, handle)
            settle_market(conn, root, game, log=lambda *_: None)
        week_followed = followed_plan(conn, "cryptoweek", ledger(conn, "cryptoweek"), path=root)
        old = guarded_week(conn, "cryptoweek", root, week_followed, sell_from="2999-01-01")
        new = guarded_week(conn, "cryptoweek", root, week_followed, sell_from="2000-01-01")
        prices = {m["symbol"]: Prices("crypto", _bars(conn, m["id"]), _hourly(conn, m["id"])) for m in coins}
        rets = {(sym, g["date"]): g["returns"][p] for g in day_game for p, sym in enumerate(symbols)}
        game_dates = [g["date"] for g in day_game]
        guards = ends = 0
        for po, pn in zip(old["points"], new["points"]):
            if not pn[9]:
                continue
            assert (po[10], pn[10]) == ("close", "entry") and pn[11] == po[3] == po[11], "the week's money under the old rule rides along"
            assert [t[:3] + t[4:5] for t in po[8]] == [t[:3] + t[4:5] for t in pn[8]], "the same positions on the same days: only the legs' moment moved"
            for sym, e, x, _money, reason, move in pn[8]:
                out_day = x if reason == "guard" else next_session("crypto", x)
                a, z = prices[sym].exec_price(e), prices[sym].exec_price(out_day)
                assert prices[sym].followable(e) and prices[sym].followable(out_day), (sym, e, out_day)
                assert abs(move - move_pct(math.log(z / a))) < 1e-9, ("both legs at the reader's hour", sym, e, x, reason)
                # the reader's hour is neither the close before the day (the old buy) nor the day's close (the old sale)
                assert abs(a - prices[sym].daily[e][0]) > 1e-9 and abs(z - prices[sym].close(x)) > 1e-9
                held = guard_held([dd for dd in game_dates if e <= dd <= x], e, x, reason, "entry")
                assert held and all(rets[(sym, dd)] > 0 for dd in held), "an always-right daily call: no held day has a negative return"
                guards += int(reason == "guard")
                ends += int(reason == "week end")
        assert guards >= 10 and ends >= 3, (guards, ends)
        live_new = [p[0] for p in new["points"] if p[5]]
        assert len(live_new) >= 4 and live_new == [p[0] for p in old["points"] if p[5]], (live_new, [p[0] for p in old["points"] if p[5]])
        # without the hour's bar a leg falls back to the close before its day and the week is not live
        week, trade = next((p[0], t) for p in reversed(new["points"]) if p[5] for t in p[8] if t[4] == "guard")
        sold_at = exec_instant(trade[2], "crypto")
        member = next(m for m in coins if m["symbol"] == trade[0])
        conn.execute("DELETE FROM intraday_bars WHERE instrument_id = ? AND interval = '1h' AND start = ?", (member["id"], sold_at.isoformat()))
        gap = guarded_week(conn, "cryptoweek", root, week_followed, sell_from="2000-01-01")
        gp = next(p for p in gap["points"] if p[0] == week)
        gt = next(t for t in gp[8] if t[:3] == trade[:3])
        before = prices[trade[0]].daily[(date.fromisoformat(trade[2]) - timedelta(days=1)).isoformat()][3]
        assert gp[5] is False and abs(gt[5] - move_pct(math.log(before / prices[trade[0]].exec_price(trade[1])))) < 1e-9, (gp[:6], gt)
        assert [p[5] for p in gap["points"] if p[0] != week] == [p[5] for p in new["points"] if p[0] != week], "only that week loses its live flag"
        # the daily tickets must be up before the reader's hour: one written at 10:00 Brussels time takes the week's live flag
        late_day = date.fromisoformat(trade[1]) - timedelta(days=1)
        late_file = os.path.join(root, "data", "database", "crypto", f"{late_day.year}-{late_day.month}-{late_day.day}.json")
        with open(late_file) as handle:
            content = json.load(handle)
        content["madeAt"] = (exec_instant(trade[1], "crypto") + timedelta(hours=1)).isoformat()
        with open(late_file, "w") as handle:
            json.dump(content, handle)
        late = guarded_week(conn, "cryptoweek", root, week_followed, sell_from="2000-01-01")
        assert next(p for p in late["points"] if p[0] == week)[5] is False, "a daily ticket after 09:00 could not be followed at 09:00"
    conn.close()
    print(f"guarded crypto week, both legs at 09:00 Brussels time: {guards} guard sales and {ends} week-end sales (the morning after), "
          "no held day called down; a missing hour bar or a late ticket takes the week's live flag")


def _dividend_check():
    """
    The shares' dividends in every book (2026-12-23): prices that stand still but for one ex-dividend drop, so the total
    return is flat - a long position books its costs and the tax on the dividend, a paper short its costs alone.
    python3 -m src.MarketSettle.
    """
    global PLAN_RULE_FROM
    import tempfile
    import numpy as np
    try:
        from src.MarketData import connect, install_universe, upsert_bars, upsert_dividends
        from src.MarketGame import build_game, store_game_days
    except ImportError:
        from MarketData import connect, install_universe, upsert_bars, upsert_dividends
        from MarketGame import build_game, store_game_days
    costs, stake = costs_for("shares"), stake_for("shares")
    # by hand: 10 shares bought at 100, 4.00 gross paid, sold at 96
    legs = costs.leg(1000.0) + costs.leg(960.0)
    tax = 10 * 4.0 * DIVIDEND_WITHHOLDING
    drop = math.log(0.96)
    assert abs(costs.position(drop, stake, 1, 100.0, 4.0) + legs + tax) < 1e-9 and abs(costs.position(drop, stake, -1, 100.0, 4.0) + legs) < 1e-9
    assert abs(costs.position(drop, stake, 1, 100.0) + 40.0 + legs) < 1e-9, "without the dividend the drop is a loss"
    assert costs_for("crypto").position(0.01, 100.0, 1, None, 4.0) == cash_pnl(0.01), "crypto pays none"

    conn = connect(":memory:")
    install_universe(conn)
    shares = instruments(conn, "shares")
    sessions, d = [], date(2025, 10, 6)
    while d <= date(2027, 1, 29):
        if d.weekday() < 5 and d.isoformat() not in EURONEXT_CLOSED:
            sessions.append(d.isoformat())
        d += timedelta(days=1)
    ex, still_from = "2027-01-20", "2027-01-01"         # a Wednesday; the prices stand still from the new year on
    rng = np.random.default_rng(4)
    for member in shares:
        moving = sum(1 for dd in sessions if dd < still_from)
        noise = rng.normal(0.0, 0.01, size=moving)
        walk = 100.0 * np.exp(np.cumsum(noise) - noise.sum())
        close = [float(walk[j]) if j < moving else (96.0 if member["symbol"] == "KBC" and dd >= ex else 100.0) for j, dd in enumerate(sessions)]
        upsert_bars(conn, member["id"], [{"date": dd, "open": c, "high": c, "low": c, "close": c, "volume": 1.0} for dd, c in zip(sessions, close)], fetched_at="t")
    kbc = next(m for m in shares if m["symbol"] == "KBC")
    results = {}
    for paid in (False, True):
        if paid:
            upsert_dividends(conn, kbc["id"], [{"ex_date": ex, "amount": 4.0}], "EUR", "yahoo", fetched_at="t")
        with tempfile.TemporaryDirectory() as root:
            for game, history in (("shares", 200), ("sharesweek", 30)):
                game_days, symbols = build_game(conn, game, k=10, min_history=history, now=date(2027, 1, 30))
                store_game_days(conn, game, game_days, symbols)
                folder = os.path.join(root, "data", "database", game)
                os.makedirs(folder)
                for g in [g for g in game_days if "2027-01-08" < g["date"]]:
                    dd = date.fromisoformat(g["date"])
                    with open(os.path.join(folder, f"{dd.year}-{dd.month}-{dd.day}.json"), "w") as handle:
                        json.dump({"realResult": g["bins"], "currentPrediction": [{"name": "Long Model", "predictions": [[9] * 5]}, {"name": "Short Model", "predictions": [[0] * 5]}]}, handle)
                settle_market(conn, root, game, log=lambda *_: None)
            out = {}
            for game in ("shares", "sharesweek"):
                book = ledger(conn, game)
                at = book["dates"].index(ex if game == "shares" else "2027-01-22")
                money = lambda series: series[at][1]
                out[game] = {"daily": money(book["models"]["Long Model"]), "bench": money(book["benchmark"]), "open": money(book["open"]["models"]["Long Model"]),
                             "short": money(book["short"]["daily"]["models"]["Short Model"]), "sold": money(book["short"]["daily"]["benchmark"]),
                             "short_open": money(book["short"]["open"]["models"]["Short Model"]),
                             "hold": book["hold"]["benchmark"][-1][2], "short_hold": book["short"]["hold"]["benchmark"][-1][2],
                             "summary": next(m for m in model_summary(conn, game) if m["name"] == "Long Model")["pnl_cash_total"], "total": book["models"]["Long Model"][-1][2],
                             "days": sum(e["pnl_cash"] for r in day_records(conn, game) for e in r["models"] if e["name"] == "Long Model")}
                with open(export_results_csv(conn, root, game)[-1]) as handle:
                    out[game]["csv"] = sum(float(r["pnl_cash"]) for r in csv.DictReader(handle, delimiter=";") if r["model"] == "Long Model")
            # the guarded week needs a followed row with calls on both games: the long row alone, under the plan's old rule
            conn.execute("DELETE FROM results WHERE model = 'Short Model'")
            kept, PLAN_RULE_FROM = PLAN_RULE_FROM, "2999-01-01"
            try:
                week = followed_plan(conn, "sharesweek", ledger(conn, "sharesweek"), path=root)
                for sell in ("close", "entry"):
                    out[sell] = guarded_week(conn, "sharesweek", root, week, sell_from="2000-01-01" if sell == "entry" else "2999-01-01")["points"]
            finally:
                PLAN_RULE_FROM = kept
            results[paid] = out
    flat = -2 * costs.leg(1000.0)            # a share whose price stood still: the two legs
    got, before = results[True], results[False]
    for game in ("shares", "sharesweek"):
        g, b = got[game], before[game]
        others = 4 * flat
        entitled_open = -tax if game == "sharesweek" else 0.0      # bought at the ex-date's own open: no dividend, and no drop either
        legs_open = legs if game == "sharesweek" else 2 * costs.leg(960.0)
        assert abs(g["daily"] - (others - legs - tax)) < 1e-3 and g["bench"] == g["daily"], (game, g["daily"], others - legs - tax)
        assert abs(b["daily"] - (others - legs - 40.0)) < 1e-3, "price-only: the drop is booked as a loss"
        assert abs(g["short"] - (others - legs)) < 1e-3 and g["sold"] == g["short"] and abs(b["short"] - g["short"] - 40.0) < 1e-3, (game, g["short"], b["short"])
        # at the ex-date's open 10 shares cost 960 (whole shares for 1,000 EUR): the costs of that order
        assert abs(g["open"] - (others - legs_open + entitled_open)) < 1e-3, (game, g["open"], others - legs_open + entitled_open)
        assert abs(g["hold"] - (5 * flat + 2 * costs.leg(1000.0) - legs - tax)) < 1e-3 and abs(g["short_hold"] - (5 * flat + 2 * costs.leg(1000.0) - legs)) < 1e-3, (game, g["hold"], g["short_hold"])
        assert abs(g["summary"] - g["total"]) < 1e-3 and abs(g["days"] - g["total"]) < 1e-3 and abs(g["csv"] - g["total"]) < 1e-2, "one money in every table"
    # the guarded week: whoever held the share from the week's start to its end was paid; the week's money and the position's agree
    held = 0
    for sell in ("close", "entry"):
        for new, old in zip(got[sell], before[sell]):
            for t, u in zip(new[8], old[8]):
                entitled = t[0] == "KBC" and t[1] < ex <= t[2]
                held += int(entitled)
                assert t[:3] == u[:3] and t[5] == u[5] and abs(t[3] - u[3] - (40.0 - tax if entitled else 0.0)) < 1e-3, (sell, t, u)
    assert held == 2, held
    terms = cost_terms("shares")
    assert terms["dividends"] == {"from": DIVIDENDS_FROM, "withholding": DIVIDEND_WITHHOLDING} and "28 Dec 2026" in terms["text"] and "dividends" not in cost_terms("crypto")
    conn.close()
    print(f"dividends: a long held over an ex-date with a flat total return books its costs and the {DIVIDEND_WITHHOLDING:.0%} tax ({-legs - tax:+.2f} EUR, price-only {-legs - 40:+.2f}), "
          f"a paper short its costs ({-legs:+.2f}); bought at the ex-date's open: neither")


if __name__ == "__main__":
    _guard_check()
    _dividend_check()
    _plan_check()
    _guard_week_check()
    _guard_hour_check()
    _self_check()
