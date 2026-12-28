"""
Market data layer for roadmap item 4 ("Same models for crypto and shares -
a predictor, not a trading bot"): the SQLite store, the daily-bar sources,
the incremental update and the integrity checks. Phase M1 of that item.

The store is one SQLite file, data/markets.sqlite3 (README decision), with
the tables the design names: instruments, bars, predictions, results,
model_performance. It is gitignored like the Optuna db.sqlite3 - bars are
re-fetchable, and a binary file that changes daily does not belong in a
repository whose daily commit is `git add -A`; the tracked record of the
market predictions will be text exports (phase M2), the way the lottery
games keep yearly CSVs.

Sources (probed from the production box on 2026-09-30):
  binance        GET /api/v3/klines, 1d, no key - works; paginated by 1000;
                 the running day's candle is returned open and is skipped
                 until it has closed (close time in the past).
  nasdaq         api.nasdaq.com/api/quote/<symbol>/historical, no key, with
                 browser-like headers - works; ten years of sessions in one
                 answer (2,513 rows for NVDA and ASML), prices as "$227.21",
                 volumes with thousands separators. The shares source in use.
  yahoo          the v8 chart endpoint behind Yahoo's cookie + crumb dance -
                 answered 429 to every request from this address that day;
                 implemented and fixture-tested, an alternate per instrument.
  alphavantage   TIME_SERIES_DAILY with a free key (ALPHAVANTAGE_KEY in the
                 environment; 25 requests a day is plenty for four tickers).
  stooq          the design's first choice for shares now serves a JavaScript
                 browser check instead of the CSV - not usable from a script.
  euronext       live.euronext.com's own "download" of a listing (ISIN-MIC,
                 e.g. BE0003565737-XBRU), a GET with the CSV options in the
                 query, no key - the shares source since 31 Oct 2026 (Euronext
                 Amsterdam and Brussels, EUR). It answers only about the last
                 two years, so the older history is built once from Yahoo
                 (back_build_history), joined at the oldest Euronext days.
Nasdaq and Yahoo serve the WHOLE history split-adjusted to the day of the
call (NVDA's 2024 bars are stored at a tenth of their traded price, AAPL's
2020 bars at a quarter), so a three-day incremental window would splice two
price scales at the next split. For those sources every update refetches the
full answer (one call, about 2,500 rows) and rewrites the history in place;
a uniform rescale of the overlapping bars is detected, logged and, on an
as-traded source, escalated to a full refetch; after a rescale the bars older
than the source's window are put on the new basis with the same factor, so a
uniform factor never moves a log return, a bin or the store's first bar.
"Adjusted" means splits and capital events, not ordinary dividends: a share's
bars are price-only, and its dividends are stored next to them (since
2026-12-23, table dividends, update_dividends).
A source is operational, not identity: set_source() changes where an
instrument's bars come from without touching the frozen universe - and
clears the stored bars, because the bases differ (Alpha Vantage is
as-traded, Nasdaq and Yahoo adjusted) and cannot be spliced.

The universe is FROZEN (README: re-selecting "the top 5" every day would
smuggle survivorship and look-ahead into the results): install_universe adds
what is missing and never changes an existing row.

Self-check: python3 -m src.MarketData (part of npm test; no network).
"""

from __future__ import annotations

import functools
import json
import math
import os
import sqlite3
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone
import http.client
from http.cookiejar import CookieJar

SCHEMA_VERSION = 1
DEFAULT_DB = os.path.join("data", "markets.sqlite3")
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) sequencePredictor/1.0 (research; daily bars)"
KICKOFF = "2026-09-30"
MARKETS = ("crypto", "shares")
# The WEEK games (README roadmap item 4, M5 - the multi-day forecast a hold
# can be planned on): one draw per week, cut from the base market's bars by
# src/MarketGame.weekly_returns - their instruments are rows of their own in
# the store (so a week's result never collides with a day's), but they carry
# no bars and are never fetched: bars are read through base_instrument_id.
WEEK_MARKETS = {"cryptoweek": "crypto", "sharesweek": "shares"}
WEEK_KICKOFF = "2026-10-04"


# The MONTH games (roadmap item 11, 18 Nov 2026): one draw per calendar month, cut from the base market's bars by
# src/MarketGame.monthly_returns - the paper trader's third input (src/MarketTrader.py). Stored like the week games:
# instruments of their own, no bars, never fetched.
MONTH_MARKETS = {"cryptomonth": "crypto", "sharesmonth": "shares"}
MONTH_KICKOFF = "2026-11-18"
# every game cut from another market's bars: the week games and the month games
PERIOD_MARKETS = {**WEEK_MARKETS, **MONTH_MARKETS}


def base_market(market):
    """The market whose bars a game is cut from: itself, or the base of a week or month game."""
    return PERIOD_MARKETS.get(market, market)


def is_week_game(market):
    return market in WEEK_MARKETS


def is_month_game(market):
    return market in MONTH_MARKETS


def is_period_game(market):
    """A week or a month game: cut from its base market's bars, one draw per period."""
    return market in PERIOD_MARKETS

# The frozen universe at kickoff. Crypto: the five largest coins by market
# cap on CoinGecko on 2026-09-30 that are not stablecoins (Tether at #3 and
# USDC at #6 are pegged to the quote currency and have no return to predict),
# quoted in USDT on Binance - BTC and ETH since 2017, BNB 2017, XRP 2018, SOL
# since 2020-08-11, which bounds the joint history. Shares (31 Oct
# 2026 - the four Nasdaq names of the kickoff were removed with their record):
# five of the most traded shares of Euronext Amsterdam and Brussels, in EUR,
# for Belgian users, with Yahoo history since 2016; ASML left out for now
# (one share costs more than the EUR 1,000 position, and only whole shares
# are bought). Their added_on is the day they are installed. history_symbol
# is the Yahoo listing of the one-time back-build, never fetched daily.
# position = the slot in the positional game (instrument = position, return
# bin = digit).
DEFAULT_UNIVERSE = [
    {"market": "crypto", "symbol": "BTC", "name": "Bitcoin", "source": "binance", "source_symbol": "BTCUSDT", "quote": "USDT", "position": 0, "added_on": KICKOFF},
    {"market": "crypto", "symbol": "ETH", "name": "Ethereum", "source": "binance", "source_symbol": "ETHUSDT", "quote": "USDT", "position": 1, "added_on": KICKOFF},
    {"market": "crypto", "symbol": "BNB", "name": "BNB", "source": "binance", "source_symbol": "BNBUSDT", "quote": "USDT", "position": 2, "added_on": KICKOFF},
    {"market": "crypto", "symbol": "XRP", "name": "XRP", "source": "binance", "source_symbol": "XRPUSDT", "quote": "USDT", "position": 3, "added_on": KICKOFF},
    {"market": "crypto", "symbol": "SOL", "name": "Solana", "source": "binance", "source_symbol": "SOLUSDT", "quote": "USDT", "position": 4, "added_on": KICKOFF},
    {"market": "shares", "symbol": "SHELL", "name": "Shell", "source": "euronext", "source_symbol": "GB00BP6MXD84-XAMS", "quote": "EUR", "position": 0, "history_symbol": "SHELL.AS"},
    {"market": "shares", "symbol": "INGA", "name": "ING", "source": "euronext", "source_symbol": "NL0011821202-XAMS", "quote": "EUR", "position": 1, "history_symbol": "INGA.AS"},
    {"market": "shares", "symbol": "ABI", "name": "AB InBev", "source": "euronext", "source_symbol": "BE0974293251-XBRU", "quote": "EUR", "position": 2, "history_symbol": "ABI.BR"},
    {"market": "shares", "symbol": "KBC", "name": "KBC", "source": "euronext", "source_symbol": "BE0003565737-XBRU", "quote": "EUR", "position": 3, "history_symbol": "KBC.BR"},
    {"market": "shares", "symbol": "UCB", "name": "UCB", "source": "euronext", "source_symbol": "BE0003739530-XBRU", "quote": "EUR", "position": 4, "history_symbol": "UCB.BR"},
]
# the week games' instruments: the same symbols at the same slots, never fetched (update_all skips them); crypto's
# joined on the week games' kickoff, the shares' on the day they are installed, like their base rows
DEFAULT_UNIVERSE += [dict(row, market=week, added_on=WEEK_KICKOFF if base == "crypto" else None)
                     for week, base in WEEK_MARKETS.items() for row in list(DEFAULT_UNIVERSE) if row["market"] == base]
# the month games' instruments, the same way (the base rows only: the list above now holds the week games' too)
DEFAULT_UNIVERSE += [dict(row, market=month, added_on=MONTH_KICKOFF if base == "crypto" else None)
                     for month, base in MONTH_MARKETS.items() for row in list(DEFAULT_UNIVERSE) if row["market"] == base]


def history_symbol(market, symbol):
    """The Yahoo listing a share's history is back-built from (DEFAULT_UNIVERSE), or None."""
    row = next((r for r in DEFAULT_UNIVERSE if r["market"] == base_market(market) and r["symbol"] == symbol), None)
    return row.get("history_symbol") if row else None

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);
CREATE TABLE IF NOT EXISTS instruments (
    id            INTEGER PRIMARY KEY,
    market        TEXT    NOT NULL,
    symbol        TEXT    NOT NULL,
    name          TEXT,
    source        TEXT    NOT NULL,
    source_symbol TEXT    NOT NULL,
    quote         TEXT,
    position      INTEGER NOT NULL,
    added_on      TEXT    NOT NULL,
    active        INTEGER NOT NULL DEFAULT 1,
    note          TEXT,
    UNIQUE (market, symbol),
    UNIQUE (market, position)
);
CREATE TABLE IF NOT EXISTS bars (
    instrument_id INTEGER NOT NULL REFERENCES instruments(id),
    date          TEXT    NOT NULL,
    open          REAL    NOT NULL,
    high          REAL    NOT NULL,
    low           REAL    NOT NULL,
    close         REAL    NOT NULL,
    volume        REAL,
    fetched_at    TEXT    NOT NULL,
    PRIMARY KEY (instrument_id, date)
);
CREATE TABLE IF NOT EXISTS predictions (
    model         TEXT    NOT NULL,
    instrument_id INTEGER NOT NULL REFERENCES instruments(id),
    for_date      TEXT    NOT NULL,
    made_at       TEXT    NOT NULL,
    bin           INTEGER,
    direction     INTEGER,
    confidence    REAL,
    probabilities TEXT,
    meta          TEXT,
    PRIMARY KEY (model, instrument_id, for_date)
);
CREATE TABLE IF NOT EXISTS results (
    model         TEXT    NOT NULL,
    instrument_id INTEGER NOT NULL REFERENCES instruments(id),
    for_date      TEXT    NOT NULL,
    settled_at    TEXT    NOT NULL,
    actual_bin    INTEGER,
    actual_return REAL,
    hit_exact     INTEGER,
    hit_adjacent  INTEGER,
    hit_direction INTEGER,
    pnl           REAL,
    PRIMARY KEY (model, instrument_id, for_date)
);
CREATE TABLE IF NOT EXISTS model_performance (
    model       TEXT NOT NULL,
    market      TEXT NOT NULL,
    computed_at TEXT NOT NULL,
    days        INTEGER,
    report      TEXT,
    PRIMARY KEY (model, market)
);
-- the crypto order book (src/MarketOrders.py, 30 Oct 2026): Binance 1h bars continuously and 1m bars around every
-- card publication - a day order bought at ~10:00 UTC cannot be judged on daily bars (the entry price and whether
-- the day's high came after it are unknown). start is the bar's ISO UTC start; additive, so SCHEMA_VERSION stays 1
CREATE TABLE IF NOT EXISTS intraday_bars (
    instrument_id INTEGER NOT NULL REFERENCES instruments(id),
    interval      TEXT    NOT NULL CHECK (interval IN ('1m', '1h')),
    start         TEXT    NOT NULL,
    open          REAL    NOT NULL,
    high          REAL    NOT NULL,
    low           REAL    NOT NULL,
    close         REAL    NOT NULL,
    volume        REAL,
    fetched_at    TEXT    NOT NULL,
    PRIMARY KEY (instrument_id, interval, start)
);
-- when a card could first be seen: the first export of a ticket (MarketSettle.export_page_json), first seen only,
-- so a re-run that restamps madeAt can never move an entry after the fact
CREATE TABLE IF NOT EXISTS ticket_published (
    market       TEXT NOT NULL,
    made_on      TEXT NOT NULL,
    made_at      TEXT,
    published_at TEXT NOT NULL,
    PRIMARY KEY (market, made_on)
);
-- the shares' cash dividends (2026-12-23, update_dividends): the bars are price-only, so a book held over an ex-date
-- needs the amount. amount is gross per share in the bars' currency; in_prices 1 marks one the share's source has
-- already taken out of its older prices (Euronext does that for a special payment), which must not be credited again
CREATE TABLE IF NOT EXISTS dividends (
    instrument_id INTEGER NOT NULL REFERENCES instruments(id) ON DELETE CASCADE,
    ex_date       TEXT    NOT NULL,
    amount        REAL    NOT NULL,
    currency      TEXT,
    source        TEXT    NOT NULL,
    in_prices     INTEGER NOT NULL DEFAULT 0,
    fetched_at    TEXT    NOT NULL,
    PRIMARY KEY (instrument_id, ex_date)
);
"""


class SourceError(Exception):
    """A data source did not answer usably (network, rate limit, bad payload, no key)."""


def utc_now():
    return datetime.now(timezone.utc)


def iso(dt):
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat()


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------

def connect(path=DEFAULT_DB):
    """Opens (creating if needed) the store and makes sure the schema is there."""
    if path != ":memory:":
        folder = os.path.dirname(os.path.abspath(path))
        os.makedirs(folder, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    conn.execute("INSERT OR IGNORE INTO meta (key, value) VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))
    conn.commit()
    return conn


def install_universe(conn, universe=DEFAULT_UNIVERSE, added_on=None):
    """
    Adds the instruments that are missing and touches none that exist - the
    universe is frozen for an evaluation window. An entry is stamped with its
    own added_on (the kickoff date for the founding rows), else with the
    `added_on` given, else with today: a later addition is never recorded as
    a kickoff member. An entry that cannot be added because its slot is held
    by another symbol, or its symbol sits at another slot, is a conflict and
    is reported, not silently ignored. Returns (added symbols, conflicts).
    """
    added, conflicts = [], []
    fallback = added_on or utc_now().date().isoformat()
    for row in universe:
        cursor = conn.execute(
            "INSERT OR IGNORE INTO instruments (market, symbol, name, source, source_symbol, quote, position, added_on, active) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1)",
            (row["market"], row["symbol"], row.get("name"), row["source"], row["source_symbol"], row.get("quote"),
             int(row["position"]), row.get("added_on") or fallback))
        if cursor.rowcount:
            added.append(row["symbol"])
            continue
        holder = conn.execute("SELECT symbol FROM instruments WHERE market = ? AND position = ?",
                              (row["market"], int(row["position"]))).fetchone()
        placed = conn.execute("SELECT position FROM instruments WHERE market = ? AND symbol = ?",
                              (row["market"], row["symbol"])).fetchone()
        if holder and holder["symbol"] != row["symbol"]:
            conflicts.append(f"{row['market']} position {row['position']} is held by {holder['symbol']}; {row['symbol']} not installed "
                             f"- retire {holder['symbol']} (active = 0) and give {row['symbol']} a new position")
        elif placed and placed["position"] != int(row["position"]):
            conflicts.append(f"{row['market']}:{row['symbol']} is installed at position {placed['position']}, not {row['position']}; left as is")
    conn.commit()
    return added, conflicts


SOURCES = ("binance", "nasdaq", "yahoo", "alphavantage", "euronext")


def set_source(conn, market, symbol, source, source_symbol=None):
    """
    Points an instrument at another source. Identity (market, symbol,
    position, quote) never changes, and the source symbol must name the same
    listing: an exchange suffix (ASML.AS is the EUR Euronext listing) on an
    instrument quoted in USD or USDT is refused. Sources do not share a price
    basis (Nasdaq and Yahoo adjusted, Alpha Vantage and Binance as-traded),
    so a change clears the stored bars and the next update reloads them.
    Returns the number of bars cleared.
    """
    if source not in SOURCES:
        raise ValueError(f"unknown source {source!r}; one of {SOURCES}")
    row = conn.execute("SELECT id, source, source_symbol, quote FROM instruments WHERE market = ? AND symbol = ?",
                       (market, symbol)).fetchone()
    if row is None:
        raise ValueError(f"no instrument {market}:{symbol}")
    if source_symbol and "." in source_symbol and str(row["quote"] or "").upper() in ("USD", "USDT"):
        raise ValueError(f"{source_symbol!r} names another listing (exchange suffix) - {market}:{symbol} is the {row['quote']} listing")
    new_symbol = source_symbol or row["source_symbol"]
    changed = source != row["source"] or new_symbol != row["source_symbol"]
    conn.execute("UPDATE instruments SET source = ?, source_symbol = ? WHERE id = ?", (source, new_symbol, row["id"]))
    cleared = 0
    if changed:
        cleared = conn.execute("DELETE FROM bars WHERE instrument_id = ?", (row["id"],)).rowcount
    conn.commit()
    return cleared


def instruments(conn, market=None, active_only=True):
    sql = "SELECT * FROM instruments"
    clauses, params = [], []
    if market:
        clauses.append("market = ?")
        params.append(market)
    if active_only:
        clauses.append("active = 1")
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY market, position"
    return [dict(r) for r in conn.execute(sql, params).fetchall()]


def base_instrument_id(conn, member):
    """The instrument whose bars a member's prices come from: itself, or for a week game's instrument the base market's row with the same symbol."""
    market = member.get("market") if isinstance(member, dict) else None
    if market not in PERIOD_MARKETS:
        return member["id"]
    row = conn.execute("SELECT id FROM instruments WHERE market = ? AND symbol = ?", (PERIOD_MARKETS[market], member["symbol"])).fetchone()
    return row["id"] if row else member["id"]


def last_bar_date(conn, instrument_id):
    row = conn.execute("SELECT MAX(date) AS d FROM bars WHERE instrument_id = ?", (instrument_id,)).fetchone()
    return row["d"] if row and row["d"] else None


def upsert_bars(conn, instrument_id, bars, fetched_at=None):
    """
    Writes bars (dicts with date, open, high, low, close, volume). A bar that
    already exists is updated when a value changed (sources revise), left
    alone otherwise. Returns (inserted, updated).
    """
    stamp = fetched_at or iso(utc_now())
    inserted = updated = 0
    for bar in bars:
        values = tuple(float(bar[k]) for k in ("open", "high", "low", "close"))
        volume = None if bar.get("volume") is None else float(bar["volume"])
        existing = conn.execute("SELECT open, high, low, close, volume FROM bars WHERE instrument_id = ? AND date = ?",
                                (instrument_id, bar["date"])).fetchone()
        if existing is None:
            conn.execute("INSERT INTO bars (instrument_id, date, open, high, low, close, volume, fetched_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                         (instrument_id, bar["date"], *values, volume, stamp))
            inserted += 1
        elif tuple(existing[k] for k in ("open", "high", "low", "close")) != values or existing["volume"] != volume:
            conn.execute("UPDATE bars SET open = ?, high = ?, low = ?, close = ?, volume = ?, fetched_at = ? WHERE instrument_id = ? AND date = ?",
                         (*values, volume, stamp, instrument_id, bar["date"]))
            updated += 1
    conn.commit()
    return inserted, updated


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

def http_get(url, headers=None, timeout=30, retries=3, backoff=2.0, opener=None):
    """GET with a browser-ish agent and retries on 429/5xx and network errors. Returns bytes."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json, text/plain, */*", **(headers or {})})
    open_fn = opener.open if opener else urllib.request.urlopen
    last = None
    for attempt in range(retries):
        try:
            with open_fn(request, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            last = exc
            if exc.code not in (429, 500, 502, 503, 504):
                raise SourceError(f"HTTP {exc.code} from {url.split('?')[0]}") from exc
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
            # HTTPException covers IncompleteRead and friends, which urllib does not wrap
            last = exc
        if attempt + 1 < retries:
            time.sleep(backoff * (attempt + 1))
    raise SourceError(f"{url.split('?')[0]}: {last}")


def http_json(url, **kwargs):
    raw = http_get(url, **kwargs)
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise SourceError(f"{url.split('?')[0]}: not JSON ({raw[:60]!r})") from exc


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------

BINANCE_KLINES = "https://api.binance.com/api/v3/klines"


def parse_binance_klines(rows, now_ms):
    """
    Binance kline rows -> bars. A kline whose close time has not passed is the
    running day's candle, still open, and is skipped: a stored bar is a closed
    bar. The bar's date is the UTC date of its open (crypto's day is UTC).
    """
    bars = []
    for row in rows:
        open_ms, open_, high, low, close, volume, close_ms = row[0], row[1], row[2], row[3], row[4], row[5], row[6]
        if int(close_ms) >= now_ms:
            continue
        day = datetime.fromtimestamp(int(open_ms) / 1000, tz=timezone.utc).date()
        bars.append({"date": day.isoformat(), "open": float(open_), "high": float(high), "low": float(low),
                     "close": float(close), "volume": float(volume)})
    return bars


def fetch_binance_daily(source_symbol, since=None, now=None, page_size=1000, http=http_json):
    """All closed daily bars from `since` (ISO date, inclusive) or from the listing."""
    now = now or utc_now()
    now_ms = int(now.timestamp() * 1000)
    start_ms = 0
    if since:
        start_ms = int(datetime.fromisoformat(since).replace(tzinfo=timezone.utc).timestamp() * 1000)
    bars = []
    while True:
        query = urllib.parse.urlencode({"symbol": source_symbol, "interval": "1d", "limit": page_size, "startTime": start_ms})
        rows = http(f"{BINANCE_KLINES}?{query}")
        if not isinstance(rows, list):
            raise SourceError(f"binance {source_symbol}: unexpected payload {str(rows)[:80]}")
        if not rows:
            break
        bars.extend(parse_binance_klines(rows, now_ms))
        if len(rows) < page_size:
            break
        start_ms = int(rows[-1][6]) + 1
    return bars


# ---------------------------------------------------------------------------
# Intraday bars (the crypto order book, src/MarketOrders.py - 30 Oct 2026)
# ---------------------------------------------------------------------------

INTRADAY_SECONDS = {"1m": 60, "1h": 3600}
# 1h bars from the Monday of the order book's first week (MarketOrders.ORDER_SINCE 13 Oct 2026 lies in the week of
# 12 Oct); the 1m windows are fetched per card publication (MarketOrders.minute_windows)
INTRADAY_SINCE = "2026-10-12"
# what an export-time update reaches back for when nothing is stored yet: a few days, so the first production run
# after the deploy does not quietly backfill weeks - the one-time backfill is MarketOrders --backfill, on an
# explicit go-ahead (design section 10)
INTRADAY_LOOKBACK = timedelta(days=3)


def _utc(value):
    """An ISO date or datetime string (or a datetime) as an aware UTC datetime; a bare date is its 00:00 UTC."""
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    stamp = datetime.fromisoformat(str(value))
    return stamp if stamp.tzinfo else stamp.replace(tzinfo=timezone.utc)


def parse_binance_intraday(rows, now_ms):
    """
    Binance kline rows (1m or 1h) -> bars keyed by their ISO UTC start. A
    kline whose close time has not passed is still open and is skipped, as in
    parse_binance_klines: a stored bar is a closed bar.
    """
    bars = []
    for row in rows:
        open_ms, open_, high, low, close, volume, close_ms = row[0], row[1], row[2], row[3], row[4], row[5], row[6]
        if int(close_ms) >= now_ms:
            continue
        start = datetime.fromtimestamp(int(open_ms) / 1000, tz=timezone.utc)
        bars.append({"start": iso(start), "open": float(open_), "high": float(high), "low": float(low),
                     "close": float(close), "volume": float(volume)})
    return bars


def fetch_binance_klines(source_symbol, interval, start, end, now=None, page_size=1000, http=http_json):
    """
    The closed `interval` bars ('1m' or '1h') whose start lies in [start, end),
    datetimes in UTC; paged by `page_size` like fetch_binance_daily (the next
    page starts after the last row's close time).
    """
    if interval not in INTRADAY_SECONDS:
        raise ValueError(f"interval {interval!r}: one of {tuple(INTRADAY_SECONDS)}")
    now = now or utc_now()
    now_ms = int(now.timestamp() * 1000)
    start_ms = int(start.timestamp() * 1000)
    end_ms = min(int(end.timestamp() * 1000), now_ms)
    bars = []
    while start_ms < end_ms:
        query = urllib.parse.urlencode({"symbol": source_symbol, "interval": interval, "limit": page_size,
                                        "startTime": start_ms, "endTime": end_ms - 1})
        rows = http(f"{BINANCE_KLINES}?{query}")
        if not isinstance(rows, list):
            raise SourceError(f"binance {source_symbol} {interval}: unexpected payload {str(rows)[:80]}")
        if not rows:
            break
        bars.extend(parse_binance_intraday(rows, now_ms))
        if len(rows) < page_size:
            break
        start_ms = int(rows[-1][6]) + 1
    return bars


def upsert_intraday(conn, instrument_id, interval, bars, fetched_at=None):
    """Writes intraday bars (dicts with start, open, high, low, close, volume) like upsert_bars: a changed bar is updated, an equal one left alone. Returns (inserted, updated)."""
    stamp = fetched_at or iso(utc_now())
    inserted = updated = 0
    for bar in bars:
        values = tuple(float(bar[k]) for k in ("open", "high", "low", "close"))
        volume = None if bar.get("volume") is None else float(bar["volume"])
        existing = conn.execute("SELECT open, high, low, close, volume FROM intraday_bars WHERE instrument_id = ? AND interval = ? AND start = ?",
                                (instrument_id, interval, bar["start"])).fetchone()
        if existing is None:
            conn.execute("INSERT INTO intraday_bars (instrument_id, interval, start, open, high, low, close, volume, fetched_at) "
                         "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", (instrument_id, interval, bar["start"], *values, volume, stamp))
            inserted += 1
        elif tuple(existing[k] for k in ("open", "high", "low", "close")) != values or existing["volume"] != volume:
            conn.execute("UPDATE intraday_bars SET open = ?, high = ?, low = ?, close = ?, volume = ?, fetched_at = ? "
                         "WHERE instrument_id = ? AND interval = ? AND start = ?",
                         (*values, volume, stamp, instrument_id, interval, bar["start"]))
            updated += 1
    conn.commit()
    return inserted, updated


def intraday(conn, instrument_id, interval, start, end):
    """The stored `interval` bars whose start lies in [start, end) (datetimes or ISO strings), oldest first, as dicts."""
    a = start if isinstance(start, str) else iso(start)
    z = end if isinstance(end, str) else iso(end)
    rows = conn.execute("SELECT start, open, high, low, close, volume FROM intraday_bars WHERE instrument_id = ? AND interval = ? "
                        "AND start >= ? AND start < ? ORDER BY start", (instrument_id, interval, a, z)).fetchall()
    return [dict(r) for r in rows]


def update_intraday(conn, market="crypto", windows=None, now=None, since=None, http=http_json, log=print):
    """
    Brings the intraday store up to date for the active Binance instruments
    of `market` (a week game reads its base market's): 1h bars from the
    newest stored hour (else from `since`, else INTRADAY_LOOKBACK back) up to
    now, then the 1m bars of every window [start, end) in `windows` whose
    closed part is not fully stored (a window still running is fetched again
    next time). A source failure is logged per instrument and never raised -
    the order book shows those positions pending, it never guesses. Returns
    {symbol: {"1h": inserted, "1m": inserted, "error": text or None}}.
    """
    now = now or utc_now()
    base = base_market(market)
    out = {}
    if http is http_json:
        # a short leash (31 Oct 2026): the default 3 tries x 30 s per request, per instrument and per window, let an
        # unreachable Binance hold a daily run for up to ~25 min; 2 tries x 10 s, and the first instrument failing on
        # the source stops the rest (they would fail the same way) - their positions read pending, never guessed
        http = functools.partial(http_json, timeout=10, retries=2)
    unreachable = None
    for member in instruments(conn, base):
        if member["source"] != "binance":
            continue
        summary = out.setdefault(member["symbol"], {"1h": 0, "1m": 0, "error": None})
        if unreachable:
            summary["error"] = f"skipped: the source was unreachable for an earlier instrument ({unreachable})"
            continue
        try:
            stored = conn.execute("SELECT MIN(start), MAX(start) FROM intraday_bars WHERE instrument_id = ? AND interval = '1h'",
                                  (member["id"],)).fetchone()
            floor = _utc(since) if since else None
            if stored[1] and not (floor and floor < datetime.fromisoformat(stored[0])):
                first = datetime.fromisoformat(stored[1]) + timedelta(hours=1)
            elif floor:
                first = floor          # nothing stored, or a backfill reaching further back than what is: from `since` (upserts dedupe)
            else:
                first = (now - INTRADAY_LOOKBACK).replace(minute=0, second=0, microsecond=0)
            if first < now:
                bars = fetch_binance_klines(member["source_symbol"], "1h", first, now, now=now, http=http)
                summary["1h"] += upsert_intraday(conn, member["id"], "1h", bars)[0]
            for start, end in windows or []:
                closed_end = min(end, now.replace(second=0, microsecond=0))
                if closed_end <= start:
                    continue
                expected = int((closed_end - start).total_seconds() // 60)
                have = conn.execute("SELECT COUNT(*) FROM intraday_bars WHERE instrument_id = ? AND interval = '1m' AND start >= ? AND start < ?",
                                    (member["id"], iso(start), iso(closed_end))).fetchone()[0]
                if have >= expected:
                    continue
                bars = fetch_binance_klines(member["source_symbol"], "1m", start, end, now=now, http=http)
                summary["1m"] += upsert_intraday(conn, member["id"], "1m", bars)[0]
        except SourceError as exc:
            summary["error"] = str(exc)
            # an HTTP 4xx is this instrument's own answer (a delisted symbol); anything else is the source itself
            if not str(exc).startswith("HTTP 4"):
                unreachable = member["symbol"]
            log(f"{member['symbol']} intraday: FAILED - {exc}" + (" (the other instruments are skipped this run)" if unreachable else ""))
        except Exception as exc:     # never let the intraday step break a settlement or a refresh
            summary["error"] = f"{type(exc).__name__}: {exc}"
            log(f"{member['symbol']} intraday: FAILED - {summary['error']}")
    return out


YAHOO_CHART = "https://query2.finance.yahoo.com/v8/finance/chart/{symbol}"


def parse_yahoo_chart(payload):
    """Yahoo v8 chart payload -> bars; sessions without a close (holidays, None rows) are skipped."""
    try:
        result = payload["chart"]["result"][0]
        stamps = result["timestamp"]
        quote = result["indicators"]["quote"][0]
    except (KeyError, IndexError, TypeError) as exc:
        error = (payload.get("chart") or {}).get("error") if isinstance(payload, dict) else None
        raise SourceError(f"yahoo: unusable chart payload ({error or 'no result'})") from exc
    tz = timezone.utc
    zone = (result.get("meta") or {}).get("exchangeTimezoneName")
    if zone:
        try:
            from zoneinfo import ZoneInfo
            tz = ZoneInfo(zone)
        except Exception:
            tz = timezone.utc
    bars = []
    for i, stamp in enumerate(stamps):
        values = [quote.get(k, [None] * len(stamps))[i] for k in ("open", "high", "low", "close", "volume")]
        if any(v is None for v in values[:4]):
            continue
        day = datetime.fromtimestamp(int(stamp), tz=tz).date()
        bars.append({"date": day.isoformat(), "open": float(values[0]), "high": float(values[1]), "low": float(values[2]),
                     "close": float(values[3]), "volume": None if values[4] is None else float(values[4])})
    return bars


class YahooClient:
    """
    The cookie-and-crumb dance Yahoo Finance requires: a first request sets a
    cookie, /v1/test/getcrumb returns the crumb that every chart request must
    carry. One client per update run; a 429 anywhere is a SourceError, and
    the update moves on to the next instrument.
    """

    def __init__(self, http=None):
        self._jar = CookieJar()
        self._opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(self._jar))
        self._crumb = None
        self._http = http

    def _get(self, url):
        if self._http:
            return self._http(url)
        return http_get(url, opener=self._opener, retries=2)

    def crumb(self):
        if self._crumb is None:
            self._get("https://fc.yahoo.com")            # sets the cookie (a 404 body is fine)
            crumb = self._get("https://query2.finance.yahoo.com/v1/test/getcrumb").decode("utf-8", "replace").strip()
            if not crumb or " " in crumb or len(crumb) > 40:
                raise SourceError(f"yahoo: no crumb ({crumb[:40]!r})")
            self._crumb = crumb
        return self._crumb

    def fetch(self, source_symbol, since=None, now=None):
        now = now or utc_now()
        params = {"interval": "1d", "events": "history", "crumb": self.crumb()}
        if since:
            params["period1"] = int(datetime.fromisoformat(since).replace(tzinfo=timezone.utc).timestamp())
            params["period2"] = int(now.timestamp())
        else:
            params["range"] = "max"
        url = YAHOO_CHART.format(symbol=urllib.parse.quote(source_symbol)) + "?" + urllib.parse.urlencode(params)
        raw = self._get(url)
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise SourceError(f"yahoo {source_symbol}: not JSON ({raw[:60]!r})") from exc
        bars = parse_yahoo_chart(payload)
        # the running session, if present, has not closed: keep only dates before today (exchange-local)
        today = now.date().isoformat()
        return [b for b in bars if b["date"] < today]


NASDAQ_HISTORICAL = "https://api.nasdaq.com/api/quote/{symbol}/historical"
NASDAQ_HEADERS = {"Origin": "https://www.nasdaq.com", "Referer": "https://www.nasdaq.com/"}
NASDAQ_MAX_YEARS = 10   # the endpoint answers at most ten years back in one call


def years_back(day, years):
    """The same calendar day `years` earlier; 29 February falls back to the 28th."""
    try:
        return day.replace(year=day.year - years)
    except ValueError:
        return day.replace(year=day.year - years, day=28)


def _nasdaq_number(text):
    text = str(text).replace("$", "").replace(",", "").strip()
    if not text or text.upper() == "N/A":
        return None
    return float(text)


def parse_nasdaq_historical(payload):
    """Nasdaq's historical table -> bars, oldest first; rows without a full price set are skipped."""
    try:
        rows = payload["data"]["tradesTable"]["rows"]
    except (KeyError, TypeError) as exc:
        message = None
        if isinstance(payload, dict):
            message = (payload.get("status") or {}).get("bCodeMessage") or payload.get("message")
        raise SourceError(f"nasdaq: unusable payload ({message or 'no trades table'})") from exc
    bars = []
    for row in rows or []:
        try:
            month, day, year = row["date"].split("/")
            values = [_nasdaq_number(row.get(k)) for k in ("open", "high", "low", "close")]
        except (KeyError, ValueError, AttributeError):
            continue
        if any(v is None for v in values):
            continue
        volume = _nasdaq_number(row.get("volume"))
        bars.append({"date": f"{year}-{month}-{day}", "open": values[0], "high": values[1], "low": values[2],
                     "close": values[3], "volume": volume})
    bars.sort(key=lambda b: b["date"])
    return bars


def fetch_nasdaq_daily(source_symbol, since=None, now=None, http=http_json):
    """
    Sessions from `since` (or the ten years the endpoint offers) to today. A
    row dated today is kept only after the US session has closed (16:00 New
    York plus a margin), so a stored bar is a closed bar.
    """
    now = now or utc_now()
    try:
        from zoneinfo import ZoneInfo
        new_york = now.astimezone(ZoneInfo("America/New_York"))
    except Exception:
        new_york = now
    today = new_york.date()
    start = date.fromisoformat(since) if since else years_back(today, NASDAQ_MAX_YEARS)
    query = urllib.parse.urlencode({"assetclass": "stocks", "fromdate": start.isoformat(), "todate": today.isoformat(), "limit": 9999})
    payload = http(NASDAQ_HISTORICAL.format(symbol=urllib.parse.quote(source_symbol)) + "?" + query, headers=NASDAQ_HEADERS)
    bars = parse_nasdaq_historical(payload)
    session_closed = new_york.hour >= 17
    return [b for b in bars if b["date"] < today.isoformat() or (b["date"] == today.isoformat() and session_closed)]


ALPHAVANTAGE = "https://www.alphavantage.co/query"


def parse_alphavantage_daily(payload):
    if not isinstance(payload, dict):
        raise SourceError("alphavantage: unusable payload")
    for key in ("Note", "Information", "Error Message"):
        if key in payload:
            raise SourceError(f"alphavantage: {str(payload[key])[:120]}")
    series = payload.get("Time Series (Daily)")
    if not isinstance(series, dict):
        raise SourceError("alphavantage: no daily series in payload")
    bars = []
    for day in sorted(series):
        v = series[day]
        bars.append({"date": day, "open": float(v["1. open"]), "high": float(v["2. high"]), "low": float(v["3. low"]),
                     "close": float(v["4. close"]), "volume": float(v.get("5. volume") or 0)})
    return bars


def fetch_alphavantage_daily(source_symbol, api_key, since=None, http=http_json):
    if not api_key:
        raise SourceError("alphavantage: no key (set ALPHAVANTAGE_KEY)")
    # the compact answer is the newest 100 sessions - enough for an incremental
    # update; the first load asks for everything
    outputsize = "compact" if since else "full"
    query = urllib.parse.urlencode({"function": "TIME_SERIES_DAILY", "symbol": source_symbol, "outputsize": outputsize, "apikey": api_key})
    bars = parse_alphavantage_daily(http(f"{ALPHAVANTAGE}?{query}"))
    if since:
        bars = [b for b in bars if b["date"] >= since]
    return bars


EURONEXT_DOWNLOAD = "https://live.euronext.com/en/ajax/AwlHistoricalPrice/getFullDownloadAjax/{listing}"
EURONEXT_WINDOW_DAYS = 730          # the download answers about two years back; older ranges come back empty
EURONEXT_ZONE = "Europe/Brussels"   # Amsterdam and Brussels share it
EURONEXT_READY = (18, 0)            # the day's row is kept once the 17:30 close and its auction are over


def _euronext_number(text):
    text = (text or "").strip().strip('"')
    if text in ("", "-"):
        return None
    try:
        return float(text)
    except ValueError:
        return None


def parse_euronext_csv(text):
    """
    Euronext's download -> bars, oldest first. The file opens with a BOM and
    three title lines, then the header Date;Open;High;Low;Last;Close;Number
    of Shares;...; dates are d/m/Y. A row without a full price set (a session
    without trades) is skipped; anything without that header is refused.
    """
    lines = [line for line in text.lstrip("\ufeff").splitlines() if line.strip()]
    header = next((i for i, line in enumerate(lines) if line.split(";")[0].strip('"') == "Date"), None)
    if header is None:
        raise SourceError(f"euronext: no price table ({' '.join(lines[:2])[:80]!r})")
    names = [n.strip().strip('"') for n in lines[header].split(";")]
    try:
        col = {k: names.index(k) for k in ("Date", "Open", "High", "Low", "Close")}
    except ValueError as exc:
        raise SourceError(f"euronext: unexpected columns {names}") from exc
    volume_col = names.index("Number of Shares") if "Number of Shares" in names else None
    bars = {}
    for line in lines[header + 1:]:
        cells = line.split(";")
        if len(cells) < len(names):
            continue
        try:
            day, month, year = cells[col["Date"]].strip('"').split("/")
            when = date(int(year), int(month), int(day)).isoformat()
        except ValueError:
            continue
        values = [_euronext_number(cells[col[k]]) for k in ("Open", "High", "Low", "Close")]
        if any(v is None or v <= 0 for v in values):
            continue
        volume = _euronext_number(cells[volume_col]) if volume_col is not None else None
        bars[when] = {"date": when, "open": values[0], "high": values[1], "low": values[2], "close": values[3], "volume": volume}
    return [bars[d] for d in sorted(bars)]


def fetch_euronext_daily(source_symbol, since=None, now=None, http=http_get):
    """
    One listing's last two years from Euronext (adjusted, like Nasdaq and
    Yahoo, so the update reads the whole answer every time); `since` is
    ignored. Today's row is kept only after 18:00 Brussels time.
    """
    from zoneinfo import ZoneInfo
    local = (now or utc_now()).astimezone(ZoneInfo(EURONEXT_ZONE))
    today = local.date()
    query = urllib.parse.urlencode({"format": "csv", "decimal_separator": ".", "date_form": "d/m/Y", "adjusted": "Y",
                                    "startdate": (today - timedelta(days=EURONEXT_WINDOW_DAYS)).isoformat(), "enddate": today.isoformat()})
    raw = http(EURONEXT_DOWNLOAD.format(listing=urllib.parse.quote(source_symbol)) + "?" + query)
    bars = parse_euronext_csv(raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw)
    if not bars:
        raise SourceError(f"euronext {source_symbol}: an empty price table")
    closed = (local.hour, local.minute) >= EURONEXT_READY
    return [b for b in bars if b["date"] < today.isoformat() or (b["date"] == today.isoformat() and closed)]


def fetcher_for(instrument, env=None, yahoo=None):
    """A callable(since) for the instrument's source, or a SourceError."""
    env = os.environ if env is None else env
    source = instrument["source"]
    symbol = instrument["source_symbol"]
    if source == "binance":
        return lambda since=None: fetch_binance_daily(symbol, since)
    if source == "nasdaq":
        return lambda since=None: fetch_nasdaq_daily(symbol, since)
    if source == "yahoo":
        client = yahoo or YahooClient()
        return lambda since=None: client.fetch(symbol, since)
    if source == "alphavantage":
        key = env.get("ALPHAVANTAGE_KEY")
        return lambda since=None: fetch_alphavantage_daily(symbol, key, since)
    if source == "euronext":
        return lambda since=None: fetch_euronext_daily(symbol, since)
    raise SourceError(f"{instrument['symbol']}: unknown source {source!r}")


# ---------------------------------------------------------------------------
# Update
# ---------------------------------------------------------------------------

REFETCH_DAYS = 3   # as-traded sources: re-read the newest few stored days so a revision lands
ADJUSTED_SOURCES = ("nasdaq", "yahoo", "euronext")   # serve the whole history adjusted to the day of the call: always refetched whole
WINDOW_SOURCES = ("euronext",)   # ... but only a window of it: the stored bars older than the answer are joined at its oldest days
SEAM_BARS = 5                # the oldest answered days that must agree on the join factor ...
SEAM_TOLERANCE = 0.001       # ... within 0.1% (a revision of one bar is not an adjustment) ...
SEAM_THRESHOLD = 0.0005      # ... and sit this far from 1 for the older bars to be rescaled (a 0.7% capital return counts, a rounding does not)
RESCALE_MIN_OVERLAP = 3      # overlapping bars needed to call a rescale
RESCALE_TOLERANCE = 0.01     # the overlap's ratios must agree within 1% ...
RESCALE_THRESHOLD = 0.05     # ... and sit at least 5% away from 1
FULL_HISTORY_MIN_BARS = 250  # a full answer must hold at least a year before older stored bars are dropped after a rescale


def detect_rescale(conn, instrument_id, bars):
    """
    The common ratio stored close / fetched close over the bars that are
    already stored, when they all agree and it is not 1: the source has put
    its history on a new basis (a split, an adjustment). None otherwise.
    """
    ratios = []
    for bar in bars:
        row = conn.execute("SELECT close FROM bars WHERE instrument_id = ? AND date = ?", (instrument_id, bar["date"])).fetchone()
        if row and row["close"] and float(bar["close"]) > 0:
            ratios.append(float(row["close"]) / float(bar["close"]))
    if len(ratios) < RESCALE_MIN_OVERLAP:
        return None
    if max(ratios) / min(ratios) - 1 > RESCALE_TOLERANCE:
        return None
    ratio = sum(ratios) / len(ratios)
    return None if abs(ratio - 1) < RESCALE_THRESHOLD else ratio


def seam_ratio(conn, instrument_id, bars):
    """
    For a window source: the factor stored close / fetched close at the
    answer's oldest SEAM_BARS stored days, when they agree and it is not 1.
    The source has adjusted the days before some event (a split, a capital
    return), and the stored bars older than its window - which it no longer
    serves - must take the same factor, or the join becomes a fake return.
    """
    ratios = []
    for bar in sorted(bars, key=lambda b: b["date"]):
        row = conn.execute("SELECT close FROM bars WHERE instrument_id = ? AND date = ?", (instrument_id, bar["date"])).fetchone()
        if row and row["close"] and float(bar["close"]) > 0:
            ratios.append(float(row["close"]) / float(bar["close"]))
        if len(ratios) == SEAM_BARS:
            break
    if len(ratios) < SEAM_BARS or max(ratios) / min(ratios) - 1 > SEAM_TOLERANCE:
        return None
    ratio = sum(ratios) / len(ratios)
    return None if abs(ratio - 1) < SEAM_THRESHOLD else ratio


def update_instrument(conn, instrument, fetch, refetch_days=REFETCH_DAYS, now=None, full=False):
    """
    Update of one instrument. An as-traded source (Binance, Alpha Vantage)
    is read from a few days before the newest stored bar, so a revision
    lands; an adjusted source (Nasdaq, Yahoo) is read whole every time,
    because a split rescales everything it serves. When the overlap shows
    one common rescale, the history is rewritten in place - an as-traded
    source is then refetched whole first - and, when the full answer covers
    at least a year, the stored bars older than the answer are put on the
    new basis with the same factor, so the store ends on one scale and its
    first bar stays. `full=True` forces the whole history.
    Returns a summary dict; no exception escapes, it is recorded instead.
    """
    started = time.time()
    last = last_bar_date(conn, instrument["id"])
    adjusted = instrument["source"] in ADJUSTED_SOURCES
    since = None
    if last and not full and not adjusted:
        since = (date.fromisoformat(last) - timedelta(days=refetch_days)).isoformat()
    summary = {"symbol": instrument["symbol"], "market": instrument["market"], "source": instrument["source"],
               "since": since, "full": since is None, "fetched": 0, "inserted": 0, "updated": 0,
               "rescaled_by": None, "rescaled_older": 0, "error": None}
    try:
        bars = fetch(since)
        ratio = detect_rescale(conn, instrument["id"], bars)
        if ratio is not None and since is not None:
            # the newest bars moved by one common factor: the source's whole
            # history is on a new basis, so take all of it
            bars = fetch(None)
            since = None
            summary.update({"since": None, "full": True})
        if ratio is None and instrument["source"] in WINDOW_SOURCES and bars:
            # a window source adjusted only the days before an event: the join to the older stored bars moved
            ratio = seam_ratio(conn, instrument["id"], bars)
        summary["rescaled_by"] = ratio
        summary["fetched"] = len(bars)
        inserted, updated = upsert_bars(conn, instrument["id"], bars, fetched_at=iso(now or utc_now()))
        summary.update({"inserted": inserted, "updated": updated})
        if ratio is not None and since is None and len(bars) >= FULL_HISTORY_MIN_BARS:
            # the stored bars older than the answer are still on the old
            # basis: put them on the new one with the same factor. A uniform
            # factor leaves every log return - and so every bin the game cut
            # from them - unchanged, and the store's first bar stays where it
            # was, which is what keeps the game's history stable.
            first = min(b["date"] for b in bars)
            summary["rescaled_older"] = conn.execute(
                "UPDATE bars SET open = open / ?, high = high / ?, low = low / ?, close = close / ?, fetched_at = ? "
                "WHERE instrument_id = ? AND date < ?",
                (ratio, ratio, ratio, ratio, iso(now or utc_now()), instrument["id"], first)).rowcount
            conn.commit()
    except SourceError as exc:
        summary["error"] = str(exc)
    except Exception as exc:  # a malformed payload, an odd date: recorded, never fatal for the run
        summary["error"] = f"{type(exc).__name__}: {exc}"
    summary["first"] = conn.execute("SELECT MIN(date) FROM bars WHERE instrument_id = ?", (instrument["id"],)).fetchone()[0]
    summary["last"] = last_bar_date(conn, instrument["id"])
    summary["seconds"] = round(time.time() - started, 1)
    return summary


def update_all(conn, market=None, env=None, log=print, full=False):
    """Updates every active instrument (of one market, if given); one Yahoo session for the run."""
    yahoo = YahooClient()
    summaries = []
    for instrument in instruments(conn, market):
        if is_period_game(instrument["market"]):
            continue   # a week game's instruments carry no bars of their own
        try:
            fetch = fetcher_for(instrument, env=env, yahoo=yahoo)
        except SourceError as exc:
            summaries.append({"symbol": instrument["symbol"], "market": instrument["market"], "source": instrument["source"],
                              "error": str(exc), "fetched": 0, "inserted": 0, "updated": 0,
                              "first": None, "last": last_bar_date(conn, instrument["id"])})
            log(f"{instrument['symbol']}: {exc}")
            continue
        summary = update_instrument(conn, instrument, fetch, full=full)
        summaries.append(summary)
        if summary["error"]:
            log(f"{instrument['symbol']} ({instrument['source']}): FAILED - {summary['error']} (stored through {summary['last']})")
        else:
            scope = "the whole history" if summary["full"] else f"since {summary['since']}"
            note = ""
            if summary["rescaled_by"] is not None:
                note = (f" | HISTORY RESCALED by x{1 / summary['rescaled_by']:.4g} (a split or an adjustment) and rewritten"
                        + (f", {summary['rescaled_older']} older bar(s) put on the new basis" if summary["rescaled_older"] else ""))
            log(f"{instrument['symbol']} ({instrument['source']}): {summary['fetched']} bar(s) fetched, {scope}, "
                f"{summary['inserted']} new, {summary['updated']} revised; stored {summary['first']} .. {summary['last']} ({summary['seconds']}s){note}")
    if market in (None, "shares"):
        update_dividends(conn, log=log)      # after the bars, which say what is already in the prices; a failure is logged, never counted
    return summaries


# ---------------------------------------------------------------------------
# Dividends (the shares; decided 2026-12-23)
# ---------------------------------------------------------------------------

# The share bars are price-only: neither Yahoo's close nor Euronext's "adjusted" download takes an ordinary dividend out
# of the older prices, so the drop on the ex-date is in every return. The dividends are stored next to the bars; the
# paper books credit them (MarketSettle.Costs.dividend) and the paper trader's stop is read without the drop
# (MarketTrader.trade). The game's returns and bins stay cut from the prices. Euronext's download has no dividends; the
# daily chart of the share's Yahoo listing (history_symbol, already read for the hourly prices) carries them.
# A dated break: only an ex-date from DIVIDENDS_FROM on counts in a book or a stop. The books before it, and the rows the
# plan picked from them, stay as they were shown; the older dividends are stored but not credited.
DIVIDENDS_FROM = "2026-12-28"
DIVIDEND_LOOKBACK_DAYS = 400     # a daily update reads this far back, and always every ex-date that counts (DIVIDENDS_FROM)
# Yahoo turns Shell's dollar dividend into euro at the rate of the day it is asked, so every answer differs a little. The
# first reading, on the ex-date's evening, is nearest what a holder is paid: a stored amount is replaced only by one more
# than this share away from it (a split, a correction).
DIVIDEND_REVISION = 0.10
DIVIDEND_MOVED_DAYS = 10         # a stored ex-date the source no longer lists, this close to one it does list, was moved there


def fetch_dividends(listing, since, now=None, http=None):
    """
    A Yahoo listing's dividends since a date: ([{ex_date, amount}], {date:
    close}, currency), oldest first. The closes of the same answer say
    whether the stored bars hold the drop (dividend_in_prices).
    """
    now = now or utc_now()
    http = http or functools.partial(http_json, headers={"User-Agent": "Mozilla/5.0"}, timeout=10, retries=2)
    query = urllib.parse.urlencode({"interval": "1d", "events": "div", "period2": int(now.timestamp()),
                                    "period1": int(datetime.fromisoformat(since).replace(tzinfo=timezone.utc).timestamp())})
    payload = http(YAHOO_CHART.format(symbol=urllib.parse.quote(listing)) + "?" + query)
    prices = {b["date"]: b["close"] for b in parse_yahoo_chart(payload)}
    result = payload["chart"]["result"][0]
    from zoneinfo import ZoneInfo
    zone = ZoneInfo((result.get("meta") or {}).get("exchangeTimezoneName") or EURONEXT_ZONE)
    found = {}
    for event in ((result.get("events") or {}).get("dividends") or {}).values():
        amount = float(event["amount"])
        if math.isfinite(amount) and amount > 0:
            found[datetime.fromtimestamp(int(event["date"]), tz=zone).date().isoformat()] = amount
    return [{"ex_date": d, "amount": found[d]} for d in sorted(found)], prices, (result.get("meta") or {}).get("currency")


def dividend_in_prices(stored, listed, ex_date, amount):
    """
    Whether the stored closes already have the dividend taken out of the days
    before its ex-date: the ratio stored / listed close (Yahoo's keeps the
    drop) then changes across the ex-date by the dividend's share of the
    price. None when a side of the ex-date has no day in both.
    """
    common = sorted(d for d in stored if listed.get(d) and stored[d] > 0)
    before, after = [d for d in common if d < ex_date], [d for d in common if d >= ex_date]
    if not before or not after:
        return None
    b, a = before[-1], after[0]
    step = (stored[b] / listed[b]) / (stored[a] / listed[a])
    return abs(step - (1.0 - amount / listed[b])) < abs(step - 1.0)


def upsert_dividends(conn, instrument_id, rows, currency, source, fetched_at=None):
    """
    Writes dividends ({ex_date, amount, in_prices}); one with the same values is left alone, in_prices None keeps the stored
    flag, an amount within DIVIDEND_REVISION of the stored one keeps the stored one. Returns (inserted, updated).
    """
    stamp = fetched_at or iso(utc_now())
    inserted = updated = 0
    for row in rows:
        old = conn.execute("SELECT amount, currency, source, in_prices FROM dividends WHERE instrument_id = ? AND ex_date = ?",
                           (instrument_id, row["ex_date"])).fetchone()
        flag = row.get("in_prices")
        amount = float(row["amount"])
        if old is not None and abs(amount / old["amount"] - 1.0) <= DIVIDEND_REVISION:
            amount = old["amount"]
        values = (amount, currency, source, int(flag) if flag is not None else (old["in_prices"] if old else 0))
        if old is None:
            conn.execute("INSERT INTO dividends (amount, currency, source, in_prices, fetched_at, instrument_id, ex_date) VALUES (?, ?, ?, ?, ?, ?, ?)",
                         (*values, stamp, instrument_id, row["ex_date"]))
            inserted += 1
        elif tuple(old) != values:
            conn.execute("UPDATE dividends SET amount = ?, currency = ?, source = ?, in_prices = ?, fetched_at = ? WHERE instrument_id = ? AND ex_date = ?",
                         (*values, stamp, instrument_id, row["ex_date"]))
            updated += 1
    conn.commit()
    return inserted, updated


def update_dividends(conn, now=None, http=None, log=print):
    """
    Brings the shares' dividends up to date: the whole history the first
    time, then the last DIVIDEND_LOOKBACK_DAYS (never less than back to
    DIVIDENDS_FROM, so a split re-bases every amount that counts). Never
    raises: a share whose dividends cannot be read keeps the stored ones and
    the log says so. Returns {symbol: {listed, inserted, updated, error}}.
    """
    now = now or utc_now()
    out, unreachable = {}, None
    for member in instruments(conn, "shares"):
        listing = history_symbol("shares", member["symbol"])
        if not listing:
            continue
        summary = out[member["symbol"]] = {"listed": 0, "inserted": 0, "updated": 0, "error": None}
        try:
            stored = [r[0] for r in conn.execute("SELECT ex_date FROM dividends WHERE instrument_id = ? ORDER BY ex_date", (member["id"],))]
            if unreachable:
                raise SourceError(f"skipped, the source was unreachable for {unreachable}")
            since = min((now.date() - timedelta(days=DIVIDEND_LOOKBACK_DAYS)).isoformat(), DIVIDENDS_FROM) if stored else HISTORY_FROM
            rows, listed, currency = fetch_dividends(listing, since, now=now, http=http)
            if currency != member["quote"]:
                raise SourceError(f"{listing} answers in {currency}, the bars are in {member['quote']}")
            bars = dict(zip(*closes(conn, member["id"])))
            for row in rows:
                row["in_prices"] = dividend_in_prices(bars, listed, row["ex_date"], row["amount"])
            summary["inserted"], summary["updated"] = upsert_dividends(conn, member["id"], rows, currency, "yahoo", fetched_at=iso(now))
            summary["listed"] = len(rows)
            days = [date.fromisoformat(r["ex_date"]) for r in rows]
            for gone in [d for d in stored if d >= since and d not in {r["ex_date"] for r in rows}]:
                moved = any(abs((d - date.fromisoformat(gone)).days) <= DIVIDEND_MOVED_DAYS for d in days)
                if moved:
                    conn.execute("DELETE FROM dividends WHERE instrument_id = ? AND ex_date = ?", (member["id"], gone))
                    conn.commit()
                log(f"{member['symbol']}: the dividend of {gone} is no longer listed - {'its ex-date was moved' if moved else 'kept as stored'}")
        except Exception as exc:       # never fatal for the run: the books use what is stored
            summary["error"] = str(exc) if isinstance(exc, SourceError) else f"{type(exc).__name__}: {exc}"
            if isinstance(exc, SourceError) and not unreachable and "HTTP 4" not in str(exc) and "answers in" not in str(exc):
                unreachable = member["symbol"]
            kept = conn.execute("SELECT COUNT(*) FROM dividends WHERE instrument_id = ?", (member["id"],)).fetchone()[0]
            log(f"{member['symbol']}: dividends not read - {summary['error']}; the {kept} stored one(s) are kept")
    read = [s for s in out.values() if not s["error"]]
    if out:
        log(f"shares: dividends read for {len(read)} of {len(out)}, {sum(s['inserted'] for s in read)} new, {sum(s['updated'] for s in read)} revised")
    return out


def dividends(conn, instrument_id, since=None):
    """
    {ex-date: gross amount per share} of the instrument's stored dividends
    that count: from DIVIDENDS_FROM (`since`) on and not yet in the prices.
    {} for a store from before the table (a read-only replay of one).
    """
    try:
        rows = conn.execute("SELECT ex_date, amount FROM dividends WHERE instrument_id = ? AND ex_date >= ? AND in_prices = 0 ORDER BY ex_date",
                            (instrument_id, DIVIDENDS_FROM if since is None else since)).fetchall()
    except sqlite3.OperationalError:
        return {}
    return {r[0]: float(r[1]) for r in rows}


def payments_in_prices(conn, instrument_id):
    """
    {ex-date: gross amount per share} of the stored special payments the
    share's source has taken out of its older daily bars (in_prices 1),
    whatever their date: what puts another source's as-traded prices from
    before them on the bars' basis (MarketTrader.Prices).
    """
    try:
        rows = conn.execute("SELECT ex_date, amount FROM dividends WHERE instrument_id = ? AND in_prices = 1 ORDER BY ex_date", (instrument_id,)).fetchall()
    except sqlite3.OperationalError:
        return {}
    return {r[0]: float(r[1]) for r in rows}


def dividend_between(table, after, upto):
    """The gross dividend per share of a position held from `after` over to `upto`: every ex-date later than `after`, up to and including `upto`."""
    return sum(amount for ex_date, amount in table.items() if after < ex_date <= upto) if table else 0.0


HISTORY_FROM = "2016-01-01"     # the back-build's start: the Yahoo history of the five Euronext shares begins 2016-01-04
BACK_BUILD_TOLERANCE = 0.005    # the oldest stored days must give one join factor within 0.5%


def fetch_history(history_symbol, now=None, http=http_json, yahoo=None):
    """
    A share's Yahoo history since HISTORY_FROM for the one-time back-build.
    The plain chart call first (it answered without the crumb on 31 Oct
    2026); the cookie-and-crumb client when that is refused.
    """
    now = now or utc_now()
    query = urllib.parse.urlencode({"interval": "1d", "period1": int(datetime.fromisoformat(HISTORY_FROM).replace(tzinfo=timezone.utc).timestamp()),
                                    "period2": int(now.timestamp())})
    try:
        bars = parse_yahoo_chart(http(YAHOO_CHART.format(symbol=urllib.parse.quote(history_symbol)) + "?" + query))
    except SourceError:
        bars = (yahoo or YahooClient()).fetch(history_symbol, since=HISTORY_FROM, now=now)
    return [b for b in bars if b["date"] < now.date().isoformat()]


def back_build_history(conn, instrument, history, now=None):
    """
    The one-time back-build of a window source's instrument (Euronext keeps
    about two years): the bars of `history` older than the stored first bar
    are inserted, scaled by the factor stored close / history close at the
    oldest SEAM_BARS days both have, so the join is no fake return (Euronext
    adjusts for some events Yahoo's close does not: ING's of 7 Jan 2026 is
    0.7%). Refused - nothing written - when the store is empty (update from
    Euronext first) or the oldest days disagree on the factor (another
    listing, a bad answer). Run again, it adds nothing.
    Returns {"symbol", "inserted", "factor", "first", "joined_at"}.
    """
    first = conn.execute("SELECT MIN(date) FROM bars WHERE instrument_id = ?", (instrument["id"],)).fetchone()[0]
    if first is None:
        raise ValueError(f"{instrument['symbol']}: no stored bars - run --update first, the back-build joins onto them")
    by_date = {b["date"]: b for b in history}
    ratios, joined = [], []
    for row in conn.execute("SELECT date, close FROM bars WHERE instrument_id = ? ORDER BY date", (instrument["id"],)):
        bar = by_date.get(row["date"])
        if bar and bar["close"] > 0:
            ratios.append(row["close"] / bar["close"])
            joined.append(row["date"])
        if len(ratios) == SEAM_BARS:
            break
    if len(ratios) < SEAM_BARS:
        raise ValueError(f"{instrument['symbol']}: the history shares only {len(ratios)} of the oldest stored days - no join")
    if max(ratios) / min(ratios) - 1 > BACK_BUILD_TOLERANCE:
        raise ValueError(f"{instrument['symbol']}: the join factors disagree ({min(ratios):.4f} .. {max(ratios):.4f}) - another listing?")
    factor = sum(ratios) / len(ratios)
    older = [{"date": b["date"], "open": b["open"] * factor, "high": b["high"] * factor, "low": b["low"] * factor,
              "close": b["close"] * factor, "volume": b["volume"]} for b in history if b["date"] < first]
    inserted, _ = upsert_bars(conn, instrument["id"], older, fetched_at=iso(now or utc_now()))
    return {"symbol": instrument["symbol"], "inserted": inserted, "factor": factor,
            "first": conn.execute("SELECT MIN(date) FROM bars WHERE instrument_id = ?", (instrument["id"],)).fetchone()[0],
            "joined_at": joined[0]}


# ---------------------------------------------------------------------------
# Integrity
# ---------------------------------------------------------------------------

JUMP_LOG_RETURN = 0.35   # |log return| beyond which a day counts as a jump (a 2:1 split seam is 0.69)


def sessions_between(market, first, last, closed=None):
    """
    The game days strictly between two dates that should have a bar, oldest
    first: every calendar day for crypto, for shares every weekday Euronext
    is open. closed: its closed weekdays as ISO dates; None takes
    MarketGame.EURONEXT_CLOSED (read here and not at the top of the file,
    for MarketGame imports this module).
    """
    crypto = base_market(market) == "crypto"
    if closed is None and not crypto:
        try:
            from src.MarketGame import EURONEXT_CLOSED as closed
        except ImportError:
            from MarketGame import EURONEXT_CLOSED as closed
    days = (first + timedelta(days=i) for i in range(1, (last - first).days))
    return [d.isoformat() for d in days if crypto or (d.weekday() < 5 and d.isoformat() not in closed)]


def missing_sessions(conn, market, closed=None):
    """
    {date: [symbols]}: the sessions some active instrument of the market has
    no bar for, between the first and the last day all of them have one. The
    game is cut from the days every instrument has (aligned_returns), so such
    a day is gone for all of them and the next day's return covers both. A
    source that is only behind on the newest day is not in it.
    """
    bars = {m["symbol"]: set(closes(conn, m["id"])[0]) for m in instruments(conn, market)}
    common = set.intersection(*bars.values()) if bars else set()
    if not common:
        return {}
    due = sessions_between(market, date.fromisoformat(min(common)), date.fromisoformat(max(common)), closed)
    lacking = {day: [symbol for symbol, have in bars.items() if day not in have] for day in due}
    return {day: symbols for day, symbols in lacking.items() if symbols}


def check_bars(conn, instrument, today=None, closed=None):
    """
    Gaps, bad prices and staleness for one instrument. A gap is a hole with a
    session in it (sessions_between), `days` the sessions missing: any
    calendar day for crypto, for shares a weekday Euronext was open. Until
    2026-12-28 a share's hole counted from five calendar days on, a rule made
    for the American calendar: it named every Easter and Christmas and never
    one to three sessions that were really missing. An unannounced closure of
    the exchange reads as a gap of every share.
    """
    rows = conn.execute("SELECT date, open, high, low, close FROM bars WHERE instrument_id = ? ORDER BY date",
                        (instrument["id"],)).fetchall()
    today = today or utc_now().date()
    report = {"symbol": instrument["symbol"], "rows": len(rows), "first": None, "last": None,
              "gaps": [], "bad_prices": 0, "jumps": 0, "stale_days": None}
    if not rows:
        return report
    previous = None
    previous_close = None
    for row in rows:
        day = date.fromisoformat(row["date"])
        values = [row["open"], row["high"], row["low"], row["close"]]
        if any(v is None or not math.isfinite(v) or v <= 0 for v in values) or row["high"] < row["low"]:
            report["bad_prices"] += 1
        missing = len(sessions_between(instrument["market"], previous, day, closed)) if previous is not None else 0
        if missing:
            report["gaps"].append({"from": previous.isoformat(), "to": day.isoformat(), "days": missing})
        # a close-to-close move beyond JUMP_LOG_RETURN: for a share almost
        # always a price-scale seam (a split the store did not follow), for
        # crypto a rare real day - counted, so --check shows it either way
        if previous_close and row["close"] and row["close"] > 0 and previous_close > 0 \
                and abs(math.log(row["close"] / previous_close)) > JUMP_LOG_RETURN:
            report["jumps"] += 1
        previous = day
        previous_close = row["close"]
    report["first"], report["last"] = rows[0]["date"], rows[-1]["date"]
    report["stale_days"] = (today - date.fromisoformat(rows[-1]["date"])).days
    return report


# ---------------------------------------------------------------------------
# Series for the models (phase M2 builds the game on these)
# ---------------------------------------------------------------------------

def closes(conn, instrument_id):
    rows = conn.execute("SELECT date, close FROM bars WHERE instrument_id = ? ORDER BY date", (instrument_id,)).fetchall()
    return [r["date"] for r in rows], [float(r["close"]) for r in rows]


def log_returns(dates, values):
    """Daily log returns; the first date drops out."""
    out = [math.log(values[i] / values[i - 1]) for i in range(1, len(values))]
    return dates[1:], out


def aligned_returns(conn, market):
    """
    The market's instruments as one table: dates on which EVERY active
    instrument has a bar (a share missing a session drops that day for all),
    the matrix of log returns (days x instruments, position order) and the
    symbols. This is the sequence the positional game is cut from.
    """
    members = instruments(conn, market)
    if not members:
        return [], [], []
    series = {}
    common = None
    for member in members:
        dates, values = closes(conn, member["id"])
        series[member["id"]] = dict(zip(dates, values))
        common = set(dates) if common is None else common & set(dates)
    days = sorted(common or [])
    matrix = []
    for i in range(1, len(days)):
        row = []
        for member in members:
            s = series[member["id"]]
            row.append(math.log(s[days[i]] / s[days[i - 1]]))
        matrix.append(row)
    return days[1:], matrix, [m["symbol"] for m in members]


def status(conn, today=None):
    """One line per instrument for the CLI and, later, the page."""
    lines = []
    for instrument in instruments(conn, active_only=False):
        if is_period_game(instrument["market"]):
            continue   # derived from the base market's bars: nothing of its own to report
        report = check_bars(conn, instrument, today=today)
        gap_text = f"{len(report['gaps'])} gap(s)" if report["gaps"] else "no gaps"
        lines.append(f"{instrument['market']:7s} {instrument['symbol']:5s} pos {instrument['position']} via {instrument['source']:12s} "
                     f"{report['rows']:6d} bars {report['first'] or '-'} .. {report['last'] or '-'} | {gap_text}, "
                     f"{report['bad_prices']} bad price(s), {report['jumps']} jump(s), stale {report['stale_days']} day(s)"
                     + ("" if instrument["active"] else " [inactive]"))
    return lines


# ---------------------------------------------------------------------------
# Self-check (no network)
# ---------------------------------------------------------------------------

def _self_check():
    conn = connect(":memory:")

    # 1. The frozen universe: installed once, never changed.
    added, conflicts = install_universe(conn)
    assert len(added) == len(DEFAULT_UNIVERSE) == 30 and conflicts == [], (added, conflicts)
    shares = instruments(conn, "shares")
    assert [i["symbol"] for i in shares] == ["SHELL", "INGA", "ABI", "KBC", "UCB"] and {i["quote"] for i in shares} == {"EUR"}
    assert all(i["added_on"] == utc_now().date().isoformat() for i in shares + instruments(conn, "sharesweek")), "the shares join on their install day"
    assert history_symbol("sharesweek", "KBC") == "KBC.BR" and history_symbol("crypto", "BTC") is None
    # the week games: their own instrument rows, bars through the base market's row
    week_btc = instruments(conn, "cryptoweek")[0]
    assert week_btc["symbol"] == "BTC" and week_btc["added_on"] == WEEK_KICKOFF and week_btc["id"] != instruments(conn, "crypto")[0]["id"]
    assert base_instrument_id(conn, week_btc) == instruments(conn, "crypto")[0]["id"] and base_instrument_id(conn, instruments(conn, "crypto")[0]) == instruments(conn, "crypto")[0]["id"]
    assert base_market("sharesweek") == "shares" and base_market("shares") == "shares" and is_week_game("cryptoweek") and not is_week_game("crypto")
    # the month games (18 Nov 2026): instruments of their own on the base market's bars, a period game but not a week game
    month_btc = instruments(conn, "cryptomonth")[0]
    assert month_btc["symbol"] == "BTC" and month_btc["added_on"] == MONTH_KICKOFF and month_btc["id"] not in (week_btc["id"], instruments(conn, "crypto")[0]["id"])
    assert base_instrument_id(conn, month_btc) == instruments(conn, "crypto")[0]["id"] and len(instruments(conn, "sharesmonth")) == 5
    assert base_market("sharesmonth") == "shares" and is_month_game("cryptomonth") and not is_week_game("cryptomonth") and not is_month_game("cryptoweek")
    assert is_period_game("cryptomonth") and is_period_game("sharesweek") and not is_period_game("shares")
    assert install_universe(conn) == ([], [])
    conn.execute("UPDATE instruments SET name = 'renamed' WHERE symbol = 'BTC'")
    assert install_universe(conn) == ([], []) and conn.execute("SELECT name FROM instruments WHERE symbol = 'BTC'").fetchone()[0] == "renamed"
    crypto = instruments(conn, "crypto")
    assert [i["symbol"] for i in crypto] == ["BTC", "ETH", "BNB", "XRP", "SOL"] and [i["position"] for i in crypto] == [0, 1, 2, 3, 4]
    assert all(i["added_on"] == KICKOFF for i in crypto)
    # a later window: its own date, never the kickoff's; a taken slot is a conflict, not silence
    later = [{"market": "crypto", "symbol": "ADA", "name": "Cardano", "source": "binance", "source_symbol": "ADAUSDT", "quote": "USDT", "position": 4},
             {"market": "crypto", "symbol": "DOGE", "name": "Dogecoin", "source": "binance", "source_symbol": "DOGEUSDT", "quote": "USDT", "position": 5},
             {"market": "crypto", "symbol": "SOL", "name": "Solana", "source": "binance", "source_symbol": "SOLUSDT", "quote": "USDT", "position": 6}]
    added, conflicts = install_universe(conn, later, added_on="2027-01-04")
    assert added == ["DOGE"] and len(conflicts) == 2 and "held by SOL" in conflicts[0] and "position 4, not 6" in conflicts[1], (added, conflicts)
    assert conn.execute("SELECT added_on FROM instruments WHERE symbol = 'DOGE'").fetchone()[0] == "2027-01-04"
    conn.execute("DELETE FROM instruments WHERE symbol = 'DOGE'")
    print("frozen universe: 10 instruments installed once, positions fixed, re-install changes nothing; a later entry keeps its own date, a taken slot is reported")

    # 2. Binance klines: parsed, the open candle skipped, dates in UTC.
    now = datetime(2026, 9, 30, 16, 0, tzinfo=timezone.utc)
    day = lambda d: int(datetime(2026, 9, d, tzinfo=timezone.utc).timestamp() * 1000)
    rows = [[day(28), "1", "2", "0.5", "1.5", "10", day(29) - 1, "x", 1, "x", "x", "0"],
            [day(29), "1.5", "2", "1", "1.2", "11", day(30) - 1, "x", 1, "x", "x", "0"],
            [day(30), "1.2", "1.3", "1.1", "1.25", "5", day(30) + 86_400_000 - 1, "x", 1, "x", "x", "0"]]
    bars = parse_binance_klines(rows, int(now.timestamp() * 1000))
    assert [b["date"] for b in bars] == ["2026-09-28", "2026-09-29"], bars
    assert bars[1]["close"] == 1.2 and bars[0]["volume"] == 10.0
    # pagination: a fake endpoint serving 1000 then 2 rows
    served = []
    def fake_http(url):
        start = int(urllib.parse.parse_qs(urllib.parse.urlparse(url).query)["startTime"][0])
        served.append(start)
        first = 0 if start == 0 else start
        count = 1000 if start == 0 else 2
        base = day(1) - 1005 * 86_400_000 if start == 0 else first
        return [[base + i * 86_400_000, "1", "1", "1", "1", "1", base + (i + 1) * 86_400_000 - 1, "x", 1, "x", "x", "0"] for i in range(count)]
    fetched = fetch_binance_daily("BTCUSDT", now=now, http=fake_http)
    assert len(served) == 2 and served[1] == fake_http.__defaults__ is None or served[1] > served[0]
    assert len(fetched) == 1002
    print("binance: open candle skipped, UTC dates, pagination follows the last close time")

    # 3. Upsert: idempotent, revisions counted, incremental since = last - 3 days.
    btc = crypto[0]
    inserted, updated = upsert_bars(conn, btc["id"], bars, fetched_at="t0")
    assert (inserted, updated) == (2, 0)
    assert upsert_bars(conn, btc["id"], bars, fetched_at="t1") == (0, 0)
    revised = [dict(bars[1], close=1.21)]
    assert upsert_bars(conn, btc["id"], revised, fetched_at="t2") == (0, 1)
    assert conn.execute("SELECT close, fetched_at FROM bars WHERE instrument_id = ? AND date = '2026-09-29'", (btc["id"],)).fetchone()[:] == (1.21, "t2")
    asked = []
    def fake_fetch(since=None):
        asked.append(since)
        return [{"date": "2026-09-30", "open": 1, "high": 1, "low": 1, "close": 1.3, "volume": 1}]
    summary = update_instrument(conn, btc, fake_fetch, now=now)
    assert asked == ["2026-09-26"] and summary["inserted"] == 1 and summary["last"] == "2026-09-30" and summary["error"] is None
    failing = update_instrument(conn, btc, lambda since=None: (_ for _ in ()).throw(SourceError("429")), now=now)
    assert failing["error"] == "429" and failing["last"] == "2026-09-30"
    odd = update_instrument(conn, btc, lambda since=None: (_ for _ in ()).throw(KeyError("close")), now=now)
    assert odd["error"].startswith("KeyError") and odd["last"] == "2026-09-30", odd
    print("store: upsert idempotent, revisions land, incremental fetch starts 3 days before the newest bar, any failure is recorded, none escapes")

    # 3b. A split: the source rescales its whole history. On an as-traded
    #     source the overlap's common ratio escalates to a full refetch; on an
    #     adjusted source every update is a full refetch anyway. Either way
    #     the stored series ends on one scale, with no fake -ln(k) return, and
    #     after a rescale the bars older than the answer are dropped.
    xrp = crypto[3]
    days300 = [(date(2025, 12, 1) + timedelta(days=i)).isoformat() for i in range(300)]
    old_scale = [{"date": d, "open": 200, "high": 201, "low": 199, "close": 200.0, "volume": 1} for d in days300]
    upsert_bars(conn, xrp["id"], [{"date": "2025-11-01", "open": 200, "high": 201, "low": 199, "close": 200.0, "volume": 1}] + old_scale, fetched_at="t")
    new_scale = [dict(b, open=100, high=100.5, low=99.5, close=100.0) for b in old_scale] + \
                [{"date": "2026-09-27", "open": 100, "high": 100.5, "low": 99.5, "close": 100.0, "volume": 1}]
    asked = []
    def split_source(since=None):
        asked.append(since)
        return [b for b in new_scale if since is None or b["date"] >= since]
    summary = update_instrument(conn, xrp, split_source, now=now)
    assert asked == ["2026-09-23", None] and summary["full"] and abs(summary["rescaled_by"] - 2.0) < 1e-9, (asked, summary)
    assert summary["rescaled_older"] == 1 and last_bar_date(conn, xrp["id"]) == "2026-09-27"
    dates_x, closes_x = closes(conn, xrp["id"])
    assert dates_x[0] == "2025-11-01" and set(closes_x) == {100.0}, "the older bar is kept, on the new basis"
    _, returns_x = log_returns(dates_x, closes_x)
    assert max(abs(r) for r in returns_x) < 1e-12, "no fake split return may remain"
    assert check_bars(conn, xrp, today=date(2026, 9, 28))["jumps"] == 0
    # the adjusted path: an instrument on euronext is always read whole
    msft = instruments(conn, "shares")[2]
    upsert_bars(conn, msft["id"], old_scale[:5], fetched_at="t")
    asked.clear()
    summary = update_instrument(conn, msft, split_source, now=now)
    assert asked == [None] and summary["full"] and summary["rescaled_by"] is not None
    # a small revision is not a rescale, and a seam left behind would show as a jump
    assert detect_rescale(conn, msft["id"], [dict(new_scale[0], close=100.4)]) is None
    upsert_bars(conn, msft["id"], [{"date": "2026-09-28", "open": 50, "high": 50, "low": 50, "close": 50.0, "volume": 1}], fetched_at="t")
    assert check_bars(conn, msft, today=date(2026, 9, 29))["jumps"] == 1
    conn.execute("DELETE FROM bars WHERE instrument_id IN (?, ?)", (xrp["id"], msft["id"]))
    conn.commit()
    print("split: a common rescale of the overlap rewrites the whole history on one scale, puts older bars on the new basis, and a seam shows as a jump")

    # 3c. HTTP failures that urllib does not wrap become source errors too.
    class Broken:
        def open(self, request, timeout=None):
            raise http.client.IncompleteRead(b"partial")
    try:
        http_get("https://example.invalid/x", opener=Broken(), retries=2, backoff=0)
        raise AssertionError("IncompleteRead escaped")
    except SourceError:
        pass
    class Garbage:
        def open(self, request, timeout=None):
            class R:
                def __enter__(self): return self
                def __exit__(self, *a): return False
                def read(self): return b"\x80abc"
            return R()
    try:
        http_json("https://example.invalid/x", opener=Garbage(), retries=1, backoff=0)
        raise AssertionError("undecodable body accepted")
    except SourceError:
        pass
    print("http: truncated responses and undecodable bodies are source errors, not crashes")

    # 4. Yahoo chart parsing: exchange-local dates, a None session skipped, the running session dropped.
    ny = [datetime(2026, 9, d, 13, 30, tzinfo=timezone.utc) for d in (25, 28, 29, 30)]
    payload = {"chart": {"result": [{"meta": {"exchangeTimezoneName": "America/New_York"},
                                      "timestamp": [int(t.timestamp()) for t in ny],
                                      "indicators": {"quote": [{"open": [10, None, 11, 12], "high": [11, None, 12, 13], "low": [9, None, 10, 11],
                                                                "close": [10.5, None, 11.5, 12.5], "volume": [100, None, 110, 120]}]}}],
                         "error": None}}
    ybars = parse_yahoo_chart(payload)
    assert [b["date"] for b in ybars] == ["2026-09-25", "2026-09-29", "2026-09-30"], ybars
    client = YahooClient(http=lambda url: b"abc123crumb" if "getcrumb" in url else (b"" if "fc.yahoo" in url else json.dumps(payload).encode()))
    got = client.fetch("NVDA", now=now)
    assert [b["date"] for b in got] == ["2026-09-25", "2026-09-29"] and client.crumb() == "abc123crumb"
    try:
        parse_yahoo_chart({"chart": {"result": None, "error": {"code": "Not Found"}}})
        raise AssertionError("bad payload accepted")
    except SourceError:
        pass
    rate_limited = YahooClient(http=lambda url: b"Too Many Requests")
    try:
        rate_limited.fetch("NVDA", now=now)
        raise AssertionError("429 body accepted as a crumb")
    except SourceError:
        pass
    print("yahoo: exchange-local dates, holidays skipped, running session dropped, crumb dance, bad payloads refused")

    # 4b. Nasdaq: "$" and thousands separators parsed, N/A rows skipped, oldest first,
    #     today's row kept only after the New York close; a source can be switched.
    nasdaq = {"data": {"symbol": "NVDA", "tradesTable": {"rows": [
        {"date": "09/30/2026", "close": "$230.00", "volume": "1,000", "open": "$229.00", "high": "$231.00", "low": "$228.00"},
        {"date": "09/29/2026", "close": "$227.21", "volume": "101,494,900", "open": "$230.97", "high": "$232.82", "low": "$227.025"},
        {"date": "09/28/2026", "close": "N/A", "volume": "N/A", "open": "N/A", "high": "N/A", "low": "N/A"},
        {"date": "09/25/2026", "close": "$225.07", "volume": "89,947,710", "open": "$225.13", "high": "$226.00", "low": "$224.00"}]}},
        "status": {"rCode": 200}}
    parsed = parse_nasdaq_historical(nasdaq)
    assert [b["date"] for b in parsed] == ["2026-09-25", "2026-09-29", "2026-09-30"] and parsed[1]["volume"] == 101494900.0 and parsed[1]["low"] == 227.025
    before_close = datetime(2026, 9, 30, 18, 0, tzinfo=timezone.utc)     # 14:00 New York
    after_close = datetime(2026, 9, 30, 21, 30, tzinfo=timezone.utc)     # 17:30 New York
    asked_urls = []
    def nasdaq_http(url, headers=None):
        asked_urls.append((url, headers))
        return nasdaq
    assert [b["date"] for b in fetch_nasdaq_daily("NVDA", now=before_close, http=nasdaq_http)] == ["2026-09-25", "2026-09-29"]
    assert [b["date"] for b in fetch_nasdaq_daily("NVDA", since="2026-09-27", now=after_close, http=nasdaq_http)][-1] == "2026-09-30"
    assert "fromdate=2016-09-30" in asked_urls[0][0] and "fromdate=2026-09-27" in asked_urls[1][0] and asked_urls[0][1]["Origin"].endswith("nasdaq.com")
    try:
        parse_nasdaq_historical({"status": {"rCode": 400, "bCodeMessage": [{"errorMessage": "no data"}]}})
        raise AssertionError("bad payload accepted")
    except SourceError:
        pass
    leap = fetch_nasdaq_daily("NVDA", now=datetime(2028, 2, 29, 15, 0, tzinfo=timezone.utc), http=nasdaq_http)
    assert "fromdate=2018-02-28" in asked_urls[-1][0] and leap, "the ten-year window must survive a leap day"
    # switching a source: same identity, bars cleared because the bases differ; another listing refused
    nvda_row = instruments(conn, "shares")[0]
    upsert_bars(conn, nvda_row["id"], [{"date": "2026-09-29", "open": 1, "high": 1, "low": 1, "close": 1, "volume": 1}], fetched_at="t")
    assert set_source(conn, "shares", "SHELL", "euronext") == 0, "the same source clears nothing"
    assert set_source(conn, "shares", "SHELL", "yahoo", "SHELL.AS") == 1 and last_bar_date(conn, nvda_row["id"]) is None
    assert instruments(conn, "shares")[0]["source"] == "yahoo" and instruments(conn, "shares")[0]["position"] == 0
    set_source(conn, "shares", "SHELL", "euronext", "GB00BP6MXD84-XAMS")
    for market, symbol, *bad in (("shares", "SHELL", "stooq", None), ("crypto", "BTC", "yahoo", "BTC.AS")):
        try:
            set_source(conn, market, symbol, *bad)
            raise AssertionError(f"accepted {bad}")
        except ValueError:
            pass
    print("nasdaq: prices and volumes parsed, N/A skipped, today's row only after the close, ten-year window survives a leap day; "
          "a source switch clears the bars and another listing is refused")

    # 4c. Euronext: the download's BOM and title lines, d/m/Y dates, a session without trades skipped, oldest first,
    #     today's row only after 18:00 Brussels; the two-year window asked for whatever `since` says.
    csv_text = ("﻿\"Historical Data\"\n\"From 2024-10-31 to 2026-10-30\"\nBE0003565737\n"
                "Date;Open;High;Low;Last;Close;\"Number of Shares\";\"Number of Trades\";Turnover;vwap\n"
                "30/10/2026;115.35;115.35;113.50;114.10;114.10;503366;2075;57470856;114.1731\n"
                "29/10/2026;-;-;-;-;-;0;0;0;-\n"
                "28/10/2026;116.70;116.85;115.75;116.30;116.30;577101;2605;67117323;116.3008\n")
    parsed = parse_euronext_csv(csv_text)
    assert [b["date"] for b in parsed] == ["2026-10-28", "2026-10-30"] and parsed[1]["close"] == 114.10 and parsed[0]["volume"] == 577101.0, parsed
    urls = []
    def euronext_http(url):
        urls.append(url)
        return csv_text.encode("utf-8")
    during = datetime(2026, 10, 30, 16, 0, tzinfo=timezone.utc)       # 17:00 Brussels: the session is still open
    evening = datetime(2026, 10, 30, 17, 5, tzinfo=timezone.utc)      # 18:05 Brussels
    assert [b["date"] for b in fetch_euronext_daily("BE0003565737-XBRU", since="2026-10-29", now=during, http=euronext_http)] == ["2026-10-28"]
    assert [b["date"] for b in fetch_euronext_daily("BE0003565737-XBRU", now=evening, http=euronext_http)][-1] == "2026-10-30"
    assert "/BE0003565737-XBRU?" in urls[0] and "startdate=2024-10-30" in urls[0] and "adjusted=Y" in urls[0] and "date_form=d%2Fm%2FY" in urls[0], urls[0]
    for bad in ("<html>Access denied</html>", "﻿\"Historical Data\"\nDate;Open;High;Low;Last;Close\n"):
        try:
            fetch_euronext_daily("X-XAMS", now=evening, http=lambda url, bad=bad: bad.encode())
            raise AssertionError("bad download accepted")
        except SourceError:
            pass
    assert fetcher_for({"symbol": "KBC", "source": "euronext", "source_symbol": "BE0003565737-XBRU"}) is not None
    print("euronext: BOM and title lines skipped, d/m/Y dates, empty sessions skipped, today's row only after 18:00 Brussels, a page without the table refused")

    # 4d. The window join: Euronext adjusts the days before an event (ING, 7 Jan 2026: x0.993) and no longer serves the
    #     bars older than its window - those take the same factor, so the join is no fake return, and the update notes it.
    #     The back-build joins Yahoo's history onto the oldest stored days the same way, and refuses another listing.
    kbc = instruments(conn, "shares")[3]
    window = [(date(2026, 1, 5) + timedelta(days=i)).isoformat() for i in range(260)]
    older = [(date(2025, 1, 1) + timedelta(days=i)).isoformat() for i in range(30)]
    flat = lambda days, price: [{"date": d, "open": price, "high": price, "low": price, "close": price, "volume": 1} for d in days]
    upsert_bars(conn, kbc["id"], flat(older, 100.0) + flat(window, 100.0), fetched_at="t")
    adjusted = flat(window[:10], 99.3) + flat(window[10:], 100.0)       # the event on the 11th day of the answer
    summary = update_instrument(conn, kbc, lambda since=None: adjusted, now=now)
    assert summary["full"] and abs(summary["rescaled_by"] - 100 / 99.3) < 1e-9 and summary["rescaled_older"] == 30, summary
    dates_k, closes_k = closes(conn, kbc["id"])
    assert dates_k[0] == older[0] and abs(closes_k[0] - 99.3) < 1e-9 and abs(closes_k[len(older)] - 99.3) < 1e-9
    assert update_instrument(conn, kbc, lambda since=None: adjusted, now=now)["rescaled_by"] is None, "a second run finds the join in place"
    assert seam_ratio(conn, kbc["id"], [dict(b, close=b["close"] * 1.0002) for b in adjusted]) is None, "a rounding is not an adjustment"
    conn.execute("DELETE FROM bars WHERE instrument_id = ?", (kbc["id"],))
    try:
        back_build_history(conn, kbc, flat(older, 50.0))
        raise AssertionError("back-build onto an empty store")
    except ValueError:
        pass
    upsert_bars(conn, kbc["id"], flat(window, 99.3), fetched_at="t")
    history = flat(older, 49.0) + flat(window, 50.0)        # another basis: the factor 1.986 joins it
    built = back_build_history(conn, kbc, history, now=now)
    assert built["inserted"] == 30 and abs(built["factor"] - 1.986) < 1e-9 and built["first"] == older[0] and built["joined_at"] == window[0], built
    assert abs(closes(conn, kbc["id"])[1][0] - 49.0 * 1.986) < 1e-9
    assert back_build_history(conn, kbc, history, now=now)["inserted"] == 0, "a second back-build adds nothing"
    conn.execute("DELETE FROM bars WHERE date < ? AND instrument_id = ?", (window[0], kbc["id"]))
    try:
        back_build_history(conn, kbc, flat(older, 49.0) + flat(window[:2], 50.0) + flat(window[2:], 80.0))
        raise AssertionError("disagreeing join accepted")
    except ValueError:
        pass
    assert fetch_history("KBC.BR", now=now, http=lambda url: payload)[0]["date"] == "2026-09-25"
    conn.execute("DELETE FROM bars WHERE instrument_id = ?", (kbc["id"],))
    conn.commit()
    print("window join: older bars take the factor of an event Euronext adjusted, a rounding does not move them; "
          "the back-build joins Yahoo onto the oldest stored days, once, and refuses an empty store or a disagreeing join")

    # 5. Alpha Vantage parsing and the key requirement.
    av = {"Time Series (Daily)": {"2026-09-29": {"1. open": "1", "2. high": "2", "3. low": "0.5", "4. close": "1.5", "5. volume": "7"},
                                  "2026-09-26": {"1. open": "1", "2. high": "2", "3. low": "0.5", "4. close": "1.4", "5. volume": "6"}}}
    assert [b["date"] for b in parse_alphavantage_daily(av)] == ["2026-09-26", "2026-09-29"]
    try:
        parse_alphavantage_daily({"Note": "rate limit"})
        raise AssertionError("rate-limit note accepted")
    except SourceError:
        pass
    try:
        fetch_alphavantage_daily("NVDA", None)
        raise AssertionError("no key accepted")
    except SourceError:
        pass
    assert fetch_alphavantage_daily("NVDA", "k", since="2026-09-27", http=lambda url: av)[0]["date"] == "2026-09-29"
    print("alphavantage: parsed oldest-first, rate-limit notes and a missing key are source errors")

    # 6. Integrity: crypto gaps are any missing day; for a share the sessions Euronext held (2026-12-28).
    sol = crypto[4]
    upsert_bars(conn, sol["id"], [{"date": d, "open": 1, "high": 1, "low": 1, "close": 1, "volume": 1}
                                  for d in ("2026-09-20", "2026-09-21", "2026-09-23", "2026-09-24")], fetched_at="t")
    report = check_bars(conn, sol, today=date(2026, 9, 30))
    assert report["gaps"] == [{"from": "2026-09-21", "to": "2026-09-23", "days": 1}] and report["stale_days"] == 6, report
    nvda = instruments(conn, "shares")[0]
    upsert_bars(conn, nvda["id"], [{"date": d, "open": 1, "high": 1, "low": 1, "close": 1, "volume": 1}
                                   for d in ("2026-09-18", "2026-09-21", "2026-09-22", "2026-09-29")], fetched_at="t")
    report = check_bars(conn, nvda, today=date(2026, 9, 30))
    assert len(report["gaps"]) == 1 and report["gaps"][0]["from"] == "2026-09-22" and report["gaps"][0]["days"] == 4, report
    # one session missing is a gap, Easter (Thursday to Tuesday) and Christmas are none; a calendar of one's own is used
    assert sessions_between("shares", date(2026, 4, 2), date(2026, 4, 7)) == [] and sessions_between("shares", date(2026, 12, 24), date(2026, 12, 28)) == []
    assert sessions_between("sharesweek", date(2026, 12, 15), date(2026, 12, 18)) == ["2026-12-16", "2026-12-17"]
    assert sessions_between("crypto", date(2026, 4, 2), date(2026, 4, 5)) == ["2026-04-03", "2026-04-04"]
    ing = instruments(conn, "shares")[1]
    upsert_bars(conn, ing["id"], [{"date": d, "open": 1, "high": 1, "low": 1, "close": 1, "volume": 1}
                                  for d in ("2026-04-01", "2026-04-02", "2026-04-07", "2026-04-08", "2026-04-10")], fetched_at="t")
    assert check_bars(conn, ing, today=date(2026, 4, 11))["gaps"] == [{"from": "2026-04-08", "to": "2026-04-10", "days": 1}]
    assert check_bars(conn, ing, today=date(2026, 4, 11), closed={"2026-04-03", "2026-04-06", "2026-04-09"})["gaps"] == []
    conn.execute("DELETE FROM bars WHERE instrument_id = ?", (ing["id"],))
    upsert_bars(conn, nvda["id"], [{"date": "2026-09-30", "open": 1, "high": 0.5, "low": 1, "close": 1, "volume": 1}], fetched_at="t")
    assert check_bars(conn, nvda, today=date(2026, 10, 1))["bad_prices"] == 1
    print("integrity: crypto misses a day = gap, a share misses a session Euronext held = gap, a weekend and Easter are none; inverted high/low is a bad price")

    # 7. Aligned returns keep only the days every instrument has.
    eth = crypto[1]
    for member, dates in ((btc, ["2026-10-01", "2026-10-02", "2026-10-03"]), (eth, ["2026-10-01", "2026-10-03"])):
        upsert_bars(conn, member["id"], [{"date": d, "open": 1, "high": 1, "low": 1, "close": 2.0 ** i, "volume": 1} for i, d in enumerate(dates)], fetched_at="t")
    conn.execute("UPDATE instruments SET active = 0 WHERE symbol IN ('BNB', 'XRP', 'SOL')")
    days, matrix, symbols = aligned_returns(conn, "crypto")
    assert symbols == ["BTC", "ETH"]
    assert days[-1] == "2026-10-03" and "2026-10-02" not in days, days
    assert abs(matrix[-1][1] - math.log(2.0)) < 1e-12
    # ... and missing_sessions names the day and who lacks it (2026-12-28); one that is only behind at the end is not in it
    upsert_bars(conn, btc["id"], [{"date": "2026-10-04", "open": 1, "high": 1, "low": 1, "close": 8, "volume": 1}], fetched_at="t")
    first_common = [d for d in closes(conn, eth["id"])[0] if d in closes(conn, btc["id"])[0]][0]
    due = {d: s for d, s in missing_sessions(conn, "crypto").items() if d >= "2026-10-01"}
    assert due == {"2026-10-02": ["ETH"]} and first_common <= "2026-10-01", (due, first_common)
    conn.execute("DELETE FROM bars WHERE instrument_id = ? AND date = '2026-10-04'", (btc["id"],))
    d, r = log_returns(["a", "b", "c"], [1.0, 2.0, 1.0])
    assert d == ["b", "c"] and abs(r[0] - math.log(2)) < 1e-12 and abs(r[1] + math.log(2)) < 1e-12
    assert len(status(conn, today=date(2026, 10, 4))) == 10
    print("series: aligned returns drop the days an instrument lacks; log returns and status lines behave")

    # 8. Intraday bars (the order book, 30 Oct 2026): parse with ISO starts, the open kline skipped, paging,
    #    upsert idempotence, windows fetched only while their closed part is incomplete, failures never raised.
    conn.execute("UPDATE instruments SET active = 1")
    t0 = datetime(2026, 10, 29, 10, 0, tzinfo=timezone.utc)
    ms = lambda dt: int(dt.timestamp() * 1000)
    kline = lambda start, seconds, price: [ms(start), str(price), str(price + 1), str(price - 1), str(price + 0.5), "3", ms(start) + seconds * 1000 - 1, "x", 1, "x", "x", "0"]
    rows = [kline(t0 + timedelta(minutes=i), 60, 100 + i) for i in range(3)]
    parsed = parse_binance_intraday(rows, ms(t0 + timedelta(minutes=2, seconds=30)))
    assert [b["start"] for b in parsed] == ["2026-10-29T10:00:00+00:00", "2026-10-29T10:01:00+00:00"], parsed
    assert parsed[1]["open"] == 101.0 and parsed[1]["high"] == 102.0 and parsed[1]["close"] == 101.5
    asked = []
    def fake_klines(url):
        query = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        start, end, limit = int(query["startTime"][0]), int(query["endTime"][0]), int(query["limit"][0])
        step = INTRADAY_SECONDS[query["interval"][0]] * 1000
        asked.append((query["interval"][0], start))
        out = []
        while start <= end and len(out) < limit:
            out.append(kline(datetime.fromtimestamp(start / 1000, tz=timezone.utc), step // 1000, 100))
            start += step
        return out
    now = t0 + timedelta(hours=2, minutes=30)
    got = fetch_binance_klines("BTCUSDT", "1m", t0, t0 + timedelta(hours=3), now=now, page_size=100, http=fake_klines)
    assert len(got) == 150 and len(asked) == 2 and got[-1]["start"] == "2026-10-29T12:29:00+00:00", (len(got), asked[-1])
    assert len(fetch_binance_klines("BTCUSDT", "1h", t0, now, now=now, http=fake_klines)) == 2      # 12:00 still open
    btc = instruments(conn, "crypto")[0]
    assert upsert_intraday(conn, btc["id"], "1m", got[:5], fetched_at="t") == (5, 0)
    assert upsert_intraday(conn, btc["id"], "1m", got[:5], fetched_at="t") == (0, 0)
    assert upsert_intraday(conn, btc["id"], "1m", [dict(got[0], high=999.0)], fetched_at="t") == (0, 1)
    assert [b["high"] for b in intraday(conn, btc["id"], "1m", t0, t0 + timedelta(minutes=2))] == [999.0, 101.0]
    asked.clear()
    window = (t0, t0 + timedelta(hours=2))
    summary = update_intraday(conn, "cryptoweek", windows=[window], now=now, since="2026-10-29", http=fake_klines, log=lambda *_: None)
    assert set(summary) == {"BTC", "ETH", "BNB", "XRP", "SOL"} and summary["ETH"] == {"1h": 12, "1m": 120, "error": None}, summary   # 00:00-11:00, 12:00 still open
    assert summary["BTC"]["1m"] == 115, summary["BTC"]      # five minutes were stored already
    asked.clear()
    again = update_intraday(conn, "crypto", windows=[window], now=now, http=fake_klines, log=lambda *_: None)
    assert all(v == {"1h": 0, "1m": 0, "error": None} for v in again.values()) and all(a[0] == "1h" for a in asked), (again, asked)
    broken = update_intraday(conn, "crypto", windows=[window], now=now + timedelta(hours=2), http=lambda url: {"code": -1121},
                             log=lambda *_: None)
    errors = [v["error"] for v in broken.values()]
    assert "unexpected payload" in errors[0] and all(e.startswith("skipped: the source was unreachable") for e in errors[1:]) and len(errors) > 1, broken
    # a source failure stops the other instruments (one short wait, not one per coin); an HTTP 4xx is the symbol's own
    calls = []
    def gone(url):
        calls.append(url)
        raise SourceError("HTTP 400 from https://api.binance.com/api/v3/klines")
    own = update_intraday(conn, "crypto", windows=[window], now=now + timedelta(hours=3), http=gone, log=lambda *_: None)
    assert all(v["error"].startswith("HTTP 400") for v in own.values()) and len(calls) == len(own), (own, len(calls))
    print("intraday: ISO starts, open kline skipped, paging, upserts idempotent, a stored window is not fetched again, a failure is reported, not raised, "
          "a source failure skips the other instruments, a 4xx does not")
    _dividend_check()
    print("MarketData self-check OK")


def _dividend_check():
    """The dividends (2026-12-23): read, stored once, one already in the prices left out, a failure keeping what is stored."""
    conn = connect(":memory:")
    install_universe(conn)
    kbc = next(i for i in instruments(conn, "shares") if i["symbol"] == "KBC")
    days = [(date(2027, 1, 4) + timedelta(days=j)).isoformat() for j in range(12)]
    # the listed closes keep both drops; the stored bars keep the first (4 on 100) and have the second (2 on 96) taken out before it
    listed = {d: 100.0 if d < days[4] else (96.0 if d < days[8] else 94.0) for d in days}
    stored = {d: v * (1 - 2.0 / 96.0) if d < days[8] else v for d, v in listed.items()}
    upsert_bars(conn, kbc["id"], [{"date": d, "open": v, "high": v, "low": v, "close": v, "volume": 1} for d, v in stored.items()], fetched_at="t")
    stamp = lambda d: int(datetime.fromisoformat(d).replace(hour=8, tzinfo=timezone.utc).timestamp())
    events, asked, currency = {days[4]: 4.0, days[8]: 2.0}, [], "EUR"

    def yahoo(url):
        asked.append(url)
        if "KBC.BR" not in url:
            raise SourceError("HTTP 404 from the chart")
        quote = [listed[d] for d in days]
        return {"chart": {"result": [{"meta": {"currency": currency, "exchangeTimezoneName": "Europe/Brussels"}, "timestamp": [stamp(d) for d in days],
                                      "events": {"dividends": {str(stamp(d)): {"amount": a, "date": stamp(d)} for d, a in events.items()}},
                                      "indicators": {"quote": [{"open": quote, "high": quote, "low": quote, "close": quote, "volume": [1] * len(days)}]}}]}}
    now, lines = datetime(2027, 1, 16, tzinfo=timezone.utc), []
    first = update_dividends(conn, now=now, http=yahoo, log=lines.append)
    assert first["KBC"] == {"listed": 2, "inserted": 2, "updated": 0, "error": None}, first
    assert len(asked) == 5 and all(first[s]["error"].startswith("HTTP 404") for s in ("SHELL", "INGA", "ABI", "UCB")), "one share's own failure stops no other"
    assert update_dividends(conn, now=now, http=yahoo, log=lines.append)["KBC"] == {"listed": 2, "inserted": 0, "updated": 0, "error": None}, "read twice: nothing new"
    assert [tuple(r) for r in conn.execute("SELECT ex_date, amount, currency, source, in_prices FROM dividends ORDER BY ex_date")] == [
        (days[4], 4.0, "EUR", "yahoo", 0), (days[8], 2.0, "EUR", "yahoo", 1)], "the second is in the stored prices already"
    assert payments_in_prices(conn, kbc["id"]) == {days[8]: 2.0}
    # an amount converted at another day's rate is not a revision, a halved one (a 2:1 split) is
    assert upsert_dividends(conn, kbc["id"], [{"ex_date": days[4], "amount": 4.1}], "EUR", "yahoo") == (0, 0)
    assert upsert_dividends(conn, kbc["id"], [{"ex_date": days[4], "amount": 2.0}], "EUR", "yahoo") == (0, 1) and dividends(conn, kbc["id"]) == {days[4]: 2.0}
    upsert_dividends(conn, kbc["id"], [{"ex_date": days[4], "amount": 4.0}], "EUR", "yahoo")
    table = dividends(conn, kbc["id"])
    assert table == {days[4]: 4.0} and dividends(conn, kbc["id"], since=days[5]) == {}, table
    # bought on the ex-date: not entitled; sold on the ex-date: still paid
    assert dividend_between(table, days[3], days[4]) == 4.0 and dividend_between(table, days[4], days[9]) == 0.0 and dividend_between({}, days[0], days[9]) == 0.0
    # a dated break: an ex-date before DIVIDENDS_FROM is stored and does not count
    upsert_dividends(conn, kbc["id"], [{"ex_date": "2026-11-04", "amount": 1.0}], "EUR", "yahoo")
    assert dividends(conn, kbc["id"]) == table and len(dividends(conn, kbc["id"], since="2000-01-01")) == 2
    # the source is down, answers in another currency, or no longer lists one: the stored ones stay and the log says so
    def down(url):
        asked.append(url)
        raise SourceError("the chart: timed out")
    asked.clear()
    lines.clear()
    failed = update_dividends(conn, now=now, http=down, log=lines.append)
    assert len(asked) == 1 and all(s["error"] for s in failed.values()) and dividends(conn, kbc["id"]) == table, (asked, failed)
    assert any(line.startswith("KBC: dividends not read") and "3 stored one(s) are kept" in line for line in lines), lines
    currency = "USD"
    assert "answers in USD" in update_dividends(conn, now=now, http=yahoo, log=lines.append)["KBC"]["error"] and dividends(conn, kbc["id"]) == table
    currency = "EUR"
    del events[days[4]]
    events[days[5]] = 4.0
    update_dividends(conn, now=now, http=yahoo, log=lines.append)
    assert dividends(conn, kbc["id"]) == {days[5]: 4.0}, "a moved ex-date is not counted twice"
    # a store from before the table reads as no dividends
    bare = sqlite3.connect(":memory:")
    assert dividends(bare, 1) == {} and payments_in_prices(bare, 1) == {}
    conn.execute("DELETE FROM bars WHERE instrument_id = ?", (kbc["id"],))
    conn.execute("DELETE FROM instruments WHERE id = ?", (kbc["id"],))
    assert conn.execute("SELECT COUNT(*) FROM dividends").fetchone()[0] == 0, "an instrument taken out takes its dividends with it"
    print("dividends: stored once per ex-date, one already in the prices not counted, none from before the break, a failed read keeps the stored ones")


if __name__ == "__main__":
    _self_check()
