// api.js - the JSON API behind the React user interface (web/, served under /app;
// 15 Oct 2026, the UI redesign). Three routes, all behind the same session as
// the pages (auth.middleware runs first):
//
//   GET /api/me               who is signed in, and the session's form token
//                             (csrf) the app's JSON POSTs send back (system.js)
//   GET /api/markets/:market  the user view of a market (crypto, shares): the
//                             paper trader's card and record (pagePayload; the
//                             day and week games' part of marketView stays here)
//   GET /api/quotes/:market   live prices for the open positions (Binance for
//                             crypto, Nasdaq's delayed quote for shares), cached
//                             a minute; {at: null, quotes: {}} when unavailable
//
// The view is built from the same records and the same picks as the server-
// rendered pages (markets.js: describeMarket, pickPlan, pickWeek), so the two
// never disagree on which model is followed or what it made. Every figure is
// paper money; the notes say where the book's entry differs from a reader's.
'use strict';

const path = require('path');
const fs = require('fs');
const markets = require('./markets');
const shell = require('./shell');   // the few server-rendered pages' look (the app-not-built answer)

const { MARKETS, WEEK_GAMES, loadMarket, describeMarket, nextGameDay, closeMoment, openMoment, entrySellMoment, weekEnd, dayStatus, dayStatusWeek,
        pickPlan, pickWeek, matchedExposure, followedItems, GUARD_SHOWN_FROM, ORDERS_SHOWN_FROM } = markets;

const BRUSSELS = 'Europe/Brussels';
const DAY_MS = 86400000;
// markets.GUARD_SHOWN_FROM: the first week the user pages count the guard (MarketSettle.guarded_week), the first full
// week the page showed it (20 Oct 2026: count "what the page said"). Weeks closing before it count the plain
// week book - held to the week's end - which is what the page told followers then; the guard's own book for those
// weeks is on the Admin market page only (the weeks before MarketSettle.GUARD_FORWARD_FROM, 19 Oct, booked after the
// fact). The week of 19 Oct shows the guard as information.

// --- clocks in Belgian time, short ------------------------------------------
const fmtClock = new Intl.DateTimeFormat('en-GB', { timeZone: BRUSSELS, hour: '2-digit', minute: '2-digit', hour12: false });
const fmtDay = new Intl.DateTimeFormat('en-CA', { timeZone: BRUSSELS, year: 'numeric', month: '2-digit', day: '2-digit' });
const fmtWeekday = new Intl.DateTimeFormat('en-GB', { timeZone: BRUSSELS, weekday: 'short' });
const clock = (date) => fmtClock.format(date);
const dayKey = (date) => fmtDay.format(date);

const fmtDayMonth = new Intl.DateTimeFormat('en-GB', { timeZone: BRUSSELS, day: 'numeric', month: 'short' });
// "Mon 12 Oct" for a game day given as YYYY-MM-DD
const dayText = (iso) => { const d = new Date(`${iso}T12:00:00Z`); return Number.isNaN(d.getTime()) ? '—' : `${fmtWeekday.format(d)} ${fmtDayMonth.format(d)}`; };
// "today 22:00", "tonight 02:00" (before 06:00 on the next day), "Mon 12 Oct" for a past day, "Mon 19 Oct 02:00" for a later one.
function when(date, now) {
  if (!(date instanceof Date) || Number.isNaN(date.getTime())) return '—';
  const d = dayKey(date), n = dayKey(now);
  const hhmm = clock(date);
  if (d === n) return `today ${hhmm}`;
  if (d === dayKey(new Date(now.getTime() + DAY_MS)) && Number(hhmm.slice(0, 2)) < 6) return `tonight ${hhmm}`;
  const dayText = `${fmtWeekday.format(date)} ${fmtDayMonth.format(date)}`;
  return date < now ? dayText : `${dayText} ${hhmm}`;
}

const num = (x) => { const v = Number(x); return x === null || x === undefined || !Number.isFinite(v) ? null : v; };
const round2 = (x) => (num(x) === null ? null : Math.round(num(x) * 100) / 100);
const isUp = (p, k) => (p.size !== null && p.size !== undefined ? p.size > 0 : (p.bin !== null && p.bin >= k / 2));   // the books' definition
// the word of a call that is not up; a sized row that is not up is flat whatever its bin (MarketSettle.call_word)
const callWord = (p, k) => (p.size !== null && p.size !== undefined ? 'flat' : (p.bin !== null && p.bin < k / 2 - 1 ? 'down' : 'flat'));
// "+1.23" / "−1.23", as the app's format.money writes it
const MINUS = '\u2212';
const signed = (v, d = 2) => { const r = Number(v.toFixed(d)); return r > 0 ? `+${Math.abs(r).toFixed(d)}` : r < 0 ? `${MINUS}${Math.abs(r).toFixed(d)}` : Math.abs(r).toFixed(d); };
const plural = (n, one, many) => `${n} ${n === 1 ? one : many}`;
const base = (inst) => (inst.nextBase !== null && inst.nextBase !== undefined ? inst.nextBase : inst.lastClose);

// --- the positions of the followed record ------------------------------------
// The one row that sizes its positions (src/RLPositionModel.ROW_NAME): its money is size x the move, so its move
// cannot be read back from the money.
const SIZED_ROWS = new Set(['RL Position Model']);

// One entry per instrument per live day, from the followed points' per-symbol
// money (MarketSettle.followed_plan). movePct is the position's move: the
// record's own (moveBySymbol, 31 Oct 2026), else read back from the money of
// an unsized row of a record without it: under both rules money = stake x
// ratio x (1 - fee) - stake x (1 + fee) (MarketSettle.cash_pnl /
// open_close_pnl), so ratio - 1 = (money + 2 x fee x stake) / (stake x (1 -
// fee)) - impossible with whole shares and fixed fees (feePerLeg null), and
// for the sized row. The exit is the day's own close.
const movePctOf = (given, pnl, model, stake, fee) => {
  if (num(given) !== null) return round2(given);
  if (fee === null || fee === undefined || SIZED_ROWS.has(model) || !stake) return null;
  return round2(((pnl + 2 * fee * stake) / (stake * (1 - fee))) * 100);
};
function positionsOf(market, view, followed, game) {
  if (!followed || !view.trading) return [];
  const stake = view.trading.stake, fee = view.trading.feePerLeg;
  const out = [];
  followed.points.filter((p) => p.live).forEach((p) => {
    const closeAt = game === 'day' ? closeMoment(market, p.date) : null;
    const exit = game === 'day' ? `close ${closeAt ? clock(closeAt) : ''}${market === 'crypto' ? ' next day' : ''}`.trim() : 'week end';
    Object.entries(p.bySymbol || {}).forEach(([symbol, pnl]) => {
      if (pnl === null) return;
      const movePct = movePctOf((p.moveBySymbol || {})[symbol], pnl, p.model, stake, fee);
      out.push({ closed: p.date, symbol, game, model: p.model, movePct, pnl: round2(pnl), exit, raw: pnl });
    });
  });
  return out;
}

// The week positions of the guarded week book (MarketSettle.guarded_week): one entry per position of a
// live week, dated the week's close like the week's market - a position the guard sold mid-week belongs to its
// week and is booked when the week closes, so no past day changes afterwards. The exit says when it was bought
// and sold. movePct as in positionsOf, null for the sized row.
function guardedPositions(market, guarded, stake, fee) {
  if (!guarded || !Array.isArray(guarded.points)) return [];
  const out = [];
  guarded.points.filter((p) => Array.isArray(p) && p[5] === true).forEach((p) => {
    (Array.isArray(p[8]) ? p[8] : []).forEach((t) => {
      const [symbol, entryDay, exitDay, money, reason, move] = t;
      const pnl = num(money);
      if (pnl === null) return;
      const closeAt = closeMoment(market, exitDay);
      const bought = entryDay ? ` · bought ${dayText(entryDay)}` : '';
      // the week's sell rule (p[10], 2026-12-22): 'entry' - sold at the start of the day called flat or down (a share's
      // open, 09:00 for a coin); a record without it, and every week before the break, sold at that day's close
      const startAt = p[10] === 'entry' ? entrySellMoment(market, exitDay) : null;
      const exit = reason === 'guard'
        ? (startAt ? `guard: ${dayText(exitDay)}, ${market === 'crypto' ? '' : 'open '}${clock(startAt)}${bought}`
          : `guard: ${dayText(exitDay)}, close ${closeAt ? clock(closeAt) : ''}${market === 'crypto' ? ' next day' : ''}${bought}`)
        : `week end${bought}`;
      const movePct = movePctOf(move, pnl, p[1], stake, fee);
      out.push({ closed: p[0], symbol: String(symbol), game: 'week', model: p[1] || null, movePct, pnl: round2(pnl), exit, raw: pnl, sold: exitDay });
    });
  });
  return out;
}

// One week position under the guard, from the rule's action for the running day (MarketSettle.guarded_now):
// hold, sell (at the running day's close: a flat or down daily call - the guard - or the week's last day), buy (on
// an up daily call: the week's start, a first up call later, or a re-entry after a sale), out. After the running
// day's close the row says what the book did that day until the next run brings the next call: a buy is held, a
// guard sale is sold. `lag`: the week record is a run behind the daily one, so its running day has closed - the
// row is the book as of that close (marketView adds today's daily call as information).
function guardedRow(market, inst, call, gs, gNow, w, wClose, now, daily, unit, { lag = false, endDay = null, nextDay = null } = {}) {
  const sym = inst.symbol;
  const crypto = market === 'crypto';
  const running = gNow.running_day;
  const rClose = closeMoment(market, running);
  const rOpen = openMoment(market, running);
  const closed = lag || Boolean(rClose && now >= rClose);
  const sessionOpen = Boolean(rOpen && now >= rOpen);
  // the week's sell rule (gNow.sell_at, 2026-12-22): 'entry' - a guard sale is at the START of the day called flat or
  // down (a share's open, 09:00 Belgian time for a coin), not at its close; a record without the field sells at the close
  const entrySell = gNow.sell_at === 'entry';
  const sellMoment = entrySell ? entrySellMoment(market, running) : rClose;
  const sellWhere = entrySell ? (crypto ? 'at 09:00' : 'at the open') : 'at the close';
  const sellDone = entrySell ? (lag || Boolean(sellMoment && now >= sellMoment)) : closed;
  const trades = Array.isArray(gs.trades) ? gs.trades : [];
  const lastTrade = trades.length ? trades[trades.length - 1] : null;
  const held = gs.action === 'hold' || gs.action === 'sell';
  const entry = held ? gs.entry : (gs.action === 'buy' ? running : null);
  // the entry the position is measured from: the book's price; a buy whose price is not known yet (a share bought
  // at today's open, before it) from the last close; an out row has none
  // the closes of both records by date, the daily record's where both have one: a week record ahead of the daily
  // one holds the newer close
  const byDay = new Map();
  [Array.isArray(inst.closes) ? inst.closes : [], daily && Array.isArray(daily.closes) ? daily.closes : []]
    .forEach((cs) => cs.forEach((c) => { if (Array.isArray(c) && num(c[1]) !== null) byDay.set(c[0], c); }));
  const allCloses = [...byDay.values()].sort((x, y) => (x[0] < y[0] ? -1 : x[0] > y[0] ? 1 : 0));
  let b = num(gs.entry_price);
  let bNote = crypto ? (entrySell ? 'bought at 09:00 Belgian time on the entry day (the paper book)' : 'bought at the close before the entry day (the paper book)') : 'bought at the entry day\'s open';
  if (gs.action === 'out') { b = null; bNote = 'no position held'; }
  else if (b === null && gs.action === 'buy') {
    // the newest close before the running day, from whichever record is newer (the daily record's base otherwise)
    const before = allCloses.filter((c) => c[0] < running).slice(-1)[0] || null;
    b = before ? num(before[1]) : (daily ? base(daily) : null);
    bNote = crypto ? 'last close (the paper book buys at it)'
      : (closed ? `bought at the open of ${dayText(running)}; shown from the close before it until ${lag ? 'the week record catches up' : `${markets.runName(market)} brings the open`}`
        : `last close; the book buys at the open of ${dayText(running)}`);
  }
  else if (b === null) { b = base(inst); bNote = 'the week base (the entry price is not in the record)'; }
  const pctOf = (v) => (v === null || b === null || b <= 0 ? null : round2((v / b - 1) * 100));
  // the newest daily close on or after the entry day: the move at the last close
  const closes = entry ? allCloses.filter((c) => c[0] >= entry) : [];
  const lastClose = closes.length ? num(closes[closes.length - 1][1]) : null;
  const sellAtWeekEnd = gNow.last_day && rClose ? rClose : wClose;
  const callText = gs.call ? `daily call ${gs.call}` : 'no daily call';
  // "today's" while the running day is today; its date otherwise (a share week read on the weekend before it)
  const todays = dayKey(now) === running ? 'today\'s' : `${dayText(running)}'s`;
  const today = dayKey(now) === running ? 'today' : dayText(running);
  const row = {
    symbol: sym, game: 'week', status: 'held', statusText: '', buyText: '—',
    openRate: b, openRateNote: bNote,
    band: { low: call.low, high: call.high, bin: call.bin, lowPct: pctOf(call.low), highPct: pctOf(call.high) },
    profitPct: null, profitPctClose: held && lastClose !== null ? pctOf(lastClose) : null,
    sellText: when(sellAtWeekEnd, now), sellAt: sellAtWeekEnd ? sellAtWeekEnd.toISOString() : null, sellNote: null,
    guard: { state: 'hold', text: callText, booked: true, reason: '' },
    since: null, modelsUp: { up: inst.next.filter((p) => isUp(p, w.k)).length, of: inst.next.length }, size: null,
    realized: num(gs.realized), action: gs.action,
  };
  // this week's earlier sales of the coin (guarded_now's trades): their day, move and money, until the week closes
  const realized = num(gs.realized);
  const moneyText = realized !== null ? `${signed(realized)} ${unit}` : null;
  let soldText = null;
  if (trades.length === 1) {
    const move = num(lastTrade[4]);
    const movePart = move !== null ? `${signed((Math.exp(move) - 1) * 100, 1)}%` : null;
    soldText = [`sold ${dayText(lastTrade[1])}`, [movePart, moneyText ? `(${moneyText})` : null].filter(Boolean).join(' ')].filter(Boolean).join(' · ');
  } else if (trades.length > 1) {
    soldText = [`sold ${trades.length}× this week`, moneyText].filter(Boolean).join(' · ');
  }
  // the guard can sell before the week's close only when a game day whose close is still to come lies before the
  // week's last day: the day after the running day, or - when the week record lags - today, or the day after it
  // once today's close has passed
  const nextClose = lag && nextDay ? closeMoment(market, nextDay) : null;
  const after = lag && nextDay ? (nextClose && now >= nextClose ? nextGameDay(market, nextDay) : nextDay) : nextGameDay(market, running);
  const sooner = Boolean(!gNow.last_day && after && endDay && after < endDay);
  const waiting = () => {
    row.guard.text = `next call after ${markets.runName(market)}`;
    row.guard.reason = `${dayText(running)}'s daily call for ${sym} was ${gs.call || 'missing'}; the next one comes with ${markets.runName(market)}`;
  };
  const latest = () => { if (!gNow.last_day) row.sellNote = sooner ? 'at the latest · the guard can sell sooner' : 'the week\'s close'; };
  if (held) {
    row.buyText = gs.entry ? dayText(gs.entry) : '—';
    row.since = gs.entry ? `since ${dayText(gs.entry)}` : null;
    row.statusText = `held since ${gs.entry ? dayText(gs.entry) : 'the week\'s start'}`;
    if (gs.action === 'hold') {
      row.guard.reason = gs.call ? `${todays} daily call for ${sym} is ${gs.call}, so the position is kept` : `no daily call for ${sym} ${today}: a held position is kept`;
      latest();
      if (closed) waiting();
    } else if (gs.reason === 'week end') {
      // a coin under the entry-sell rule is sold the morning after the week's last day, at the reader's hour
      const after = entrySell && crypto ? entrySellMoment(market, nextGameDay(market, running)) : null;
      const endAt = after || rClose;
      row.sellText = when(endAt, now);
      row.sellAt = endAt ? endAt.toISOString() : null;
      row.guard = { state: 'weekend', text: callText, booked: true,
                    reason: after ? `the week ends at ${when(rClose, now)}: sold the morning after (${when(after, now)}) whatever ${todays} daily call (${gs.call || 'none'})`
                      : `the week ends at this close: sold ${when(rClose, now)} whatever ${todays} daily call (${gs.call || 'none'})` };
    } else {
      row.sellAt = sellMoment ? sellMoment.toISOString() : null;
      row.guard = { state: 'sell', text: callText, booked: true,
                    reason: `${todays} daily call for ${sym} is ${gs.call || 'missing'}, so the position is sold ${sellWhere} (${when(sellMoment, now)})` };
      if (sellDone) {
        // the game day, as the closed positions name it, once the close is not today's ("Thu 15 Oct, close 02:00 next day")
        const soldAt = entrySell ? when(sellMoment, now)
          : (rClose && dayKey(rClose) !== dayKey(now) ? `${dayText(running)}${crypto ? `, close ${clock(rClose)} next day` : ''}` : when(rClose, now));
        row.status = 'sold'; row.sellText = '—';
        row.statusText = lag ? `sold ${sellWhere} by the guard (${soldAt}); its money is booked when the week closes`
          : `sold ${sellWhere} by the guard (${soldAt}); its move shows after ${markets.runName(market)}, its money when the week closes`;
      } else {
        row.sellText = when(sellMoment, now);
        row.statusText += `; the guard sells it ${sellWhere} (${when(sellMoment, now)})`;
      }
    }
  } else if (gs.action === 'buy') {
    row.guard = { state: 'buy', text: callText, booked: true, reason: `${todays} daily call for ${sym} is up, so the position is bought` };
    if (gNow.last_day) row.sellNote = 'week end'; else latest();
    if (closed) {
      // the book bought it on the running day and holds it: only the next daily call can sell it
      row.status = 'held'; row.buyText = dayText(running); row.since = `since ${dayText(running)}`;
      row.statusText = `bought ${dayText(running)}; still held${lag ? '' : ` - the next daily call comes with ${markets.runName(market)}`}`;
      row.guard.state = 'hold';
      waiting();
    } else if (crypto || sessionOpen) {
      row.status = 'buy now'; row.buyText = 'now';
      row.statusText = gs.reason === 're-enter' ? `back in: ${todays} daily call is up again; a market order now`
        : gs.reason === 'first up call' ? 'the first up daily call this week: a market order now' : 'a market order now';
    } else {
      row.status = 'buy at open'; row.buyText = when(rOpen, now);
      row.statusText = `a market order placed before ${clock(rOpen)}, filled at the open`;
    }
  } else {
    row.status = 'out'; row.sellText = '—'; row.sellAt = null;
    row.guard = { state: 'out', text: callText, booked: true,
                  reason: gs.call ? `${todays} daily call for ${sym} is ${gs.call}, so it stays out` : `no daily call for ${sym} ${today}, so it stays out` };
    if (closed) waiting();
    // on the week's last day nothing is left to come back on: the week ends at this close
    const ends = `the week ends at the close (${when(rClose, now)})`;
    row.since = soldText || (gNow.last_day ? 'not bought this week' : 'waiting for an up call');
    row.statusText = trades.length
      ? `sold ${dayText(gs.sold_on || lastTrade[1])} by the guard; ${gNow.last_day ? `out for the rest of the week - ${ends}` : 'back in on the next up daily call'}. Its money is booked when the week closes.`
      : (gNow.last_day ? `not bought this week: no up daily call; ${ends}`
        : (Array.isArray(gNow.settled_days) && gNow.settled_days.length ? 'not bought yet this week: no up daily call so far; in on the first one'
          : `not bought yet: ${todays} daily call is ${gs.call || 'missing'}; in on the first up daily call this week`));
  }
  // a coin the guard sold earlier this week and bought back: the earlier sale stays visible until the week closes
  if (row.status !== 'out' && soldText) row.earlier = `earlier: ${soldText}`;
  return row;
}

// --- the order book (src/MarketOrders.py, 30 Oct 2026) ------------------------------
// The crypto day and week cards as orders a reader can place: buy at market when the card appears, a sell limit at X,
// sold at the limit, at market when the next card of the same game appears (a fallback clock time at the latest) or -
// a week position - at market when a daily card turns the coin flat or down. Shown on the user page from
// ORDERS_SHOWN_FROM on (markets.js; null: Admin only, the shadow), with the record split there as GUARD_SHOWN_FROM
// splits the week record: the old books before, the order book from it. Every count a labelled line says is counted
// from the same rows the tables show (orderSoFar), and each caveat sits on the line whose number it qualifies.
const HOUR_MS = 3600000;
const EUR_NOTE = 'Prices are Binance USDT; on a EUR exchange, place the limit at the same percentage above your own buy price.';
// an order price: grouped thousands, more decimals for a smaller price (a limit needs the exchange's precision)
function priceText(v) {
  const x = num(v);
  if (x === null) return '—';
  const a = Math.abs(x);
  const d = a >= 10000 ? 0 : a >= 10 ? 2 : a >= 1 ? 4 : 5;
  return x.toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
}
const pctText = (v, d = 2) => (num(v) === null ? '—' : `${signed(num(v), d)}%`);
const dateOf = (iso) => { const d = iso ? new Date(iso) : null; return d && !Number.isNaN(d.getTime()) ? d : null; };
// "Thu 15 Oct 17:00" in Brussels time, for a moment that is not now
const stampText = (date) => (date ? `${fmtWeekday.format(date)} ${fmtDayMonth.format(date)} ${clock(date)}` : '—');
// --- the paper trader's card (roadmap item 11, 18 Nov 2026) ------------------------------------------------------------
// The trader's record (src/MarketTrader.py, data/markets/<market>-trader.json) in a reader's words: one row per
// instrument, what to do without it and what to do with it, for a reader who looks once a morning. Long positions only
// (decision 18 Nov 2026): a short of the paper record reads as "no position" here, and the record line counts the long
// positions. Only what the record books is invited: a reader who did not buy on the trader's day is not told to buy later.
function loadTrader(dir, market) {
  try {
    const record = JSON.parse(fs.readFileSync(path.join(dir, `${market}-trader.json`), 'utf8'));
    return record && record.market === market && record.symbols && typeof record.symbols === 'object' ? record : null;
  } catch (error) { return null; }
}
const TRADER_REASON = {
  calls: 'the week and month predictions are both against it',
  stop: 'it closed under the stop',
  take: 'the sell limit was reached',
  longest: 'it was held the longest time the rules allow',
};
// why a position was sold, as the closed table's chip
const TRADER_SOLD = { calls: 'predictions against it', stop: 'stop', take: 'sell limit', longest: 'longest hold' };
const hourText = (h) => `${String(h).padStart(2, '0')}:00`;
function traderView(market, trader, now, unit) {
  if (!trader || !trader.symbols || !trader.rules || !trader.running) return null;
  const rules = trader.rules, hour = num(trader.exec_hour) === null ? 9 : trader.exec_hour, at = hourText(hour);
  const today = dayKey(now), running = String(trader.running);
  // booked: the record traded this day's decisions already; past: the day is over and the next run has not come
  const booked = today > running || (today === running && Number(clock(now).slice(0, 2)) >= hour);
  const past = today > running;
  const stopPct = num(rules.stop) === null ? null : Math.round(rules.stop * 1000) / 10;
  const standing = rules.intraday === true && stopPct !== null;   // a stop order that stands at the exchange (crypto)
  const persist = num(rules.persist) || 1;
  // the predictions without a followed model on the card's day (trader.waits, MarketTrader.py inputs; 2026-12-23): no
  // model is ahead of the market by the plan's three standard errors, so there is nothing to buy whatever the tickets
  // say - the usual state of a day. A position still open is not sold by it: the stop and the longest hold are left
  const waits = ['day', 'week', 'month'].filter((k) => trader.waits && trader.waits[k] === true);
  const waitWords = waits.length > 1 ? `${waits.slice(0, -1).join(', ')} or ${waits[waits.length - 1]}` : waits[0] || '';
  const heldDays = market === 'crypto' ? 'days' : 'trading days';
  const longest = num(rules.longest);
  const callsWait = waits.includes('week') || waits.includes('month');   // both must turn against a position to sell it
  const rows = Object.keys(trader.symbols).map((symbol) => {
    const s = trader.symbols[symbol] || {}, n = s.now || {};
    const pos = s.open && s.open.side > 0 ? s.open : null;
    const calls = { day: n.day_call || null, week: n.week_call || null, month: n.month_call || null };
    const none = { chip: null, tone: null, subs: [] };
    let without = none, held = none, state = 'out';
    const level = pos ? (num(n.stop) === null ? num(pos.stop_price) : num(n.stop)) : null;
    if (pos && n.action === 'sell') {
      state = 'sell';
      held = { chip: 'Sell', tone: 'down', subs: [booked ? `market order now; the record sold at ${at}` : `market order around ${at}`, TRADER_REASON[n.reason] || ''].filter(Boolean) };
      if (standing) held.subs.push('cancel your stop order');
      without = { chip: "Don't buy", tone: 'flat', subs: ['the trader sells it today'] };
    } else if (pos) {
      state = 'hold';
      held = { chip: 'Hold', tone: 'up', subs: level === null ? [] : [standing ? `stop-market sell at ${priceText(level)}: move your stop there` : `sold the morning after a close under ${priceText(level)}`] };
      if (callsWait && longest !== null) held.subs.push(`also sold after ${longest} ${heldDays}${num(pos.held) !== null ? ` (${pos.held} so far)` : ''}`);
      without = { chip: "Don't buy", tone: 'flat', subs: [`the trader bought ${dayText(pos.entry)}; a later buy is not in its record`] };
    } else if (n.action === 'buy') {
      state = 'buy';
      without = { chip: 'Buy', tone: 'act', subs: [booked ? `market order now; the record bought at ${at}` : `market order around ${at}`] };
      if (standing) without.subs.push(`then a stop-market sell ${stopPct}% under your buy price`);
    } else {
      // what the buy rule still misses, in the order a reader can check it on the row
      const missing = [];
      if (calls.day !== 'up') missing.push('day prediction up');
      else if ((num(n.up_days) || 0) < persist) missing.push(`day prediction up ${persist} mornings running (now ${num(n.up_days) || 0})`);
      if (calls.week !== 'up') missing.push('week prediction up');
      if (calls.month !== 'up') missing.push('month prediction up');
      without = { chip: "Don't buy", tone: 'flat', subs: waits.length ? [`no ${waitWords} model is ahead of the market`] : missing.length ? [`waits for: ${missing.join(', ')}`] : [] };
      // a long the trader closed on the last booked day: a standing stop sold it for the reader too
      const last = (s.positions || []).filter((q) => q.side > 0).slice(-1)[0];
      if (last && last.exit && last.exit === trader.last_day) held = { chip: null, tone: null, subs: [`sold ${dayText(last.exit)}: ${TRADER_REASON[last.reason] || last.reason_text || 'closed'}`] };
    }
    const text = state === 'buy' ? `If you do not have ${symbol}: buy at market around ${at} Belgian time${standing ? `, then place a stop-market sell ${stopPct}% under your buy price` : ''}.`
      : state === 'hold' ? `If you have ${symbol}: hold${held.subs.length ? ` (${held.subs.join('; ')})` : ''}. If you do not: do not buy now.`
        : state === 'sell' ? `If you have ${symbol}: sell at market around ${at} Belgian time (${TRADER_REASON[n.reason] || 'the rules say so'}). If you do not: do not buy.`
          : `If you do not have ${symbol}: do not buy${without.subs[0] ? ` (${without.subs[0]})` : ''}.`;
    return { symbol, state, calls, without, held, text,
      entry: pos ? { day: pos.entry, dayText: dayText(pos.entry), price: num(pos.entry_price) } : null,
      stop: state === 'hold' ? level : null,
      movePctClose: pos && num(pos.move) !== null ? Math.round(pos.move * 10000) / 100 : null };
  });
  const long = (trader.totals && trader.totals.long) || {}, positions = num(long.positions) || 0;
  const openCount = rows.filter((r) => r.entry).length;
  const since = trader.from ? dayText(trader.from) : null;
  const lines = { record: '', hold: '', random: '' };
  if (waits.length) {
    lines.wait = `Nothing to buy: no ${waitWords} model is ahead of the market, and the trader buys only on all three predictions. Most days are like this. `
      + (rows.some((r) => r.state === 'hold') ? `A position still open stays: ${stopPct === null ? '' : 'its stop'}${stopPct !== null && longest !== null ? ' or ' : ''}${longest === null ? '' : `${longest} ${heldDays} held`} ends it${callsWait ? '' : ', or the week and month predictions both against it'}, and this card says when to sell.`
        : rows.some((r) => r.state === 'sell') ? 'A sale on the card still has to be done.' : 'There is no open position to look after.');
  }
  // Against chance (decided 22 Dec 2026): the record's own predictions moved to other days - one shift for every
  // instrument - and traded again by the same rules (MarketTrader.py shift_reference); the share of those shifts the
  // trader beat is shown only where the record says it can be read (about 60 game days and 20 positions), else "too
  // short to read against chance". A record without random_method was written before that day: its figure is the
  // positions laid on random days, which read a trader without skill as worse than chance about four times too
  // often - never shown, the next run replaces it.
  const ref = trader.random_reference || {};
  const chance = { shifted: long.random_method === 'shift', runs: 0, readable: false, note: null,
    min: { days: num(ref.min_days) || 60, positions: num(ref.min_positions) || 20 } };
  chance.runs = chance.shifted ? num(long.random_runs) || 0 : 0;
  chance.readable = Boolean(positions) && chance.shifted && long.random_readable === true && num(long.random_beaten) !== null && num(long.random_mean) !== null;
  chance.note = !positions || chance.readable ? null : chance.shifted ? 'too short to read against chance' : 'comes with the next run';
  if (!positions) {
    lines.record = `No position yet${since ? `: the trader started on ${since}, without positions` : ''}.`;
  } else {
    lines.record = `${signed(num(long.total) || 0)} ${unit} over ${plural(positions, 'position', 'positions')}`
      + ` (${num(long.wins) || 0} of ${positions - openCount} closed won, ${openCount} still open and counted at the last close), costs included.`
      + (num(long.live_positions) !== null && long.live_positions < positions ? ` ${long.live_positions} of them were decided before ${at} of their day; the others were filled in afterwards.` : '');
    if (trader.totals && num(trader.totals.hold) !== null) lines.hold = `Buying every one on the first day and holding: ${signed(trader.totals.hold)} ${unit}.`;
    if (chance.readable) {
      lines.random = `The same predictions moved to other days and traded by the same rules: ${signed(long.random_mean)} ${unit} on average; the trader did better than ${Math.round(long.random_beaten * 100)}% of the ${plural(chance.runs, 'shift', 'shifts')}.`;
    } else if (chance.shifted) {
      lines.random = `Too short to read against chance: ${plural(num(trader.days) || 0, 'game day', 'game days')} and ${plural(positions, 'position', 'positions')} so far; it takes about ${chance.min.days} and ${chance.min.positions}.`;
    }
  }
  // the figures under the card (decision 18 Nov 2026): the long positions' record as tiles, charts and tables, in place
  // of the day and week games' figures. The series is the record's own (MarketTrader.py day_values, schema 2 on):
  // without it the charts wait for the next run.
  const longs = Object.keys(trader.symbols).flatMap((symbol) => ((trader.symbols[symbol] || {}).positions || []).filter((q) => q && q.side > 0).map((q) => ({ symbol, q })));
  const closed = longs.filter(({ q }) => q.exit).sort((x, y) => (x.q.exit < y.q.exit ? 1 : x.q.exit > y.q.exit ? -1 : x.symbol.localeCompare(y.symbol)))
    .map(({ symbol, q }) => ({ symbol, bought: q.entry, sold: q.exit, days: num(q.held), reason: q.reason || null, reasonText: TRADER_SOLD[q.reason] || q.reason_text || 'sold',
      movePct: round2(q.move), pnl: round2(q.money) || 0, entryPrice: num(q.entry_price), exitPrice: num(q.exit_price), live: q.live === true }));
  const perCoin = Object.keys(trader.symbols).map((symbol) => {
    const mine = closed.filter((q) => q.symbol === symbol), s = trader.symbols[symbol] || {};
    const open = s.open && s.open.side > 0 ? s.open : null;
    return { symbol, pnl: round2(mine.reduce((sum, q) => sum + q.pnl, 0) + (open ? num(open.money) || 0 : 0)), positions: mine.length + (open ? 1 : 0), won: mine.filter((q) => q.pnl > 0).length };
  }).filter((r) => r.positions > 0);
  const series = Array.isArray(trader.series) ? trader.series.filter((x) => x && x.date && num(x.long) !== null) : [];
  const cumulative = series.map((x) => ({ date: x.date, plan: round2(x.long), market: round2(x.hold) }));
  const daily = series.map((x, i) => ({ date: x.date, pnl: round2(x.long - (i ? series[i - 1].long : 0)),
    market: num(x.hold) === null ? null : round2(x.hold - (i ? num(series[i - 1].hold) || 0 : 0)) }));
  const ranked = [...perCoin].sort((x, y) => y.pnl - x.pnl);
  const total = positions ? round2(num(long.total) || 0) : null, hold = positions && trader.totals && num(trader.totals.hold) !== null ? round2(trader.totals.hold) : null;
  const won = closed.filter((q) => q.pnl > 0).length;
  const status = {
    since: trader.from || null, days: num(trader.days) || 0, total, hold, ahead: total !== null && hold !== null ? round2(total - hold) : null,
    positions, closed: closed.length, won, lost: closed.length - won, winRate: closed.length ? won / closed.length : null,
    open: openCount, toBuy: rows.filter((r) => r.state === 'buy').length, toSell: rows.filter((r) => r.state === 'sell').length,
    bestCoin: ranked.length ? ranked[0] : null, worstCoin: ranked.length > 1 ? ranked[ranked.length - 1] : null,
    randomBeaten: chance.readable ? long.random_beaten : null, randomMean: chance.readable ? round2(long.random_mean) : null,
    randomRuns: chance.runs, randomNote: chance.note, randomMin: chance.min, stake: num(trader.stake),
  };
  const stopHelp = stopPct === null ? 'There is no stop.'
    : standing ? `The stop is a stop-market sell order ${stopPct}% under ${rules.trail ? 'the best close since the buy; it only moves up, once a morning' : 'the buy price; it does not move'}. It stands at the exchange and can sell during the day.`
      : `The stop is ${stopPct}% under ${rules.trail ? 'the best close since the buy and only moves up' : 'the buy price and does not move'}. It is read on the close: after a close under it the trader sells the next morning, so there is no standing order to place.`;
  return {
    from: trader.from || null, day: running, dayText: dayText(running), bookAt: at, booked, past,
    stateText: past ? `last instructions: ${dayText(running)}` : `for ${today === running ? 'today' : dayText(running)} · ${booked ? `the record traded at ${at}` : `the record trades at ${at}`}`,
    rows, lines, status, daily, cumulative, perCoin, closed, generatedAt: trader.generated_at || null,
    help: [
      `One decision a morning for each ${market === 'crypto' ? 'coin' : 'share'}, to be carried out around ${at} Belgian time; the record books it at that hour's price.`,
      `Buy: the day prediction is up ${persist} mornings running and the week and month predictions are up too.`,
      'Hold: as long as the week and month predictions are not both against it, whatever the day prediction says.',
      `Sell: the week and month predictions are both against it, the stop${num(rules.longest) !== null ? `, or ${rules.longest} ${heldDays} held` : ''}.`,
      ...(waits.length ? [`A prediction is followed only from a model whose positions made more than the market's on the same days: on average, over its last 60 settled days, weeks or months, by more than three standard errors. That is a lead luck alone rarely gives. Without such a model the prediction shows as a dash and nothing is bought on it.`] : []),
      stopHelp,
      ...(trader.dividends && trader.dividends.from ? [`A share held into its ex-dividend day (from ${dayText(trader.dividends.from)} on) counts the dividend after ${Math.round((num(trader.dividends.withholding) || 0) * 100)}% tax in its money, and its stop is lowered with the dividend. The move shown is the price's.`] : []),   // 2026-12-23
      `Paper money: ${num(trader.stake) === null ? '' : `${trader.stake} ${unit} a position, `}long positions only. The record is what these rules made on paper since ${since || 'the start'}, not what a reader made.`,
    ],
  };
}

const SKIP_TEXT = {
  'target below fees': (s, minGap) => `No order: the call${s.bin !== null ? ` (bin ${s.bin})` : ''} aims at less than the ${pctText(minGap * 100).replace('+', '')} above the last close that two fees and a margin need.`,
  'already reached': (s) => `No order: the price was already above the limit${s.limit !== null ? ` ${priceText(s.limit)}` : ''} when the card appeared; the move happened before the card.`,
  'too close to the limit': (s, minGap) => `No order: the price was within ${pctText(minGap * 100).replace('+', '')} of the limit${s.limit !== null ? ` ${priceText(s.limit)}` : ''} when the card appeared: two fees would eat the gain.`,
  'no target': () => 'No order: the call is the open-ended lowest bin, which has no lower edge to place a limit at.',
  "published after the interval's end": () => 'No order: the card appeared after its day had ended.',
};
// the same reasons in a table cell's few words (the order rows' compact cells, 31 Oct 2026)
const SKIP_SHORT = { 'target below fees': 'gain too small for the fees', 'already reached': 'limit already reached', 'too close to the limit': 'too close to the limit',
  'no target': 'no limit for this call', "published after the interval's end": 'the card came too late', 'daily call not up': "Monday's call not up",
  'price within 1 % of the limit': 'too close to the limit', 'less than 24 h left': 'under 24 h left' };
const skipShort = (reason) => SKIP_SHORT[reason] || reason || 'no order';
// An order row's two cells, each from the reader's side (31 Oct 2026: the table stays compact, every cell an
// instruction): Buy = what to do if you do not have the coin, Sell = what to do if you do. The long branches stay as
// the cells' title.
const buyCell = (chip, sub, extra = {}) => ({ chip, tone: chip === 'Buy now' || chip === 'Still good to enter' ? 'act' : 'flat', sub, ...extra });
const DONT = "Don't buy";
// the limit's distance from a price as a reader computes it (simple percent; the record's limit_pct is a log move)
const limitPctOf = (limit, from, logPct) => (num(limit) !== null && num(from) !== null && from > 0 ? round2((limit / from - 1) * 100) : (num(logPct) !== null ? round2((Math.exp(logPct / 100) - 1) * 100) : null));
const skipText = (s, minGap) => (SKIP_TEXT[s.reason] ? SKIP_TEXT[s.reason](s, minGap) : `No order: ${s.reason || 'no reason recorded'}.`);
const EXIT_WORDS = { limit: 'limit filled', early: 'daily call not up, at market', 'next card': 'next card, at market', fallback: 'no next card, at market (fallback)', close: '00:00 UTC close' };
// a closed order's exit, as the closed positions name it: "limit filled Thu 15 Oct 17:00", "next card, at market Fri 16 Oct 11:02"
function orderExitText(q) {
  const at = dateOf(q.exitAt);
  const word = EXIT_WORDS[q.exitKind] || 'sold';
  return `${word}${at ? ` ${stampText(at)}` : ''}${q.rolls ? ` · rolled ${q.rolls}×` : ''}${q.estimated ? ' · time estimated' : ''}`;
}
// the variant each card showed (record.shown); the primary where an interval is not listed
const shownVariant = (o, interval) => { const s = o.record.shown.find((x) => x.interval === interval); return s ? s.variant : o.primary; };

// The order book's closed positions from `from` on, as the user record counts them: the main book of the variant each
// card showed, live orders only. A day position is booked on the day it closed (a rolled one spans days), a week
// position on its week's close.
function orderPositions(o, game, keep) {
  if (!o || !keep) return [];
  const out = [];
  Object.entries(o.books).forEach(([variant, book]) => book.orders.forEach((q) => {
    if (q.kind !== 'main' || q.status !== 'closed' || !q.live || q.money === null || !keep(q.interval) || shownVariant(o, q.interval) !== variant) return;
    const movePct = q.move !== null ? round2((Math.exp(q.move) - 1) * 100) : null;
    out.push({ closed: game === 'day' ? q.days[q.days.length - 1] : q.interval, symbol: q.symbol, game, model: q.model, movePct, pnl: round2(q.money), exit: orderExitText(q),
      raw: q.money, card: q.interval, scale: q.scale,   // the card that placed it and a sized row's size: internal (orderItems), stripped with raw
      rule: 'orders', exitKind: q.exitKind, estimated: q.estimated, entryAt: q.entryAt, entryPrice: q.entryPrice, exitPrice: q.exitPrice, rolls: q.rolls,
      sold: q.exitAt ? dayKey(new Date(q.exitAt)) : undefined });
  }));
  return out;
}
// buying every coin at each card's publication, sold at the same deadline (the order book's benchmark), from `from` on
const orderBench = (o, keep) => (o && keep ? o.benchmark.points.filter((p) => keep(p.interval) && p.closed) : []);
// a week interval is its close (the Sunday); it counts under the order book when its first day is on or after `from`
const prevDayOf = (day) => { const d = new Date(`${day}T12:00:00Z`); return Number.isNaN(d.getTime()) ? '' : new Date(d.getTime() - DAY_MS).toISOString().slice(0, 10); };
const weekFirst = (sunday) => { const d = new Date(`${sunday}T12:00:00Z`); return Number.isNaN(d.getTime()) ? '' : new Date(d.getTime() - 6 * DAY_MS).toISOString().slice(0, 10); };

// The order positions and the benchmark as matchedExposure's days: one item per card - the orders it placed (a sized
// row's sizes added up) and their money, against buying every coin at that card. An order whose card has no benchmark
// point is left out of the comparison (unmatched), never held against nothing.
function orderItems(positions, bench) {
  const byCard = {};
  bench.forEach((p) => { byCard[p.interval] = { pnl: 0, exposure: 0, market: p.money, marketPositions: p.coins }; });
  positions.forEach((q) => {
    const e = byCard[q.card] || (byCard[q.card] = { pnl: 0, exposure: 0, market: null, marketPositions: 0 });
    e.pnl += q.raw; e.exposure += num(q.scale) !== null && q.scale > 0 ? q.scale : 1;
  });
  return Object.values(byCard);
}
// a matched comparison as the lines print it: the plan minus the same exposure, its standard error, and the verdict
// in words - 'ahead' / 'behind' only outside one standard error (markets.matchedExposure, decision 2026-12-22)
// (short: the order lines repeat it per game in the user payload; `unmatched` and `approximate` only when they say something)
function matchedOut(m, approximate = false) {
  return { days: m.days, matched: round2(m.matched), diff: m.days ? round2(m.diff) : null, se: round2(m.se), verdict: m.verdict,
    exposure: Math.round(m.exposure * 100) / 100, marketPositions: m.marketPositions,
    ...(m.unmatched ? { unmatched: m.unmatched } : {}), ...(approximate ? { approximate: true } : {}) };
}
const matchedText = (m, unit, what) => (m.diff === null ? '' : `${what}: ${signed(m.matched)} ${unit}; the difference ${signed(m.diff)}${m.se !== null ? ` ± ${Math.abs(m.se).toFixed(2)}` : ''} ${unit}`
  + `${m.verdict === 'no difference' ? ' - no difference' : m.verdict ? ` - ${m.verdict}` : ' - one card, too few to read'}.`);

// "Following this card so far" for one game: the counts of the order positions (the closed table's rows) and their
// money; buying every coin at every card as a labelled fact with its own position count; the comparison on the same
// number of positions (orderItems, 2026-12-22: the bare difference was mostly the positions not taken); and the old
// record's positions before `from`.
function orderSoFar(positions, bench, game, from, old, cons, unit, { newcomer = false } = {}) {
  const count = (kind) => positions.filter((q) => q.exitKind === kind).length;
  const days = new Set(positions.map((q) => q.closed)).size;
  const total = positions.reduce((s, q) => s + q.raw, 0);
  const market = bench.reduce((s, p) => s + p.money, 0);
  const marketPositions = bench.reduce((s, p) => s + (p.coins || 0), 0);
  const estimated = positions.filter((q) => q.estimated).length;
  const all = matchedOut(matchedExposure(orderItems(positions, bench)));
  // the line's own fields say the rest (orders, total, marketPositions, cards)
  const matched = { matched: all.matched, diff: all.diff, se: all.se, verdict: all.verdict, exposure: all.exposure, ...(all.unmatched ? { unmatched: all.unmatched } : {}) };
  const s = { from, orders: positions.length, days, filled: count('limit'), nextCard: count('next card'), fallback: count('fallback'), early: count('early'),
    total: round2(total), market: bench.length ? round2(market) : null, marketPositions, cards: bench.length, matched, estimated, before: old };
  const lag = cons && cons.publishLagFallbackMin !== null ? cons.publishLagFallbackMin : 15;
  const parts = [`${s.filled} filled at the limit`];
  if (game === 'week') parts.push(`${s.early} sold on a flat or down daily call`, `${s.nextCard + s.fallback} sold at the week's end`);
  else parts.push(`${s.nextCard} sold at market when the next card appeared`);
  if (game === 'day' && s.fallback) parts.push(`${s.fallback} sold at the fallback time (no next card)`);
  const what = game === 'week' ? `${plural(s.orders, 'order', 'orders')} over ${plural(days, 'week', 'weeks')}` : `${plural(s.orders, 'order', 'orders')} on ${plural(days, 'day', 'days')}`;
  const cardWord = game === 'week' ? 'week card' : 'card';
  const head = s.orders
    ? `${what}: ${parts.join(', ')}; ${signed(total)} ${unit}. Buying every coin at every ${cardWord}: ${s.market !== null ? `${signed(market)} ${unit} over ${plural(marketPositions, 'position', 'positions')} on ${plural(bench.length, cardWord, `${cardWord}s`)}` : '—'}.`
      + ` ${matchedText(matched, unit, `As many positions as the orders, at each card's average coin`)}`
    : `no order closed yet since ${dayText(from)}.`;
  const caveat = s.orders
    ? ` Paper money, bought at the price when each card appeared${estimated ? ` (${estimated === s.orders ? (estimated === 1 ? 'its card time' : 'every card time') : `${estimated} of them with a card time`} estimated at ${lag} min after the ticket: publication was not recorded before 30 Oct)` : ''}; 0.1% fee per leg.`
    : '';
  const before = old && old.positions
    ? ` Before ${dayText(from)}, under the old rule (${game === 'week' ? 'the week book bought at Monday 00:00 UTC' : 'bought at 00:00 UTC, before the ticket was up'}): ${plural(old.positions, 'position', 'positions')}, ${signed(old.total)} ${unit}.`
    : '';
  s.text = `${head}${caveat}${before}${game === 'week' && s.orders ? ' Late entries are not in this line; see below.' : ''}`
    + `${game === 'day' && newcomer && s.orders ? ' Newcomer entries are not in this line; see below.' : ''}`;
  return s;
}

// The day's newcomer ledger from `keep` on (31 Oct 2026; MarketOrders newcomer_entry): every newcomer entry a roll card
// showed, in the variant that card showed, live ones only - its own labelled line, never part of "following this card
// so far". `rows` are the ledger's positions (closed, open, pending) the line counts; `notPlaced` the entries the
// fresh-order tests refused (counted, never positions).
function newcomerRecordOf(o, keep, unit) {
  if (!o || !o.newcomer || !keep) return null;
  const rows = [];
  let notPlaced = 0;
  Object.entries(o.newcomer).forEach(([variant, book]) => book.orders.forEach((q) => {
    if (q.kind !== 'newcomer' || !q.live || !keep(q.interval) || shownVariant(o, q.interval) !== variant) return;
    if (['closed', 'open', 'pending'].includes(q.status)) rows.push(q);
    else if (q.status === 'skip') notPlaced += 1;
  }));
  const closed = rows.filter((q) => q.status === 'closed');
  const total = round2(closed.reduce((s, q) => s + (q.money || 0), 0));
  const r = { shown: rows.length, closed: closed.length, open: rows.length - closed.length, filled: closed.filter((q) => q.exitKind === 'limit').length, total, notPlaced,
    rows: rows.map((q) => ({ interval: q.interval, symbol: q.symbol, status: q.status, entryPrice: q.entryPrice, limit: q.limit, exitKind: q.exitKind, money: q.money === null ? null : round2(q.money) })) };
  r.text = `Newcomer entries so far (a separate record): ${plural(r.shown, 'shown', 'shown')}${r.open ? ` (${r.open} still open)` : ''}, ${r.closed ? `${signed(total)} ${unit} on the closed ones` : 'none closed yet'}, `
    + `each counted from the price when that day's card appeared${notPlaced ? `; ${plural(notPlaced, 'entry', 'entries')} not placed (under the fee margin)` : ''}.`;
  return r;
}

// The day card's order rows from MarketOrders.orders_now. Every line is written from the READER's side (31 Oct
// 2026): never the book's state as a bare status ("held", "hold (rolled)" read as "you hold it"), but one branch per
// reader situation, each labelled "If you bought ..." / "If you did not buy ...", and a branch invites only what a
// ledger books. A roll (D5) continues yesterday's position; the reader who did not buy yesterday is told to buy now -
// the NEWCOMER entry, booked in its own ledger (MarketOrders newcomer_entry, 31 Oct 2026), never in "following
// this card so far" - or, when that entry is not placed, why, in the reader's words. A call that is not up is a chip,
// as before. `status` stays the book's code (the client maps it to a chip; order.chip is the reader's words).
const branch = (who, text, extra = {}) => ({ who, text, ...extra });
const textOf = (branches) => branches.map((b) => (b.who ? `${b.who}: ${b.text}` : b.text)).join(' ');
function dayOrderRows(o, view, now, unit) {
  const n = o.now;
  const variant = n.variant || o.primary;
  const book = o.books[variant] || null;
  const pub = dateOf(n.publishedAt);
  const fallback = dateOf(n.deadlineFallback);
  const close = closeMoment('crypto', n.interval);
  const minGap = o.constants.minGap !== null ? o.constants.minGap : 0.003;
  const minGapText = pctText(minGap * 100).replace('+', '');
  const rows = [], none = [];
  const recordBought = pub && now - pub > HOUR_MS;
  const deadline = fallback ? `if it has not filled when tomorrow's card appears (by ${when(fallback, now)} at the latest), sell at market` : 'if it has not filled when tomorrow\'s card appears, sell at market';
  view.instruments.filter((i) => i.active).forEach((inst) => {
    const sym = inst.symbol;
    const s = n.symbols[sym];
    if (!s) return;
    if (s.status === 'no order' && s.call !== 'up') { none.push({ symbol: sym, call: s.call === 'down' ? 'down' : 'flat' }); return; }
    const call = inst.next.find((p) => p.model === n.model) || null;
    const q = book ? book.orders.find((x) => x.kind === 'main' && x.symbol === sym && x.days.includes(n.interval)) || null : null;
    // the record's exit counts once it has happened (a record read back in time - a test, a preview - knows later fills)
    const exited = Boolean(q && q.status === 'closed' && dateOf(q.exitAt) && dateOf(q.exitAt) <= now);
    const entry = q && q.entryPrice !== null ? q.entryPrice : s.entryPrice;
    const pctOf = (v) => (v === null || entry === null || entry <= 0 ? null : round2((v / entry - 1) * 100));
    const limitPct = limitPctOf(s.limit, entry, s.limitPct);
    const order = { variant, limit: s.limit, limitPct, entryPrice: entry, entryAt: q ? q.entryAt : null, publishedAt: n.publishedAt, estimated: n.estimated,
      deadlineAt: fallback ? fallback.toISOString() : null, deadlineText: fallback ? when(fallback, now) : null, exitRule: 'at the limit, or at market when tomorrow\'s card appears',
      skipReason: null, heldSince: s.heldSince, rolls: q ? q.rolls : 0, belowEntry: false, exitKind: exited ? q.exitKind : null,
      exitAt: exited ? q.exitAt : null, exitPrice: exited ? q.exitPrice : null, money: exited ? round2(q.money) : null, provisional: s.provisional, chip: '', branches: [], text: '', cells: null,
      newcomer: null };
    const row = {
      symbol: sym, game: 'day', status: 'buy now', statusText: '', buyText: 'now',
      openRate: entry, openRateNote: `the price when the card appeared${pub ? `, ${clock(pub)}` : ''}${n.estimated ? ' (time estimated)' : ''}: the record's entry`,
      band: call ? { low: call.low, high: call.high, bin: call.bin, lowPct: pctOf(call.low), highPct: pctOf(call.high) } : null,
      profitPct: null, profitPctClose: null, sellText: 'at the limit', sellAt: fallback ? fallback.toISOString() : null,
      sellNote: fallback ? `or at market at the next card, ${when(fallback, now)} at the latest` : 'or at market at the next card',
      guard: null, since: null, modelsUp: { up: inst.next.filter((p) => isUp(p, view.k)).length, of: inst.next.length }, size: null, order,
    };
    const since = s.heldSince ? dayText(s.heldSince) : 'yesterday';
    // who holds the coin into this card: the main position bought on `since`'s card, and newcomer entries of later
    // roll cards. "yesterday" when the position was bought on the card just before this one
    const yesterday = Boolean(s.heldSince && s.heldSince === prevDayOf(n.interval));
    const held = s.newcomersHeld || [];
    const heldWho = yesterday
      ? `If you bought ${sym} yesterday${entry !== null ? ` (at about ${priceText(entry)} ${unit})` : ''}`
      : `If you bought ${sym} on an earlier card and still have it (the record bought it on ${since}'s card${entry !== null ? ` at about ${priceText(entry)} ${unit}` : ''}`
        + `${held.length ? `; newcomer entries ${held.map((h) => `on ${dayText(h.since)}'s card${h.entryPrice !== null ? ` at about ${priceText(h.entryPrice)} ${unit}` : ''}`).join(' and ')}` : ''})`;
    const freshWho = yesterday ? `If you did not buy ${sym} yesterday` : `If you do not have ${sym} from an earlier card`;
    const noPosition = () => { row.buyText = '—'; row.sellText = '—'; row.sellAt = null; row.sellNote = null; row.openRate = null; row.openRateNote = 'no position'; };
    const limitText = `limit ${priceText(s.limit)}`;
    const atNext = 'else at market at the next card';
    if (s.status === 'no order') {
      row.status = 'no order'; noPosition();
      order.skipReason = s.reason; order.chip = 'No order';
      order.branches = [branch('', skipText(s, minGap))];
      order.cells = { buy: buyCell('No order', skipShort(s.reason)), sell: null };
    } else if (s.status === 'sell now') {
      row.status = 'sell now'; row.buyText = '—'; row.sellText = 'now'; row.sellNote = 'at market';
      order.chip = 'If bought: sell now';
      order.cells = { buy: buyCell(DONT, s.call === 'up' ? 'too close to the limit' : 'call not up'),
        sell: { chip: 'Sell now', tone: 'down', text: '', subs: ['if you bought it', 'at market, cancel your limit'] } };
      const sellWho = held.length ? heldWho : `If you bought ${sym} on ${since}'s card`;
      // the position ends at this card: called up again but the new limit is too close (D5 refused), or not called up
      const upAgain = s.call === 'up';
      order.branches = [
        branch(sellWho, upAgain
          ? `sell at market now - cancel your limit first. Today's card calls ${sym} up again, but its new limit would be less than ${minGapText} above the price, which two fees would eat.`
          : `sell at market now - cancel your limit first. Today's card does not call ${sym} up (${s.call || 'no call'}).`),
        branch(held.length ? freshWho : `If you did not buy ${sym} on ${since}'s card`, upAgain
          ? 'no order today: for the same reason, a new buy at this card would not clear the fees.'
          : 'no order today: today\'s call is not up.'),
      ];
    } else if (exited) {
      row.status = 'sold'; row.buyText = '—'; row.sellText = '—'; row.sellNote = null;
      const move = q.move !== null ? pctText((Math.exp(q.move) - 1) * 100) : null;
      const how = q.exitKind === 'limit' ? `your limit filled ${stampText(dateOf(q.exitAt))} at ${priceText(q.exitPrice)} ${unit}` : `the record sold at market ${stampText(dateOf(q.exitAt))} at ${priceText(q.exitPrice)} ${unit}`;
      order.chip = q.exitKind === 'limit' ? 'Limit filled' : 'Sold';
      order.cells = { buy: buyCell(DONT, q.exitKind === 'limit' ? 'limit already reached' : 'wait for the next card'),
        sell: { text: q.exitKind === 'limit' ? 'Done: limit filled' : 'Done: sold at market', subs: [stampText(dateOf(q.exitAt))] } };
      // a rolled position: the holders from an earlier card and today's newcomers share the limit, each with its own price
      const rolled = s.status === 'hold (rolled)';
      order.branches = [
        rolled
          ? branch(`If you bought ${sym} on an earlier card or on this card`, `${how} - nothing more to do.`)
          : branch(`If you bought ${sym} on this card`, `${how}${move ? `, ${move} from the card's price` : ''} (${signed(q.money)} ${unit} on the record) - nothing more to do.`),
        branch(`If you have not bought ${sym}`, `no order now: the limit has already been reached. Wait for tomorrow's card.`),
      ];
    } else if (s.status === 'hold (rolled)') {
      row.status = 'hold (rolled)';
      order.belowEntry = s.limit !== null && entry !== null && s.limit < entry;
      const nc = s.newcomer;
      const ncBuy = Boolean(nc && nc.status === 'buy now');
      row.buyText = ncBuy ? 'now' : '—';
      // the entry shown is the earlier card's (the position continues), not today's card price
      row.openRateNote = `the price when ${since}'s card appeared: the record's entry${ncBuy && nc.entryPrice !== null ? `; a newcomer buys at today's card price, about ${priceText(nc.entryPrice)}` : ''}`;
      order.chip = ncBuy ? 'Keep, or buy now' : 'If bought: keep';
      const keep = branch(heldWho,
        `keep it; replace your sell limit with ${priceText(s.limit)} ${unit} (${pctText(limitPct)} from that buy price); ${deadline}.`
        + (order.belowEntry ? ` This limit is below your buy price: a fill sells at a loss of about ${pctText(limitPct).replace(/^[+−-]/, '')}.` : ''),
        { belowEntry: order.belowEntry });
      let fresh;
      if (ncBuy) {
        const ncPct = limitPctOf(nc.limit, nc.entryPrice, nc.limitPct);
        order.newcomer = { limit: nc.limit, limitPct: ncPct, entryPrice: nc.entryPrice, skipReason: null, provisional: nc.provisional };
        fresh = branch(freshWho, `buy now at market (about ${priceText(nc.entryPrice)} ${unit}${recordBought ? `; the newcomer record bought at ${clock(pub)} at that price` : ''}), `
          + `sell limit ${priceText(nc.limit)} ${unit} (${pctText(ncPct)} from the card's price); ${deadline}. A separate record counts these newcomer entries, not "following this card so far".`
          + (nc.provisional ? ' The record\'s price at this card is provisional; its money settles on the next update.' : ''));
      } else if (nc) {
        order.newcomer = { limit: nc.limit, limitPct: null, entryPrice: nc.entryPrice, skipReason: nc.reason, provisional: nc.provisional };
        fresh = branch(freshWho, skipText({ ...nc, bin: s.bin }, minGap).replace(/^No order: /, 'no order today: '));
      } else {
        // a record from before the newcomer ledger (31 Oct 2026): it booked no entry, so the card invites none
        fresh = branch(freshWho, 'no new order today: today\'s card continues that position, it does not open a new one.');
      }
      order.branches = [keep, fresh];
      // the newcomer places the card's limit; the earlier buyer moves theirs to it (the same price when the two agree)
      const ncOwn = ncBuy && nc.limit !== null && nc.limit !== s.limit;
      order.cells = {
        buy: ncBuy ? buyCell('Buy now', ncOwn ? `market order, limit ${priceText(nc.limit)}` : 'market order') : buyCell(DONT, nc ? skipShort(nc.reason) : 'continues an earlier buy'),
        sell: { text: `Hold · move limit to ${priceText(s.limit)}`, subs: [ncBuy && !ncOwn ? 'bought earlier? move it; just bought? place it' : 'if you bought it earlier', atNext],
          warn: order.belowEntry ? 'below your buy price: a fill is a loss' : null },
      };
    } else {
      // the card's buy: a market order while its day runs; after the day's close the record keeps it until the next card
      const dayOver = Boolean(close && now >= close);
      row.status = dayOver ? 'held' : 'buy now';
      row.buyText = dayOver ? '—' : 'now';
      const keep = branch(`If you bought ${sym} on this card`, `keep your sell limit at ${priceText(s.limit)} ${unit}; ${deadline}.`);
      if (dayOver) {
        order.chip = 'If bought: keep';
        order.branches = [keep, branch(`If you have not bought ${sym}`, 'no order now: this card\'s day has ended. Wait for tomorrow\'s card.')];
        order.cells = { buy: buyCell(DONT, "the card's day has ended"), sell: { text: `Hold · keep ${limitText}`, subs: ['if you bought it', atNext] } };
      } else {
        order.chip = 'Buy now';
        order.cells = { buy: buyCell('Buy now', 'market order'), sell: { text: `Sell ${limitText}`, subs: [`${pctText(limitPct)} · ${atNext}`] } };
        order.branches = [
          branch(`If you have not bought ${sym} today`, `buy now at market (about ${priceText(entry)} ${unit}${recordBought ? `; the record bought at ${clock(pub)} at that price` : ''}). `
            + `Place a sell limit at ${priceText(s.limit)} ${unit} (${pctText(limitPct)} from the card's price); ${deadline}.`),
          keep,
        ];
      }
    }
    // a sale or roll at this card booked on the last stored minute (MarketOrders "provisional"): its money comes later
    if (s.provisional && (s.status === 'sell now' || s.status === 'hold (rolled)') && order.branches[0]) {
      order.branches[0].text += ' The record\'s price at this card is provisional; its money settles on the next update.';
    }
    order.text = textOf(order.branches);
    row.statusText = order.text;
    rows.push(row);
  });
  return { rows, none };
}

// The week card's order rows (MarketOrders.orders_now, week), from the reader's side as the day card: a coin bought on
// the week card (the week call and Monday's daily call up, D4) keeps its limit and is sold at market on a flat or down
// daily card (D2), never bought back (D3); "if you have not bought it this week" is a branch only while the running day's
// card shows the late entry (D7: today's card, the price at least 1% below the limit, 24 h left) - its own record.
function weekOrderRows(o, w, nextDay, now, unit) {
  const n = o.now;
  const variant = n.variant || o.primary;
  const book = o.books[variant] || null;
  const lateBook = o.late ? o.late[variant] || null : null;
  const pub = dateOf(n.publishedAt);
  const fallback = dateOf(n.deadlineFallback);
  const firstClose = n.firstDay ? closeMoment('crypto', n.firstDay) : null;
  const minGap = o.constants.minGap !== null ? o.constants.minGap : 0.003;
  const lateGap = o.constants.lateMinGap !== null ? o.constants.lateMinGap : 0.01;
  const leftMs = o.constants.lateMinLeftHours !== null ? o.constants.lateMinLeftHours * HOUR_MS : 24 * HOUR_MS;
  const rows = [], none = [], late = [];
  const nextCard = fallback ? `when next Monday's card appears (by ${when(fallback, now)} at the latest)` : "when next Monday's card appears";
  const lateToday = Boolean(n.runningDay && n.runningDay === nextDay && n.runningDay !== n.firstDay && fallback && fallback - now >= leftMs);
  const weekCard = (extra) => `this week's card${pub || extra ? ` (${[pub ? stampText(pub) : '', extra || ''].filter(Boolean).join(', ')})` : ''}`;
  const lateGapText = `${round2(lateGap * 100)}%`;
  w.instruments.filter((i) => i.active).forEach((inst) => {
    const sym = inst.symbol;
    const s = n.symbols[sym];
    if (!s) return;
    if (s.status === 'no order' && s.call !== 'up') { none.push({ symbol: sym, call: s.call === 'down' ? 'down' : 'flat' }); return; }
    const call = inst.next.find((p) => p.model === n.model) || null;
    const q = book ? book.orders.find((x) => x.kind === 'main' && x.symbol === sym && x.interval === n.interval) || null : null;
    const entry = q && q.entryPrice !== null ? q.entryPrice : s.entryPrice;
    const pctOf = (v) => (v === null || entry === null || entry <= 0 ? null : round2((v / entry - 1) * 100));
    const limitPct = limitPctOf(s.limit, entry, s.limitPct);
    const exitAt0 = dateOf(s.exitAt || (q && q.status === 'closed' ? q.exitAt : null));
    const closedNow = Boolean((s.state === 'closed' || (q && q.status === 'closed')) && exitAt0 && exitAt0 <= now);
    const order = { variant, limit: s.limit, limitPct, entryPrice: entry, entryAt: q ? q.entryAt : null, publishedAt: n.publishedAt, estimated: n.estimated,
      deadlineAt: fallback ? fallback.toISOString() : null, deadlineText: fallback ? when(fallback, now) : null,
      exitRule: "at the limit, at market on a flat or down daily card, or at market when next Monday's card appears", skipReason: null, heldSince: null, rolls: 0, belowEntry: false,
      exitKind: closedNow ? s.exitKind || (q ? q.exitKind : null) : null, exitAt: closedNow ? exitAt0.toISOString() : null,
      exitPrice: closedNow && q ? q.exitPrice : null, money: closedNow ? (s.money !== null ? round2(s.money) : (q ? round2(q.money) : null)) : null, provisional: false,
      chip: '', branches: [], text: '', cells: null };
    const row = {
      symbol: sym, game: 'week', status: 'buy now', statusText: '', buyText: 'now',
      openRate: entry, openRateNote: `the price when the week card appeared${pub ? `, ${stampText(pub)}` : ''}${n.estimated ? ' (time estimated)' : ''}: the record's entry`,
      band: call ? { low: call.low, high: call.high, bin: call.bin, lowPct: pctOf(call.low), highPct: pctOf(call.high) } : null,
      profitPct: null, profitPctClose: null, sellText: 'at the limit', sellAt: fallback ? fallback.toISOString() : null,
      sellNote: fallback ? `or at market on a flat or down daily card, or at the next week card (${when(fallback, now)} at the latest)` : 'or at market on a flat or down daily card, or at the next week card',
      guard: null, since: null, modelsUp: { up: inst.next.filter((p) => isUp(p, w.k)).length, of: inst.next.length }, size: null, order,
    };
    const sellRule = `Sell at market if a daily card turns ${sym} flat or down (cancel the limit first); if it has not filled ${nextCard}, sell at market.`;
    const noPosition = () => { row.buyText = '—'; row.sellText = '—'; row.sellAt = null; row.sellNote = null; row.openRate = null; row.openRateNote = 'no position'; };
    // the late entry on today's card, as a branch for a reader who has not bought the coin this week
    const l = n.late[sym] || null;
    let lateBranch = null;
    if (l && l.shown && lateToday && l.price !== null && l.limit !== null) {
      const entry1 = { symbol: sym, price: l.price, limit: l.limit, gapPct: l.gapPct, minGapPct: lateGap * 100, day: n.runningDay };
      lateBranch = branch(`If you have not bought ${sym} this week`,
        `still good to enter now - today's daily call is up and the price is ${pctText(l.gapPct).replace('+', '')} below the limit. Buy at market (about ${priceText(l.price)} ${unit}), `
        + `sell limit ${priceText(l.limit)} ${unit}, sell at market if a daily card turns ${sym} flat or down, and sell at market ${nextCard} at the latest.`.replace(' at the latest) at the latest.', ' at the latest).'),
        { late: { limit: l.limit, minGapPct: lateGap * 100 } });
      entry1.text = `${lateBranch.who}: ${lateBranch.text}`;
      late.push(entry1);
    }
    const LATE_WHY = { 'daily call not up': "today's daily call is not up", 'price within 1 % of the limit': `the price is within ${lateGapText} of the limit`,
      'less than 24 h left': 'less than 24 h are left before the orders end' };
    const notLate = (monday) => {
      const why = [monday ? "Monday's daily call was not up" : '', l && l.reason ? LATE_WHY[l.reason] || l.reason : ''].filter(Boolean);
      return branch(`If you have not bought ${sym} this week`, `no order today${why.length ? `: ${why.join(', and ')}` : ''}. `
        + `If a later daily call is up while the price is at least ${lateGapText} below the limit and a day or more is left, that day's card says "still good to enter".`);
    };
    // a reader who took an earlier late entry of this week: the same limit, early exit and deadline
    const lateHeld = lateBook ? lateBook.orders.some((x) => x.kind === 'late' && x.symbol === sym && x.interval === n.interval && x.status === 'open') : false;
    const keepWeek = (who) => ({ text: `Hold · keep limit ${priceText(s.limit)}`, subs: [who, 'sell at market on a flat or down call'] });
    const lateBuy = lateBranch ? buyCell('Still good to enter', 'market order', { late: lateBranch.late }) : null;
    // today's reason first: it is what keeps the coin out now (Monday's only while no day card has checked it since)
    const notLateShort = (monday) => buyCell(DONT, l && l.reason ? (l.reason === 'daily call not up' ? "today's call not up" : skipShort(l.reason)) : monday ? "Monday's call not up" : 'wait for an up call');
    const keepOrPlace = 'bought earlier? keep it; buying now? place it';
    const lateKeep = lateHeld ? branch(`If you bought ${sym} on an earlier "still good to enter" line this week`, `keep it; your sell limit stays at ${priceText(s.limit)} ${unit}. ${sellRule}`) : null;
    if (s.status === 'no order') {
      row.status = 'no order'; noPosition();
      order.skipReason = s.reason; order.chip = 'No order';
      order.branches = [branch('', skipText(s, minGap))];
      order.cells = { buy: buyCell('No order', skipShort(s.reason)), sell: null };
    } else if (s.status === 'not bought') {
      row.status = 'not bought'; noPosition();
      order.skipReason = s.reason;
      order.chip = lateBranch ? 'Still good to enter' : 'No order today';
      order.branches = [lateBranch || notLate(s.reason === 'daily call not up'), lateKeep].filter(Boolean);
      order.cells = { buy: lateBuy || notLateShort(s.reason === 'daily call not up'),
        sell: lateHeld ? keepWeek(lateBuy ? keepOrPlace : 'if you entered late') : lateBuy ? { text: `Sell limit ${priceText(l.limit)}`, subs: ['after a late entry', 'at market on a flat or down call'] } : null };
    } else if (closedNow) {
      row.status = 'sold'; row.buyText = '—'; row.sellText = '—'; row.sellNote = null;
      const exitDay = order.exitAt ? fmtWeekday.format(dateOf(order.exitAt)) : '';
      const move = q && q.move !== null ? pctText((Math.exp(q.move) - 1) * 100, 1) : null;
      const money = order.money !== null ? ` (${signed(order.money)} ${unit} on the record)` : '';
      const how = order.exitKind === 'early' ? `it was sold at market on ${exitDay}'s daily card (its call was not up)`
        : order.exitKind === 'limit' ? `your limit filled ${stampText(dateOf(order.exitAt))}` : `it was sold at market ${stampText(dateOf(order.exitAt))}`;
      order.chip = order.exitKind === 'limit' ? 'Limit filled' : 'Sold';
      order.branches = [branch(`If you bought ${sym} on ${weekCard()}`, `${how}${move ? `, ${move}` : ''}${money}. Do not buy it back this week.`), lateBranch || lateKeep].filter(Boolean);
      order.cells = { buy: lateBuy || buyCell(DONT, 'sold this week, no buy-back'),
        sell: lateHeld ? keepWeek(lateBuy ? keepOrPlace : 'if you entered late')
          : lateBuy ? { text: `Sell limit ${priceText(l.limit)}`, subs: ['after a late entry', 'at market on a flat or down call'] }
          : { text: order.exitKind === 'limit' ? 'Done: limit filled' : order.exitKind === 'early' ? 'Done: sold on a down call' : 'Done: sold at market', subs: [order.exitAt ? stampText(dateOf(order.exitAt)) : ''].filter(Boolean) } };
    } else if (s.status === 'sell now') {
      row.status = 'sell now'; row.buyText = '—'; row.sellText = 'now'; row.sellNote = 'at market';
      order.chip = 'If bought: sell now';
      order.branches = [branch(`If you hold ${sym} from ${weekCard()}`, `sell at market now (today's daily call is not up) - cancel your limit first. Do not buy it back this week.`),
        branch(`If you have not bought ${sym} this week`, 'no order.')];
      order.cells = { buy: buyCell(DONT, 'call not up today'), sell: { chip: 'Sell now', tone: 'down', text: '', subs: ['if you bought it', 'at market, cancel your limit'] } };
    } else {
      const first = Boolean(firstClose && now < firstClose);
      row.status = first ? 'buy now' : 'held';
      row.buyText = first ? 'now' : '—';
      const keep = branch(`If you bought ${sym} on ${weekCard(entry !== null ? `at about ${priceText(entry)} ${unit}` : '')}${lateHeld ? ' or on an earlier "still good to enter" line' : ''}`,
        `keep it; your sell limit stays at ${priceText(s.limit)} ${unit} (${pctText(limitPct)} from that price). ${sellRule}`);
      if (first) {
        order.chip = 'Buy now';
        order.cells = { buy: buyCell('Buy now', 'market order'), sell: { text: `Sell limit ${priceText(s.limit)}`, subs: [`${pctText(limitPct)} · or at market on a flat or down call`] } };
        order.branches = [branch(`If you have not bought ${sym} this week`, `buy now at market (about ${priceText(entry)} ${unit}). Place a sell limit at ${priceText(s.limit)} ${unit} (${pctText(limitPct)}). ${sellRule}`)];
      } else {
        order.chip = lateBranch ? 'Still good to enter' : 'If bought: keep';
        order.branches = [keep, lateBranch || notLate(false)];
        order.cells = { buy: lateBuy || notLateShort(false), sell: keepWeek(lateBuy ? keepOrPlace : lateHeld ? 'if you bought it this week' : 'if you bought it') };
      }
    }
    order.text = textOf(order.branches);
    row.statusText = order.text;
    rows.push(row);
  });
  return { rows, none, late };
}

// --- the view ------------------------------------------------------------------
// `guardFrom`: the first week the guard counts (GUARD_SHOWN_FROM; the tests move it). `ordersFrom`: the first day (a
// week: its close) the order book's card and record count (ORDERS_SHOWN_FROM; null keeps the old card; the tests set it).
function marketView(market, record, weekRecord, now = new Date(), { guardFrom = GUARD_SHOWN_FROM, ordersFrom = ORDERS_SHOWN_FROM, trader = null } = {}) {
  const meta = MARKETS[market];
  if (!meta || !record) return null;
  const view = describeMarket(record, { week: weekRecord ? describeMarket(weekRecord) : null });
  const k = view.k;
  const t = view.trading;
  const f = t ? t.followed : null;
  const w = view.week;
  const wf = w && w.trading ? w.trading.followed : null;
  // today's plan: the followed day model's calls as positions
  const plan = pickPlan(view, market);
  const nextDay = nextGameDay(market, view.madeOn);
  // the order book (crypto): the day and week records' trading.orders, counted from ordersFrom on - once a card of
  // ordersFrom or later is on the page (the day card for that day, or the week card whose week starts on it). Before
  // that the user page is exactly the old one (31 Oct 2026: the switch to 2 Nov changes nothing until then); the
  // gate is the card's day, not the clock, so a late run on the switch day keeps the old page until its card is out.
  const weekStart = w && w.madeOn ? nextGameDay(market, w.madeOn) : null;
  const ordersOn = Boolean(ordersFrom && ((nextDay && nextDay >= ordersFrom) || (weekStart && weekStart >= ordersFrom)));
  const dayBook = market === 'crypto' && ordersOn && t && t.orders && t.orders.game === 'day' ? t.orders : null;
  const weekBook = market === 'crypto' && ordersOn && w && w.trading && w.trading.orders && w.trading.orders.game === 'week' ? w.trading.orders : null;
  const orderDay = dayBook ? (date) => date >= ordersFrom : null;
  const orderWeek = weekBook ? (date) => weekFirst(date) >= ordersFrom : null;
  const closeAt = nextDay ? closeMoment(market, nextDay) : null;
  const openAt = nextDay ? openMoment(market, nextDay) : null;
  const dayClosed = Boolean(closeAt && now >= closeAt);
  const sessionOpen = Boolean(openAt && now >= openAt);
  const dayWord = market === 'crypto' ? 'day' : 'session';
  const dayLabel = nextDay ? fmtDayMonth.format(new Date(`${nextDay}T12:00:00Z`)) : '';
  const hoursIn = openAt && sessionOpen ? Math.round(((Math.min(now, closeAt || now) - openAt) / 3600000) * 10) / 10 : null;
  const dayState = !nextDay ? '' : (dayClosed ? `${dayWord} ${dayLabel} closed` : (sessionOpen ? `${dayWord} ${dayLabel} running, ${hoursIn} h in` : `${dayWord} ${dayLabel} not started`));
  const open = [];
  const none = { day: [], week: [] };
  const dailyCall = {};   // symbol -> the followed day model's call, for the week guard
  // the day card from the order book: its state is for this card's day (a record whose order state is for another day
  // keeps the old card rather than show orders for a day it is not about)
  const dayOrders = dayBook && dayBook.now && nextDay && dayBook.now.interval === nextDay && nextDay >= ordersFrom ? dayBook.now : null;
  let dayLate = null;
  if (nextDay && plan.model) {
    view.instruments.filter((i) => i.active).forEach((inst) => {
      const call = inst.next.find((p) => p.model === plan.model.name) || null;
      if (call) dailyCall[inst.symbol] = call;
      const ups = inst.next.filter((p) => isUp(p, k)).length;
      if (!call || dayOrders) return;
      if (!isUp(call, k)) { none.day.push({ symbol: inst.symbol, call: callWord(call, k) }); return; }
      const b = base(inst);
      const pctOf = (v) => (v === null || b === null || b <= 0 ? null : round2((v / b - 1) * 100));
      // buyText: when to buy, short - "now", "today 15:30" - next to the sell time in the table
      let status, statusText, buyText;
      if (dayClosed) { status = 'too late'; statusText = `closed at ${clock(closeAt)}; the result comes with ${markets.runName(market)}`; buyText = '—'; }
      else if (market === 'crypto' || sessionOpen) { status = 'buy now'; statusText = 'a market order now'; buyText = 'now'; }
      else { status = 'buy at open'; statusText = `a market order placed before ${clock(openAt)}, filled at the open`; buyText = when(openAt, now); }
      open.push({
        symbol: inst.symbol, game: 'day', status, statusText, buyText,
        openRate: b, openRateNote: market === 'crypto' ? 'last close (the paper book buys at 00:00 UTC)' : 'last close; the book buys at the open',
        band: { low: call.low, high: call.high, bin: call.bin, lowPct: pctOf(call.low), highPct: pctOf(call.high) },
        profitPct: null, profitPctClose: null,
        sellText: dayClosed ? '—' : when(closeAt, now),
        sellAt: closeAt ? closeAt.toISOString() : null,
        guard: null, since: null,
        modelsUp: { up: ups, of: inst.next.length },
        size: call.size !== null && call.size !== undefined ? call.size : null,
      });
    });
  }
  if (dayOrders) {
    const d = dayOrderRows(dayBook, view, now, meta.unit);
    open.push(...d.rows);
    none.day.push(...d.none);
  }

  // this week: the followed week model's calls as positions under the daily guard (MarketSettle.guarded_week's
  // `now`) from the week the guard counts (guardFrom); before it, or on a record without the guard block, the plain
  // week with today's daily call as information
  const guarded = weekRecord && weekRecord.trading && weekRecord.trading.guarded && typeof weekRecord.trading.guarded === 'object' ? weekRecord.trading.guarded : null;
  let week = null;
  let weekOrders = null;    // this week's rows are the order book's (weekOrderRows)
  let guardShown = false;   // this week's rows follow the guard
  let weekState = null;     // the week pick's state (markets.pickWeek): null without a week ticket
  let weekPick = null;
  if (w && w.madeOn && nextGameDay(market, w.madeOn)) {
    const pick = pickWeek(w, market);
    weekState = pick.state;
    weekPick = pick;
    const firstSession = nextGameDay(market, w.madeOn);
    const endDay = weekEnd(market, w.madeOn);
    const wClose = endDay ? closeMoment(market, endDay) : null;
    const wOpen = firstSession ? openMoment(market, firstSession) : null;
    const started = Boolean(wOpen && now >= wOpen);
    const wClosed = Boolean(wClose && now >= wClose);
    // the entry window: the week's first day, as MarketSettle.entry_instant counts a crypto week (the ticket is up
    // hours after Monday 00:00 UTC) and as the page says "a market order now" for a share week's first session
    const firstClose = firstSession ? closeMoment(market, firstSession) : null;
    const entering = Boolean(started && firstClose && now < firstClose);
    if (pick.model && endDay && wClose && wOpen) {
      week = { endDay, startText: when(wOpen, now), stateText: `week ${fmtDayMonth.format(wOpen)} → ${fmtDayMonth.format(new Date(`${endDay}T12:00:00Z`))}`,
               stateTitle: dayStatusWeek(now, wOpen, wClose) || '', closeText: when(wClose, now),
               model: pick.model.name, modelCount: ticketModels(w.instruments) || w.models.length, ruleName: pick.ruleName, byBook: pick.byBook,
               state: pick.state, edgeRule: pick.edgeRule, minTrades: markets.MIN_WEEK_TRADES };
      // the guard's state applies only when it is for this week and for the day the daily rows are for: a week
      // record that lags the daily one (its export failed or was skipped) would apply yesterday's guard to today
      const useGuard = Boolean(guarded) && firstSession >= guardFrom;
      guardShown = useGuard;
      const gWeek = useGuard && guarded.now && guarded.now.first_day === firstSession && guarded.now.symbols ? guarded.now : null;
      // the week record for the daily rows' day - or ahead of them (the daily export failed): its state is the newer one
      const gNow = gWeek && nextDay && gWeek.running_day >= nextDay ? gWeek : null;
      // a week record a run behind the daily one: its state is still the book as of its running day's close (sales and
      // coins never bought stay true), shown with today's daily call as information until the next run
      const gLag = !gNow && gWeek && nextDay && gWeek.running_day < nextDay ? gWeek : null;
      week.guarded = Boolean(gNow);
      week.guardOrders = useGuard;   // the guard gives this week's orders (not information only)
      if ((gNow || gLag) && (gNow || gLag).week_model) { week.model = (gNow || gLag).week_model; }
      // the week card from the order book, from the first week starting on or after ordersFrom: its state is for this week
      const wNow = weekBook && weekBook.now && weekBook.now.firstDay === firstSession && firstSession >= ordersFrom ? weekBook.now : null;
      if (wNow) {
        const wr = weekOrderRows(weekBook, w, nextDay, now, meta.unit);
        weekOrders = wr;
        week.orders = true; week.guarded = false; week.guardOrders = false; guardShown = false;
        if (wNow.model) week.model = wNow.model;
        open.push(...wr.rows);
        none.week.push(...wr.none);
      }
      w.instruments.filter((i) => !wNow && i.active).forEach((inst) => {
        const call = inst.next.find((p) => p.model === week.model) || null;
        if (!call) return;
        if (!isUp(call, w.k)) { none.week.push({ symbol: inst.symbol, call: callWord(call, w.k) }); return; }
        if (wClosed) return;
        const gState = gNow || gLag;
        const gs = gState ? gState.symbols[inst.symbol] : null;
        const daily = view.instruments.find((i) => i.symbol === inst.symbol);
        if (gNow && gs) { open.push(guardedRow(market, inst, call, gs, gNow, w, wClose, now, daily, meta.unit, { endDay, nextDay })); return; }
        const todays = dailyCall[inst.symbol] || null;
        // Today's daily call for the coin, shown next to the week position as information: a record without the
        // guard block (before 17 Oct 2026), or a guard state that is not for today (the week record lags the daily
        // one). A sell the rows cannot vouch for would be an order nobody can check, so the Sell column keeps the
        // week's end and the help says so.
        let guard = null;
        if (started && todays && !dayClosed) {
          const pending = useGuard
            ? 'the guard\'s state for today is not in the week record yet - it comes with the next run'
            : (guarded ? `this page counts the guard from the week of ${dayText(guardFrom)}, so this week the sell stays at the week's end`
              : 'it is not in the record yet, so the sell here stays at the week\'s end');
          guard = isUp(todays, k)
            ? (nextDay === endDay
              ? { state: 'weekend', text: 'daily call up', booked: false, reason: `today is the week's last day: the guard rule sells ${inst.symbol} at the close whatever the daily call (up, bin ${todays.bin})` }
              : { state: 'hold', text: 'daily call up', booked: false, reason: `today's daily call for ${inst.symbol} is up (bin ${todays.bin}); the guard rule would hold` })
            : { state: 'sell', text: `daily call ${callWord(todays, k)}`, booked: false, reason: `today's daily call for ${inst.symbol} is ${callWord(todays, k)} (bin ${todays.bin}); the guard rule would sell at the close - ${pending}` };
        }
        // a coin the book does not hold: on an up call the rule would buy it, otherwise it stays out
        const notHeld = () => {
          if (!guard) return false;
          const up = isUp(todays, k);
          guard.state = up ? 'buy' : 'out';
          guard.reason = `today's daily call for ${inst.symbol} is ${up ? 'up' : callWord(todays, k)} (bin ${todays.bin}); the guard rule would ${up ? 'buy it' : 'leave it out'} - the guard's state for today is not in the week record yet - it comes with the next run`;
          return up;
        };
        if (gLag && gs) {
          const row = guardedRow(market, inst, call, gs, gLag, w, wClose, now, daily, meta.unit, { lag: true, endDay, nextDay });
          if (row.status !== 'held' && notHeld() && row.status === 'out' && !(gs.trades || []).length) row.since = 'daily call up today: in by the rule';
          row.guard = guard;
          let runs = 0;
          for (let d = gLag.running_day; d && d < nextDay && runs < 30; d = nextGameDay(market, d)) runs += 1;
          const behind = runs > 1 ? `${runs} runs behind` : 'a run behind';
          row.statusText = `${row.statusText.replace(/\.$/, '')}. The week record is ${behind} the daily one: this is the book as of the close of ${dayText(gLag.running_day)}; today's guard state comes with the next run.`;
          open.push(row);
          return;
        }
        if (useGuard) {
          // a guard block without this week's state (guarded_now None: the daily record has no ticket for this week's
          // days yet): the guard buys nothing on a day without a daily call, so the plain week's entry is never shown
          const up = notHeld();
          open.push({
            symbol: inst.symbol, game: 'week', status: 'out', buyText: '—',
            statusText: guard ? 'the guard\'s state for this week is not in the week record yet; today\'s daily call is shown as information'
              : 'not bought yet this week: no daily call for this week in the record yet; the guard buys on the first up daily call',
            openRate: null, openRateNote: 'no position held',
            band: { low: call.low, high: call.high, bin: call.bin, lowPct: null, highPct: null },
            profitPct: null, profitPctClose: null, sellText: '—', sellAt: null, sellNote: null,
            guard, since: up ? 'daily call up today: in by the rule' : 'waiting for an up call',
            modelsUp: { up: inst.next.filter((p) => isUp(p, w.k)).length, of: inst.next.length }, size: null,
          });
          return;
        }
        const b = base(inst);
        const since = daily ? daily.closes.filter((p) => p[0] > w.madeOn) : [];
        const lastClose = since.length ? since[since.length - 1][1] : null;
        const profitPctClose = lastClose !== null && b ? round2((lastClose / b - 1) * 100) : null;
        const pctOf = (v) => (v === null || b === null || b <= 0 ? null : round2((v / b - 1) * 100));
        let status, statusText, buyText;
        if (!started) { status = market === 'crypto' ? 'buy now' : 'buy at open'; statusText = market === 'crypto' ? `a market order at the week's start, ${when(wOpen, now)}` : `a market order placed before ${clock(wOpen)}, filled at the week's first open`; }
        else if (entering) { status = market === 'crypto' || sessionOpen ? 'buy now' : 'buy at open'; statusText = market === 'crypto' ? `a market order now; the book entered at the week's start, ${when(wOpen, now)}` : (sessionOpen ? 'a market order now, at the current price; the book bought at the open' : `a market order placed before ${clock(wOpen)}, filled at the open`); }
        else { status = 'held'; statusText = `held since ${when(wOpen, now)}`; }
        // when to buy: at the week's start before it, now during its first day, and once held the day it was bought
        buyText = !started ? when(wOpen, now) : (entering ? (market === 'crypto' || sessionOpen ? 'now' : when(wOpen, now)) : when(wOpen, now));
        open.push({
          symbol: inst.symbol, game: 'week', status, statusText, buyText,
          openRate: b, openRateNote: market === 'crypto' ? 'the week base (the book buys at the week\'s start)' : 'the week base; the book buys at the first open',
          band: { low: call.low, high: call.high, bin: call.bin, lowPct: pctOf(call.low), highPct: pctOf(call.high) },
          profitPct: null, profitPctClose,
          sellText: when(wClose, now), sellAt: wClose.toISOString(),
          guard, since: `since ${when(wOpen, now)}`,
          modelsUp: { up: inst.next.filter((p) => isUp(p, w.k)).length, of: inst.next.length },
          size: null,
        });
      });
    } else if (pick.state === 'wait' && endDay && wClose && wOpen) {
      // no weekly book is ahead of the market (the edge rule, decision 2026-12-22): the week has no followed row -
      // model null, no week row, nothing to buy; the card's clocks stay
      week = { endDay, startText: when(wOpen, now), stateText: `week ${fmtDayMonth.format(wOpen)} → ${fmtDayMonth.format(new Date(`${endDay}T12:00:00Z`))}`,
               stateTitle: dayStatusWeek(now, wOpen, wClose) || '', closeText: when(wClose, now),
               model: null, modelCount: ticketModels(w.instruments) || w.models.length, ruleName: pick.ruleName, byBook: false,
               state: 'wait', edgeRule: true, minTrades: markets.MIN_WEEK_TRADES, guarded: false, guardOrders: false };
    }
  }

  // the record: what following the whole table made - the daily positions and the weekly ones together,
  // as a reader who does every row would have it (15 Oct 2026: one headline, not one per horizon). A
  // week's result counts on the day it settles, next to that day's daily result; the market under the
  // same rules is added the same way.
  // the day positions as the page told them: the old daily book before ordersFrom (every day while it is null), the
  // order book from it
  const oldDay = (date) => !orderDay || !orderDay(date);
  const dayOrderPositions = orderPositions(dayBook, 'day', orderDay);
  const dayPositions = positionsOf(market, view, f, 'day').filter((q) => oldDay(q.closed)).concat(dayOrderPositions);
  // the weekly positions as the page told them: the plain week book for weeks closing before guardFrom (or every
  // week of a record without the guard block), the guarded book from guardFrom on, the order book from ordersFrom on
  const oldWeek = (date) => !orderWeek || !orderWeek(date);
  const plainWeek = (date) => (!guarded || date < guardFrom) && oldWeek(date);
  const guardWeekPositions = guarded
    ? guardedPositions(market, guarded, w && w.trading ? w.trading.stake : null, w && w.trading ? w.trading.feePerLeg : null).filter((q) => !plainWeek(q.closed) && oldWeek(q.closed))
    : [];
  const weekOrderPositions = orderPositions(weekBook, 'week', orderWeek);
  const weekPositions = (w ? positionsOf(market, w, wf, 'week').filter((q) => plainWeek(q.closed)) : []).concat(guardWeekPositions, weekOrderPositions);
  const allPositions = dayPositions.concat(weekPositions);
  const closed = allPositions.slice().sort((a, b) => (a.closed < b.closed ? 1 : a.closed > b.closed ? -1 : 0));   // raw stripped at the end
  const byDate = {};
  const addPoints = (followed, keep = () => true) => (followed ? followed.points.filter((p) => p.live && keep(p.date)) : []).forEach((p) => {
    const e = byDate[p.date] || (byDate[p.date] = { date: p.date, pnl: 0, market: 0, hasMarket: false, positions: 0 });
    e.pnl += p.pnl;
    e.positions += p.positions || 0;
    if (p.market !== null && p.market !== undefined) { e.market += p.market; e.hasMarket = true; }
  });
  addPoints(f, oldDay);
  addPoints(wf, plainWeek);
  // the guarded weeks: each position's money and the week's market on the week's close (guardedPositions)
  const guardPts = guarded ? (guarded.points || []).filter((p) => Array.isArray(p) && p[5] === true && !plainWeek(p[0]) && oldWeek(p[0])) : [];
  // the order book's positions on the day they closed, its benchmark (every coin at the card) on the card's interval
  const dayBench = orderBench(dayBook, orderDay);
  const weekBench = orderBench(weekBook, orderWeek);
  dayOrderPositions.concat(weekOrderPositions).forEach((q) => {
    const e = byDate[q.closed] || (byDate[q.closed] = { date: q.closed, pnl: 0, market: 0, hasMarket: false, positions: 0 });
    e.pnl += q.raw; e.positions += 1;
  });
  dayBench.concat(weekBench).forEach((p) => {
    const e = byDate[p.interval] || (byDate[p.interval] = { date: p.interval, pnl: 0, market: 0, hasMarket: false, positions: 0 });
    e.market += p.money; e.hasMarket = true;
  });
  guardWeekPositions.forEach((q) => {
    const e = byDate[q.closed] || (byDate[q.closed] = { date: q.closed, pnl: 0, market: 0, hasMarket: false, positions: 0 });
    e.pnl += q.raw; e.positions += 1;
  });
  guardPts.filter((p) => num(p[6]) !== null).forEach((p) => {
    const e = byDate[p[0]] || (byDate[p[0]] = { date: p[0], pnl: 0, market: 0, hasMarket: false, positions: 0 });
    e.market += num(p[6]); e.hasMarket = true;
  });
  const days = Object.values(byDate).sort((a, b) => (a.date < b.date ? -1 : 1));
  let runPlan = 0, runMarket = 0;
  const daily = [], cumulative = [];
  days.forEach((p) => {
    runPlan += p.pnl; runMarket += p.market;
    daily.push({ date: p.date, pnl: round2(p.pnl), market: p.hasMarket ? round2(p.market) : null });
    cumulative.push({ date: p.date, plan: round2(runPlan), market: round2(runMarket) });
  });
  const perCoinMap = {};
  allPositions.forEach((q) => {
    const e = perCoinMap[q.symbol] || (perCoinMap[q.symbol] = { symbol: q.symbol, pnl: 0, positions: 0, won: 0 });
    e.pnl += q.raw; e.positions += 1; e.won += q.raw > 0 ? 1 : 0;
  });
  const perCoin = Object.values(perCoinMap).map((e) => ({ ...e, pnl: round2(e.pnl) })).sort((a, b) => b.pnl - a.pnl);
  const strip = (rows) => rows.map(({ raw, card, scale, ...q }) => q);
  const won = allPositions.filter((q) => q.raw > 0).length;
  // a day counts towards won/lost only when something was bought: a day whose calls were all down or flat
  // took no position and is neither (17 Oct 2026)
  const played = days.filter((p) => p.positions > 0);
  const best = played.reduce((m, p) => (m === null || p.pnl > m.pnl ? p : m), null);
  const worst = played.reduce((m, p) => (m === null || p.pnl < m.pnl ? p : m), null);
  const sum = (a, b) => (a === null && b === null ? null : (a || 0) + (b || 0));
  // the live days counted: the old daily book's before ordersFrom, the order book's from it (its positions' days and
  // the benchmark's cards); without the order book the followed record's own totals, as before
  const oldDayPts = f ? f.points.filter((p) => p.live && oldDay(p.date)) : [];
  const orderDays = [...new Set(dayOrderPositions.map((q) => q.closed).concat(dayBench.map((p) => p.interval)))].sort();
  const dailyTotal = !dayBook ? (f && f.liveDays ? f.liveTotal : null)
    : (oldDayPts.length || orderDays.length ? oldDayPts.reduce((a, p) => a + (p.pnl || 0), 0) + dayOrderPositions.reduce((a, q) => a + q.raw, 0) : null);
  const dailyMarket = !dayBook ? (f && f.liveDays ? f.liveMarket : null)
    : (oldDayPts.length || orderDays.length ? oldDayPts.reduce((a, p) => a + (p.market || 0), 0) + dayBench.reduce((a, p) => a + p.money, 0) : null);
  const daySince = !dayBook ? (f && f.liveDays ? f.firstLive : null) : ([oldDayPts.length ? oldDayPts[0].date : null, orderDays[0] || null].filter(Boolean).sort()[0] || null);
  // the live weeks counted: the plain book's before guardFrom, the guarded book's from it, the order book's from ordersFrom
  const plainPts = wf ? wf.points.filter((p) => p.live && plainWeek(p.date)) : [];
  const orderWeeks = [...new Set(weekOrderPositions.map((q) => q.closed).concat(weekBench.map((p) => p.interval)))].sort();
  const weekCount = plainPts.length + guardPts.length + orderWeeks.length;
  const weeklyTotal = weekCount ? plainPts.reduce((a, p) => a + (p.pnl || 0), 0) + guardPts.reduce((a, p) => a + (num(p[3]) || 0), 0) + weekOrderPositions.reduce((a, q) => a + q.raw, 0) : null;
  const weeklyMarket = weekCount ? plainPts.reduce((a, p) => a + (p.market || 0), 0) + guardPts.reduce((a, p) => a + (num(p[6]) || 0), 0) + weekBench.reduce((a, p) => a + p.money, 0) : null;
  const weekSince = [plainPts.length ? plainPts[0].date : null, guardPts.length ? guardPts[0][0] : null, orderWeeks[0] || null].filter(Boolean).sort()[0] || null;
  const liveTotal = sum(dailyTotal, weeklyTotal);
  const liveMarket = sum(dailyMarket, weeklyMarket);
  const since = [daySince, weekSince].filter(Boolean).sort()[0] || null;
  // the same record against the SAME exposure (markets.matchedExposure, decision 2026-12-22): per day, week and
  // card, as many positions as the plan took at that day's mean market position. liveMarket above - buying every
  // instrument every day - stays a labelled fact with its own position count; `ahead` (liveTotal - liveMarket) is
  // the two facts' difference, mostly the positions not taken, and no reading of the plan's calls.
  const active = view.instruments.filter((i) => i.active).length;
  const dayItems = followedItems(oldDayPts, active);
  const weekItems = followedItems(plainPts, w ? w.instruments.filter((i) => i.active).length : active);
  const weekMarketPositions = Object.fromEntries((wf ? wf.points : []).map((p) => [p.date, p.marketPositions]));
  // a guarded week: its positions (their sizes are not in the record: one each) against the week's market
  const guardItems = guardPts.map((p) => ({ pnl: num(p[3]) || 0, exposure: num(p[2]) || 0, market: num(p[6]),
    marketPositions: weekMarketPositions[p[0]] === null || weekMarketPositions[p[0]] === undefined ? active : weekMarketPositions[p[0]] }));
  const matchedAll = matchedExposure([...dayItems.items, ...weekItems.items, ...guardItems, ...orderItems(dayOrderPositions, dayBench), ...orderItems(weekOrderPositions, weekBench)]);
  const matched = matchedAll.days ? matchedOut(matchedAll, dayItems.approximate || weekItems.approximate || guardItems.some((x) => x.exposure > 0)) : null;
  const bestCoin = perCoin.length ? perCoin[0] : null, worstCoin = perCoin.length ? perCoin[perCoin.length - 1] : null;
  const orders = dayBook || weekBook ? ordersView({ dayBook, weekBook, dayOrders, weekOrders, week, view, w, plan, weekPick, ordersFrom, now, unit: meta.unit,
    dayPositions, weekPositions, dayOrderPositions, weekOrderPositions, dayBench, weekBench, orderDay, orderWeek, nextDay }) : null;

  return {
    market, title: meta.title.replace(' predictor', ''), unit: meta.unit, noun: meta.noun,
    instruments: view.instruments.filter((i) => i.active).map((i) => i.symbol),
    generatedAt: view.generatedAt || null, now: now.toISOString(),
    status: {
      since, days: days.length, liveTotal: round2(liveTotal), liveMarket: round2(liveMarket),
      // the two totals' difference: exposure, not skill (2026-12-22) - `matched` is the comparison; kept under its
      // name for its readers (lottery.js marketHeadline)
      ahead: liveTotal !== null && liveMarket !== null ? round2(liveTotal - liveMarket) : null,
      matched,
      // which state each card's pick is in: 'book', 'exact' (the rule before markets.PLAN_RULE_FROM), 'wait' (no book ahead) or 'none'
      plan: { day: plan.state, week: weekState, ruleFrom: plan.ruleFrom },
      // the two horizons the headline adds up; crypto's entry caveat
      dailyTotal: round2(dailyTotal), weeklyTotal: round2(weeklyTotal),
      entryNote: market === 'crypto'
        ? (orders ? `From ${dayText(ordersFrom)} the crypto positions are the cards' orders, bought at the price when each card appeared; before it they were booked from the 00:00 UTC close before their first day - before the tickets existed.`
          : 'Crypto positions, daily and weekly, are booked from the 00:00 UTC close before their first day - before the tickets exist; a real entry is later and at another price.') : null,
      positions: allPositions.length, won, lost: allPositions.length - won,
      winRate: allPositions.length ? won / allPositions.length : null,
      daysWon: played.filter((p) => p.pnl > 0).length, daysPlayed: played.length, daysIdle: days.length - played.length,
      bestDay: best ? { date: best.date, pnl: round2(best.pnl) } : null, worstDay: worst ? { date: worst.date, pnl: round2(worst.pnl) } : null,
      bestCoin: bestCoin ? { symbol: bestCoin.symbol, pnl: bestCoin.pnl, positions: bestCoin.positions } : null,
      worstCoin: worstCoin && worstCoin !== bestCoin ? { symbol: worstCoin.symbol, pnl: worstCoin.pnl, positions: worstCoin.positions } : null,
      openToBuy: open.filter((q) => q.status === 'buy now' || q.status === 'buy at open').length,
      openHeld: open.filter((q) => q.status === 'held' || q.status === 'hold (rolled)').length,
      // the order card's other rows: sell now, and coins with no order (counted, never positions)
      openToSell: open.filter((q) => q.status === 'sell now').length,
      // a roll row whose newcomer entry is a buy (31 Oct 2026): kept by a holder, bought by a reader who did not buy before
      openNewcomer: open.filter((q) => q.status === 'hold (rolled)' && q.order && q.order.newcomer && q.order.newcomer.skipReason === null).length,
      noOrder: open.filter((q) => q.status === 'no order' || q.status === 'not bought').length,
      // the order book's counts on the labelled lines (null before ordersFrom or without the order book)
      orders: orders ? { from: ordersFrom, day: orders.day ? orders.day.soFar : null, week: orders.week ? orders.week.soFar : null } : null,
      paperNote: t && t.costs && t.costs.text ? `Paper money: ${t.costs.text}.`
        : `Paper money, ${t && t.stake !== null ? t.stake : 100} ${meta.unit} a position, ${t && t.feePerLeg !== null ? (t.feePerLeg * 100).toFixed(2) : '0.10'}% a leg.`,
      // the weekly positions' own record, kept for whoever needs it apart
      // guarded: weeks of the guarded book are among them; guardFrom: the first week the guard counts
      week: w || guarded ? { since: weekSince, days: weekCount, liveTotal: round2(weeklyTotal), liveMarket: round2(weeklyMarket),
                             ahead: weeklyTotal !== null && weeklyMarket !== null ? round2(weeklyTotal - weeklyMarket) : null,
                             positions: weekPositions.length, won: weekPositions.filter((q) => q.raw > 0).length,
                             guarded: guardPts.length > 0, guardFrom: guarded ? guardFrom : null } : null,
    },
    day: nextDay ? { date: nextDay, stateText: dayState, stateTitle: dayStatus(market, nextDay, now) || '', closeText: closeAt ? when(closeAt, now) : '—',
                     model: plan.model ? plan.model.name : null, modelCount: ticketModels(view.instruments) || view.models.length,
                     ruleName: plan.ruleName, byBook: plan.byBook, madeAt: view.madeAt || null,
                     // 'wait' (2026-12-22): no book is ahead of the market, so the plan follows no row and buys nothing
                     state: plan.state, edgeRule: plan.edgeRule,
                     // the positions a book needs before the plan follows it (the best exact rate until then); the paper
                     // stake, which a sized row's position is a multiple of
                     minTrades: markets.MIN_PLAN_TRADES, stake: t && t.stake !== null ? t.stake : null,
                     entryNote: market === 'crypto' ? 'The daily paper book buys at 00:00 UTC, before the ticket exists; a real entry is later and at another price.'
                                                    : 'The book buys at the open and sells at the close, which a reader can follow.' } : null,
    week,
    open, none,
    // the paper trader's card (null until its record exists)
    trader: traderView(market, trader, now, meta.unit),
    // the order cards' labelled lines and the late entries (null while ORDERS_SHOWN_FROM is null)
    orders,
    log: closed.slice(0, 10).map((q) => ({ date: q.closed, symbol: q.symbol, game: q.game, pnl: q.pnl })),
    daily, cumulative, perCoin, closed: strip(closed),
    notes: {
      entry: market === 'crypto' ? 'paper book enters at 00:00 UTC' : 'book buys at the open, sells at the close',
      entryText: market === 'crypto' ? 'The paper books buy at 00:00 UTC - a day position at the close before its day, a week position at the close before its first day - before the tickets exist; a real entry is later and at another price.' : 'The book buys at the open and sells at the close, which a reader can follow.',
      sell: 'sells are market orders at the time shown',
      sellText: 'Every sell is a market order at the time shown, whatever the price; the band only says when the call counts as right.',
      guard: !guarded ? 'daily call shown; the guard rule is not booked yet'
        : (!guardShown ? `guard: information this week, orders from ${dayText(guardFrom)}`
          : (week && !week.guarded ? 'guard: today\'s state comes with the next run' : 'guard: a week position is held while the daily call is up')),
      guardText: guarded
        ? 'The guard: a coin the weekly model calls up is bought on the first day of the week whose daily call for it is up - not on a day whose daily call is flat or down, nor on a day without a daily call - and held until a daily call turns flat or down; it is then sold at that day\'s close, bought again on the next up call, and sold at the week\'s close at the latest. Each week position is booked when its week closes, dated the week\'s close; until then a position the guard sold shows as Out with its move and money.'
          + ` The weekly results on this page count the guard from the week of ${dayText(guardFrom)}, the first full week the page showed it; earlier weeks count the plain week (held to the week's end), which is what the page said then. The guard's own book for the earlier weeks is on the Admin market page, the weeks before the week of ${dayText((w && w.trading && w.trading.guarded && w.trading.guarded.forwardFrom) || '2026-10-19')} booked there after the fact.`
          + (guarded.sell_from ? ` From the week of ${dayText(guarded.sell_from)} the guard sells at the start of the day whose daily call is flat or down - ${market === 'crypto' ? 'at 09:00 Belgian time, where its buy is booked too' : 'at that day\'s open'} - not at its close; earlier weeks keep the close.` : '')
          + (!guardShown ? ' This week the guard is shown as information: the sell stays at the week\'s end.'
            : (week && !week.guarded ? ' Today\'s guard state is not in the week record yet: the week rows show the daily call as information until the next run.' : ''))
        : 'The guard rule - sell a week position at the close of the first day whose daily call is flat or down, re-enter on the next up call - is shown as information next to each week position until its paper book exists; until then the sell of a week position stays at the week\'s end, as the record books it.',
      closeDay: closeAt ? `${market === 'crypto' ? 'A day position sells at the UTC close, ' : 'A day position sells at the Euronext close, '}${clock(closeAt)} Belgian time.` : '',
    },
  };
}

// The order cards' labelled lines (the plan-card rule, 13 Oct 2026): one model's calls - whose and why, its own record,
// not a reader's; following this card so far - the order positions the closed table lists, against buying every coin
// at the card's time, and the old record before ordersFrom; the sell. The week adds the late entries and their own
// record, never part of "following this card so far".
function ordersView(a) {
  const { dayBook, weekBook, dayOrders, weekOrders, week, view, w, plan, ordersFrom, now, unit } = a;
  const oldOf = (rows) => { const old = rows.filter((q) => q.rule !== 'orders'); return { positions: old.length, total: round2(old.reduce((s, q) => s + q.raw, 0)) }; };
  // `pick`: the card's pick (markets.pickPlan / pickWeek) - under the edge rule the line says what the row is followed
  // for, or that the plan waits; before markets.PLAN_RULE_FROM the old rule's words stay
  const modelLine = (name, v, models, minTrades, weekly, pick) => {
    const m = v ? v.models.find((x) => x.name === name) : null;
    const key = 'pnlCash', trades = 'trades';
    const book = weekly ? 'weekly' : 'daily';
    if (pick && pick.edgeRule) {
      if (!name) return `No model: no ${book} book is ahead of the market, so the plan waits and places no order.`;
      const edge = m && m.planEdge !== null ? ` (${signed(m.planEdge)} ± ${m.planEdgeSe !== null ? Math.abs(m.planEdgeSe).toFixed(2) : '—'} ${unit} a position over ${m.planPositions} positions; its own record, not what a reader made)` : ' (its own record, not what a reader made)';
      return `${name}, one of the ${models} models on ${weekly ? 'the week ticket' : 'this ticket'}, followed because its positions made more than the market's on the same ${weekly ? 'weeks' : 'days'}${edge}.`;
    }
    const byBook = m && m[key] !== null && m[trades] !== null && m[trades] >= minTrades;
    return `${name || 'No model'}, one of the ${models} models on ${weekly ? 'the week ticket' : 'this ticket'}, `
      + (byBook ? `followed because its ${book} book is the best of those with ${minTrades}+ positions (its own record, not what a reader made: ${signed(m[key])} ${unit} over ${m[trades]} positions).`
        : `followed for its exact rate while no ${book} book has ${minTrades} positions (its own record, not what a reader made).`);
  };
  const out = { from: ordersFrom, day: null, week: null };
  if (dayBook) {
    const soFar = orderSoFar(a.dayOrderPositions, a.dayBench, 'day', ordersFrom, oldOf(a.dayPositions), dayBook.constants, unit, { newcomer: Boolean(dayBook.newcomer) });
    const newcomerRecord = newcomerRecordOf(dayBook, a.orderDay, unit);
    const n = dayOrders;
    const pub = n ? dateOf(n.publishedAt) : null;
    const fallback = n ? dateOf(n.deadlineFallback) : null;
    out.day = {
      soFar, variant: n ? n.variant || dayBook.primary : dayBook.primary, card: Boolean(n), interval: n ? n.interval : null, publishedAt: n ? n.publishedAt : null, estimated: n ? n.estimated : false,
      newcomerRecord: newcomerRecord ? { shown: newcomerRecord.shown, closed: newcomerRecord.closed, open: newcomerRecord.open, total: newcomerRecord.total, notPlaced: newcomerRecord.notPlaced } : undefined,
      lines: {
        model: n ? modelLine(n.model, view, ticketModels(view.instruments) || view.models.length, markets.MIN_PLAN_TRADES, false, plan)
          : (plan.model || plan.state === 'wait' ? modelLine(plan.model ? plan.model.name : null, view, ticketModels(view.instruments) || view.models.length, markets.MIN_PLAN_TRADES, false, plan) : ''),
        soFar: soFar.text,
        today: n ? `${dayKey(now) === n.interval ? 'Today' : 'The card for'}, ${dayText(n.interval)} (UTC day; the card appeared ${pub ? `${clock(pub)} Brussels` : 'at a time not recorded'}${n.estimated ? ', estimated at 15 min after the ticket' : ''}):` : '',
        sell: `At the limit, or at market when tomorrow's card appears, whichever comes first${fallback ? ` (${when(fallback, now)} at the latest)` : ''}. Cancel the limit before you sell at market. If tomorrow's card calls the same coin up again, keep it and only replace the limit; the card will say so, and says when the new limit is below your entry price. A reader who did not buy before such a card gets its own buy line (a newcomer entry). ${EUR_NOTE}`,
        ...(newcomerRecord ? { newcomerRecord: newcomerRecord.text } : {}),
      },
    };
  }
  if (weekBook) {
    const soFar = orderSoFar(a.weekOrderPositions, a.weekBench, 'week', ordersFrom, oldOf(a.weekPositions), weekBook.constants, unit);
    const n = weekBook.now && weekOrders ? weekBook.now : null;
    const fallback = n ? dateOf(n.deadlineFallback) : null;
    const pub = n ? dateOf(n.publishedAt) : null;
    // the late ledger: every late showing from ordersFrom on, in the variant its week card showed
    const lateRows = [];
    Object.entries(weekBook.late || {}).forEach(([variant, book]) => book.orders.forEach((q) => {
      if (q.kind === 'late' && q.live && a.orderWeek(q.interval) && shownVariant(weekBook, q.interval) === variant && ['closed', 'open', 'pending'].includes(q.status)) lateRows.push(q);
    }));
    const lateClosed = lateRows.filter((q) => q.status === 'closed');
    const lateRecord = { shown: lateRows.length, closed: lateClosed.length, open: lateRows.length - lateClosed.length, total: round2(lateClosed.reduce((s, q) => s + (q.money || 0), 0)) };
    const endText = week && week.endDay ? dayText(week.endDay) : '';
    out.week = {
      soFar, variant: n ? n.variant || weekBook.primary : weekBook.primary, card: Boolean(n), interval: n ? n.interval : null, publishedAt: n ? n.publishedAt : null, estimated: n ? n.estimated : false,
      late: weekOrders ? weekOrders.late : [], lateRecord,
      lines: {
        model: w ? modelLine(n ? n.model : (week ? week.model : null), w, ticketModels(w.instruments) || w.models.length, markets.MIN_WEEK_TRADES, true, a.weekPick) : '',
        soFar: soFar.text,
        today: n && n.firstDay ? `Week ${dayText(n.firstDay)} - ${endText}${pub ? ` (the week card appeared ${stampText(pub)} Brussels${n.estimated ? ', estimated' : ''}` : ' ('}`
          + `${week && week.closeText ? `; the week's close is ${when(closeMoment('crypto', n.interval), now)}` : ''}; the orders end when next Monday's card appears):` : '',
        sell: `At the limit; at market if a daily card turns the coin flat or down (cancel the limit first); at market when next Monday's card appears${fallback ? ` (${when(fallback, now)} at the latest)` : ''}. One round trip per coin a week: a coin sold is not bought back this week. ${EUR_NOTE}`,
        lateRecord: `Late entries so far (a separate record): ${plural(lateRecord.shown, 'shown', 'shown')}${lateRecord.open ? ` (${lateRecord.open} still open)` : ''}, ${lateRecord.closed ? `${signed(lateRecord.total)} ${unit} on the closed ones` : 'none closed yet'}, each counted from the price when that day's card appeared.`,
      },
    };
  }
  return out;
}

function ticketModels(instruments) {
  const names = new Set();
  (instruments || []).forEach((i) => (i.next || []).forEach((p) => names.add(p.model)));
  return names.size;
}

// --- live quotes ---------------------------------------------------------------
const QUOTE_TTL_MS = 60000;
const quoteCache = {};   // market -> {at, quotes, fetched}
// the shares' live price: Yahoo's chart call on the Euronext listing (meta.regularMarketPrice, about 15 minutes late) -
// Euronext's own quote endpoints answer encrypted, and Nasdaq had the old US names only (31 Oct 2026)
const YAHOO_HEADERS = { 'User-Agent': 'Mozilla/5.0', Accept: 'application/json, text/plain, */*' };

async function fetchJson(url, headers) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 6000);
  try {
    const res = await fetch(url, { headers, signal: controller.signal });
    if (!res.ok) return null;
    return await res.json();
  } catch (e) {
    return null;
  } finally {
    clearTimeout(timer);
  }
}

async function fetchQuotes(market, symbols, listings = {}) {
  const quotes = {};
  if (!symbols.length) return quotes;
  if (market === 'crypto') {
    const pairs = symbols.map((s) => `${s}USDT`);
    const data = await fetchJson(`https://api.binance.com/api/v3/ticker/price?symbols=${encodeURIComponent(JSON.stringify(pairs))}`);
    (Array.isArray(data) ? data : []).forEach((q) => {
      const sym = String(q.symbol || '').replace(/USDT$/, '');
      const v = num(q.price);
      if (symbols.includes(sym) && v !== null && v > 0) quotes[sym] = v;
    });
  } else if (market === 'shares') {
    await Promise.all(symbols.filter((s) => listings[s]).map(async (s) => {
      const data = await fetchJson(`https://query2.finance.yahoo.com/v8/finance/chart/${encodeURIComponent(listings[s])}?range=1d&interval=1d`, YAHOO_HEADERS);
      const result = data && data.chart && Array.isArray(data.chart.result) ? data.chart.result[0] : null;
      const meta = result && result.meta ? result.meta : null;
      // an unknown listing answers with result null; a price in another currency is not this listing's: no quote (never 0)
      const v = meta && meta.currency === 'EUR' ? num(meta.regularMarketPrice) : null;
      if (v !== null && v > 0) quotes[s] = v;
    }));
  }
  return quotes;
}

async function quotesFor(market, symbols, listings) {
  const cached = quoteCache[market];
  if (cached && Date.now() - cached.fetched < QUOTE_TTL_MS) return { at: cached.at, quotes: cached.quotes };
  const quotes = await fetchQuotes(market, symbols, listings);
  const at = Object.keys(quotes).length ? new Date().toISOString() : null;
  quoteCache[market] = { at, quotes, fetched: Date.now() };
  return { at, quotes };
}

// --- routes --------------------------------------------------------------------
// What GET /api/markets/:market sends of the view (2026-12-23): the user page (web/src/pages/MarketPage.tsx) shows the
// paper trader's record only since 18 Nov 2026, and the day and week games' status, positions, order lines, charts and
// notes - 30 of crypto's 37 KB, growing with every closed position - are read by no user page. marketView still makes
// them for its other readers (lottery.js, the tests); the workbench builds its own view.
const PAGE_FIELDS = ['market', 'title', 'unit', 'noun', 'instruments', 'generatedAt', 'now', 'trader'];
function pagePayload(view) {
  if (!view) return view;
  return { ...Object.fromEntries(PAGE_FIELDS.map((k) => [k, view[k]])), status: { paperNote: view.status.paperNote } };
}
function install(app, { dataDir }) {
  const json = (res, body, status = 200) => { res.set('Cache-Control', 'no-store'); res.status(status).json(body); };
  // open: open access (no login configured) - there is nobody to sign out, and the app says so. csrf: the session's
  // form token, which every JSON POST of the app sends back as _csrf (system.js).
  // A cross-origin page cannot read this answer, so it cannot learn the token.
  app.get('/api/me', (req, res) => {
    json(res, { user: req.user ? { name: req.user.name, admin: req.user.role === 'admin', open: req.user.open === true } : null,
      csrf: req.user && req.user.csrf ? String(req.user.csrf) : null });
  });
  app.get('/api/markets/:market', (req, res) => {
    const market = req.params.market;
    if (!MARKETS[market]) return json(res, { error: 'unknown market' }, 404);
    const record = loadMarket(dataDir, market);
    if (!record) return json(res, { error: 'no record yet' }, 404);
    json(res, pagePayload(marketView(market, record, loadMarket(dataDir, WEEK_GAMES[market]), new Date(), { trader: loadTrader(dataDir, market) })));
  });
  app.get('/api/quotes/:market', async (req, res) => {
    const market = req.params.market;
    if (!MARKETS[market]) return json(res, { error: 'unknown market' }, 404);
    const record = loadMarket(dataDir, market);
    const active = record ? record.instruments.filter((i) => i.active !== false) : [];
    const listings = Object.fromEntries(active.filter((i) => i.quote_symbol).map((i) => [String(i.symbol), String(i.quote_symbol)]));
    json(res, await quotesFor(market, active.map((i) => String(i.symbol)), listings));
  });
}

// The React app (web/dist) under /app, with the SPA fallback; a missing build
// says how to make one instead of a 404.
function installApp(app) {
  const express = require('express');
  const dist = path.join(__dirname, 'web', 'dist');
  app.use('/app', express.static(dist, { index: false, maxAge: '1h' }));
  app.get(['/app', '/app/*'], (req, res) => {
    const index = path.join(dist, 'index.html');
    if (fs.existsSync(index)) { res.set('Cache-Control', 'no-store'); return res.sendFile(index); }
    // in the sign-in look (shell.js)
    res.status(503).send(shell.page('Not built', '<h1>The app is not built</h1><p class="sub">Run <code>npm run build:web</code> in the checkout and restart the server.</p>'));
  });
}

module.exports = { marketView, pagePayload, PAGE_FIELDS, traderView, loadTrader, positionsOf, when, fetchQuotes, quotesFor, install, installApp, ticketModels,
  // the order book's pieces, for the Admin shadow (workbench.js ordersOf: what the user card would say)
  dayOrderRows, weekOrderRows, orderPositions, orderBench, orderSoFar, newcomerRecordOf, orderExitText, weekFirst, priceText };
