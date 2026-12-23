// workbench.js - the admin section's Workbench (22 Oct 2026, admin batch 4: the decision of 21 Oct to replace
// the old pages with the app, everything detailed in the admin section). Read-only JSON under /api/admin, behind
// admin.js's guard - admin.install mounts these routes before its catch-all 404:
//
//   GET /api/admin/history/:game                        one game's draws by month, newest first (the old
//                                                       /database/:folder page), ?scope=all|top
//   GET /api/admin/draw/:game/:date                     one draw (the old /database/:folder/:file page): the drawn
//                                                       row, every row's tickets scored, the vote under them, a
//                                                       market day's moves; the coming draw on the newest day
//   GET /api/admin/market/:market/workbench             a market's workbench in sections (the old /markets/:market
//                                                       page, minus what /app and the other admin pages show)
//   GET /api/admin/market/:market/workbench/books/:rule        one paper book's cumulative series per model
//   GET /api/admin/market/:market/workbench/orders/:game       the crypto order book's per-order tables (day, week)
//   GET /api/admin/market/:market/workbench/instrument/:symbol one instrument's price chart: closes, moves, every
//                                                              model's bins and the next calls
//
// The rule, no hindsight: Top on a past draw is the five rows ranked first BEFORE that draw (rankhistory.js,
// production's git history of the History ranking), never today's five; a draw before the first saved ranking (25 Aug
// 2026) says so and has no Top rows. The coming draw's Top is today's five (ranking.js usersTop: the five /lottery
// shows a user). Every figure is over the rows the scope keeps and says how many (draws.js builds them with a `keep`
// filter, so the users' Lottery can reuse them and never send a hidden row).
//
// The scoring is draws.js's, the market figures markets.js's (describeMarket, pickPlan, pickWeek, the close and open
// moments); this module reads the files, picks the rows and shapes the answers. Each source file is parsed once per
// change (keyed by modification time and size); a file caught half written keeps its last good read.
'use strict';

const fs = require('fs');
const path = require('path');
const draws = require('./draws');
const markets = require('./markets');
const api = require('./api');   // the user card's order lines (reader-side), for the Admin shadow
const rankings = require('./ranking');
const rankhistory = require('./rankhistory');

const SCOPES = ['all', 'top'];
const MARKETS = Object.keys(markets.MARKETS);                       // crypto, shares
const BOOK_RULES = ['daily', 'hold', 'open', 'daily_ls', 'hold_ls', 'open_ls'];
const DATE = /^(\d{4})-(\d{1,2})-(\d{1,2})$/;
const SYMBOL = /^[A-Za-z0-9._^-]{1,20}$/;
const DAYS_IN_DETAIL = 30;                                          // MarketSettle's day records: the newest 30 settled days

// --- small helpers ---------------------------------------------------------------------------------------------
const num = (x) => { const v = Number(x); return x === null || x === undefined || x === '' || typeof x === 'boolean' || !Number.isFinite(v) ? null : v; };
const round = (digits) => (x) => (num(x) === null ? null : Math.round(num(x) * 10 ** digits) / 10 ** digits);
const r2 = round(2);
const r4 = round(4);
const r6 = round(6);
const list = (v) => (Array.isArray(v) ? v : []);
const isoMs = (ms) => (Number.isFinite(ms) ? new Date(ms).toISOString().replace(/\.\d{3}Z$/, 'Z') : null);
const isoDate = (d) => (d instanceof Date && !Number.isNaN(d.getTime()) ? isoMs(d.getTime()) : null);
function isoUtc(value) {
  if (value === null || value === undefined || value === '') return null;
  const text = String(value);
  const date = new Date(/[zZ]$|[+-]\d\d:?\d\d$/.test(text) ? text : `${text}Z`);
  return Number.isNaN(date.getTime()) ? null : date.toISOString().replace(/\.\d{3}Z$/, 'Z');
}
const nameOf = (m) => (m && m.name) || 'not known';
const rowsOf = (v) => list(v).filter((m) => m && typeof m === 'object' && Array.isArray(m.predictions));
// The settings a row ran on by hand (Admin > Parameters; Predictor labels the row "manual": [keys], 8 Nov 2026), or
// null. Admin only: lottery.js takes it off every row a user is sent.
const manualOf = (m) => (m && Array.isArray(m.manual) && m.manual.length ? m.manual.map(String) : null);
const withManual = (m) => (manualOf(m) ? { manual: manualOf(m) } : {});
const namesOf = (rows) => [...new Set(rowsOf(rows).map(nameOf))];
// "2026-9-5" or "2026-09-05" -> "2026-09-05", or null
function isoDay(text) {
  const m = DATE.exec(String(text || ''));
  if (!m) return null;
  const iso = `${m[1]}-${m[2].padStart(2, '0')}-${m[3].padStart(2, '0')}`;
  const d = new Date(`${iso}T00:00:00Z`);
  return !Number.isNaN(d.getTime()) && d.toISOString().slice(0, 10) === iso ? iso : null;
}

// --- reading, once per change ------------------------------------------------------------------------------------
const fileCache = new Map();   // key -> {stamp, value}
function stampOf(file) { try { const s = fs.statSync(file); return `${s.mtimeMs}:${s.size}`; } catch (e) { return null; } }
// build()'s value, rebuilt when the files change; a build that throws (a file caught half written) keeps the last
// good value, or null
function cached(key, files, build) {
  const stamps = files.map(stampOf);
  if (stamps[0] === null) { fileCache.delete(key); return null; }
  const stamp = stamps.join('|');
  const hit = fileCache.get(key);
  if (hit && hit.stamp === stamp) return hit.value;
  let value;
  try { value = build(); } catch (e) { value = hit ? hit.value : null; }
  fileCache.set(key, { stamp, value });
  return value;
}
const readJson = (file) => JSON.parse(fs.readFileSync(file, 'utf-8'));
// a day file as the history reads it: the drawn row and the scored rows (the raw probability arrays left out)
const readDay = (file) => cached(`day:${file}`, [file], () => { const d = readJson(file); return { realResult: list(d.realResult), currentPrediction: rowsOf(d.currentPrediction) }; });
// a day file in full, for the view of one draw
const readFull = (file) => cached(`full:${file}`, [file], () => {
  const d = readJson(file);
  return { realResult: list(d.realResult), currentPrediction: rowsOf(d.currentPrediction), newPrediction: rowsOf(d.newPrediction),
    currentNumberFrequency: d.currentNumberFrequency, numberFrequency: d.numberFrequency, madeAt: typeof d.madeAt === 'string' ? d.madeAt : null };
});
// a game's day files, newest first: [{file, date}]
function dayFilesOf(dir) {
  let names;
  try { names = fs.readdirSync(dir); } catch (e) { return []; }
  return names.map((file) => ({ file, date: draws.isoOfFile(file) })).filter((f) => f.date).sort((a, b) => (a.date < b.date ? 1 : (a.date > b.date ? -1 : 0)));
}
// a market game's record (data/markets/<game>.json) described, and its instruments in slot order
function marketView(marketsDir, game) {
  const file = path.join(marketsDir, `${game}.json`);
  return cached(`market:${file}`, [file], () => { const r = markets.loadMarket(marketsDir, game); return r ? markets.describeMarket(r) : null; });
}
const slotsOf = (view) => (view ? view.instruments.slice().sort((a, b) => (a.position || 0) - (b.position || 0)).map((i) => i.symbol) : null);
// an instrument's close before a day and on it (null where its closes do not reach): the close before is the base a
// bin's edges turn into prices from
function closeAround(view, symbol, date) {
  const inst = view.instruments.find((i) => i.symbol === symbol);
  const at = inst ? inst.closes.findIndex((p) => p[0] === date) : -1;
  return { before: at > 0 ? inst.closes[at - 1][1] : null, on: at >= 0 ? inst.closes[at][1] : null };
}
// the workbench's view of a market: its record with the week game, the rows report and the regime log
function workbenchSource(dirs, market) {
  const week = markets.WEEK_GAMES[market];
  const files = [path.join(dirs.marketsDir, `${market}.json`), path.join(dirs.marketsDir, `${week}.json`),
    path.join(dirs.controlsDir, 'markets', `${market}-rows.json`), path.join(dirs.marketsDir, `${market}-regimes.json`)];
  return cached(`workbench:${files[0]}`, files, () => {
    const record = markets.loadMarket(dirs.marketsDir, market);
    if (!record) return null;
    const weekRecord = markets.loadMarket(dirs.marketsDir, week);
    return markets.describeMarket(record, { rows: markets.loadRows(dirs.controlsDir, market), regimes: markets.loadRegimes(dirs.marketsDir, market),
      week: weekRecord ? markets.describeMarket(weekRecord) : null });
  });
}

// --- the live record: data/database/lotteryLiveness.json (src/Liveness.py, 27 Oct 2026) ---------------------------------
// The lottery draws whose scored tickets were not all saved before the sales close, as the daily report judged them:
// per draw the late rows ('all' or the names: back-built or late), the recovered ones (rewritten after the draw; the
// report's live record scores the ticket that stood at the close, kept here), the duplicates (a second row of one
// name) and, on a day git could not be read, the unchecked ones. Every draw not listed is live. null when the file is
// missing (before the first run that wrote it, or a market game).
const LIVENESS_FILE = 'lotteryLiveness.json';
function livenessOf(dirs, game) {
  const file = path.join(dirs.databaseDir, LIVENESS_FILE);
  const all = cached(`liveness:${file}`, [file], () => readJson(file));
  const g = all && all.games && typeof all.games === 'object' ? all.games[game] : null;
  return g && typeof g === 'object' ? { checked: g.checked || null, draws: g.draws && typeof g.draws === 'object' ? g.draws : {} } : null;
}
const named = (field, name) => field === 'all' || (Array.isArray(field) && field.includes(name));
// What the live record makes of one stored row of a draw, by the occurrence of its name in the draw's table (the
// second of one name is a duplicate, whatever the file says): null for a live one, else {status: 'late' | 'recovered'
// | 'duplicate' | 'unchecked', ...}: a late row's reason, first save and hours after the close; a recovered row's
// commit, its time and the ticket that stood at the close.
function rowLiveness(entry, name, occurrence) {
  if (occurrence > 0) return { status: 'duplicate', reason: 'a second row of this name on the draw' };
  if (!entry) return null;
  if (named(entry.late, name)) {
    // lateRows: the late rows the file names on this draw - it keeps one first save per draw, the earliest late row's,
    // so with several rows added after the close it is not each row's own (27 Oct 2026 review)
    return { status: 'late', reason: (entry.lateReasons && entry.lateReasons[name]) || entry.lateReason || null, close: entry.close || null,
      firstSaved: entry.firstSaved || null, delayHours: num(entry.delayHours), lateRows: Array.isArray(entry.late) ? entry.late.length : null };
  }
  const rec = entry.recovered && entry.recovered.rows ? entry.recovered.rows[name] : null;
  if (rec) return { status: 'recovered', close: entry.close || null, savedAt: entry.recovered.savedAt || null, commit: entry.recovered.commit || null, ticket: rec };
  if (named(entry.unchecked, name)) return { status: 'unchecked', reason: 'git could not be read and no earlier check covers it' };
  return null;
}
// One draw's rows (its currentPrediction, in the file's order) with what the live record makes of each.
function drawLiveness(live, date, rows) {
  const entry = live && live.draws ? live.draws[date] || null : null;
  const seen = new Map();
  return rows.map((m) => {
    // the report scores a row with a name and a first ticket only (Helpers.py): an empty one is no draw of the row
    if (!m.name || !Array.isArray(m.predictions[0]) || !m.predictions[0].length) return null;
    const name = nameOf(m);
    const occurrence = seen.get(name) || 0;
    seen.set(name, occurrence + 1);
    return rowLiveness(entry, name, occurrence);
  });
}
// The marked rows among those a scope keeps, by status - {late, recovered, duplicate, unchecked} with the non-zero
// ones only - or null when every kept row is live as stored. Over a game's draws with every row kept, a row's late,
// duplicate and unchecked marks add up to its draws minus its live draws in the History ranking (modelPerformance.json)
// and its recovered marks to its live.recovered: a recovered draw is in the live record, scored as it stood at the close.
function liveMarksOf(marks, rows, keep) {
  const out = {};
  marks.forEach((m, i) => { if (m && keep && keep(nameOf(rows[i]))) out[m.status] = (out[m.status] || 0) + 1; });
  return Object.keys(out).length ? out : null;
}
// The users' rule (the decision, 27 Oct 2026): a draw any of whose shown rows' tickets were not out before the
// sales close - back-built or late, or rewritten after the draw - is shown greyed and left out of the totals. (The
// admin's live record scores a rewritten ticket as it stood at the close; the users' totals leave such a draw out.)
const AFTER_CLOSE = ['late', 'recovered'];
const afterCloseOf = (marks, rows, keep) => Boolean(keep) && marks.some((m, i) => m && AFTER_CLOSE.includes(m.status) && keep(nameOf(rows[i])));
const AFTER_CLOSE_TEXT = 'Tickets for this draw were made after its sales closed - shown, not counted in the totals.';

// --- the ranking a draw is read against ----------------------------------------------------------------------------
// what a version of the History ranking is, for the line over a table: its commit, its generation, its metric
// (rankedOn 'live': a version ranked on the live record, 27 Oct 2026 - its metric's words say so)
const versionOut = (r) => ({ committedAt: r.version.committedAt, generatedAt: r.version.generatedAt, metric: r.metric, metricText: r.metricText, minDraws: r.minDraws,
  rankedOn: r.rankedOn || 'all' });
const cutoffRule = () => ({ hour: rankhistory.CUTOFF_HOUR, zone: 'Europe/Brussels', weekGames: rankhistory.WEEK_GAMES,
  text: `the newest ranking saved before ${rankhistory.CUTOFF_HOUR}:00 Brussels time on the draw's day, or before the draw's sales close when that `
    + 'is earlier (src/drawClose.json: Keno, Pick3 and Joker+ close at 13:00 on Sundays; the week games: on the week\'s Monday)' });
// the scope of a past draw: {keep, scope line} from the point-in-time top (rankhistory topAt)
function scopeOfDraw(scope, t, presentCount) {
  const top = t.top ? new Set(t.top) : null;
  const keep = scope === 'top' ? (top ? (n) => top.has(n) : null) : () => true;
  const line = { scope, of: presentCount, top: t.top || [], cutoff: t.cutoff || null,
    ranking: t.ranking ? versionOut(t.ranking) : null, none: t.none ? { code: t.none, text: t.text } : null };
  return { keep, top, line };
}

// --- GET /api/admin/history/:game ------------------------------------------------------------------------------------
// The game's months newest first with their totals, and the draws of one month (?month=YYYY-MM, by default the newest:
// the page opens on it, the others load when opened - keno's 348 days at once are about 90 KB): per draw the date, the
// drawn row, the rows and tickets in scope, the money games' profit and stake, the best ticket (draws.dayFigures).
// A month's totals are over the same rows as its draws. With Top a draw's rows are its point-in-time top five; a draw
// without a recorded ranking has no figures and says why (ranking.none). A draw names the ranking version it was read
// against by its index in `ranking.versions` (the versions the sent draws use). include (optional, date -> boolean):
// the draws this history holds - the users' Lottery (lottery.js) leaves out the draws before the game's first saved
// ranking, so they are not read, listed or counted at all. afterClose (the users' Lottery): a draw any of whose kept
// rows was not out before its sales close (afterCloseOf) is shown greyed and left out of the totals; without it (the
// admin) every draw counts as stored and carries liveMarks, its kept rows not live as stored, by status (liveMarksOf).
function historyView(dirs, game, scope, hist, extra = {}, month = null, now = new Date(), { include = null, afterClose = false } = {}) {
  const dir = path.join(dirs.databaseDir, game);
  const files = dayFilesOf(dir).filter((f) => !include || include(f.date));
  if (!files.length) return { error: include ? 'no draw of this game in this history yet' : 'no stored draw for this game', status: 404 };
  const live = livenessOf(dirs, game);
  // lotto, EuroMillions, EuroDreams: each draw's own prize table, the profit next to the hits (draws.PRIZE_GAMES)
  const prizes = draws.prizesOf(dirs.databaseDir, game);
  const entries = files.map(({ file, date }) => {
    const day = readDay(path.join(dir, file)) || { realResult: [], currentPrediction: [] };
    const t = hist.topAt(game, date, namesOf(day.currentPrediction));
    const keep = scopeOfDraw(scope, t, 0).keep;
    const marks = drawLiveness(live, date, day.currentPrediction);
    // the admin's history: how many of the draw's kept rows ran on a manual setting (Admin > Parameters)
    const manual = afterClose ? 0 : day.currentPrediction.filter((m) => manualOf(m) && (!keep || keep(nameOf(m)))).length;
    return { date, day, keep, ranking: t, prize: draws.prizeOfDraw(prizes, date), manual, ...(afterClose ? { afterClose: afterCloseOf(marks, day.currentPrediction, keep) } : { liveMarks: liveMarksOf(marks, day.currentPrediction, keep) }) };
  });
  const manualOn = new Map(entries.filter((e) => e.manual).map((e) => [e.date, e.manual]));
  const months = draws.historyMonths(game, entries);
  const open = month === null ? months[0].month : month;
  if (!months.some((m) => m.month === open)) return { error: 'no stored draw in that month', status: 404 };
  const versions = [];
  const metrics = {};
  const index = new Map();
  const ref = (t) => {
    if (t.none) return { none: t.none };
    const sha = t.ranking.version.sha;
    if (!index.has(sha)) {
      index.set(sha, versions.length);
      const v = versionOut(t.ranking);
      // the metric's words once per metric and basis: the versions from before the switch to the live record keep theirs
      const key = v.rankedOn === 'live' ? `${v.metric}:live` : v.metric;
      metrics[key] = v.metricText;
      if (key !== v.metric) v.metricKey = key;
      delete v.metricText;
      versions.push(v);
    }
    return { v: index.get(sha) };
  };
  return {
    game, ...extra, builtAt: isoDate(now), scope, topN: rankings.TOP_MODELS_SHOWN,
    // a market game's slots name its instruments in order, as on the draw view (the history's result lines read by slot)
    shape: draws.shapeOf(game, { slots: draws.MARKET_GAMES.includes(game) ? slotsOf(marketView(dirs.marketsDir, game)) : null, prizes: Boolean(prizes) }),
    draws: entries.length, counted: months.reduce((s, m) => s + m.counted, 0), month: open,
    months: months.map((m) => {
      const { days, ...totals } = m;
      return m.month === open ? { ...totals, days: days.map((d) => ({ ...d, ranking: ref(d.ranking), ...(manualOn.has(d.date) ? { manual: manualOn.get(d.date) } : {}) })) } : { ...totals, days: null };
    }),
    // first: the first saved ranking of any game (25 Aug 2026); firstOfGame: the first that ranks this game (a game can
    // have entered it later); error: a version git could not read (the draws it decides have no Top, ranking.none)
    ranking: { first: hist.first, firstOfGame: hist.firstOf ? hist.firstOf(game) : null, error: hist.error, cutoff: cutoffRule(), versions, metrics },
    // how the draws' tickets were judged (null: no liveness file yet, or a market game - its days are judged by markets.js)
    liveness: live ? { checked: live.checked, afterClose: afterClose ? AFTER_CLOSE_TEXT : null } : null,
  };
}

// --- GET /api/admin/draw/:game/:date ---------------------------------------------------------------------------------
// One draw. rows: the scored table in the file's order, each row with its tickets (draws.scoreRow), its position in
// the ranking the draw is read against (rank, null when not ranked then) and whether it was in that top five; figures:
// the history's day line over the same rows; votes: the vote of the shown rows' first tickets (per slot for the
// positional games) and, with All, the file's own weighted vote of every row; market: a market day's moves with the
// close before it (a bin's price range) and every shown row's exact / direction / money and, for a sized row, its size
// per slot (the newest 30 settled days; older days have bins and hits only). coming: the
// newest day's next prediction with today's ranking; an older day names the draw its next prediction was scored in.
function drawView(dirs, game, date, scope, hist, report, extra = {}, now = new Date()) {
  const dir = path.join(dirs.databaseDir, game);
  const files = dayFilesOf(dir);
  const at = files.findIndex((f) => f.date === date);
  if (at < 0) return { error: 'no draw of this game on that date', status: 404 };
  const day = readFull(path.join(dir, files[at].file));
  if (!day) return { error: 'this draw\'s file could not be read', status: 500 };
  const market = draws.MARKET_GAMES.includes(game) ? marketView(dirs.marketsDir, game) : null;
  const slots = slotsOf(market);
  const split = draws.splitRealResult(day.realResult, game);
  const prizes = draws.prizesOf(dirs.databaseDir, game);
  const prize = draws.prizeOfDraw(prizes, date);
  const present = namesOf(day.currentPrediction);
  const t = hist.topAt(game, date, present);
  const { keep, top, line } = scopeOfDraw(scope, t, present.length);
  const order = t.ranking ? t.ranking.names : null;
  const shown = keep ? day.currentPrediction.filter((m) => keep(nameOf(m))) : [];
  const rankOf = (names, name) => { const i = names ? names.indexOf(name) : -1; return i >= 0 ? i + 1 : null; };
  // what the live record makes of each shown row (lotteryLiveness.json), its liveMark: null when live as stored; a
  // recovered row with the ticket that stood at the close, scored against this draw
  const live = livenessOf(dirs, game);
  const marks = drawLiveness(live, date, day.currentPrediction);
  const markOf = new Map(day.currentPrediction.map((m, i) => [m, marks[i]]));
  const liveOut = (mark) => {
    if (!mark) return null;
    if (mark.status !== 'recovered') return mark;
    const { ticket, ...rest } = mark;
    return { ...rest, atClose: draws.scoreRow(game, { name: 'at the close', predictions: list(ticket && ticket.predictions), multiPick: ticket ? ticket.multiPick : null }, day.realResult, split, split.mains, prize) };
  };
  const rows = shown.map((m) => ({ ...draws.scoreRow(game, m, day.realResult, split, split.mains, prize), rank: rankOf(order, nameOf(m)), top: Boolean(top && top.has(nameOf(m))),
    liveMark: liveOut(markOf.get(m)), ...withManual(m) }));
  const figures = keep ? draws.dayFigures(game, day, keep, prize) : null;
  // the stored vote: this file's, or - missing in 35 old vikinglotto files - the previous file's numberFrequency, the same vote
  let stored = day.currentNumberFrequency && typeof day.currentNumberFrequency === 'object' && Object.keys(day.currentNumberFrequency).length ? day.currentNumberFrequency : null;
  let from = 'file';
  if (!stored && files[at + 1]) {
    const prev = readFull(path.join(dir, files[at + 1].file));
    if (prev && prev.numberFrequency && typeof prev.numberFrequency === 'object' && Object.keys(prev.numberFrequency).length) { stored = prev.numberFrequency; from = 'previous file'; }
  }
  const out = {
    game, ...extra, builtAt: isoDate(now), date, weekday: draws.weekdayOf(date), file: files[at].file,
    prev: files[at + 1] ? files[at + 1].date : null, next: at > 0 ? files[at - 1].date : null, newest: at === 0,
    shape: draws.shapeOf(game, { slots, prizes: Boolean(prizes) }), result: draws.resultOf(game, day.realResult),
    scope: { ...line, rows: shown.length, tickets: figures ? figures.tickets : 0 },
    rows, figures,
    // the shown rows not live as stored, by status (null: all live), and whether the users' rule greys the draw - judged
    // on the draw's point-in-time five whatever the scope (27 Oct 2026 review: with All it read every row, so the admin
    // page said "the users' history shows this draw greyed" for a late row outside the five, and for a draw before the
    // game's first saved ranking, which the users' history never lists)
    liveness: live ? { checked: live.checked, marks: liveMarksOf(marks, day.currentPrediction, keep),
      afterClose: afterCloseOf(marks, day.currentPrediction, top ? (n) => top.has(n) : null), afterCloseText: AFTER_CLOSE_TEXT } : null,
    multiPick: day.currentPrediction.concat(day.newPrediction).some((m) => Array.isArray(m.multiPick) && m.multiPick.length) ? draws.multiPickLegend(game) : null,
    votes: draws.votesOf(game, shown, day.realResult, scope === 'all' ? stored : null, from),
    market: null, coming: null,
  };
  if (market) {
    const d = market.days.find((x) => x.date === date);
    if (d) {
      const kept = new Set(shown.map(nameOf));
      // best: the day's best row if it is shown; exactMean: the mean exact rate over every row of the day, so only with All
      out.market = { k: market.k, chance: market.chance, best: d.best && kept.has(d.best) ? d.best : null, exactMean: scope === 'all' ? r4(d.exactMean) : null,
        instruments: d.instruments.map((i) => ({ symbol: i.symbol, ret: r6(i.ret), bin: i.bin, edges: i.edges.map(r6), before: closeAround(market, i.symbol, d.date).before })),
        models: Object.fromEntries(d.models.filter((m) => kept.has(m.name)).map((m) => [m.name, { exact: m.exact, adjacent: m.adjacent, direction: m.direction,
          positions: m.positions, trades: m.trades, pnl: r6(m.pnl), pnlCash: r2(m.pnlCash), sizes: m.sizes }])) };
    }
  }
  if (at === 0) {
    // the coming draw: today's ranking (the working tree's report), as /lottery shows it
    const nextRows = day.newPrediction;
    const nextNames = namesOf(nextRows);
    const today = rankings.rankingOf(report, game);
    const todayTop = rankings.usersTop(report, game, nextNames);
    const info = report && report.games ? report.games[game] : null;
    const keepNext = scope === 'top' ? new Set(todayTop) : null;
    const comingRows = nextRows.filter((m) => !keepNext || keepNext.has(nameOf(m)));
    const empty = draws.splitRealResult([], game);
    const comingDate = draws.nextDrawDay(files.map((f) => f.file), files[at].file);
    // the coming draw's sales close (src/drawClose.json): tickets made at or after it can be read, not played
    const close = comingDate ? draws.salesClose(game, comingDate) : null;
    const madeMs = day.madeAt ? Date.parse(isoUtc(day.madeAt)) : NaN;
    out.coming = {
      date: comingDate, madeAt: isoUtc(day.madeAt),
      close: close ? { time: close.time, at: isoMs(close.at), scheduled: close.scheduled, afterClose: Number.isFinite(madeMs) && madeMs >= close.at } : null,
      scope: { scope, rows: comingRows.length, of: nextNames.length, top: todayTop,
        ranking: today ? { today: true, generatedAt: isoUtc(report.generatedAt), metric: info ? info.metric : null, metricText: today.metric,
          // ranked on the live record (rankedOn 'live'): its guard is on live draws
          minDraws: info ? num(info.rankedOn === 'live' && info.live ? info.live.minDrawsForRanking : info.minDrawsForRanking) : null } : null,
        none: scope === 'top' && !todayTop.length ? { code: today ? 'no-ranked-row' : 'not-ranked', text: today ? 'no row of this table is in today\'s ranking' : 'the game is not in today\'s ranking' } : null },
      rows: comingRows.map((m) => ({ ...draws.scoreRow(game, m, [], empty, split.mains), rank: rankOf(today ? today.names : null, nameOf(m)), top: todayTop.includes(nameOf(m)), ...withManual(m) })),
      votes: draws.votesOf(game, comingRows, [], scope === 'all' ? day.numberFrequency : null, 'file', split.mains),
    };
  } else {
    out.scoredIn = files[at - 1].date;
  }
  return out;
}

// --- the market workbench ------------------------------------------------------------------------------------------------
// the books' definition of an up call: a bin in the upper half, or a sized row's size above 0 (markets.js, api.js)
const isUp = (p, k) => (p.size !== null && p.size !== undefined ? p.size > 0 : (p.bin !== null && p.bin >= k / 2));
// the word of a call that is not up; a sized row that is not up is flat whatever its bin
const callWord = (p, k) => (p.size !== null && p.size !== undefined ? 'flat' : (p.bin !== null && p.bin < k / 2 - 1 ? 'down' : 'flat'));
// A followed record against the SAME exposure (markets.matchedExposure, decision 2026-12-22): as many positions as
// the plan took, at each day's mean market position, with the standard error of the difference over the days and the
// verdict - 'ahead' / 'behind' only outside one standard error. Until then the cards printed a book's total minus
// buying everything as "ahead of it": the positions not taken, not the calls. Buying everything stays on the cards as
// a labelled fact with its own position count. approximate: a record from before the change (no exposure, no market
// positions: the position count and the active instruments stand in). null without a day.
function matchedOf(points, instruments) {
  const { items, approximate } = markets.followedItems(points, instruments);
  const m = markets.matchedExposure(items);
  return m.days ? { days: m.days, matched: r2(m.matched), diff: r2(m.diff), se: r2(m.se), verdict: m.verdict, exposure: r2(m.exposure),
    marketPositions: m.marketPositions, unmatched: m.unmatched, approximate } : null;
}
const activeCount = (v) => v.instruments.filter((i) => i.active).length;
// a row's edge as the plan ranks it (MarketSettle.book_edge): per position against the market on the same instruments
// and days over the last settled days; null on a record from before 2026-12-22
const edgeOf = (m) => (m && m.planEdge !== null ? { mean: r4(m.planEdge), se: r4(m.planEdgeSe), bound: r4(m.planBound), positions: m.planPositions, days: m.planDays } : null);
const lastTotal = (points) => (points && points.length ? points[points.length - 1].total : null);
const ticketModels = (instruments) => { const names = new Set(); instruments.forEach((i) => i.next.forEach((p) => names.add(p.model))); return names.size; };
// one call as the plan tables read it: the bin, a sized row's size, up / flat / down, and its band as prices and as
// moves from the base close
function callOf(call, base, k) {
  if (!call) return null;
  const move = (v) => (v === null || base === null || base <= 0 ? null : r4(v / base - 1));
  return { bin: call.bin, size: call.size, up: isUp(call, k), word: isUp(call, k) ? 'up' : callWord(call, k), price: call.price,
    band: { low: call.low, high: call.high }, move: { low: move(call.low), high: move(call.high) } };
}
// what a followed record is made of: back-built days before the first live one, live days, late days after it
function recordOf(f) {
  if (!f || !f.points.length) return null;
  const before = f.points.filter((p) => !p.live && (!f.firstLive || p.date < f.firstLive));
  const late = f.points.filter((p) => !p.live && f.firstLive && p.date > f.firstLive);
  const live = f.points.filter((p) => p.live);
  return { firstLive: f.firstLive, backBuilt: before.length, live: live.length, late: late.length, lastLive: live.length ? live[live.length - 1].date : null };
}
// The picked model's own book (a younger row's book covers fewer days than the market's record): its settled days,
// first and last, buying everything under the same rule over those days, and what those days are made of in the
// followed record (back-built, live, late). The followed record's own figures are soFarOf's.
function ownBookOf(model, bench, f) {
  const first = model.firstDay || null;
  const last = model.lastDay || null;
  const inside = (date) => (!first || date >= first) && (!last || date <= last);
  const at = bench.findIndex((p) => inside(p.date));
  let end = at;
  while (at >= 0 && end + 1 < bench.length && inside(bench[end + 1].date)) end += 1;
  // the running totals' difference, so a book over every day ends on the market's own total
  const market = at < 0 ? null : bench[end].total - (at > 0 ? bench[at - 1].total : 0);
  // the positions that market total is made of, over the same days (null on a record without them)
  const own = f ? f.points.filter((p) => inside(p.date)) : [];
  const marketPositions = own.length && own.every((p) => p.marketPositions !== null) ? own.reduce((s, p) => s + p.marketPositions, 0) : null;
  return { days: model.days, firstDay: first, lastDay: last, market, marketPositions, record: f ? recordOf({ ...f, points: own }) : null };
}
// "Following this card so far": what doing what the card said made, live days only; buying everything as a labelled
// fact (marketPositions), and the comparison on the same exposure (matched)
function soFarOf(f, instruments) {
  if (!f) return null;
  const rec = recordOf(f);
  const matched = matchedOf(f.points.filter((p) => p.live), instruments);
  return { liveDays: f.liveDays, positions: f.livePositions, firstLive: f.firstLive, lastLive: rec ? rec.lastLive : null,
    total: r2(f.liveTotal), market: r2(f.liveMarket), marketPositions: matched ? matched.marketPositions : null, matched };
}
// The pick's words for a card (markets.pickPlan / pickWeek): its state - 'book', 'exact' (the rule before
// markets.PLAN_RULE_FROM), 'wait' (the edge rule: no book ahead of the market) - which rule made it and since when,
// and under the edge rule the row nearest to being followed with its figures (the picked row itself when one is).
function pickOf(pick, v, minTrades) {
  const ranked = v.models.filter((m) => m.planBound !== null && m.planDays !== null && m.planDays >= markets.MIN_RANK_DAYS && m.planPositions !== null && m.planPositions >= minTrades)
    .sort((a, b) => b.planBound - a.planBound);
  const f = v.trading ? v.trading.followed : null;
  return { state: pick.state, edgeRule: pick.edgeRule, ruleFrom: pick.ruleFrom, minDays: markets.MIN_RANK_DAYS, window: f ? f.window : null,
    ranked: ranked.length, aboveZero: ranked.filter((m) => m.planBound > 0).length,
    nearest: pick.edgeRule && ranked.length ? { model: ranked[0].name, ...edgeOf(ranked[0]) } : null };
}

// Today's plan (C2): the model followed and why, its book and the record behind it, following the card so far, and per
// active instrument its call, band, the order it means now and how many models call it up. order: 'no-call' (the
// model has no call for it), 'no-buy' (not up), 'too-late' (the day has closed), 'buy-now' (crypto, or a share after
// the open), 'buy-at-open' (a share before the open); the sell is at the close, whatever the price.
function planOf(market, view, now) {
  const pick = markets.pickPlan(view, market);
  const day = markets.nextGameDay(market, view.madeOn);
  if (!day || (!pick.model && pick.state !== 'wait')) return null;
  const t = view.trading;
  const bench = t ? (market === 'crypto' ? t.benchmark : (t.open ? t.open.benchmark : [])) : [];
  const closeAt = markets.closeMoment(market, day);
  const openAt = markets.openMoment(market, day);
  const closed = Boolean(closeAt && now >= closeAt);
  const f = t ? t.followed : null;
  const head = {
    // calendarKnown: a share day in a year Euronext has published its calendar for; otherwise the day is "normally" this one
    day, calendarKnown: market === 'crypto' || markets.EURONEXT_PUBLISHED_YEARS.has(day.slice(0, 4)),
    madeOn: view.madeOn, madeAt: isoUtc(view.madeAt), openAt: isoDate(openAt), closeAt: isoDate(closeAt), closed, opened: Boolean(openAt && now >= openAt),
    status: markets.dayStatus(market, day, now),
    rule: pick.ruleName, minTrades: markets.MIN_PLAN_TRADES, models: ticketModels(view.instruments) || view.models.length,
    pick: pickOf(pick, view, markets.MIN_PLAN_TRADES), soFar: soFarOf(f, activeCount(view)),
  };
  // no book ahead of the market (the edge rule, 2026-12-22): the plan follows no row and the card has no order
  if (!pick.model) return { ...head, model: null, byBook: false, book: null, record: null, rows: [] };
  const own = ownBookOf(pick.model, bench, f);
  const rows = view.instruments.filter((i) => i.active).map((inst) => {
    const base = inst.nextBase !== null && inst.nextBase !== undefined ? inst.nextBase : inst.lastClose;
    const call = inst.next.find((p) => p.model === pick.model.name) || null;
    const c = callOf(call, base, view.k);
    let order;
    if (!c) order = 'no-call';
    else if (!c.up) order = 'no-buy';
    else if (closed) order = 'too-late';
    else if (market === 'crypto' || (openAt && now >= openAt)) order = 'buy-now';
    else order = 'buy-at-open';
    return { symbol: inst.symbol, base, call: c, order, up: inst.next.filter((p) => isUp(p, view.k)).length, of: inst.next.length };
  });
  return {
    ...head,
    model: pick.model.name, byBook: pick.byBook,
    // the book, its days and its market are the picked model's own window, the market with its own position count;
    // edge: the row's positions against the market's on the same instruments and days; record: what those days are
    book: pick.byBook
      ? { total: r2(pick.model[pick.key]), positions: pick.model[pick.tradesKey], stake: t ? t.stake : null, settledDays: own.days, firstDay: own.firstDay, lastDay: own.lastDay,
        market: r2(own.market), marketPositions: own.marketPositions, edge: edgeOf(pick.model) }
      : { exact: r4(pick.model.exact), scoredDays: own.days, firstDay: own.firstDay, lastDay: own.lastDay },
    record: own.record, rows,
  };
}

// The week card (C3; "Week game" in the admin, not to be confused with the This week page): the week game's model and
// why, its weekly book, following the card so far, and per active instrument its call, the band at the week's close,
// how the week stands so far on the daily closes, and the order now. order: 'no-call', 'no-position' (not up),
// 'closed' (the week has closed), 'before-start' (a buy at the week's start), 'first-day' (a buy now, the week's
// first day), 'running' (the book's position is open; a buy now runs only to the week's close).
function weekOf(market, view, now) {
  const w = view.week;
  if (!w || !w.madeOn || markets.nextGameDay(market, w.madeOn) === null) return null;
  const first = markets.nextGameDay(market, w.madeOn);
  const endDay = markets.weekEnd(market, w.madeOn);
  const closeAt = endDay ? markets.closeMoment(market, endDay) : null;
  const openAt = first ? markets.openMoment(market, first) : null;
  const pick = markets.pickWeek(w, market);
  if ((!pick.model && pick.state !== 'wait') || !endDay || !closeAt || !openAt) return null;
  const closed = now >= closeAt;
  const started = now >= openAt;
  const bench = w.trading ? (market === 'crypto' ? w.trading.benchmark : (w.trading.open ? w.trading.open.benchmark : [])) : [];
  const f = w.trading ? w.trading.followed : null;
  const head = {
    weekEnd: endDay, firstDay: first, madeOn: w.madeOn, madeAt: isoUtc(w.madeAt), openAt: isoDate(openAt), closeAt: isoDate(closeAt), started, closed,
    hoursLeft: closed ? 0 : r2((closeAt - now) / 3600000), status: markets.dayStatusWeek(now, openAt, closeAt), settledWeeks: w.scoredDays,
    rule: pick.ruleName, minTrades: markets.MIN_WEEK_TRADES, models: ticketModels(w.instruments) || w.models.length,
    pick: pickOf(pick, w, markets.MIN_WEEK_TRADES), soFar: soFarOf(f, activeCount(w)),
    // the user pages follow the week with the guard from this week on (markets.GUARD_SHOWN_FROM); the card shows the plain call
    guard: { from: markets.GUARD_SHOWN_FROM, applies: first >= markets.GUARD_SHOWN_FROM },
  };
  // no weekly book ahead of the market (the edge rule, 2026-12-22): no row is followed this week
  if (!pick.model) return { ...head, model: null, byBook: false, book: null, record: null, rows: [] };
  const own = ownBookOf(pick.model, bench, f);
  const rows = w.instruments.filter((i) => i.active).map((inst) => {
    const base = inst.nextBase !== null && inst.nextBase !== undefined ? inst.nextBase : inst.lastClose;
    const call = inst.next.find((p) => p.model === pick.model.name) || null;
    const c = callOf(call, base, w.k);
    const daily = view.instruments.find((i) => i.symbol === inst.symbol);
    const since = daily ? daily.closes.filter((p) => p[0] > w.madeOn) : [];
    let soFar = null;
    if (since.length && base) {
      const last = since[since.length - 1];
      soFar = { closes: since.length, last: last[1], lastDate: last[0], move: r4(last[1] / base - 1),
        where: !c ? null : (c.band.low !== null && last[1] < c.band.low ? 'below' : (c.band.high !== null && last[1] > c.band.high ? 'above' : 'inside')) };
    }
    let order;
    if (!c) order = 'no-call';
    else if (!c.up) order = 'no-position';
    else if (closed) order = 'closed';
    else if (!started) order = 'before-start';
    else if (now - openAt < 86400000) order = 'first-day';
    else order = 'running';
    return { symbol: inst.symbol, base, call: c, soFar, order, up: inst.next.filter((p) => isUp(p, w.k)).length, of: inst.next.length };
  });
  return {
    ...head,
    model: pick.model.name, byBook: pick.byBook,
    book: pick.byBook
      ? { total: r2(pick.model[pick.key]), positions: pick.model[pick.tradesKey], stake: w.trading ? w.trading.stake : null, settledWeeks: own.days, firstDay: own.firstDay, lastDay: own.lastDay,
        market: r2(own.market), marketPositions: own.marketPositions, edge: edgeOf(pick.model) }
      : { exact: r4(pick.model.exact), settledWeeks: own.days, firstDay: own.firstDay, lastDay: own.lastDay },
    record: own.record, rows,
  };
}

// Following the plan (C5 - C7), one game: the live days (oldest first) with their row, positions and money against
// buying everything - the client adds the running totals -, and apart the days too late to follow and the back-built
// start, each with its totals (not in the live total).
const FOLLOWED_COLUMNS = ['date', 'model', 'pickedBy', 'positions', 'pnl', 'market'];
function followedOf(f, { rule, week, instruments }) {
  if (!f || !f.points.length) return null;
  // four decimals: the page adds the running totals, which then end on the record's own total as the old page's did
  // (it summed the unrounded results; cents would drift by one or two over a month)
  const pts = (arr) => arr.map((p) => [p.date, p.model, p.pickedBy, p.positions, r4(p.pnl), r4(p.market)]);
  const group = (arr) => ({ n: arr.length, total: r2(arr.reduce((s, p) => s + p.pnl, 0)), market: r2(arr.reduce((s, p) => s + (p.market || 0), 0)), points: pts(arr) });
  const live = f.points.filter((p) => p.live);
  const matched = matchedOf(live, instruments);
  return {
    rule, week, minTrades: f.minTrades, firstLive: f.firstLive, liveDays: f.liveDays, positions: f.livePositions,
    // buying everything: a labelled fact with its own position count; matched: the comparison on the same exposure.
    // ruleFrom: the first day (a week by its first day) picked by the edge rule (markets.PLAN_RULE_FROM): the series
    // break of this record; waited: the live days the plan followed no row since
    total: r2(f.liveTotal), market: r2(f.liveMarket), marketPositions: matched ? matched.marketPositions : null, matched,
    ruleFrom: f.ruleFrom || markets.PLAN_RULE_FROM, minDays: f.minDays, window: f.window, waited: live.filter((p) => p.pickedBy === 'wait').length,
    columns: FOLLOWED_COLUMNS, live: pts(live),
    late: group(f.points.filter((p) => !p.live && f.firstLive && p.date > f.firstLive)),
    backBuilt: group(f.points.filter((p) => !p.live && (!f.firstLive || p.date < f.firstLive))),
  };
}

// The paper books' headline (C8): per rule the best book among the rows with markets.MIN_RANK_DAYS settled days (a
// sized row never shorts, so it cannot head the long-and-short book) against the market under the same rule. The
// series are behind /books/:rule.
function booksOf(view) {
  const t = view.trading;
  if (!t || !t.dates.length) return null;
  const sized = new Set(view.instruments.flatMap((i) => i.next.filter((p) => p.size !== null).map((p) => p.model)));
  const seasoned = view.models.filter((m) => m.days !== null && m.days >= markets.MIN_RANK_DAYS);
  // positions: the best row's own count under the rule, read next to the market's (marketPositions; 2026-12-22 - a
  // total against the market's says nothing without the two counts: the row that trades least pays least)
  const bestBy = (key, skip = () => false, tradesKey = null) => {
    const m = seasoned.filter((x) => x[key] !== null && !skip(x)).sort((a, b) => b[key] - a[key])[0];
    return m ? { model: m.name, total: r2(m[key]), positions: tradesKey ? m[tradesKey] : null } : null;
  };
  const mp = t.marketPositions || { daily: null, open: null };
  const rules = ['daily', 'hold'];
  if (t.open) rules.push('open');
  if (t.short && t.short.daily) { rules.push('daily_ls', 'hold_ls'); if (t.open && t.short.open) rules.push('open_ls'); }
  return {
    days: t.dates.length, first: t.dates[0], last: t.dates[t.dates.length - 1], stake: t.stake, feePerLeg: t.feePerLeg, currency: t.currency,
    minDays: markets.MIN_RANK_DAYS, seasonedRows: seasoned.length, rules,
    ruleText: { daily: t.rule, hold: t.holdRule, open: t.openRule || null, short: t.shortRule || null },
    headline: {
      daily: { best: bestBy('pnlCash', undefined, 'trades'), market: r2(lastTotal(t.benchmark)), marketPositions: mp.daily },
      hold: { best: bestBy('holdTotal', undefined, 'holdTrades'), market: r2(lastTotal(t.hold.benchmark)), marketPositions: null },
      open: t.open ? { best: bestBy('openTotal', undefined, 'openTrades'), market: r2(lastTotal(t.open.benchmark)), marketPositions: mp.open } : null,
      longShort: t.short && t.short.daily ? { best: bestBy('shortTotal', (m) => sized.has(m.name), 'shortTrades'), bought: r2(lastTotal(t.benchmark)), sold: r2(lastTotal(t.short.daily.sold)) } : null,
    },
    best: view.best,
  };
}
// One book's series (C8 chart): every model's cumulative money aligned to the book's dates (null before its first day),
// the market under the same rule, and for a long-and-short book what selling everything gave.
function bookSeries(view, rule) {
  const t = view.trading;
  if (!t || !t.dates.length) return null;
  const base = rule.replace(/_ls$/, '');
  const shorts = rule.endsWith('_ls');
  const book = base === 'daily' ? t : (base === 'hold' ? t.hold : t.open);
  if (!book || (shorts && !(t.short && t.short[base]))) return null;
  const aligned = (points) => { const by = Object.fromEntries((points || []).map((p) => [p.date, p.total])); return t.dates.map((d) => (by[d] === undefined ? null : r2(by[d]))); };
  const source = shorts ? t.short[base].models : book.models;
  const order = view.models.map((m) => m.name).filter((m) => source[m]);
  Object.keys(source).forEach((m) => { if (!order.includes(m)) order.push(m); });
  return { rule, dates: t.dates, currency: t.currency, stake: t.stake, best: view.best && order.includes(view.best) ? view.best : (order[0] || null),
    market: aligned(book.benchmark), sold: shorts ? aligned(t.short[base].sold) : null, order, series: Object.fromEntries(order.map((m) => [m, aligned(source[m])])) };
}

// One instrument's chart (C9): the closes a year back, the move of each day, the bin edges and every model's bin from
// the first tracked day on (`from`, an index into dates), and the next calls with their prices. A bin's interval is
// [edges[bin - 1], edges[bin]] (open at the ends); its price: the previous close x exp(the interval's middle; an end
// bin's edge moved out by half the neighbouring bin's width) - markets.js marketRepresentative.
function instrumentOf(market, view, symbol) {
  const inst = view.instruments.find((i) => i.symbol === symbol);
  if (!inst) return null;
  const models = Object.keys(inst.course);
  let from = inst.closes.length;
  models.forEach((m) => { const i = inst.course[m].findIndex((b) => b !== null); if (i >= 0 && i < from) from = i; });
  const order = view.models.map((m) => m.name).filter((m) => models.includes(m)).concat(models.filter((m) => !view.models.some((x) => x.name === m)));
  return {
    market, symbol: inst.symbol, name: inst.name, quote: inst.quote, active: inst.active, lastClose: inst.lastClose, lastDate: inst.lastDate,
    nextBase: inst.nextBase, nextDate: inst.nextDate, nextDay: markets.nextGameDay(market, view.madeOn), k: view.k,
    dates: inst.closes.map((p) => p[0]), closes: inst.closes.map((p) => p[1]), moves: inst.moves.map(r6),
    from, edges: inst.edges.slice(from).map((e) => (e ? e.map(r6) : null)),
    order, course: Object.fromEntries(order.map((m) => [m, inst.course[m].slice(from)])),
    next: inst.next.map((p) => ({ model: p.model, bin: p.bin, size: p.size, up: isUp(p, view.k), price: p.price, low: p.low, high: p.high })),
    best: view.best && order.includes(view.best) ? view.best : (order[0] || null),
  };
}

// The models table (C12): accuracy against chance and every book, per row; the hover-only figures of the old table
// (trades, win rate and money per position under each rule) are fields here. sized: the RL Position Model, long only.
function modelsOf(view) {
  const sized = new Set(view.instruments.flatMap((i) => i.next.filter((p) => p.size !== null).map((p) => p.model)));
  return view.models.map((m) => ({
    name: m.name, days: m.days, firstDay: m.firstDay, lastDay: m.lastDay, sized: sized.has(m.name),
    exact: r4(m.exact), adjacent: r4(m.adjacent), direction: r4(m.direction), aboveExact: m.aboveExact, aboveAdjacent: m.aboveAdjacent, aboveDirection: m.aboveDirection,
    // the row's own line: the frequency baseline's rates on its scored slots (null on a record from before 2026-12-22)
    line: { exact: r4(m.line.exact), adjacent: r4(m.line.adjacent), direction: r4(m.line.direction) },
    // the plan's ranking figures of the row (markets.pickByEdge reads them)
    edge: edgeOf(m),
    daily: { trades: m.trades, winRate: r4(m.winRate), total: r2(m.pnlCash), perTrade: r2(m.pnlCashPerTrade) },
    hold: { trades: m.holdTrades, winRate: r4(m.holdWinRate), total: r2(m.holdTotal), perTrade: r2(m.holdPerTrade) },
    open: m.openTotal === null ? null : { trades: m.openTrades, winRate: r4(m.openWinRate), total: r2(m.openTotal), perTrade: r2(m.openPerTrade) },
    longShort: m.shortTotal === null ? null : { trades: m.shortTrades, winRate: r4(m.shortWinRate), total: r2(m.shortTotal), perTrade: r2(m.shortPerTrade),
      hold: r2(m.shortHoldTotal), open: r2(m.shortOpenTotal) },
  }));
}

// The scored days' mean exact rate against the frequency baseline's on the same days (decision 2026-12-22, audit
// js-numbers-6). The card counted the days whose mean was above 10%; the stored bins are not uniform, so the level was
// wrong and a count of days is no reading. Here: the difference per day (the mean over every row minus the baseline's
// exact rate that day, MarketSettle.daily_series), its mean and its standard error over the days - a day is one
// observation - and `above` only beyond the record's one-sided margin (chance_line.z standard errors) with its minimum
// of days. null without a day that carries the line (a record from before the change).
function accuracyAgainst(daily, chanceLine) {
  const pairs = list(daily).map((d) => [num(d.exact_mean), num(d.chance_exact)]).filter(([m, b]) => m !== null && b !== null);
  const n = pairs.length;
  if (!n) return null;
  const mean = pairs.reduce((a, [m]) => a + m, 0) / n;
  const baseline = pairs.reduce((a, [, b]) => a + b, 0) / n;
  const diff = mean - baseline;
  const se = n >= 2 ? Math.sqrt(pairs.reduce((a, [m, b]) => a + (m - b - diff) * (m - b - diff), 0) / (n - 1) / n) : null;
  const z = chanceLine && num(chanceLine.z) !== null ? chanceLine.z : markets.CHANCE_Z;
  const minDays = chanceLine && num(chanceLine.minDays) !== null ? chanceLine.minDays : markets.MIN_RANK_DAYS;
  return { days: n, mean: r4(mean), baseline: r4(baseline), diff: r4(diff), se: r4(se), minDays, above: se !== null && n >= minDays && diff > z * se };
}

// The guard on the week positions (C15): week by week, the guarded book against the plain week and buying everything,
// with what the user pages counted (the plain week before markets.GUARD_SHOWN_FROM, the guard from it, only live
// weeks), and the weeks booked after the fact (before the guard ran forward).
function guardOf(view) {
  const g = view.week && view.week.trading ? view.week.trading.guarded : null;
  if (!g || !g.points.some((p) => p.guarded)) return null;
  const plainBy = {};
  list(view.week.trading.followed && view.week.trading.followed.points).forEach((p) => { plainBy[p.date] = p; });
  const guarded = g.points.filter((p) => p.guarded);
  const weeks = guarded.slice().reverse().map((p) => {
    const plain = plainBy[p.date] || null;
    const before = p.date < markets.GUARD_SHOWN_FROM;
    const counted = before ? Boolean(plain && plain.live) : p.live;
    // sell: the week's sell rule - 'close' (a guard sale at the close of the day called flat or down, until
    // MarketSettle.GUARD_ENTRY_SELL_FROM) or 'entry' (at that day's start); closeRule: the week under the old rule,
    // the old series' own line (the week's own money before the break)
    return { date: p.date, model: p.model, positions: p.positions, guard: r2(p.pnl), plain: plain ? r2(plain.pnl) : null, market: r2(p.market),
      sell: p.sell, closeRule: r2(p.closePnl),
      userPages: counted ? (before ? 'plain week' : 'guard') : 'not counted', afterTheFact: Boolean(g.forwardFrom && p.date < g.forwardFrom), live: p.live };
  });
  // the live totals from the unrounded weeks, rounded once (as the old page, Following the plan and the week card;
  // a sum of the cent-rounded weeks drifts by a cent)
  const live = guarded.filter((p) => p.live);
  const sum = (f) => r2(live.reduce((s, p) => s + (num(f(p)) || 0), 0));
  return { rule: g.rule, forwardFrom: g.forwardFrom, shownFrom: markets.GUARD_SHOWN_FROM,
    // the sell rule's break (2026-12-22): its first week's first day and the new rule's words; null on an older record
    sellFrom: g.sellFrom, ruleEntry: g.ruleEntry || null, entryWeeks: guarded.filter((p) => p.sell === 'entry').length,
    live: { weeks: live.length, guard: sum((p) => p.pnl), plain: sum((p) => (plainBy[p.date] ? plainBy[p.date].pnl : null)), market: sum((p) => p.market),
      closeRule: sum((p) => p.closePnl),
      afterTheFact: live.filter((p) => g.forwardFrom && p.date < g.forwardFrom).length }, weeks };
}

// The crypto order book (src/MarketOrders.py, 30 Oct 2026; design orderbook-DESIGN-30oct.md section 6), one game: the
// variants side by side (the main book, the literal 00:00 UTC reference, the week's late ledger with its refusals and
// - 31 Oct 2026 - the day's newcomer ledger: a roll card's entry for the reader who did not buy before), every order of every variant, the variant each card showed and the variant log with the review rule,
// buying every coin at the card, the intraday coverage, and the shadow: the user card's lines as it would say them now
// (from the reader's side, api.js), with "following this card so far" counted from the book's own start. The user pages
// show it from markets.ORDERS_SHOWN_FROM on (null: Admin only).
const ORDER_VARIANT_ORDER = ['edge', 'mid', 'fixed'];
const orderStatsOut = (st) => (st ? { orders: st.orders, closed: st.closed, open: st.open, pending: st.pending, filled: st.filled, early: st.early, timeStop: st.timeStop,
  skips: st.skips, notFollowable: st.notFollowable, total: r2(st.total), wins: st.wins, estimated: st.estimated, rolls: st.rolls } : null);
// one order as a row of ORDER_COLUMNS (the card's per-order table); the newest ORDER_INTERVALS intervals of each ledger
const ORDER_COLUMNS = ['interval', 'days', 'symbol', 'model', 'bin', 'status', 'reason', 'publishedAt', 'estimated', 'entryPrice', 'limit', 'limitPct', 'exitKind', 'exitAt',
  'exitPrice', 'money', 'rolls', 'live', 'provisional'];
const ORDER_INTERVALS = { day: DAYS_IN_DETAIL, week: 12 };
const orderOut = (q) => [q.interval, q.days.length, q.symbol, q.model, q.bin, q.status, q.reason, q.publishedAt, q.estimated, q.entryPrice, q.limit, r4(q.limitPct), q.exitKind,
  q.exitAt, q.exitPrice, r4(q.money), q.rolls, q.live, q.provisional];
function ordersGameOf(o, detail = false) {
  if (!o) return null;
  const names = Object.keys(o.books).sort((a, b) => (a === o.primary ? -1 : b === o.primary ? 1 : ORDER_VARIANT_ORDER.indexOf(a) - ORDER_VARIANT_ORDER.indexOf(b)));
  const intervals = [...new Set(names.flatMap((v) => o.books[v].orders.map((q) => q.interval)))].sort().reverse().slice(0, ORDER_INTERVALS[o.game] || DAYS_IN_DETAIL);
  const oldest = intervals.length ? intervals[intervals.length - 1] : '';
  const per = (src) => Object.fromEntries(names.filter((v) => src && src[v]).map((v) => [v, src[v].orders.filter((q) => q.interval >= oldest).map(orderOut).reverse()]));
  // a card's publication outside the stored 1h bars of any coin: its orders cannot be judged (pending, never guessed)
  const cov = Object.entries(o.coverage).map(([symbol, c]) => ({ symbol, first1h: c.first1h, last1h: c.last1h, bars1h: c.bars1h, bars1m: c.bars1m }));
  const missing = o.publications.filter((p) => p.publishedAt && cov.some((c) => !c.first1h || !c.last1h || p.publishedAt < c.first1h || Date.parse(p.publishedAt) > Date.parse(c.last1h) + 3600000))
    .map((p) => p.interval);
  const out = {
    game: o.game, since: o.since, generatedAt: o.generatedAt, rule: o.rule, lateRule: o.lateRule || null, newcomerRule: o.newcomerRule || null, constants: o.constants, primary: o.primary,
    shownFrom: markets.ORDERS_SHOWN_FROM,
    review: o.review, variantLog: o.variantLog,
    variants: names.map((v) => ({ variant: v, primary: v === o.primary, text: o.variants[v] || '', main: orderStatsOut(o.books[v].stats),
      reference: o.reference[v] ? orderStatsOut(o.reference[v].stats) : null,
      late: o.late && o.late[v] ? { ...orderStatsOut(o.late[v].stats), refused: o.late[v].refused || {} } : null,
      newcomer: o.newcomer && o.newcomer[v] ? orderStatsOut(o.newcomer[v].stats) : null })),
    benchmark: { stats: orderStatsOut(o.benchmark.stats) },
    record: orderStatsOut(o.record.stats), coverage: cov, missing,
    // the variant each card showed, as runs of cards ({from, to, variant, cards}): one run until a logged switch
    shown: o.record.shown.reduce((runs, p) => {
      const last = runs[runs.length - 1];
      if (last && last.variant === p.variant) { last.to = p.interval; last.cards += 1; } else runs.push({ from: p.interval, to: p.interval, variant: p.variant, cards: 1 });
      return runs;
    }, []),
    now: o.now ? { interval: o.now.interval, firstDay: o.now.firstDay, runningDay: o.now.runningDay, publishedAt: o.now.publishedAt, estimated: o.now.estimated, model: o.now.model,
      dayModel: o.now.dayModel, variant: o.now.variant, deadlineFallback: o.now.deadlineFallback } : null,
  };
  if (!detail) return out;
  // the per-order tables (GET .../workbench/orders/:game): kept off the workbench answer, which stays small
  return { game: o.game, primary: o.primary, columns: ORDER_COLUMNS, detailFrom: oldest || null, orders: per(o.books), reference: per(o.reference), late: o.late ? per(o.late) : null,
    newcomer: o.newcomer ? per(o.newcomer) : null,
    benchmark: o.benchmark.points.filter((p) => p.interval >= oldest).map((p) => ({ interval: p.interval, coins: p.coins, money: r4(p.money), closed: p.closed })),
    publications: o.publications.filter((p) => p.interval >= oldest) };
}
// GET /api/admin/market/:market/workbench/orders/:game: one game's per-order tables
function orderDetailOf(market, view, game) {
  if (market !== 'crypto') return null;
  const o = game === 'day' ? (view.trading ? view.trading.orders : null) : (view.week && view.week.trading ? view.week.trading.orders : null);
  return o && o.game === game ? ordersGameOf(o, true) : null;
}
// the shadow of one game's user card: its order rows (reader-side branches) and its "following this card so far" counted
// from the book's start, as the user line would count it from ORDERS_SHOWN_FROM
function orderShadowOf(o, rowsOf, unit) {
  if (!o || !o.now) return null;
  const keep = o.game === 'week' ? (d) => d > o.since : (d) => d >= o.since;   // a week counts when it closes after the start
  const soFar = api.orderSoFar(api.orderPositions(o, o.game, keep), api.orderBench(o, keep), o.game, o.since, null, o.constants, unit, { newcomer: Boolean(o.newcomer) });
  // the day's newcomer ledger as the user line would count it (its own line, never in soFar)
  const nc = o.game === 'day' ? api.newcomerRecordOf(o, keep, unit) : null;
  const r = rowsOf();
  return { soFar, variant: o.now.variant || o.primary, interval: o.now.interval,
    rows: r.rows.map((q) => ({ symbol: q.symbol, status: q.status, chip: q.order.chip, branches: q.order.branches, limit: q.order.limit, limitPct: q.order.limitPct,
      entryPrice: q.order.entryPrice, belowEntry: q.order.belowEntry, skipReason: q.order.skipReason, newcomer: q.order.newcomer || null })),
    none: r.none, late: r.late || [],
    newcomer: nc ? { shown: nc.shown, closed: nc.closed, open: nc.open, total: nc.total, notPlaced: nc.notPlaced, text: nc.text } : null };
}
function ordersOf(market, view, now) {
  if (market !== 'crypto') return null;
  const t = view.trading;
  const dayO = t && t.orders && t.orders.game === 'day' ? t.orders : null;
  const weekO = view.week && view.week.trading && view.week.trading.orders && view.week.trading.orders.game === 'week' ? view.week.trading.orders : null;
  if (!dayO && !weekO) return null;
  const unit = markets.MARKETS[market].unit;
  const nextDay = markets.nextGameDay(market, view.madeOn);
  const dayShadow = orderShadowOf(dayO, () => api.dayOrderRows(dayO, view, now, unit), unit);
  const weekShadow = orderShadowOf(weekO, () => api.weekOrderRows(weekO, view.week, nextDay, now, unit), unit);
  // the shadows travel on the plan and week cards (workbenchOf), not twice
  return { shownFrom: markets.ORDERS_SHOWN_FROM, primary: markets.ORDER_VARIANT_PRIMARY, day: ordersGameOf(dayO), week: ordersGameOf(weekO), shadow: { day: dayShadow, week: weekShadow } };
}

// The worked example (C11): the newest settled day per instrument - its move, its bin, its edges, the close before and
// on it - and the best row of that day's ticket.
function exampleOf(view) {
  const ex = view.days[0];
  if (!ex) return null;
  const best = ex.models.find((m) => m.name === ex.best) || ex.models[0] || null;
  return { date: ex.date, instruments: ex.instruments.map((i) => ({ symbol: i.symbol, ret: r6(i.ret), bin: i.bin, edges: i.edges.map(r6), close: closeAround(view, i.symbol, ex.date) })),
    best: best ? { name: best.name, bins: best.bins, exact: best.exact, adjacent: best.adjacent, direction: best.direction, positions: best.positions } : null };
}

// GET /api/admin/market/:market/workbench: everything the market workbench draws, in sections, but the books' series
// and the price charts (their own routes).
function workbenchOf(market, view, now = new Date()) {
  const meta = markets.MARKETS[market];
  const t = view.trading;
  const nextDay = markets.nextGameDay(market, view.madeOn);
  const close = nextDay ? markets.closeMoment(market, nextDay) : null;
  const orders = ordersOf(market, view, now);
  const plan = planOf(market, view, now);
  const week = weekOf(market, view, now);
  // the plan and week cards carry the order card's lines as a shadow: what the user card would say now
  const shadow = orders ? orders.shadow : null;
  if (orders) delete orders.shadow;
  if (plan) plan.orders = shadow ? shadow.day : null;
  if (week) week.orders = shadow ? shadow.week : null;
  return {
    market, builtAt: isoDate(now), title: meta.title, noun: meta.noun, unit: meta.unit, calendar: meta.calendar, weekGame: markets.WEEK_GAMES[market],
    k: view.k, chance: view.chance, chanceLine: view.chanceLine, fee: view.fee, generatedAt: isoUtc(view.generatedAt), newestGameDay: view.newestGameDay, madeOn: view.madeOn, madeAt: isoUtc(view.madeAt),
    scoredDays: view.scoredDays, stake: t ? t.stake : null, feePerLeg: t ? t.feePerLeg : null, currency: t ? t.currency : meta.unit, best: view.best,
    // how a position is sized and charged, said by the record (MarketSettle.cost_terms); null on older records
    costsText: t && t.costs && t.costs.text ? t.costs.text : null,
    instruments: view.instruments.map((i) => ({ symbol: i.symbol, name: i.name, position: i.position, quote: i.quote, active: i.active, lastClose: i.lastClose, lastDate: i.lastDate, calls: i.next.length })),
    // when the newest ticket's calls are judged: said once for every instrument
    judged: nextDay ? { day: nextDay, at: isoDate(close), status: markets.dayStatus(market, nextDay, now), madeOn: view.madeOn } : null,
    plan,
    week,
    followed: {
      day: followedOf(t ? t.followed : null, { rule: market === 'crypto' ? 'daily round trip' : 'open to close', week: false, instruments: activeCount(view) }),
      week: followedOf(view.week && view.week.trading ? view.week.trading.followed : null,
        { rule: market === 'crypto' ? 'weekly round trip' : 'Monday open to Friday close', week: true, instruments: view.week ? activeCount(view.week) : activeCount(view) }),
    },
    books: booksOf(view),
    models: modelsOf(view),
    // line: the frequency baseline's exact rate each day (MarketSettle.daily_series, 2026-12-22; null on an older
    // record) - what the day's mean is read against; chance stays the design's 1 in K; against: the days' means
    // against that line (accuracyAgainst), null on a record without it
    accuracy: { chance: view.chance.exact, columns: ['date', 'mean', 'best', 'bestModel', 'line'],
      days: view.daily.map((d) => [d.date, r4(d.exact_mean), r4(d.best_exact), d.best_model || null, r4(d.chance_exact)]),
      against: accuracyAgainst(view.daily, view.chanceLine) },
    days: view.days.slice(0, DAYS_IN_DETAIL).map((d) => ({ date: d.date, best: d.best, exactMean: r4(d.exactMean),
      instruments: d.instruments.map((i) => ({ symbol: i.symbol, ret: r6(i.ret), bin: i.bin })) })),
    guard: guardOf(view),
    // the crypto order book: Admin only while markets.ORDERS_SHOWN_FROM is null (the shadow next to the current card)
    orders,
    regimes: view.regimes.map((r) => ({ row: r.row, date: r.date, regimes: r.regimes, label: r.label, template: r.template, probability: r4(r.probability),
      volatilityRank: r.volatilityRank, features: r.features, expected: r.expected.map((e) => ({ symbol: e.symbol, value: r6(e.value) })), readings: r.history })),
    example: exampleOf(view),
  };
}

// --- routes ------------------------------------------------------------------------------------------------------------
// ctx: from admin.install - dirs (resolveDirs), answerLater (its JSON answer of a promise), games ({GAMES, UNIT,
// groupOf}), rankCacheFile (the rank history's cache, gitignored config/ by default)
function install(app, ctx) {
  const { dirs, answerLater, games } = ctx;
  const gameOf = (req) => (games.GAMES.includes(req.params.game) ? req.params.game : null);
  const scopeOf = (req) => (req.query.scope === undefined || req.query.scope === '' ? 'all' : String(req.query.scope));
  const badRequest = (req) => {
    if (!gameOf(req)) return { error: 'unknown game', status: 404 };
    if (!SCOPES.includes(scopeOf(req))) return { error: 'scope is all or top', status: 400 };
    return null;
  };
  const extraOf = (game) => ({ group: games.groupOf(game), unit: games.UNIT[game] });
  const history = () => rankhistory.load(dirs.root, { cacheFile: ctx.rankCacheFile });
  const marketOf = (req) => (MARKETS.includes(req.params.market) ? req.params.market : null);
  const source = (req) => {
    const market = marketOf(req);
    if (!market) return { error: 'unknown market', status: 404 };
    const view = workbenchSource(dirs, market);
    return view ? { market, view } : { error: 'no market record yet', status: 404 };
  };

  app.get('/api/admin/history/:game', (req, res) => answerLater(res, async () => {
    const bad = badRequest(req);
    if (bad) return bad;
    const month = req.query.month === undefined || req.query.month === '' ? null : String(req.query.month);
    if (month !== null && !/^\d{4}-\d{2}$/.test(month)) return { error: 'the month is YYYY-MM', status: 400 };
    return historyView(dirs, gameOf(req), scopeOf(req), await history(), extraOf(gameOf(req)), month);
  }));
  app.get('/api/admin/draw/:game/:date', (req, res) => answerLater(res, async () => {
    const bad = badRequest(req);
    if (bad) return bad;
    const date = isoDay(req.params.date);
    if (!date) return { error: 'the date is YYYY-MM-DD', status: 400 };
    return drawView(dirs, gameOf(req), date, scopeOf(req), await history(), rankings.loadReport(dirs.databaseDir), extraOf(gameOf(req)));
  }));
  app.get('/api/admin/market/:market/workbench', (req, res) => answerLater(res, async () => {
    const s = source(req);
    return s.error ? s : workbenchOf(s.market, s.view);
  }));
  app.get('/api/admin/market/:market/workbench/books/:rule', (req, res) => answerLater(res, async () => {
    const s = source(req);
    if (s.error) return s;
    if (!BOOK_RULES.includes(req.params.rule)) return { error: `the rule is one of ${BOOK_RULES.join(', ')}`, status: 404 };
    return bookSeries(s.view, req.params.rule) || { error: 'this market has no such book', status: 404 };
  }));
  app.get('/api/admin/market/:market/workbench/orders/:game', (req, res) => answerLater(res, async () => {
    const s = source(req);
    if (s.error) return s;
    if (!['day', 'week'].includes(req.params.game)) return { error: 'the game is day or week', status: 404 };
    return orderDetailOf(s.market, s.view, req.params.game) || { error: 'this market has no order book', status: 404 };
  }));
  app.get('/api/admin/market/:market/workbench/instrument/:symbol', (req, res) => answerLater(res, async () => {
    const s = source(req);
    if (s.error) return s;
    if (!SYMBOL.test(req.params.symbol)) return { error: 'unknown instrument', status: 404 };
    return instrumentOf(s.market, s.view, req.params.symbol) || { error: 'unknown instrument', status: 404 };
  }));
}

module.exports = { SCOPES, MARKETS, BOOK_RULES, LIVENESS_FILE, AFTER_CLOSE_TEXT, isoDay, dayFilesOf, readDay, readFull, livenessOf, drawLiveness, liveMarksOf,
  afterCloseOf, historyView, drawView, planOf, weekOf, followedOf, booksOf, bookSeries, instrumentOf, modelsOf, guardOf, ordersOf, orderDetailOf, exampleOf, workbenchOf, workbenchSource, install };
