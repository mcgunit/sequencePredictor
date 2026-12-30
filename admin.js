// admin.js - the JSON behind the admin section of the React app (21 Oct 2026: the decision to replace the
// old pages with the app; the users get a slim Lottery / Crypto / Stocks / Council, the administrator everything).
// Read-only routes under /api/admin, all behind the session (auth.middleware answers a signed-out request with a
// JSON 401 first) and behind the admin guard below (a signed-in user who is not the administrator gets a JSON 403):
//
//   GET /api/admin/controls               the four Sunday controls for all 11 games, grouped Lottery / Markets
//   GET /api/admin/controls/:game         one game's four controls in full (the drawer)
//   GET /api/admin/signals                per game what was found that chance does not easily explain (signals.js), from the
//                                         report's row tests and learning checks, the Randomness watch and Q2
//   GET /api/admin/models                 Best model per game, with each game's top five (the users' rows)
//   GET /api/admin/models/:game           one game's ranking, its lotto multi-pick table and its best combination
//   GET /api/admin/phase-shift[/:game]    the tracked lag peaks (the old "Phase-shift check" card)
//   GET /api/admin/randomness[/:game]     the Randomness watch (the fair-count tests, the autoencoder, the Q2 verdict;
//                                         entropy and KL as figures)
//   GET /api/admin/week                   This week: the weekend's runs, today's predictor, the tuners, the controls
//                                         matrix with each cell's run of weeks, since Monday (phase P2)
//   GET /api/admin/tuning[/:game]         Tuning gates: this weekend's decisions by tuner and by game, one game's
//                                         rows with their scores and their last four weekends (phase P2)
//   GET /api/admin/history/:game, /api/admin/draw/:game/:date, /api/admin/market/:market/workbench[/...]
//                                         the Workbench (workbench.js, batch 4): every past draw, one draw, the market
//                                         workbench; Top there is the five ranked first before each draw (rankhistory.js)
//
// Week over week (21 Oct 2026, the decision): data/readings/<sunday>.json, one summary of the four Sunday
// controls per weekend (weekReading below; readings.js writes it after the Sunday plan, tracked in git). A control's
// cell carries its own Sunday, the number of weeks in a row it has read the same, and - only when last week read
// differently - what it read then: the page colours a change, never a state that holds every week.
//
// The per-game routes take ?scope=all (the default, every row) or ?scope=top (the users' top five only, from
// ranking.js usersTop: the first five ranked rows that are in the game's newest day file - the five rows /lottery
// shows a user; for a market game the five of its History game view).
//
// The figures are the ones the old History cards printed (server.js generatePerformanceSummary,
// generateMultiPickSummary, generateCombinationSummary, generateLagAnalysis, generateRandomnessWatch and the
// feature-control card), built by pure functions below so the rules are testable (test/admin.test.js), with what
// the admin plan lists as broken fixed at the source: a keno profit bound comes with the raw profit per bet and
// what the bound is measured against (a fair ticket), Q0 tests each row on its live draws against its own fair level
// (27 Oct 2026; the null band is context), a combination's p value travels with its value. Nothing here colours a number: each figure carries its window and
// unit, and the page decides how to show it. No raw record is ever sent.
//
// Every source file is read once per change (cache keyed by modification time and size): modelPerformance.json is
// about 1.5 MB, the control records are many small files.
'use strict';

const fs = require('fs');
const path = require('path');
const brussels = require('./brussels');
const controls = require('./controls');
const gates = require('./gates');
const markets = require('./markets');
const rankings = require('./ranking');
const signals = require('./signals');
const workbench = require('./workbench');

const LOTTERY_GAMES = ['lotto', 'euromillions', 'eurodreams', 'vikinglotto', 'jokerplus', 'pick3', 'keno'];
// the month games (cryptomonth, sharesmonth, 18 Nov 2026) are not in this list: it drives the controls, the tuning
// matrix and the gates, and the month games are neither tuned nor in the controls
const MARKET_GAMES = ['crypto', 'shares', 'cryptoweek', 'sharesweek'];
const GAMES = LOTTERY_GAMES.concat(MARKET_GAMES);
const GROUPS = [{ name: 'Lottery', games: LOTTERY_GAMES }, { name: 'Markets', games: MARKET_GAMES }];
const groupOf = (game) => (MARKET_GAMES.includes(game) ? 'Markets' : 'Lottery');
const isMarketGame = (game) => MARKET_GAMES.includes(game);
// What one scored row - one draw of the game - is: every count of draws, table rows, windows and histories in a
// game's JSON is in this unit (the week games' "draws" are weeks, shares' are trading days).
const UNIT = { lotto: 'draws', euromillions: 'draws', eurodreams: 'draws', vikinglotto: 'draws', jokerplus: 'days', pick3: 'days',
  keno: 'days', crypto: 'days', shares: 'trading days', cryptoweek: 'weeks', sharesweek: 'weeks', cryptomonth: 'months', sharesmonth: 'months' };
// the feature-control variants by their short code, as on the mockup's dots
const VARIANT_CODE = { logistic: 'lr', gradient_boosting: 'gb', quantum_kernel: 'qk', quantum_vqc: 'qv', classical_svm: 'svm' };
// The Randomness watch has no fixed tripwire (decision 2026-12-22, second audit). Until then it rang on "entropy under
// 0.95" or "KL against the stored draws above 0.1" - the same two numbers for every game, out of reach on the set
// games (a fair Lotto window sits 13 sd from 0.95), so "normal" said nothing - and on the autoencoder's "lowest z of
// the last 30 draws under -3", which held one crossing for 30 draws. What rings now is written by the report
// (src/WatchNulls.py): three fair-count tests per lottery game, each ringing on the report's own false_alarm share of
// fair looks, and the autoencoder's rule 2 (the newest draw's NLL the lowest or the highest of the scored draws).
// Entropy and KL stay as figures. A report from before that day carries no test: nothing of it rings here, and its
// autoencoder line is shown as the old rule read it, marked as that rule.
const WATCH_TESTS = { window: 'window_vs_fair', history: 'history_vs_fair', change: 'window_vs_before' };
const AE_OLD_WINDOW = 30;   // rule 1, until 2026-12-22: the autoencoder's lowest z over the last 30 scored draws, alert under -3
const AE_OLD_Z = -3;
const FLAT_ABOVE = 0.95;    // the phase-shift summary counts the rows whose z lies above this share of flat profiles
// the phase-shift card (Helpers.py): draws +1 .. +30 per run, the last 60 runs kept, a lag "tracked" from 3 runs
// with at least half of them agreeing; the trail shows the newest 8 steps
const LAG_MAX = 30;
const LAG_RUNS_KEPT = 60;
const TRAIL_SHOWN = 8;
const SCOPES = ['all', 'top'];
// the day the markets went live (crypto 1 Oct 2026, shares 5 Oct; every stored day before is back-built): a since
// record from on or before it covers every live day
const MARKETS_STARTED = '2026-10-01';

// --- small helpers -----------------------------------------------------------
const num = (x) => { const v = Number(x); return x === null || x === undefined || x === '' || !Number.isFinite(v) ? null : v; };
const round = (digits) => (x) => (num(x) === null ? null : Math.round(num(x) * 10 ** digits) / 10 ** digits);
const r2 = round(2);
const r3 = round(3);
const r4 = round(4);
// Instants as ISO UTC with a Z. The records mix forms: the Q0 and Q2 generated_at and modelPerformance's
// generatedAt are UTC written without a zone, the feature-control and market-rows times carry +00:00.
function isoUtc(value) {
  if (value === null || value === undefined || value === '') return null;
  const text = String(value);
  const date = new Date(/[zZ]$|[+-]\d\d:?\d\d$/.test(text) ? text : `${text}Z`);
  return Number.isNaN(date.getTime()) ? null : date.toISOString().replace(/\.\d{3}Z$/, 'Z');
}
const latest = (values) => values.filter(Boolean).sort().pop() || null;
const earliest = (values) => values.filter(Boolean).sort()[0] || null;
// an array field of a record, or [] when the record has something else there
const list = (v) => (Array.isArray(v) ? v : []);
const range = (values) => {
  const v = values.filter((x) => x !== null && x !== undefined);
  return v.length ? { min: Math.min(...v), max: Math.max(...v) } : null;
};
// A message for the page without the server's absolute paths: each one cut to its file name (services.js writes
// "cannot open /root/.../council.log: ..."). Only a path that starts a word is absolute: a relative one
// ("data/database/pick3/2026-10-20.json" in a git line) and a date ("2026/10/21") stay as they are.
const noPaths = (text) => (text === null || text === undefined ? null
  : String(text).replace(/(^|[\s('"`=:,[{<])(?:\/[\w.@+-]+)+\/([\w.@+-]+)/g, '$1$2'));

// --- reading, once per change --------------------------------------------------
const cache = new Map();   // key -> {sig, value}
function stampOf(file) {
  try { const s = fs.statSync(file); return `${file}@${s.mtimeMs}:${s.size}`; } catch (e) { return `${file}@none`; }
}
// The value of build(), rebuilt only when one of the files it reads changed (or appeared, or went).
function memo(key, files, build) {
  const sig = files.map(stampOf).join('|');
  const hit = cache.get(key);
  if (hit && hit.sig === sig) return hit.value;
  const value = build();
  cache.set(key, { sig, value });
  return value;
}

// The folders read: data/database (modelPerformance.json), data/controls (the Sunday records), data/markets (the
// regime logs), data/readings (the weekly readings), each overridable; root is the checkout (bestParams_<game>.json
// and its git history for the tuning gates, config/scheduler.json for the runs, log/ for their log slices).
function resolveDirs({ dataDir, root, databaseDir, controlsDir, marketsDir, readingsDir, schedulerFile, logDir } = {}) {
  const top = root || __dirname;
  const data = dataDir || path.join(top, 'data');
  return {
    databaseDir: databaseDir || path.join(data, 'database'),
    controlsDir: controlsDir || path.join(data, 'controls'),
    marketsDir: marketsDir || path.join(data, 'markets'),
    readingsDir: readingsDir || path.join(data, 'readings'),
    schedulerFile: schedulerFile || path.join(top, 'config', 'scheduler.json'),
    logDir: logDir || path.join(top, 'log'),
    root: top,
  };
}

const isFile = (file) => { try { return fs.statSync(file).isFile(); } catch (e) { return false; } };
// One game's control records, each read through controls.js / markets.js and kept until its file changes.
// unreadable: the parts whose file is there but did not load (cut short, not JSON, not this game's record) -
// 'q2', 'fc', 'rows', and 'q0:<mode>' per control - so the page says so instead of "no record yet". The writers
// (NullControls.py, IrrelevantFeatureControl.py, MarketRows.py) write in place, so a Sunday reader can catch a file
// half written; RandomnessDiscrimination.py writes a record whole or not at all since 30 Dec 2026.
function readControls(dirs, game) {
  const cd = dirs.controlsDir;
  const q0Files = controls.MODES.map((mode) => path.join(cd, 'results', `${game}-${mode}.json`));
  const q2Folder = path.join(cd, 'discrimination');
  let q2Files = [];
  try { q2Files = fs.readdirSync(q2Folder).filter((f) => f.startsWith(`${game}-w`) && f.endsWith('.json')).sort().map((f) => path.join(q2Folder, f)); } catch (e) { q2Files = []; }
  const fcFile = path.join(cd, 'features', `${game}.json`);
  const rowsFile = path.join(cd, 'markets', `${game}-rows.json`);
  const q0 = memo(`q0:${cd}:${game}`, q0Files, () => controls.loadNullControls(cd, game));
  const q2 = memo(`q2:${cd}:${game}`, [q2Folder, ...q2Files], () => controls.loadDiscrimination(cd, game));
  const fc = memo(`fc:${cd}:${game}`, [fcFile], () => controls.loadFeatureControl(cd, game));
  const rows = isMarketGame(game) ? memo(`rows:${cd}:${game}`, [rowsFile], () => markets.loadRows(cd, game)) : null;
  const unreadable = [
    ...controls.MODES.filter((mode, i) => !q0[mode] && isFile(q0Files[i])).map((mode) => `q0:${mode}`),
    ...(!q2 && q2Files.length ? ['q2'] : []),
    ...(!fc && isFile(fcFile) ? ['fc'] : []),
    ...(isMarketGame(game) && !rows && isFile(rowsFile) ? ['rows'] : []),
  ];
  return { q0, q2, fc, rows, unreadable };
}
// The parts of a game's errors that come from files that did not load: a part with nothing to show (q2, fc, rows).
// Q0 is no Sunday record since 27 Oct 2026: its error is a game without a row test (q0Of's error, named by the
// overview), and a NullControls record that did not load only leaves the band's context out (q0.bandUnreadable, or
// band.missing for a band from one control).
function unreadableErrors(unreadable, view) {
  const parts = unreadable || [];
  return ['q2', 'fc', 'rows'].filter((part) => parts.includes(part) && !view[part]);
}
// The controls a band is not built from, each with whether its file is there but did not load: a band from one
// control (the other missing, or caught half written) is not the higher of the two the rule names.
const bandMissing = (band, unreadable) => controls.MODES.filter((mode) => !band.modes[mode])
  .map((mode) => ({ mode, unreadable: (unreadable || []).includes(`q0:${mode}`) }));
function readRegimes(dirs, game) {
  if (!isMarketGame(game)) return null;
  return memo(`regimes:${dirs.marketsDir}:${game}`, [path.join(dirs.marketsDir, `${game}-regimes.json`)], () => markets.loadRegimes(dirs.marketsDir, game));
}
const readReport = (dirs) => rankings.loadReport(dirs.databaseDir);
// Market games: the row the users' page (/app/crypto, /app/shares, api.js) follows - the daily plan for crypto and
// shares, the week card for cryptoweek and sharesweek, by best book (markets.js pickPlan / pickWeek) - which is not
// the History ranking's top five. From 28 Dec 2026 the plan may follow no row (markets.js, the edge rule: no book is
// ahead of the market): row null, waits true, and the models line says so instead of saying nothing (2026-12-23).
// null for a lottery game or a market without its record.
function followsOf(game, record) {
  if (!isMarketGame(game) || !record) return null;
  const market = game.replace(/week$/, '');
  const week = game !== market;
  const pick = (week ? markets.pickWeek : markets.pickPlan)(markets.describeMarket(record), market);
  if (!pick.model && pick.state !== 'wait') return null;
  return { row: pick.model ? pick.model.name : null, waits: !pick.model, page: market === 'crypto' ? 'Crypto' : 'Stocks', book: week ? 'week' : 'daily',
    byBook: pick.byBook, rule: pick.ruleName };
}
function readFollows(dirs, game) {
  if (!isMarketGame(game)) return null;
  return memo(`follows:${dirs.marketsDir}:${game}`, [path.join(dirs.marketsDir, `${game}.json`)], () => followsOf(game, markets.loadMarket(dirs.marketsDir, game)));
}
const readAll = (dirs) => Object.fromEntries(GAMES.map((game) => [game, readControls(dirs, game)]));

// --- the ranking a game's rows are read against ---------------------------------
const gameInfo = (report, game) => (report && report.games && report.games[game] && Array.isArray(report.games[game].models) ? report.games[game] : null);
// today: the names in the game's newest day file (ranking.namesToday), or null - then the first five of the ranking
const topOf = (report, game, today = null) => rankings.usersTop(report, game, today);
// the games paid from each draw's own prize table (src/PrizeTables.py, 3 Nov 2026)
const PRIZE_TABLE_GAMES = ['lotto', 'euromillions', 'eurodreams'];
const isMoney = (metric) => metric === 'profit_bound' || metric === 'profit_per_bet';
// What a game's ranking value measures, in words: its unit, and for a profit bound its cap, its bound and what it
// is measured against.
function measureOf(game, metric) {
  if (metric === 'profit_bound') {
    return { unit: 'EUR per bet', text: rankings.METRIC_TEXT.profit_bound, capEur: 20, bound: 'mean minus 1 SE over the draws',
      against: game === 'keno' ? 'a fair ticket of its size (0 = a fair ticket; not money won)'
        : (PRIZE_TABLE_GAMES.includes(game) ? "each draw's own prize table (money; one grid a row)" : 'the payout table (money)') };
  }
  if (metric === 'profit_per_bet') return { unit: 'EUR per bet', text: rankings.METRIC_TEXT.profit_per_bet, against: 'the payout table (money)' };
  return { unit: 'hits per draw', text: rankings.METRIC_TEXT.avg_hits };
}
// A row's live draws over its whole record, so draws minus live = back-built or late: the report's live_draws. A market
// game's are the days whose ticket was out before the close (Helpers.py, from 21 Oct 2026); a lottery game's the draws
// whose ticket was saved before the sales close, a ticket rewritten after the draw counted as it stood at the close
// (src/Liveness.py, from 27 Oct 2026: recoveredOf says how many) - a second row of one name on a draw is not live
// either. A lottery game without them (a report from before, or one whose liveness could not be judged) shows no
// split, nor does one whose liveness reads 'unchecked' (no git and no earlier check: its live_draws count every
// unchecked draw as not live, which is no evidence of a back-built or late ticket; 27 Oct 2026 review). A market report
// written before 21 Oct has only the since record, which counts the same days but from the freeze date on: it stands
// in only while the freeze is on or before the day the markets went live (27 Sep today); a later freeze would turn
// earlier live days into back-built ones, so then the split is not shown.
const livenessUnchecked = (info) => Boolean(info && info.liveness && info.liveness.checked === 'unchecked');
function liveOf(game, info) {
  if (!info || (!isMarketGame(game) && livenessUnchecked(info))) return () => undefined;
  const byName = {};
  if (info.models.some((m) => m && num(m.live_draws) !== null)) {
    info.models.forEach((m) => { if (m) byName[m.name] = num(m.live_draws) || 0; });
    return (name) => (byName[name] === undefined ? 0 : byName[name]);
  }
  if (!isMarketGame(game)) return () => undefined;
  if (!info.since || !Array.isArray(info.since.models) || !(String(info.since.date) <= MARKETS_STARTED)) return () => undefined;
  info.since.models.forEach((m) => { if (m) byName[m.name] = num(m.draws) || 0; });
  return (name) => (byName[name] === undefined ? 0 : byName[name]);
}
// A lottery row's live draws that were rewritten after the draw and are scored as they stood at the close (the
// report's live.recovered); undefined without a live record, or with an 'unchecked' one (liveOf).
function recoveredOf(info) {
  const byName = {};
  if (livenessUnchecked(info)) return () => undefined;
  ((info && info.models) || []).forEach((m) => { if (m && m.live && typeof m.live === 'object' && num(m.live.recovered) !== null) byName[m.name] = num(m.live.recovered); });
  return (name) => byName[name];
}
// What a game's ranking reads (decision 1, 27 Oct 2026): a lottery game whose report ranks on the live
// record (rankedOn 'live': only the tickets saved before each draw's sales close count, Helpers.py) is read on each
// row's live block - its value, figures and the 10-draw guard on live draws - with the all-draws value beside it;
// every other game on every stored draw. A game whose liveness could not be judged is never ranked on it.
function rankingBasis(info) {
  const live = Boolean(info && info.rankedOn === 'live' && info.live && typeof info.live === 'object');
  const of = (m) => (live ? (m && m.live && typeof m.live === 'object' ? m.live : {}) : m || {});
  return { live, rankedOn: live ? 'live' : 'all', of, minDraws: num(live ? info.live.minDrawsForRanking : info && info.minDrawsForRanking) || 0,
    draws: (m) => num(of(m).draws) || 0 };
}

// --- Q0: the per-row chance test -------------------------------------------------
// Since 27 Oct 2026 (B3 of the 26 Oct weekly reading) Q0 is the daily report's row test (src/RowChance.py, read through
// controls.describeChance): each row on its live draws, on the card's own hit scale, against the fair draw (lottery,
// exact) or its own tickets shuffled within blocks of 7 live days (markets); Holm over the game's family (the rows with
// minDrawsForRanking live draws); a row that read p < 0.05 on a Sunday is followed and judged on new live draws
// (confirmed at p < 0.01) - since 22 Dec 2026 on as many as the power asks for, and after 'not confirmed' it can be
// flagged and judged again at a stricter level (until then: once, on as many as flagged it). Pick3's hits are digits
// in place since that day. Until 27 Oct a row was "above" when its hits over every stored draw beat
// the game's band - which, under fair draws, put a lotto row above in 98% of weeks and re-read one record week after
// week. The band (NullControls.py) stays as context (band, the drawer's chart); it labels, greys and counts nothing.
// Only a CONFIRMED row counts anywhere a colour, chip, streak or headline appears; under 5% and holds are this week's
// figures, each next to what chance puts there. A payout game is tested on hits too, information only (inTile false).
// Every row line carries its own mean, live draws and null with its p (the plan-card trust rule).
// unreadable: readControls' list, so a band from one control names the other and why it is not there
const Q0_RULE = 'row test';
const byP = (a, b) => (a.p === null ? 1 : a.p) - (b.p === null ? 1 : b.p) || a.row.localeCompare(b.row);
function q0Lines(game, info, chance) {
  const recovered = recoveredOf(info);
  return (name) => {
    const c = chance && chance.rows[name];
    if (!c) return null;
    const out = { row: name, mean: r3(c.mean), live: c.draws, notLive: c.notLive, null: r3(c.null), p: c.p, pHolm: c.pHolm, inFamily: c.inFamily };
    if (recovered(name) !== undefined) out.recovered = recovered(name);
    if (c.fresh) out.fresh = c.fresh;
    // 22 Dec 2026: a market row's forward difference beside its block p (recorded, the block p stays the test), and the
    // first draw of a row's current method when it has a series break
    if (c.forward) out.forward = { diff: r3(c.forward.diff), p: c.forward.p, days: c.forward.days, seen: r3(c.forward.seen), unseen: r3(c.forward.unseen),
      gap: r3(c.forward.gap), persistence: { diff: r3(c.forward.persistence.diff), p: c.forward.persistence.p } };
    if (c.seriesBreak) out.seriesBreak = c.seriesBreak;
    return out;
  };
}
function q0Of(game, reports, info, unreadable = []) {
  const band = controls.nullBand(reports || {});
  const mode = band ? band.modes[band.from] : null;
  const models = info ? info.models : [];
  const minDraws = info ? num(info.minDrawsForRanking) || 0 : 0;
  const payout = info ? info.metric !== 'avg_hits' : false;
  const chance = controls.describeChance(info);
  const line = q0Lines(game, info, chance);
  const lines = models.map((m) => line(m.name)).filter(Boolean);
  const family = lines.filter((r) => r.inFamily && r.p !== null).sort(byP);
  // the rows the card names: those under 5% this week, and every followed or confirmed row - a row judged not confirmed
  // is counted (test.notConfirmed) and listed in the drawer, so the card does not grow with every verdict of the past
  const named = lines.filter((r) => (r.inFamily && r.p !== null && r.p < chance.test.alpha) || (r.fresh && r.fresh.state !== 'not confirmed')).sort(byP);
  return {
    ranking: payout ? 'profit' : 'hits', inTile: !payout,
    // test: the game's summary; error: why there is no test (no ranking, a report from before, a lottery game whose
    // liveness could not be judged, a test that failed) - never read as "none under"
    test: chance ? chance.test : null, error: info ? chance.error : 'no ranking for this game yet',
    lowest: family[0] || null,
    rows: named,
    confirmed: lines.filter((r) => r.fresh && r.fresh.state === 'confirmed').map((r) => r.row),
    followed: lines.filter((r) => r.fresh && (r.fresh.state === 'running' || r.fresh.state === 'stopped')).map((r) => r.row),
    leader: payout && models.length ? { row: models[0].name, draws: models[0].draws } : null,
    allRows: models.length, minDraws,
    // context only: at - the record the band comes from; modes - every control record's own time (what a NullControls
    // run wrote is judged on both); unreadable - no band because a record is there but did not load
    band: band ? { ceiling: r3(band.ceiling), from: band.from, rows: mode.rows, seeds: mode.seeds, history: mode.days, metric: band.metric,
      at: isoUtc(mode.generatedAt), modes: Object.keys(band.modes).map((m) => ({ mode: m, at: isoUtc(band.modes[m].generatedAt) })),
      missing: bandMissing(band, unreadable) } : null,
    bandUnreadable: !band && (unreadable || []).some((u) => u.startsWith('q0:')),
  };
}
// The overview's Q0 without what only the drawer reads (the page stays well under its size: 11 games, every week): a
// fresh record's flag figures and decision day, the band's ceiling - the overview keeps the band's basis and times (what
// a NullControls run wrote), and the control a band from one is missing.
// (22 Dec 2026: nor a row's earlier verdicts, its forward figures and the forward p of its flag and verdict - the drawer's)
const SLIM_FRESH = ['flagP', 'flagMean', 'flagNull', 'decidedOn', 'past', 'flagForwardP', 'forwardP', 'forwardDiff'];
const slimLine = (r) => {
  if (!r || (!r.fresh && !r.forward)) return r;
  const { forward, ...out } = r;
  if (r.fresh) out.fresh = Object.fromEntries(Object.entries(r.fresh).filter(([k, v]) => v !== null && !SLIM_FRESH.includes(k)
    && !(SLIM_OPEN.includes(k) && !['confirmed', 'not confirmed'].includes(r.fresh.state))));
  return out;
};
// 2026-12-23: the page writes the level, the power and the edge beside a verdict only, the lowest row's fresh record on
// the row's own line, and the verdict's rule in the drawer - with every reopened row running again on production's
// record these took the overview from 37 to 45 KB, past its 40
const SLIM_OPEN = ['alpha', 'power', 'edge', 'flagDraws'];
const SLIM_TEST = ['verdictLevels', 'edge', 'powerWanted', 'minVerdict', 'maxVerdict', 'series', 'forward', 'forwardUnder'];
const slimTest = (t) => t && Object.fromEntries(Object.entries(t).filter(([k]) => !SLIM_TEST.includes(k)));
const slimLowest = (r) => { if (!r) return r; const { fresh, ...out } = slimLine(r); return out; };
const slimQ0 = (q0) => ({ ...q0, test: slimTest(q0.test), lowest: slimLowest(q0.lowest), rows: q0.rows.map(slimLine),
  band: q0.band && { from: q0.band.from, rows: q0.band.rows, seeds: q0.band.seeds, history: q0.band.history, at: q0.band.at, modes: q0.band.modes, missing: q0.band.missing } });
// The drawer's table: every family row and every followed or judged row, lowest p first.
function q0Table(game, info) {
  const chance = controls.describeChance(info);
  const line = q0Lines(game, info, chance);
  return (info ? info.models : []).map((m) => line(m.name)).filter((r) => r && ((r.inFamily && r.p !== null) || r.fresh)).sort(byP);
}

// --- Q2: the randomness discrimination -----------------------------------------
// The draws a record actually used: RandomnessDiscrimination cuts one window per newest draw of each class (size
// windows from size + window - 1 draws) and splits both classes' windows into train and test, so train + test is
// twice the windows per class. drawsCap is only the --draws it asked for (at most the newest that many).
function q2DrawsUsed(record, window) {
  const shape = (record && record.shape) || {};
  const train = num(shape.windows_train);
  const test = num(shape.windows_test);
  return train === null || test === null || num(window) === null ? null : Math.round((train + test) / 2) + window - 1;
}
// status: controls.describeDiscrimination's - a record's own from 1 Nov 2026 on (verdict version 2), an older one's
// derived from its flags - with 'failed' for a run where a comparison scored fewer than 2 seeds (rule 7: fewer than 2
// real seeds, fair histories or reorderings; rule 8: fewer than 2 real seeds, 39 fair histories or 2 reorderings),
// never read as within.
// rule: the verdict version it was read under (1 = mean + 2 sd of 3 seeds, 5 for the markets; 2 = the bounds from the
// seed count; 7, decided 2026-12-30 = the bounds from histories read as the real one is; 8, decided 2026-12-31 = the
// null bound a rank among the fair histories). minWindows: the test windows
// the record was judged by - fewer read "too few draws" (fewWindows).
// thresholdSe, shuffledThreshold and bandK (the k of the null bound) come with a version-2 record only, null before.
// histories (rule 7 on, 2026-12-30): the fair histories the null bound was made from, each read over the same seeds
// as the real one - the threshold is then the bound for one further fair history, and bandK comes from this count.
// Rule 8 (2026-12-31, the rank among fair histories): the threshold is the fair history mean the real one must be
// above - no k and no standard error, so bandK and thresholdSe are null - and four keys come with it: reorderings (the
// shuffled bound's own count), fairAbove (the fair histories at or above the real one: the deciding number),
// rankAllowed (how many may be, 0 at 39 histories) and rankOneIn (40: one fair history in that many passes by luck).
function q2Of(record) {
  if (!record) return null;
  const d = controls.describeDiscrimination(record);
  return {
    status: d.status, rule: d.version,
    real: r3(d.real), threshold: r3(d.threshold), thresholdSe: r3(d.thresholdSe), shuffled: r3(d.shuffled), shuffledThreshold: r3(d.shuffledThreshold),
    bandK: r2(d.bandK),
    seeds: d.repetitions, windowsTest: d.windowsTest, fewWindows: d.windowsTest !== null && d.windowsTest < d.fewWindows, minWindows: d.fewWindows,
    window: d.window, drawsCap: d.draws, drawsUsed: q2DrawsUsed(record, d.window), quantum: d.quantum, at: isoUtc(d.generatedAt),
    // a market's direct test on the size of moves (2026-12-28), only when the record has one
    ...(d.direct ? { direct: d.direct } : {}),
    ...(d.grid ? { histories: d.grid.histories.null } : {}),
    ...(d.rank ? { reorderings: d.grid.histories.shuffled, fairAbove: d.grid.above.null, rankAllowed: d.rank.allowed, rankOneIn: d.rank.oneIn } : {}),
  };
}

// --- the meta-learner feature control ----------------------------------------------
function fcOf(record) {
  if (!record) return null;
  const d = controls.describeFeatureControl(record);
  const columns = d.variants.map((v) => v.realColumns).filter((x) => x);
  const count = (verdict) => d.variants.filter((v) => v.verdict === verdict).length;
  const maxColumns = columns.length ? Math.max(...columns) : null;
  return {
    fits: count('fits noise'), inconclusive: count('inconclusive'), ignored: count('noise ignored'), failed: count('failed'),
    // the chance share: what noise columns get from a model that cannot tell them from the base models
    columns: maxColumns, chanceShare: maxColumns !== null && d.noiseColumns !== null ? r3(d.noiseColumns / (maxColumns + d.noiseColumns)) : null,
    // table.days and lockbox_days_withheld count table rows: draws, in the game's unit; the lockbox rows are withheld from the table
    tableRows: d.tableDays, lockboxRows: d.lockboxDays, behind: d.behind, positional: d.positional,
    repeats: d.repeats, noiseColumns: d.noiseColumns,
    columnsAbove: d.variants.reduce((s, v) => s + v.above.length, 0), at: isoUtc(d.generatedAt),
    variants: d.variants.map((v) => {
      const out = { key: VARIANT_CODE[v.key] || v.key, verdict: v.verdict, share: r4(v.noiseShare), auc: [r2(v.heldoutWithout), r2(v.heldoutWith)] };
      if (v.above.length) out.above = v.above;
      return out;
    }),
  };
}

// --- market rows: the market rows against GARCH, uniform and the frequencies -----------
// The scored rows are the model rows: since 26 Oct 2026 the baselines carry a log-score too (MarketRows.py), and
// they are counted as baselines, never among the rows that beat something. frequency: the baseline every row is
// held against for "more than the frequencies" (null on a report from before); frequencyVsUniform: what knowing the
// frequencies alone scores against uniform - a row that beats uniform by no more than that has shown nothing else.
function rowsOf(record) {
  if (!record) return null;
  const d = markets.describeRows(record);
  const isBaseline = (r) => r.kind === 'baseline';
  const scored = d.rows.filter((r) => r.logScore !== null && !r.isReference && !isBaseline(r));
  const ref = d.referenceRow;
  const freq = d.frequencyRow;
  const interval = (x) => (x ? { mean: r4(x.mean), lo: r4(x.lo), hi: r4(x.hi), verdict: x.verdict } : null);
  return {
    window: d.days, requested: d.requested, firstDay: d.firstDay, lastDay: d.lastDay, lockboxWithheld: d.lockboxWithheld,
    reference: d.reference, rowsTotal: d.rows.length, rowsScored: scored.length, baselines: d.rows.filter(isBaseline).length,
    betterThanUniform: scored.filter((r) => r.vsUniform && r.vsUniform.verdict === 'better').map((r) => r.name),
    betterThanReference: scored.filter((r) => r.vsReference && r.vsReference.verdict === 'better').map((r) => r.name),
    noDifferenceVsReference: scored.filter((r) => r.vsReference && r.vsReference.verdict === 'no difference').length,
    referenceVsUniform: interval(ref && ref.vsUniform),
    frequency: d.frequency,
    // credited beyond the frequencies only above uniform too (markets.js vsBaselines, 2026-12-21): the frequencies can
    // score below uniform, and a row about as good as uniform then "beats" them
    betterThanFrequency: scored.filter((r) => r.vsBaselines === 'better').map((r) => r.name),
    referenceVsFrequency: interval(ref && ref.vsFrequency),
    referenceVsBaselines: ref ? ref.vsBaselines : null,
    frequencyVsUniform: interval(freq && freq.vsUniform),
    // the frequencies score below uniform (a weak bar, 2026-12-21); the bootstrap block in game days (null: days singly)
    frequencyBelowUniform: d.frequencyBelowUniform, bootstrapBlock: d.bootstrapBlock,
    // per interval column: the model rows held against it (the reference included), how many read 'better', and how
    // many chance alone gives (markets.js comparisonsOf, 2026-12-21): the page's chance figure per column
    comparisons: d.comparisons,
    // rows that put zero on a bin (MarketRows.py probability_forecast false, 2026-12-22): no probability forecast, so
    // no log-score and no log-score verdict (they are in none of the lists above); each is read on its exact hit rate
    // against the frequencies' ticket instead (points of exact rate, 95% interval). [] on a report from before the mark.
    notForecast: (Array.isArray(record.rows) ? record.rows : []).filter((r) => r && r.probability_forecast === false).map((r) => {
      const x = r.vs_frequency_exact && num(r.vs_frequency_exact.mean) !== null ? r.vs_frequency_exact : null;
      return { row: String(r.name), exact: r3(num(r.exact_rate)),
        vsFrequencyExact: x ? { mean: r4(num(x.mean)), lo: r4(num(x.lo)), hi: r4(num(x.hi)), verdict: String(x.verdict || '') } : null };
    }),
    errors: Object.keys(d.errors).length, hmmFeatures: d.hmmFeatures, at: isoUtc(d.generatedAt),
  };
}

// --- GET /api/admin/controls -----------------------------------------------------
// inputs: {game: {q0, q2, fc, rows}} as readControls returns them; report: the parsed modelPerformance.json.
// One part of a game's view, or null with the part named in errors when its record cannot be read as built: a
// record that parses but has a broken shape costs its own cell, never the whole page (controls.js: a page must
// never fail because of one record).
function guarded(errors, part, build) {
  try { return build(); } catch (e) {
    console.error(`[${new Date().toISOString()}] admin.js: ${part}:`, e.message);
    errors.push(part);
    return null;
  }
}
// a game's Q0 with no test, no rows and no band, for a game whose Q0 could not be built
const NO_Q0 = { ranking: 'hits', inTile: false, test: null, error: 'the row test could not be read', lowest: null, rows: [], confirmed: [], followed: [],
  leader: null, allRows: 0, minDraws: 0, band: null, bandUnreadable: false };
// One game's Q0 for the overview, the drawer and the readings: a game without a row test is named in errors ('q0').
function q0Part(errors, game, input, info) {
  const q0 = guarded(errors, 'q0', () => q0Of(game, input.q0, info, input.unreadable)) || NO_Q0;
  if (!q0.test && !errors.includes('q0')) errors.push('q0');
  return q0;
}
function controlsOverview(inputs, report, now = new Date()) {
  const games = {};
  GAMES.forEach((game) => {
    const input = inputs[game] || {};
    const errors = [];
    games[game] = {
      game, unit: UNIT[game],
      q0: slimQ0(q0Part(errors, game, input, gameInfo(report, game))),
      q2: guarded(errors, 'q2', () => q2Of(input.q2)),
      fc: guarded(errors, 'fc', () => fcOf(input.fc)),
      rows: isMarketGame(game) ? guarded(errors, 'rows', () => rowsOf(input.rows)) : null,
      errors,
    };
    const g = games[game];
    unreadableErrors(input.unreadable, { q2: g.q2, fc: g.fc, rows: g.rows }).forEach((part) => { if (!errors.includes(part)) errors.push(part); });
  });
  const all = GAMES.map((g) => games[g]);
  const q0s = all.filter((g) => g.q0.band);
  const tested = all.filter((g) => g.q0.test);
  const headline = tested.filter((g) => g.q0.inTile);
  const payout = tested.filter((g) => !g.q0.inTile);
  const sum = (list, key) => list.reduce((s, g) => s + g.q0.test[key], 0);
  const q2s = all.filter((g) => g.q2);
  const inGroup = (name) => (g) => groupOf(g.game) === name;
  const fcs = all.filter((g) => g.fc);
  const rows = all.filter((g) => g.rows);
  const q0Times = GAMES.flatMap((g) => Object.values((inputs[g] || {}).q0 || {}).map((r) => isoUtc(r && r.generated_at)));
  const seedsOf = (list, pick) => [...new Set(list.map(pick).filter((x) => x !== null && x !== undefined))].sort((a, b) => a - b);
  const tiles = {
    q0: {
      // the headline (27 Oct 2026): the rows CONFIRMED on new draws in the hit-ranked games, the only figure that counts;
      // holds, under 5% (with what chance puts there) and followed are this week's figures beside it
      confirmed: headline.reduce((s, g) => s + g.q0.confirmed.length, 0),
      confirmedRows: headline.flatMap((g) => g.q0.confirmed.map((row) => ({ game: g.game, row }))),
      holds: sum(headline, 'holds'), under: sum(headline, 'under'), expected: r2(sum(headline, 'expected')), family: sum(headline, 'family'),
      followed: sum(headline, 'followed'), stopped: sum(headline, 'stopped'), notConfirmed: sum(headline, 'notConfirmed'),
      // games: the hit-ranked games with a family; tooFew: those tested whose rows have too few live draws yet (the week
      // games until 10 live weeks), with the most live draws of a row and the minimum
      games: headline.filter((g) => g.q0.test.family).length, hitRankedGames: all.filter((g) => g.q0.ranking === 'hits' && gameInfo(report, g.game)).length,
      tooFew: headline.filter((g) => !g.q0.test.family).map((g) => ({ game: g.game, liveMax: g.q0.test.liveMax, minDraws: g.q0.test.minDraws })),
      // the payout games, tested on hits: information only, out of every figure above
      payout: { games: payout.map((g) => g.game), under: sum(payout, 'under'), expected: r2(sum(payout, 'expected')), holds: sum(payout, 'holds'),
        followed: sum(payout, 'followed'), confirmed: payout.reduce((s, g) => s + g.q0.confirmed.length, 0), notConfirmed: sum(payout, 'notConfirmed') },
      // the games with no row test, named with why: never counted as "none under"
      noTest: all.filter((g) => !g.q0.test).map((g) => ({ game: g.game, why: g.q0.error })),
      at: isoUtc(report && report.generatedAt),
      // context: the NullControls band records (both controls; a band's own time is the record it comes from)
      band: { games: q0s.length, from: earliest(q0Times), at: latest(q0Times),
        oneControl: all.filter((g) => g.q0.band && g.q0.band.missing.length).map((g) => ({ game: g.game, from: g.q0.band.from, missing: g.q0.band.missing })) },
    },
    q2: {
      above: q2s.filter((g) => g.q2.status === 'above').length, of: q2s.length,
      aboveGames: q2s.filter((g) => g.q2.status === 'above').map((g) => g.game),
      tooFewGames: q2s.filter((g) => g.q2.status === 'too few draws').map((g) => g.game),
      // a run where a comparison scored fewer than 2 seeds (rule 7: fewer than 2 real seeds, fair histories or
      // reorderings): no reading, named so it is never counted as within
      failedGames: q2s.filter((g) => g.q2.status === 'failed').map((g) => g.game),
      seeds: Object.fromEntries(GROUPS.map((grp) => [grp.name, seedsOf(q2s.filter(inGroup(grp.name)), (g) => g.q2.seeds)])),
      // the games out of the denominator, named: no record yet, or one that could not be read
      missing: all.filter((g) => !g.q2 && !g.errors.includes('q2')).map((g) => g.game), unreadable: all.filter((g) => !g.q2 && g.errors.includes('q2')).map((g) => g.game),
      from: earliest(q2s.map((g) => g.q2.at)), at: latest(q2s.map((g) => g.q2.at)),
    },
    fc: {
      fits: fcs.reduce((s, g) => s + g.fc.fits, 0), inconclusive: fcs.reduce((s, g) => s + g.fc.inconclusive, 0),
      ignored: fcs.reduce((s, g) => s + g.fc.ignored, 0), failed: fcs.reduce((s, g) => s + g.fc.failed, 0),
      variants: fcs.reduce((s, g) => s + g.fc.variants.length, 0), games: fcs.length,
      missing: all.filter((g) => !g.fc && !g.errors.includes('fc')).map((g) => g.game), unreadable: all.filter((g) => !g.fc && g.errors.includes('fc')).map((g) => g.game),
      from: earliest(fcs.map((g) => g.fc.at)), at: latest(fcs.map((g) => g.fc.at)),
    },
    rows: {
      beatReference: rows.reduce((s, g) => s + g.rows.betterThanReference.length, 0), games: rows.length,
      referenceAboveUniform: rows.filter((g) => g.rows.referenceVsUniform && g.rows.referenceVsUniform.verdict === 'better').length,
      // the games whose report holds the reference against the frequencies (26 Oct 2026 on), and in how many it beats them
      frequencyGames: rows.filter((g) => g.rows.referenceVsFrequency).length,
      // above uniform and the frequencies both (vsBaselines, 2026-12-21; the frequencies alone before), and the games
      // whose frequencies score below uniform
      referenceAboveFrequency: rows.filter((g) => g.rows.referenceVsBaselines === 'better').length,
      frequencyBelowUniform: rows.filter((g) => g.rows.frequencyBelowUniform).length,
      windows: rows.map((g) => ({ game: g.game, window: g.rows.window, unit: g.unit })),
      missing: MARKET_GAMES.filter((g) => !games[g].rows),
      unreadable: MARKET_GAMES.filter((g) => !games[g].rows && games[g].errors.includes('rows')),
      from: earliest(rows.map((g) => g.rows.at)), at: latest(rows.map((g) => g.rows.at)),
    },
  };
  return {
    builtAt: isoUtc(now.toISOString()),
    rankingAt: isoUtc(report && report.generatedAt),
    meta: {
      q0: { rule: Q0_RULE, metric: 'hits per draw (week games: per week; pick3: digits in place since 22 Dec 2026), on live draws',
        test: 'each ranked row on its live draws: lottery against the exact fair-draw null (the hits a fair draw gives tickets of the same shape), '
          + 'markets against its own tickets shuffled within blocks of 7 live days (weeks), outcomes fixed, 20,000 times - conservative for a row '
          + 'that follows recent outcomes, so the forward difference (own day minus the same ticket on the next 6 days, sign-flip p) is recorded '
          + 'beside it since 22 Dec 2026 and decides nothing yet; p one-sided; Holm over the rows with at least minDraws live draws',
        under: 'raw p < 0.05, next to what chance puts there (lottery: the sum of each row\'s discrete level; markets: rows x 0.05)',
        holds: 'still under 0.05 after Holm\'s correction for the rows compared - a figure, never a colour or a streak',
        followed: 'from the first Sunday a row\'s live record read p < 0.05; judged on new live draws - as many as give 50% power at +20% hits, '
          + '52 to a year of the game\'s draws: confirmed at p < 0.01, not confirmed otherwise (with that verdict\'s power); after not confirmed '
          + 'flagged again on the draws after the verdict only and judged at 0.005, then 0.0025 (since 22 Dec 2026; until then judged once on as '
          + 'many draws as flagged it); stopped after four weeks without a new live draw',
        headline: 'the confirmed rows of the hit-ranked games; the payout games are tested on hits, information only',
        band: 'context only: the best of 8 untuned rows on 120 fair draws + 2 sd across seeds, the higher of synthetic and shuffled (NullControls.py)',
        rows: range(q0s.map((g) => g.q0.band.rows)), history: range(q0s.map((g) => g.q0.band.history)),
        seeds: Object.fromEntries(GROUPS.map((grp) => [grp.name, seedsOf(q0s.filter(inGroup(grp.name)), (g) => g.q0.band.seeds)])),
        live: 'live = draws whose ticket was saved before the sales close, over the whole record (live_draws) - lottery: stamped or committed '
          + 'before it, a ticket rewritten after the draw scored as it stood at the close (recovered); markets: out before the close; '
          + 'notLive = back-built or late (and a second row of one name on a draw)' },
      // rule: version 2 (the records from 1 Nov 2026 on), version 3 from 22 Nov 2026 on (the margin on the shuffled bound);
      // k comes from each record's own seed count, so it is not named
      q2: { metric: 'best 0.5 + |AUC - 0.5| of the classifier suite, mean over seeds (rule 4, from 22 Dec 2026 on; the best AUC before)', axis: [0.5, 1.0], fewWindows: controls.FEW_WINDOWS,
        rule: 'above = the real mean above the null bound (null mean + k sd: the 97.7% bound for one fair run, k from the seed count: 2.19 at 20) '
          + `and above the shuffled control's bound (shuffled mean + k sd, the same way; from 22 Nov 2026 on plus two standard errors of that bound); too few draws under ${controls.FEW_WINDOWS} test windows, `
          + 'fixed by the history before the run; cannot be decided when a bound is not under 1, the highest score there is; failed when a comparison scored fewer than 2 seeds. '
          + 'Rule 5, the markets from 28 Dec 2026 on: the same on the logit scale. Rule 6, the lottery games from 29 Dec 2026 on: rule 4 with the quantum models at the width the served rows use. '
          + 'Rule 7, every game from 30 Dec 2026 on: both bounds from histories read as the real one is (M fair histories and M reorderings, each over the same seeds), '
          + 'where a mean over seeds was held against the bound for a single run; failed there on fewer than 2 real seeds, fair histories or reorderings scored. '
          // 2026-12-31: the null bound from ranks, exact whatever the spread of the fair histories' means
          + 'Rule 8, every game from 31 Dec 2026 on: the real history must score above every one of the 39 fair histories read over the same seeds, so 1 fair history in 40 passes by luck, exactly '
          + '(above all but 1 from 79 fair histories on); the reorderings\' bound as in rule 7 (mean + k sd + 2 standard errors, over 20 reorderings); '
          + 'failed there on fewer than 2 real seeds, 39 fair histories or 2 reorderings scored' },
      fc: { share: "the noise columns' share of training importance", chanceShare: 'noise columns / (base-model columns + noise columns)',
        auc: '[held-out AUC without noise, with noise]', variants: Object.fromEntries(Object.entries(VARIANT_CODE).map(([k, c]) => [c, controls.VARIANT_LABELS[k] || k])) },
      rows: { score: 'mean log-score difference per draw against the reference (GARCH) and uniform, 95% interval', pnl: 'left out: price units' },
    },
    tiles,
    groups: GROUPS.map((grp) => ({ name: grp.name, games: grp.games.map((g) => games[g]) })),
  };
}

// --- GET /api/admin/controls/:game -------------------------------------------------
function controlsDrawer(game, input, report, regimesRecord = null, now = new Date()) {
  const info = gameInfo(report, game);
  const reports = (input && input.q0) || {};
  const unreadable = (input && input.unreadable) || [];
  const errors = [];
  const q0 = q0Part(errors, game, { q0: reports, unreadable }, info);
  // every family row and every followed or judged row; the band's two controls in full, as context
  const table = guarded(errors, 'q0', () => q0Table(game, info)) || [];
  const modes = guarded(errors, 'q0', () => buildModes(reports)) || {};
  const q2 = guarded(errors, 'q2', () => q2Full(input && input.q2));
  const fc = guarded(errors, 'fc', () => fcFull(input && input.fc));
  const rows = isMarketGame(game) ? guarded(errors, 'rows', () => rowsFull(input && input.rows)) : null;
  const regimes = isMarketGame(game) ? guarded(errors, 'regimes', () => markets.describeRegimes(regimesRecord, null).map((r) => ({
    row: r.row, date: r.date, label: r.label, regimes: r.regimes, probability: r3(r.probability), volatilityRank: r.volatilityRank,
    template: r.template, features: r.features, history: r.history }))) : null;
  unreadableErrors(unreadable, { q2, fc, rows }).forEach((part) => errors.push(part));
  return {
    game, group: groupOf(game), unit: UNIT[game], builtAt: isoUtc(now.toISOString()), rankingAt: isoUtc(report && report.generatedAt),
    q0: { ...q0, table, modes }, q2, fc, rows, regimes, errors: [...new Set(errors)],
  };
}
// the drawer's parts, each built on its own (controlsDrawer guards them one by one)
function buildModes(reports) {
  const modes = {};
  Object.keys(reports).forEach((mode) => {
    const r = reports[mode];
    modes[mode] = {
      best: r4(r.best_row_mean), sd: r4(r.best_row_sd_across_seeds), ceiling: r3(Number(r.best_row_mean) + 2 * (Number(r.best_row_sd_across_seeds) || 0)),
      rowMean: r4(r.row_mean), random: r4(r.random_baseline), selectionGain: r4(r.selection_gain), rows: r.rows_compared,
      seeds: Array.isArray(r.seeds) ? r.seeds.length : null, history: r.days, metric: r.metric || 'hits per draw',
      winners: Array.isArray(r.winner_per_seed) ? r.winner_per_seed : [], at: isoUtc(r.generated_at),
      perRow: Object.fromEntries(Object.entries(r.per_row_mean || {}).map(([k, v]) => [k, r4(v)])),
    };
  });
  return modes;
}
function q2Sees(x) {
  if (!x || typeof x !== 'object') return null;
  const kind = (k) => (k && typeof k === 'object' ? { smallest: num(k.smallest), unit: String(k.unit || '') } : null);
  return { share: num(x.share), measured: x.measured ? String(x.measured) : null, frequency: kind(x.frequency), serial: kind(x.serial) };
}
function q2Full(rec) {
  let q2 = null;
  if (rec) {
    const v = rec.verdict || {};
    const shape = rec.shape || {};
    const d = controls.describeDiscrimination(rec);
    // seedsScored: per comparison the seeds whose suite scored at all (version 2; under 2 in one of them is "failed")
    const scored = v.seeds_scored && typeof v.seeds_scored === 'object' ? v.seeds_scored : null;
    q2 = { ...q2Of(rec), label: d.label, metric: v.metric || null,
      windowsTrain: num(shape.windows_train), features: num(shape.features),
      realMean: r4(v.real_max_of_suite_mean), realSd: r4(v.real_max_of_suite_sd), nullMean: r4(v.null_max_of_suite_mean), nullSd: r4(v.null_max_of_suite_sd),
      shuffledMean: r4(v.shuffled_max_of_suite_mean), shuffledSd: r4(v.shuffled_max_of_suite_sd), thresholdExact: r4(d.threshold), shuffledK: r2(d.shuffledK),
      seedsScored: scored ? { real: num(scored.real), null: num(scored.null), shuffled: num(scored.shuffled) } : null,
      perSeed: { real: list(v.per_seed_real).map(r4), null: list(v.per_seed_null).map(r4), shuffled: list(v.per_seed_shuffled).map(r4) },
      aboveBand: Boolean(v.above_null_band), survivesShuffled: Boolean(v.survives_marginals_control), scale: d.scale,
      // rule 4 (2026-12-23 on the page): the held-out windows that share no draw, and what a "within" rules out - the
      // smallest planted bias of each kind this experiment saw in `share` of the planted histories (null: not measured
      // for this game, or a record from before)
      independentWindows: num(v.independent_windows_test), sees: q2Sees(v.smallest_detected),
      // rule 7 (2026-12-30): the null and shuffled figures are over histories, not seeds - the histories counted on each
      // side, how many read at least as high as the real mean, and each history's mean over the seeds (perSeed.null
      // and perSeed.shuffled are empty there); seedsScored.null and .shuffled: the fewest seeds scored in one history
      ...(d.grid ? { historiesScored: d.grid.histories, historiesAbove: d.grid.above,
        perHistory: { null: d.grid.perHistory.null.map(r4), shuffled: d.grid.perHistory.shuffled.map(r4) } } : {}),
      // rule 8 (2026-12-31): the real history's rank among the fair ones as a share, (1 + fairAbove) / (histories + 1),
      // and rule 7's bound over the same means - context, never deciding
      ...(d.rank ? { rankP: r4(d.rank.p), thresholdNormal: r4(d.rank.normal) } : {}) };
  }
  return q2;
}
function fcFull(record) {
  let fc = null;
  if (record) {
    const d = controls.describeFeatureControl(record);
    // the verdict rule is the record's, the same for every variant: sent once, and on a variant only where it differs
    const rule = (d.variants.find((x) => x.rule) || {}).rule || null;
    fc = { ...fcOf(record), rule, variants: d.variants.map((x) => {
      const out = { key: VARIANT_CODE[x.key] || x.key, label: x.label, verdict: x.verdict, error: x.error, columns: x.realColumns,
        noiseShare: r4(x.noiseShare), chanceShare: x.realColumns && d.noiseColumns !== null ? r3(d.noiseColumns / (x.realColumns + d.noiseColumns)) : null,
        ratio: r3(x.noiseRatio), t: r2(x.noiseT), band: r4(x.band), above: x.above,
        aucWithout: r4(x.heldoutWithout), aucWith: r4(x.heldoutWith), cost: r4(x.cost), seconds: r2(x.seconds) };
      if (x.rule && x.rule !== rule) out.rule = x.rule;
      return out;
    }) };
  }
  return fc;
}
function rowsFull(record) {
  if (!record) return null;
  const d = markets.describeRows(record);
  const interval = (x) => (x ? { mean: r4(x.mean), lo: r4(x.lo), hi: r4(x.hi), verdict: x.verdict } : null);
  // the rows that failed (C16 of the workbench parity): a count is days the row raised on, a text why it scored no day
  const failed = Object.keys(d.errors).sort().map((row) => (typeof d.errors[row] === 'string' ? { row, reason: d.errors[row] } : { row, days: num(d.errors[row]) }));
  // smoothing: the add-one the baselines' frequencies were counted with (null on a report from before 26 Oct 2026)
  return { ...rowsOf(record), failed, uniform: r4(d.uniform), floor: d.floor, smoothing: d.frequencySmoothing,
    table: d.rows.map((r) => ({ row: r.name, kind: r.kind, reference: r.isReference, frequency: r.isFrequency, days: r.days, logScore: r4(r.logScore), se: r4(r.se),
      vsReference: interval(r.vsReference), vsUniform: interval(r.vsUniform), vsFrequency: interval(r.vsFrequency),
      exact: r3(r.exact), adjacent: r3(r.adjacent), direction: r3(r.direction) })) };
}

// --- GET /api/admin/models -----------------------------------------------------------
// The Best model per game card: the best row, its value with unit, its scored draws, the best since the freeze, its
// Q0 row test (on its live draws, its own figures beside its p), and the five rows the users see (for a market game also
// the row its users' page follows), with the learning check of the deep-learning rows among them.
function sinceBestOf(report, info) {
  const declared = report && report.since ? report.since : null;
  const since = info && info.since ? info.since : null;
  if (since) {
    const best = list(since.models).find((m) => m && m.name === since.bestModel) || null;
    return { date: since.date, label: since.label, minDraws: since.minDrawsForRanking, rows: list(since.models).length,
      best: best ? { row: best.name, value: num(best[info.metric]), draws: best.draws, tooFew: best.draws < since.minDrawsForRanking } : null };
  }
  return declared ? { date: declared.date, label: declared.label, none: true } : null;
}
// A game's Q0 row tests for the Models page (27 Oct 2026, replacing the band, which greyed a row "within" it): the
// game's summary (or why there is none) and each row's line - its mean, live draws and null with its p and corrected
// p, and a followed row's fresh record. Nothing is greyed: greying every row that does not hold would grey nearly every
// row every week (the decision); the payout games' tests are on hits, information only (inTile false).
function chanceForModels(game, info) {
  const chance = controls.describeChance(info);
  const line = q0Lines(game, info, chance);
  return { chance: { test: chance ? chance.test : null, error: chance ? chance.error : null, inTile: info.metric === 'avg_hits' }, line };
}
// A deep-learning row's newest learning check (src/LearningCheck.py, 25 Oct 2026), as Helpers.py writes it on the
// row's modelPerformance.json entry (learning_check, null for every other row and before that day): 'counts-only'
// is the "no better than the frequencies" label - its validation loss did not get below the training-split
// frequencies' loss by more than any output that ignores its input gets on those windows. Passed with its losses,
// the input-blind fact and the date of the day file that carries it (the newest draw its data runs to; the run came
// after it), so the page can say why; a label only, nothing here ranks, hides or reweights on it (decided
// 25 Oct 2026).
// basis (20 Dec 2026): 'validation' for the check above, 'training' for a row with validation share 0 read on all its
// training windows (src/LearningCheck.check_training) - 'counts-only' (its loss there not below the training
// frequencies') or 'unchecked', never 'learns', with its numbers under training (trainingCheckOf); null training for
// every other check.
function learningOf(m) {
  const c = m && m.learning_check;
  if (!c || typeof c !== 'object') return null;
  const basis = c.basis === 'training' ? 'training' : 'validation';
  const training = basis === 'training' ? trainingCheckOf(c.training) : null;
  const date = typeof c.date === 'string' ? c.date : null;
  // 'unchecked' (15 Dec 2026, src/ValidationSplit.py): the row holds no draw back (validation share 0), so it has no
  // validation loss to check - said as such, so that the row's older verdict does not stay on the page; since
  // 20 Dec 2026 with what its training draws show, when that check could be made
  if (c.verdict === 'unchecked') {
    // too few validation windows (21 Dec 2026, src/LearningCheck.check_predictions: under 20): no verdict and never
    // input-blind, its losses and its window count passed on so the page can say why
    if (basis === 'validation' && num(c.windows) > 0) {
      return { verdict: 'unchecked', valLoss: r4(c.valLoss), baselineLoss: r4(c.baselineLoss), margin: r4(c.margin), sameTicket: r3(c.sameTicket),
        inputBlind: false, windows: num(c.windows), date, basis, training: null, ...movesOf(c) };
    }
    return { verdict: 'unchecked', valLoss: null, baselineLoss: null, margin: null, sameTicket: null, inputBlind: false, windows: 0, date, basis, training };
  }
  if (c.verdict !== 'learns' && c.verdict !== 'counts-only') return null;
  // in-sample evidence never shows learning: a 'learns' on the training draws is no check LearningCheck.py writes
  if (basis === 'training' && (c.verdict === 'learns' || !training)) return null;
  return { verdict: c.verdict, valLoss: r4(c.valLoss), baselineLoss: r4(c.baselineLoss), margin: r4(c.margin), sameTicket: r3(c.sameTicket),
    inputBlind: basis === 'validation' && c.inputBlind === true, windows: num(c.windows), date, basis, training, ...movesOf(c) };
}
// Two facts beside the verdict (src/LearningCheck.py, 25 Dec 2026), only when the check carries them: spread, how far a
// probability moves between two validation windows, and bestCase, the smallest pattern a perfect reader could show there.
// A third on the set games (2026-12-28): inputReading, whether the numbers the row leans towards are the ones drawn - z
// over `draws` windows, reads (z above 3), and the shares of the drawn numbers in its own and in the most frequent top.
// A fourth on the games with special numbers (2026-12-29), Joker+ included: specialReading, the same of those alone.
function movesOf(c) {
  const out = {};
  const pick = (v, keys) => (v && typeof v === 'object' && keys.every((k) => typeof v[k] === 'number' && Number.isFinite(v[k])) ? Object.fromEntries(keys.map((k) => [k, v[k]])) : null);
  const spread = pick(c.spread, ['max', 'mean']);
  const bestCase = pick(c.bestCase, ['rho', 'chance', 'fair']);
  if (spread) out.spread = spread;
  if (bestCase) out.bestCase = bestCase;
  ['inputReading', 'specialReading'].forEach((key) => {
    const reading = pick(c[key], ['z', 'rowHit', 'countsHit', 'draws']);
    if (reading && typeof c[key].reads === 'boolean') out[key] = { ...reading, reads: c[key].reads };
  });
  return out;
}
// A deep-learning row's newest training record (src/WeightsStamp.py, 2026-12-22), as Helpers.py writes it on the row's
// modelPerformance.json entry (training_record, null for every other row and before that day): how much the weights
// behind the row's newest ticket were trained - the epochs of that run, the epochs since their last fresh start and
// that start's draw date (null: from before the record, then countedFrom says since which draw the epochs are counted),
// the newest draw they were fitted on - and whether the ticket came from the row's stored weights (liveWeights) or,
// on a day made again, from fresh ones in a temporary folder. date: the day file that carries it. A record only:
// nothing here ranks, hides or reweights on it.
function trainedOf(m) {
  const t = m && m.training_record;
  if (!t || typeof t !== 'object') return null;
  const day = (v) => (typeof v === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(v) ? v : null);
  const count = (v) => (Number.isInteger(v) && v >= 0 ? v : null);
  if (count(t.cumulativeEpochs) === null) return null;
  return {
    epochs: count(t.epochs), cumulativeEpochs: count(t.cumulativeEpochs), runs: count(t.runs), freshStart: day(t.freshStart), countedFrom: day(t.countedFrom),
    fittedThrough: day(t.fittedThrough), warmStart: t.warmStart === true, liveWeights: t.liveWeights !== false, restored: t.restored === true,
    validationShare: typeof t.validationShare === 'number' && Number.isFinite(t.validationShare) ? t.validationShare : null, date: day(t.date),
    // this run also tried a fresh start and kept the better of the two (2026-12-28, src/WeightsStamp.py)
    ...(t.challenge && (t.challenge.kept === 'fresh' || t.challenge.kept === 'stored') ? { challenge: t.challenge.kept } : {}),
  };
}
// The numbers of a check on the training draws (src/LearningCheck.check_training, 20 Dec 2026), passed small: a few
// numbers, the two facts beside the verdict (inputBlind: one ticket whatever its input; near: within two standard
// errors of the frequencies) and per-position lists, at most 32 positions (keno has 20); servedTicket and servedGap
// stay null when the served output was not known.
const TRAINING_POSITIONS = 32;
function trainingCheckOf(t) {
  if (!t || typeof t !== 'object') return null;
  const list = (a, f) => (Array.isArray(a) ? a.slice(0, TRAINING_POSITIONS).map((v) => f(v)) : []);
  const served = Array.isArray(t.servedTicket);
  return {
    windows: num(t.windows), draws: num(t.draws), loss: r4(t.loss), baselineLoss: r4(t.baselineLoss), margin: r4(t.margin),
    sameTicket: r3(t.sameTicket), inputBlind: t.inputBlind === true, near: t.near === true,
    countsTicket: list(t.countsTicket, num), servedTicket: served ? list(t.servedTicket, num) : null,
    servedIsCounts: served && typeof t.servedIsCounts === 'boolean' ? t.servedIsCounts : null,
    servedGap: served && Array.isArray(t.servedGap) ? list(t.servedGap, num) : null,
    countsAgree: list(t.countsAgree, r3), topGap: list(t.topGap, num),
    meanKl: round(5)(t.meanKl), maxDiff: r4(t.maxDiff), maxSe: r2(t.maxSe),
  };
}
// users: {today: {game: the names in its newest day file} (ranking.namesToday), so the top five are the users' five;
// follows: {market game: the row its users' page follows} (followsOf)}. inputs (the control records) is read by nothing
// since 27 Oct 2026 - the band left this page - and kept so the callers' shape holds.
function modelsSummary(report, inputs = {}, { today = {}, follows = {} } = {}, now = new Date()) {
  const games = GAMES.filter((g) => gameInfo(report, g)).map((game) => {
    const info = gameInfo(report, game);
    const best = info.models[0];
    const basis = rankingBasis(info);
    const minDraws = basis.minDraws;
    const { chance, line } = chanceForModels(game, info);
    const live = liveOf(game, info);
    const recovered = recoveredOf(info);
    const top = topOf(report, game, today[game]);
    const bb = basis.of(best);
    // the learning check of each row the card names (the best row and the top five), by name; rows without one are left out
    const learning = {};
    info.models.filter((m) => m === best || top.includes(m.name)).forEach((m) => { const l = learningOf(m); if (l) learning[m.name] = l; });
    return {
      game, group: groupOf(game), unit: UNIT[game], metric: info.metric, measure: measureOf(game, info.metric), minDraws, rankedOn: basis.rankedOn,
      rows: info.models.length, rankedRows: info.models.filter((m) => basis.draws(m) >= minDraws).length,
      // value and its figures: the ranking's (the live record's when rankedOn is 'live'); allValue / allDraws: every
      // stored draw's, beside it (null when the ranking already reads every draw)
      best: { row: best.name, value: num(bb[info.metric]), draws: best.draws, young: basis.draws(best) < minDraws,
        allValue: basis.live ? num(best[info.metric]) : null, liveDraws: basis.live ? basis.draws(best) : null,
        // a payout game's raw profit per bet next to its bound: keno's bound is against a fair ticket, not money won
        profitPerBet: isMoney(info.metric) ? num(bb.profit_per_bet) : null, bets: isMoney(info.metric) ? num(bb.bets) : null,
        avgHits: num(bb.avg_hits), live: live(best.name), recovered: recovered(best.name),
        // its row test, on its live draws: its own mean, draws and null with its p (null when it was not tested)
        chance: line(best.name) },
      chance,
      since: sinceBestOf(report, info),
      top,
      learning,
      // a market game's users' page follows its best book, not the top five
      follows: isMarketGame(game) ? follows[game] || null : undefined,
      // the old History page's Best combination per game row: the best set with its p value, the best single row on
      // its draws (the set's top ten stays in the game's drawer)
      combination: comboBrief(info),
    };
  });
  return { builtAt: isoUtc(now.toISOString()), generatedAt: isoUtc(report && report.generatedAt),
    window: 'every scored draw; a game ranked on the live record (rankedOn \'live\') reads the draws whose ticket was saved before the sales close',
    since: report && report.since ? report.since : null, topN: rankings.TOP_MODELS_SHOWN,
    groups: GROUPS.map((grp) => ({ name: grp.name, games: grp.games.filter((g) => games.some((x) => x.game === g)) })), games };
}

// --- GET /api/admin/models/:game ------------------------------------------------------
// A lottery game's liveness as the report judged it (Helpers.py games[g].liveness, src/Liveness.py): how ('stamp+git',
// 'stamp only' or 'unchecked'), why not with git, the scored draws, those live as stored in full, the rows live as
// stored, recovered (rewritten after the draw, scored as they stood at the close) and not live, the newest draw with a
// row not live, and the rewrite audit (the hits of the tickets at the close against the stored ones). null without.
function livenessOf(info) {
  const l = info && info.liveness;
  if (!l || typeof l !== 'object') return null;
  const audit = l.rewriteAudit && typeof l.rewriteAudit === 'object' ? l.rewriteAudit : {};
  return { checked: typeof l.checked === 'string' ? l.checked : null, error: l.error ? noPaths(l.error) : null, draws: num(l.draws), allLive: num(l.allLive),
    allCounted: num(l.allCounted), rowsLive: num(l.rowsLive), rowsRecovered: num(l.rowsRecovered), rowsNotLive: num(l.rowsNotLive),
    newestNotLive: typeof l.newestNotLive === 'string' ? l.newestNotLive : null,
    rewriteAudit: { rows: num(audit.rows), hitsAtClose: num(audit.hitsAtClose), hitsStored: num(audit.hitsStored) },
    unscheduled: list(l.unscheduled).filter((d) => typeof d === 'string') };
}
function multiPickOf(info, keep) {
  const cfg = info.multi_pick;
  if (!cfg) return null;
  const all = info.models.filter((m) => m.multi_pick && m.multi_pick.draws > 0);
  if (!all.length) return null;
  const six = (cfg.chance || {})[String(cfg.draw)] || {};
  const nine = (cfg.chance || {})[String(cfg.draw + cfg.extra)] || {};
  const rows = all.filter((m) => keep(m.name));
  return {
    draw: cfg.draw, extra: cfg.extra, minHits: cfg.min_hits, perExtraChance: r4(cfg.per_extra_chance),
    chance: { [cfg.draw]: num(six.win), [cfg.draw + cfg.extra]: num(nine.win) }, grids: nine.grids, price: nine.price,
    rowsWithExtras: all.length, draws: range(rows.map((m) => m.multi_pick.draws)),
    rows: rows.map((m) => {
      const mp = m.multi_pick;
      return { row: m.name, draws: mp.draws, avgHits6: num(mp.base_avg_hits), avgHits9: num(mp.avg_hits), win6: num(mp.base_win_rate), win9: num(mp.win_rate),
        extraHits: (mp.extra_hit_rates || []).map(num) };
    }),
  };
}
// The smallest edge a combination control finds about 80% of the time (22 Dec 2026), from what the report stores of
// its replicates: their mean and 95th percentile. The control calls a set at the 5% level, so the set's value has to
// pass the 95th percentile; with the replicates' spread taken as normal - sd = (p95 - mean) / 1.645 - and the same
// spread around a real edge, a value clears it 4 times in 5 when its mean lies 0.842 sd above it. So the edge over
// the control's mean is (p95 - mean) x (1 + 0.842 / 1.645) = 1.512 x (p95 - mean), in the value's unit. Approximate:
// 100 replicates fix a 95th percentile loosely, and a profit's spread is skewed by its prizes. null without both figures.
const COMBO_POWER_FACTOR = 1 + 0.8416 / 1.6449;
function comboMinEdge(mean, p95) {
  if (mean === null || p95 === null || !(p95 > mean)) return null;
  return Math.round(COMBO_POWER_FACTOR * (p95 - mean) * 1000) / 1000;
}
function combinationOf(info) {
  const combo = info.combinations;
  if (!combo) return null;
  const isProfit = combo.metric === 'profit_per_draw';
  const head = { metric: combo.metric, measure: isProfit ? { unit: 'EUR per draw', text: 'net profit per draw of playing every member', capped: false }
    : { unit: 'hits per draw', text: 'best line held per draw (average of the best member\'s hits)' },
    candidateRows: Array.isArray(combo.candidateRows) ? combo.candidateRows.length : 0, evaluated: num(combo.evaluated) };
  if (!combo.best) return { ...head, best: null, note: combo.note || 'no combination could be scored' };
  const line = (r) => ({ members: r.members, how: r.how, size: r.size, value: num(r.value), draws: r.draws,
    profitPerBet: isProfit ? num(r.profit_per_bet) : null, winDayRate: isProfit ? num(r.win_day_rate) : null,
    avgHits: num(r.avg_hits), bestDay: num(r.best_hits) });
  const c = combo.control || null;
  return {
    ...head,
    best: line(combo.best),
    bestSingle: combo.bestSingle ? { row: combo.bestSingle.name, value: num(combo.bestSingle.value), draws: combo.bestSingle.draws } : null,
    // "beats the best single row" only means something where the metric adds up (profit)
    beatsBestSingle: isProfit ? Boolean(combo.beatsBestSingle) : null,
    // the control travels with the value it qualifies. null (21 Dec 2026): 'fair' = fresh fair draws (lottery), 'shuffled' =
    // the days' own outcomes reordered (markets: no fair draw there); a report without one is older and its lottery
    // control shuffled the real draws, which sees timing only - 'timing', and no luck verdict on it
    control: !c ? null : (c.p_value !== undefined
      ? (() => {
        const kind = c.null === 'fair' || c.null === 'shuffled' ? c.null : 'timing';
        // A p above 0.05 is no finding of "no edge" (22 Dec 2026): on 20 to 100 draws the control misses most real
        // edges, so the pages read "not distinguishable from a fair draw on N draws" and do not grey the row (a
        // random verdict needs as much proof as a signal). draws: the N. minEdge: the smallest edge over the
        // control's own mean it would find about 80% of the time at this record length, from its replicates' spread
        // (comboMinEdge) - null where the stored control lacks the mean or the 95th percentile, or sees timing only.
        return { null: kind, replicates: c.replicates ?? c.shuffles ?? null, bestMean: num(c.best_mean), bestP95: num(c.best_p95), pValue: num(c.p_value),
          consistentWithLuck: kind !== 'timing' && num(c.p_value) > 0.05,
          draws: num(combo.best.draws), minEdge: kind === 'timing' ? null : comboMinEdge(num(c.best_mean), num(c.best_p95)) };
      })()
      : { error: c.error || 'not available' }),
    ranking: (combo.ranking || []).map(line),
  };
}
// A game's best combination without its top-ten ranking: the overview's row
function comboBrief(info) {
  const c = combinationOf(info);
  if (!c) return null;
  const { ranking, ...brief } = c;
  return brief;
}
// input (one game's control records) is read by nothing since 27 Oct 2026, as in modelsSummary
// The rows that run on a manual setting now (config/paramOverrides.json, params.js; 8 Nov 2026): {row: [keys]}.
// A variant row ("<row> · Sampled") runs on its parent's settings, so it is looked up by the parent's name.
function manualRowsOf(root, game) {
  const out = {};
  try {
    const { overrides } = require('./params').gameOverrides(root, game);
    Object.keys(overrides).forEach((key) => {
      const rec = overrides[key];
      if (!rec || typeof rec !== 'object' || !Object.prototype.hasOwnProperty.call(rec, 'value')) return;
      list(rec.rows).forEach((row) => { (out[row] = out[row] || []).push(key); });
    });
  } catch (e) { /* an unreadable overrides file: no labels, the page still answers */ }
  return out;
}
const manualFor = (manual, name) => (manual && (manual[name] || manual[String(name).split(' · ')[0]])) || null;

function modelsGame(report, game, scope = 'all', input = {}, { today = null, follows = null, manual = null } = {}, now = new Date()) {
  const info = gameInfo(report, game);
  if (!info) return null;
  const top = topOf(report, game, today);
  const keep = (name) => scope !== 'top' || top.includes(name);
  const basis = rankingBasis(info);
  const minDraws = basis.minDraws;
  const { chance, line } = chanceForModels(game, info);
  const live = liveOf(game, info);
  const recovered = recoveredOf(info);
  const since = info.since || null;
  const sinceByName = {};
  list(since && since.models).forEach((m) => { if (m) sinceByName[m.name] = m; });
  const rows = info.models.map((m, i) => {
    const sm = sinceByName[m.name];
    const r = basis.of(m);
    const out = {
      rank: i + 1, row: m.name, top: top.includes(m.name), value: num(r[info.metric]),
      // every stored draw's value beside the live one the ranking reads (null when it reads every draw)
      allValue: basis.live ? num(m[info.metric]) : null, liveDraws: basis.live ? basis.draws(m) : null,
      profitPerBet: info.metric === 'profit_bound' ? num(r.profit_per_bet) : null, bets: info.metric === 'profit_bound' ? num(r.bets) : null,
      avgHits: num(r.avg_hits), bestDay: num(r.best_hits), draws: m.draws, live: live(m.name), recovered: recovered(m.name), young: basis.draws(m) < minDraws,
      chance: line(m.name),
      since: since ? (sm ? { value: num(sm[info.metric]), draws: sm.draws, young: sm.draws < since.minDrawsForRanking } : null) : undefined,
      learning: learningOf(m),
      trained: trainedOf(m),
    };
    // pick3 (22 Dec 2026): avgHits and bestDay are digits in place; the distinct digits shared per draw - what avgHits
    // was until then - beside them. Only on a report that wrote the column: an older pick3 report's avgHits is still
    // the shared count, and the page labels it as before.
    if (num(r.avg_digits_shared) !== null) out.digitsShared = num(r.avg_digits_shared);
    const keys = manualFor(manual, m.name);
    if (keys) out.manual = keys.slice().sort();
    if (game === 'keno') {
      out.bySize = m.profit_by_size ? Object.keys(m.profit_by_size).map((k) => ({ size: Number(k), profitPerBet: num(m.profit_by_size[k].profit_per_bet), bets: num(m.profit_by_size[k].bets) })) : null;
    }
    if (out.since === undefined) delete out.since;
    return out;
  }).filter((r) => keep(r.row));
  return {
    game, group: groupOf(game), unit: UNIT[game], builtAt: isoUtc(now.toISOString()), generatedAt: isoUtc(report.generatedAt),
    window: basis.live ? 'the live record: draws whose ticket was saved before the sales close' : 'every scored draw', rankedOn: basis.rankedOn,
    metric: info.metric, measure: measureOf(game, info.metric), minDraws, allMinDraws: num(info.minDrawsForRanking) || 0, scope, shown: rows.length, of: info.models.length, top,
    // how the game's tickets were judged (src/Liveness.py; lottery only, null before 27 Oct 2026)
    liveness: livenessOf(info),
    follows: isMarketGame(game) ? follows || null : undefined,
    chance,
    since: since ? { date: since.date, label: since.label, minDraws: since.minDrawsForRanking, bestModel: since.bestModel,
      live: isMarketGame(game) ? 'only days whose ticket was out before the close'
        : (info.liveness && info.liveness.checked && info.liveness.checked !== 'unchecked' ? 'only tickets saved before the sales close (a rewritten one as it stood then)' : null) }
      : sinceBestOf(report, info),
    rows,
    multiPick: multiPickOf(info, keep),
    // a set result over every established row: the scope does not filter it
    combination: combinationOf(info),
  };
}

// --- GET /api/admin/phase-shift ------------------------------------------------------
// One row of the old card: this run's peak, how often the most frequent peak won across the kept runs, and the
// peak trail run-length encoded (a stable peak reads +30 x5, a drift +26 -> +28 -> +30), the newest TRAIL_SHOWN steps.
// The z is the z of the HIGHEST of the scored lags, so a flat profile gives about 2 on 30 lags and never "about 1"
// (2026-12-22): the peak carries how many lags were scored (lags), the median z of a flat profile of as many (zFlat)
// and the share of flat profiles with a lower z (zQuantile), as the report wrote them (src/WatchNulls.flat_peak) -
// null on a report or a run from before that day.
function lagRow(name, row) {
  const peak = row.peak || {};
  const runs = num(row.runs) || 0;
  const share = runs ? (num(row.consensus_runs) || 0) / runs : 0;
  // a step is [lag, runs, first run, last run, avg hits, z, z quantile] - the last three of its newest run
  // (LAG_META.trailFields); a run recorded before 2026-12-22 has no quantile and its step ends at the z
  const segments = [];
  (row.history || []).forEach((r) => {
    let last = segments[segments.length - 1];
    if (last && last[0] === r.lag) { last[1] += 1; last[3] = r.run; last[4] = num(r.avg_hits); last[5] = num(r.z); last.length = 6; } else { last = [r.lag, 1, r.run, r.run, num(r.avg_hits), num(r.z)]; segments.push(last); }
    if (num(r.z_quantile) !== null) last[6] = r2(r.z_quantile);   // two decimals: a step is one of up to 8 per row on a page of 87 rows
  });
  // Helpers.py records a run only when the peak's n changed: a scan that added no draw is not a run. Its peak is then
  // the newest recorded run's, dated by that run; the report date is only when it was scanned.
  const newest = (row.history || [])[(row.history || []).length - 1] || null;
  const unchanged = Boolean(newest && newest.run !== peak.run && num(newest.n) === num(peak.n));
  return {
    row: name,
    peak: { lag: peak.lag, avgHits: num(peak.avg_hits), z: num(peak.z), n: num(peak.n), profileMean: num(peak.profile_mean),
      lags: num(peak.lags), zFlat: num(peak.z_flat), zQuantile: num(peak.z_quantile),
      run: (unchanged ? newest.run : peak.run) || null, scanned: peak.run || null, unchanged },
    runs, mostFrequent: { lag: num(row.consensus_lag), runs: num(row.consensus_runs) || 0, share: r3(share) },
    // several runs agreeing on one lag; no control measures what this share reaches by chance
    tracked: runs >= 3 && share >= 0.5,
    trail: segments.slice(-TRAIL_SHOWN), earlierSteps: Math.max(0, segments.length - TRAIL_SHOWN),
  };
}
const byRanking = (report, game) => {
  const order = (rankings.rankingOf(report, game) || { names: [] }).names;
  return (a, b) => {
    const ia = order.indexOf(a); const ib = order.indexOf(b);
    if (ia !== ib) return (ia < 0 ? Infinity : ia) - (ib < 0 ? Infinity : ib);
    return a.localeCompare(b);
  };
};
const LAG_META = { lags: `+1 .. +${LAG_MAX} (+1 is the draw the prediction was made for)`, runsKept: LAG_RUNS_KEPT, trailShown: TRAIL_SHOWN,
  trailFields: ['lag', 'runs', 'from', 'to', 'avgHits', 'z', 'zQuantile'],
  tracked: 'at least 3 runs, and the most frequent peak in at least half of them',
  // 2026-12-22: the z of the highest of n lags is about 2 on a flat profile of 30, not "near 1" as the old card read it
  z: "how far the run's peak sticks out of the row's own lag profile: the z of the highest of its scored lags, so a flat profile gives about 2 on 30 lags (1.8 on 15), whatever lag wins - a z near that is number frequency rather than timing",
  // what the z is held against: flat profiles of as many independent lags, simulated once per lag count
  flat: "among flat: the share of flat profiles of as many lags with a lower z; a row's lags share its tickets, so a high share is worth a look and no proof - the peak recurring across runs stays the evidence",
  flatAbove: FLAT_ABOVE,
  control: 'none for the tracked share: no control measures what that share reaches by chance' };
function phaseShiftSummary(report, today = {}, now = new Date()) {
  const games = GAMES.filter((g) => gameInfo(report, g) && gameInfo(report, g).lagAnalysis && Object.keys(gameInfo(report, g).lagAnalysis).length).map((game) => {
    const la = gameInfo(report, game).lagAnalysis;
    const top = topOf(report, game, today[game]);
    const rows = Object.keys(la).map((name) => lagRow(name, la[name]));
    const tracked = rows.filter((r) => r.tracked);
    // the lags most rows' most frequent peak agrees on, over every row (the table's Most frequent column), with how
    // many of those rows are tracked; most rows first
    const byLag = {};
    rows.forEach((r) => {
      const k = r.mostFrequent.lag;
      if (k === null) return;
      byLag[k] = byLag[k] || { lag: k, rows: 0, tracked: 0 };
      byLag[k].rows += 1;
      if (r.tracked) byLag[k].tracked += 1;
    });
    // how many rows' z lies above FLAT_ABOVE of the flat profiles, and how many chance alone puts there (the rows
    // share their draws, so "about"); null on a report from before 2026-12-22
    const read = rows.filter((r) => r.peak.zQuantile !== null);
    const flat = read.length ? { rows: read.length, above: read.filter((r) => r.peak.zQuantile > FLAT_ABOVE).length,
      expected: Math.round(read.length * (1 - FLAT_ABOVE) * 10) / 10, medianZ: r2(median(read.map((r) => r.peak.z))), medianFlat: r2(median(read.map((r) => r.peak.zFlat))) } : null;
    return { game, group: groupOf(game), unit: UNIT[game], rows: rows.length, tracked: tracked.length, flat,
      topTracked: rows.filter((r) => top.includes(r.row) && r.tracked).length, newestRun: latest(rows.map((r) => r.peak.run)),
      scanned: latest(rows.map((r) => r.peak.scanned)), runs: range(rows.map((r) => r.runs)),
      commonLags: Object.values(byLag).sort((a, b) => b.rows - a.rows || b.tracked - a.tracked || a.lag - b.lag).slice(0, 3) };
  });
  return { builtAt: isoUtc(now.toISOString()), generatedAt: isoUtc(report && report.generatedAt), meta: LAG_META, games };
}
function phaseShiftGame(report, game, scope = 'all', today = null, now = new Date()) {
  const info = gameInfo(report, game);
  if (!info || !info.lagAnalysis) return null;
  const top = topOf(report, game, today);
  const names = Object.keys(info.lagAnalysis).sort(byRanking(report, game));
  const rows = names.filter((n) => scope !== 'top' || top.includes(n)).map((n) => ({ ...lagRow(n, info.lagAnalysis[n]), top: top.includes(n) }));
  // the top rows without a lag record, named so a short Top 5 table says why
  return { game, group: groupOf(game), unit: UNIT[game], builtAt: isoUtc(now.toISOString()), generatedAt: isoUtc(report.generatedAt), meta: LAG_META,
    scope, shown: rows.length, of: names.length, top, topMissing: top.filter((n) => !names.includes(n)), rows };
}

// --- GET /api/admin/randomness ------------------------------------------------------
// Per game what can ring on the newest draws - the report's fair-count tests and the autoencoder's watch - and the
// weekly Q2 verdict next to them (the controlled test of the same question). The status says which one rings, never
// just "watch"; a game where nothing can ring reads 'untested', never a "normal" that cannot change (2026-12-22).

// One fair-count test of the report (src/WatchNulls.fair_test / drift_test) as the pages read it; null when the
// report has none: a market game, a report from before 2026-12-22, or too few draws before the window. p: the chance
// of counts this uneven on fair draws; sees: the smallest bias of one number the test finds in half of its looks, in
// times its fair chance (the window against its own past has none). full: the drawer's extra - the statistic, each
// digit position's own p, the number furthest from its expected count.
function watchTest(t, full) {
  if (!t || typeof t !== 'object' || num(t.p) === null) return null;
  const out = { p: num(t.p), draws: num(t.draws), sees: num(t.sees) };
  if (num(t.base_draws) !== null) out.baseDraws = num(t.base_draws);
  if (t.from) { out.from = String(t.from); out.source = t.source === 'stored' ? 'stored' : 'training'; }
  if (num(t.position) !== null) out.position = num(t.position);
  if (!full) return out;
  out.stat = num(t.stat); out.df = num(t.df);
  if (Array.isArray(t.positions)) out.positions = t.positions.map(num);
  if (num(t.skipped)) out.skipped = num(t.skipped);
  const m = t.most && typeof t.most === 'object' ? t.most : null;
  if (m) out.most = { position: num(m.position), number: num(m.number), count: num(m.count), expected: num(m.expected), z: r2(m.z) };
  return out;
}
// The autoencoder's watch as the report carries it (src/WatchNulls.anomaly_record). Rule 2 (2026-12-22): the newest
// draw alone is judged - its NLL the lowest ('low') or the highest ('high') of the pool of scored draws - so it
// rings on falseAlarm of fair draws; alert is that crossing, on its own draw only, and the record counts every
// crossing once with its date (looks, crossingsTotal, expected by chance, since; reset: the day a re-cut history
// restarted the count). A record without a rule is the old one - "lowest z of the last 30 draws under -3", held for
// 30 draws and never calibrated: its figures are passed as that rule read them (oldAlert) and alert stays false, so
// an old record rings nothing.
function anomalyOf(aw, full) {
  if (!aw || typeof aw !== 'object') return null;
  const rule = num(aw.rule) || 1;
  const out = { rule, date: aw.date || null, latestZ: r3(aw.latest_z), minZ: num(aw.min_z_recent) };
  if (rule < 2) return { ...out, alert: false, oldAlert: Boolean(aw.alert), window: AE_OLD_WINDOW, judged: false };
  const side = (v) => (v === 'low' || v === 'high' ? v : null);
  Object.assign(out, { alert: Boolean(aw.alert) && side(aw.crossing) !== null, judged: aw.judged === true, pool: num(aw.pool), poolMin: num(aw.pool_min),
    rank: num(aw.rank), falseAlarm: num(aw.false_alarm), crossing: side(aw.crossing), looks: num(aw.looks) || 0, crossingsTotal: num(aw.crossings_total) || 0,
    expected: num(aw.expected), since: aw.since || null, reset: aw.reset || null });
  if (full) out.crossings = (Array.isArray(aw.crossings) ? aw.crossings : []).filter((c) => c && side(c.side)).map((c) => ({ date: c.date || null, side: c.side, z: num(c.z) }));
  return out;
}
function randomnessOf(game, info, q2Record, full = false) {
  const rw = info.randomnessWatch || null;
  const ae = anomalyOf(info.anomalyWatch, full);
  const q2 = q2Of(q2Record);
  const falseAlarm = rw ? num(rw.false_alarm) : null;
  const written = rw && rw.tests && typeof rw.tests === 'object' && falseAlarm !== null ? rw.tests : null;
  const tests = written ? Object.fromEntries(Object.entries(WATCH_TESTS).map(([key, name]) => [key, watchTest(written[name], full)])) : null;
  // canRing: what is able to ring for this game today; reasons: what does
  const canRing = []; const reasons = [];
  Object.keys(WATCH_TESTS).forEach((key) => {
    if (!tests || !tests[key]) return;
    canRing.push(key);
    if (tests[key].p < falseAlarm) reasons.push(key);
  });
  if (ae && ae.judged) { canRing.push('ae'); if (ae.alert) reasons.push('ae'); }
  if (q2 && !['cannot be decided', 'too few draws', 'failed'].includes(q2.status)) { canRing.push('q2'); if (q2.status === 'above') reasons.push('q2'); }
  return {
    game, group: groupOf(game), unit: UNIT[game], status: reasons.length ? 'watch' : canRing.length ? 'quiet' : 'untested', reasons, canRing,
    window: rw ? num(rw.window) : null, drawsTotal: rw ? num(rw.draws_total) : null,
    // figures, no tripwire. klHistory: against the draws before the window (base 'training' | 'stored', baseDraws of
    // them) since 2026-12-22; an older report measured it against every stored draw, the window included (base null)
    entropy: rw ? num(rw.entropy_norm) : null, klHistory: rw ? num(rw.kl_vs_history) : null, klUniform: rw ? num(rw.kl_vs_uniform) : null,
    base: rw && (rw.base === 'training' || rw.base === 'stored') ? rw.base : null, baseDraws: rw ? num(rw.base_draws) : null,
    falseAlarm, tests,
    // why a game with figures has no test: the report's own reason (a market has no fair draw), or its age
    noTest: !rw || tests ? null : String(rw.no_test || 'report from before 22 Dec 2026: no test yet'),
    ae,
    q2: q2 ? (() => {
      const d = controls.describeDiscrimination(q2Record);
      // rule 7: nullMean and nullSd are over q2.histories fair histories, realSd over the seeds
      return { ...q2, label: d.label, realSd: r3(d.realSd), nullMean: r3(d.nullMean), nullSd: r3(d.nullSd) };
    })() : null,
    trend: rw && Array.isArray(rw.trend) ? rw.trend.map((t) => {
      const point = { end: t.end_date, entropy: num(t.entropy_norm), klHistory: num(t.kl_vs_history), klUniform: num(t.kl_vs_uniform) };
      if (t.p_fair !== undefined) point.pFair = num(t.p_fair);   // that window's own test against the fair draw
      return point;
    }) : [],
    modelRows: rw && rw.model_kl_vs_real ? Object.keys(rw.model_kl_vs_real).length : 0,
  };
}
const RANDOMNESS_META = {
  // what each test asks; each rings when its p is under the game's falseAlarm (the report's own, 0.01)
  tests: {
    window: 'the newest window\'s number counts against a fair draw: a new, sharp bias',
    history: 'every draw of today\'s rules against a fair draw: a bias that is always there',
    change: 'the newest window against the draws before it: a change, whatever the long-run frequencies are',
  },
  rate: 'each test rings on that share of fair looks; a game has three a day and consecutive windows share all but one draw, so a ring by chance stays for days',
  sees: 'the smallest bias of one number (pick3 and Joker+: one digit in one position) the test finds in half of its looks, in times its fair chance - what a silent test has not ruled out',
  window: 'the newest scored draws (window); pick3 and Joker+ per digit position, the smallest p corrected for the positions',
  figures: 'entropy and KL are figures without a tripwire (until 22 Dec 2026: entropy under 0.95, KL above 0.1 - out of reach on the set games); KL vs history is against the draws before the window',
  // what the autoencoder's watch ranks, which way is which, and its rate
  ae: 'the newest draw\'s reconstruction NLL ranked among the scored draws: it rings when it is the lowest (the draw easiest to reconstruct, a predictability spike) or the highest (a draw unlike the others) - 2 chances in the pool on draws without order, and on EuroDreams, Vikinglotto and the crypto week game 1.3 to 1.7% of draws, nearly always as the highest, because the newest draw is ranked among draws the network trained on; a ring belongs to its draw and is counted once, a re-cut history restarts the count; market days hang together, so a market rings more often than stated',
  aeOld: `the rule until 22 Dec 2026: the most negative rolling z of its reconstruction NLL over the last ${AE_OLD_WINDOW} draws, alert under ${AE_OLD_Z} - one crossing held for ${AE_OLD_WINDOW} draws, no stated rate; shown as that rule read it and counted as no ring`,
  modelKl: 'KL(predicted || real) over the window; no reference value', q2: 'the weekly controlled test (Controls page)', fewWindows: controls.FEW_WINDOWS };
const randomnessGames = (report) => GAMES.filter((g) => { const info = gameInfo(report, g); return info && (info.randomnessWatch || info.anomalyWatch); });
function randomnessSummary(report, q2Records = {}, now = new Date()) {
  return { builtAt: isoUtc(now.toISOString()), generatedAt: isoUtc(report && report.generatedAt), meta: RANDOMNESS_META,
    games: randomnessGames(report).map((g) => randomnessOf(g, gameInfo(report, g), q2Records[g] || null)) };
}
function randomnessGame(report, game, scope = 'all', q2Record = null, today = null, now = new Date()) {
  const info = gameInfo(report, game);
  if (!info || !(info.randomnessWatch || info.anomalyWatch)) return null;
  const top = topOf(report, game, today);
  const kl = (info.randomnessWatch && info.randomnessWatch.model_kl_vs_real) || {};
  const names = Object.keys(kl).sort((a, b) => kl[a] - kl[b]);
  const models = names.filter((n) => scope !== 'top' || top.includes(n)).map((n) => ({ row: n, kl: num(kl[n]), top: top.includes(n) }));
  // the top rows without a KL row over this window, named so a short Top 5 table says why
  return { ...randomnessOf(game, info, q2Record, true), builtAt: isoUtc(now.toISOString()), generatedAt: isoUtc(report.generatedAt), meta: RANDOMNESS_META,
    scope, shown: models.length, of: names.length, top, topMissing: top.filter((n) => !names.includes(n)), models };
}

// --- GET /api/admin/signals -------------------------------------------------------------
// The parts signals.js reads, per game, from the same builders as the pages that show them. A part that cannot be read
// costs its own check (named in notChecked), never the card.
// The newest day the report knows of a game: a row's newest live draw, or the draw the autoencoder last read.
const newestDay = (info) => latest([...(info ? info.models : []).map((m) => m.chance && m.chance.last), info && info.anomalyWatch && info.anomalyWatch.date]
  .filter((x) => typeof x === 'string'));
function signalsView(dirs, now = new Date()) {
  const report = readReport(dirs);
  const parts = GAMES.map((game) => {
    const errors = [];
    const input = guarded(errors, 'records', () => readControls(dirs, game)) || {};
    const info = gameInfo(report, game);
    return {
      game, group: groupOf(game), unit: UNIT[game], market: isMarketGame(game), errors: [...errors, ...(input.unreadable || [])],
      q0: guarded(errors, 'q0', () => q0Of(game, input.q0, info, input.unreadable)),
      newest: guarded(errors, 'newest', () => newestDay(info)),
      learning: guarded(errors, 'learning', () => (info ? info.models : []).map((m) => ({ row: m.name, learning: learningOf(m) })).filter((x) => x.learning)) || [],
      // without a ranking there is no count test, but a Q2 record stands on its own
      watch: guarded(errors, 'watch', () => randomnessOf(game, info || {}, input.q2, true)),
      planted: guarded(errors, 'planted', () => require('./hyperopts').plantedRows(dirs.root, game)) || {},
    };
  });
  return signals.view(parts, { reportAt: isoUtc(report && report.generatedAt), now, store: signals.load(dirs.root) });
}

// --- the week's reading: one weekend's four Sunday controls ---------------------------------------------------
// What data/readings/<sunday>.json holds (readings.js writes it when the Sunday plan's last job finishes; its CLI
// rebuilds or backfills one): per game the four controls as they read that week, each part with its own record's
// time. Built by the Controls page's own builders (q0Of, q2Of) and readers (controls.js, markets.js), so a reading
// is what the page showed that week, kept: Q0's row tests are the ranking's on disk when the reading is built
// (rankingAt, the report that ran them), never a later one. A Q0 part written from 1 Nov 2026 on carries rule 'row
// test'; one without a rule was read under the band rule (until 25 Oct 2026) and reads 'band rule' (stateOf).
const READING_VERSION = 1;
const READING_FILE = /^(\d{4}-\d{2}-\d{2})\.json$/;
const PARTS = ['q0', 'q2', 'fc', 'rows'];
const VERDICT_SHORT = { 'fits noise': 'fit', inconclusive: 'inconcl.', 'noise ignored': 'ignored', failed: 'failed' };
const shortRow = (name) => String(name).replace(/ Model$/, '');
const isoMs = (ms) => (Number.isFinite(ms) ? new Date(ms).toISOString().replace(/\.\d{3}Z$/, 'Z') : null);
// The Sunday (Brussels) a control record belongs to: the controls run from Sunday morning into Monday, a catch-up
// until Tuesday morning.
const sundayOf = (at) => { const ms = Date.parse(at); return Number.isFinite(ms) ? brussels.lastWeekday(ms, 0) : null; };
const interval = (x) => (x ? { mean: r4(x.mean), lo: r4(x.lo), hi: r4(x.hi), verdict: x.verdict } : null);
// The time a part's record is from. Q0's row tests are the report's that ran them (q0.at, rule 'row test'). A Q0 part
// read under the band rule (no rule) is from its older control record: on a Sunday NullControls rewrote a game's
// synthetic record hours before its shuffled one, and a band built from one new record and one of last week's was not
// yet that week's (a stored reading written before 21 Oct 2026 kept the newer time, so the modes are read, not q0.at).
const partAt = (part, entry) => {
  const x = entry && entry[part];
  if (!x) return null;
  if (part === 'q0' && !x.rule && x.modes && Object.keys(x.modes).length) return earliest(Object.values(x.modes).map((m) => m && m.at));
  return x.at || null;
};

function readingOf(game, input, report) {
  const errors = [];
  const info = gameInfo(report, game);
  const q0 = guarded(errors, 'q0', () => {
    // no ranking at all (no modelPerformance.json, or no rows for this game): nothing was tested - no part, never "none"
    if (!info) return null;
    const v = q0Of(game, input.q0, info, input.unreadable);
    // the band's two control records, context only (named in notThisWeek when a NullControls run left last week's)
    const modes = {};
    Object.keys(input.q0 || {}).forEach((mode) => {
      const r = input.q0[mode];
      modes[mode] = { best: r4(r.best_row_mean), sd: r4(r.best_row_sd_across_seeds), ceiling: r3(Number(r.best_row_mean) + 2 * (Number(r.best_row_sd_across_seeds) || 0)),
        rows: r.rows_compared, seeds: Array.isArray(r.seeds) ? r.seeds.length : null, at: isoUtc(r.generated_at) };
    });
    const t = v.test;
    return { rule: Q0_RULE, at: isoUtc(report && report.generatedAt), ranking: v.ranking, inTile: v.inTile, error: v.error,
      test: t ? { method: t.method, family: t.family, minDraws: t.minDraws, liveMax: t.liveMax, under: t.under, expected: t.expected, holds: t.holds,
        followed: t.followed, stopped: t.stopped, confirmed: t.confirmed, notConfirmed: t.notConfirmed, checkedThrough: t.checkedThrough } : null,
      // the rows the card named (under 5%, followed or judged), each with its own figures beside its p and its fresh state
      rows: v.rows.map((r) => {
        const out = { row: r.row, mean: r.mean, live: r.live, null: r.null, p: r.p, pHolm: r.pHolm };
        if (r.fresh) Object.assign(out, { state: r.fresh.state, since: r.fresh.since, fresh: r.fresh.draws, of: r.fresh.verdictLength });
        return out;
      }),
      band: v.band ? { ceiling: v.band.ceiling, from: v.band.from, rows: v.band.rows, seeds: v.band.seeds, history: v.band.history, metric: v.band.metric } : null,
      modes };
  });
  const q2 = guarded(errors, 'q2', () => {
    const v = q2Of(input.q2);
    // rule: the verdict version the status was read under (2 from the 1 Nov 2026 run on; a reading without it was read
    // under 1) - a run of weeks stops at a change of rule (streakOf); thresholdSe and shuffledThreshold: version 2 only
    return v && { status: v.status, rule: v.rule, real: v.real, shuffled: v.shuffled, shuffledThreshold: v.shuffledThreshold, threshold: v.threshold,
      thresholdSe: v.thresholdSe, seeds: v.seeds, windowsTest: v.windowsTest, window: v.window, drawsUsed: v.drawsUsed, at: v.at,
      ...(v.direct ? { direct: v.direct } : {}),
      // rule 7 (2026-12-30): the fair histories the bound was made from
      ...(v.histories !== undefined ? { histories: v.histories } : {}),
      // rule 8 (2026-12-31): the deciding number - the fair histories at or above the real one, and how many may be -
      // with the reorderings behind the shuffled bound
      ...(v.rankAllowed !== undefined ? { reorderings: v.reorderings, fairAbove: v.fairAbove, rankAllowed: v.rankAllowed, rankOneIn: v.rankOneIn } : {}) };
  });
  const fc = guarded(errors, 'fc', () => {
    if (!input.fc) return null;
    const d = controls.describeFeatureControl(input.fc);
    return { tableRows: d.tableDays, lockboxRows: d.lockboxDays, repeats: d.repeats, noiseColumns: d.noiseColumns, at: isoUtc(d.generatedAt),
      // per variant: the verdict, the noise ratio, the noise columns' share, [held-out AUC without, with noise], the base columns above the band
      variants: d.variants.map((v) => {
        const out = { key: VARIANT_CODE[v.key] || v.key, verdict: v.verdict, ratio: r3(v.noiseRatio), share: r4(v.noiseShare), auc: [r3(v.heldoutWithout), r3(v.heldoutWith)] };
        if (v.above.length) out.above = v.above;   // left out when none is above
        return out;
      }) };
  });
  const rows = isMarketGame(game) ? guarded(errors, 'rows', () => {
    if (!input.rows) return null;
    const d = markets.describeRows(input.rows);
    // each scored row against uniform and against the reference: mean log-score difference per draw of the game, 95%
    // interval, verdict; against the column frequencies too from the 26 Oct 2026 reports on (left out before); a row's
    // days only where they differ from the window
    const entry = (r) => {
      const out = { row: r.name, kind: r.kind, vsUniform: interval(r.vsUniform) };
      if (!r.isReference) out.vsReference = interval(r.vsReference);
      if (r.vsFrequency) out.vsFrequency = interval(r.vsFrequency);
      if (r.days !== d.days) out.days = r.days;
      return out;
    };
    const scored = d.rows.filter((r) => r.logScore !== null);
    return { window: d.days, requested: d.requested, lockboxWithheld: d.lockboxWithheld, firstDay: d.firstDay, lastDay: d.lastDay, reference: d.reference,
      at: isoUtc(d.generatedAt),
      // rows: the model rows, as every reading has held them (what beat the reference is read from these, week over week);
      // baselines: random and the frequencies, scored since 26 Oct 2026 and kept apart so the rows stay comparable
      rows: scored.filter((r) => r.kind !== 'baseline').map(entry), baselines: scored.filter((r) => r.kind === 'baseline').map(entry) };
  }) : null;
  if (q0 && !q0.test && !errors.includes('q0')) errors.push('q0');
  unreadableErrors(input.unreadable, { q2, fc, rows }).forEach((part) => { if (!errors.includes(part)) errors.push(part); });
  return { unit: UNIT[game], q0, q2, fc, rows, errors };
}
// sunday: the week the reading is written for ('YYYY-MM-DD', a Sunday) - then every part whose record is from another
// week is named in notThisWeek (a control that failed leaves last week's record in place); null for the reading of the
// records on disk now, where each part carries its own week. by / controls / note say who built it from what.
function weekReading(inputs, report, { sunday = null, now = new Date(), by = null, controls: source = null, note = null } = {}) {
  const games = {};
  GAMES.forEach((game) => { games[game] = readingOf(game, inputs[game] || {}, report); });
  // every record's time: Q0's row tests (the ranking's) and its band per control (context), the other parts one record each
  const times = GAMES.flatMap((game) => PARTS.flatMap((part) => {
    const x = games[game][part];
    if (!x) return [];
    return part === 'q0' ? [{ game, part, at: x.at }, ...Object.keys(x.modes).map((mode) => ({ game, part: `q0 band ${mode}`, at: x.modes[mode].at }))]
      : [{ game, part, at: x.at }];
  })).filter((t) => t.at);
  const reading = { version: READING_VERSION, sunday, builtAt: isoUtc(now.toISOString()), by, controls: source, note,
    rankingAt: isoUtc(report && report.generatedAt), from: earliest(times.map((t) => t.at)), to: latest(times.map((t) => t.at)) };
  if (sunday) reading.notThisWeek = times.filter((t) => sundayOf(t.at) !== sunday);
  reading.games = games;
  return reading;
}

// --- week over week: the stored readings -------------------------------------------------------------------------
// Every data/readings/<sunday>.json, read once per change of its file: {bySunday, sundays (oldest first), unreadable}.
// A file that does not parse, is of another version, or names another day than its file name, is listed unreadable.
function loadReadings(dir) {
  let files = [];
  try { files = fs.readdirSync(dir).filter((f) => READING_FILE.test(f)).sort(); } catch (e) { files = []; }
  const bySunday = new Map();
  const unreadable = [];
  files.forEach((f) => {
    const day = f.slice(0, 10);
    const file = path.join(dir, f);
    const reading = memo(`reading:${file}`, [file], () => {
      try {
        const r = JSON.parse(fs.readFileSync(file, 'utf-8'));
        return r && r.version === READING_VERSION && r.sunday === day && r.games && typeof r.games === 'object' ? r : null;
      } catch (e) { return null; }
    });
    if (reading && brussels.isDay(day) && brussels.weekdayOfDay(day) === 0) bySunday.set(day, reading); else unreadable.push(f);
  });
  return { bySunday, sundays: [...bySunday.keys()], unreadable };
}
// What one control read in one game one week, as one comparable string; null when there is no record. Two weeks read
// the same when the strings are equal: Q0 the rows confirmed on new draws and the rows followed (27 Oct 2026 - never
// "holds" or "under 5%", which re-read one record week after week), 'band rule' for a reading from before, so the run
// of weeks starts again on Sun 1 Nov 2026; Q2's status; every feature-control variant's verdict; which market rows beat
// the reference, and the reference against uniform.
const q0Names = (x, states) => list(x.rows).filter((r) => states.includes(r.state)).map((r) => shortRow(r.row)).sort();
function stateOf(part, entry) {
  const x = entry && entry[part];
  if (!x) return null;
  if (part === 'q0') {
    if (!x.rule) return 'band rule';
    if (!x.test) return 'no row test';
    const confirmed = q0Names(x, ['confirmed']);
    const followed = q0Names(x, ['running', 'stopped']);
    return `confirmed: ${confirmed.join(', ') || 'none'} · followed: ${followed.join(', ') || 'none'}`;
  }
  // a stored week whose shuffled bound was out of reach reads as such, whatever it was called then (controls.js, 2026-12-28)
  if (part === 'q2') return controls.boundOutOfReach(x.status, x.shuffledThreshold) ? 'cannot be decided' : x.status || null;
  if (part === 'fc') return list(x.variants).map((v) => `${v.key} ${VERDICT_SHORT[v.verdict] || v.verdict}`).join(' · ');
  if (part === 'rows') {
    const ref = shortRow(x.reference);
    const beat = list(x.rows).filter((r) => r.vsReference && r.vsReference.verdict === 'better').map((r) => shortRow(r.row)).sort();
    const own = list(x.rows).find((r) => r.row === x.reference);
    return `beat ${ref}: ${beat.length ? beat.join(', ') : 'none'} · ${ref} vs uniform: ${(own && own.vsUniform && own.vsUniform.verdict) || 'not scored'}`;
  }
  return null;
}
// One game's part as a stored reading holds it for `day`: undefined when there is no reading of that week, or when the
// part in it is not that week's own measurement - a control that failed or skipped the game leaves last week's record
// on disk, and the reading carries it again (notThisWeek), so counting it would count one run twice; null when the
// reading has no record of it.
function storedPart(stored, day, game, part) {
  const reading = stored.bySunday.get(day);
  if (!reading) return undefined;
  const entry = reading.games && reading.games[game];
  if (!entry || !entry[part]) return null;
  return sundayOf(partAt(part, entry)) === day ? entry : undefined;
}
// A control's run of weeks: the week its record is from (its own Sunday), how many weeks in a row ending there it read
// the same - counting back through stored readings exactly a week apart, so a week without a reading, or whose reading
// holds an older record of this part (that control did not run that week: noRunBefore for the week before), ends the
// run - and whether the week before read differently: null when there is no reading of that week to compare with, and
// `last` (what it read then; null = no record) only when it changed. weeks 1 with changed null is the first week on
// record. Q0 is read against a ranking, and every stored reading is fixed at its own Sunday's: so once the reading of
// the record's own Sunday is written, its state is that reading's (sinceReading: the rows today's ranking follows or
// has confirmed that it did not, and back), and before that the report on disk stands in (live).
function streakOf(stored, game, part, entry) {
  const now = stateOf(part, entry);
  const sunday = sundayOf(partAt(part, entry));
  if (now === null || !sunday) return null;
  const then = (day) => { const x = storedPart(stored, day, game, part); return x ? stateOf(part, x) : x; };
  const own = part === 'q0' ? storedPart(stored, sunday, game, part) : undefined;
  const state = own ? stateOf(part, own) : now;
  const before = brussels.addDays(sunday, -7);
  const last = then(before);
  // Q2's rule (q2.rule, the verdict version; a reading without one was read under 1): a week read under another rule
  // is another measurement - 3 seeds (5 for the markets) and a 0.8 ceiling, against 20 seeds and the windows rule from
  // 1 Nov 2026 - so the run of weeks stops there, and the change of rule is said apart (ruleChanged, with the rule and
  // the seeds of the week before), whether or not the status changed with it. Rule 7 (2026-12-30) is such a break for
  // every game: the bounds are for one more fair history, where the weeks before held a mean against the bound for one run.
  // Rule 8 (2026-12-31) is one too, after rule 7 as after an older rule: the null bound is a rank among fair histories
  const ruleOf = (x) => num(x && x.q2 && x.q2.rule) || 1;
  const sameRule = (day) => part !== 'q2' || ruleOf(storedPart(stored, day, game, part)) === ruleOf(entry);
  let weeks = 1;
  for (let day = before; then(day) === state && sameRule(day); day = brussels.addDays(day, -7)) weeks += 1;
  const out = { state, sunday, weeks, changed: last === undefined ? null : last !== state };
  if (out.changed) out.last = last;
  if (last === undefined && stored.bySunday.has(before)) out.noRunBefore = true;
  if (part === 'q2' && last) {
    const prev = storedPart(stored, before, game, part);
    // rule: this week's own rule, named from rule 7 on (2026-12-30) - there the bound itself is of another kind
    if (ruleOf(prev) !== ruleOf(entry)) Object.assign(out, { ruleChanged: true, lastRule: ruleOf(prev), lastSeeds: num(prev.q2.seeds), ...(ruleOf(entry) >= 7 ? { rule: ruleOf(entry) } : {}) });
  }
  if (part === 'q0' && !own) out.live = true;
  if (own) {
    // the rows followed or confirmed, in the reading and in today's report
    const watched = (x) => list(x.q0 && x.q0.rows).filter((r) => ['running', 'stopped', 'confirmed'].includes(r.state)).map((r) => r.row);
    const was = watched(own);
    const is = watched(entry);
    const added = is.filter((r) => !was.includes(r));
    const dropped = was.filter((r) => !is.includes(r));
    if (added.length || dropped.length || now !== state) out.sinceReading = { now, added, dropped, rankingAt: stored.bySunday.get(sunday).rankingAt || null };
  }
  return out;
}
// current: weekReading of the records on disk (no sunday); stored: loadReadings. Per game, each part's streak, with
// behind: true for a part whose record is older than the newest part's (the controls are overwritten while they run).
function historyOf(current, stored) {
  const out = {};
  GAMES.forEach((game) => {
    out[game] = {};
    PARTS.filter((part) => part !== 'rows' || isMarketGame(game)).forEach((part) => { out[game][part] = streakOf(stored, game, part, current.games[game]); });
  });
  const newest = latest(GAMES.flatMap((game) => Object.values(out[game]).map((s) => s && s.sunday)));
  GAMES.forEach((game) => Object.values(out[game]).forEach((s) => { if (s && newest && s.sunday < newest) s.behind = true; }));
  return { games: out, newest };
}
const readingsMeta = (stored, newest) => ({ stored: stored.sundays.length, sundays: stored.sundays.slice(-8), newestRecords: newest || null,
  unreadable: stored.unreadable, rule: 'weeks: the weeks in a row, ending at the record\'s own Sunday, the control read the same in the stored readings (a missing week, or one whose reading holds an older record of the control, ends the run); changed: whether the week before read differently (null: no reading of that week); Q0: the rows confirmed and the rows followed, the state of the reading of its own Sunday once written (that Sunday\'s report), live before that - a reading from before 1 Nov 2026 reads "band rule"; Q2: a week read under another verdict rule ends the run too (ruleChanged)' });
// The Controls page with its history: each game's history per part. (Until 27 Oct 2026 each Q0 row above the band also
// carried its weeks above it - one record re-read week after week; a row's evidence over time is its fresh record now.)
function withHistory(view, current, stored) {
  const hist = historyOf(current, stored);
  view.groups.forEach((grp) => grp.games.forEach((g) => { g.history = hist.games[g.game]; }));
  view.readings = readingsMeta(stored, hist.newest);
  return view;
}

// --- the runs: config/scheduler.json and the jobs' own logs ------------------------------------------------------
// jobs.js wraps every run in two markers in the job's own log, the start in UTC with the code version:
//   === scheduler: <job name> started 2026-10-18 10:00:15 9e070619 UTC ===
//   === scheduler: <job name> finished status=0 after 45928s ===
// A run's log slice is what lies between them. Its warning signatures: a Python warning, error or exception class
// (with the file that raised it, when the line names one), LOCKBOX, Traceback. Every other line a naive /warn|error/
// grep would catch is counted as filtered noise (TF/XLA start-up chatter, the gate's lines on "standard error").
const MARKER_START = /^=== scheduler: (.+?) started (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})(?: (\S+))? UTC ===$/;
const MARKER_END = /^=== scheduler: (.+?) finished status=(\S+) after (\d+)s ===$/;
const WARNING_CLASS = /\b([A-Z][A-Za-z]*(?:Warning|Error|Exception))\b/;
const WARNING_SOURCE = /([A-Za-z0-9_]+\.py):\d+/;
const NOISE = /warn|error/i;
const SLICE_MATCH_MS = 2 * 60 * 1000;   // a run and its log slice start within seconds of each other
const EXAMPLE_CHARS = 300;               // the newest line of each signature, kept for the run's log drawer
// A log's slices, in file order. Each with where it lies in the file, so a run's own lines can be read from the end
// of its slice without parsing the file again: from (the byte after its start marker's line), to (the byte its
// finished marker - or the next run's start marker, for a run killed before it wrote one - begins at; null for a run
// still writing: to the end of the file), lines (the lines between). text: the log as a Buffer (byte offsets
// exact) or a string (offsets of its UTF-8 bytes).
function slicesOf(text) {
  const buf = Buffer.isBuffer(text) ? text : Buffer.from(String(text), 'utf-8');
  const out = [];
  let cur = null;
  const close = (at) => { cur.to = at; out.push(cur); cur = null; };
  for (let pos = 0; pos <= buf.length;) {
    let end = buf.indexOf(10, pos);
    if (end < 0) end = buf.length;
    const line = buf.toString('utf-8', pos, end);
    const at = pos;
    pos = end + 1;
    if (line.startsWith('=== scheduler: ')) {
      let m = MARKER_START.exec(line);
      if (m) {
        if (cur) close(at);   // a run that never wrote its finished marker (killed)
        cur = { start: Date.parse(`${m[2].replace(' ', 'T')}Z`), sha: m[3] || null, status: null, seconds: null, sig: {}, noise: 0,
          examples: {}, from: Math.min(pos, buf.length), to: null, lines: 0 };
        continue;
      }
      m = MARKER_END.exec(line);
      if (m && cur) {
        cur.status = /^-?\d+$/.test(m[2]) ? Number(m[2]) : null;
        cur.seconds = Number(m[3]);
        close(at);
        continue;
      }
    }
    if (!cur) continue;
    if (line || end < buf.length) cur.lines += 1;
    let hit = false;
    const seen = (key) => { cur.sig[key] = (cur.sig[key] || 0) + 1; cur.examples[key] = line.slice(0, EXAMPLE_CHARS); hit = true; };
    const cls = line.includes('Warning') || line.includes('Error') || line.includes('Exception') ? WARNING_CLASS.exec(line) : null;
    if (cls) {
      const src = WARNING_SOURCE.exec(line);
      seen(src ? `${cls[1]} (${src[1]})` : cls[1]);
    }
    if (line.includes('LOCKBOX')) seen('LOCKBOX');
    if (line.includes('Traceback')) seen('Traceback');
    if (!hit && NOISE.test(line)) cur.noise += 1;
  }
  if (cur) out.push(cur);   // a run still writing
  return out;
}
// One job's slices, oldest first, from its log and the rotated one (jobs.js keeps one); each file parsed once per
// change. Each slice names its file (the byte range is that file's).
function readSlices(dirs, job) {
  if (!job || !job.log) return [];
  return [`${job.log}.1`, job.log].map((f) => path.join(dirs.logDir, f))
    .flatMap((file) => memo(`log:${file}`, [file], () => {
      try { return slicesOf(fs.readFileSync(file)).map((slice) => Object.assign(slice, { file })); } catch (e) { return []; }
    }))
    .sort((a, b) => a.start - b.start);
}
function readScheduler(dirs) {
  return memo(`scheduler:${dirs.schedulerFile}`, [dirs.schedulerFile], () => {
    try {
      const s = JSON.parse(fs.readFileSync(dirs.schedulerFile, 'utf-8'));
      return { history: list(s.history), current: s.current || null, queue: list(s.queue) };
    } catch (e) { return null; }
  });
}
const median = (values) => {
  const s = values.slice().sort((a, b) => a - b);
  const n = s.length;
  return n ? (n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2) : null;
};
const ran = (h) => Boolean(h) && !h.dry && !h.blocked && Number.isFinite(h.at);
// A run's usual duration in minutes: median, range and count of the earlier successful runs, and their basis - a
// weekly job's earlier runs from its own log's markers (they reach further back than the runs the scheduler
// keeps), the predictor's from the scheduler's history (or when a log holds none).
function usualOf(h, job, slices, history) {
  let minutes = [];
  let at = [];
  let basis = 'earlier runs in the job log';
  if (!job.daily) {
    const prev = list(slices).filter((s) => s.status === 0 && s.seconds !== null && s.start < h.at - SLICE_MATCH_MS);
    minutes = prev.map((s) => s.seconds / 60);
    at = prev.map((s) => s.start);
  }
  if (!minutes.length) {
    const prev = history.filter((x) => x.key === h.key && x.exit === 0 && num(x.seconds) !== null && x.at < h.at - SLICE_MATCH_MS);
    minutes = prev.map((x) => x.seconds / 60);
    at = prev.map((x) => x.at);
    basis = 'earlier runs in the scheduler history';
  }
  if (!minutes.length) return null;
  return { median: r3(median(minutes)), min: r3(Math.min(...minutes)), max: r3(Math.max(...minutes)), n: minutes.length,
    from: isoMs(Math.min(...at)), to: isoMs(Math.max(...at)), basis };
}
// The item that started nearest `at`, within SLICE_MATCH_MS, or null: a run's own log slice (startOf: its start
// marker), or the kept run a run id names. The nearest, not the first in the window: a job run again a minute after
// it failed has two slices inside it, and each run gets its own.
function nearestAt(items, at, startOf = (x) => x.start) {
  let best = null;
  let gap = SLICE_MATCH_MS;
  list(items).forEach((x) => {
    const d = Math.abs(startOf(x) - at);
    if (d < gap) { best = x; gap = d; }
  });
  return best;
}
// One run: when, how long against the usual, the result, and its warning signatures - each new only when none of the
// same job's earlier slices the logs still hold had it (a signature that skipped a weekend is recurring, not new);
// null when there is nothing earlier to compare with. warnings null: the run's log slice is no longer in its log.
function runLine(h, job, slices, history) {
  const own = nearestAt(slices, h.at);
  const earlier = list(slices).filter((s) => s.start < h.at - SLICE_MATCH_MS);
  const seen = new Set(earlier.flatMap((s) => Object.keys(s.sig)));
  const minutes = num(h.seconds) === null ? null : h.seconds / 60;
  const usual = usualOf(h, job, slices, history);
  return {
    key: h.key, job: job.name, start: isoMs(h.at), end: isoMs(h.finishedAt), minutes: r3(minutes),
    result: h.exit === 0 ? 'ok' : (num(h.exit) === null ? 'unknown' : `exit ${h.exit}`), note: h.note || h.error || null, sha: h.sha || null,
    usual, overUsual: usual && minutes !== null ? minutes > usual.max : null, vsMedian: usual && minutes !== null && usual.median ? r2(minutes / usual.median) : null,
    warnings: own ? Object.entries(own.sig).sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0])).map(([sig, n]) => ({ sig, n, new: earlier.length ? !seen.has(sig) : null })) : null,
    noiseFiltered: own ? own.noise : null,
    comparedWith: earlier.length ? { runs: earlier.length, from: isoMs(earlier[0].start), to: isoMs(earlier[earlier.length - 1].start) } : null,
  };
}
// --- the lottery games' morning as one run (16 Nov 2026) -------------------------------------------------------------
// Each lottery game has its own job since 16 Nov 2026 (jobs.js, group 'lottery'); until then one job made all seven
// (key 'predictor', jobs.js LEGACY_JOBS). The Week page and the Jobs page's Today tile keep reading "the lottery
// predictor" as one run per Brussels day, under that same key, so the weekend still expects it on Saturday and on
// Sunday and its usual times go on from the one job's: the day's first start to its last end, the minutes of all its
// runs together, and a result over each game's last run of the day (a run without data that was tried again counts
// by its last try).
const LOTTERY_GROUP = 'lottery';
const LOTTERY_DAY = { key: 'predictor', name: 'Morning predictor: lottery games' };
const gameLabel = (job) => String((job && job.name) || '').replace(/^[^:]*:\s*/, '') || (job && job.key) || null;
// jobs: the job list with jobs.js LEGACY_JOBS. Null when it has no lottery group (the views then read the first daily job).
function lotteryOf(jobs) {
  const all = list(jobs).filter((j) => j.group === LOTTERY_GROUP);
  const games = all.filter((j) => !j.legacy);
  if (!games.length) return null;
  return { keys: new Set(all.map((j) => j.key).concat(LOTTERY_DAY.key)), games, byKey: Object.fromEntries(all.map((j) => [j.key, j])),
    job: { key: LOTTERY_DAY.key, name: LOTTERY_DAY.name, log: null, plan: null, daily: true, group: LOTTERY_GROUP, virtual: true } };
}
// history: the runs that ran (newest first or not). The same list with each Brussels day's lottery runs as one entry
// (parts: that day's runs, oldest first; latest: each job's last). openDay: the day still being made (today) - a day
// short of games is otherwise not a successful one (exit null: it does not count as a usual duration).
function lotteryDays(history, lot, openDay = null) {
  const days = new Map();
  const rest = [];
  list(history).forEach((h) => {
    if (!lot.keys.has(h.key)) { rest.push(h); return; }
    const day = brussels.dayOf(h.at);
    days.set(day, [...(days.get(day) || []), h]);
  });
  const made = [...days.entries()].map(([day, runs]) => {
    const parts = runs.slice().sort((a, b) => a.at - b.at);
    const last = new Map();
    parts.forEach((p) => last.set(p.key, p));
    const latest = [...last.values()];
    const isGame = (p) => lot.games.some((g) => g.key === p.key);
    const whole = latest.some((p) => !isGame(p));          // the one run of all seven
    const gamesMade = latest.filter(isGame).length;
    const complete = whole || gamesMade >= lot.games.length;
    const bad = latest.filter((p) => p.exit !== 0);
    const ends = parts.map((p) => p.finishedAt).filter(Number.isFinite);
    const open = !complete && day === openDay;
    return {
      key: LOTTERY_DAY.key, name: LOTTERY_DAY.name, at: parts[0].at, finishedAt: ends.length ? Math.max(...ends) : undefined,
      seconds: parts.every((p) => num(p.seconds) !== null) ? parts.reduce((sum, p) => sum + p.seconds, 0) : null,
      exit: bad.length ? (bad.every((p) => num(p.exit) !== null) ? bad[0].exit : null) : (complete || open ? 0 : null),
      sha: parts[parts.length - 1].sha || null, reason: parts[0].reason || null,
      day, parts, latest, whole, of: whole ? null : lot.games.length, made: gamesMade, complete, open,
    };
  });
  return [...rest, ...made].sort((a, b) => b.at - a.at);
}
// The line of such a day: runLine's fields over the whole morning (its usual from the earlier days, the one job's
// among them), the warning signatures of every run of it together (new: new in a game's own log), and `games` -
// each game's last run of the day, null where it has none. slices: {job key: log slices}; history: the single runs
// (a game's usual); days: lotteryDays' list (the morning's usual).
function lotteryLine(h, lot, slices, history, days) {
  const line = runLine(h, lot.job, [], days);
  const parts = list(h.parts).map((p) => ({ p, job: lot.byKey[p.key] || lot.job, line: runLine(p, lot.byKey[p.key] || lot.job, (slices || {})[p.key], history) }));
  const sigs = new Map();
  const read = parts.filter((x) => x.line.warnings);
  read.forEach((x) => x.line.warnings.forEach((w) => {
    const have = sigs.get(w.sig) || { sig: w.sig, n: 0, new: null };
    have.n += w.n;
    if (w.new !== null) have.new = Boolean(have.new) || w.new;
    sigs.set(w.sig, have);
  }));
  const compared = parts.map((x) => x.line.comparedWith).filter(Boolean);
  const lastOf = (key) => parts.filter((x) => x.p.key === key).pop() || null;
  const gameOf = (job, x) => ({
    key: job.key, game: job.game || null, label: gameLabel(job), start: x ? x.line.start : null, end: x ? x.line.end : null, minutes: x ? x.line.minutes : null,
    result: x ? x.line.result : null, note: x ? x.line.note : null, tries: parts.filter((y) => y.p.key === job.key).length,
    usual: x ? x.line.usual : null, overUsual: x ? x.line.overUsual : null,
    warnings: x && x.line.warnings ? { signatures: x.line.warnings.length, new: x.line.warnings.filter((w) => w.new).length } : null,
  });
  const games = h.whole ? null : lot.games.map((job) => gameOf(job, lastOf(job.key)));
  const bad = list(h.latest).filter((p) => p.exit !== 0);
  let result = line.result;
  let note = null;
  if (!h.whole) {
    const kinds = [...new Set(bad.map((p) => (num(p.exit) === null ? 'unknown' : `exit ${p.exit}`)))];
    if (bad.length) result = `${bad.length} of ${h.latest.length} games ${kinds.length === 1 ? kinds[0] : 'not ok'}`;
    else if (!h.complete && !h.open) result = `${h.made} of ${h.of} games ran`;
    else result = 'ok';
    const told = games.filter((g) => g.result && g.result !== 'ok');
    note = told.length ? told.map((g) => `${g.label}: ${g.note || g.result}`).join(' · ') : (h.open ? `${h.made} of ${h.of} games so far` : null);
  } else {
    note = list(h.parts).map((p) => p.note || p.error || null).filter(Boolean).pop() || null;
  }
  return Object.assign(line, {
    result, note,
    warnings: read.length ? [...sigs.values()].sort((a, b) => b.n - a.n || a.sig.localeCompare(b.sig)) : null,
    noiseFiltered: read.length ? read.reduce((sum, x) => sum + (x.line.noiseFiltered || 0), 0) : null,
    comparedWith: compared.length ? { runs: Math.max(...compared.map((c) => c.runs)), from: compared.map((c) => c.from).sort()[0], to: compared.map((c) => c.to).sort().pop() } : null,
    games, gamesOf: h.of, gamesMade: h.whole ? null : h.made, open: Boolean(h.open),
  });
}
// The two weekly plans' day (0 = Sunday; jobs.js PLANS weekday), and whether a plan's job runs on such a day - the reading
// of jobs.js runsOnDay for the pages (test/admin.test.js holds the two against each other): a monthly job on the first of
// its weekday in the month, a job with everyWeeks {weeks, since} (the tuners since 26 Dec 2026, every four weeks) on the days
// whose ISO week number is a multiple of `weeks`, every other job every week.
const PLAN_WEEKDAY = { weeklyTuning: 6, weeklyControls: 0 };
function isoWeekOf(day) {
  const thursday = brussels.addDays(day, 4 - (brussels.weekdayOfDay(day) || 7));
  return 1 + Math.floor((Date.parse(`${thursday}T00:00:00Z`) - Date.parse(`${thursday.slice(0, 4)}-01-01T00:00:00Z`)) / (7 * 86400000));
}
function runsOn(job, day) {
  if (job.monthly && !(job.monthly.since && day < job.monthly.since) && Number(day.slice(8, 10)) > 7) return false;
  if (job.everyWeeks && !(job.everyWeeks.since && day < job.everyWeeks.since) && isoWeekOf(day) % job.everyWeeks.weeks !== 0) return false;
  return true;
}
// The first day a plan's job runs on, from `day` on (`day` itself included); null for a job of no weekly plan
function dueFrom(job, day) {
  const weekday = PLAN_WEEKDAY[job && job.plan];
  if (weekday === undefined) return null;
  let d = brussels.addDays(day, (weekday - brussels.weekdayOfDay(day) + 7) % 7);
  for (let i = 0; i < 12; i += 1, d = brussels.addDays(d, 7)) if (runsOn(job, d)) return d;
  return null;
}
// The tuners' rhythm for the Tuning gates page and This week: every how many weeks, and the next Saturday they run - not
// the one whose decisions are the newest ones shown (`weekend`). null when no job of the list has such a rhythm.
function tuningCadence(jobs, weekend, now = new Date()) {
  const job = list(jobs).find((j) => j.everyWeeks && j.plan === 'weeklyTuning');
  if (!job) return null;
  const today = brussels.dayOf(now.getTime());
  const next = dueFrom(job, today);
  return { weeks: job.everyWeeks.weeks, next: next && next === weekend ? dueFrom(job, brussels.addDays(next, 1)) : next };
}

// Whether a run belongs to the weekend of `saturday`: the daily job on Saturday or Sunday; a weekly plan's job started
// from Saturday 00:00 until Tuesday 09:00, where the controls' catch-up net ends (Brussels time).
function inWeekend(h, job, saturday) {
  if (!job || !Number.isFinite(h.at)) return false;
  if (job.daily) { const day = brussels.dayOf(h.at); return day === saturday || day === brussels.addDays(saturday, 1); }
  return Boolean(job.plan) && h.at >= brussels.instant(saturday) && h.at < brussels.instant(brussels.addDays(saturday, 3), 9);
}

// --- GET /api/admin/tuning ---------------------------------------------------------------------------------------
const TUNER_ORDER = gates.TUNERS.map((t) => t.tuner).concat('unattributed');
// current: {game: tuningGate records} of the working tree; hist: gates.history; runs: the scheduler's runs. One entry
// per record: its numbers (gates.describe), who decided it (gates.attribute) and its last weekends' decisions, aligned
// with hist.weekends (null: that weekend did not decide the row; 'not read': git could not be read for that weekend).
function tuningRecords(current, hist, runs) {
  const out = [];
  GAMES.forEach((game) => Object.entries(current[game] || {}).forEach(([row, rec]) => {
    const d = gates.describe(row, rec);
    const ms = Date.parse(d.date);
    const attribution = gates.attribute(row, rec, { carrier: ((hist.carriers || {})[game] || {})[row] || null, run: Number.isFinite(ms) ? gates.runOf(ms, runs) : null });
    const past = ((hist.decisions || {})[game] || {})[row] || [];
    out.push({ game, ...d, tuner: attribution.tuner, attribution, history: list(hist.weekends).map((w, i) => (past[i] === undefined ? 'not read' : past[i])) });
  }));
  return out;
}
const countOf = (recs) => ({ n: recs.length, replaced: recs.filter((r) => r.decision === 'replaced').length,
  kept: recs.filter((r) => r.decision === 'kept').length, reverted: recs.filter((r) => r.decision === 'reverted').length });
// replacements whose challenger gained less than one of its own standard errors over the incumbent (gainSe), or over
// the better of incumbent and default - the reference the margin is added to (gainBestSe)
const under1Se = (recs, key) => recs.filter((r) => r.decision === 'replaced' && r[key] !== null && r[key] < 1).length;
// "any gain replaces": no margin used and none asked for - a record that asked for k standard errors and was kept for
// want of a challenger SE (TuningGate fails closed since 27 Oct 2026) is not one
const atMarginZero = (recs) => recs.filter((r) => !(r.margin > 0) && !(r.marginK > 0)).length;
// the k of a decision's margin in the challenger's own standard errors: the margin used over the challenger's SE, else
// the k the tuner asked for (marginK); null for a margin-0 record. {k: records} by k to two decimals ('1', '2.5'), for
// the margin chips (the quantum tuner's 2.5 since 27 Oct 2026 - "1 SE" alone no longer covers every tuner)
const kOf = (r) => (r.margin > 0 && r.marginSe !== null ? r.marginSe : (r.marginK > 0 ? r.marginK : null));
const marginSeCountsOf = (recs) => {
  const out = {};
  recs.forEach((r) => { const k = kOf(r); if (k !== null) { const key = String(Math.round(k * 100) / 100); out[key] = (out[key] || 0) + 1; } });
  return out;
};
const rowsBy = (recs, decision) => {
  const out = {};
  recs.filter((r) => r.decision === decision).forEach((r) => { (out[r.game] = out[r.game] || []).push(r.row); });
  return out;
};
const TUNING_META = {
  decide: 'replaced when the challenger beats each scored reference (incumbent, default) by its margin. Since 2026-12-22 the margin against a reference is (selectionSe + k) standard errors of the paired day-by-day difference challenger - reference: selectionSe is what the best of nTrials equally good trials gains by being chosen (the expected maximum of nTrials standard normals: 0 for 1 trial, 1.03 for 4, 1.42 for 8, 1.74 for 15), k the tuner\'s own margin on top of it - 1 for the statistical, keno sub-selection, boosting, RL ticket, RL position and ensemble tuners, 2.5 for quantum (unchanged since 27 Oct 2026; until 2026-12-22 the margin was k standard errors of the challenger\'s own score, which the best of 7 to 15 worthless trials cleared in 39 to 56% of runs); reverted when the challenger did not clear the default and the untuned default scores above the incumbent - by no margin for the statistical, keno sub-selection, RL and ensemble tuners (revertMargin 0: the default is not picked from trials), by k standard errors of the paired difference default - incumbent for boosting and quantum; kept otherwise; a challenger whose margin nothing can measure (no standard error, no shared day series) is never written, but the default still reverts an incumbent it beats (since 30 Oct 2026; src/TuningGate.py)',
  scores: 'each the gate\'s own score on the gate window: hits, positional, capped_profit, log_score and subset_bound are lower bounds (mean - 1 SE); holdout_hits and holdout_profit are means on the quantum tuner\'s holdout; a keno capped_profit score is the capped profit above a fair ticket (fairPerBet, its capped value per bet), not money won - profitPerBet is the raw, uncapped profit per bet in EUR',
  sample: 'the challenger\'s, the incumbent\'s and the default\'s scores are in-sample: scored on the window the decision is taken on. The incumbent was picked on a window that shares all but its newest draws with this one, so it keeps the luck it was picked for and stands above the untuned default without being better. servedScoreOos is the other kind: the served parameters\' score (mean - 1 SE) on the draws dated after the record that installed them, null until 20 of them were scored (oos.days of oos.needed) and after every replacement or revert; oos.kind "first seen" = the first record since 2026-12-22 found these parameters served (an older record does not say when they were installed, so the count is read forward from there), "installed" = the gate wrote them then; oos.basis dates | index = how the draws after the install were told apart',
  margin: 'margin in score units: the largest of the margins against the counted references (margins: per reference its margin, the standard error it was taken in, the days both were scored and the basis - paired: of the day-by-day difference; unpaired: sqrt of the two scores\' squared standard errors, when a side has no day series; own: the challenger\'s own, when the reference has none; factor: the standard errors the margin is - marginTotalSe, widened on a short paired window to the Student-t value for its days: 2.03 is 2.06 at 84 days, 2.30 at 12, 4.70 at 3); marginTotalSe = selectionSe + marginK; marginK = the k the tuner asked for (since 27 Oct 2026, null before); marginSe = that k on a record since 2026-12-22 (null when nothing could measure the margin: kept for want of one), margin / challenger SE on an older record (1 for the tuners that asked one SE, 2.5 for quantum, 0 for any gain) - with marginK > 0 and no marginSe the record was kept for want of a standard error (with no challenger score at all: for want of a scored trial); revertMargin = the margin of the revert\'s default-over-incumbent comparison (0: none; null before 27 Oct 2026, when it was the margin); marginSeCounts = records by k; selectionAware = records whose margin carries the selection term',
  sitOut: 'RL Position Model only: sitOut true - the served sizing takes no position, because its score (mean - 1 SE) is not above one of its own standard errors, i.e. its mean is not more than 2 SE above the 0 of never betting (since 27 Oct 2026; any score above 0 before); sitOutReason says why, with its mean sizes',
  gains: 'gainSe = (challenger - incumbent) / challenger SE; gainBestSe over the better reference; gainBarSe over the bar - the highest of (reference + its margin) since 2026-12-22, the better reference + margin before - the one that decided',
  trials: 'runTrials: this run\'s scored trials; nTrials: the trials the margin\'s selection term was taken for (since 2026-12-22: the tuner\'s own count, never under runTrials); studyTrials: the study\'s completed trials the sampler was guided by',
  lockbox: 'lockboxDays: the lockbox days no score of the decision counts (since 26 Oct 2026; null before) - out of windowDays when lockboxFrom is "window" (a row tuner scores the other days), out of the quantum tuner\'s score table before its holdout was cut when "table" (none in its window)',
  weekend: 'a decision belongs to the weekend of the Saturday on or before it (Brussels)',
  attribution: 'record: the record names its tuner (since 21 Oct 2026); family + commit / family + run: the row\'s tuner confirmed by the tuner commit that first carries the record, or the scheduler run holding its date; unattributed otherwise',
};
function tuningSummary(records, hist, runs = [], missing = [], now = new Date(), jobs = []) {
  const weekend = hist.newest || latest(records.map((r) => r.weekend));
  const mine = records.filter((r) => r.weekend === weekend);
  const older = records.filter((r) => r.weekend !== weekend);
  const dates = mine.map((r) => r.date).filter(Boolean);
  // what this weekend did with the rows the weekend before replaced (held: kept against a new challenger)
  const at = list(hist.weekends).indexOf(weekend);
  const previous = at >= 0 ? list(hist.weekends)[at + 1] || null : null;
  const replacedThen = previous ? records.filter((r) => r.history[at + 1] === 'replaced') : [];
  const thisTime = (decision) => replacedThen.filter((r) => r.weekend === weekend && r.decision === decision).length;
  const held = previous ? { weekend: previous, replaced: replacedThen.length, kept: thisTime('kept'), replacedAgain: thisTime('replaced'),
    reverted: thisTime('reverted'), notDecided: replacedThen.filter((r) => r.weekend !== weekend).length } : null;
  const byTuner = TUNER_ORDER.map((tuner) => {
    const recs = mine.filter((r) => r.tuner === tuner);
    if (tuner === 'unattributed' && !recs.length) return null;
    const spec = gates.TUNERS.find((t) => t.tuner === tuner);
    // a step that joined the chain after this weekend (gates.TUNERS since) was not one of its tuners
    if (spec && spec.since && weekend && weekend < spec.since && !recs.length) return null;
    const run = spec ? runs.filter((h) => h.key === spec.job && ran(h) && gates.weekendOf(h.at) === weekend).sort((x, y) => x.at - y.at).pop() || null : null;   // the latest, if run twice
    // the gate window per unit: one backtest "day" is a draw, a day, a trading day or a week, by game
    const windows = {};
    recs.filter((r) => r.windowDays !== null).forEach((r) => { (windows[UNIT[r.game]] = windows[UNIT[r.game]] || []).push(r.windowDays); });
    return {
      tuner, job: spec ? spec.job : null, ...countOf(recs), marginZero: atMarginZero(recs),
      marginOneSe: recs.filter((r) => r.marginSe !== null && Math.abs(r.marginSe - 1) < 1e-6).length, marginSeCounts: marginSeCountsOf(recs),
      // records whose margin carries the selection term for the trials their challenger was the best of (since 2026-12-22)
      selectionAware: recs.filter((r) => r.selectionAware).length,
      // records that carry an out-of-sample score of what they serve (servedScoreOos), against the in-sample window scores
      outOfSample: recs.filter((r) => r.servedScoreOos !== null).length,
      replacedUnder1Se: under1Se(recs, 'gainSe'), replacedUnder1SeVsBetterReference: under1Se(recs, 'gainBestSe'),
      games: new Set(recs.map((r) => r.game)).size, kinds: [...new Set(recs.map((r) => r.kind).filter(Boolean))],
      // the records whose capped-profit score is measured above a fair ticket (keno): its fair value per bet
      aboveFair: recs.filter((r) => r.challenger.fairPerBet !== undefined).length, fairPerBet: range(recs.map((r) => r4(r.challenger.fairPerBet))),
      windowDays: range(recs.map((r) => r.windowDays)),
      windowByUnit: Object.fromEntries(Object.values(UNIT).filter((u, i, all) => all.indexOf(u) === i && windows[u]).map((u) => [u, range(windows[u])])),
      runTrials: range(recs.map((r) => r.runTrials)), studyTrials: range(recs.map((r) => r.studyTrials)),
      run: run ? { start: isoMs(run.at), end: isoMs(run.finishedAt), minutes: r3(num(run.seconds) === null ? null : run.seconds / 60), result: run.exit === 0 ? 'ok' : (num(run.exit) === null ? 'unknown' : `exit ${run.exit}`) } : null,
      replacedRows: rowsBy(recs, 'replaced'), revertedRows: rowsBy(recs, 'reverted'),
    };
  }).filter(Boolean);
  const byGame = GAMES.map((game) => {
    const recs = mine.filter((r) => r.game === game);
    return { game, group: groupOf(game), ...countOf(recs), marginZero: atMarginZero(recs), notThisWeekend: older.filter((r) => r.game === game).length,
      noFile: missing.includes(game), replacedRows: recs.filter((r) => r.decision === 'replaced').map((r) => r.row), revertedRows: recs.filter((r) => r.decision === 'reverted').map((r) => r.row) };
  });
  return {
    builtAt: isoUtc(now.toISOString()), weekend,
    // the tuners run every four weeks since 26 Dec 2026: the weekend above is their newest one, not the week's
    cadence: tuningCadence(jobs, weekend, now),
    tiles: {
      ...countOf(mine), marginZero: atMarginZero(mine), replacedUnder1Se: under1Se(mine, 'gainSe'), replacedUnder1SeVsBetterReference: under1Se(mine, 'gainBestSe'),
      under1SeTuners: [...new Set(mine.filter((r) => r.decision === 'replaced' && r.gainSe !== null && r.gainSe < 1).map((r) => r.tuner))],
      unattributed: mine.filter((r) => r.tuner === 'unattributed').length, notThisWeekend: older.length, games: new Set(mine.map((r) => r.game)).size,
      from: earliest(dates), to: latest(dates), heldFromLastWeekend: held,
    },
    byTuner, byGame,
    unattributed: records.filter((r) => r.tuner === 'unattributed').map((r) => ({ game: r.game, row: r.row, weekend: r.weekend, family: r.attribution.family || null, why: r.attribution.why })),
    history: { weekends: list(hist.weekends), commits: hist.commits || 0, error: hist.error || null,
      source: 'the newest weekend from bestParams_<game>.json, each earlier one from its last "Saving latest ... hyperopt" commit' },
    meta: TUNING_META,
  };
}
// --- GET /api/admin/tuning/:game -------------------------------------------------------------------------------------
// a keno side also carries its fair ticket's capped value and its raw profit per bet (gates.describe)
const sideOf = (s) => ({ score: r4(s.score), se: r4(s.se), days: s.days,
  ...(s.fairPerBet !== undefined ? { fairPerBet: r4(s.fairPerBet), profitPerBet: r4(s.profitPerBet) } : {}) });
function tuningGame(records, game, hist, now = new Date()) {
  const weekend = hist.newest || latest(records.map((r) => r.weekend));
  const order = (r) => TUNER_ORDER.indexOf(r.tuner);
  const recs = records.filter((r) => r.game === game).sort((a, b) => order(a) - order(b) || a.row.localeCompare(b.row));
  const mine = recs.filter((r) => r.weekend === weekend);
  return {
    // unit: what one backtest day of the gate window is in this game (a draw, a day, a trading day, a week)
    game, group: groupOf(game), unit: UNIT[game], builtAt: isoUtc(now.toISOString()), weekend, ...countOf(mine), notThisWeekend: recs.length - mine.length,
    weekends: list(hist.weekends), historyError: hist.error || null,
    rows: recs.map((r) => {
      const out = {
        row: r.row, tuner: r.tuner, by: r.attribution.by || null, decision: r.decision, thisWeekend: r.weekend === weekend, weekend: r.weekend, date: r.date,
        kind: r.kind, windowDays: r.windowDays, lockboxDays: r.lockboxDays, lockboxFrom: r.lockboxFrom, runTrials: r.runTrials, studyTrials: r.studyTrials,
        default: sideOf(r.default), incumbent: sideOf(r.incumbent), challenger: sideOf(r.challenger),
        margin: r4(r.margin), marginSe: r2(r.marginSe), marginK: r.marginK, revertMargin: r4(r.revertMargin),
        // since 2026-12-22 (null on an older record): the selection term and the margin against each reference
        nTrials: r.nTrials, selectionSe: r2(r.selectionSe), marginTotalSe: r2(r.marginTotalSe), marginBasis: r.marginBasis,
        margins: r.margins ? Object.fromEntries(['incumbent', 'default'].map((k) => [k, r.margins[k]
          ? { margin: r4(r.margins[k].margin), se: r4(r.margins[k].se), basis: r.margins[k].basis, days: r.margins[k].days, factor: r2(r.margins[k].factor) } : null])) : null,
        // the two kinds of score: the three window scores are in-sample; servedScoreOos is what is served, scored on the
        // draws after its install (null until oos.needed of them were scored - oos says how far that is)
        sample: r.sample, servedScoreOos: r4(r.servedScoreOos),
        oos: r.oos ? { score: r4(r.oos.score), mean: r4(r.oos.mean), se: r4(r.oos.se), days: r.oos.days, needed: r.oos.needed, since: r.oos.since, kind: r.oos.kind, basis: r.oos.basis, reason: r.oos.reason } : null,
        installed: r.installed,
        bar: r4(r.bar), gainSe: r2(r.gainSe), gainBestSe: r2(r.gainBestSe), gainBarSe: r2(r.gainBarSe),
        sitOut: r.sitOut, sitOutReason: r.sitOutReason,
        history: r.history,
      };
      if (r.script) out.script = r.script;
      if (r.tuner === 'unattributed') { out.why = r.attribution.why; out.family = r.attribution.family || null; }
      return out;
    }),
    meta: TUNING_META,
  };
}

// --- GET /api/admin/week ---------------------------------------------------------------------------------------------
// The sign-in events since a moment, counted - no names, no addresses. events: audit.recent's newest-first entries.
function signInsOf(events, fromMs, weekMs) {
  if (!Array.isArray(events)) return null;
  const count = (since, event) => events.filter((e) => e && e.event === event && Date.parse(e.at) >= since).length;
  const oldest = events.length ? isoUtc(events[events.length - 1].at) : null;
  return { failed: count(fromMs, 'login.failed'), locked: count(fromMs, 'login.locked'), ok: count(fromMs, 'login.ok'),
    last7Days: { failed: count(weekMs, 'login.failed'), locked: count(weekMs, 'login.locked') }, scanned: events.length, oldestScanned: oldest };
}
// jobs: [{key, name, log, plan, daily, since, monthly, everyWeeks}] (jobs.js JOBS); sched: config/scheduler.json; slices: {job key: log slices};
// controlsView: controlsOverview with its history (withHistory); tuning: tuningSummary; live: what the running server
// knows now - {lock, current, queue, council, events} - each missing when not known (null lock = free).
function weekView({ jobs = [], sched = null, slices = {}, controlsView, tuning, live = {}, now = new Date() }) {
  const nowMs = now.getTime();
  const single = list(sched && sched.history).filter(ran);
  const byKey = Object.fromEntries(list(jobs).map((j) => [j.key, j]));
  // the lottery predictor, whose runs start the weekly plans (jobs.js: since 8 Nov 2026 the crypto run is the first
  // daily job; since 16 Nov 2026 a job per game, read here as one run a day - lotteryDays)
  const lot = lotteryOf(jobs);
  const history = lot ? lotteryDays(single, lot, brussels.dayOf(nowMs)) : single;
  const daily = lot ? lot.job : list(jobs).find((j) => j.key === 'predictor') || list(jobs).find((j) => j.daily) || null;
  if (lot) byKey[lot.job.key] = lot.job;
  const dailyKey = (key) => (lot && lot.keys.has(key) ? lot.job.key : key);
  const lineOf = (h) => (h.parts ? lotteryLine(h, lot, slices, single, history) : runLine(h, byKey[h.key], slices[h.key], history));
  const current = live.current !== undefined ? live.current : (sched && sched.current) || null;
  const queue = live.queue !== undefined ? live.queue : list(sched && sched.queue);
  const localRun = current && Number.isFinite(current.startedAt) ? { key: dailyKey(current.key), at: current.startedAt } : null;
  // a Sunday control on the DL360 runs beside this server's job: it is the weekend's running one when this server's is not
  const far = live.remoteCurrent && Number.isFinite(live.remoteCurrent.startedAt) ? { key: live.remoteCurrent.key, at: live.remoteCurrent.startedAt } : null;
  const weekendish = (r) => r && byKey[r.key] && byKey[r.key].plan;
  const currentRun = localRun && (weekendish(localRun) || !far) ? localRun : far || localRun;
  // the weekend: this Saturday's once anything of it has started, else the one before
  const weekendRuns = (sat) => history.filter((h) => inWeekend(h, byKey[h.key], sat)).sort((a, b) => a.at - b.at);
  let saturday = brussels.lastWeekday(nowMs, 6);
  let runs = weekendRuns(saturday);
  if (!runs.length && !(currentRun && inWeekend(currentRun, byKey[currentRun.key], saturday))) {
    saturday = brussels.addDays(saturday, -7);
    runs = weekendRuns(saturday);
  }
  const sunday = brussels.addDays(saturday, 1);
  const lines = runs.map(lineOf);
  // what a weekend runs: the daily job on Saturday and on Sunday, every job of the two weekly plans once - a job that
  // joined its plan later (jobs.js since, a day) only in the weekends whose Saturday is that day or later, so a step
  // added midweek does not stand as "no run" in the weekend before it existed
  // A monthly job (jobs.js monthly, the Q0 band since 1 Nov 2026) is expected only of the weekend whose plan day - its
  // plan's weekday, Sunday unless said - is day 1 to 7 of its month (from its since on); the others list it as not due,
  // with the day it runs next. So with the tuners, which run every four weeks since 26 Dec 2026 (jobs.js everyWeeks): the
  // Saturdays between are the retrain's alone, and a tuner that did not run on them is not due, never missing.
  const planDay = (j) => (PLAN_WEEKDAY[j.plan] === 6 ? saturday : sunday);
  const dueThisWeekend = (j) => runsOn(j, planDay(j));
  const planned = list(jobs).filter((j) => j.plan && !(j.since && saturday < j.since));
  const expected = [...(daily ? [{ key: daily.key, day: saturday }, { key: daily.key, day: sunday }] : []),
    ...planned.filter(dueThisWeekend).map((j) => ({ key: j.key }))];
  const notDue = planned.filter((j) => !dueThisWeekend(j)).map((j) => ({ key: j.key, monthly: Boolean(j.monthly), ...(j.everyWeeks ? { everyWeeks: j.everyWeeks.weeks } : {}), next: dueFrom(j, brussels.addDays(planDay(j), 1)) }));
  const missing = expected.filter((e) => !runs.some((h) => h.key === e.key && (!e.day || brussels.dayOf(h.at) === e.day)));
  const runningNow = currentRun && inWeekend(currentRun, byKey[currentRun.key], saturday) ? { key: currentRun.key, start: isoMs(currentRun.at) } : null;
  const isRunning = (e) => Boolean(runningNow) && runningNow.key === e.key && (!e.day || e.day === brussels.dayOf(currentRun.at));
  const over = lines.filter((l) => l.overUsual).sort((a, b) => (b.minutes - b.usual.max) - (a.minutes - a.usual.max))[0] || null;
  const starts = runs.map((h) => h.at);
  const ends = runs.map((h) => h.finishedAt).filter(Number.isFinite);
  const today = brussels.dayOf(nowMs);
  const todays = daily ? history.filter((h) => h.key === daily.key && brussels.dayOf(h.at) === today).sort((a, b) => a.at - b.at) : [];
  const mondayMs = brussels.instant(brussels.lastWeekday(nowMs, 1));
  const games = controlsView.groups.flatMap((grp) => grp.games);
  const gateOf = Object.fromEntries(list(tuning && tuning.byGame).map((g) => [g.game, g]));
  const ct = controlsView.tiles;
  return {
    builtAt: isoUtc(now.toISOString()), tz: brussels.TZ,
    // the report whose row tests Q0 shows (the Controls page's rankingAt)
    rankingAt: controlsView.rankingAt || null,
    weekend: { saturday, from: isoMs(brussels.instant(saturday)), until: isoMs(brussels.instant(brussels.addDays(saturday, 3), 9)) },
    tiles: {
      weekend: {
        runs: lines.length, ok: lines.filter((l) => l.result === 'ok').length, expected: expected.length,
        missing: missing.filter((e) => !isRunning(e)), running: runningNow,
        // the monthly and the four-weekly jobs this weekend does not run (not missing), with the day each runs next
        notDue,
        notOk: lines.filter((l) => l.result !== 'ok').map((l) => ({ key: l.key, result: l.result, note: l.note })),
        from: isoMs(starts.length ? Math.min(...starts) : NaN), to: isoMs(ends.length ? Math.max(...ends) : NaN),
        hours: starts.length && ends.length ? r2((Math.max(...ends) - Math.min(...starts)) / 3600000) : null,
        slowest: over ? { key: over.key, minutes: over.minutes, usual: over.usual } : null,
        newWarnings: lines.flatMap((l) => list(l.warnings).filter((w) => w.new).map((w) => ({ key: l.key, sig: w.sig, n: w.n }))),
      },
      today: {
        day: today, run: todays.length ? lineOf(todays[todays.length - 1]) : null,
        // key and name: the game whose run it is (a job per lottery game since 16 Nov 2026)
        running: current && daily && dailyKey(current.key) === daily.key
          ? { start: isoMs(current.startedAt), key: current.key, name: (lot && lot.byKey[current.key] ? lot.byKey[current.key].name : current.name) || null } : null,
      },
      tuners: tuning ? { weekend: tuning.weekend, cadence: tuning.cadence || null, ...tuning.tiles,
        // job: the scheduler job (a run's drawer finds its tuner's decisions); games and the margins for the Tuning card
        byTuner: tuning.byTuner.map((t) => ({ tuner: t.tuner, job: t.job, n: t.n, replaced: t.replaced, kept: t.kept, reverted: t.reverted, games: t.games,
          marginZero: t.marginZero, marginOneSe: t.marginOneSe, marginSeCounts: t.marginSeCounts, replacedUnder1Se: t.replacedUnder1Se })) } : null,
      q0: ct.q0, q2: ct.q2, fc: ct.fc, rows: ct.rows,
    },
    runs: lines,
    matrix: {
      columns: ['q0', 'q2', 'fc', 'rows', 'gates'],
      // Q2's power rule (controlRules.json): a record on fewer test windows than this reads "too few draws"
      fewWindows: controls.FEW_WINDOWS,
      games: games.map((g) => {
        const h = g.history || {};
        const gate = gateOf[g.game];
        return {
          game: g.game, group: groupOf(g.game), unit: g.unit, errors: g.errors,
          // Q0 (27 Oct 2026): the cell is the row test's - built from its summary whether or not a band exists, at the
          // report's time (the ranking it ran in); band: the NullControls records' times (at: the record the band comes
          // from, modes: each control's), only for what a NullControls run wrote - context, never the cell
          q0: { test: g.q0.test ? { method: g.q0.test.method, family: g.q0.test.family, minDraws: g.q0.test.minDraws, liveMax: g.q0.test.liveMax,
            under: g.q0.test.under, expected: g.q0.test.expected, holds: g.q0.test.holds, followed: g.q0.test.followed, stopped: g.q0.test.stopped,
            confirmed: g.q0.test.confirmed, notConfirmed: g.q0.test.notConfirmed } : null,
            error: g.q0.error, confirmedRows: g.q0.confirmed, followedRows: g.q0.followed, inTile: g.q0.inTile, ranking: g.q0.ranking,
            at: g.q0.test ? controlsView.rankingAt || null : null, band: g.q0.band ? { at: g.q0.band.at, modes: g.q0.band.modes } : null,
            bandUnreadable: g.q0.bandUnreadable, history: h.q0 || null },
          q2: g.q2 ? { status: g.q2.status, real: g.q2.real, threshold: g.q2.threshold, seeds: g.q2.seeds, windowsTest: g.q2.windowsTest, fewWindows: g.q2.fewWindows,
            minWindows: g.q2.minWindows, at: g.q2.at, history: h.q2 || null,
            // rule 7 (2026-12-30): the rule and the fair histories behind the threshold, so the cell can name them
            ...(g.q2.histories !== undefined ? { rule: g.q2.rule, histories: g.q2.histories } : {}) } : null,
          fc: g.fc ? { fits: g.fc.fits, inconclusive: g.fc.inconclusive, ignored: g.fc.ignored, failed: g.fc.failed, variants: g.fc.variants.length, at: g.fc.at, history: h.fc || null } : null,
          rows: g.rows ? { beat: g.rows.betterThanReference.length, scored: g.rows.rowsScored, reference: g.rows.reference, window: g.rows.window,
            referenceVsUniform: g.rows.referenceVsUniform ? g.rows.referenceVsUniform.verdict : null,
            referenceVsFrequency: g.rows.referenceVsFrequency ? g.rows.referenceVsFrequency.verdict : null, at: g.rows.at, history: h.rows || null } : null,
          gates: gate ? { replaced: gate.replaced, kept: gate.kept, reverted: gate.reverted, notThisWeekend: gate.notThisWeekend } : null,
        };
      }),
    },
    readings: controlsView.readings || null,
    since: {
      from: isoMs(mondayMs),
      predictorRuns: daily ? history.filter((h) => h.key === daily.key && h.at >= mondayMs).sort((a, b) => a.at - b.at).map(lineOf) : [],
      queue: list(queue).map((q) => ({ key: q.key, name: ((lot && lot.byKey[q.key]) || byKey[q.key] || {}).name || q.key, queuedAt: isoMs(q.queuedAt), manual: Boolean(q.manual) })),
      running: current ? { key: current.key, name: ((lot && lot.byKey[current.key]) || byKey[current.key] || {}).name || current.name || current.key, start: isoMs(current.startedAt) } : null,
      // null: not known here; {held: false}: free
      lock: live.lock === undefined ? null : (live.lock ? { held: true, pid: live.lock.pid, script: live.lock.script ? path.basename(String(live.lock.script)) : null, key: live.lock.key || null } : { held: false }),
      council: live.council === undefined ? null : live.council,
      signIns: signInsOf(live.events, mondayMs, nowMs - 7 * 86400000),
    },
  };
}

// --- routes ------------------------------------------------------------------------
// A promise's value, or a rejection after ms (the Council API's health probe must not hold a page).
const within = (promise, ms) => new Promise((resolve, reject) => {
  const timer = setTimeout(() => reject(new Error(`no answer within ${ms / 1000} s`)), ms);
  Promise.resolve(promise).then((v) => { clearTimeout(timer); resolve(v); }, (e) => { clearTimeout(timer); reject(e); });
});

// The guard: auth.middleware has already answered a signed-out /api request with its 401; this one turns away a
// signed-in reader who is not the administrator. Open access (no login configured) is the administrator.
function guard(req, res, next) {
  if (!req.user) return res.status(401).set('Cache-Control', 'no-store').json({ error: 'login required' });
  if (req.user.role !== 'admin') return res.status(403).set('Cache-Control', 'no-store').json({ error: 'admin only' });
  return next();
}

function install(app, options = {}) {
  const dirs = resolveDirs(options);
  const json = (res, body, status = 200) => { res.set('Cache-Control', 'no-store'); res.status(status).json(body); };
  // a route's body, or the JSON error that says why there is none; a build that throws is logged and answered 500
  const answer = (res, build) => {
    let body;
    try { body = build(); } catch (e) {
      console.error(`[${new Date().toISOString()}] admin.js:`, e);
      return json(res, { error: 'could not build this view' }, 500);
    }
    return body && body.error ? json(res, { error: body.error }, body.status || 404) : json(res, body);
  };
  const gameOf = (req) => (GAMES.includes(req.params.game) ? req.params.game : null);
  const scopeOf = (req) => (req.query.scope === undefined || req.query.scope === '' ? 'all' : String(req.query.scope));
  const report = () => readReport(dirs);
  // the names in each game's newest day file: the users' top five are the first five ranked rows among them
  const todayOf = (game) => rankings.namesToday(dirs.databaseDir, game);
  const todayAll = () => Object.fromEntries(GAMES.map((g) => [g, todayOf(g)]));
  const followsAll = () => Object.fromEntries(MARKET_GAMES.map((g) => [g, readFollows(dirs, g)]));
  const noReport = { error: 'no modelPerformance.json yet', status: 404 };
  const badRequest = (req) => {
    if (!gameOf(req)) return { error: 'unknown game', status: 404 };
    if (!SCOPES.includes(scopeOf(req))) return { error: 'scope is all or top', status: 400 };
    return null;
  };

  // the routes that wait on git or on the Council API's health probe; a failure is a 500, never an unhandled rejection
  const answerLater = (res, build) => Promise.resolve().then(build).then(
    (body) => (body && body.error ? json(res, { error: body.error }, body.status || 404) : json(res, body)),
    (e) => {
      console.error(`[${new Date().toISOString()}] admin.js:`, e);
      return json(res, { error: 'could not build this view' }, 500);
    });
  // the Controls page and its history: the records on disk read as a reading, against the stored readings
  const controlsWithHistory = () => {
    const inputs = readAll(dirs);
    return withHistory(controlsOverview(inputs, report()), weekReading(inputs, report()), loadReadings(dirs.readingsDir));
  };
  // this weekend's gate records with their attribution and their last weekends (git: cached per sha)
  const readTuning = async () => {
    const files = Object.fromEntries(GAMES.map((g) => [g, gates.readGates(dirs.root, g)]));
    const current = Object.fromEntries(GAMES.map((g) => [g, files[g] || {}]));
    let hist;
    try { hist = await gates.history(dirs.root, GAMES, current); } catch (e) {
      // the full message to the server log; the page gets a fixed phrase, never a path or a file excerpt
      console.error(`[${new Date().toISOString()}] admin.js: tuning history:`, e);
      hist = { weekends: [], newest: null, decisions: {}, carriers: {}, commits: 0, error: 'git history not available' };
    }
    const sched = readScheduler(dirs);
    const runs = list(sched && sched.history).filter(ran);
    return { records: tuningRecords(current, hist, runs), hist, runs, missing: GAMES.filter((g) => files[g] === null) };
  };
  // the job list, from jobs.js when the server passes it (options.jobs); the week has no runs without it
  // monthly: {since, weekday} - the job runs only on the first of its plan's weekday in the month (jobs.js monthly)
  const planWeekday = (plan) => { const p = options.jobs && options.jobs._internals && options.jobs._internals.PLANS && options.jobs._internals.PLANS[plan]; return p ? p.weekday : 0; };
  // with the one lottery job of before 16 Nov 2026 (jobs.js LEGACY_JOBS): its kept runs and its log are still read
  const jobList = () => [...list(options.jobs && options.jobs.JOBS), ...list(options.jobs && options.jobs.LEGACY_JOBS)].map((j) => ({ key: j.key, name: j.name, log: j.log, plan: j.plan || null, daily: Boolean(j.daily), since: j.since || null,
    group: j.group || null, game: j.game || null, legacy: Boolean(j.legacy),
    monthly: j.monthly ? { since: j.monthly.since || null, weekday: planWeekday(j.plan) } : null,
    everyWeeks: j.everyWeeks ? { weeks: j.everyWeeks.weeks, since: j.everyWeeks.since || null } : null }));
  const COUNCIL_WAIT_MS = 6000;   // services.js probes for up to 5 s
  // what the running server knows now: the lock, the running job and the queue (jobs.status), the Council API
  // (services.status, which probes its health), the audit events; each left out when its module was not passed
  const liveStatus = async () => {
    const out = {};
    if (options.jobs && typeof options.jobs.status === 'function') {
      try {
        const s = options.jobs.status();
        out.lock = s.lock || null;
        out.current = s.current ? { key: s.current.key, name: s.current.name, startedAt: s.current.startedAt } : null;
        // a Sunday control running on the DL360 (jobs.js, since 11 Nov 2026), beside this server's job
        out.remoteCurrent = s.remote && s.remote.current ? { key: s.remote.current.key, name: s.remote.current.name, startedAt: s.remote.current.startedAt } : null;
        out.queue = list(s.queue);
      } catch (e) { /* the schedule has not started yet: the scheduler file stands in */ }
    }
    if (options.services && typeof options.services.status === 'function') {
      try {
        const all = await within(options.services.status(), COUNCIL_WAIT_MS);
        const c = list(all).find((s) => s.key === 'councilApi') || null;
        out.council = c ? { name: c.name, status: c.status, healthy: c.healthy, summary: c.summary, since: isoMs(c.since), restarts: c.restarts,
          lastExit: c.lastExit ? { code: c.lastExit.code, signal: c.lastExit.signal, at: isoMs(c.lastExit.at) } : null, lastError: noPaths(c.lastError), checkedAt: isoUtc(new Date().toISOString()) } : null;
      } catch (e) { out.council = { error: noPaths(e.message), checkedAt: isoUtc(new Date().toISOString()) }; }
    }
    if (options.audit && typeof options.audit.recent === 'function') {
      try { out.events = options.audit.recent(1000); } catch (e) { /* no audit log here */ }
    }
    return out;
  };

  app.use('/api/admin', guard);
  app.get('/api/admin/controls', (req, res) => answer(res, controlsWithHistory));
  app.get('/api/admin/signals', (req, res) => answer(res, () => signalsView(dirs)));
  app.get('/api/admin/controls/:game', (req, res) => answer(res, () => {
    const game = gameOf(req);
    if (!game) return { error: 'unknown game', status: 404 };
    return controlsDrawer(game, readControls(dirs, game), report(), readRegimes(dirs, game));
  }));
  app.get('/api/admin/models', (req, res) => answer(res, () => (report() ? modelsSummary(report(), {}, { today: todayAll(), follows: followsAll() }) : noReport)));
  app.get('/api/admin/models/:game', (req, res) => answer(res, () => {
    const bad = badRequest(req);
    if (bad) return bad;
    if (!report()) return noReport;
    return modelsGame(report(), gameOf(req), scopeOf(req), {}, { today: todayOf(gameOf(req)), follows: readFollows(dirs, gameOf(req)), manual: manualRowsOf(dirs.root, gameOf(req)) })
      || { error: 'no ranking for this game yet', status: 404 };
  }));
  app.get('/api/admin/phase-shift', (req, res) => answer(res, () => (report() ? phaseShiftSummary(report(), todayAll()) : noReport)));
  app.get('/api/admin/phase-shift/:game', (req, res) => answer(res, () => {
    const bad = badRequest(req);
    if (bad) return bad;
    if (!report()) return noReport;
    return phaseShiftGame(report(), gameOf(req), scopeOf(req), todayOf(gameOf(req))) || { error: 'no phase-shift record for this game', status: 404 };
  }));
  // the "what if" of the Phase-shift page (phasewhatif.js, roadmap item 17, 24 Nov 2026): a lottery game's rows played
  // at their peak lag, in euro. It stays on this page: nothing else reads it.
  app.get('/api/admin/phase-shift/:game/what-if', (req, res) => answer(res, () => {
    const game = gameOf(req);
    if (!game) return { error: 'unknown game', status: 404 };
    return require('./phasewhatif').forGame(dirs, game) || { error: 'no what-if for this game: it is counted in euro on the lottery games only', status: 404 };
  }));
  app.get('/api/admin/randomness', (req, res) => answer(res, () => {
    if (!report()) return noReport;
    return randomnessSummary(report(), Object.fromEntries(GAMES.map((g) => [g, readControls(dirs, g).q2])));
  }));
  app.get('/api/admin/randomness/:game', (req, res) => answer(res, () => {
    const bad = badRequest(req);
    if (bad) return bad;
    if (!report()) return noReport;
    return randomnessGame(report(), gameOf(req), scopeOf(req), readControls(dirs, gameOf(req)).q2, todayOf(gameOf(req))) || { error: 'no randomness record for this game', status: 404 };
  }));
  app.get('/api/admin/tuning', (req, res) => answerLater(res, async () => {
    const t = await readTuning();
    return tuningSummary(t.records, t.hist, t.runs, t.missing, new Date(), jobList());
  }));
  app.get('/api/admin/tuning/:game', (req, res) => answerLater(res, async () => {
    const game = gameOf(req);
    if (!game) return { error: 'unknown game', status: 404 };
    const t = await readTuning();
    // no bestParams file (a game not tuned yet: the shares after their switch to Euronext, 2 Nov 2026, until the next
    // weekend's tuners write one) is a view with no rows that says so, not a 404
    return { ...tuningGame(t.records, game, t.hist), untuned: t.missing.includes(game) };
  }));
  app.get('/api/admin/week', (req, res) => answerLater(res, async () => {
    const [t, live] = await Promise.all([readTuning(), liveStatus()]);
    const jobs = jobList();
    return weekView({ jobs, sched: readScheduler(dirs), slices: Object.fromEntries(jobs.map((j) => [j.key, readSlices(dirs, j)])),
      controlsView: controlsWithHistory(), tuning: tuningSummary(t.records, t.hist, t.runs, t.missing, new Date(), jobList()), live });
  }));
  // Who held the top (standing.js, roadmap item 16, 23 Nov 2026): per lottery game the runs of the best model and of
  // the best combination over the saved rankings. Administrators only: the runs name rows outside a day's five.
  app.get('/api/admin/standing', (req, res) => answerLater(res, async () => {
    const hist = await require('./rankhistory').load(dirs.root, { cacheFile: options.rankCacheFile || path.join(__dirname, 'config', 'rankhistory-cache.json') });
    const standing = require('./standing');
    return { games: LOTTERY_GAMES.map((game) => { const st = standing.forGame(dirs, game, hist, report()); return { game, draws: st.draws, from: st.from, ...st.changes() }; }) };
  }));
  // the Workbench (workbench.js): the draws of every game, one draw, the market workbench. The point-in-time ranking
  // reads git at the checkout's root; its cache goes to the server's own gitignored config/ unless the caller names a file
  workbench.install(app, { dirs, answerLater, games: { GAMES, UNIT, groupOf },
    rankCacheFile: options.rankCacheFile || path.join(__dirname, 'config', 'rankhistory-cache.json') });
  // Admin › Parameters (params.js): one game's bestParams_<game>.json, one card per model, read-only
  require('./params').install(app, { root: dirs.root, answer });
  // anything else under /api/admin is a JSON 404, never a page
  app.use('/api/admin', (req, res) => json(res, { error: 'not found' }, 404));
}

module.exports = {
  GAMES, LOTTERY_GAMES, MARKET_GAMES, UNIT, isoUtc, resolveDirs, readControls, readRegimes, readAll, readReport,
  q0Of, q2Of, fcOf, rowsOf, controlsOverview, controlsDrawer, modelsSummary, modelsGame, followsOf, manualRowsOf, learningOf, phaseShiftSummary, phaseShiftGame,
  randomnessSummary, randomnessGame, signalsView, guard, install,
  READING_VERSION, PARTS, sundayOf, weekReading, loadReadings, stateOf, streakOf, historyOf, withHistory,
  slicesOf, readSlices, readScheduler, runLine, lotteryOf, lotteryDays, lotteryLine, weekView, tuningRecords, tuningSummary, tuningGame,
  // shared with system.js (the Jobs page): the same run lines, usual durations, path cutting and probe timeout
  noPaths, usualOf, ran, within, isoMs, SLICE_MATCH_MS, nearestAt, PLAN_WEEKDAY, runsOn, dueFrom, tuningCadence,
};
