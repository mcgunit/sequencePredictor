// ranking.js - which model rows a reader sees, and in which order (3 Oct 2026, the decision; 21 Oct 2026:
// a user sees the top five rows only, the administrator every row with an All / Top switch).
//
// One ranking for every page that says "the top models": the History ranking in
// data/database/modelPerformance.json (Helpers.generate_model_performance_report), in its own order - the
// established rows by the game's metric, the rows with fewer scored draws than the ranking minimum after them. A
// lottery game ranked on the live record (games[g].rankedOn 'live', 27 Oct 2026: only the tickets saved before each
// draw's sales close count) is in that order already; its metric's words say so (metricTextOf).
// admin.js (the admin JSON), workbench.js and lottery.js (the users' Lottery and Home) all read it from here, so they
// never name a different top five.
'use strict';

const fs = require('fs');
const path = require('path');

const TOP_MODELS_SHOWN = 5;
const REPORT_FILE = 'modelPerformance.json';
// the metric a game's ranking reads, in words
const METRIC_TEXT = { profit_bound: 'capped profit per bet (lower bound)', profit_per_bet: 'profit per bet', avg_hits: 'average hits' };

// What a game's ranking reads, in words - with the live record's rule when it ranks on it
const LIVE_TEXT = ' over the tickets saved before each draw\'s sales close';
const metricTextOf = (metric, rankedOn) => (METRIC_TEXT[metric] || METRIC_TEXT.avg_hits) + (rankedOn === 'live' ? LIVE_TEXT : '');

// The ranking of one game in a parsed report: {names (in order), metric (in words)}, or null when the game has none.
function rankingOf(report, game) {
  const info = report && report.games && report.games[game];
  if (!info || !Array.isArray(info.models) || !info.models.length) return null;
  return { names: info.models.map((m) => String(m.name)), metric: metricTextOf(info.metric, info.rankedOn) };
}

// The first n names of a ranking - the users' top five. With `present` (the names a day's table has), the first n
// of those: a ranked row can be missing from a day.
// A model's variant row ("<row> · Sampled" / "<row> · Memorise", src/RowVariants.py, 8 Nov 2026): admin only, never
// in a top five (the report ranks them last as well).
const VARIANT_ROW = / · (Sampled|Memorise)$/;
const isVariantRow = (name) => VARIANT_ROW.test(String(name));

function topNames(ranking, n = TOP_MODELS_SHOWN, present = null) {
  if (!ranking || !Array.isArray(ranking.names)) return [];
  const names = (Array.isArray(present) ? ranking.names.filter((name) => present.includes(name)) : ranking.names)
    .filter((name) => !isVariantRow(name));
  return names.slice(0, n);
}

// The report, parsed once per change of the file (it is about 1.5 MB, and several cards and routes read it per
// request). Keyed by the file's modification time and size; null when it is missing. Helpers.py rewrites it in
// place, so a read can catch it half written: a file that does not parse keeps the last good report (and is read
// again on its next change), so a user's top-five filter never drops to "no ranking" mid-write. Callers must not
// change the object they get: the next caller gets the same one.
const reportCache = new Map();   // file -> {stamp, report}
function loadReport(databaseDir) {
  const file = path.join(databaseDir, REPORT_FILE);
  let stamp;
  try { const s = fs.statSync(file); stamp = `${s.mtimeMs}:${s.size}`; } catch (e) { reportCache.delete(file); return null; }
  const hit = reportCache.get(file);
  if (hit && hit.stamp === stamp) return hit.report;
  let report = null;
  try { report = JSON.parse(fs.readFileSync(file, 'utf-8')); } catch (e) { report = hit ? hit.report : null; }
  reportCache.set(file, { stamp, report });
  return report;
}

// The ranking of one game as stored under databaseDir (data/database).
function rankingFor(databaseDir, game) {
  return rankingOf(loadReport(databaseDir), game);
}

// The names in a game's newest day file (data/database/<game>/YYYY-M-D.json, the newest date first): the
// next-prediction table the Lottery shows today. Read once per change of that file; null
// when the game has no day file (or it cannot be read).
const todayCache = new Map();   // file -> {stamp, names}
const dayNumber = (file) => {
  const m = /^(\d{4})-(\d{1,2})-(\d{1,2})\.json$/.exec(file);
  return m ? Number(m[1]) * 10000 + Number(m[2]) * 100 + Number(m[3]) : null;
};
function namesToday(databaseDir, game) {
  let files = [];
  try { files = fs.readdirSync(path.join(databaseDir, game)).filter((f) => dayNumber(f) !== null); } catch (e) { return null; }
  if (!files.length) return null;
  const file = path.join(databaseDir, game, files.sort((a, b) => dayNumber(b) - dayNumber(a))[0]);
  let stamp;
  try { const s = fs.statSync(file); stamp = `${s.mtimeMs}:${s.size}`; } catch (e) { return null; }
  const hit = todayCache.get(file);
  if (hit && hit.stamp === stamp) return hit.names;
  let names = null;
  try {
    const day = JSON.parse(fs.readFileSync(file, 'utf-8'));
    names = [...new Set((Array.isArray(day.newPrediction) ? day.newPrediction : []).map((m) => (m && m.name) || 'not known'))];
  } catch (e) { names = null; }
  todayCache.set(file, { stamp, names });
  return names;
}

// The users' top five of a game today: the first five ranked names that are in the newest day's table - the rows
// the Lottery shows a user (the topNames rule). A ranked row missing from today's table
// is passed over and the sixth comes in; without a day file it is the first five of the ranking.
function usersTop(report, game, present) {
  return topNames(rankingOf(report, game), TOP_MODELS_SHOWN, Array.isArray(present) ? present : null);
}

// The best model of a game's report entry, as Home names it (lottery.summaryOf) and standing.js counts it.
//
// On a common window (decision of 22 Dec 2026): among the rows with at least the ranking's minimum N of live draws,
// the one with the highest total profit over its own newest N live draws - the highest average hits over them where
// no row has a money figure there. Until then the total over each row's whole live record decided, and in a game
// that loses money per bet that mostly measured how few draws a row had played: the shortest record won (Spearman of
// live draws against total profit -0.62 to -0.88 over the seven games on production, 22 Dec 2026). Equal totals -
// usual on N draws of a jackpot game - go to the row ranked higher in the History ranking, then by name.
//
// A row that stopped playing is not compared (2026-12-23): its newest N live draws end before the window of the rows
// still playing begins, so they share no draw - and a retired row's window never moves again, one good stretch in it
// would keep the title for good (Pick3 on production: three rows whose last ticket was for 2 Jul 2026).
//
// windowOf(name, liveDraws, N) -> {draws, profit, hits, from, to} | null: a row's newest N live draws as of this report. The
// report holds no per-draw figures, so standing.js rebuilds them from the day files and the live record
// (standing.recordOf). A row without a window is left out of the comparison.
//
// {name, value, draws, total, window, money, minDraws}, or null. value: the figure the rows were compared on; draws
// and total: the row's whole live record (total profit, or average hits without money); window: N, or null when the
// comparison was on the whole record - a caller with the report alone (no windowOf: rankhistory.js's saved versions,
// which keep the name the rule of their day gave), or no row with a window (no live record on disk). A report saved
// before the live record (27 Oct 2026) has no live figures: its best model is the first ranked row with enough
// draws, without a value.
const numOf = (v) => (typeof v === 'number' && Number.isFinite(v) ? v : null);
// The best of [{name, order (its place in the ranking), window}]: {name, value, money}, or null. money: a row has a
// profit in its window - the rows without one are then left out, as a row without bets always was.
function bestInWindow(candidates) {
  const all = (Array.isArray(candidates) ? candidates : []).filter((c) => c && c.window && numOf(c.window.draws) > 0);
  // the newest draw any window reaches, and the first draw of the longest window that reaches it; a window without its
  // draws' dates is always compared
  const newest = all.reduce((day, c) => (c.window.to && (day === null || c.window.to > day) ? c.window.to : day), null);
  const begins = all.reduce((day, c) => (newest !== null && c.window.to === newest && (day === null || c.window.from < day) ? c.window.from : day), null);
  const rows = all.filter((c) => begins === null || !c.window.to || c.window.to >= begins);
  const money = rows.some((c) => numOf(c.window.profit) !== null);
  const value = (c) => (money ? numOf(c.window.profit) : (numOf(c.window.hits) === null ? null : c.window.hits / c.window.draws));
  const ranked = rows.filter((c) => value(c) !== null)
    .sort((a, b) => value(b) - value(a) || (numOf(a.order) ?? Infinity) - (numOf(b.order) ?? Infinity) || String(a.name).localeCompare(String(b.name)));
  return ranked.length ? { name: String(ranked[0].name), value: value(ranked[0]), money } : null;
}
function bestOf(info, windowOf = null) {
  if (!info || !Array.isArray(info.models)) return null;
  const minDraws = numOf((info.live && info.live.minDrawsForRanking) ?? info.minDrawsForRanking) || 1;
  // a variant row ("· Sampled", "· Memorise") is administrators only and never the best model (24 Nov 2026)
  const rows = info.models.map((m, order) => ({ m, order })).filter(({ m }) => m && m.live && !isVariantRow(m.name) && numOf(m.live.draws) >= minDraws);
  if (typeof windowOf === 'function') {
    const candidates = rows.map(({ m, order }) => ({ name: String(m.name), order, m, window: windowOf(String(m.name), numOf(m.live.draws), minDraws) }))
      .filter((c) => c.window && c.window.draws === minDraws);
    const best = bestInWindow(candidates);
    if (best) {
      const row = candidates.find((c) => c.name === best.name).m;
      return { name: best.name, value: best.value, draws: numOf(row.live.draws), total: best.money ? numOf(row.live.profit_total) : numOf(row.live.avg_hits),
        window: minDraws, money: best.money, minDraws };
    }
  }
  const money = rows.some(({ m }) => numOf(m.live.profit_total) !== null);
  const value = (m) => (money ? numOf(m.live.profit_total) : numOf(m.live.avg_hits));
  const ranked = rows.map(({ m }) => m).filter((m) => value(m) !== null).sort((a, b) => value(b) - value(a) || String(a.name).localeCompare(String(b.name)));
  if (ranked.length) return { name: String(ranked[0].name), value: value(ranked[0]), draws: numOf(ranked[0].live.draws), total: value(ranked[0]), window: null, money, minDraws };
  if (info.rankedOn === 'live') return null;
  const first = info.models.find((m) => m && m.name !== undefined && m.name !== null && !isVariantRow(m.name) && (numOf(m.draws) || 0) >= minDraws);
  return first ? { name: String(first.name), value: null, draws: numOf(first.draws), total: null, window: null, money, minDraws } : null;
}
// The best combination's members of a report entry, or null
function comboOf(info) {
  const best = info && info.combinations && info.combinations.best;
  const members = best && Array.isArray(best.members) ? best.members.map(String) : [];
  return members.length ? members : null;
}

module.exports = { bestOf, bestInWindow, comboOf, isVariantRow, TOP_MODELS_SHOWN, METRIC_TEXT, metricTextOf, rankingOf, topNames, loadReport, rankingFor, namesToday, usersTop };
