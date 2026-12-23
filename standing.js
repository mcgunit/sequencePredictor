'use strict';
// How long the best model, the top 5 and the best combination have held their place (roadmap item 16, 23 Nov 2026).
// The saved rankings are read (rankhistory.js: one version per run, in git since 25 Aug 2026) and counted.
//
//   a draw's standing   the ranking saved before the draw (rankhistory's cut-off: no hindsight): its best model, the
//                       five rows the pages showed for that draw (rankhistory topAt: the first five ranked rows that
//                       had a ticket on it - 22 Dec 2026; until then the ranking's first five, ticket or not, which
//                       differed from the pages on 59 of 119 Pick3 draws), its best combination. A draw without a
//                       saved ranking before it is not counted, nor is a draw without any ticket: nobody held a
//                       place on it and nobody lost one (the note says how many were left out).
//   the best model      rankings.bestOf's rule, one rule over every draw (22 Dec 2026): the highest total over each
//                       eligible row's newest N live draws, as the record stood in the ranking saved before the draw
//                       (the rows and their live draws are that version's; the draws themselves are scored here from
//                       the day files and the live record, recordOf). SERIES BREAK: the counts shown until 22 Dec
//                       2026 were on the whole-record total; "best model for N draws in a row" and its runs are
//                       recounted on the new rule, not continued. A ranking saved before the live record (27 Oct
//                       2026), or a game whose live record is not on disk, keeps the name saved with that ranking.
//   the coming draw     today's report: the best model, the five rows the pages show, the best combination. It is
//                       the last draw of every count.
//   in a row            the draws up to and including the coming one over which the place was held without a
//                       break; `since` is the first of them.
//   the score           the share of the counted draws on which the place was held, in percent.
//   a combination       the same one when its members are the same, in any order.
//   the changes         the best model's and the best combination's runs, newest first: who held the place over
//                       which draws.
const fs = require('fs');
const path = require('path');
const draws = require('./draws');
const rankings = require('./ranking');
const workbench = require('./workbench');

const CHANGES_SHOWN = 8;
const NOT_TRACKED = 'not tracked yet';
const key = (members) => (Array.isArray(members) && members.length ? members.map(String).slice().sort().join('\u0001') : null);
const drawWord = (n) => (n === 1 ? 'draw' : 'draws');
const stampOf = (file) => { try { const s = fs.statSync(file); return `${s.mtimeMs}:${s.size}`; } catch (e) { return 'missing'; } };
const round2 = (x) => Math.round(x * 100) / 100;
// the names of a draw's table, as the pages take them (lottery.js namesOf)
const namesOf = (rows) => [...new Set((Array.isArray(rows) ? rows : []).filter((m) => m && typeof m === 'object' && Array.isArray(m.predictions)).map((m) => m.name || 'not known'))];

// The live record of a game, row by row: Map name -> [{date, profit, hits, bets}], oldest draw first - each scored draw on which
// the row's ticket was saved before the sales close, a ticket rewritten after the draw as it stood at the close
// (workbench.drawLiveness over data/database/lotteryLiveness.json), scored as the report books it (draws.recordScore).
// The report keeps each row's totals only; this is the same record per draw (22 Dec 2026: every row's live draws and
// total profit agree with production's report on all seven games, and a row's first k entries give its totals in
// every report saved since 27 Oct 2026 that counted k live draws for it - under today's prize rules). null when the
// game's live record was never judged (no liveness file): then no window can be read.
function recordOf(dirs, game, files) {
  const live = workbench.livenessOf(dirs, game);
  if (!live) return null;
  const dir = path.join(dirs.databaseDir, game);
  const prizes = draws.prizesOf(dirs.databaseDir, game);
  const record = new Map();
  files.forEach((f) => {
    const day = workbench.readDay(path.join(dir, f.file));
    if (!day || !day.realResult.length) return;
    const split = draws.splitRealResult(day.realResult, game);
    const prize = draws.prizeOfDraw(prizes, f.date);
    const marks = workbench.drawLiveness(live, f.date, day.currentPrediction);
    day.currentPrediction.forEach((m, i) => {
      // as the report: a row with a name and a first ticket; a late, duplicate or unchecked row is not in the record
      if (!m.name || !Array.isArray(m.predictions[0]) || !m.predictions[0].length) return;
      const mark = marks[i];
      if (mark && mark.status !== 'recovered') return;
      const predictions = mark ? (mark.ticket && Array.isArray(mark.ticket.predictions) ? mark.ticket.predictions : []) : m.predictions;
      if (!Array.isArray(predictions[0]) || !predictions[0].length) return;
      const s = draws.recordScore(game, predictions, day.realResult, split, prize);
      if (!record.has(m.name)) record.set(m.name, []);
      record.get(m.name).push({ date: f.date, profit: s.profit, hits: s.hits, bets: s.bets });
    });
  });
  return record;
}
// A row's newest n live draws as of a report that counted k live draws for it: {draws, profit, hits, bets, from, to}, or
// null when the record on disk does not reach k (rankings.bestOf's windowOf). profit null: no bet in the window; from,
// to: its first and last draw, which tell bestInWindow a row that stopped playing (2026-12-23).
const windowIn = (record) => (name, k, n) => {
  const s = record ? record.get(name) : null;
  if (!s || !Number.isInteger(k) || !Number.isInteger(n) || n < 1 || k < n || s.length < k) return null;
  let profit = null; let hits = 0; let bets = 0;
  for (let i = k - n; i < k; i += 1) { if (s[i].profit !== null) profit = (profit === null ? 0 : profit) + s[i].profit; hits += s[i].hits; bets += s[i].bets; }
  return { draws: n, profit: profit === null ? null : round2(profit), hits, bets, from: s[k - n].date, to: s[k - 1].date };
};
// the best model of a saved ranking by the window rule; the name saved with it where the rule cannot be read
function bestAt(at, windowOf) {
  if (at.rankedOn !== 'live' || !windowOf) return at.best || null;
  const n = at.minDraws || 1;
  const candidates = at.names.map((name, order) => ({ name, order, k: at.draws[order] })).filter((c) => !rankings.isVariantRow(c.name) && c.k >= n)
    .map((c) => ({ ...c, window: windowOf(c.name, c.k, n) })).filter((c) => c.window);
  const best = rankings.bestInWindow(candidates);
  return best ? best.name : (at.best || null);
}

// The past draws of a game, read once per change of their sources (the ranking history, every day file, the live
// record's file, the prize tables): {past: the standings oldest first, noTickets: the draws left out for having no
// ticket, windowOf}
const pastMemo = new Map();   // game folder -> {hist, stamp, value}
function pastOf(dirs, game, hist) {
  const dir = path.join(dirs.databaseDir, game);
  const files = workbench.dayFilesOf(dir).slice().reverse();
  const stamp = [stampOf(path.join(dirs.databaseDir, workbench.LIVENESS_FILE)), draws.prizeStamp(dirs.databaseDir, game), ...files.map((f) => `${f.file}@${stampOf(path.join(dir, f.file))}`)].join('|');
  const hit = pastMemo.get(dir);
  if (hit && hit.hist === hist && hit.stamp === stamp) return hit.value;
  const windowOf = windowIn(recordOf(dirs, game, files));
  const past = [];
  let noTickets = 0;
  files.forEach((f) => {
    const cutoff = hist.cutoffOf(game, f.date);
    const at = hist.rankingAt(game, cutoff === null ? NaN : cutoff);
    if (at.none) return;
    const day = workbench.readDay(path.join(dir, f.file));
    const present = namesOf(day ? day.currentPrediction : []);
    if (!present.length) { noTickets += 1; return; }
    past.push({ date: f.date, best: bestAt(at, windowOf), top: new Set(hist.topAt(game, f.date, present).top || []), combo: key(at.combo), members: at.combo || [] });
  });
  const value = { past, noTickets, windowOf };
  pastMemo.set(dir, { hist, stamp, value });
  return value;
}

// The standings of a game, oldest first, the coming draw last: [{date, best, top: Set, combo}]
function statesOf(dirs, game, hist, report, tops = null) {
  const { past, windowOf } = pastOf(dirs, game, hist);
  const states = past.slice();
  const info = report && report.games ? report.games[game] : null;
  if (info) {
    const best = rankings.bestOf(info, windowOf);
    const members = rankings.comboOf(info) || [];
    states.push({ date: null, best: best ? best.name : null, top: new Set(Array.isArray(tops) ? tops.map(String) : rankings.usersTop(report, game, null)), combo: key(members), members });
  }
  return states;
}
function measure(states, holds, place) {
  if (!states.length || !holds(states[states.length - 1])) return { state: 'none', brief: NOT_TRACKED, text: NOT_TRACKED };
  let streak = 0;
  for (let i = states.length - 1; i >= 0 && holds(states[i]); i -= 1) streak += 1;
  const total = states.filter(holds).length;
  const first = states[states.length - streak];
  const since = first.date;   // null: the coming draw is the first
  const score = Math.round((total / states.length) * 100);
  const sinceText = since ? ` (since the draw of ${since})` : '';
  return {
    state: 'tracked', streak, total, of: states.length, since, score, from: states[0].date,
    brief: `${score}% of ${states.length} draws, ${streak} in a row`,
    text: `${place} for ${streak} ${drawWord(streak)} in a row${sinceText}; in that place on ${total} of the ${states.length} draws checked (${score}%)`,
  };
}
// the runs of one place, newest first: [{name | members, from, to, draws}]; to null = up to the coming draw
function changesOf(states, of, label) {
  const runs = [];
  states.forEach((s) => {
    const k = of(s);
    const last = runs[runs.length - 1];
    if (last && last.k === k) { last.to = s.date; last.draws += 1; return; }
    runs.push({ k, ...label(s), from: s.date, to: s.date, draws: 1 });
  });
  return runs.filter((r) => r.k !== null).reverse().slice(0, CHANGES_SHOWN).map(({ k, ...r }) => r);
}

// One game's reader. tops: the names of the five rows the pages show for the coming draw (the ranking's first five without).
// windowOf: a row's newest N live draws (rankings.bestOf's second argument), so lottery.summaryOf names the best model
// this reader counts. noTickets: the draws left out of every count for having no ticket.
function forGame(dirs, game, hist, report, tops = null) {
  const { noTickets, windowOf } = pastOf(dirs, game, hist);
  const states = statesOf(dirs, game, hist, report, tops);
  return {
    draws: states.length, from: states.length ? states[0].date : null, noTickets, windowOf,
    // what the counts are, once per game (the tooltip of every line)
    note: `Counted over the rankings saved before each draw${states.length && states[0].date ? ` since ${states[0].date}` : ''}, the coming draw included`
      + `${noTickets ? `; ${noTickets} ${drawWord(noTickets)} without tickets left out` : ''}. Top ${rankings.TOP_MODELS_SHOWN}: the rows the pages showed for that draw. `
      + 'Score: the share of those draws in this place. It says nothing about the next draw.',
    best: (name) => measure(states, (s) => s.best === String(name), 'best model'),
    top: (name) => measure(states, (s) => s.top.has(String(name)), `in the top ${rankings.TOP_MODELS_SHOWN}`),
    combination: (members) => { const k = key(members); return measure(states, (s) => k !== null && s.combo === k, 'best combination'); },
    changes: () => ({
      best: changesOf(states, (s) => s.best, (s) => ({ name: s.best })),
      combination: changesOf(states, (s) => s.combo, (s) => ({ members: s.members })),
    }),
  };
}

module.exports = { NOT_TRACKED, CHANGES_SHOWN, recordOf, windowIn, statesOf, measure, changesOf, forGame };
