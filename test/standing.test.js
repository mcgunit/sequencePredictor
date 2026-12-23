'use strict';
// standing.js (roadmap item 16, 23 Nov 2026): how long the best model, the top 5 and the best combination have held
// their place, counted over the rankings saved before each draw and today's report for the coming draw.
// 22 Dec 2026: the top 5 of a past draw is the five the pages showed (the ranked rows that had a ticket), a draw
// without any ticket is left out, and the best model is named on a common window (each row's newest N live draws).
//   node test/standing.test.js
const fs = require('fs');
const os = require('os');
const path = require('path');
const lottery = require('../lottery');
const rankhistory = require('../rankhistory');
const rankings = require('../ranking');
const standing = require('../standing');

let checks = 0;
function ok(cond, what) { checks += 1; if (!cond) { console.error(`FAILED: ${what}`); process.exit(1); } }

const root = fs.mkdtempSync(path.join(os.tmpdir(), 'standing-'));
try {
  const dirs = { root, databaseDir: path.join(root, 'data', 'database') };
  const dir = path.join(dirs.databaseDir, 'lotto');
  fs.mkdirSync(dir, { recursive: true });
  const six = ['A', 'B', 'C', 'D', 'E', 'F'];
  const days = ['2026-11-04', '2026-11-07', '2026-11-11', '2026-11-14', '2026-11-18'];
  // every row has a ticket on every draw, but B on 11 Nov: the pages showed A, C, D, E and F that day
  const table = (names) => JSON.stringify({ realResult: [1, 2, 3, 4, 5, 6, 7], currentPrediction: names.map((name) => ({ name, predictions: [[1, 2, 3, 40, 41, 42]] })) });
  days.forEach((d) => fs.writeFileSync(path.join(dir, `${d}.json`), table(d === '2026-11-11' ? six.filter((n) => n !== 'B') : six)));
  // a draw nobody had a ticket for (production: Keno 4 Dec 2026, Joker+ 17 Nov 2026): left out of every count
  fs.writeFileSync(path.join(dir, '2026-11-21.json'), JSON.stringify({ realResult: [1, 2, 3, 4, 5, 6, 7], currentPrediction: [] }));
  // a report entry: models in ranking order, each with its live profit; the best combination's members
  const info = (order, profits, members) => ({ metric: 'profit_bound', rankedOn: 'live', live: { minDrawsForRanking: 2 },
    models: order.map((name) => ({ name, live: { draws: 5, profit_total: profits[name] ?? -5, profit_bound: 0 } })),
    combinations: members ? { best: { members } } : undefined });
  // the version saved on the morning of each draw; none before the first draw (it is not counted)
  const saved = (day, game, entry) => {
    const reduced = rankhistory.reduce(JSON.stringify({ generatedAt: `${day}T06:00:00`, games: { [game]: entry } }));
    return { sha: `${game}-${day}`, at: Date.parse(`${day}T06:30:00Z`), generatedAt: reduced.generatedAt, games: reduced.games };
  };
  const version = (day, order, profits, members) => saved(day, 'lotto', info(order, profits, members));
  const hist = rankhistory.makeHistory([
    version('2026-11-07', six, { A: 3 }, ['A', 'B']),
    version('2026-11-11', six, { B: 4 }, ['B', 'A']),                       // the same combination, another order
    version('2026-11-14', ['F', 'A', 'B', 'C', 'D', 'E'], { A: 3 }, ['A', 'C']),
    version('2026-11-18', ['F', 'A', 'B', 'C', 'D', 'E'], { A: 6 }, ['A', 'C']),
  ]);
  const reduced = hist.rankingAt('lotto', Date.parse('2026-11-11T13:00:00Z'));
  ok(reduced.best === 'B' && reduced.combo.join() === 'A,B', `a saved ranking keeps its best model and its combination, sorted: ${JSON.stringify([reduced.best, reduced.combo])}`);
  const report = { games: { lotto: info(six, { A: 7 }, ['C', 'A']) } };
  const st = standing.forGame(dirs, 'lotto', hist, report);
  // counted: 7, 11, 14, 18 Nov and the coming draw; 4 Nov has no ranking saved before it, 21 Nov no ticket
  ok(st.draws === 5 && st.from === '2026-11-07' && st.noTickets === 1, `the draws counted: ${st.draws} from ${st.from}, ${st.noTickets} without tickets left out`);
  ok(/; 1 draw without tickets left out\. /.test(st.note) && /the rows the pages showed for that draw/.test(st.note), `the note says what was left out: ${st.note}`);
  // this game has no live record on disk: the best model of a past draw is the name saved with its ranking
  const a = st.best('A');
  ok(a.state === 'tracked' && a.streak === 3 && a.total === 4 && a.of === 5 && a.since === '2026-11-14' && a.score === 80, `the best model: ${JSON.stringify(a)}`);
  ok(a.text === 'best model for 3 draws in a row (since the draw of 2026-11-14); in that place on 4 of the 5 draws checked (80%)' && a.brief === '80% of 5 draws, 3 in a row', a.text);
  ok(st.best('B').state === 'none' && st.best('B').text === standing.NOT_TRACKED, 'a row that is not the best today has no count');
  const e = st.top('E');
  ok(e.streak === 1 && e.total === 3 && e.since === null && e.score === 60 && /^in the top 5 for 1 draw in a row; in that place on 3 of the 5 /.test(e.text), `back in the top 5 today: ${JSON.stringify(e)}`);
  ok(st.top('F').state === 'none' && st.top('A').streak === 5 && st.top('A').score === 100, 'the top 5: the five of each saved ranking');
  // the five the pages showed (22 Dec 2026): B had no ticket on 11 Nov, so it lost its place that draw and F, ranked
  // sixth, was shown instead - the ranking's raw first five counted B on all five draws and F on two
  const b = st.top('B');
  ok(b.streak === 3 && b.total === 4 && b.since === '2026-11-14' && b.score === 80, `a ranked row without a ticket holds no place that draw: ${JSON.stringify(b)}`);
  const c = st.combination(['C', 'A']);
  ok(c.streak === 3 && c.total === 3 && c.since === '2026-11-14' && st.combination(['A', 'B']).state === 'none', `a combination is its members in any order: ${JSON.stringify(c)}`);
  const ch = st.changes();
  ok(ch.best.length === 3 && ch.best[0].name === 'A' && ch.best[0].from === '2026-11-14' && ch.best[0].to === null && ch.best[0].draws === 3
    && ch.best[1].name === 'B' && ch.best[1].draws === 1 && ch.best[2].name === 'A' && ch.best[2].from === '2026-11-07', `the best model's runs, newest first: ${JSON.stringify(ch.best)}`);
  ok(ch.combination.length === 2 && ch.combination[1].draws === 2 && ch.combination[1].members.join() === 'A,B' && ch.combination[1].to === '2026-11-11', `the combination's runs: ${JSON.stringify(ch.combination)}`);
  // the five the page shows today count for the coming draw, when given; F was also shown on 11 Nov (in B's place)
  const shown = standing.forGame(dirs, 'lotto', hist, report, ['F', 'A', 'B', 'C', 'D']).top('F');
  ok(shown.streak === 4 && shown.total === 4 && shown.since === '2026-11-11', `the rows shown decide every draw: ${JSON.stringify(shown)}`);
  // no saved ranking at all: today's report alone; no report: nothing
  const bare = standing.forGame(dirs, 'lotto', rankhistory.makeHistory([]), report);
  ok(bare.draws === 1 && bare.best('A').streak === 1 && bare.best('A').since === null && bare.noTickets === 0 && !/left out/.test(bare.note), 'without a saved ranking the coming draw is the only one');
  ok(standing.forGame(dirs, 'lotto', hist, null).draws === 4 && standing.forGame(dirs, 'keno', hist, null).best('A').state === 'none', 'no report, no game: no count');
  // a report saved before the live record: the first ranked row with enough draws is its best model
  const old = rankings.bestOf({ minDrawsForRanking: 3, models: [{ name: 'X', draws: 2 }, { name: 'Y · Sampled', draws: 9 }, { name: 'Z', draws: 9 }] });
  ok(old && old.name === 'Z' && rankings.bestOf({ rankedOn: 'live', models: [{ name: 'X', draws: 9 }] }) === null && rankings.comboOf({}) === null, 'the best model of an old report');
  const variant = rankings.bestOf({ rankedOn: 'live', live: { minDrawsForRanking: 1 }, models: [{ name: 'X · Memorise', live: { draws: 9, profit_total: 50 } }, { name: 'Y', live: { draws: 9, profit_total: 2 } }] });
  ok(variant && variant.name === 'Y', 'a variant row is never the best model');

  // --- the best model on a common window (22 Dec 2026) ------------------------------------------------------------
  // Pick3, seven draws, the minimum N = 2. Old Model has a ticket on all seven: 2 to 5 Nov lose 4 EUR each, 6 and 7
  // Nov 3 (the last digit), 8 Nov 4. New Model's live record starts on 6 Nov (its 5 Nov ticket was added after the
  // close): 4, 4 and 3 EUR lost. On the whole record the row that played least loses least - New Model at -11
  // against -26 - which is what the total measured until 22 Dec 2026.
  const p3 = path.join(dirs.databaseDir, 'pick3');
  fs.mkdirSync(p3, { recursive: true });
  const LOSE = [7, 8, 9]; const LAST = [4, 5, 3];   // against 1-2-3: nothing (-4), the last digit (+1 - 4 = -3)
  const tickets = {
    '2026-11-02': { 'Old Model': LOSE }, '2026-11-03': { 'Old Model': [1, 2, 3] }, '2026-11-04': { 'Old Model': LOSE },
    '2026-11-05': { 'Old Model': LOSE, 'New Model': [1, 2, 3] },
    '2026-11-06': { 'Old Model': LAST, 'New Model': LOSE }, '2026-11-07': { 'Old Model': LAST, 'New Model': LOSE },
    '2026-11-08': { 'Old Model': LOSE, 'New Model': LAST },
  };
  Object.entries(tickets).forEach(([d, rows]) => fs.writeFileSync(path.join(p3, `${d}.json`),
    JSON.stringify({ realResult: [1, 2, 3], currentPrediction: Object.entries(rows).map(([name, t]) => ({ name, predictions: [t] })) })));
  // the live record: Old Model's 3 Nov ticket was rewritten after the draw (a straight as stored; the ticket that stood
  // at the close lost), New Model's 5 Nov ticket (a straight too) was added after the close
  fs.writeFileSync(path.join(dirs.databaseDir, 'lotteryLiveness.json'), JSON.stringify({ games: { pick3: { checked: 'stamp+git', draws: {
    '2026-11-03': { close: '2026-11-03T18:00:00Z', recovered: { commit: 'abc', rows: { 'Old Model': { predictions: [LOSE], multiPick: null } } } },
    '2026-11-05': { close: '2026-11-05T18:00:00Z', late: ['New Model'], lateReason: 'row added after the close' },
  } } } }));
  const files = Object.keys(tickets).map((d) => ({ file: `${d}.json`, date: d }));
  const record = standing.recordOf(dirs, 'pick3', files);
  ok(record.get('Old Model').map((x) => x.profit).join() === '-4,-4,-4,-4,-3,-3,-4' && record.get('New Model').map((x) => x.profit).join() === '-4,-4,-3',
    `the live record per draw: a rewritten ticket as it stood at the close, a late one left out: ${JSON.stringify([...record])}`);
  ok(standing.recordOf(dirs, 'lotto', []) === null, 'a game whose live record was never judged has none');
  const windowOf = standing.windowIn(record);
  ok(JSON.stringify(windowOf('Old Model', 7, 2)) === '{"draws":2,"profit":-7,"hits":1,"bets":2,"from":"2026-11-07","to":"2026-11-08"}' && JSON.stringify(windowOf('Old Model', 6, 2)) === '{"draws":2,"profit":-6,"hits":2,"bets":2,"from":"2026-11-06","to":"2026-11-07"}'
    && windowOf('Old Model', 8, 2) === null && windowOf('Old Model', 1, 2) === null && windowOf('No Model', 2, 2) === null,
    'a window: the newest N of the live draws a report counted; none when the record on disk does not reach them');
  const entry = (rows) => ({ metric: 'profit_bound', rankedOn: 'live', live: { minDrawsForRanking: 2 },
    models: rows.map(([name, n, total]) => ({ name, live: { draws: n, profit_total: total, avg_hits: 0.1 } })) });
  const today = entry([['Old Model', 7, -26], ['New Model', 3, -11]]);
  // the report alone (no windows): the whole-record total, the rule until 22 Dec 2026 - the shortest record wins
  const whole = rankings.bestOf(today);
  ok(whole.name === 'New Model' && whole.value === -11 && whole.window === null && whole.total === -11, `the report alone: ${JSON.stringify(whole)}`);
  // the common window: both rows' newest two live draws cost 7 EUR; equal totals go to the row ranked higher
  const common = rankings.bestOf(today, windowOf);
  ok(common.name === 'Old Model' && common.value === -7 && common.window === 2 && common.total === -26 && common.draws === 7 && common.money === true,
    `the best model on the common window, a tie to the higher ranked row: ${JSON.stringify(common)}`);
  ok(rankings.bestOf(entry([['New Model', 3, -11], ['Old Model', 7, -26]]), windowOf).name === 'New Model', 'and the other way round when New Model is ranked higher');
  // no row has money in its window: average hits over the window decide
  const hitsOnly = rankings.bestInWindow([{ name: 'P', order: 0, window: { draws: 2, profit: null, hits: 1 } }, { name: 'Q', order: 1, window: { draws: 2, profit: null, hits: 3 } }]);
  ok(hitsOnly.name === 'Q' && hitsOnly.value === 1.5 && hitsOnly.money === false && rankings.bestInWindow([]) === null, 'without money in any window: hits per draw');
  // a row that stopped playing (2026-12-23): its window ends before the playing rows' begins, so its luck is not compared -
  // one draw in common keeps it in; windows without dates are all compared
  const span = (name, order, profit, from, to) => ({ name, order, window: { draws: 2, profit, hits: 0, from, to } });
  const playing = [span('P', 0, -8, '2026-11-07', '2026-11-08'), span('Q', 1, -7, '2026-11-06', '2026-11-08')];
  ok(rankings.bestInWindow([...playing, span('Retired', 2, 900, '2026-07-01', '2026-07-02')]).name === 'Q'
    && rankings.bestInWindow([...playing, span('Late', 2, 900, '2026-11-05', '2026-11-06')]).name === 'Late'
    && rankings.bestInWindow([...playing, { name: 'Undated', order: 2, window: { draws: 2, profit: 5, hits: 0 } }]).name === 'Undated', 'a retired row never holds the title');
  // the saved rankings: on 6 and 7 Nov only Old Model had two live draws; the one saved before 8 Nov counted six
  // draws for Old Model (-22) and two for New Model (-8), and kept New Model as its best by the rule of its day
  const p3hist = rankhistory.makeHistory([
    saved('2026-11-06', 'pick3', entry([['Old Model', 4, -16]])),
    saved('2026-11-07', 'pick3', entry([['Old Model', 5, -19], ['New Model', 1, -4]])),
    saved('2026-11-08', 'pick3', entry([['Old Model', 6, -22], ['New Model', 2, -8]])),
  ]);
  ok(p3hist.rankingAt('pick3', Date.parse('2026-11-08T10:00:00Z')).best === 'New Model', 'the version saved before 8 Nov kept the whole-record name');
  const p3report = { games: { pick3: today } };
  const p3st = standing.forGame(dirs, 'pick3', p3hist, p3report);
  const held = p3st.best('Old Model');
  // one rule over every draw: on 8 Nov Old Model's window (6 and 7 Nov: -6) beat New Model's (-8)
  ok(p3st.draws === 4 && held.state === 'tracked' && held.streak === 4 && held.total === 4 && held.since === '2026-11-06' && p3st.best('New Model').state === 'none',
    `the best model is recounted on the window rule over every draw: ${JSON.stringify(held)}`);
  ok(p3st.changes().best.length === 1 && p3st.changes().best[0].name === 'Old Model' && p3st.changes().best[0].draws === 4, 'and its runs with it');
  // Home's summary names the row the standing counts, with the window's figure and the whole record beside it
  const sum = lottery.summaryOf(p3report, 'pick3', null, p3st);
  ok(sum.best.name === 'Old Model' && sum.best.value === -7 && sum.best.window === 2 && sum.best.total === -26 && sum.best.draws === 7 && sum.unit === 'EUR'
    && sum.best.standing.streak === 4, `Home's best model: ${JSON.stringify(sum.best)}`);
  const alone = lottery.summaryOf(p3report, 'pick3');
  ok(alone.best.name === 'New Model' && alone.best.window === null && alone.best.value === -11 && alone.best.total === -11, 'Home\'s summary of a report alone says it compared whole records');
  // a day file that changes is read again (the past draws are kept until a source changes)
  fs.writeFileSync(path.join(p3, '2026-11-07.json'), JSON.stringify({ realResult: [1, 2, 3], rewritten: true, currentPrediction: [{ name: 'Old Model', predictions: [LOSE] }, { name: 'New Model', predictions: [[1, 2, 3]] }] }));
  ok(standing.forGame(dirs, 'pick3', p3hist, p3report).best('Old Model').state === 'none' && standing.forGame(dirs, 'pick3', p3hist, p3report).best('New Model').streak === 2,
    'a changed day file is read again');
} finally {
  fs.rmSync(root, { recursive: true, force: true });
}
console.log(`standing: ${checks} checks passed`);
