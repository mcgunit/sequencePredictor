'use strict';
// The backtest record on the pages (backtestRecord.js, roadmap item 13): a row's and a combination's count from a
// record file, "not tested yet" without one, the random reference (the same arithmetic as
// src/BacktestMonths.random_count), "settings changed since", and the summary of Home carrying it.
// Run: node test/backtestRecord.test.js
const assert = require('assert');
const fs = require('fs');
const os = require('os');
const path = require('path');
const bt = require('../backtestRecord');
const lottery = require('../lottery');

let checks = 0;
const ok = (cond, what) => { assert.ok(cond, what); checks += 1; };

const root = fs.mkdtempSync(path.join(os.tmpdir(), 'backtest-record-'));
try {
  const dirs = { root, databaseDir: path.join(root, 'data', 'database') };
  fs.mkdirSync(path.join(root, 'data', 'backtestRecord'), { recursive: true });
  const month = (draws, stake, profit) => ({ draws, bets: draws, stake, profit, unscored: 0 });
  // the months' marks (23 Dec 2026): these rows' settings were not chosen on the draws, unless a test says so
  const clean = { marks: { '2026-08': 'clean', '2026-09': 'clean', '2026-10': 'clean' }, firstClean: null, through: null, why: null };
  const record = {
    version: 1, game: 'pick3', months: ['2026-08', '2026-09', '2026-10'], lockbox: null,
    random: { sims: 4, months: {
      '2026-08': { ticket: [1, -1, -1, -1] }, '2026-09': { ticket: [1, -1, -1, -1] }, '2026-10': { ticket: [1, 1, -1, -1] } } },
    rows: {
      'A Model': { tunedOn: clean, values: { alpha: 0.5, order: 2 }, fromDefault: ['order'], plays: ['ticket'], testedAt: '2026-11-22T10:00:00Z',
        months: { '2026-08': month(31, 124, -60), '2026-09': month(30, 120, 80), '2026-10': month(31, 124, 12.5) } },
      'B Model': { tunedOn: clean, values: { beta: 1 }, fromDefault: [], plays: ['ticket'], testedAt: '2026-11-21T10:00:00Z',
        months: { '2026-08': month(31, 124, 100), '2026-09': month(30, 120, -100), '2026-10': month(0, 0, 0) } },
      'E Model': { error: 'ValueError: no data', errorAt: '2026-11-22T10:00:00Z' },
      'S Model': { error: 'TrialPruned: ', errorAt: '2026-11-27T12:00:00Z', slow: { at: '2026-11-27T12:00:00Z', seconds: 7198, allowed: 7198 }, values: { alpha: 0.5 }, fromDefault: [] },
      'T Model': { error: 'TrialPruned: ', errorAt: '2026-11-27T12:00:00Z', slow: { at: '2026-11-27T12:00:00Z', seconds: 7198, allowed: 7198 }, values: { alpha: 0.9 }, fromDefault: [] },
      'U Model': { error: 'TrialPruned: ', errorAt: '2026-11-28T11:54:37Z', slow: { at: '2026-11-28T11:54:37Z', seconds: 4182, allowed: 4182 }, values: { alpha: 0.5 }, fromDefault: [] },
    },
  };
  const file = path.join(root, 'data', 'backtestRecord', 'pick3.json');
  fs.writeFileSync(file, JSON.stringify(record));
  fs.writeFileSync(path.join(root, 'bestParams_pick3.json'), JSON.stringify({ alpha: 0.5, beta: 1 }));

  const g = bt.forGame(dirs, 'pick3');
  const a = g.row('A Model');
  ok(a.state === 'tested' && a.inProfit === 2 && a.months === 3 && a.of === 3 && a.from === '2026-08' && a.to === '2026-10', `a row's count: ${JSON.stringify(a)}`);
  ok(a.stake === 368 && a.profit === 32.5 && a.changed === false, 'its stake and result over the months, settings unchanged');
  // months in profit over the 4 players: 08 -> 1, 09 -> 1, 10 -> 2 = 4 of 4 players = 1.0
  ok(a.random === 1, `the random reference: ${a.random}`);
  ok(a.text === 'profit in 2 of 3 backtested months; random tickets: 1.0 on average', a.text);
  ok(/A count, not proof\.$/.test(a.detail) && !/left out|flatter/.test(a.detail) && /Staked 368\.00 EUR, result 32\.50 EUR/.test(a.detail), a.detail);
  const b = g.row('B Model');
  ok(b.months === 2 && b.inProfit === 1 && b.to === '2026-09' && b.random === 0.5, `a month without a played draw is not counted: ${JSON.stringify(b)}`);
  ok(b.text === 'profit in 1 of 2 backtested months; random tickets: 0.5 on average', b.text);
  // a boosting row's fits are shared by several draws in the record (28 Dec 2026): its tooltip says so, a combination's too
  const blocks = JSON.parse(JSON.stringify(record));
  blocks.rows['A Model'].refitEvery = 7;
  ok(/the row is fitted once for every 7 draws; as served it is fitted again for every draw/.test(bt.rowOf(blocks, 'A Model', null).detail) && !/fitted once/.test(a.detail + bt.rowOf(blocks, 'B Model', null).detail)
    && /a boosting row is fitted once for every 7 draws/.test(bt.combinationOf(blocks, ['A Model', 'B Model'], null).detail) && bt.rowOf(blocks, 'A Model', null).refitEvery === undefined, bt.rowOf(blocks, 'A Model', null).detail);
  const gaps = JSON.parse(JSON.stringify(record));
  gaps.rows['A Model'].months['2026-09'].unscored = 2;
  ok(/2 draws in those months could not be played/.test(bt.rowOf(gaps, 'A Model', null).detail) && !/could not be played/.test(a.detail), 'draws that could not be played are said');
  const none = g.row('Markov Model');
  ok(none.state === 'none' && none.text === 'not tested yet' && /no backtest record yet/.test(none.detail), 'a row without a record is said, not hidden');
  ok(g.row('E Model').state === 'none' && g.row('E Model').text === 'not tested yet' && g.row('E Model').uncovered === undefined, 'a failed row is not tested yet');
  // a row the record does not cover (23 Dec 2026): said as such, not as something still to come
  const never = 'not backtested for this type of model';
  ['LSTM Base Model', 'QuantumVQC Model', 'MetaLearnerV2 Model', 'SubsetEnsemble Model', 'Markov Model · Sampled', 'PoissonMarkov Model'].forEach((name) => {
    const r = g.row(name);
    ok(r.state === 'none' && r.uncovered === true && r.text === never && r.brief === never && /covers the statistical and the boosting rows only\.$/.test(r.detail), `${name}: ${JSON.stringify(r)}`);
  });
  const mixed = g.combination(['Markov Model', 'LSTM Base Model', 'GNN Model']);
  ok(mixed.uncovered === true && mixed.text === 'not backtested for every model in it' && /not covered here: LSTM Base Model, GNN Model\.$/.test(mixed.detail) && mixed.others === undefined, JSON.stringify(mixed));
  // the rows the record covers are BacktestRecord.py's: RunBacktest's statistical and boosting rows, by game
  const py = JSON.parse(require('child_process').execFileSync('python3', ['-c', 'import json, RunBacktest as r; print(json.dumps({row: r.games_for(row) for row in list(r.STATISTICS_ROWS) + list(r.BOOSTING_ROWS)}))'],
    { cwd: path.join(__dirname, '..'), encoding: 'utf-8', env: { ...process.env, PYTHONDONTWRITEBYTECODE: '1', CUDA_VISIBLE_DEVICES: '-1' } }).trim().split('\n').pop());
  const every = Object.keys(require('../backtests').ROWS);
  ok(lottery.GAMES.every((game) => every.every((row) => bt.covered(game, row) === Boolean(py[row] && py[row].includes(game)))), 'covered() is what BacktestRecord.py backtests');
  const slow = g.row('S Model');
  ok(slow.state === 'none' && slow.slow === true && slow.text === 'too slow to backtest' && /longer than the daily job/.test(slow.detail), `a row out of time on its served settings: ${JSON.stringify(slow)}`);
  ok(g.row('U Model').slow === undefined && g.row('U Model').text === 'not tested yet', 'a mark given after 70 minutes is not honoured');
  ok(g.row('T Model').slow === undefined && g.row('T Model').text === 'not tested yet', 'out of time on other settings than the served ones: not tested yet');
  ok(/1 of 2 members have no backtest/.test(g.combination(['A Model', 'S Model']).text), 'a combination with a slow member is not tested yet');

  // a combination: the members' months added up, over the months all of them played
  const c = g.combination(['A Model', 'B Model']);
  ok(c.state === 'tested' && c.months === 2 && c.inProfit === 1 && c.stake === 488 && c.profit === 20, `the combination: ${JSON.stringify(c)}`);
  // players (member B shifted by 53 % 4 = 1): 08: [1-1, -1-1, -1-1, -1+1] -> 0 in profit; 09 the same -> 0
  ok(c.random === 0, `its random reference, two players a draw: ${c.random}`);
  const half = g.combination(['A Model', 'Markov Model', 'XGBoost Model']);
  ok(half.state === 'none' && half.text === 'not tested yet (2 of 3 members have no backtest)', half.text);
  ok(g.combination([]).state === 'none', 'no members, no record');

  // settings changed since: a tuned value differs, or a value that was tuned then has none now
  fs.writeFileSync(path.join(root, 'bestParams_pick3.json'), JSON.stringify({ alpha: 0.7, beta: 1 }));
  const changed = bt.forGame(dirs, 'pick3');
  ok(changed.row('A Model').changed === true && changed.row('B Model').changed === false, 'only the row whose setting changed');
  ok(/settings changed since$/.test(changed.row('A Model').text) && /it is backtested again/.test(changed.row('A Model').detail), changed.row('A Model').text);
  ok(changed.combination(['A Model', 'B Model']).changed === true, 'a combination with one changed member');
  ok(bt.servedNow({ values: { a: 1 }, fromDefault: ['a'] }, {}) && !bt.servedNow({ values: { a: 1 }, fromDefault: [] }, {}), 'from the default then and now is no change; tuned then and gone now is');
  fs.mkdirSync(path.join(root, 'config'), { recursive: true });
  fs.writeFileSync(path.join(root, 'config', 'paramOverrides.json'), JSON.stringify({ version: 1, games: { pick3: { overrides: { alpha: { value: 0.5 } } } } }));
  ok(bt.forGame(dirs, 'pick3').row('A Model').changed === false, 'a manual override that restores the backtested value: unchanged');

  // no file, a broken file, another version: not tested yet everywhere
  ok(bt.forGame(dirs, 'lotto').row('Markov Model').text === 'not tested yet' && bt.forGame(dirs, 'lotto').row('GNN Model').uncovered === true && bt.forGame(dirs, 'lotto').months.length === 0, 'no file');
  fs.writeFileSync(path.join(root, 'data', 'backtestRecord', 'lotto.json'), '{ broken');
  ok(bt.forGame(dirs, 'lotto').row('A Model').state === 'none', 'a broken file');
  fs.writeFileSync(path.join(root, 'data', 'backtestRecord', 'lotto.json'), JSON.stringify({ ...record, version: 99 }));
  ok(bt.forGame(dirs, 'lotto').row('A Model').state === 'none', 'another version');
  // a Vikinglotto record booked at the old grid price (no money mark) is not shown; one booked the new way is
  fs.writeFileSync(path.join(root, 'data', 'backtestRecord', 'vikinglotto.json'), JSON.stringify(record));
  ok(bt.forGame(dirs, 'vikinglotto').row('A Model').state === 'none', 'vikinglotto booked the old way');
  fs.writeFileSync(path.join(root, 'data', 'backtestRecord', 'vikinglotto.json'), JSON.stringify({ ...record, money: 2, updatedAt: 'x' }));
  ok(bt.forGame(dirs, 'vikinglotto').row('A Model').state === 'tested', 'vikinglotto booked at 10.00 a grid');

  // keno: a row's plays are its ticket sizes, each on players of its own
  const keno = { ...record, game: 'keno', random: { sims: 4, months: { '2026-10': { 5: [3, -1, -1, -1], 6: [-1, -1, 2, -1] } } }, months: ['2026-10'],
    rows: { 'K Model': { tunedOn: clean, values: {}, fromDefault: [], plays: ['5', '6'], months: { '2026-10': { draws: 31, bets: 62, stake: 62, profit: 5, unscored: 0 } } } } };
  // players: size 5 at s, size 6 at s+17 (%4 = s+1): [3-1, -1+2, -1-1, -1-1] -> 2 of 4 in profit
  ok(bt.rowOf(keno, 'K Model', null).random === 0.5 && bt.rowOf(keno, 'K Model', null).inProfit === 1, 'keno: the sizes a row plays, added per player');
  ok(bt.randomCount(keno, [['7']], ['2026-10']) === null && bt.randomCount(keno, [['5']], ['2026-09']) === null, 'no simulation, no reference');

  // Only the months the settings were not chosen on count (23 Dec 2026)
  {
    const marked = (marks, more = {}) => { const next = JSON.parse(JSON.stringify(record)); Object.assign(next.rows['A Model'], { tunedOn: { ...clean, ...more, marks: { ...clean.marks, ...marks } } }); return next; };
    // August tuned on: September and October count, both in profit; random players over those two: 1/4 + 2/4
    const part = bt.rowOf(marked({ '2026-08': 'tuned' }, { firstClean: '2026-09', through: '2026-08-29', why: 'the settings were chosen on 2026-08-29 on the draws since 2026-08-01' }), 'A Model', null);
    ok(part.months === 2 && part.inProfit === 2 && part.leftOut === 1 && part.from === '2026-09' && part.stake === 244 && part.profit === 92.5, `the tuned month is out of every figure: ${JSON.stringify(part)}`);
    ok(part.random === 0.8, `random tickets over the same months only (0.75, one decimal): ${part.random}`);
    ok(part.text === 'profit in 2 of 2 backtested months outside the tuning window; random tickets: 0.8 on average', part.text);
    ok(part.strip === '2608-t,2609+,2610+' && /1 backtested month left out \(the settings were chosen on 2026-08-29/.test(part.detail) && /Later tunings kept these settings/.test(part.detail), `and stays visible, with the reason: ${part.strip} ${part.detail}`);
    ok(part.keptOn === undefined && part.whyLeftOut === undefined, 'the reasons are sent once');
    // every month chosen on: no count, no random figure, the first month that will count
    const all = bt.rowOf(marked({ '2026-08': 'unknown', '2026-09': 'tuned', '2026-10': 'tuned' }, { firstClean: '2027-01', through: '2026-12-19', why: 'x' }), 'A Model', null);
    ok(all.state === 'tested' && all.months === 0 && all.inProfit === 0 && all.random === null && all.leftOut === 3, `nothing counts: ${JSON.stringify(all)}`);
    ok(all.text === 'no month outside the tuning window yet: the first clean month is January 2027' && all.brief === 'no clean backtest month yet', all.text);
    ok(all.strip === '2608-u,2609+t,2610+t' && !/Staked|Random tickets|not proof/.test(all.detail), all.detail);
    // a record written before the marks still loads; none of its months counts until the daily run has marked them
    const old = JSON.parse(JSON.stringify(record));
    delete old.rows['A Model'].tunedOn;
    const before = bt.rowOf(old, 'A Model', null);
    ok(before.state === 'tested' && before.months === 0 && before.leftOut === 3 && before.firstClean === null && before.text === 'no month outside the tuning window yet'
      && /has not marked yet/.test(before.detail), `without marks: ${JSON.stringify(before)}`);
    const odd = JSON.parse(JSON.stringify(record));
    odd.rows['A Model'].tunedOn = { marks: { '2026-10': 'clean' } };
    ok(bt.rowOf(odd, 'A Model', null).months === 1, 'a month without a mark does not count');
    // a combination: a month is clean when it is for every member; the first clean month is the latest member's
    const both = marked({ '2026-08': 'tuned' }, { firstClean: '2026-09', through: '2026-08-29', why: 'x' });
    const pair = bt.combinationOf(both, ['A Model', 'B Model'], null);
    ok(pair.months === 1 && pair.leftOut === 1 && pair.from === '2026-09' && pair.strip === '2608+t,2609-' && /1 of the 2 members/.test(pair.detail), `one member tuned on August: ${JSON.stringify(pair)}`);
    both.rows['A Model'].tunedOn.firstClean = '2026-11';
    both.rows['A Model'].tunedOn.marks['2026-09'] = 'tuned';
    both.rows['B Model'].tunedOn = { marks: { '2026-08': 'unknown' }, firstClean: '2027-01', through: '2026-12-19', why: 'y' };
    const none2 = bt.combinationOf(both, ['A Model', 'B Model'], null);
    ok(none2.months === 0 && none2.strip === '2608+t,2609-t' && none2.text === 'no month outside the tuning window yet: the first clean month is January 2027', none2.text);
    delete both.rows['B Model'].tunedOn;
    ok(bt.combinationOf(both, ['A Model', 'B Model'], null).firstClean === null, 'a member without marks: the first clean month is not known');
  }

  // Home's summary carries it beside the best model and the best combination
  const live = (name, draws, profit) => ({ name, live: { draws, profit_total: profit, avg_hits: 0.3 } });
  const report = { games: { pick3: { minDrawsForRanking: 10, models: [live('A Model', 50, 120), live('B Model', 40, -20)],
    combinations: { metric: 'profit_per_draw', best: { members: ['A Model', 'B Model'], draws: 36, profit_total: 99 }, control: { p_value: 0.3 } } } } };
  const s = lottery.summaryOf(report, 'pick3', bt.forGame(dirs, 'pick3'));
  ok(s.best.backtest.inProfit === 2 && s.combination.backtest.months === 2 && /^profit in 1 of 2/.test(s.combination.backtest.text), 'Home summary: the count beside both');
  ok(lottery.summaryOf(report, 'pick3').best.backtest === undefined, 'and without a record reader nothing is added (as before)');
  // the page (Marks.tsx, workbench.ts backtestOf; compiled with the web app's esbuild): the count's words, and the
  // months left out greyed with their reason
  {
    const web = (...x) => path.join(__dirname, '..', 'web', ...x);
    const esbuild = require(web('node_modules', 'esbuild'));
    const out = esbuild.buildSync({ stdin: { contents: "import { createElement } from 'react'; import { renderToStaticMarkup } from 'react-dom/server'; import { MonthStrip, backtestWords } from './src/components/lottery/Marks'; import { backtestOf } from './src/workbench'; export const words = (v) => backtestWords(backtestOf(v)); export const strip = (v) => renderToStaticMarkup(createElement(MonthStrip, { b: backtestOf(v) })); export const parsed = backtestOf;",
      resolveDir: web(), loader: 'ts' }, bundle: true, write: false, platform: 'node', format: 'cjs', jsx: 'automatic', logLevel: 'silent' });
    const m = { exports: {} };
    new Function('module', 'exports', 'require', out.outputFiles[0].text)(m, m.exports, require);
    const page = m.exports;
    const sent = { state: 'tested', inProfit: 1, months: 2, random: 0.5, leftOut: 1, firstClean: '2026-09', strip: '2608+t,2609+,2610-', text: 'x', detail: 'y' };
    ok(page.words(sent) === 'profit in 1 of 2 months' && page.parsed(sent).ahead === true, page.words(sent));
    const html = page.strip(sent);
    ok(/class="up off" title="Aug 2026: profit \(not counted, the settings were tuned on it\)">Aug</.test(html) && /class="up" title="Sep 2026: profit \(counts\)">Sep</.test(html) && (html.match(/ off"/g) || []).length === 1, html);
    const wait = { ...sent, inProfit: 0, months: 0, random: null, leftOut: 3, firstClean: '2027-01', strip: '2608+t,2609+u,2610-t' };
    ok(page.words(wait) === 'no month outside the tuning window yet (first: Jan 2027)' && page.parsed(wait).ahead === false && page.parsed(wait).inProfit === null, page.words(wait));
    ok(/may have been chosen on it/.test(page.strip(wait)) && page.strip({ ...sent, leftOut: 0 }) === '' && page.words({ state: 'none', text: 'not tested yet' }) === 'not done yet', 'nothing left out: no strip');
    ok(page.words(bt.rowOf(null, 'GNN Model', null, 'lotto')) === 'not backtested for this type of model' && page.words(bt.combinationOf(null, ['GNN Model', 'Markov Model'], null, 'lotto')) === 'not backtested for every model in it', 'a row the record does not cover, on the page');
  }
  // production's record files, written before the marks, still load (read only; skipped where there is no production)
  const PROD = '/root/sequencePredictor';
  if (fs.existsSync(path.join(PROD, 'data', 'backtestRecord', 'pick3.json'))) {
    const prod = { root: PROD, databaseDir: path.join(PROD, 'data', 'database') };
    lottery.GAMES.forEach((game) => {
      const file = bt.load(prod, game);
      const reader = bt.forGame(prod, game);
      const rows = file ? Object.keys(file.rows) : [];
      ok(rows.length > 0 && rows.every((name) => { const r = reader.row(name); return r.state !== 'tested' || (r.months + r.leftOut <= 10 && (file.rows[name].tunedOn || r.months === 0) && !/NaN|undefined/.test(JSON.stringify(r))); }),
        `production ${game}: every row loads`);
    });
  }
  // the CPU worker's file beside the daily one: per row the entry with months that was backtested last
  {
    const far = { ...record, rows: {
      'S Model': { tunedOn: clean, values: { alpha: 0.5 }, fromDefault: [], plays: ['ticket'], testedAt: '2026-11-29T20:00:00Z', worker: true,
        months: { '2026-08': month(31, 124, 10), '2026-09': month(30, 120, 10), '2026-10': month(31, 124, -5) } },
      'T Model': { values: { alpha: 0.9 }, fromDefault: [], plays: ['ticket'], testedAt: '2026-11-20T20:00:00Z', worker: true,
        months: { '2026-08': month(31, 124, 10), '2026-09': month(30, 120, 10), '2026-10': month(31, 124, -5) } },
      'A Model': { values: { alpha: 0.5, order: 2 }, fromDefault: ['order'], plays: ['ticket'], testedAt: '2026-11-01T10:00:00Z', worker: true,
        months: { '2026-08': month(31, 124, 1), '2026-09': month(30, 120, 1), '2026-10': month(31, 124, 1) } },
    } };
    fs.mkdirSync(path.join(root, 'data', 'backtestRecord', 'worker'), { recursive: true });
    fs.writeFileSync(path.join(root, 'data', 'backtestRecord', 'worker', 'pick3.json'), JSON.stringify(far));
    const w = bt.forGame(dirs, 'pick3');
    ok(w.row('S Model').state === 'tested' && w.row('S Model').inProfit === 2, `a slow row the worker backtested since reads its months: ${JSON.stringify(w.row('S Model'))}`);
    ok(w.row('T Model').state === 'none', 'a slow mark given after the worker\'s backtest stands');
    ok(w.row('A Model').inProfit === 2 && w.row('A Model').profit === 32.5, 'the daily job\'s newer months are read, not the worker\'s older ones');
  }
} finally {
  fs.rmSync(root, { recursive: true, force: true });
}
console.log(`backtestRecord: ${checks} checks passed`);
