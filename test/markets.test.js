// The Crypto and Shares records (markets.js): what the view models, the books the plan and the week card
// follow and the market clock must keep true. Runs on a fixture written to a temp dir, never on data/.
//   node test/markets.test.js
'use strict';
const assert = require('assert');
const fs = require('fs');
const os = require('os');
const path = require('path');
const markets = require('../markets');

let passed = 0;
function ok(condition, message) { assert.ok(condition, message); passed += 1; }

const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'markets-'));
const record = {
  market: 'crypto', generated_at: '2026-10-02T07:15:00+00:00', k: 10, fee: 0.001,
  chance: { exact: 0.1, adjacent: 0.28, direction: 0.5 }, newest_game_day: '2026-10-01',
  instruments: [
    { symbol: 'BTC', name: 'Bitcoin', position: 0, quote: 'USDT', active: true, last_close: 84500, last_date: '2026-10-02',
      closes: [['2026-09-29', 83500], ['2026-09-30', 83663], ['2026-10-01', 84000], ['bad', null]],
      edges: [null, [-0.03, -0.02, -0.01, -0.004, 0.0, 0.003, 0.009, 0.015, 0.025], [-0.03, -0.02, -0.01, -0.004, 0.0, 0.003, 0.009, 0.015, 0.025], null],
      moves: [null, 0.00195, 0.004, null],
      course: { 'Markov Model': [null, 4, 6, null], 'Odd Model': [null, null, 9, null] } },
    { symbol: 'ETH', name: 'Ethereum', position: 1, quote: 'USDT', active: false, last_close: 3000, last_date: '2026-10-01', closes: [], edges: [1, 2], moves: 'x', course: { 'Markov Model': [1] } },
  ],
  models: [
    { name: 'Markov Model', days: 12, positions: 60, exact_rate: 0.15, adjacent_rate: 0.3, direction_rate: 0.45, trades: 25, pnl_total: 0.0123, pnl_per_trade: 0.000492, first_day: '2026-09-20', last_day: '2026-10-01',
      pnl_cash_total: 12.34, pnl_cash_per_trade: 0.4936, wins: 14, win_rate: 0.56, hold_total: 15.5, hold_trades: 9, hold_wins: 6, hold_win_rate: 0.6667, hold_per_trade: 1.7222 },
    { name: 'Odd Model', days: 3, positions: 15, exact_rate: null, adjacent_rate: 0.2, direction_rate: 0.6, trades: 0, pnl_total: 0, pnl_per_trade: null },
  ],
  drawn_models: ['Markov Model'], best_model: 'Markov Model',
  trading: { stake: 100, fee_per_leg: 0.001, currency: 'USDT', rule: 'long when up', dates: ['2026-09-30', '2026-10-01'],
    models: { 'Markov Model': [['2026-09-30', 5.5, 5.5], ['2026-10-01', 6.84, 12.34]], 'Odd Model': [['2026-09-30', null, null], ['2026-10-01', 0, 0]] },
    benchmark: [['2026-09-30', -1.2, -1.2], ['2026-10-01', 3.0, 1.8]],
    hold_rule: 'kept while up',
    hold: { models: { 'Markov Model': [['2026-09-30', 5.6, 5.6], ['2026-10-01', 9.9, 15.5]] }, benchmark: [['2026-09-30', -1.1, -1.1], ['2026-10-01', 3.2, 2.1]] } },
  next: { made_on: '2026-10-01', made_at: '2026-10-02T07:15:00+00:00', for: 'the next trading day', instruments: {
    BTC: { last_close: 84000, last_date: '2026-10-01', predictions: [
      { model: 'Markov Model', bin: 7, direction: 1, price: 84900, low: 84500, high: 85300 },
      { model: 'Odd Model', bin: 0, direction: -1, price: 80000, low: null, high: 81000 } ] } } },
  daily: [{ date: '2026-09-30', models: 2, exact_mean: 0.1, direction_mean: 0.5, best_exact: 0.2, best_model: 'Markov Model', pnl_mean: 0 },
          { date: '2026-10-01', models: 2, exact_mean: 0.2, direction_mean: 0.4, best_exact: 0.4, best_model: 'Markov Model', pnl_mean: 0.001 }],
  days: [
    { date: '2026-10-01', best: 'Markov Model', exact_mean: 0.25,
      instruments: [{ symbol: 'BTC', return: 0.004, bin: 6, edges: [-0.03, -0.02, -0.01, -0.004, 0.0, 0.003, 0.009, 0.015, 0.025] },
                    { symbol: 'ETH', return: -0.041, bin: 0, edges: [-0.04, -0.025, -0.012, -0.005, 0.0, 0.004, 0.011, 0.02, 0.03] }],
      models: [{ name: 'Markov Model', bins: [6, 3], exact: 1, adjacent: 1, direction: 1, positions: 2, pnl: 0.003, pnl_cash: 0.2, trades: 1 },
               { name: 'Odd Model', bins: [1, null], exact: 0, adjacent: 0, direction: 0, positions: 2, pnl: 0, trades: 0 }] },
    { date: '2026-09-30', best: 'Odd Model', exact_mean: 0, instruments: [{ symbol: 'BTC', return: -0.002, bin: 4, edges: [] }, { symbol: 'ETH', return: 0.001, bin: 5, edges: [] }], models: [] },
    { date: 'bad' },
  ],
};
fs.writeFileSync(path.join(dir, 'crypto.json'), JSON.stringify(record));
fs.writeFileSync(path.join(dir, 'shares.json'), '{');

// the weekly MarketRows.py report and the regime log (phase M3)
const controls = fs.mkdtempSync(path.join(os.tmpdir(), 'controls-'));
fs.mkdirSync(path.join(controls, 'markets'));
const interval = (mean, lo, hi, verdict) => ({ mean, lo, hi, verdict, days: 40 });
const rowsRecord = {
  market: 'crypto', generated_at: '2026-10-04T12:00:00+00:00', days_requested: 40, days_scored: 40, first_day: '2026-08-21', last_day: '2026-09-29',
  k: 10, uniform_log_score: -2.302585, probability_floor: 0.0001, reference: 'GARCH Model', lockbox_days_withheld: 0,
  errors: { 'Chronos Model': 'no forecast succeeded before the backtest', 'XGBoost Model': 2 },
  rows: [
    { name: 'Regime HMM Model', kind: 'market', days: 40, scored_days: 40, log_score: -2.45, log_score_se: 0.03,
      vs_reference: interval(-0.24, -0.4, -0.1, 'worse'), vs_uniform: interval(-0.15, -0.3, -0.02, 'worse'),
      exact_rate: 0.09, adjacent_rate: 0.27, direction_rate: 0.48, trades: 90, pnl_return: -0.02, pnl_per_trade: -0.0002 },
    { name: 'random', kind: 'baseline', days: 40, scored_days: 0, log_score: null, log_score_se: null, vs_reference: null, vs_uniform: null,
      exact_rate: 0.1, adjacent_rate: 0.28, direction_rate: 0.5, trades: 100, pnl_return: 0.0, pnl_per_trade: 0.0 },
    { name: 'GARCH Model', kind: 'market', days: 40, scored_days: 40, log_score: -2.21, log_score_se: 0.02,
      vs_reference: null, vs_uniform: interval(0.09, 0.05, 0.13, 'better'),
      exact_rate: 0.12, adjacent_rate: 0.3, direction_rate: 0.5, trades: 100, pnl_return: 0.01, pnl_per_trade: 0.0001 },
    { name: 'Markov Model', kind: 'base', days: 40, scored_days: 40, log_score: -2.3, log_score_se: 0.02,
      vs_reference: interval(-0.09, -0.2, 0.02, 'no difference'), vs_uniform: interval(0.0, -0.05, 0.05, 'no difference'),
      exact_rate: 0.1, adjacent_rate: 0.28, direction_rate: 0.49, trades: 95, pnl_return: -0.005, pnl_per_trade: null },
  ],
};
fs.writeFileSync(path.join(controls, 'markets', 'crypto-rows.json'), JSON.stringify(rowsRecord));
fs.writeFileSync(path.join(controls, 'markets', 'shares-rows.json'), JSON.stringify({ market: 'crypto', rows: [] }));
const regimeRecord = { updated: '2026-10-01', 'Regime HMM Model': [
  { date: '2026-09-30', row: 'Regime HMM Model', regimes: 2, dominant: 0, volatility_rank: 1, label: 'calm', probability: 0.6, weights: [0.6, 0.4], expected_return: [0.001, 0.0], volatility: [0.02, 0.03], template: 1 },
  { date: '2026-10-01', row: 'Regime HMM Model', regimes: 2, dominant: 1, volatility_rank: 2, label: 'turbulent', probability: 0.97, weights: [0.03, 0.97], expected_return: [0.0012, -0.002], volatility: [0.04, 0.05], template: 3 } ],
  'Regime HMM Single Model': [{ date: '2026-10-01', row: 'Regime HMM Single Model', regimes: 1, dominant: 0, volatility_rank: 1, label: 'normal', probability: 1, weights: [1], expected_return: [0.0003, 0.0001], volatility: [0.03, 0.04], template: 1 }] };
fs.writeFileSync(path.join(dir, 'crypto-regimes.json'), JSON.stringify(regimeRecord));

// --- loading ------------------------------------------------------------------
ok(markets.loadMarket(dir, 'crypto') && markets.loadMarket(dir, 'crypto').market === 'crypto', 'a market record loads');
ok(markets.loadMarket(dir, 'shares') === null, 'a broken file is no record');
ok(markets.loadMarket(path.join(dir, 'nowhere'), 'crypto') === null, 'a missing folder is no record');
fs.writeFileSync(path.join(dir, 'shares.json'), JSON.stringify({ market: 'crypto', instruments: [], models: [] }));
ok(markets.loadMarket(dir, 'shares') === null, 'a record naming another market is refused');

// --- the view model -----------------------------------------------------------
const view = markets.describeMarket(record);
ok(view.k === 10 && view.fee === 0.001 && view.scoredDays === 12 && view.newestGameDay === '2026-10-01' && view.madeOn === '2026-10-01',
  'the view carries the game parameters and the newest days');
const markov = view.models[0];
// 2026-12-22 (audit js-numbers-6): a rate is marked only against the row's OWN line - the frequency baseline's hit
// rate on the row's scored slots, which the record carries - beyond a one-sided binomial margin and with the minimum
// days. This record is from before the change (no line): nothing is marked, although 15% and 30% are above the
// design's 10% and 28% (which is all the old code asked).
ok(markov.name === 'Markov Model' && !markov.aboveExact && !markov.aboveAdjacent && !markov.aboveDirection && markov.line.exact === null && view.chanceLine === null,
  'a record without the rows\' own line marks no rate, whatever the design levels');
ok(view.models[1].exact === null && !view.models[1].aboveExact && view.models[1].pnlPerTrade === null, 'missing rates read as null, never above chance');
{
  // 60 scored slots, the baseline hit 14.9% exact and 41.9% within one bin on them (crypto's best constant bin, production
  // 22 Dec 2026): 15% and 30% are NOT above; the margin at 60 slots is 1.6449 x sqrt(0.149 x 0.851 / 60) = 7.6 points
  const lined = (m) => markets.describeMarket({ ...record, chance_line: { kind: 'column_frequency', z: 1.6449, min_days: 10, text: 't' },
    models: [{ ...record.models[0], chance_exact: 0.149, chance_adjacent: 0.419, chance_direction: 0.4, chance_positions: 60, ...m }] });
  const base = lined({}).models[0];
  ok(!base.aboveExact && !base.aboveAdjacent && !base.aboveDirection && base.line.exact === 0.149 && base.line.adjacent === 0.419 && base.line.positions === 60,
    `at the middle-bin player's level nothing is marked: ${JSON.stringify(base.line)}`);
  ok(!lined({ exact_rate: 0.22 }).models[0].aboveExact && lined({ exact_rate: 0.23 }).models[0].aboveExact, 'exact is marked only beyond the margin: 22% is inside it, 23% is not');
  ok(lined({ direction_rate: 0.51 }).models[0].aboveDirection && !lined({ direction_rate: 0.50 }).models[0].aboveDirection, 'direction against the row\'s own line (40%), not 50%');
  ok(!lined({ exact_rate: 0.5, days: 9 }).models[0].aboveExact && !lined({ exact_rate: 0.5, chance_positions: 0 }).models[0].aboveExact,
    'under the minimum days, or without scored slots, nothing is marked');
  ok(lined({}).chanceLine.kind === 'column_frequency' && lined({}).chanceLine.minDays === 10 && markets.aboveLine(0.3, 0.1, 100, 10) && !markets.aboveLine(0.3, null, 100, 10)
     && Math.abs(markets.CHANCE_Z - 1.6449) < 1e-9, 'the record says what the line is');
}
ok(markov.pnlCash === 12.34 && markov.winRate === 0.56 && markov.wins === 14 && view.models[1].pnlCash === null && markov.holdTotal === 15.5 && markov.holdTrades === 9 && view.models[1].holdTotal === null,
  'the money fields of both rules pass through, missing ones read as null');
ok(view.trading.hold.models['Markov Model'][1].total === 15.5 && view.trading.hold.benchmark[1].total === 2.1 && markets.describeTrading({ models: {} }).hold.benchmark.length === 0,
  'the hold book describes next to the daily one');
ok(view.trading && view.trading.stake === 100 && view.trading.currency === 'USDT' && view.trading.dates.length === 2 && view.trading.models['Markov Model'][1].total === 12.34
  && view.trading.models['Odd Model'][0].total === null && view.trading.benchmark[1].total === 1.8 && markets.describeTrading(null) === null && markets.describeTrading({ models: 7 }).dates.length === 0,
  'the trading book describes per model and for the market, and tolerates a missing or odd record');
const btc = view.instruments[0];
ok(btc.closes.length === 3 && btc.lastClose === 84500 && btc.nextBase === 84000 && btc.nextDate === '2026-10-01', 'a malformed close point is dropped; the next-day base is the newest game day\'s close, not the newer bar');
ok(btc.edges.length === 3 && btc.edges[0] === null && btc.edges[2].length === 9 && btc.moves.join(',') === ',0.00195,0.004'
  && btc.course['Markov Model'].join(',') === ',4,6' && btc.course['Odd Model'][2] === 9 && view.best === 'Markov Model',
  'edges, moves and every model\'s bins follow the kept closes; the best model is named');
ok(view.instruments[1].edges.length === 0 && view.instruments[1].moves.length === 0 && view.instruments[1].course['Markov Model'].length === 0,
  'series whose length disagrees with the closes are blanked, never misaligned');
ok(btc.next.length === 2 && btc.next[0].price === 84900 && btc.next[1].low === null && btc.next[1].high === 81000,
  'the next-day predictions carry price and open interval');
ok(view.instruments[1].next.length === 0 && view.instruments[1].active === false, 'an instrument without a next-day entry has none, inactive is kept');
ok(view.drawn.length === 1 && view.daily.length === 2, 'drawn models and the daily series pass through');
ok(view.days.length === 2 && view.days[0].date === '2026-10-01' && view.days[0].instruments[1].bin === 0 && view.days[0].models[1].bins[1] === null,
  'the day records pass through, a malformed day is dropped, a missing bin stays null');
ok(markets.describeDays(null).length === 0 && markets.describeDays([{ date: '2026-01-01', instruments: [] }]).length === 1, 'day records describe safely');
ok(markets.describeDays([{ date: '2026-01-01', instruments: [null, { symbol: 'A' }], models: [null, 7, { bins: [1] }, { name: 'X', bins: [1] }] }])[0].models.length === 1
  && markets.describeDays([{ date: '2026-01-01', instruments: [null, { symbol: 'A' }], models: [] }])[0].instruments.length === 1,
  'malformed instrument and model entries are dropped, never thrown');
ok(markets.describeMarket({ market: 'crypto', instruments: [null, { symbol: 'BTC' }], models: [] }).instruments.length === 1, 'a null instrument in the record is dropped');

const bare = markets.describeMarket({ market: 'shares', instruments: [], models: [] });
ok(bare.scoredDays === 0 && bare.chance.exact === 0.1 && bare.madeOn === null && bare.daily.length === 0, 'an empty record describes with defaults');

// --- the report and the regime log ------------------------------------------
ok(markets.loadRows(controls, 'crypto') && markets.loadRows(controls, 'crypto').reference === 'GARCH Model', 'the rows report loads');
ok(markets.loadRows(controls, 'shares') === null && markets.loadRows(path.join(controls, 'nowhere'), 'crypto') === null, 'a report naming another market, or none, is no report');
ok(markets.loadRegimes(dir, 'crypto') && markets.loadRegimes(dir, 'shares') === null, 'the regime log loads when it exists');
const rep = markets.describeRows(rowsRecord);
ok(rep.rows.map((r) => r.name).join(',') === 'GARCH Model,Markov Model,Regime HMM Model,random', 'rows sort best log-score first, rows without probabilities last');
ok(rep.referenceRow && rep.referenceRow.isReference && rep.referenceAboveUniform && rep.betterThanReference.length === 0,
  'the reference is found, it is above uniform, and no row beats it in this record');
ok(rep.rows[2].vsReference.verdict === 'worse' && rep.rows[1].vsReference.verdict === 'no difference' && rep.rows[3].logScore === null && rep.uniform < -2.3,
  'intervals and verdicts pass through, uniform is log 1/10');
ok(markets.describeRows(null) === null && markets.describeRows({ market: 'shares', rows: [] }).rows.length === 0, 'no report, or an empty one, describes safely');
const better = markets.describeRows({ ...rowsRecord, rows: rowsRecord.rows.map((r) => (r.name === 'Markov Model' ? { ...r, vs_reference: interval(0.1, 0.02, 0.2, 'better') } : r)) });
ok(better.betterThanReference.join(',') === 'Markov Model', 'a row whose interval against GARCH lies above zero is named');
// From 26 Oct 2026 the baselines carry a log-score and every row an interval against the column frequencies
// (MarketRows.py vs_frequency); this record is from before, so those parts are empty.
ok(rep.frequency === null && rep.frequencyRow === null && rep.frequencySmoothing === null && rep.rows.every((r) => r.vsFrequency === null && r.isFrequency === false)
  && rep.betterThanFrequency.length === 0 && rep.referenceAboveFrequency === false, 'a report from before 26 Oct 2026: no frequency reference, no vsFrequency');
const withFrequency = markets.describeRows({ ...rowsRecord, frequency_reference: 'column_frequency', frequency_smoothing: 1, rows: [
  ...rowsRecord.rows.filter((r) => r.name !== 'random').map((r) => ({ ...r, vs_frequency: r.name === 'GARCH Model' ? interval(0.03, 0.01, 0.05, 'better') : interval(-0.1, -0.2, -0.01, 'worse') })),
  { name: 'column_frequency', kind: 'baseline', days: 40, scored_days: 40, log_score: -2.24, log_score_se: 0.02, vs_reference: interval(-0.03, -0.05, -0.01, 'worse'),
    vs_uniform: interval(0.06, 0.03, 0.09, 'better'), vs_frequency: null },
  { name: 'global_frequency', kind: 'baseline', days: 40, scored_days: 40, log_score: -2.235, log_score_se: 0.02, vs_reference: interval(0.03, 0.01, 0.05, 'better'),
    vs_uniform: interval(0.07, 0.04, 0.1, 'better'), vs_frequency: interval(0.005, 0.001, 0.009, 'better') },
] });
ok(withFrequency.rows.map((r) => r.name).join(',') === 'GARCH Model,global_frequency,column_frequency,Markov Model,Regime HMM Model'
  && withFrequency.frequencyRow.name === 'column_frequency' && withFrequency.frequencyRow.isFrequency && withFrequency.frequencySmoothing === 1
  && withFrequency.frequencyRow.vsUniform.verdict === 'better' && withFrequency.referenceAboveFrequency
  && withFrequency.betterThanFrequency.join() === 'GARCH Model' && withFrequency.betterThanReference.length === 0,
  'the scored baselines sort among the rows; the summary lists name model rows only (a baseline beating GARCH or the other baseline is read from its own row)');
// the record lists Regime HMM before GARCH: the summary lists follow the sorted rows, best log-score first, not the file's order
// (every row above uniform too: since 2026-12-21 a row is credited beyond the frequencies only above both, see below)
const twoAbove = markets.describeRows({ ...rowsRecord, frequency_reference: 'column_frequency',
  rows: rowsRecord.rows.map((r) => ({ ...r, vs_uniform: interval(0.05, 0.01, 0.09, 'better'), vs_frequency: interval(0.02, 0.01, 0.03, 'better') })) });
ok(twoAbove.betterThanFrequency.join() === 'GARCH Model,Markov Model,Regime HMM Model', `the rows beating the frequencies, best log-score first: ${twoAbove.betterThanFrequency.join()}`);

// 2026-12-21: the frequencies can score below uniform on non-stationary data (sharesweek, 20 Dec 2026: column_frequency
// worse than uniform, GARCH no different from uniform yet 'better' than the frequencies). A row is credited beyond the
// frequencies only above uniform AND the frequencies (vsBaselines); the weak bar is flagged. A record from before has no
// vs_baselines and gets the same rule from its two intervals; a record with it is read as written.
const weakRows = [
  { name: 'GARCH Model', kind: 'market', days: 237, scored_days: 237, log_score: -2.2957, vs_reference: null,
    vs_uniform: interval(0.007, -0.006, 0.02, 'no difference'), vs_frequency: interval(0.023, 0.005, 0.041, 'better') },
  { name: 'Regime HMM Model', kind: 'market', days: 237, scored_days: 237, log_score: -2.28, vs_reference: interval(0.01, -0.01, 0.03, 'no difference'),
    vs_uniform: interval(0.02, 0.004, 0.036, 'better'), vs_frequency: interval(0.036, 0.012, 0.06, 'better') },
  { name: 'Markov Model', kind: 'base', days: 237, scored_days: 237, log_score: -2.31, vs_reference: interval(-0.02, -0.04, -0.001, 'worse'),
    vs_uniform: interval(-0.01, -0.03, 0.01, 'no difference'), vs_frequency: interval(0.01, -0.01, 0.03, 'no difference') },
  { name: 'random', kind: 'baseline', days: 237, scored_days: 237, log_score: -2.302585, vs_reference: interval(-0.007, -0.02, 0.006, 'no difference'),
    vs_uniform: interval(0, 0, 0, 'no difference'), vs_frequency: interval(0.0162, 0.0055, 0.0265, 'better') },
  { name: 'column_frequency', kind: 'baseline', days: 237, scored_days: 237, log_score: -2.3188, vs_reference: interval(-0.023, -0.041, -0.005, 'worse'),
    vs_uniform: interval(-0.016, -0.027, -0.005, 'worse'), vs_frequency: null },
];
const weakOld = markets.describeRows({ ...rowsRecord, market: 'sharesweek', frequency_reference: 'column_frequency', frequency_smoothing: 1, rows: weakRows });
ok(weakOld.betterThanFrequency.join() === 'Regime HMM Model' && weakOld.referenceAboveFrequency === false && weakOld.frequencyBelowUniform === true,
  `frequencies below uniform: GARCH (no different from uniform) is not credited, the row above both is; the report is flagged: ${weakOld.betterThanFrequency.join()}`);
const weakRow = (d, name) => d.rows.find((r) => r.name === name);
ok(weakRow(weakOld, 'GARCH Model').vsBaselines === 'no difference' && weakRow(weakOld, 'Regime HMM Model').vsBaselines === 'better'
  && weakRow(weakOld, 'Markov Model').vsBaselines === 'no difference' && weakRow(weakOld, 'random').vsBaselines === 'no difference'
  && weakRow(weakOld, 'column_frequency').vsBaselines === null,
  'vsBaselines from the two intervals on a record without it: better only above both, none for the frequency row itself');
ok(markets.baselinesVerdict({ verdict: 'better' }, { verdict: 'worse' }) === 'worse' && markets.baselinesVerdict({ verdict: 'worse' }, { verdict: 'better' }) === 'worse'
  && markets.baselinesVerdict(null, { verdict: 'better' }) === null && markets.baselinesVerdict({ verdict: 'better' }, { verdict: 'better' }) === 'better',
  'the combined verdict: worse below either baseline, nothing without both intervals');
// a record written with vs_baselines and the flag (MarketRows, 2026-12-21) is read as written
const weakNew = markets.describeRows({ ...rowsRecord, market: 'sharesweek', frequency_reference: 'column_frequency', frequency_below_uniform: false,
  bootstrap_block: 4, side_alpha: 0.025, rows: weakRows.map((r) => ({ ...r, vs_baselines: r.name === 'GARCH Model' ? 'better' : (r.name === 'column_frequency' ? null : 'no difference') })) });
ok(weakNew.betterThanFrequency.join() === 'GARCH Model' && weakNew.referenceAboveFrequency === true && weakNew.frequencyBelowUniform === false && weakNew.bootstrapBlock === 4,
  'the stored vs_baselines, flag and bootstrap block are read as written');
ok(weakOld.bootstrapBlock === null && rep.frequencyBelowUniform === false && rep.rows.every((r) => r.vsBaselines === null),
  'a report from before: no block (days resampled singly), no flag, no combined verdict without the frequencies');
// the number of comparisons beside the 'better' counts (2026-12-21): model rows held against each interval column, and
// how many 'better' readings chance alone gives at 2.5% a comparison
ok(weakOld.comparisons.vsFrequency.rows === 3 && weakOld.comparisons.vsFrequency.better === 2 && weakOld.comparisons.vsBaselines.rows === 3
  && weakOld.comparisons.vsBaselines.better === 1 && weakOld.comparisons.vsReference.rows === 2 && weakOld.comparisons.vsUniform.chanceBetter === 0.08,
  `comparisons per interval column, model rows only: ${JSON.stringify(weakOld.comparisons)}`);
const regimes = markets.describeRegimes(regimeRecord, ['BTC', 'ETH']);
// the HMM rows' feature set travels with the results (14 Oct 2026): the report's hmm_features and the regime log's features
ok(rep.hmmFeatures === null && markets.describeRows({ ...rowsRecord, hmm_features: 'returns' }).hmmFeatures === 'returns' && regimes[0].features === null
   && markets.describeRegimes({ 'Regime HMM Model': [{ date: '2026-10-01', row: 'Regime HMM Model', regimes: 2, features: ['returns', 'vol'] }] }, ['BTC'])[0].features.join() === 'returns,vol',
   'the feature set is read from the report and the regime log when present');
ok(regimes.length === 2 && regimes[0].row === 'Regime HMM Model' && regimes[0].date === '2026-10-01' && regimes[0].template === 3 && regimes[0].label === 'turbulent'
  && regimes[0].expected[0].symbol === 'BTC' && regimes[0].expected[1].value === -0.002 && regimes[0].history === 2,
  'the newest reading per row, with the instruments named');
ok(markets.describeRegimes(null, []).length === 0 && markets.describeRegimes({ updated: 'x' }, []).length === 0, 'no readings, no rows');
const full = markets.describeMarket(record, { rows: rowsRecord, regimes: regimeRecord });
ok(full.rows && full.rows.rows.length === 4 && full.regimes.length === 2 && full.regimes[0].expected[1].symbol === 'ETH', 'the view carries the report and the readings');
ok(markets.describeMarket(record).rows === null && markets.describeMarket(record).regimes.length === 0, 'without extras the view has neither');
fs.rmSync(dir, { recursive: true, force: true });
fs.rmSync(controls, { recursive: true, force: true });
// --- when a call is judged (4 Oct 2026): the day a ticket is for and its close in Belgian time ---
ok(markets.nextGameDay('crypto', '2026-10-02') === '2026-10-03' && markets.nextGameDay('crypto', '2026-10-31') === '2026-11-01' && markets.nextGameDay('crypto', '2026-12-31') === '2027-01-01', 'a crypto ticket is for the next calendar day');
ok(markets.nextGameDay('shares', '2026-10-02') === '2026-10-05' && markets.nextGameDay('shares', '2026-10-03') === '2026-10-05' && markets.nextGameDay('shares', '2026-10-04') === '2026-10-05' && markets.nextGameDay('shares', '2026-10-05') === '2026-10-06',
   'a shares ticket is for the next weekday - Friday, Saturday and Sunday all point at Monday');
ok(markets.nextGameDay('shares', '2026-04-02') === '2026-04-07' && markets.nextGameDay('shares', '2026-04-30') === '2026-05-04' && markets.nextGameDay('shares', '2026-12-24') === '2026-12-28'
   && markets.nextGameDay('shares', '2027-12-23') === '2027-12-24' && markets.nextGameDay('shares', '2026-12-31') === '2027-01-04', 'Euronext holidays are skipped: Easter, 1 May, Christmas, New Year; a half day is a session');
const perYear = (year) => [...markets.EURONEXT_CLOSED].filter((d) => d.startsWith(year));
ok(perYear('2026').join() === '2026-01-01,2026-04-03,2026-04-06,2026-05-01,2026-12-25' && perYear('2027').join() === '2027-01-01,2027-03-26,2027-03-29'
   && perYear('2025').join() === '2025-01-01,2025-04-18,2025-04-21,2025-05-01,2025-12-25,2025-12-26' && [...markets.EURONEXT_CLOSED].every((d) => ![0, 6].includes(new Date(d).getUTCDay()))
   && markets.EURONEXT_HALF_DAYS.has('2026-12-24') && markets.EURONEXT_HALF_DAYS.has('2026-12-31') && !markets.EURONEXT_HALF_DAYS.has('2027-12-25') && markets.EURONEXT_PUBLISHED_YEARS.has('2026'),
   'the closures follow the rule: 2026 as Euronext published it, a weekend holiday is no closure');
ok(markets.nextGameDay('crypto', 'soon') === null && markets.nextGameDay('crypto', '2026-02-30') === null && markets.nextGameDay('crypto', '2026-13-01') === null && markets.closeMoment('shares', null) === null, 'malformed and impossible dates give null, not a roll-over');
// the moments in Belgian time (brusselsText, as dayStatus and dayStatusWeek say them)
const belgian = (moment) => markets.brusselsText(moment);
ok(markets.brusselsText(new Date('2026-10-03T08:29:00Z'), true) === '10:29 Belgian time on Sat 03/10' && markets.brusselsText(new Date('bad')) === null && markets.brusselsText('2026-10-03') === null,
   `a moment in Belgian time, with its date: ${markets.brusselsText(new Date('2026-10-03T08:29:00Z'), true)}`);
ok(markets.closeMoment('crypto', '2026-10-03').toISOString() === '2026-10-04T00:00:00.000Z' && belgian(markets.closeMoment('crypto', '2026-10-03')) === '02:00 Belgian time'
   && belgian(markets.closeMoment('crypto', '2026-12-10')) === '01:00 Belgian time', 'a crypto day closes at 00:00 UTC: 02:00 Belgian time in summer, 01:00 in winter');
ok(belgian(markets.closeMoment('crypto', '2026-10-24')) === '02:00 Belgian time' && belgian(markets.closeMoment('crypto', '2026-10-25')) === '01:00 Belgian time'
   && belgian(markets.closeMoment('crypto', '2027-03-27')) === '01:00 Belgian time', 'the Belgian clock-change nights are computed, not assumed');
ok(belgian(markets.closeMoment('shares', '2026-10-05')) === '17:30 Belgian time' && belgian(markets.closeMoment('shares', '2026-12-10')) === '17:30 Belgian time'
   && markets.closeMoment('shares', '2026-10-05').toISOString() === '2026-10-05T15:30:00.000Z' && markets.closeMoment('shares', '2026-12-10').toISOString() === '2026-12-10T16:30:00.000Z'
   && markets.closeMoment('shares', '2027-03-29').toISOString() === '2027-03-29T15:30:00.000Z', `Euronext closes at 17:30 Belgian time, in summer and in winter: ${belgian(markets.closeMoment('shares', '2026-10-05'))}`);
ok(belgian(markets.closeMoment('shares', '2026-12-24')) === '14:00 Belgian time' && markets.closeMoment('shares', '2026-12-31').toISOString() === '2026-12-31T13:00:00.000Z',
   `a half day closes at 14:00: ${belgian(markets.closeMoment('shares', '2026-12-24'))}`);
ok(belgian(markets.openMoment('shares', '2026-10-05')) === '09:00 Belgian time' && markets.openMoment('shares', '2026-10-23').toISOString() === '2026-10-23T07:00:00.000Z'
   && markets.openMoment('shares', '2026-10-26').toISOString() === '2026-10-26T08:00:00.000Z' && belgian(markets.openMoment('shares', '2026-12-24')) === '09:00 Belgian time',
   `the Euronext open is 09:00 Belgian time, on either side of the clock change: ${belgian(markets.openMoment('shares', '2026-10-26'))}`);
ok(markets.openMoment('crypto', '2026-10-03').toISOString() === '2026-10-03T00:00:00.000Z', 'a crypto day opens at 00:00 UTC');
ok(markets.dayStatus('crypto', '2026-10-03', new Date('2026-10-03T09:00:00Z')) === 'the UTC day 2026-10-03 is running now, 9 hours in; it closes at 02:00 Belgian time'
   && markets.dayStatus('crypto', '2026-10-03', new Date('2026-10-04T05:00:00Z')).startsWith('the UTC day 2026-10-03 has already closed (02:00 Belgian time)')
   && markets.dayStatus('shares', '2026-10-05', new Date('2026-10-03T09:00:00Z')) === 'the Euronext session of Monday 2026-10-05 has not opened yet - it opens at 09:00 Belgian time and closes at 17:30 Belgian time'
   && markets.dayStatus('shares', '2026-10-05', new Date('2026-10-05T08:30:00Z')).includes('is running now, 1.5 hours in')
   && markets.dayStatus('shares', '2026-10-05', new Date('2026-10-05T16:00:00Z')).includes('has already closed') && markets.dayStatus('crypto', 'bad', new Date()) === null, 'the day status follows the clock');

// the open-to-close book for shares (4 Oct 2026), and the same rules with shorts on
const sharesRecord = { ...record, market: 'shares',
  models: [{ ...record.models[0], open_total: 9.5, open_trades: 12, open_wins: 7, open_win_rate: 0.5833, open_per_trade: 0.7917 }, record.models[1]],
  trading: { ...record.trading, currency: 'USD', open_rule: 'open to close',
    open: { models: { 'Markov Model': [['2026-09-30', 3.0, 3.0], ['2026-10-01', 6.5, 9.5]] }, benchmark: [['2026-09-30', 1.0, 1.0], ['2026-10-01', 2.0, 3.0]] } } };
// with shorts on (MarketSettle.ledger "short"): the same rules, a lower-half bin sold first; the fixture's shares record carries them
const shortedRecord = { ...sharesRecord,
  models: [{ ...sharesRecord.models[0], short_total: 4.25, short_trades: 20, short_win_rate: 0.55, short_per_trade: 0.2125, short_hold_total: 3.1, short_open_total: -1.2 }, sharesRecord.models[1]],
  trading: { ...sharesRecord.trading, short_rule: 'with shorts on',
    short: { daily: { models: { 'Markov Model': [['2026-09-30', 2.0, 2.0], ['2026-10-01', 2.25, 4.25]] }, benchmark: [['2026-09-30', -1.5, -1.5], ['2026-10-01', -2.6, -4.1]] }, hold: { models: { 'Markov Model': [['2026-09-30', 1.0, 1.0], ['2026-10-01', 2.1, 3.1]] } },
             open: { models: { 'Markov Model': [['2026-09-30', -0.5, -0.5], ['2026-10-01', -0.7, -1.2]] } } } } };
const sharesView = markets.describeMarket(sharesRecord);
ok(sharesView.trading.open && sharesView.trading.open.models['Markov Model'].length === 2 && sharesView.trading.openRule === 'open to close' && sharesView.models[0].openTotal === 9.5
   && view.trading.open === null && view.models[0].openTotal === null, 'the open-to-close book is read when present and absent otherwise');

// position sizes (the RL Position Model): the view carries the size next to the bin
const sizedRecord = { ...record, next: { ...record.next, instruments: { ...record.next.instruments,
  BTC: { ...record.next.instruments.BTC, predictions: record.next.instruments.BTC.predictions.map((p) => (p.model === 'Markov Model' ? { ...p, size: 1.5 } : p))
    .concat([{ model: 'RL Position Model', bin: 6, direction: 1, price: 84800, low: 84300, high: 85100, size: 0 }]) } } } };
const sizedView = markets.describeMarket(sizedRecord);
ok(sizedView.instruments[0].next[0].size === 1.5 && sizedView.instruments[0].next[2].model === 'RL Position Model' && sizedView.instruments[0].next[2].size === 0, 'a sized call carries its size, a size of 0 included');
ok(markets.describeMarket(record).instruments[0].next[0].size === null, 'a plain row has no size');

// shorts in the paper books
const shortedView = markets.describeMarket(shortedRecord);
ok(shortedView.trading.short && Object.keys(shortedView.trading.short).sort().join() === 'daily,hold,open' && shortedView.trading.short.daily.models['Markov Model'][1].total === 4.25 && shortedView.trading.short.daily.sold[1].total === -4.1 && shortedView.trading.short.hold.sold.length === 0
   && shortedView.models[0].shortTotal === 4.25 && shortedView.models[0].shortHoldTotal === 3.1 && view.trading.short === null && view.models[0].shortTotal === null, 'the long-and-short books are read when present');

// the followed-plan record (MarketSettle.followed_plan, 13 Oct 2026): live days apart from the back-built ones
const followed = markets.describeMarket({ ...sharesRecord, trading: { ...sharesRecord.trading, followed: { rule: 'open', min_trades: 10, first_live: '2026-10-01', total: 1.5, market_total: -2, live_total: 1.5, live_market: -2, live_days: 1, live_positions: 2,
  points: [['2026-09-30', 'Markov Model', 'book', 2, 0, 0, false, 1.1], ['2026-10-01', 'Markov Model', 'exact', 2, 1.5, 1.5, true, -2, { BTC: 1.5 }], ['short', 1], 'bad'] } } }).trading.followed;
ok(followed && followed.rule === 'open' && followed.minTrades === 10 && followed.firstLive === '2026-10-01' && followed.liveTotal === 1.5 && followed.liveMarket === -2 && followed.liveDays === 1 && followed.livePositions === 2
   && followed.points.length === 2 && followed.points[0].live === false && followed.points[1].live === true && followed.points[1].pickedBy === 'exact' && followed.points[1].market === -2
   && followed.points[1].bySymbol.BTC === 1.5 && Object.keys(followed.points[0].bySymbol).length === 0 && view.trading.followed === null,
   `the followed record keeps its live days, totals and per-instrument money; a malformed point is dropped: ${JSON.stringify(followed)}`);
const backBuilt = markets.describeFollowed({ rule: 'daily', first_live: null, points: [['2026-09-30', null, null, 2, 0.5, 0.5, false, 1.1]] });
ok(backBuilt.rule === 'daily' && backBuilt.firstLive === null && backBuilt.liveDays === 0 && backBuilt.points[0].model === null && markets.describeFollowed({ rule: 'x', points: 7 }) === null
   && markets.describeFollowed({ rule: 'x', points: [] }).rule === 'daily', 'a record with no live day yet has no first live day; a record without points is none');

// the week game (M5): its view rides along with the daily one; the week's clock and its guarded book
const weekRecord = { ...record, market: 'cryptoweek', newest_game_day: '2026-09-27',
  models: [{ ...record.models[0], days: 12, trades: 25, pnl_cash_total: 7.5 }, record.models[1]],
  instruments: [{ ...record.instruments[0], last_close: 83000, last_date: '2026-09-27', closes: [['2026-09-20', 82000], ['2026-09-27', 83000]], edges: [null, null], moves: [null, null], course: {} }, record.instruments[1]],
  next: { made_on: '2026-09-27', made_at: '2026-09-28T07:40:00+00:00', for: 'the next week', instruments: {
    BTC: { last_close: 83000, last_date: '2026-09-27', predictions: [{ model: 'Markov Model', bin: 7, direction: 1, price: 85000, low: 84200, high: 85900, size: null }, { model: 'Odd Model', bin: 3, direction: -1, price: 82500, low: 82000, high: 82900, size: null }] } } },
  trading: { ...record.trading, dates: ['2026-09-20', '2026-09-27'] } };
const weekView = markets.describeMarket(weekRecord);
const withWeek = markets.describeMarket(record, { week: weekView });
ok(withWeek.week && withWeek.week.market === 'cryptoweek' && markets.describeMarket(record).week === null && markets.describeMarket(record, { week: { nonsense: true } }).week === null, 'the week view rides along when it is a market view');

// the books Today's plan and the week card follow (pickPlan, pickWeek, read by api.js, admin.js and workbench.js): the
// best book under the market's rule from MIN_PLAN_TRADES / MIN_WEEK_TRADES positions on; before that, the best exact rate
const planOf = (rec, market) => markets.pickPlan(markets.describeMarket(rec), market);
const weekOf = (rec, market) => markets.pickWeek(markets.describeMarket(rec), market);
const cryptoPlan = planOf({ ...record, models: [record.models[0], { ...record.models[1], trades: 30, pnl_cash_total: 20 }] }, 'crypto');
ok(markets.MIN_PLAN_TRADES === 10 && markets.MIN_WEEK_TRADES === 5 && cryptoPlan.model.name === 'Odd Model' && cryptoPlan.byBook === true && cryptoPlan.key === 'pnlCash'
   && cryptoPlan.ruleName === 'daily round trip', 'crypto: the plan follows the best daily book with 10 positions, not the best exact rate');
const youngPlan = planOf({ ...record, models: [{ ...record.models[0], trades: 9 }, { ...record.models[1], trades: 9, pnl_cash_total: 20 }] }, 'crypto');
ok(youngPlan.model.name === 'Markov Model' && youngPlan.byBook === false, 'no daily book with 10 positions yet: the plan follows the best exact rate');
const sharesPlan = planOf(sharesRecord, 'shares');
ok(sharesPlan.model.name === 'Markov Model' && sharesPlan.byBook === true && sharesPlan.key === 'openTotal' && sharesPlan.ruleName === 'open to close'
   && planOf({ ...sharesRecord, models: [{ ...sharesRecord.models[0], open_trades: 3 }, sharesRecord.models[1]] }, 'shares').byBook === false,
   'shares: the plan follows the open-to-close book, not the daily one, and not before it has 10 positions');
const cryptoWeek = markets.pickWeek(weekView, 'crypto');
ok(cryptoWeek.model.name === 'Markov Model' && cryptoWeek.byBook === true && cryptoWeek.ruleName === 'weekly round trip', 'crypto: the week card follows the weekly book');
const sharesWeekOf = (oddTrades) => weekOf({ ...weekRecord, market: 'sharesweek',
  models: [{ ...weekRecord.models[0], open_total: 3.2, open_trades: 4 }, { ...weekRecord.models[1], open_total: 9, open_trades: oddTrades }] }, 'shares');
ok(sharesWeekOf(5).model.name === 'Odd Model' && sharesWeekOf(5).byBook === true && sharesWeekOf(5).key === 'openTotal' && sharesWeekOf(5).ruleName === 'Monday open to Friday close'
   && sharesWeekOf(4).model.name === 'Markov Model' && sharesWeekOf(4).byBook === false,
   'shares: the week card follows the Monday open to Friday close book from 5 positions on, the best exact rate before');
// --- the plan's rule from PLAN_RULE_FROM on (2026-12-22, audit js-numbers-1) -----------------------------------------
// Every test above is dated before the break, so it holds the OLD rule (the series before the break is unchanged).
// From the break on the plan follows the row with the highest edge bound above zero, and otherwise waits.
{
  const after = (models, extra = {}) => ({ ...record, ...extra, models, next: { ...record.next, made_on: '2026-12-27' } });
  const row = (name, m) => ({ ...record.models[0], name, ...m });
  // the old rule's favourite: the fewest positions, the highest total, no edge; the busier row is ahead of the market per position
  const idle = row('Idle Model', { trades: 12, pnl_cash_total: -8, plan_days: 40, plan_positions: 12, plan_edge: -0.4, plan_edge_se: 0.9, plan_bound: -1.3 });
  const edge = row('Edge Model', { trades: 97, pnl_cash_total: -90, plan_days: 40, plan_positions: 97, plan_edge: 0.82, plan_edge_se: 0.05, plan_bound: 0.77 });
  const young = row('Young Model', { trades: 30, pnl_cash_total: -3, plan_days: 9, plan_positions: 30, plan_edge: 2, plan_edge_se: 0.1, plan_bound: 1.9 });
  const thin = row('Thin Model', { trades: 9, pnl_cash_total: -1, plan_days: 40, plan_positions: 9, plan_edge: 3, plan_edge_se: 0.1, plan_bound: 2.9 });
  const before = planOf({ ...record, models: [idle, edge, young, thin] }, 'crypto');
  ok(markets.PLAN_RULE_FROM === '2026-12-28' && before.edgeRule === false && before.state === 'book' && before.model.name === 'Young Model',
    `before the break the old rule stands: the highest total with 10 positions (${before.model.name})`);
  const pick = planOf(after([idle, edge, young, thin]), 'crypto');
  ok(pick.edgeRule === true && pick.state === 'book' && pick.byBook === true && pick.model.name === 'Edge Model' && pick.ruleFrom === '2026-12-28' && pick.key === 'pnlCash',
    `from the break the plan follows the row ahead of the market per position, not the one that trades least: ${pick.model && pick.model.name}`);
  const waits = planOf(after([idle, young, thin, row('Zero Model', { plan_days: 40, plan_positions: 200, plan_edge: 0, plan_edge_se: 0, plan_bound: 0 })]), 'crypto');
  ok(waits.state === 'wait' && waits.model === null && waits.byBook === false && waits.edgeRule === true,
    'no bound above zero among the rows with the minimum days and positions: the plan waits, it does not fall back to a row');
  ok(planOf(after(record.models), 'crypto').state === 'wait', 'a record without the figures (exported before the change) read after the break: wait, never a guess');
  // the record's own rule_from wins over the constant: a record that says its picks follow the edge rule since an earlier day
  const early = markets.pickPlan(markets.describeMarket({ ...record, models: [idle, edge], trading: { ...record.trading, followed: { rule: 'daily', rule_from: '2026-10-01', points: [] } } }), 'crypto');
  ok(early.edgeRule === true && early.ruleFrom === '2026-10-01' && early.model.name === 'Edge Model', 'the record says since when its picks follow the edge rule');
  // equal bounds keep the record's model order (MarketSettle.plan_pick's tie-break)
  ok(markets.pickByEdge([{ name: 'A', planBound: 0.5, planDays: 12, planPositions: 20 }, { name: 'B', planBound: 0.5, planDays: 12, planPositions: 20 }], 10).name === 'A'
     && markets.pickByEdge([], 10) === null, 'ties keep the model order');
  // the week card: the same rule on the week game's figures, five positions; its card's day is the week's first
  const weekAfter = { ...weekRecord, next: { ...weekRecord.next, made_on: '2026-12-27' },
    models: [row('Idle Model', { plan_days: 12, plan_positions: 4, plan_bound: 3 }), row('Edge Model', { plan_days: 12, plan_positions: 5, plan_edge: 1, plan_edge_se: 0.5, plan_bound: 0.5 })] };
  const wk = weekOf(weekAfter, 'crypto');
  ok(wk.state === 'book' && wk.model.name === 'Edge Model' && wk.ruleName === 'weekly round trip' && weekOf({ ...weekAfter, models: [weekAfter.models[0]] }, 'crypto').state === 'wait',
    'the week card follows the same rule from five positions on');
}
// ONE rule in two languages: MarketSettle.followed_plan's own pick against markets.pickPlan on the record it exported
// (the self-check's falling market: an idle row with the highest total, a row whose positions beat the market's, the
// market itself) - before the break, after it, and when no book is ahead.
{
  const { execFileSync } = require('child_process');
  const code = [
    'import json, tempfile',
    'from src.MarketSettle import _plan_fixture',
    'out = {}',
    'for name, thin, rule_from in (("old", False, "2999-01-01"), ("edge", False, "2000-01-01"), ("wait", True, "2000-01-01")):',
    '    with tempfile.TemporaryDirectory() as root:',
    '        out[name] = _plan_fixture(root, thin=thin, rule_from=rule_from)',
    '    with tempfile.TemporaryDirectory() as root:',
    '        out["week_" + name] = _plan_fixture(root, thin=thin, rule_from=rule_from, game="cryptoweek")',
    'print(json.dumps(out))',
  ].join('\n');
  const fixtures = JSON.parse(execFileSync('python3', ['-c', code], { cwd: path.join(__dirname, '..'), encoding: 'utf-8', maxBuffer: 64 * 1024 * 1024,
    env: { ...process.env, PYTHONDONTWRITEBYTECODE: '1', CUDA_VISIBLE_DEVICES: '-1' } }));
  const same = (name) => {
    const rec = fixtures[name];
    const v = markets.describeMarket(rec);
    const js = markets.pickPlan(v, 'crypto');
    const py = rec.trading.followed;
    ok((js.model ? js.model.name : null) === py.next_pick && (js.state === 'wait' ? 'wait' : (js.byBook ? 'book' : 'exact')) === py.next_picked_by
       && js.edgeRule === (py.next_rule === 'edge') && v.trading.followed.nextPick === py.next_pick,
      `${name}: markets.pickPlan and MarketSettle.followed_plan name the same row: ${js.model ? js.model.name : null} (${js.state}) / ${py.next_pick} (${py.next_picked_by})`);
    return { js, py, v };
  };
  const oldRule = same('old');
  const edgeRule = same('edge');
  const waitRule = same('wait');
  // the week card: markets.pickWeek on the week game's record against the week followed_plan's own pick, from five positions on
  const sameWeek = (name) => {
    const rec = fixtures[`week_${name}`];
    const js = markets.pickWeek(markets.describeMarket(rec), 'crypto');
    const py = rec.trading.followed;
    ok(rec.market === 'cryptoweek' && py.min_trades === markets.MIN_WEEK_TRADES && (js.model ? js.model.name : null) === py.next_pick
       && (js.state === 'wait' ? 'wait' : (js.byBook ? 'book' : 'exact')) === py.next_picked_by && js.edgeRule === (py.next_rule === 'edge'),
      `week, ${name}: markets.pickWeek and MarketSettle.followed_plan name the same row: ${js.model ? js.model.name : null} (${js.state}) / ${py.next_pick} (${py.next_picked_by})`);
    return py.next_pick;
  };
  ok(sameWeek('old') === 'Idle Model' && sameWeek('edge') === 'Edge Model' && sameWeek('wait') === null, 'the week fixture tells the rules apart as the daily one does');
  ok(oldRule.py.next_pick === 'Idle Model' && edgeRule.py.next_pick === 'Edge Model' && waitRule.py.next_pick === null,
    'the fixture tells the rules apart: the old one follows the idle row, the edge rule the row ahead of the market, and it waits when none is');
  // what the old rule rewarded: the followed row had the fewest positions of the three and no edge
  const m = Object.fromEntries(oldRule.v.models.map((x) => [x.name, x]));
  ok(m['Idle Model'].trades < m['Edge Model'].trades && m['Idle Model'].pnlCash > m['Edge Model'].pnlCash && m['Edge Model'].planBound > 0 && !(m['Idle Model'].planBound > 0)
     && Math.abs(m['Always Model'].planEdge) < 1e-9, 'the idle row has the highest total and the fewest positions; only the busy row is ahead of the market per position');
  // the wait state on the record itself: no row on the points, and the fields the readers of the record use
  const wf = waitRule.v.trading.followed;
  ok(wf.nextPick === null && wf.nextPickedBy === 'wait' && wf.points.every((p) => p.model === null && p.pickedBy === 'wait' && p.positions === 0 && p.marketPositions === 5 && p.exposure === 0)
     && wf.ruleFrom === '2000-01-01' && wf.minDays === 10 && wf.window === 60 && wf.marginSe === 3,
    'a waiting plan: no row, no position on any point; the market positions are there for the yardstick');
  // the chance line travels with the record: every row of the fixture carries its own line, and the design's 10% stays apart
  ok(edgeRule.v.models.every((x) => x.line.exact !== null && x.line.positions === 200) && edgeRule.v.chance.exact === 0.1 && edgeRule.v.chanceLine.kind === 'column_frequency'
     && edgeRule.v.daily.every((d) => typeof d.chance_exact === 'number'), 'the exported record carries each row\'s line and the per-day line');
  // the perfect row is far above its line; the idle row and the always-long row are not marked on a bare inequality
  ok(m['Edge Model'].aboveExact && m['Edge Model'].aboveAdjacent && !m['Idle Model'].aboveExact, 'only a rate beyond the margin over the row\'s own line is marked');
  // the same exposure as the plan (matchedExposure): the edge row's followed days against as many positions at the day's mean
  const f = edgeRule.v.trading.followed;
  const live = markets.followedItems(f.points, 5);
  const mm = markets.matchedExposure(live.items);
  ok(live.approximate === false && mm.days === 40 && mm.marketPositions === 200 && mm.exposure === f.points.reduce((s, p) => s + p.positions, 0) && mm.verdict === 'ahead' && mm.diff > 0
     && mm.matched < 0 && mm.market < mm.matched, `the row ahead per position reads ahead on matched exposure: ${JSON.stringify(mm)}`);
}
// matchedExposure by hand (2026-12-22, audit js-numbers-3): three days, five instruments. The plan held 1, 0 and 2
// positions; the market made -10, +5 and -20 over five positions a day. Buying everything: -25 over 15 positions. The
// same exposure: 1 x -2 + 0 + 2 x -4 = -10. The plan made -9: the old line read "16 better", matched it is +1.
{
  const items = [{ pnl: -3, exposure: 1, market: -10, marketPositions: 5 }, { pnl: 0, exposure: 0, market: 5, marketPositions: 5 }, { pnl: -6, exposure: 2, market: -20, marketPositions: 5 }];
  const m = markets.matchedExposure(items);
  ok(m.days === 3 && m.plan === -9 && m.matched === -10 && m.diff === 1 && m.market === -25 && m.marketPositions === 15 && m.exposure === 3 && m.unmatched === 0,
    `the yardstick holds as many positions as the plan: ${JSON.stringify(m)}`);
  // the differences per day are -1, 0, +2: se = sqrt(3/2 x ((-1 - 1/3)^2 + (0 - 1/3)^2 + (2 - 1/3)^2)) = 2.65: inside it, so no 'ahead'
  ok(Math.abs(m.se - Math.sqrt(1.5 * (16 / 9 + 1 / 9 + 25 / 9))) < 1e-12 && m.verdict === 'no difference', `inside one standard error there is no better or worse: ${m.se}`);
  ok(markets.matchedExposure(items.map((x) => ({ ...x, pnl: x.pnl + 4 * x.exposure }))).verdict === 'ahead' && markets.matchedExposure(items.map((x) => ({ ...x, pnl: x.pnl - 4 * x.exposure }))).verdict === 'behind',
    'outside it the verdict is ahead or behind');
  const one = markets.matchedExposure([items[0]]);
  ok(one.days === 1 && one.se === null && one.verdict === null && markets.matchedExposure([]).days === 0 && markets.matchedExposure(null).diff === 0, 'one day has no spread: no verdict');
  // a day the plan held something but the market's figures are missing is left out, never held against nothing
  const gap = markets.matchedExposure([...items, { pnl: 7, exposure: 1, market: null, marketPositions: 0 }]);
  ok(gap.unmatched === 1 && gap.plan === -9 && gap.days === 3, 'an unmatched day stays out of both sides');
  // a record from before the change: the position count and the active instruments stand in, and the result says so
  const old = markets.followedItems([{ pnl: -3, positions: 1, market: -10, marketPositions: null, exposure: null }], 5);
  ok(old.approximate === true && old.items[0].exposure === 1 && old.items[0].marketPositions === 5, 'an older record is matched on its position count, flagged approximate');
}
// The web's own margin (web/src/margin.ts, 2026-12-22): the tag "above chance" on the admin Models drawer's multi-pick
// rates was a bare rate > level. It is the rule of aboveLine: beyond the one-sided margin, with the minimum draws.
{
  let margin = null;
  try {
    const esbuild = require(path.join(__dirname, '..', 'web', 'node_modules', 'esbuild'));
    const src = fs.readFileSync(path.join(__dirname, '..', 'web', 'src', 'margin.ts'), 'utf-8');
    const m = { exports: {} };
    new Function('module', 'exports', esbuild.transformSync(src, { loader: 'ts', format: 'cjs' }).code)(m, m.exports);
    margin = m.exports;
  } catch (e) {
    console.log(`markets.test.js: the margin.ts checks are skipped (${String(e.message).split('\n')[0]})`);
  }
  if (margin) {
    // a lotto row at 3+ hits on 2.0% of 60 draws against a chance of 1.9%: the old tag (2.0 > 1.9), no tag now - the
    // margin at 60 draws is 1.6449 x sqrt(0.019 x 0.981 / 60) = 2.9 points
    ok(0.02 > 0.019 && !margin.aboveLevel(0.02, 0.019, 60) && !margin.aboveLevel(0.047, 0.019, 60) && margin.aboveLevel(0.05, 0.019, 60),
      'a rate is tagged only beyond the margin over its level');
    ok(!margin.aboveLevel(0.9, 0.019, 9) && margin.aboveLevel(0.9, 0.019, 10) && !margin.aboveLevel(null, 0.1, 50) && !margin.aboveLevel(0.5, null, 50) && !margin.aboveLevel(0.5, 0.1, null)
      && !margin.aboveLevel(0.5, 1.2, 50), 'under ten draws, or without a rate, a level or a count, nothing is tagged');
    let same = 0;
    for (const rate of [0, 0.05, 0.1, 0.149, 0.2, 0.23, 0.3, 0.5, 1]) for (const level of [0, 0.019, 0.1, 0.149, 0.419, 0.5, 1]) for (const n of [1, 9, 10, 60, 600]) {
      same += margin.aboveLevel(rate, level, n) === markets.aboveLine(rate, level, n, n) ? 1 : 0;      // n scored slots over n days
    }
    ok(same === 9 * 7 * 5 && margin.MARGIN_Z === markets.CHANCE_Z && margin.MARGIN_MIN === markets.MIN_RANK_DAYS, `margin.ts and markets.aboveLine give the same answer on ${same} of 315 cases`);
  }
}
ok(markets.dayStatusWeek(new Date('2026-10-19T14:00:00Z'), new Date('2026-10-19T13:30:00Z'), new Date('2026-10-23T20:00:00Z')).startsWith('the week is running, 0.5 h in'), 'a week under a day old counts hours, not 0 days');
ok(markets.dayStatusWeek(new Date('2026-10-20T13:40:00Z'), new Date('2026-10-19T13:30:00Z'), new Date('2026-10-23T20:00:00Z')).startsWith('the week is running, 1 day in'), 'one day in reads 1 day');
{
  const g = markets.describeGuarded({ rule: 'guard', points: [['2026-10-11', 'GARCH Model', 2, -3.5, -3.5, true, -31.98, {}, [], true], ['2026-08-30', 'X', 1, 1, 1, false, 2, {}, [], false], 'bad'] });
  ok(g && g.points.length === 2 && g.forwardFrom === '2026-10-19' && g.points[0].live === true && g.points[0].market === -31.98 && g.points[1].guarded === false
     && markets.describeGuarded(null) === null && markets.GUARD_SHOWN_FROM === '2026-10-26',
     `the guarded book is read for the Admin card, forward_from defaulting to 19 Oct: ${JSON.stringify(g)}`);
  // the sell rule (2026-12-22, audit markets-5): an older record is the close rule and its own old line; a new one says its rule per week
  ok(g.points[0].sell === 'close' && g.points[0].closePnl === -3.5 && g.sellFrom === null && g.ruleEntry === '', 'a record from before the sell rule\'s break reads as the close rule');
  const g2 = markets.describeGuarded({ rule: 'guard', rule_entry: 'entry rule', sell_from: '2026-12-28', points: [['2027-01-03', 'M', 2, -1.5, -1.5, true, -9, {}, [], true, 'entry', -4.25], ['2026-12-27', 'M', 1, 2, 2, true, 1, {}, [], true, 'close', 2]] });
  ok(g2.sellFrom === '2026-12-28' && g2.ruleEntry === 'entry rule' && g2.points[0].sell === 'entry' && g2.points[0].closePnl === -4.25 && g2.points[1].sell === 'close' && g2.points[1].closePnl === 2,
    'each week says which rule sold it and keeps the old rule\'s money as its own line');
  // when the entry-sell rule sells: a share at the open, a coin at 09:00 Belgian time (winter and summer)
  ok(markets.entrySellMoment('shares', '2027-01-05').toISOString() === '2027-01-05T08:00:00.000Z' && markets.entrySellMoment('crypto', '2027-01-05').toISOString() === '2027-01-05T08:00:00.000Z'
     && markets.entrySellMoment('crypto', '2027-07-05').toISOString() === '2027-07-05T07:00:00.000Z' && markets.entrySellMoment('crypto', 'x') === null, 'the sale\'s moment in Belgian time');
}
ok(markets.weekEnd('crypto', '2026-10-04') === '2026-10-11' && markets.weekEnd('shares', '2026-10-02') === '2026-10-09' && markets.weekEnd('shares', '2026-12-18') === '2026-12-24' && markets.weekEnd('shares', '2026-11-20') === '2026-11-27' && markets.weekEnd('crypto', 'bad') === null,
   'the week ends on the next Sunday for crypto and on the week\'s last session for shares, holidays skipped');

// the order book (src/MarketOrders.py, 30 Oct 2026): read tolerantly, a malformed order or point dropped, never thrown
{
  ok(markets.ORDERS_SHOWN_FROM === '2026-11-02' && markets.ORDER_VARIANT_PRIMARY === 'edge', 'the order card is on the user page from Mon 2 Nov 2026 (31 Oct 2026); the primary is edge');
  ok([null, undefined, [], 'x', 3].every((x) => markets.describeOrders(x) === null), 'no order block, no order book');
  const empty = markets.describeOrders({});
  ok(empty && empty.game === 'day' && empty.primary === 'edge' && Object.keys(empty.books).length === 0 && empty.now === null && empty.late === null
     && empty.record.shown.length === 0 && empty.benchmark.points.length === 0, `an empty block reads as an empty book: ${JSON.stringify(empty)}`);
  const good = { interval: '2026-10-15', days: ['2026-10-15', 'bad'], symbol: 'BTC', model: 'GARCH Model', bin: 6, variant: 'edge', kind: 'main', status: 'closed',
    published_at: '2026-10-15T09:09:36+00:00', estimated: true, entry_price: 81375.65, limit: 82085.15, limit_pct: 0.868, exit_kind: 'limit',
    exit_at: '2026-10-15T15:00:00+00:00', exit_price: 82085.15, move: 0.008681, money: 0.671, rolls: 0, live: true };
  const o = markets.describeOrders({
    market: 'crypto', game: 'day', since: '2026-10-13', primary: 'edge', constants: { min_gap: 0.003, stake: 100, late_min_gap: 'x' },
    variant_log: [['2026-10-30', 'edge', 'pre-registered'], ['bad'], null],
    books: { edge: { orders: [good, { ...good, status: 'weird' }, { ...good, interval: '15 Oct' }, { ...good, symbol: null }, null, 'x',
      { ...good, interval: '2026-10-16', days: [], status: 'open', money: 5, exit_kind: 'nonsense' }], stats: { orders: 2, total: '3.75', skips: { 'already reached': 4, bad: 'x' } } },
      broken: 'x' },
    reference: null, benchmark: { points: [['2026-10-15', 5, -18.39, true], ['2026-10-16', 5, null, true], 'bad'], stats: {} },
    record: { shown: [['2026-10-15', 'edge'], [3, 'edge']], stats: null },
    publications: [['2026-10-14', '2026-10-15', '2026-10-15T09:09:36+00:00', true], ['x']],
    coverage: { BTC: { '1h_first': '2026-10-14T07:00:00+00:00', '1h_bars': 399 }, ETH: 'bad' },
    now: { interval: '2026-10-16', symbols: { BTC: { status: 'buy now', limit: 82000 }, ETH: { limit: 1 }, SOL: null }, late: { BTC: { shown: true, gap_pct: 2.1 }, X: 3 } },
  });
  const edge = o.books.edge;
  ok(edge && edge.orders.length === 2 && !o.books.broken && edge.orders[0].days.join() === '2026-10-15' && edge.orders[1].days.join() === '2026-10-16'
     && edge.orders[1].money === null && edge.orders[1].exitKind === null && edge.orders[0].exitKind === 'limit' && edge.orders[0].money === 0.671,
     `malformed orders are dropped, an open order has no money, an unknown exit kind none: ${JSON.stringify(edge.orders)}`);
  ok(edge.stats.total === 3.75 && edge.stats.skips['already reached'] === 4 && edge.stats.skips.bad === undefined && edge.stats.closed === 0 && o.constants.lateMinGap === null && o.constants.minGap === 0.003,
     'stats and constants read as numbers or null');
  ok(o.variantLog.length === 1 && o.benchmark.points.length === 1 && o.record.shown.length === 1 && o.publications.length === 1 && o.coverage.BTC.bars1h === 399 && !o.coverage.ETH,
     'the log, the benchmark, the shown variants, the publications and the coverage drop malformed points');
  ok(o.now && o.now.symbols.BTC.status === 'buy now' && !o.now.symbols.ETH && !o.now.symbols.SOL && o.now.late.BTC.shown === true && o.now.late.BTC.gapPct === 2.1 && !o.now.late.X,
     'the running card keeps its well-formed coins');
  // the day's newcomer ledger (31 Oct 2026): a book like the others, kind kept; a roll card's newcomer state, malformed parts dropped
  ok(o.newcomer === null && empty.newcomer === null && o.now.symbols.BTC.newcomer === null && o.now.symbols.BTC.newcomersHeld.length === 0, 'no newcomer block: null, never thrown');
  const nc = markets.describeOrders({ game: 'day', newcomer_rule: 'r', newcomer: { edge: { orders: [{ ...good, kind: 'newcomer' }, { ...good, kind: 'odd' }, null], stats: { orders: 2 } }, bad: 3 },
    now: { interval: '2026-10-16', symbols: { BTC: { status: 'hold (rolled)', newcomer: { status: 'buy now', limit: 82000, entry_price: 81000, limit_pct: 1.2 },
      newcomers_held: [['2026-10-15', 80900], ['bad', 1], 'x'] }, ETH: { status: 'hold (rolled)', newcomer: { status: 'held' } } } } });
  ok(nc.newcomerRule === 'r' && nc.newcomer.edge.orders.length === 2 && nc.newcomer.edge.orders[0].kind === 'newcomer' && nc.newcomer.edge.orders[1].kind === 'main' && !nc.newcomer.bad
     && nc.now.symbols.BTC.newcomer.entryPrice === 81000 && nc.now.symbols.BTC.newcomer.status === 'buy now' && nc.now.symbols.BTC.newcomersHeld.length === 1
     && nc.now.symbols.BTC.newcomersHeld[0].entryPrice === 80900 && nc.now.symbols.ETH.newcomer === null,
     `the newcomer ledger and a roll card's newcomer state read tolerantly: ${JSON.stringify(nc.now)}`);
  // an old record (before the order book) has no orders, and the rest of the trading block reads as before
  const old =markets.describeTrading({ stake: 100, fee_per_leg: 0.001, dates: [], models: {}, benchmark: [] });
  ok(old && old.orders === null && old.stake === 100, 'an old JSON without trading.orders reads with orders null');
  ok(markets.describeTrading({ stake: 100, orders: { game: 'week', books: { edge: { orders: [good] } } } }).orders.game === 'week', 'describeTrading adds the order book');
}

console.log(`markets.js: ${passed} checks passed`);
