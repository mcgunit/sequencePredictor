// Market rows that are no probability forecast (2026-12-22, MarketRows.py). A row that puts zero on a bin (the
// Markov row with pair scoring names four bins a slot) is marked probability_forecast false: the report leaves its
// log-score and its three log-score intervals out and reads it on its exact hit rate against the frequencies' ticket
// (vs_frequency_exact). Here: the server's reading of such a record (markets.js describeRows through admin.js rowsOf,
// the drawer and the week reading), and a report from before the mark, which must read exactly as it did.
//   TZ=Europe/Brussels node test/marketRowsForecast.test.js
'use strict';
const assert = require('assert');
const admin = require('../admin');
const markets = require('../markets');

let checks = 0;
const ok = (cond, msg) => { assert.ok(cond, msg); checks += 1; };

const iv = (mean, lo, hi, verdict) => ({ mean, lo, hi, days: 237, verdict });
const head = { market: 'crypto', generated_at: '2026-12-27T09:54:09+00:00', days_requested: 250, days_scored: 237, first_day: '2026-04-20', last_day: '2026-12-26',
  k: 10, uniform_log_score: -2.3026, probability_floor: 0.0001, reference: 'GARCH Model', frequency_reference: 'column_frequency', frequency_smoothing: 1,
  lockbox_days_withheld: 13, errors: {}, bootstrap_block: 10, frequency_below_uniform: false, side_alpha: 0.025 };
const garch = { name: 'GARCH Model', kind: 'market', days: 237, scored_days: 237, log_score: -2.208, vs_uniform: iv(0.095, 0.07, 0.12, 'better'), vs_reference: null,
  vs_frequency: iv(0.027, 0.01, 0.045, 'better'), vs_baselines: 'better', exact_rate: 0.118, probability_forecast: true, zero_bins: 0, scored_bins: 11850 };
const frequency = { name: 'column_frequency', kind: 'baseline', days: 237, scored_days: 237, log_score: -2.235, vs_uniform: iv(0.0676, 0.0476, 0.087, 'better'),
  vs_reference: iv(-0.027, -0.045, -0.01, 'worse'), vs_frequency: null, vs_baselines: null, exact_rate: 0.109, probability_forecast: true, zero_bins: 0, scored_bins: 11850 };
// the production reading of 20 Dec 2026, as the report wrote it until 2026-12-22: Markov far under uniform, 'worse' three times
const markovBefore = { name: 'Markov Model', kind: 'base', days: 237, scored_days: 237, log_score: -6.41, log_score_se: 0.09, vs_uniform: iv(-4.107, -4.29, -3.93, 'worse'),
  vs_reference: iv(-4.2, -4.4, -4.0, 'worse'), vs_frequency: iv(-4.17, -4.36, -3.99, 'worse'), vs_baselines: 'worse', exact_rate: 0.126 };
// the same row from 2026-12-22 on: marked, no log-score reading, the hit rate against the frequencies' ticket
const markovMarked = { name: 'Markov Model', kind: 'base', days: 237, scored_days: 237, log_score: null, log_score_se: null, vs_uniform: null, vs_reference: null,
  vs_frequency: null, vs_baselines: null, exact_rate: 0.126, probability_forecast: false, zero_bins: 7110, scored_bins: 11850, floored: 702,
  log_score_at_floor: -6.41, vs_frequency_exact: { mean: 0.01688, lo: -0.01013, hi: 0.04557, days: 237, verdict: 'no difference' } };
const monteCarlo = { ...markovMarked, name: 'MarkovMonteCarlo Model', exact_rate: 0.1401, zero_bins: 310, log_score_at_floor: -3.09,
  vs_frequency_exact: { mean: 0.0312, lo: 0.004, hi: 0.058, days: 237, verdict: 'better' } };

const marked = { ...head, rows: [garch, frequency, markovMarked, monteCarlo], not_probability_forecast: ['Markov Model', 'MarkovMonteCarlo Model'] };
const before = { ...head, generated_at: '2026-12-20T09:54:09+00:00',
  rows: [garch, frequency, markovBefore].map(({ probability_forecast, zero_bins, scored_bins, ...r }) => r) };

// --- the marked report ---------------------------------------------------------------
const d = markets.describeRows(marked);
const row = (name) => d.rows.find((r) => r.name === name);
ok(row('Markov Model').logScore === null && row('Markov Model').vsUniform === null && row('Markov Model').vsReference === null
  && row('Markov Model').vsFrequency === null && row('Markov Model').vsBaselines === null && row('Markov Model').exact === 0.126,
  `a marked row carries no log-score and no verdict, its hit rate stays: ${JSON.stringify(row('Markov Model'))}`);
ok(d.rows.map((r) => r.name).join() === 'GARCH Model,column_frequency,MarkovMonteCarlo Model,Markov Model',
  `rows without a log-score sort last, by exact rate: ${d.rows.map((r) => r.name).join()}`);
ok(d.comparisons.vsUniform.rows === 1 && d.comparisons.vsBaselines.rows === 1 && d.comparisons.vsFrequency.rows === 1,
  `a marked row is held against no log-score column: ${JSON.stringify(d.comparisons)}`);

const r = JSON.parse(JSON.stringify(admin.rowsOf(marked)));
ok(Array.isArray(r.notForecast) && r.notForecast.map((x) => x.row).join() === 'Markov Model,MarkovMonteCarlo Model',
  `admin.js names the rows that are no probability forecast: ${JSON.stringify(r.notForecast)}`);
ok(JSON.stringify(r.notForecast[0]) === JSON.stringify({ row: 'Markov Model', exact: 0.126, vsFrequencyExact: { mean: 0.0169, lo: -0.0101, hi: 0.0456, verdict: 'no difference' } }),
  `each with its exact rate and the paired interval against the frequencies' ticket: ${JSON.stringify(r.notForecast[0])}`);
ok(r.notForecast[1].vsFrequencyExact.verdict === 'better' && r.notForecast[1].exact === 0.14, 'a marked row can be credited on the hit rate');
ok(r.rowsTotal === 4 && r.rowsScored === 0 && r.betterThanUniform.length === 0 && r.betterThanFrequency.length === 0 && r.betterThanReference.length === 0,
  `a marked row is in none of the log-score lists and is not counted as scored: ${JSON.stringify(r)}`);
// a marked row without a paired interval (the frequency row had no ticket that week)
const bare = admin.rowsOf({ ...head, rows: [garch, { ...markovMarked, vs_frequency_exact: null }] });
ok(bare.notForecast.length === 1 && bare.notForecast[0].vsFrequencyExact === null, 'no paired interval: named, the interval null');

const drawer = admin.controlsDrawer('crypto', { rows: marked }, null).rows;
const dr = drawer.table.find((x) => x.row === 'Markov Model');
ok(dr && dr.logScore === null && dr.vsUniform === null && dr.vsFrequency === null && dr.exact === 0.126 && drawer.notForecast.length === 2,
  `the drawer: the marked row without a log-score, its hit rate kept: ${JSON.stringify(dr)}`);
const reading = admin.weekReading({ crypto: { rows: marked } }, null).games.crypto.rows;
ok(reading.rows.map((x) => x.row).join() === 'GARCH Model' && reading.baselines.map((x) => x.row).join() === 'column_frequency',
  `the week reading lists rows with a log-score only: ${JSON.stringify(reading.rows.map((x) => x.row))}`);

// --- a report from before the mark reads as it was written ---------------------------------
const old = JSON.parse(JSON.stringify(admin.rowsOf(before)));
ok(Array.isArray(old.notForecast) && old.notForecast.length === 0, 'a report without the mark: no row named');
ok(old.rowsScored === 1 && old.rowsTotal === 3 && old.betterThanUniform.length === 0, `its Markov row is still a scored row: ${JSON.stringify(old)}`);
const od = markets.describeRows(before);
const om = od.rows.find((x) => x.name === 'Markov Model');
ok(om.logScore === -6.41 && om.vsUniform.verdict === 'worse' && om.vsBaselines === 'worse' && od.comparisons.vsUniform.rows === 2,
  `and keeps the log-score and verdicts the report stored: ${JSON.stringify(om)}`);
ok(admin.rowsOf({ ...head, rows: undefined }).notForecast.length === 0 && admin.rowsOf(null) === null, 'a record without rows, no record: nothing breaks');

// --- the pages (2026-12-23): api.ts keeps the marked rows, the Controls page and drawer say what they are ----------
const fs = require('fs');
const path = require('path');
const web = (...p) => path.join(__dirname, '..', 'web', ...p);
let ts = null;
try {
  const esbuild = require(web('node_modules', 'esbuild'));
  ts = (file) => {
    const m = { exports: {} };
    new Function('module', 'exports', 'require', esbuild.transformSync(fs.readFileSync(file, 'utf-8'), { loader: file.endsWith('x') ? 'tsx' : 'ts', format: 'cjs' }).code)(m, m.exports,
      () => new Proxy({}, { get: () => () => null }));
    return m.exports;
  };
} catch (e) { console.log(`marketRowsForecast.test.js: the api.ts checks are skipped (${String(e.message).split('\n')[0]})`); }
if (ts) {
  const parsed = ts(web('src', 'api.ts')).rowsOf(r);
  ok(JSON.stringify(parsed.notForecast) === JSON.stringify(r.notForecast), `api.ts keeps the marked rows: ${JSON.stringify(parsed.notForecast)}`);
  ok(ts(web('src', 'api.ts')).rowsOf(old).notForecast.length === 0 && ts(web('src', 'api.ts')).rowsOf({ reference: 'GARCH Model' }).notForecast.length === 0, 'a report from before, an older server: none');
}
const page = fs.readFileSync(web('src', 'pages', 'admin', 'ControlsPage.tsx'), 'utf-8');
const drawerPage = fs.readFileSync(web('src', 'pages', 'admin', 'ControlsDrawer.tsx'), 'utf-8');
ok(/r\.notForecast\.length \? <span className="sub">not a probability forecast: /.test(page), 'the Controls page names the rows that are no probability forecast');
ok(/notForecast\.has\(x\.row\) \? 'not a probability forecast' : x\.logScore === null \? 'no log-score'/.test(drawerPage) && /hitRateText\(x\.vsFrequencyExact\)/.test(drawerPage),
  'the drawer: the marked row reads "not a probability forecast", its hit rate against the frequencies\' ticket under the table');

console.log(`marketRowsForecast.test.js: ${checks} checks OK`);
