// The market-rows fields of 21 Dec 2026 from the server to the admin pages: admin.js passes them (rowsOf, the
// controls tiles), web/src/api.ts parses them (rowsOf, controlTilesOf) instead of dropping them, and the Market rows
// tile (Controls, This week) and the drawer show them. api.ts is compiled with the web app's esbuild, as
// test/docs.test.js does for the markdown reader; without the web app's build tools the api.ts checks are skipped.
//   TZ=Europe/Brussels node test/marketRowsApi.test.js
'use strict';
const assert = require('assert');
const fs = require('fs');
const path = require('path');
const admin = require('../admin');

let checks = 0;
const ok = (cond, msg) => { assert.ok(cond, msg); checks += 1; };
const web = (...p) => path.join(__dirname, '..', 'web', ...p);

let api = null;
try {
  const esbuild = require(web('node_modules', 'esbuild'));
  const src = fs.readFileSync(web('src', 'api.ts'), 'utf-8');
  const m = { exports: {} };
  new Function('module', 'exports', esbuild.transformSync(src, { loader: 'ts', format: 'cjs' }).code)(m, m.exports);
  api = m.exports;
} catch (e) {
  console.log(`marketRowsApi.test.js: the api.ts checks are skipped (${String(e.message).split('\n')[0]})`);
}

const iv = (mean, lo, hi, verdict) => ({ mean, lo, hi, days: 237, verdict });
// sharesweek of 20 Dec 2026: the frequencies below uniform, GARCH no different from uniform; a report of 21 Dec 2026 on
const weak = { market: 'sharesweek', generated_at: '2026-12-20T09:54:09+00:00', days_requested: 250, days_scored: 237, first_day: '2022-01-07',
  last_day: '2026-12-18', uniform_log_score: -2.3026, probability_floor: 0.0001, reference: 'GARCH Model', frequency_reference: 'column_frequency',
  frequency_smoothing: 1, lockbox_days_withheld: 13, errors: {}, bootstrap_block: 4, frequency_below_uniform: true, side_alpha: 0.025,
  rows: [
    { name: 'GARCH Model', kind: 'market', days: 237, log_score: -2.2957, vs_uniform: iv(0.007, -0.006, 0.02, 'no difference'), vs_reference: null,
      vs_frequency: iv(0.023, 0.005, 0.041, 'better'), vs_baselines: 'no difference' },
    { name: 'Regime HMM Model', kind: 'market', days: 237, log_score: -2.28, vs_uniform: iv(0.02, 0.004, 0.036, 'better'),
      vs_reference: iv(0.01, -0.01, 0.03, 'no difference'), vs_frequency: iv(0.036, 0.012, 0.06, 'better'), vs_baselines: 'better' },
    { name: 'column_frequency', kind: 'baseline', days: 237, log_score: -2.3188, vs_uniform: iv(-0.016, -0.027, -0.005, 'worse'),
      vs_reference: iv(-0.023, -0.041, -0.005, 'worse'), vs_frequency: null },
  ] };
const older = { ...weak, market: 'crypto', bootstrap_block: undefined, frequency_below_uniform: undefined,
  rows: weak.rows.map(({ vs_baselines, ...r }) => (r.kind === 'baseline' ? { ...r, vs_uniform: iv(0.06, 0.04, 0.08, 'better') } : r)) };

const served = JSON.parse(JSON.stringify(admin.rowsOf(weak)));
ok(served.frequencyBelowUniform === true && served.bootstrapBlock === 4 && served.referenceVsBaselines === 'no difference',
  `admin.js passes the three fields: ${JSON.stringify(served)}`);
if (api) {
  const r = api.rowsOf(served);
  ok(r.referenceVsBaselines === 'no difference' && r.frequencyBelowUniform === true && r.bootstrapBlock === 4,
    `api.ts keeps them: ${JSON.stringify(r)}`);
  // comparisons (21 Dec 2026, admin.js rowsOf passes markets.js comparisonsOf): GARCH and Regime HMM held against both
  // baselines, Regime HMM above both, 2 x 2.5% by chance alone
  ok(JSON.stringify(r.comparisons && r.comparisons.vsBaselines) === JSON.stringify({ rows: 2, better: 1, chanceBetter: 0.05 })
    && r.comparisons.vsReference.rows === 1 && r.comparisons.vsFrequency.better === 2,
    `comparisons passed by the server and kept per interval column: ${JSON.stringify(r.comparisons)}`);
  ok(api.rowsOf({ ...served, comparisons: undefined }).comparisons === null, 'comparisons: null when the server does not pass them');
  const before = api.rowsOf(JSON.parse(JSON.stringify(admin.rowsOf(older))));
  ok(before.frequencyBelowUniform === false && before.bootstrapBlock === null, `a report from before: not below uniform, no block: ${JSON.stringify(before)}`);
  const bare = api.rowsOf({ reference: 'GARCH Model' });
  ok(bare.referenceVsBaselines === null && bare.frequencyBelowUniform === null && bare.bootstrapBlock === null && bare.comparisons === null,
    'an older server: every new field null');
  const withComparisons = api.rowsOf({ ...served, comparisons: { vsUniform: { rows: 2, better: 1, chanceBetter: 0.05 }, broken: 3 } });
  ok(JSON.stringify(withComparisons.comparisons) === JSON.stringify({ vsUniform: { rows: 2, better: 1, chanceBetter: 0.05 } }),
    `comparisons, when passed, per interval column: ${JSON.stringify(withComparisons.comparisons)}`);

  const tiles = JSON.parse(JSON.stringify(admin.controlsOverview({ sharesweek: { rows: weak }, crypto: { rows: older } }, null).tiles));
  ok(tiles.rows.frequencyBelowUniform === 1, `admin.js counts the games whose frequencies sit below uniform: ${JSON.stringify(tiles.rows)}`);
  ok(api.controlTilesOf(tiles).rows.frequencyBelowUniform === 1 && api.controlTilesOf({}).rows.frequencyBelowUniform === null,
    'api.ts keeps the tile count (null from an older server)');
}

// the pages: the tile line on Controls and This week, the block in the drawer's header line
for (const page of ['ControlsPage.tsx', 'WeekPage.tsx']) {
  const text = fs.readFileSync(web('src', 'pages', 'admin', page), 'utf-8');
  ok(text.includes('`frequencies below uniform in ${t.rows.frequencyBelowUniform} of ${t.rows.frequencyGames}`'), `${page}: the Market rows tile says it`);
}
// the Controls page's chance figure in the frequencies cell reads the server's vsBaselines column (21 Dec 2026)
ok(fs.readFileSync(web('src', 'pages', 'admin', 'ControlsPage.tsx'), 'utf-8').includes('r.comparisons?.vsBaselines?.chanceBetter'),
  'ControlsPage.tsx: the chance figure comes from the comparisons the server passes');
const drawer = fs.readFileSync(web('src', 'pages', 'admin', 'ControlsDrawer.tsx'), 'utf-8');
ok(drawer.includes('intervals over blocks of ${r.bootstrapBlock}'), 'ControlsDrawer.tsx: the Market rows header line names the interval\'s block');

console.log(`marketRowsApi.test.js: ${checks} checks OK`);
