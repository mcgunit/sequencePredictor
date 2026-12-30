'use strict';
// The admin section's JSON (admin.js) and the shared History ranking (ranking.js): the guard (401 signed out, 403 for
// a user, through for the administrator), every route's shape on hand-made records written to a temp dir, the rules
// the builders apply (Q0's row tests with the band as context, the live split, the keno bound against a fair ticket, the combination's p
// value, the lag trail, the tripwires, the top-five scope), the cache by file change, the ranking against the one
// server.js used before it moved, and - when the checkout runs next to production - every view on production's own
// files, read-only, with its size.
//   node test/admin.test.js
const assert = require('assert');
const fs = require('fs');
const os = require('os');
const path = require('path');
const admin = require('../admin');
const rankings = require('../ranking');

let checks = 0;
const ok = (cond, msg) => { assert.ok(cond, msg); checks += 1; };

// --- a tiny stand-in for express: app.use(prefix, fn) and app.get(pattern, fn), run in order --------------------
function fakeApp() {
  const stack = [];
  return { stack, use(prefix, fn) { stack.push({ prefix, fn }); }, get(pattern, fn) { stack.push({ pattern, fn }); } };
}
function matchRoute(pattern, pathname) {
  const p = pattern.split('/'); const a = pathname.split('/');
  if (p.length !== a.length) return null;
  const params = {};
  for (let k = 0; k < p.length; k += 1) {
    if (p[k].startsWith(':')) params[p[k].slice(1)] = decodeURIComponent(a[k]);
    else if (p[k] !== a[k]) return null;
  }
  return params;
}
function dispatch(app, url, user, done = () => {}) {
  const [pathname, qs] = url.split('?');
  const res = { statusCode: 200, headers: {}, body: undefined,
    status(c) { this.statusCode = c; return this; }, set(k, v) { this.headers[k] = v; return this; }, json(b) { this.body = b; done(this); return this; } };
  const req = { user, query: Object.fromEntries(new URLSearchParams(qs || '')), params: {}, path: pathname };
  let i = 0;
  const next = () => {
    while (i < app.stack.length) {
      const layer = app.stack[i++];
      if (layer.prefix !== undefined) {
        if (pathname === layer.prefix || pathname.startsWith(`${layer.prefix}/`)) return layer.fn(req, res, next);
      } else {
        const params = matchRoute(layer.pattern, pathname);
        if (params) { req.params = params; return layer.fn(req, res, next); }
      }
    }
    res.statusCode = 404; res.body = 'fell through';
    done(res);
    return undefined;
  };
  next();
  return res;
}
const request = (app, url, user) => dispatch(app, url, user);
// the routes that wait on git or a probe answer later: resolved when they do
const requestAsync = (app, url, user) => new Promise((resolve) => { dispatch(app, url, user, resolve); });
const ADMIN = { name: 'admin', role: 'admin', open: false };
const USER = { name: 'reader', role: 'user', open: false };
const OPEN = { name: 'open access', role: 'admin', open: true };

// --- the guard alone ------------------------------------------------------------------
{
  const res = () => ({ statusCode: 200, headers: {}, status(c) { this.statusCode = c; return this; }, set(k, v) { this.headers[k] = v; return this; }, json(b) { this.body = b; return this; } });
  let passed = 0;
  const r1 = res(); admin.guard({ user: USER }, r1, () => { passed += 1; });
  ok(r1.statusCode === 403 && r1.body.error === 'admin only' && r1.headers['Cache-Control'] === 'no-store' && passed === 0, 'a signed-in user gets the JSON 403');
  const r2 = res(); admin.guard({}, r2, () => { passed += 1; });
  ok(r2.statusCode === 401 && r2.body.error === 'login required' && passed === 0, 'no session at all is a 401, never data');
  admin.guard({ user: ADMIN }, res(), () => { passed += 1; });
  admin.guard({ user: OPEN }, res(), () => { passed += 1; });
  ok(passed === 2, 'the administrator and open access go through');
}

// --- hand-made records ---------------------------------------------------------------------
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'admin-'));
const dataDir = path.join(tmp, 'data');
['database', 'controls/results', 'controls/discrimination', 'controls/features', 'controls/markets', 'markets'].forEach((d) => fs.mkdirSync(path.join(dataDir, d), { recursive: true }));
const write = (rel, obj) => fs.writeFileSync(path.join(dataDir, rel), JSON.stringify(obj));

const lottoRow = (name, draws, avgHits, bestHits, extra = {}) => ({ name, draws, avg_hits: avgHits, profit_bound: null, avg_special_hits: null, best_hits: bestHits, profit_total: null, profit_per_bet: null, bets: 0, profit_by_size: null, multi_pick: null, ...extra });
// a deep-learning row's learning_check as Helpers.py writes it (src/LearningCheck.py plus the day, 25 Oct 2026)
const learningCheck = (verdict, valLoss, baselineLoss, margin, sameTicket, date = '2026-10-25') => ({ learning_check: { valLoss, baselineLoss, margin, verdict, sameTicket,
  inputBlind: sameTicket >= 0.95, windows: 699, date } });
const lagHistory = (lags) => lags.map((lag, i) => ({ run: `2026-10-${String(i + 1).padStart(2, '0')}`, lag, avg_hits: 1 + i / 100, n: 80 + i, z: 2 + i / 10, profile_mean: 0.8, metric: 'main_hits' }));
const lag = (lags) => { const h = lagHistory(lags); const counts = {}; h.forEach((r) => { counts[r.lag] = (counts[r.lag] || 0) + 1; }); const best = Object.entries(counts).sort((a, b) => b[1] - a[1])[0];
  return { peak: h[h.length - 1], history: h, runs: h.length, lag_counts: counts, consensus_lag: Number(best[0]), consensus_runs: best[1], best_lag: h[h.length - 1].lag }; };
// Q0's row tests as the daily report writes them (src/RowChance.py, 27 Oct 2026): a game's summary and each row's block.
// lotto: B confirmed on new draws and the one row that holds, A followed (running), C under 5% only, E judged not confirmed,
// Young too short to be compared; keno (a payout game: information only) K2 followed; crypto L under 5% on its live days.
const fresh = (state, since, length, draws, extra = {}) => ({ since, flagDraws: length, flagP: 0.03, flagMean: 1.4, flagNull: 0.8, verdictLength: length, draws, last: '2026-10-17',
  state, verdictAt: null, decidedOn: null, p: null, mean: draws ? 1.5 : null, null: draws ? 0.8 : null, ...extra });
const tested = (draws, notLive, mean, nul, p, pHolm, extra = {}) => ({ chance: { draws, notLive, mean, null: nul, nullSd: 0.1, p, inFamily: pHolm !== null, pHolm, last: '2026-10-17', ...extra } });
const summary = (method, over) => ({ method, alpha: 0.05, verdictAlpha: 0.01, minDraws: 10, permutations: method === 'permutation' ? 20000 : null, block: method === 'permutation' ? 7 : null,
  family: 0, liveMax: 0, under: 0, expected: 0, holds: 0, followed: 0, running: 0, stopped: 0, confirmed: 0, notConfirmed: 0, checkedThrough: '2026-10-18', stored: 'written', ...over });
const report = {
  generatedAt: '2026-10-21T08:48:01', since: { date: '2026-09-27', label: 'September 2026 design freeze' },
  games: {
    lotto: {
      metric: 'avg_hits', minDrawsForRanking: 10, bestModel: 'A Model',
      models: [
        // A collapsed onto the frequencies (input-blind), C learns, D carries a verdict LearningCheck.py never writes, Young
        // memorises (worse than the frequencies, its ticket follows its input) and is outside the top five
        lottoRow('A Model', 14, 1.3, 3, { multi_pick: { draws: 4, avg_hits: 1.5, base_avg_hits: 1.25, win_rate: 0.25, base_win_rate: 0, extra_hit_rates: [0.25, 0, 0] },
          ...learningCheck('counts-only', 2.30331, 2.3034, 0.004, 1.0), ...tested(14, 0, 1.3, 0.8, 0.021, 0.126, { fresh: fresh('running', '2026-10-11', 10, 4) }) }),
        lottoRow('B Model', 30, 1.2, 4, tested(30, 0, 1.2, 0.8, 0.004, 0.024, { fresh: fresh('confirmed', '2026-09-13', 12, 20, { verdictAt: '2026-10-10', decidedOn: '2026-10-12', p: 0.006 }) })),
        lottoRow('C Model', 90, 1.0, 3, { ...learningCheck('learns', 2.2501, 2.3034, 0.004, 0.31), ...tested(80, 10, 1.0, 0.85, 0.04, 0.16) }),
        lottoRow('D Model', 90, 0.9, 3, { ...learningCheck('maybe', 2.3, 2.3, 0, 0.5), ...tested(80, 10, 0.9, 0.85, 0.3, 0.9) }),
        lottoRow('E Model', 90, 0.85, 2, { learning_check: null, ...tested(80, 10, 0.85, 0.85, 0.5, 1,
          { fresh: fresh('not confirmed', '2026-06-07', 30, 60, { verdictAt: '2026-08-29', decidedOn: '2026-10-21', p: 0.5, mean: 0.8 }) }) }),
        lottoRow('F Model', 90, 0.8, 2, { multi_pick: { draws: 4, avg_hits: 1, base_avg_hits: 1, win_rate: 0, base_win_rate: 0, extra_hit_rates: [0, 0, 0] }, ...tested(80, 10, 0.8, 0.85, 0.7, 1) }),
        lottoRow('Young Model', 3, 2, 3, { ...learningCheck('counts-only', 3.5212, 2.3034, 0.004, 0.0472, '2026-10-24'), ...tested(3, 0, 2, 0.8, 0.02, null) }),
      ],
      chance: summary('exact', { family: 6, liveMax: 80, under: 3, expected: 0.27, holds: 1, followed: 1, running: 1, confirmed: 1, notConfirmed: 1 }),
      multi_pick: { extra: 3, draw: 6, min_hits: 3, grid_price: 1.5, per_extra_chance: 0.13333, chance: { 6: { win: 0.02383, grids: 1, price: 1.5 }, 9: { win: 0.08395, grids: 84, price: 126 } }, rows_with_extras: 2 },
      since: { date: '2026-09-27', label: 'September 2026 design freeze', metric: 'avg_hits', minDrawsForRanking: 6, bestModel: 'B Model',
        models: [{ name: 'B Model', draws: 6, avg_hits: 2, best_hits: 4 }, { name: 'A Model', draws: 6, avg_hits: 1.5, best_hits: 3 }] },
      combinations: { metric: 'avg_best_hits', minDrawsForRanking: 10, candidateRows: ['A Model', 'B Model', 'C Model'], evaluated: 4,
        best: { members: ['A Model', 'B Model'], size: 2, how: 'pair', draws: 14, avg_hits: 1.1, avg_best_hits: 1.9, best_hits: 3, value: 1.9 },
        ranking: [{ members: ['A Model', 'B Model'], size: 2, how: 'pair', draws: 14, avg_hits: 1.1, avg_best_hits: 1.9, best_hits: 3, value: 1.9 }],
        bestSingle: { name: 'A Model', value: 1.3, draws: 14 }, beatsBestSingle: true, control: { null: 'fair', replicates: 100, observed: 1.9, best_mean: 1.77, best_p95: 2, p_value: 0.188 } },
      lagAnalysis: { 'A Model': lag([5, 5, 5, 7, 5]), 'Young Model': lag([3, 9]), 'Gone Model': lag([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]),
        // scanned on 21 Oct with no new draw (the same n): no run, its peak dates from the newest recorded run
        'Bygone Model': (() => { const l = lag([4, 4, 4]); return { ...l, peak: { ...l.peak, run: '2026-10-21' } }; })() },
      anomalyWatch: { date: '2026-10-17', latest_z: 1.0459, min_z_recent: -1.224, alert: false },
      randomnessWatch: { window: 60, draws_total: 98, kl_vs_history: 0.0189, kl_vs_uniform: 0.0669, entropy_norm: 0.94,
        trend: [{ end_date: '2026-09-12', kl_vs_history: 0.02, kl_vs_uniform: 0.08, entropy_norm: 0.97 }, { end_date: '2026-10-17', kl_vs_history: 0.0189, kl_vs_uniform: 0.0669, entropy_norm: 0.94 }],
        model_kl_vs_real: { 'C Model': 0.3, 'A Model': 0.1, 'Z Model': 0.2 } },
    },
    keno: {
      metric: 'profit_bound', minDrawsForRanking: 10, bestModel: 'K1 Model',
      models: [
        { name: 'K1 Model', draws: 48, avg_hits: 6.02, profit_bound: 0.117, best_hits: 11, profit_total: -22, profit_per_bet: -0.195, bets: 113,
          profit_by_size: { 5: { bets: 13, profit_total: -11, profit_per_bet: -0.846 }, 10: { bets: 48, profit_total: -16, profit_per_bet: -0.333 } }, ...tested(48, 0, 6.02, 5.71, 0.2, 0.4) },
        { name: 'K2 Model', draws: 300, avg_hits: 6.3, profit_bound: 0.04, best_hits: 12, profit_total: 80, profit_per_bet: 0.15, bets: 560, profit_by_size: null,
          ...tested(250, 50, 6.3, 5.71, 0.03, 0.06, { fresh: fresh('running', '2026-10-04', 52, 14) }) },
      ],
      chance: summary('exact', { family: 2, liveMax: 250, under: 1, expected: 0.09, followed: 1, running: 1 }),
      combinations: { metric: 'profit_per_draw', minDrawsForRanking: 10, candidateRows: ['K1 Model', 'K2 Model'], evaluated: 1,
        best: { members: ['K1 Model', 'K2 Model'], size: 2, how: 'pair', draws: 48, profit_per_bet: 1.2, profit_per_draw: 44.4, win_day_rate: 0.24, avg_hits: 6, best_hits: 11, value: 44.4 },
        ranking: [{ members: ['K1 Model', 'K2 Model'], size: 2, how: 'pair', draws: 48, profit_per_bet: 1.2, profit_per_draw: 44.4, win_day_rate: 0.24, avg_hits: 6, best_hits: 11, value: 44.4 }],
        bestSingle: { name: 'K2 Model', value: 21.3, draws: 48 }, beatsBestSingle: true, control: { shuffles: 100, best_mean: 33.8, best_p95: 99.7, p_value: 0.297 } },
    },
    crypto: {
      metric: 'avg_hits', minDrawsForRanking: 10, bestModel: 'L Model',
      models: [lottoRow('L Model', 20, 1.25, 3, tested(20, 0, 1.25, 0.9, 0.03, 0.06)), lottoRow('M Model', 50, 0.94, 3, tested(20, 30, 0.9, 0.85, 0.3, 0.3)),
        lottoRow('N Model', 50, 0.5, 2, { chance: { draws: 0, notLive: 50, inFamily: false } })],
      chance: summary('permutation', { family: 2, liveMax: 20, under: 1, expected: 0.1 }),
      since: { date: '2026-09-27', label: 'September 2026 design freeze', metric: 'avg_hits', minDrawsForRanking: 10, bestModel: 'L Model',
        models: [{ name: 'L Model', draws: 20, avg_hits: 1.25 }, { name: 'M Model', draws: 20, avg_hits: 0.9 }] },
      anomalyWatch: { date: '2026-10-17', latest_z: -3.5, min_z_recent: -3.5, alert: true },
    },
  },
};
write('database/modelPerformance.json', report);
// crypto's newest day file has no M Model row: the users' top rows are L and N (a ranked row missing from today's
// table is passed over, as /lottery does); an older day still has it
fs.mkdirSync(path.join(dataDir, 'database', 'crypto'));
write('database/crypto/2026-10-9.json', { newPrediction: ['L Model', 'M Model', 'N Model'].map((name) => ({ name, predictions: [[1]] })) });
write('database/crypto/2026-10-20.json', { newPrediction: ['N Model', 'L Model'].map((name) => ({ name, predictions: [[1]] })) });
const q0Report = (game, mode, best, sd, perRow, at) => ({ report: { rows_compared: 8, row_mean: 0.78, best_row_mean: best, selection_gain: 0.1, random_baseline: 0.79, best_row_sd_across_seeds: sd,
  per_row_mean: perRow, game, mode, seeds: [1, 2, 3], days: 120, metric: 'hits per draw', winner_per_seed: ['C Model', 'C Model', 'D Model'], generated_at: at }, per_seed: [] });
write('controls/results/lotto-synthetic.json', q0Report('lotto', 'synthetic', 0.95, 0.0878, { 'C Model': 0.7, 'D Model': 0.68 }, '2026-10-18T10:11:55'));
write('controls/results/lotto-shuffled.json', q0Report('lotto', 'shuffled', 0.8778, 0.0293, { 'C Model': 0.75 }, '2026-10-18T10:23:00'));
write('controls/results/keno-synthetic.json', q0Report('keno', 'synthetic', 6.0, 0.08, { 'K2 Model': 5.9 }, '2026-10-18T16:17:37'));
write('controls/results/crypto-shuffled.json', q0Report('crypto', 'shuffled', 0.7, 0.05, { 'M Model': 0.642 }, '2026-10-18T22:09:59'));
write('controls/discrimination/lotto-w10.json', { game: 'lotto', window: 10, draws: 1000, repetitions: 3, seeds: [1, 2, 3], quantum: true, generated_at: '2026-10-18T08:48:16',
  shape: { windows_train: 1486, windows_test: 496, features: 45 },
  verdict: { metric: 'best AUC', real_max_of_suite_mean: 0.5902, real_max_of_suite_sd: 0.0139, null_max_of_suite_mean: 0.509, null_max_of_suite_sd: 0.0306, shuffled_max_of_suite_mean: 0.5419,
    shuffled_max_of_suite_sd: 0.0205, null_threshold_2sd: 0.5703, per_seed_real: [0.58, 0.61, 0.58], per_seed_null: [0.52, 0.48, 0.53], per_seed_shuffled: [0.55, 0.52, 0.56],
    above_null_band: true, survives_marginals_control: true, too_few_draws: false, windows_test: 496 } });
write('controls/discrimination/crypto-w10.json', { game: 'crypto', window: 10, draws: 1000, repetitions: 5, seeds: [1, 2, 3, 4, 5], quantum: true, generated_at: '2026-10-18T08:56:23',
  shape: { windows_train: 300, windows_test: 106, features: 50 },
  verdict: { real_max_of_suite_mean: 0.959, real_max_of_suite_sd: 0.01, null_max_of_suite_mean: 0.7, null_max_of_suite_sd: 0.036, shuffled_max_of_suite_mean: 0.942,
    null_threshold_2sd: 0.772, above_null_band: true, survives_marginals_control: true, too_few_draws: false, windows_test: 106 } });
const variant = (share, fits, above) => ({ noise: { share_of_train_importance: share, noise_to_real_ratio: fits ? 1.03 : 0.05, train_t: fits ? 2.5 : 0.4, heldout_band: 0.0082 },
  columns: Object.fromEntries(Array.from({ length: 9 }, (_, i) => [`c${i}`, 0])), real_above_noise_band: above, heldout_auc_without_noise: 0.5012, heldout_auc_with_noise_mean: 0.4987,
  heldout_cost_of_noise: 0.0025, fits_noise: fits, inconclusive: false, seconds: 12.3, rule: 'the rule' });
write('controls/features/lotto.json', { game: 'lotto', generated_at: '2026-10-18T09:10:00+00:00', repeats: 3, noise_columns: 3,
  table: { days: 275, behind_file_by: 1, lockbox_days_withheld: 25, positional: false }, variants: { logistic: variant(0.3117, true, []), quantum_kernel: variant(0.19, false, ['C Model']) } });
write('controls/markets/crypto-rows.json', { market: 'crypto', generated_at: '2026-10-18T09:54:09+00:00', days_requested: 250, days_scored: 231, first_day: '2026-03-01', last_day: '2026-10-17',
  uniform_log_score: -2.3026, probability_floor: 0.001, reference: 'GARCH Model', lockbox_days_withheld: 19, hmm_features: 'returns', errors: {},
  rows: [
    { name: 'GARCH Model', kind: 'market', days: 231, log_score: -2.21, log_score_se: 0.0137, vs_uniform: { mean: 0.0923, lo: 0.0647, hi: 0.1183, days: 231, verdict: 'better' }, vs_reference: null, exact_rate: 0.15, pnl_return: -0.14 },
    { name: 'Chronos Model', kind: 'foundation', days: 231, log_score: -2.25, log_score_se: 0.02, vs_uniform: { mean: 0.05, lo: 0.01, hi: 0.09, verdict: 'better' }, vs_reference: { mean: -0.04, lo: -0.08, hi: 0.0, verdict: 'worse' }, exact_rate: 0.12 },
    { name: 'Uniform', kind: 'baseline', days: 231, log_score: null, exact_rate: 0.1 },
  ] });
write('markets/crypto-regimes.json', { updated: '2026-10-20', 'Regime HMM Model': [{ date: '2026-10-20', regimes: 5, features: ['returns'], volatility_rank: 1, label: 'calm', probability: 0.8985, expected_return: [0.001], volatility: [0.02] }] });

// --- the ranking: ranking.js against server.js's own reader before it moved (HEAD 25dd4e03) ------------------
function oldRankingFor(dataPath, game) {
  try {
    const old = JSON.parse(fs.readFileSync(path.join(dataPath, 'modelPerformance.json'), 'utf-8'));
    const info = old.games && old.games[game];
    if (!info || !Array.isArray(info.models) || !info.models.length) return null;
    // a game ranked on the live record (rankedOn 'live', reports from 27 Oct 2026 on) says so in its metric's words
    const live = info.rankedOn === 'live' ? ' over the tickets saved before each draw\'s sales close' : '';
    return { names: info.models.map((m) => String(m.name)), metric: (info.metric === 'profit_bound' ? 'capped profit per bet (lower bound)' : (info.metric === 'profit_per_bet' ? 'profit per bet' : 'average hits')) + live };
  } catch (e) { return null; }
}
// generateTable's old pick of the shown rows: the first five ranked names present in the day's table
const oldTop = (ranking, present) => (ranking ? ranking.names.filter((n) => present.includes(n)).slice(0, 5) : []);
function sameRanking(databaseDir, games, label) {
  games.forEach((g) => {
    const now = rankings.rankingFor(databaseDir, g);
    assert.deepStrictEqual(now, oldRankingFor(databaseDir, g), `${label} ${g}: the shared ranking is the old one`);
    const present = now ? now.names.filter((n, i) => i % 3 !== 1) : [];   // a day's table missing some ranked rows
    assert.deepStrictEqual(rankings.topNames(now, rankings.TOP_MODELS_SHOWN, present), oldTop(now, present), `${label} ${g}: the same top five of a day's table`);
    assert.deepStrictEqual(rankings.topNames(now), now ? now.names.slice(0, 5) : [], `${label} ${g}: the game's top five`);
    checks += 3;
  });
}
const db = path.join(dataDir, 'database');
sameRanking(db, ['lotto', 'keno', 'crypto', 'vikinglotto'], 'fixture');
ok(rankings.TOP_MODELS_SHOWN === 5, 'users see five rows');
ok(rankings.rankingFor(path.join(tmp, 'nowhere'), 'lotto') === null, 'no report, no ranking');

// the cache: the same parsed object until the file changes, a new one after
const first = rankings.loadReport(db);
ok(rankings.loadReport(db) === first, 'the report is parsed once while the file is unchanged');
const later = { ...report, generatedAt: '2026-10-22T08:00:00' };
fs.writeFileSync(path.join(db, 'modelPerformance.json'), JSON.stringify(later));
fs.utimesSync(path.join(db, 'modelPerformance.json'), new Date(), new Date(Date.now() + 5000));
ok(rankings.loadReport(db) !== first && rankings.loadReport(db).generatedAt === '2026-10-22T08:00:00', 'a changed file is read again');
write('database/modelPerformance.json', report);
fs.utimesSync(path.join(db, 'modelPerformance.json'), new Date(), new Date(Date.now() + 10000));

// --- the routes on the hand-made records -----------------------------------------------------
const app = fakeApp();
admin.install(app, { dataDir, root: tmp });
const routes = ['/api/admin/controls', '/api/admin/controls/lotto', '/api/admin/models', '/api/admin/models/lotto', '/api/admin/models/lotto?scope=top',
  '/api/admin/phase-shift', '/api/admin/phase-shift/lotto', '/api/admin/randomness', '/api/admin/randomness/lotto?scope=all', '/api/admin/signals'];
routes.forEach((url) => {
  const r = request(app, url, USER);
  ok(r.statusCode === 403 && r.body.error === 'admin only', `${url}: 403 for a user`);
  const a = request(app, url, ADMIN);
  ok(a.statusCode === 200 && a.headers['Cache-Control'] === 'no-store' && !/NaN|undefined/.test(JSON.stringify(a.body)), `${url}: 200 for the administrator`);
});
ok(request(app, '/api/admin/models/bingo', ADMIN).statusCode === 404 && request(app, '/api/admin/controls/..', ADMIN).statusCode === 404, 'an unknown game is a 404');
ok(request(app, '/api/admin/models/lotto?scope=some', ADMIN).statusCode === 400, 'a scope other than all or top is a 400');
ok(request(app, '/api/admin/models/eurodreams', ADMIN).body.error === 'no ranking for this game yet', 'a game the report does not have yet is a 404 that says so');
const lost = request(app, '/api/admin/nothing', ADMIN);
ok(lost.statusCode === 404 && lost.body.error === 'not found', 'any other /api/admin path is a JSON 404');
ok(request(app, '/api/admin/nothing', USER).statusCode === 403, 'and a user never learns which paths exist');

// signals (27 Dec 2026, signals.js; its rules are in test/signals.test.js): built from the same report and records as the
// other pages, every game in it, and a lottery game's confirmed row counted though the Q0 tile leaves payout games out
{
  const s = request(app, '/api/admin/signals', ADMIN).body;
  const lotto = s.games.find((g) => g.game === 'lotto');
  ok(s.games.map((g) => g.game).join() === admin.GAMES.join() && s.reportAt === '2026-10-21T08:48:01Z', 'signals: every game, with the report\'s time');
  ok(lotto.state === 'confirmed' && lotto.signals.map((x) => `${x.kind} ${x.row}`).join() === 'confirmed B Model,learns C Model,discrim null' && s.confirmed === 1 && lotto.signals.every((x) => x.since === null),
    `signals: B confirmed on new draws, C learns, the Q2 record reads above; C under 5% before the correction is none: ${JSON.stringify(lotto.signals.map((x) => [x.kind, x.row]))}`);
  const cryptoWeek = s.games.find((g) => g.game === 'cryptoweek');
  ok(cryptoWeek.checked.length === 0 && cryptoWeek.notChecked.some((x) => /no row test/.test(x)), 'signals: a game without a ranking has no row test');
  // what is on disk beside the report reaches the card: the first day of a signal, a control, a Q2 record without a
  // ranking and one that does not load
  const own = fs.mkdtempSync(path.join(os.tmpdir(), 'admin-signals-'));
  try {
    const since = Date.parse('2026-10-20T07:00:00Z');
    fs.mkdirSync(path.join(own, 'config'));
    fs.cpSync(dataDir, path.join(own, 'data'), { recursive: true });
    fs.writeFileSync(path.join(own, 'config', 'signals.json'), JSON.stringify({ signals: { 'lotto|learns|C Model': { since, last: since, open: true, told: since } } }));
    fs.writeFileSync(path.join(own, 'config', 'plantedControls.json'), JSON.stringify({ controls: { 'pick3/lstm_model': { model: 'lstm_model', status: 'passed', shape: 'pick3', weakest: 0.2, null: true,
      words: 'sees a digit now and then', settings: {}, cells: [], at: '2026-10-20T00:00:00Z' } } }));
    fs.copyFileSync(path.join(dataDir, 'controls/discrimination/lotto-w10.json'), path.join(own, 'data/controls/discrimination/eurodreams-w10.json'));
    const ed = JSON.parse(fs.readFileSync(path.join(own, 'data/controls/discrimination/eurodreams-w10.json'), 'utf-8'));
    fs.writeFileSync(path.join(own, 'data/controls/discrimination/eurodreams-w10.json'), JSON.stringify({ ...ed, game: 'eurodreams' }));
    fs.writeFileSync(path.join(own, 'data/controls/discrimination/vikinglotto-w10.json'), '{ cut');
    const v = Object.fromEntries(admin.signalsView(admin.resolveDirs({ root: own })).games.map((g) => [g.game, g]));
    ok(v.lotto.signals.find((x) => x.kind === 'learns').since === '2026-10-20T07:00:00.000Z' && v.lotto.signals.find((x) => x.kind === 'confirmed').since === null, 'signals: a stored first day is shown, an unseen signal has none');
    ok(v.pick3.rowsSee.state === 'seen' && v.pick3.rowsSee.words === 'a digit now and then' && v.pick3.rowsSee.ownShape === true, 'signals: a control that describes what is served');
    ok(v.eurodreams.signals.map((x) => x.kind).join() === 'discrim' && v.vikinglotto.notChecked.includes('Q2 (could not be read)'), 'signals: a Q2 record counts without a ranking; one that does not load is said');
  } finally {
    fs.rmSync(own, { recursive: true, force: true });
  }
  ok(s.games.find((g) => g.game === 'eurodreams').state === 'untested' && !s.games.some((g) => g.state === 'none' && !g.checked.length), 'signals: a game nothing could be checked on reads untested');
}

// controls: grouped, every game, the Q0 row tests (27 Oct 2026) with the band as context
const c = request(app, '/api/admin/controls', ADMIN).body;
ok(c.groups.map((g) => g.name).join() === 'Lottery,Markets' && c.groups[0].games.length === 7 && c.groups[1].games.length === 4, 'controls: 11 games, grouped Lottery / Markets');
const cg = Object.fromEntries(c.groups.flatMap((g) => g.games).map((g) => [g.game, g]));
ok(cg.lotto.q0.band.ceiling === undefined && cg.lotto.q0.band.from === 'synthetic' && cg.lotto.q0.band.seeds === 3 && cg.lotto.q0.band.history === 120 && cg.lotto.q0.band.at === '2026-10-18T10:11:55Z'
  && cg.lotto.q0.band.modes.length === 2, `Q0: the band as context - its control, seeds, history and its records' times; its ceiling only in the drawer: ${JSON.stringify(cg.lotto.q0.band)}`);
const lq = cg.lotto.q0;
ok(lq.test.family === 6 && lq.test.under === 3 && lq.test.expected === 0.27 && lq.test.holds === 1 && lq.lowest.row === 'B Model' && lq.lowest.p === 0.004
  && lq.rows.map((r) => r.row).join() === 'B Model,A Model,C Model' && lq.confirmed.join() === 'B Model' && lq.followed.join() === 'A Model' && lq.error === null,
  `Q0: the game's test; the rows named are those under 5%, followed or confirmed, lowest p first (E, judged not confirmed, only counted): ${JSON.stringify(lq.rows.map((r) => r.row))}`);
ok(lq.rows[1].fresh.flagP === undefined && lq.rows[1].fresh.decidedOn === undefined && lq.rows[1].fresh.since === '2026-10-11',
  'the overview leaves a fresh record\'s flag figures to the drawer');
const A = lq.rows.find((r) => r.row === 'A Model');
ok(A.mean === 1.3 && A.live === 14 && A.null === 0.8 && A.p === 0.021 && A.pHolm === 0.126 && A.fresh.state === 'running' && A.fresh.verdictLength === 10 && A.fresh.draws === 4
  && lq.rows.every((r) => r.mean !== undefined && r.live !== undefined && r.null !== undefined) && !lq.rows.some((r) => r.row === 'Young Model'),
  'Q0: each row line carries its own mean, live draws and null beside its p (the trust rule); a row outside the family is not named under 5%');
ok(lq.above === undefined && lq.best === undefined && lq.rankedRows === undefined, 'Q0: no "above the band" anywhere');
ok(cg.lotto.unit === 'draws' && cg.crypto.unit === 'days' && cg.cryptoweek.unit === 'weeks' && cg.shares.unit === 'trading days', 'every game says what one of its draws is');
ok(cg.keno.q0.ranking === 'profit' && cg.keno.q0.inTile === false && cg.keno.q0.leader.row === 'K1 Model' && cg.keno.q0.followed.join() === 'K2 Model' && cg.keno.q0.test.under === 1,
  'Q0: a payout game is tested on hits, names its profit-bound leader without a euro figure and stays out of the headline');
const L = cg.crypto.q0.rows.find((r) => r.row === 'L Model');
ok(L && L.live === 20 && L.notLive === 0 && cg.crypto.q0.test.method === 'permutation' && !cg.crypto.q0.rows.some((r) => r.row === 'M Model' || r.row === 'N Model'),
  `Q0: a market row tested on its live days; rows over 5% are left out of the card: ${JSON.stringify(L)}`);
const headline = c.groups.flatMap((g) => g.games).filter((g) => g.q0.test && g.q0.inTile);
ok(c.tiles.q0.confirmed === 1 && JSON.stringify(c.tiles.q0.confirmedRows) === '[{"game":"lotto","row":"B Model"}]'
  && c.tiles.q0.confirmed === headline.reduce((s, g) => s + g.q0.confirmed.length, 0) && c.tiles.q0.under === 4 && c.tiles.q0.expected === 0.37 && c.tiles.q0.holds === 1
  && c.tiles.q0.followed === 1 && c.tiles.q0.notConfirmed === 1 && c.tiles.q0.family === 8 && c.tiles.q0.games === 2 && c.tiles.q0.hitRankedGames === 2,
  `Q0 tile: the confirmed rows of the hit-ranked games, this week's figures beside them, counted from the cards: ${JSON.stringify(c.tiles.q0)}`);
ok(JSON.stringify(c.tiles.q0.payout) === '{"games":["keno"],"under":1,"expected":0.09,"holds":0,"followed":1,"confirmed":0,"notConfirmed":0}',
  'Q0 tile: the payout games apart, information only');
// a payout game's confirmed row is counted apart and never in the tile's headline (27 Oct 2026 review)
const kenoConfirmed = JSON.parse(JSON.stringify(report));
kenoConfirmed.games.keno.models[1].chance.fresh = fresh('confirmed', '2026-08-02', 52, 52, { verdictAt: '2026-10-10', decidedOn: '2026-10-12', p: 0.004 });
const kc = admin.controlsOverview({}, kenoConfirmed).tiles.q0;
ok(kc.confirmed === 1 && kc.confirmedRows.every((x) => x.game !== 'keno') && kc.payout.confirmed === 1,
  `Q0 tile: a payout game's confirmed row stays out of the headline: ${JSON.stringify({ confirmed: kc.confirmed, payout: kc.payout })}`);
// Q2's power rule (controlRules.json, 27 Oct 2026) applies to the older records too: crypto's version-1 "above" on 106
// test windows reads "too few draws", so no tile names an above on too few windows any more; lotto's 3-seed "above" on
// 496 windows keeps what its flags said (rule 1) until a version-2 record replaces it
const FEW = require('../controlRules.json').q2.few_windows;
ok(cg.lotto.q2.status === 'above' && cg.lotto.q2.seeds === 3 && cg.lotto.q2.windowsTest === 496 && cg.lotto.q2.rule === 1 && cg.lotto.q2.thresholdSe === null
  && cg.crypto.q2.status === 'too few draws' && cg.crypto.q2.fewWindows === true && cg.crypto.q2.minWindows === FEW
  && c.tiles.q2.tooFewGames.join() === 'crypto' && c.tiles.q2.failedGames.length === 0 && c.tiles.q2.aboveFewWindows === undefined && c.tiles.q2.above === 1,
  `Q2: status, seeds and test windows; a version-1 above on fewer than ${FEW} windows reads too few draws`);
ok(c.meta.q2.fewWindows === FEW && !/0\.8/.test(c.meta.q2.rule) && c.meta.q2.rule.includes(`under ${FEW} test windows`), `Q2 meta: the power rule from controlRules.json: ${c.meta.q2.rule}`);
ok(cg.lotto.q2.drawsUsed === 1000 && cg.crypto.q2.drawsUsed === 212 && cg.crypto.q2.drawsCap === 1000,
  `Q2: the draws the windows came from, (train + test) / 2 + window - 1, apart from the 1000 asked: ${cg.crypto.q2.drawsUsed}`);
ok(c.tiles.q0.noTest.some((x) => x.game === 'euromillions' && x.why === 'no ranking for this game yet') && !c.tiles.q0.noTest.some((x) => x.game === 'lotto')
  && cg.euromillions.errors.includes('q0') && !cg.lotto.errors.includes('q0') && c.tiles.rows.missing.join() === 'shares,cryptoweek,sharesweek',
  'the tiles name the games with no row test (never "none under") and the market games with no rows report');
ok(cg.lotto.fc.fits === 1 && cg.lotto.fc.ignored === 1 && cg.lotto.fc.chanceShare === 0.25 && cg.lotto.fc.tableRows === 275 && cg.lotto.fc.lockboxRows === 25 && cg.lotto.fc.variants[0].key === 'lr' && cg.lotto.fc.variants[0].share === 0.3117,
  'FC: the verdict counts, the chance share 3 / (9 + 3), the table and lockbox rows in draws');
ok(cg.crypto.rows.window === 231 && cg.crypto.rows.rowsScored === 1 && cg.crypto.rows.betterThanUniform.join() === 'Chronos Model' && cg.crypto.rows.betterThanReference.length === 0
  && cg.crypto.rows.referenceVsUniform.mean === 0.0923 && cg.lotto.rows === null, 'market rows: the window, the rows against uniform and GARCH; a lottery game has none');
const drawer = request(app, '/api/admin/controls/crypto', ADMIN).body;
ok(drawer.q0.modes.shuffled.perRow['M Model'] === 0.642 && drawer.q2.perSeed.real.length === 0 && drawer.rows.table.length === 3 && drawer.regimes[0].label === 'calm', 'the drawer: the modes, the rows table and the regime reading');
ok(drawer.q0.table.map((r) => r.row).join() === 'L Model,M Model' && drawer.q0.table[1].notLive === 30 && drawer.q0.band.from === 'shuffled' && drawer.q0.band.ceiling === 0.8,
  'the drawer: every row of the family, lowest p first, with its not-live draws; the band as context');
const lottoTable = request(app, '/api/admin/controls/lotto', ADMIN).body.q0.table;
ok(lottoTable.map((r) => r.row).join() === 'B Model,A Model,C Model,D Model,E Model,F Model' && lottoTable.find((r) => r.row === 'E Model').fresh.state === 'not confirmed',
  'the lottery drawer: the whole family, the judged row with its verdict; the short row is not compared');
// The row test since 22 Dec 2026 (src/RowChance.py; second audit: js-numbers-7, controls-eval-1, controls-eval-2), as
// the readers pass it on. Each only on a report that carries it - the report above, from before, reads as it did.
//   markets   a row's forward difference beside its block p (the drawer only; recorded, the block p stays the test)
//   verdicts  re-testable: the attempt, its level, the verdict's power at the stated edge, the earlier verdicts (drawer)
//   a row whose method changed: the day its flags and follow-ups read from
//   pick3     avgHits / bestDay are digits in place, the distinct digits shared beside them under their own name
{
  const next = JSON.parse(JSON.stringify(report));
  const rules = { verdictLevels: [0.01, 0.005, 0.0025], edge: 0.2, powerWanted: 0.5, minVerdict: 52, maxVerdict: 156, series: null };
  Object.assign(next.games.crypto.chance, rules, { forward: 6, forwardUnder: 1 });
  const lead = next.games.crypto.models[0].chance;
  lead.forward = { diff: 0.21234, p: 0.004, days: 19, seen: 0.71234, unseen: 0.60111, gap: 0.11123, persistence: { diff: 0.05049, p: 0.21, days: 19 } };
  lead.seriesBreak = '2026-10-01';
  lead.fresh = { ...fresh('not confirmed', '2026-09-27', 52, 60, { verdictAt: '2026-11-20', decidedOn: '2026-11-21', p: 0.3, mean: 0.9, null: 0.85 }),
    attempt: 2, attempts: 3, alpha: 0.005, power: 0.41, edge: 0.17, reopened: true, freshFrom: '2026-10-01', setAside: 3, flagForwardP: 0.03, forwardP: 0.2, forwardDiff: 0.1,
    past: [{ attempt: 1, state: 'not confirmed', since: '2026-09-06', verdictAt: '2026-09-20', verdictLength: 12, p: 0.4, mean: 0.8, null: 0.8, reopened: true }, 'junk'] };
  next.games.pick3 = { metric: 'profit_bound', minDrawsForRanking: 10, bestModel: 'P1 Model',
    models: [
      { name: 'P1 Model', draws: 40, avg_hits: 0.36, avg_digits_shared: 0.86, best_hits: 2, profit_bound: -0.2, profit_total: -10, profit_per_bet: -0.25, bets: 40, ...tested(40, 0, 0.36, 0.3, 0.2, 0.4) },
      { name: 'P2 Model', draws: 40, avg_hits: 0.3, best_hits: 3, profit_bound: -0.3, profit_total: -12, profit_per_bet: -0.3, bets: 40, ...tested(40, 0, 0.3, 0.3, 0.5, 0.5) }],
    chance: summary('exact', { family: 2, liveMax: 40, expected: 0.08, ...rules, series: '2026-12-22' }) };
  const cd = admin.controlsDrawer('crypto', {}, next).q0;
  const line = cd.table.find((r) => r.row === 'L Model');
  ok(JSON.stringify(line.forward) === '{"diff":0.212,"p":0.004,"days":19,"seen":0.712,"unseen":0.601,"gap":0.111,"persistence":{"diff":0.05,"p":0.21}}'
    && cd.test.forward === 6 && cd.test.forwardUnder === 1 && line.p === 0.03,
    `the drawer: a market row's forward difference beside its block p, which stays its p: ${JSON.stringify(line.forward)}`);
  ok(line.fresh.state === 'not confirmed' && line.fresh.attempt === 2 && line.fresh.attempts === 3 && line.fresh.alpha === 0.005 && line.fresh.power === 0.41 && line.fresh.edge === 0.17
    && line.fresh.verdictLength === 52 && line.fresh.reopened === true && line.fresh.freshFrom === '2026-10-01' && line.fresh.setAside === 3
    && line.fresh.flagForwardP === 0.03 && line.fresh.forwardP === 0.2 && line.fresh.forwardDiff === 0.1 && line.seriesBreak === '2026-10-01',
    `the drawer: "not confirmed" with its draws, its power at the stated edge, its attempt and level: ${JSON.stringify(line.fresh)}`);
  ok(line.fresh.past.length === 1 && line.fresh.past[0].attempt === 1 && line.fresh.past[0].verdictLength === 12 && line.fresh.past[0].reopened === true && line.fresh.past[0].p === 0.4,
    'the drawer: the earlier verdicts, a short one marked reopened');
  ok(JSON.stringify(cd.test.verdictLevels) === '[0.01,0.005,0.0025]' && cd.test.edge === 0.2 && cd.test.powerWanted === 0.5 && cd.test.minVerdict === 52 && cd.test.maxVerdict === 156 && cd.test.series === null,
    'the drawer: the rule a verdict is taken under - each attempt\'s level, the edge and power its length is set for');
  // the overview stays small: no forward figures, no earlier verdicts; the attempt and the power stay with the verdict's line
  const over = admin.controlsOverview({}, next).groups.flatMap((g) => g.games);
  const cryptoCard = over.find((g) => g.game === 'crypto').q0;
  const cardLine = cryptoCard.lowest;
  ok(cardLine.row === 'L Model' && cardLine.forward === undefined && cardLine.seriesBreak === '2026-10-01' && cryptoCard.rows.every((r) => r.forward === undefined), 'the overview: no forward figures (the drawer\'s)');
  const lottoCard = admin.controlsOverview({}, (() => { const x = JSON.parse(JSON.stringify(next)); x.games.lotto.models[0].chance.fresh = lead.fresh; return x; })())
    .groups.flatMap((g) => g.games).find((g) => g.game === 'lotto').q0.rows.find((r) => r.row === 'A Model').fresh;
  ok(lottoCard.attempt === 2 && lottoCard.power === 0.41 && lottoCard.alpha === 0.005 && lottoCard.past === undefined && lottoCard.forwardP === undefined && lottoCard.flagForwardP === undefined,
    `the overview: a verdict's attempt and power, without its earlier verdicts: ${JSON.stringify(lottoCard)}`);
  // 2026-12-23: a running row goes without the level, power and edge of a verdict it does not have yet, the lowest row without
  // its fresh record (its own line has it), the test without the verdict's rule (the drawer's)
  const runs = { ...lead.fresh, state: 'running', verdictAt: null, p: null };
  const openCard = admin.controlsOverview({}, (() => { const x = JSON.parse(JSON.stringify(next)); x.games.lotto.models[0].chance.fresh = runs; return x; })())
    .groups.flatMap((g) => g.games).find((g) => g.game === 'lotto').q0;
  const openRow = openCard.rows.find((r) => r.row === 'A Model').fresh;
  ok(openRow.state === 'running' && openRow.attempt === 2 && openRow.verdictLength === 52 && ['power', 'alpha', 'edge', 'flagDraws', 'p', 'verdictAt'].every((k) => !(k in openRow))
    && openCard.lowest.fresh === undefined && cryptoCard.test.family === cd.test.family && cryptoCard.test.verdictLevels === undefined && cryptoCard.test.forward === undefined,
    `the overview: only what the page writes: ${JSON.stringify(openRow)}`);
  // a report from before 22 Dec 2026: nothing of this, and nothing invented
  const old = admin.controlsDrawer('crypto', {}, report).q0;
  const oldLotto = admin.controlsDrawer('lotto', {}, report).q0.table.find((r) => r.row === 'E Model');
  ok(old.table.every((r) => r.forward === undefined && r.seriesBreak === undefined) && old.test.forward === undefined && old.test.verdictLevels === undefined
    && oldLotto.fresh.state === 'not confirmed' && oldLotto.fresh.attempt === undefined && oldLotto.fresh.past === undefined && oldLotto.fresh.power === undefined,
    'a report from before: no forward column, a verdict without an attempt or a power, as it was written');
  // pick3: digits in place, the shared digits by name; the game's scale date on its test
  const pick = admin.modelsGame(next, 'pick3');
  const p1 = pick.rows.find((r) => r.row === 'P1 Model');
  const p2 = pick.rows.find((r) => r.row === 'P2 Model');
  ok(p1.avgHits === 0.36 && p1.bestDay === 2 && p1.digitsShared === 0.86 && p2.digitsShared === undefined && admin.modelsGame(next, 'lotto').rows.every((r) => r.digitsShared === undefined)
    && admin.controlsDrawer('pick3', {}, next).q0.test.series === '2026-12-22',
    `pick3: avgHits is digits in place, the distinct digits shared stand beside it only where the report wrote them: ${JSON.stringify([p1.avgHits, p1.digitsShared, p2.digitsShared])}`);
  ok(/digits in place/.test(admin.controlsOverview({}, next).meta.q0.metric) && /0\.005, then 0\.0025/.test(admin.controlsOverview({}, next).meta.q0.followed)
    && /forward difference/.test(admin.controlsOverview({}, next).meta.q0.test) && !/judged once on as many new live draws as flagged it \(at least/.test(admin.controlsOverview({}, next).meta.q0.followed),
    'the Controls page\'s own words: pick3 on digits in place, the verdict re-testable, the forward difference beside the block p');
  // the pages show it: the Models drawer's hits column, the Controls drawer's Forward column and earlier verdicts,
  // "not confirmed" with its power
  const webPage = (name) => fs.readFileSync(path.join(__dirname, '..', 'web', 'src', 'pages', 'admin', name), 'utf-8');
  const modelsDrawer = webPage('ModelsDrawer.tsx');
  const controlsDrawer = webPage('ControlsDrawer.tsx');
  const bits = webPage('bits.tsx');
  ok(/r\.digitsShared !== null/.test(modelsDrawer) && /'In place'/.test(modelsDrawer) && /digits shared \{fixed\(r\.digitsShared\)\}/.test(modelsDrawer),
    'the Models drawer: pick3\'s column reads "In place", the digits shared under it by name');
  ok(/>Forward<\/th>/.test(controlsDrawer) && /seen − unseen \{signedFixed\(r\.forward\.gap\)\}/.test(controlsDrawer) && /pastText\(x, d\.unit, vs\)/.test(controlsDrawer)
    && /In place per/.test(controlsDrawer) && /method changed: flags read from/.test(controlsDrawer),
    'the Controls drawer: the Forward column with the seen-minus-unseen gap, a row\'s earlier verdicts, pick3\'s column, a method change');
  ok(/f\.state === 'not confirmed' \? powerText\(f\) : ''/.test(bits) && /attemptText\(f\)/.test(bits) && /needs < \$\{f\.alpha \?\? verdictAlpha\}/.test(bits),
    'a verdict\'s line: "not confirmed" with its power at the stated edge, its attempt, its own level');
}
// a plan that waits on the Models page (2026-12-23): from 28 Dec 2026 the plan follows no row while no book is ahead of
// the market (markets.js, the edge rule); the page named nothing then, as if the game had no record
{
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'admin-follows-'));
  try {
    const row = (name, bound) => ({ name, exact: 0.1, adjacent: 0.3, direction: 0.5, trades: 20, pnl_cash: 5, plan_days: 60, plan_positions: 40, plan_edge: bound + 0.3, plan_edge_se: 0.1, plan_bound: bound });
    const recordOn = (madeOn, bounds) => ({ market: 'crypto', k: 10, generated_at: `${madeOn}T00:16:00+00:00`, instruments: [{ symbol: 'BTC', name: 'Bitcoin', active: true }], models: bounds.map((b, i) => row(`${'AB'[i]} Model`, b)),
      best: 'A Model', next: { made_on: madeOn, instruments: { BTC: { base: 100, predictions: [] } } }, daily: [], trading: { stake: 100, followed: { points: [], rule_from: '2026-12-28' } } });
    fs.mkdirSync(path.join(dir, 'markets')); fs.mkdirSync(path.join(dir, 'database'));
    const followsAt = (rec) => {
      fs.writeFileSync(path.join(dir, 'markets', 'crypto.json'), JSON.stringify(rec));
      return admin.followsOf('crypto', require('../markets').loadMarket(path.join(dir, 'markets'), 'crypto'));
    };
    const waiting = followsAt(recordOn('2026-12-27', [-0.2, -0.1]));
    ok(JSON.stringify(waiting) === JSON.stringify({ row: null, waits: true, page: 'Crypto', book: 'daily', byBook: false, rule: 'daily round trip' }), `the plan waits: said, with no row: ${JSON.stringify(waiting)}`);
    const ahead = followsAt(recordOn('2026-12-27', [-0.2, 0.1]));
    ok(ahead.row === 'B Model' && ahead.waits === false && ahead.byBook === true, `a book ahead: the row it follows: ${JSON.stringify(ahead)}`);
    ok(followsAt(recordOn('2026-12-20', [-0.2, -0.1])).row === 'A Model' && admin.followsOf('lotto', {}) === null && admin.followsOf('crypto', null) === null,
      'before the change the old rule still names a row; a lottery game and a market without its record name none');
    const listed = admin.modelsSummary(report, {}, { follows: { crypto: waiting } }).games.find((g) => g.game === 'crypto');
    ok(listed && listed.follows.waits === true && listed.follows.row === null, 'the Models page is sent the waiting plan');
  } finally { fs.rmSync(dir, { recursive: true, force: true }); }
  const src = (...p) => fs.readFileSync(path.join(__dirname, '..', 'web', 'src', ...p), 'utf-8');
  ok(/if \(f\?\.waits\) return `[^`]*plan behind the \$\{f\.page\} page waits: no \$\{f\.book\} book is ahead of the market`/.test(src('pages', 'admin', 'bits.tsx'))
    && /waits: bool\(f\.waits\)/.test(src('api.ts')), 'the models line says the plan waits');
  // a deep-learning backtest's record says where its weights come from (RunBacktest.weights_note): behind the "?" of its
  // score, in the record's own words, nothing on a record from before
  ok(/typeof t\.weights === 'string' && t\.weights \? \(\s*<p>\s*<b>Weights<\/b>: \{t\.weights\}/.test(src('pages', 'admin', 'BacktestsPage.tsx')),
    'the Backtests page: the deep-learning help carries the record\'s weights note');
}
// the Market rows help names the probability floor, each row's kind and the Regime HMM feature set (the old markets page's C16 / C17)
ok(drawer.rows.floor === 0.001 && drawer.rows.table.map((x) => x.kind).join() === 'market,foundation,baseline' && drawer.rows.hmmFeatures === 'returns' && drawer.q2.quantum === true,
  `the drawer: the probability floor, each row's kind, the HMM feature set and the Q2 quantum flag: ${JSON.stringify([drawer.rows.floor, drawer.rows.table.map((x) => x.kind)])}`);
const lottoDrawer = request(app, '/api/admin/controls/lotto', ADMIN).body;
ok(lottoDrawer.q2.perSeed.real.length === 3 && lottoDrawer.fc.variants[1].above[0] === 'C Model' && lottoDrawer.rows === null && lottoDrawer.regimes === null, 'the lottery drawer: per seed, the variants in full, no market parts');

// The 26 Oct 2026 report (MarketRows.py): the baselines carry a log-score and every row is held against the column
// frequencies (vs_frequency). The fixture above is a report from before: its new parts read null or empty.
ok(cg.crypto.rows.frequency === null && cg.crypto.rows.betterThanFrequency.length === 0 && cg.crypto.rows.referenceVsFrequency === null
  && cg.crypto.rows.frequencyVsUniform === null && cg.crypto.rows.baselines === 1 && drawer.rows.smoothing === null && drawer.rows.table.every((x) => x.vsFrequency === null)
  && c.tiles.rows.frequencyGames === 0 && c.tiles.rows.referenceAboveFrequency === 0, 'market rows: a report from before 26 Oct 2026 has no frequency parts');
const iv = (mean, lo, hi, verdict) => ({ mean, lo, hi, days: 231, verdict });
const freqRecord = { market: 'crypto', generated_at: '2026-11-01T09:54:09+00:00', days_requested: 250, days_scored: 231, first_day: '2026-03-01', last_day: '2026-10-31',
  uniform_log_score: -2.3026, probability_floor: 0.0001, reference: 'GARCH Model', frequency_reference: 'column_frequency', frequency_smoothing: 1, lockbox_days_withheld: 19, errors: {},
  rows: [
    { name: 'GARCH Model', kind: 'market', days: 231, log_score: -2.208, vs_uniform: iv(0.095, 0.07, 0.12, 'better'), vs_reference: null, vs_frequency: iv(0.027, 0.01, 0.045, 'better') },
    { name: 'Chronos Model', kind: 'base', days: 231, log_score: -2.228, vs_uniform: iv(0.074, 0.05, 0.1, 'better'), vs_reference: iv(-0.02, -0.03, -0.01, 'worse'), vs_frequency: iv(0.007, -0.01, 0.02, 'no difference') },
    { name: 'column_frequency', kind: 'baseline', days: 231, log_score: -2.235, vs_uniform: iv(0.0676, 0.0476, 0.087, 'better'), vs_reference: iv(-0.027, -0.045, -0.01, 'worse'), vs_frequency: null },
    { name: 'global_frequency', kind: 'baseline', days: 231, log_score: -2.236, vs_uniform: iv(0.066, 0.045, 0.086, 'better'), vs_reference: iv(-0.028, -0.05, -0.01, 'worse'), vs_frequency: iv(0.011, 0.004, 0.019, 'better') },
    { name: 'Regime HMM Model', kind: 'market', days: 231, log_score: -2.246, vs_uniform: iv(0.057, 0.03, 0.08, 'better'), vs_reference: iv(-0.038, -0.05, -0.02, 'worse'), vs_frequency: iv(-0.011, -0.03, 0.01, 'no difference') },
    { name: 'random', kind: 'baseline', days: 231, log_score: -2.3026, vs_uniform: iv(0, 0, 0, 'no difference'), vs_reference: iv(-0.095, -0.12, -0.07, 'worse'), vs_frequency: iv(-0.068, -0.087, -0.048, 'worse') },
  ] };
const fr = admin.rowsOf(freqRecord);
ok(fr.rowsScored === 2 && fr.baselines === 3 && fr.betterThanUniform.join() === 'Chronos Model,Regime HMM Model' && fr.betterThanFrequency.length === 0 && fr.betterThanReference.length === 0
  && fr.frequency === 'column_frequency' && fr.referenceVsFrequency.verdict === 'better' && fr.frequencyVsUniform.mean === 0.0676,
  `market rows: two rows beat uniform, neither beats the frequencies, and a baseline beating another (global over column) is no row that beats them: ${JSON.stringify(fr)}`);
const fo = admin.controlsOverview({ crypto: { rows: freqRecord } }, report).tiles.rows;
ok(fo.frequencyGames === 1 && fo.referenceAboveFrequency === 1 && fo.beatReference === 0, 'the tile: GARCH beats the frequencies in 1 of the 1 game with the new report');
const fd = admin.controlsDrawer('crypto', { rows: freqRecord }, report).rows;
const fdRow = (name) => fd.table.find((x) => x.row === name);
ok(fd.smoothing === 1 && fd.table.length === 6 && fdRow('column_frequency').logScore === -2.235 && fdRow('column_frequency').frequency === true && fdRow('column_frequency').vsFrequency === null
  && fdRow('Chronos Model').vsFrequency.verdict === 'no difference' && fdRow('random').vsFrequency.mean === -0.068 && fd.table[2].row === 'column_frequency',
  'the drawer: every row with its interval against the frequencies, the baselines scored and sorted among the rows by log-score');
const fread = admin.weekReading({ crypto: { rows: freqRecord } }, report).games.crypto.rows;
ok(fread.rows.map((r) => r.row).join() === 'GARCH Model,Chronos Model,Regime HMM Model' && fread.rows[0].vsFrequency.verdict === 'better' && fread.rows[0].vsReference === undefined
  && fread.baselines.map((r) => r.row).join() === 'column_frequency,global_frequency,random' && fread.baselines[0].vsFrequency === undefined && fread.baselines[2].vsUniform.verdict === 'no difference'
  && admin.stateOf('rows', { rows: fread }) === 'beat GARCH: none · GARCH vs uniform: better',
  `the reading: the model rows as before (now with vs the frequencies), the scored baselines apart, the week-over-week state over the model rows: ${JSON.stringify(fread)}`);
const oldRead = admin.weekReading({ crypto: { rows: { ...freqRecord, frequency_reference: undefined, rows: freqRecord.rows.map(({ vs_frequency, ...r }) => (r.kind === 'baseline' ? { ...r, log_score: null } : r)) } } }, report).games.crypto.rows;
ok(oldRead.rows.length === 3 && oldRead.rows.every((r) => r.vsFrequency === undefined) && oldRead.baselines.length === 0, 'the reading of a report from before: no vsFrequency, no scored baselines');
// 2026-12-21: frequencies that score below uniform (sharesweek, 20 Dec 2026). GARCH no different from uniform but
// 'better' than the frequencies is not credited; a row above both is; the tile counts GARCH only where it beats both,
// and counts the games whose frequencies sit below uniform.
const weakRecord = { ...freqRecord, market: 'sharesweek', rows: [
  { name: 'GARCH Model', kind: 'market', days: 237, log_score: -2.2957, vs_uniform: iv(0.007, -0.006, 0.02, 'no difference'), vs_reference: null, vs_frequency: iv(0.023, 0.005, 0.041, 'better') },
  { name: 'Chronos Model', kind: 'base', days: 237, log_score: -2.31, vs_uniform: iv(-0.01, -0.03, 0.01, 'no difference'), vs_reference: iv(-0.01, -0.03, 0.01, 'no difference'), vs_frequency: iv(0.012, 0.002, 0.022, 'better') },
  { name: 'Regime HMM Model', kind: 'market', days: 237, log_score: -2.28, vs_uniform: iv(0.02, 0.004, 0.036, 'better'), vs_reference: iv(0.01, -0.01, 0.03, 'no difference'), vs_frequency: iv(0.036, 0.012, 0.06, 'better') },
  { name: 'random', kind: 'baseline', days: 237, log_score: -2.3026, vs_uniform: iv(0, 0, 0, 'no difference'), vs_reference: iv(-0.007, -0.02, 0.006, 'no difference'), vs_frequency: iv(0.0162, 0.0055, 0.0265, 'better') },
  { name: 'column_frequency', kind: 'baseline', days: 237, log_score: -2.3188, vs_uniform: iv(-0.016, -0.027, -0.005, 'worse'), vs_reference: iv(-0.023, -0.041, -0.005, 'worse'), vs_frequency: null },
] };
const wr = admin.rowsOf(weakRecord);
ok(wr.betterThanFrequency.join() === 'Regime HMM Model' && wr.referenceVsFrequency.verdict === 'better' && wr.referenceVsBaselines === 'no difference'
  && wr.frequencyBelowUniform === true && wr.bootstrapBlock === null && fr.frequencyBelowUniform === false && fr.referenceVsBaselines === 'better',
  `market rows, frequencies below uniform: only the row above uniform and the frequencies both is credited; the report is flagged: ${JSON.stringify(wr)}`);
const wo = admin.controlsOverview({ crypto: { rows: freqRecord }, sharesweek: { rows: weakRecord } }, report).tiles.rows;
ok(wo.frequencyGames === 2 && wo.referenceAboveFrequency === 1 && wo.frequencyBelowUniform === 1,
  `the tile: GARCH beats uniform and the frequencies in 1 of 2 games (not in sharesweek, whose frequencies sit below uniform): ${JSON.stringify(wo)}`);
ok(admin.rowsOf({ ...weakRecord, bootstrap_block: 4, frequency_below_uniform: true }).bootstrapBlock === 4, 'the bootstrap block of a 2026-12-21 report is passed on');
// the number of comparisons per interval column is passed on (2026-12-21): the reference is held against both baselines
// too, so 3 model rows there; 1 above both; 3 x 2.5% by chance alone
ok(wr.comparisons && wr.comparisons.vsBaselines.rows === 3 && wr.comparisons.vsBaselines.better === 1 && wr.comparisons.vsBaselines.chanceBetter === 0.08
  && wr.comparisons.vsFrequency.better === 3 && wr.comparisons.vsReference.rows === 2,
  `market rows: the comparisons per interval column are passed on: ${JSON.stringify(wr.comparisons)}`);

// models: the summary and one game
const m = request(app, '/api/admin/models', ADMIN).body;
const mk = m.games.find((g) => g.game === 'keno');
ok(mk.best.value === 0.117 && mk.best.profitPerBet === -0.195 && /fair ticket/.test(mk.measure.against) && mk.chance.inTile === false && mk.band === undefined,
  'keno: the bound comes with the raw profit per bet and what it is measured against; its row test is on hits, information only');
const ml = m.games.find((g) => g.game === 'lotto');
ok(ml.top.join() === 'A Model,B Model,C Model,D Model,E Model' && ml.since.best.row === 'B Model' && ml.best.inBand === undefined && m.topN === 5, 'the summary: the five users see, the best since the freeze');
ok(ml.best.chance.row === 'A Model' && ml.best.chance.mean === 1.3 && ml.best.chance.live === 14 && ml.best.chance.null === 0.8 && ml.best.chance.p === 0.021
  && ml.best.chance.pHolm === 0.126 && ml.best.chance.fresh.state === 'running' && ml.chance.test.under === 3 && ml.chance.error === null && ml.chance.inTile === true,
  'the summary: the best row\'s test on its live draws, its own mean, draws and null beside its p (the all-draws value never stands alone next to it)');
ok(m.games.find((g) => g.game === 'crypto').top.join() === 'L Model,N Model' && request(app, '/api/admin/models/crypto?scope=top', ADMIN).body.rows.map((r) => r.row).join() === 'L Model,N Model',
  'the top rows are those in the newest day\'s table: a ranked row missing from it is passed over, as on the users\' pages');
const mc = m.games.find((g) => g.game === 'crypto');
const cm = request(app, '/api/admin/models/crypto', ADMIN).body;
ok(mc.best.live === 20 && cm.rows.find((r) => r.row === 'M Model').live === 20 && cm.rows.find((r) => r.row === 'N Model').live === 0 && ml.best.live === undefined,
  'a market row\'s live draws next to all its draws; none for a lottery row');
const all = request(app, '/api/admin/models/lotto', ADMIN).body;
const top = request(app, '/api/admin/models/lotto?scope=top', ADMIN).body;
ok(all.scope === 'all' && all.shown === 7 && all.of === 7 && top.scope === 'top' && top.shown === 5 && top.rows.every((r) => r.top) && top.of === 7, 'scope: every row, or the top five only');
ok(all.rows.find((r) => r.row === 'Young Model').young === true && all.rows.every((r) => r.inBand === undefined) && all.band === undefined
  && all.rows.find((r) => r.row === 'D Model').chance.p === 0.3 && all.rows.find((r) => r.row === 'Young Model').chance.inFamily === false
  && all.rows.find((r) => r.row === 'Young Model').chance.pHolm === null && all.chance.test.family === 6,
  'the young flag; no greying any more - each row its test line, a short row outside the family without a corrected p');
ok(all.multiPick.rows.length === 2 && top.multiPick.rows.length === 1 && all.multiPick.chance[9] === 0.08395, 'multi-pick: the rows with extras, filtered by the scope; the exact chance');
ok(all.combination.control.pValue === 0.188 && all.combination.control.consistentWithLuck === true && all.combination.beatsBestSingle === null, 'combination: the p value travels with the value; "beats" only for profit');
// the combination control (21 Dec 2026): a lottery set held to fair draws carries the luck verdict; the keno fixture is
// an older report's control (no null: the real draws shuffled), which sees timing only - no verdict, its count kept
ok(all.combination.control.null === 'fair' && all.combination.control.replicates === 100, 'combination: the fair-draw control and its replicates');
const kg = request(app, '/api/admin/models/keno', ADMIN).body;
ok(kg.rows[0].bySize.length === 2 && kg.rows[0].bySize[0].size === 5 && kg.combination.measure.capped === false && kg.combination.beatsBestSingle === true, 'keno: per ticket size, the uncapped combination');
ok(kg.combination.control.null === 'timing' && kg.combination.control.consistentWithLuck === false && kg.combination.control.replicates === 100
  && kg.combination.control.pValue === 0.297, 'combination: an older report\'s shuffled lottery control is timing only, never "no edge"');
// A p above 0.05 is not "no edge" (22 Dec 2026): the control carries the draws its set was scored on and the smallest
// edge over its own mean it would find about 80% of the time, from its replicates' spread - 1.512 x (p95 - mean):
// (2 - 1.77) x 1.512 = 0.348 hits per draw on the lotto fixture's 14 draws. A timing-only control has no such figure,
// nor a control stored without its mean or 95th percentile. The pages say "not distinguishable ... on N draws" and
// grey a row only for a timing-only or a failed control.
{
  const control = all.combination.control;
  ok(control.draws === 14 && control.minEdge === 0.348 && kg.combination.control.minEdge === null && kg.combination.control.draws === 48,
    `combination: the draws behind the p value and the smallest edge the control would find: ${JSON.stringify(control)}`);
  const page = fs.readFileSync(path.join(__dirname, '..', 'web', 'src', 'pages', 'admin', 'ModelsPage.tsx'), 'utf-8');
  const drawer = fs.readFileSync(path.join(__dirname, '..', 'web', 'src', 'pages', 'admin', 'ModelsDrawer.tsx'), 'utf-8');
  const homePage = fs.readFileSync(path.join(__dirname, '..', 'web', 'src', 'pages', 'HomePage.tsx'), 'utf-8');
  const said = (text) => /no edge over a fair draw|no better than shuffled|no better than the outcomes shuffled/.test(text);
  ok(!said(page) && !said(drawer) && !said(homePage) && [page, drawer, homePage].every((text) => /not distinguishable from a fair draw/.test(text)),
    'combination: no page reads a p above 0.05 as "no edge"');
  ok(!/consistentWithLuck \? 'grey'/.test(page) && /'error' in control \|\| control\.null === 'timing'\) \? 'grey'/.test(page), 'combination: a row is greyed for a timing-only or a failed control only');
  ok(/Smallest edge found 4 times in 5/.test(drawer) && /control\.minEdge/.test(drawer), 'combination: the drawer shows what the control could have seen');
}

// the learning check of the deep-learning rows (src/LearningCheck.py, 25 Oct 2026): every drawer row carries its
// newest one with the losses, the input-blind fact and its day, or null; the summary names those of the best row
// and the top five; a label only - no row moves, leaves the top five or changes its value on it
const lr = (name) => all.rows.find((r) => r.row === name).learning;
ok(JSON.stringify(lr('A Model')) === JSON.stringify({ verdict: 'counts-only', valLoss: 2.3033, baselineLoss: 2.3034, margin: 0.004, sameTicket: 1, inputBlind: true, windows: 699, date: '2026-10-25', basis: 'validation', training: null }),
  `the drawer: a collapsed row's check with its losses, input-blind and its day: ${JSON.stringify(lr('A Model'))}`);
// the two facts of 25 Dec 2026 pass through when the check carries them, whole numbers only; never on the training draws
{
  const one = (extra) => admin.learningOf({ learning_check: { ...learningCheck('counts-only', 2.3033, 2.3034, 0.004, 1.0).learning_check, ...extra } });
  const spread = { max: 0.0123, mean: 0.0011 }, bestCase = { rho: 0.04, chance: 0.136, fair: 0.1 };
  ok(JSON.stringify(one({ spread, bestCase }).spread) === JSON.stringify(spread) && JSON.stringify(one({ spread, bestCase }).bestCase) === JSON.stringify(bestCase), 'spread and bestCase reach the drawer');
  ok(!('spread' in one({})) && !('bestCase' in one({ bestCase: null, spread: { max: null, mean: 0 } })), 'a check without them, or with half of one, has neither');
  // the second reading of a set game (2026-12-28): whole or not at all; null on a positional game
  const inputReading = { z: 11.2, reads: true, rowHit: 0.3003, countsHit: 0.2888, draws: 716 };
  ok(JSON.stringify(Object.entries(one({ inputReading }).inputReading).sort()) === JSON.stringify(Object.entries(inputReading).sort()) && one({ inputReading }).verdict === 'counts-only',
    'the second reading reaches the drawer beside a counts-only verdict');
  ok(!('inputReading' in one({ inputReading: null })) && !('inputReading' in one({ inputReading: { ...inputReading, z: null } })) && !('inputReading' in one({ inputReading: { ...inputReading, reads: 'yes' } })), 'half a reading is none');
  // the same of the special numbers alone (2026-12-29), each with or without the other; a check of before has neither
  const specialReading = { z: 4.1, reads: true, rowHit: 0.241, countsHit: 0.169, draws: 700 };
  const special = one({ inputReading: { ...inputReading, reads: false }, specialReading });
  ok(JSON.stringify(Object.entries(special.specialReading).sort()) === JSON.stringify(Object.entries(specialReading).sort()) && special.inputReading.reads === false && special.verdict === 'counts-only'
    && !('inputReading' in one({ inputReading: null, specialReading })) && one({ inputReading: null, specialReading }).specialReading.reads === true, 'the reading of the special numbers reaches the drawer beside the main one, or without it (Joker+)');
  ok(!('specialReading' in one({})) && !('specialReading' in one({ specialReading: null })) && !('specialReading' in one({ specialReading: { ...specialReading, rowHit: undefined } })) && !('specialReading' in one({ specialReading: { ...specialReading, reads: 1 } })),
    'half a reading of the special numbers is none');
  // from the report to the Signals card, for the administrator only
  const read = JSON.parse(JSON.stringify(report));
  read.games.euromillions = JSON.parse(JSON.stringify(read.games.lotto));
  read.games.euromillions.models.find((x) => x.name === 'A Model').learning_check.specialReading = specialReading;
  write('database/modelPerformance.json', read);
  const both = [USER, ADMIN].map((who) => request(app, '/api/admin/signals', who));
  write('database/modelPerformance.json', report);
  const stars = both[1].body.games.find((g) => g.game === 'euromillions');
  ok(both[0].statusCode === 403 && !/stars/.test(JSON.stringify(both[0].body)) && stars.signals.filter((x) => x.kind === 'readsSpecial').map((x) => `${x.key} ${x.state}`).join() === 'euromillions|readsSpecial|A Model lead'
    && stars.checked.some((x) => /^the stars of 1 deep-learning row$/.test(x)), `the stars' reading reaches the Signals card: ${JSON.stringify(stars.signals.map((x) => x.key))} ${stars.checked.join()}`);
  // a run that also tried a fresh start says whose weights it kept; a record without one is as it was
  const record = { epochs: 30, cumulativeEpochs: 30, runs: 1 };
  ok(admin.modelsGame(((c) => { c.games.lotto.models.find((x) => x.name === 'A Model').training_record = { ...record, challenge: { kept: 'fresh', stored: 2.32, fresh: 2.305 } }; return c; })(JSON.parse(JSON.stringify(report))), 'lotto')
    .rows.find((r) => r.row === 'A Model').trained.challenge === 'fresh', 'the training record says that a fresh start was kept');
}
ok(lr('Young Model').verdict === 'counts-only' && lr('Young Model').inputBlind === false && lr('Young Model').valLoss > lr('Young Model').baselineLoss && lr('Young Model').date === '2026-10-24'
  && lr('C Model').verdict === 'learns', 'the drawer: a memorising row reads counts-only without being input-blind; a row that learns says so');
ok(['B Model', 'D Model', 'E Model', 'F Model'].every((n) => lr(n) === null) && kg.rows.every((r) => r.learning === null),
  'the drawer: no check, a null one or a verdict LearningCheck.py never writes is no learning check');
ok(JSON.stringify(Object.keys(ml.learning)) === '["A Model","C Model"]' && ml.learning['A Model'].verdict === 'counts-only' && Object.keys(mk.learning).length === 0,
  `the summary: the checks of the best row and the top five only (Young Model is outside them): ${JSON.stringify(Object.keys(ml.learning))}`);
ok(top.rows.find((r) => r.row === 'A Model').learning.inputBlind === true && top.rows.every((r) => r.learning === null || ['A Model', 'C Model'].includes(r.row)),
  'the top scope keeps the checks of its rows');
const unlabelled = JSON.parse(JSON.stringify(report));
unlabelled.games.lotto.models.forEach((x) => { delete x.learning_check; });
const plain = admin.modelsGame(unlabelled, 'lotto');
const labelled = admin.modelsGame(report, 'lotto');
const plainLotto = admin.modelsSummary(unlabelled).games.find((g) => g.game === 'lotto');
ok(JSON.stringify(plain.rows.map((r) => [r.rank, r.row, r.value, r.top, r.chance])) === JSON.stringify(labelled.rows.map((r) => [r.rank, r.row, r.value, r.top, r.chance]))
  && plain.top.join() === labelled.top.join() && plainLotto.best.row === ml.best.row && plainLotto.top.join() === ml.top.join() && Object.keys(plainLotto.learning).length === 0
  && plain.rows.every((r) => r.learning === null), 'the label moves no row: the same ranking, values, best row and top five without it');
// the training record of the deep-learning rows (src/WeightsStamp.py, 2026-12-22): every drawer row carries its newest
// one - the epochs since the weights' last fresh start, that start, the newest draw fitted on, whether the ticket came
// from the stored weights - or null; a record only, no row moves on it
{
  const stamped = JSON.parse(JSON.stringify(report));
  const byName = (n) => stamped.games.lotto.models.find((x) => x.name === n);
  byName('A Model').training_record = { epochs: 65, cumulativeEpochs: 194, freshStart: '2026-12-19', runs: 3, fittedThrough: '2026-12-21', warmStart: true, liveWeights: true, validationShare: 0, date: '2026-12-21' };
  byName('B Model').training_record = { epochs: 40, cumulativeEpochs: 40, freshStart: '2026-12-10', runs: 1, fittedThrough: '2026-12-10', warmStart: false, liveWeights: false, validationShare: 0.2, date: '2026-12-10' };
  byName('C Model').training_record = { epochs: 12, cumulativeEpochs: 12, freshStart: null, countedFrom: '2026-12-22', runs: 1, fittedThrough: '2026-12-22', warmStart: true, liveWeights: true, restored: true, date: '2026-12-22' };
  byName('D Model').training_record = { epochs: 'many', freshStart: 'yesterday' };
  byName('E Model').training_record = null;
  const view = admin.modelsGame(stamped, 'lotto');
  const tr = (n) => view.rows.find((r) => r.row === n).trained;
  ok(JSON.stringify(tr('A Model')) === JSON.stringify({ epochs: 65, cumulativeEpochs: 194, runs: 3, freshStart: '2026-12-19', countedFrom: null, fittedThrough: '2026-12-21',
    warmStart: true, liveWeights: true, restored: false, validationShare: 0, date: '2026-12-21' }), `the drawer: a row's training record with its fresh start and its epochs since: ${JSON.stringify(tr('A Model'))}`);
  ok(tr('B Model').liveWeights === false && tr('B Model').warmStart === false && tr('B Model').cumulativeEpochs === 40, 'the drawer: a day made again says its ticket came from fresh weights');
  ok(tr('C Model').freshStart === null && tr('C Model').countedFrom === '2026-12-22' && tr('C Model').restored === true && tr('C Model').validationShare === null,
    'the drawer: weights from before the record are counted from their first stamped run');
  ok(['D Model', 'E Model', 'F Model', 'Young Model'].every((n) => tr(n) === null) && admin.modelsGame(report, 'lotto').rows.every((r) => r.trained === null),
    'the drawer: no record, a null one or one without an epoch count is no training record');
  const before = admin.modelsGame(report, 'lotto');
  ok(JSON.stringify(view.rows.map((r) => [r.rank, r.row, r.value, r.top])) === JSON.stringify(before.rows.map((r) => [r.rank, r.row, r.value, r.top])) && view.top.join() === before.top.join(),
    'the record moves no row: the same ranking, values and top five with it');
}
// the check on the training draws (20 Dec 2026, src/LearningCheck.check_training): a row with validation share 0 is
// read on all its training windows - 'counts-only' on them (by the loss alone) or 'unchecked', never 'learns' - and
// its numbers pass through under training, with the two facts (inputBlind, near) beside the verdict; the old bare
// 'unchecked' keeps a null training; the ranking does not move on it
{
  const numbers = (extra = {}) => ({ windows: 3547, draws: 3607, loss: 2.30261, baselineLoss: 2.30262, margin: 0, sameTicket: 0.4234,
    inputBlind: false, near: true, countsTicket: [5, 0, 4], servedTicket: [6, 0, 4], servedIsCounts: false, servedGap: [8, 0, 0],
    countsAgree: [0.4123, 0.97, 0.99], topGap: [8, 4, 19], meanKl: 0.000031, maxDiff: 0.00213, maxSe: 0.431, ...extra });
  const keno = (k) => Array.from({ length: k }, (_, i) => i + 1);
  const trained = JSON.parse(JSON.stringify(report));
  const byName = (n) => trained.games.lotto.models.find((x) => x.name === n);
  const reason = 'no validation draws: the row trains on every draw';
  // a stray top-level inputBlind on a training label stays false: the in-sample fact lives under training only
  byName('B Model').learning_check = { verdict: 'counts-only', basis: 'training', reason, windows: 0, inputBlind: true, training: numbers(), date: '2026-12-20' };
  byName('D Model').learning_check = { verdict: 'unchecked', basis: 'training', reason, windows: 0,
    training: numbers({ loss: 1.2, inputBlind: true, near: 'yes', bogus: 'x' }), date: '2026-12-20' };
  byName('E Model').learning_check = { verdict: 'learns', basis: 'training', reason, windows: 0, training: numbers(), date: '2026-12-20' };
  byName('F Model').learning_check = { verdict: 'unchecked', reason, windows: 0, date: '2026-12-16' };
  byName('A Model').learning_check = { verdict: 'counts-only', basis: 'training', reason, windows: 0, date: '2026-12-20' };
  byName('C Model').learning_check = { verdict: 'counts-only', basis: 'training', reason, windows: 0, date: '2026-12-20',
    training: numbers({ servedTicket: null, servedIsCounts: false, servedGap: [1, 2, 3] }) };
  byName('Young Model').learning_check = { verdict: 'unchecked', basis: 'training', reason, windows: 0, date: '2026-12-20',
    training: numbers({ countsTicket: keno(20), servedTicket: keno(20), servedGap: Array(20).fill(0), countsAgree: Array(20).fill(1), topGap: keno(20) }) };
  const tg = admin.modelsGame(trained, 'lotto');
  const tl = (name) => tg.rows.find((r) => r.row === name).learning;
  ok(JSON.stringify(tl('B Model')) === JSON.stringify({ verdict: 'counts-only', valLoss: null, baselineLoss: null, margin: null, sameTicket: null, inputBlind: false,
    windows: 0, date: '2026-12-20', basis: 'training', training: { windows: 3547, draws: 3607, loss: 2.3026, baselineLoss: 2.3026, margin: 0, sameTicket: 0.423,
      inputBlind: false, near: true, countsTicket: [5, 0, 4], servedTicket: [6, 0, 4], servedIsCounts: false, servedGap: [8, 0, 0], countsAgree: [0.412, 0.97, 0.99],
      topGap: [8, 4, 19], meanKl: 0.00003, maxDiff: 0.0021, maxSe: 0.43 } }),
  `counts-only on the training draws: the basis and its numbers pass through, no validation number: ${JSON.stringify(tl('B Model'))}`);
  ok(tl('D Model').verdict === 'unchecked' && tl('D Model').basis === 'training' && tl('D Model').training.loss === 1.2 && tl('D Model').training.inputBlind === true
    && tl('D Model').training.near === false && !('bogus' in tl('D Model').training) && !('countsBy' in tl('D Model').training),
  'unchecked on the training draws keeps its numbers (only the known ones; a fact is true only when it is true)');
  ok(tl('E Model') === null, "a 'learns' on the training draws is no check: in-sample evidence never shows learning");
  ok(tl('F Model').verdict === 'unchecked' && tl('F Model').basis === 'validation' && tl('F Model').training === null && tl('F Model').date === '2026-12-16',
    'the bare unchecked label of before 20 Dec 2026: no training numbers');
  ok(tl('A Model') === null, 'counts-only on the training draws without its numbers is no label (never the validation tag with null losses)');
  ok(tl('C Model').training.servedTicket === null && tl('C Model').training.servedIsCounts === null && tl('C Model').training.servedGap === null,
    `an unknown served ticket: no served ticket, no 'same/different', no gap: ${JSON.stringify(tl('C Model').training)}`);
  const k20 = tl('Young Model').training;
  ok(k20.countsTicket.length === 20 && k20.servedTicket.length === 20 && k20.servedGap.length === 20 && k20.countsAgree.length === 20 && k20.topGap.length === 20
    && k20.countsTicket[19] === 20, `keno's 20 positions pass whole: ${JSON.stringify(k20)}`);
  byName('B Model').learning_check.training = numbers({ countsTicket: keno(40), topGap: keno(40) });
  const t40 = admin.modelsGame(trained, 'lotto').rows.find((r) => r.row === 'B Model').learning.training;
  ok(t40.countsTicket.length === 32 && t40.topGap.length === 32, 'the lists stop at 32 positions');
  ok(JSON.stringify(tg.rows.map((r) => [r.rank, r.row, r.value, r.top])) === JSON.stringify(labelled.rows.map((r) => [r.rank, r.row, r.value, r.top])),
    'the training-draws label moves no row either');
}
// too few validation windows (21 Dec 2026, src/LearningCheck.check_predictions): 'unchecked' on the validation basis
// with its losses and its window count (sharesmonth's 2 strict windows read counts-only and input-blind before);
// never input-blind, whatever the stored flag says; the bare unchecked label keeps its nulls; no row moves
{
  const few = JSON.parse(JSON.stringify(report));
  const byName = (n) => few.games.lotto.models.find((x) => x.name === n);
  byName('A Model').learning_check = { valLoss: 2.01913, baselineLoss: 2.21024, margin: 1.29371, excessLoss: -0.19, verdict: 'unchecked',
    reason: 'too few validation windows', sameTicket: 1.0, inputBlind: true, windows: 2, date: '2026-12-21' };
  byName('C Model').learning_check = { verdict: 'unchecked', reason: 'no validation draws: the row trains on every draw', windows: 0, date: '2026-12-21' };
  const fg = admin.modelsGame(few, 'lotto');
  const fl = (name) => fg.rows.find((r) => r.row === name).learning;
  ok(JSON.stringify(fl('A Model')) === JSON.stringify({ verdict: 'unchecked', valLoss: 2.0191, baselineLoss: 2.2102, margin: 1.2937, sameTicket: 1, inputBlind: false,
    windows: 2, date: '2026-12-21', basis: 'validation', training: null }),
  `too few validation windows: unchecked with its losses and window count, not input-blind: ${JSON.stringify(fl('A Model'))}`);
  ok(fl('C Model').verdict === 'unchecked' && fl('C Model').windows === 0 && fl('C Model').valLoss === null && fl('C Model').training === null,
    'the bare unchecked label (no validation draws) keeps its nulls');
  ok(JSON.stringify(fg.rows.map((r) => [r.rank, r.row, r.value, r.top])) === JSON.stringify(labelled.rows.map((r) => [r.rank, r.row, r.value, r.top])),
    'the too-few label moves no row either');
}
// the "manual" label (Admin > Parameters, 8 Nov 2026): the rows on a manual setting now, from config/paramOverrides.json; a
// variant row is looked up by its parent; nothing is labelled without the file, and the ranking does not move
{
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'admin-manual-'));
  ok(JSON.stringify(admin.manualRowsOf(root, 'lotto')) === '{}', 'no overrides file: no manual rows');
  fs.mkdirSync(path.join(root, 'config'));
  fs.writeFileSync(path.join(root, 'config', 'paramOverrides.json'), JSON.stringify({ version: 1, games: { lotto: { overrides: {
    markovAlpha: { value: 0.5, rows: ['A Model'] }, useMarkov: { value: false, rows: ['A Model'] }, broken: { rows: ['B Model'] } } } } }));
  const manual = admin.manualRowsOf(root, 'lotto');
  ok(JSON.stringify(manual) === '{"A Model":["markovAlpha","useMarkov"]}', `the rows on a manual setting, an entry without a value left out: ${JSON.stringify(manual)}`);
  const withManual = admin.modelsGame(report, 'lotto', 'all', {}, { manual: { ...manual, 'C Model': ['x'] } });
  ok(JSON.stringify(withManual.rows.find((r) => r.row === 'A Model').manual) === '["markovAlpha","useMarkov"]' && withManual.rows.filter((r) => r.manual).length === 2
    && labelled.rows.every((r) => r.manual === undefined)
    && JSON.stringify(withManual.rows.map((r) => [r.rank, r.row, r.value])) === JSON.stringify(labelled.rows.map((r) => [r.rank, r.row, r.value])),
    'models drawer: the manual rows labelled, the ranking unchanged');
  fs.writeFileSync(path.join(root, 'config', 'paramOverrides.json'), '{broken');
  ok(JSON.stringify(admin.manualRowsOf(root, 'lotto')) === '{}', 'an unreadable overrides file: no labels, no error');
  fs.rmSync(root, { recursive: true, force: true });
}

// phase shift and randomness
const ps = request(app, '/api/admin/phase-shift/lotto', ADMIN).body;
const pa = ps.rows.find((r) => r.row === 'A Model');
ok(ps.rows[0].row === 'A Model' && pa.tracked === true && pa.mostFrequent.lag === 5 && pa.mostFrequent.runs === 4 && JSON.stringify(pa.trail.map((s) => [s[0], s[1]])) === '[[5,3],[7,1],[5,1]]',
  `phase shift: in ranking order, the tracked rule, the run-length trail: ${JSON.stringify(pa.trail)}`);
const gone = ps.rows.find((r) => r.row === 'Gone Model');
ok(gone.trail.length === 8 && gone.earlierSteps === 3 && gone.tracked === false && ps.rows[ps.rows.length - 1].row === 'Gone Model', 'phase shift: the newest 8 steps; rows outside the ranking last');
ok(request(app, '/api/admin/phase-shift/lotto?scope=top', ADMIN).body.rows.map((r) => r.row).join() === 'A Model', 'phase shift: the top scope');
const bygone = ps.rows.find((r) => r.row === 'Bygone Model');
ok(bygone.peak.unchanged === true && bygone.peak.run === '2026-10-03' && bygone.peak.scanned === '2026-10-21' && pa.peak.unchanged === false && pa.peak.run === '2026-10-05',
  `phase shift: a scan with no new draw is no run - the peak dates from the newest recorded run: ${JSON.stringify(bygone.peak)}`);
const psl = request(app, '/api/admin/phase-shift', ADMIN).body.games.find((g) => g.game === 'lotto');
ok(JSON.stringify(psl.commonLags) === JSON.stringify([{ lag: 4, rows: 1, tracked: 1 }, { lag: 5, rows: 1, tracked: 1 }, { lag: 1, rows: 1, tracked: 0 }]) && psl.newestRun === '2026-10-11' && psl.scanned === '2026-10-21',
  `phase shift: the common lags count every row's most frequent peak, with the tracked ones apart: ${JSON.stringify(psl.commonLags)}`);
const rw = request(app, '/api/admin/randomness', ADMIN).body;
const rl = rw.games.find((g) => g.game === 'lotto'); const rc = rw.games.find((g) => g.game === 'crypto');
// 2026-12-22: no fixed tripwire. This report is from before that day (no tests, an autoencoder record of the old
// rule): lotto's entropy of 0.94 is a figure and rings nothing (it was 'entropy' under the 0.95 tripwire), crypto's
// old-rule "alert" is shown as that rule read it and is no ring (it was 'ae'), so crypto has nothing that can ring
ok(rl.status === 'watch' && rl.reasons.join() === 'q2' && rl.q2.real === 0.59 && rl.entropy === 0.94 && rl.tests === null && /before 22 Dec 2026/.test(rl.noTest)
  && rc.reasons.join() === '' && rc.status === 'untested' && rc.canRing.length === 0 && rc.ae.rule === 1 && rc.ae.oldAlert === true && rc.ae.alert === false && rc.ae.minZ === -3.5
  && rc.q2.status === 'too few draws' && rc.window === null && rw.games.length === 2,
  `randomness: what rings by name, the Q2 verdict next to it (too few draws is no Q2 reason); an older report rings on no fixed number: ${JSON.stringify([rl.status, rl.reasons, rc.status, rc.reasons, rc.ae])}`);
ok(rw.meta.fewWindows === FEW && rc.q2.minWindows === FEW && rl.q2.label === 'ABOVE both controls', 'randomness: the power rule from controlRules.json, the label of an above');
const rlg = request(app, '/api/admin/randomness/lotto?scope=top', ADMIN).body;
ok(rlg.models.map((r) => r.row).join() === 'A Model,C Model' && rlg.of === 3 && rlg.topMissing.join() === 'B Model,D Model,E Model',
  'randomness: the model KL rows, lowest first, the top scope, and the top rows with no KL row named');
// the readings the cards' help gives: what the autoencoder ranks and which way is which; a flat lag profile gives a z
// of about 2 on 30 lags, never "near 1" (2026-12-22)
ok(/reconstruction NLL/.test(rw.meta.ae) && /lowest/.test(rw.meta.ae) && /predictability spike/.test(rw.meta.ae) && /counted once/.test(rw.meta.ae) && /under -3/.test(rw.meta.aeOld)
  && /about 2 on 30 lags/.test(ps.meta.z) && !/near 1/.test(ps.meta.z) && /share of flat profiles/.test(ps.meta.flat) && ps.meta.flatAbove === 0.95
  && /number frequency rather than timing/.test(request(app, '/api/admin/phase-shift', ADMIN).body.meta.z) && rw.meta.tripwires === undefined,
  'the meta texts: the autoencoder ranks its newest draw, a flat lag profile reads about 2');
// --- the watches' own nulls (second audit, 2026-12-22; src/WatchNulls.py writes the report's side) -------------------
// (1) the fair-count tests ring by their p against the report's own false-alarm rate, never by a fixed entropy or KL:
//     a standing bias at the fair entropy/KL level rings (the old tripwires: silent), an entropy of 0.90 and a KL of
//     0.3 with every p above the rate ring nothing (the old tripwires: both up);
// (2) the autoencoder's rule 2 rings on the day its newest draw is the lowest or the highest of the pool and on that
//     day only - yesterday's crossing is in the dated record and no ring; an unjudged pool cannot ring;
// (3) a market game has figures and no test, with the report's reason;
// (4) the overview carries each test's p, draws and "sees", the drawer the detail (the furthest number, each
//     position's p, the dated crossings);
// (5) the phase-shift z is passed with the lags scored, a flat profile's median z and the share of flat profiles
//     below it, per run in the trail; a run from before that day has none and reads as before.
{
  const test = (p, extra = {}) => ({ draws: 60, stat: 45.97, df: 44, p, most: { number: 25, count: 15, expected: 8.0, z: 2.66 }, sees: 3.14, ...extra });
  const watchOf = (over) => ({ window: 60, draws_total: 116, kl_vs_history: 0.0251, kl_vs_uniform: 0.0515, entropy_norm: 0.9865, base: 'training', base_draws: 1529, false_alarm: 0.01, no_test: null,
    tests: { window_vs_fair: test(0.39), history_vs_fair: test(0.0776, { draws: 1589, sees: 1.36, source: 'training', from: '2011-10-01', skipped: 2 }),
      window_vs_before: { draws: 60, base_draws: 1529, stat: 43.79, df: 44, p: 0.481 } },
    trend: [{ end_date: '2026-09-05', kl_vs_history: 0.0838, kl_vs_uniform: 0.08, entropy_norm: 0.98, p_fair: 0.00101 }, { end_date: '2026-12-19', kl_vs_history: 0.0251, kl_vs_uniform: 0.0515, entropy_norm: 0.9865, p_fair: 0.39 }],
    model_kl_vs_real: { 'A Model': 0.1 }, ...over });
  const record = (over) => ({ date: '2026-12-21', latest_z: 0.4, min_z_recent: -1.2, alert: false, rule: 2, judged: true, pool: 200, pool_min: 100, rank: 57, false_alarm: 0.01, crossing: null,
    since: '2026-12-01', reset: null, looks: 20, crossings: [], crossings_total: 0, expected: 0.2, ...over });
  const withGame = (watch, anomaly) => {
    const r = JSON.parse(JSON.stringify(report));
    r.games.lotto.randomnessWatch = watch;
    if (anomaly === null) delete r.games.lotto.anomalyWatch; else r.games.lotto.anomalyWatch = anomaly;
    return r;
  };
  const line = (r, game = 'lotto') => admin.randomnessSummary(r, {}).games.find((g) => g.game === game);
  // (1) nothing rings: every p above the rate, whatever the figures
  const quiet = line(withGame(watchOf({}), record({})));
  ok(quiet.status === 'quiet' && quiet.reasons.length === 0 && quiet.canRing.join() === 'window,history,change,ae' && quiet.falseAlarm === 0.01 && quiet.tests.window.p === 0.39
    && quiet.tests.history.draws === 1589 && quiet.tests.history.sees === 1.36 && quiet.tests.history.from === '2011-10-01' && quiet.tests.change.baseDraws === 1529 && quiet.tests.change.sees === null
    && quiet.base === 'training' && quiet.baseDraws === 1529 && quiet.noTest === null, `the watch: three tests with their p, none ringing: ${JSON.stringify(quiet)}`);
  // a standing bias (ball 7 at twice its weight): entropy 0.9865 and KL 0.0251 are the fair levels, the history test rings
  const biased = watchOf({});
  biased.tests.history_vs_fair = test(1.35e-17, { draws: 1589, sees: 1.36, source: 'training', from: '2011-10-01', most: { number: 7, count: 392, expected: 211.9, z: 13.3 } });
  const standing = line(withGame(biased, record({})));
  ok(standing.status === 'watch' && standing.reasons.join() === 'history' && standing.entropy === 0.9865 && standing.klHistory === 0.0251,
    `the watch: a standing bias at the fair entropy and KL rings the history test: ${JSON.stringify(standing.reasons)}`);
  // the old tripwires' side of it: entropy 0.90 and KL 0.3 are figures, the tests decide
  const figures = line(withGame(watchOf({ entropy_norm: 0.90, kl_vs_history: 0.3 }), record({})));
  ok(figures.status === 'quiet' && figures.reasons.length === 0 && figures.entropy === 0.9, 'the watch: entropy and KL are figures, no tripwire');
  const both = watchOf({});
  both.tests.window_vs_fair = test(0.0004);
  both.tests.window_vs_before.p = 0.009;
  ok(line(withGame(both, record({}))).reasons.join() === 'window,change', 'the watch: each test rings on its own p');
  // a p at the rate is no ring; a test the report could not run (too few draws before the window) cannot ring
  const edge = watchOf({});
  edge.tests.window_vs_fair = test(0.01);
  edge.tests.window_vs_before = null;
  const atRate = line(withGame(edge, null));
  ok(atRate.status === 'quiet' && atRate.canRing.join() === 'window,history' && atRate.tests.change === null && atRate.ae === null, 'the watch: p at the rate does not ring; a missing test cannot');
  // (2) the autoencoder's rule 2
  const crossing = { date: '2026-12-21', side: 'low', z: -4.6 };
  const today = line(withGame(watchOf({}), record({ alert: true, crossing: 'low', rank: 1, latest_z: -4.6, crossings: [crossing], crossings_total: 1 })));
  ok(today.status === 'watch' && today.reasons.join() === 'ae' && today.ae.alert === true && today.ae.crossing === 'low' && today.ae.rank === 1 && today.ae.pool === 200
    && today.ae.falseAlarm === 0.01 && today.ae.crossingsTotal === 1 && today.ae.looks === 20 && today.ae.expected === 0.2 && today.ae.crossings === undefined,
    `the autoencoder: its newest draw the lowest of the pool rings, with the rate it rings at: ${JSON.stringify(today.ae)}`);
  const after = withGame(watchOf({}), record({ date: '2026-12-22', looks: 21, crossings: [crossing], crossings_total: 1, expected: 0.21 }));
  const dayAfter = line(after);
  ok(dayAfter.status === 'quiet' && dayAfter.ae.alert === false && dayAfter.ae.crossingsTotal === 1, 'the autoencoder: a crossing rings on its draw only - the next day it is a dated record');
  const drawer = admin.randomnessGame(after, 'lotto');
  ok(JSON.stringify(drawer.ae.crossings) === JSON.stringify([crossing]) && drawer.ae.since === '2026-12-01' && drawer.ae.reset === null, `the drawer: the dated crossings: ${JSON.stringify(drawer.ae)}`);
  const recut = line(withGame(watchOf({}), record({ since: '2026-12-15', reset: '2026-12-15', looks: 5, expected: 0.05 })));
  ok(recut.ae.reset === '2026-12-15' && recut.ae.since === '2026-12-15' && recut.ae.looks === 5, 'the autoencoder: a re-cut history restarts the count, with its day');
  const short = line(withGame(watchOf({}), record({ judged: false, pool: 60, rank: null, false_alarm: null, looks: 0, expected: 0 })));
  ok(!short.canRing.includes('ae') && short.ae.judged === false && short.ae.pool === 60 && short.ae.poolMin === 100, 'the autoencoder: under its pool it is not judged and cannot ring');
  // a rule-2 record that says alert without a side is no ring
  ok(line(withGame(watchOf({}), record({ alert: true, crossing: null }))).reasons.length === 0, 'the autoencoder: no side, no ring');
  // (3) a market game: figures, the report's reason, no test
  const market = JSON.parse(JSON.stringify(report));
  market.games.crypto.randomnessWatch = { window: 60, draws_total: 113, kl_vs_history: 0.0728, kl_vs_uniform: 0.0903, entropy_norm: 0.9608, base: 'training', base_draws: 2013, false_alarm: null,
    tests: null, no_test: "no fair draw: a market's bins are cut from its own returns", trend: [{ end_date: '2026-12-21', kl_vs_history: 0.0728, kl_vs_uniform: 0.0903, entropy_norm: 0.9608 }], model_kl_vs_real: {} };
  market.games.crypto.anomalyWatch = record({});
  const mk = line(market, 'crypto');
  ok(mk.tests === null && /no fair draw/.test(mk.noTest) && mk.falseAlarm === null && mk.canRing.join() === 'ae' && mk.status === 'quiet' && mk.entropy === 0.9608 && mk.base === 'training'
    && mk.trend[0].pFair === undefined, `a market game: figures and the autoencoder, no fair-draw test: ${JSON.stringify([mk.tests, mk.noTest, mk.canRing])}`);
  // a game with fewer stored draws than a window (Viking Lotto): the history test alone, and it can ring
  const young = withGame({ window: null, draws_total: 25, kl_vs_history: null, kl_vs_uniform: null, entropy_norm: null, base: null, base_draws: null, false_alarm: 0.01, no_test: null,
    tests: { window_vs_fair: null, window_vs_before: null, history_vs_fair: test(0.004, { draws: 900, sees: 1.5, source: 'training', from: '2013-01-02' }) }, trend: [], model_kl_vs_real: {} }, null);
  const yl = line(young);
  ok(yl.status === 'watch' && yl.reasons.join() === 'history' && yl.canRing.join() === 'history' && yl.window === null && yl.entropy === null && yl.tests.window === null && yl.noTest === null,
    `the watch: no window yet, the training history is still tested: ${JSON.stringify([yl.status, yl.reasons, yl.canRing])}`);
  // (4) the overview stays small, the drawer has the detail; pick3's positions
  const positional = watchOf({});
  positional.tests.history_vs_fair = { draws: 3000, stat: 700.2, df: 9, p: 5.3e-78, position: 2, positions: [0.494, 1.8e-78, 0.824], most: { position: 2, number: 3, count: 0, expected: 300, z: -18.26 }, sees: 1.15,
    source: 'stored', from: '2018-01-01', skipped: 0 };
  const pos = withGame(positional, record({}));
  const slim = line(pos).tests.history;
  const full = admin.randomnessGame(pos, 'lotto').tests.history;
  ok(slim.p === 5.3e-78 && slim.position === 2 && slim.source === 'stored' && slim.most === undefined && slim.positions === undefined && slim.stat === undefined
    && JSON.stringify(full.positions) === '[0.494,1.8e-78,0.824]' && full.most.position === 2 && full.most.number === 3 && full.most.count === 0 && full.most.z === -18.26 && full.df === 9 && full.skipped === undefined,
    `the overview carries p, draws and sees; the drawer the furthest number and each position's p: ${JSON.stringify(full)}`);
  ok(admin.randomnessGame(withGame(watchOf({}), record({})), 'lotto').tests.history.skipped === 2, 'the drawer: rows of another rule skipped by the history test are counted');
  const trend = admin.randomnessGame(withGame(watchOf({}), record({})), 'lotto').trend;
  ok(trend[0].pFair === 0.00101 && trend[1].pFair === 0.39 && rlg.trend.every((t) => t.pFair === undefined), 'the trend: each window with its own p against the fair draw (none on an older report)');
  // (5) the phase-shift z among flat profiles
  const flatReport = JSON.parse(JSON.stringify(report));
  const la = flatReport.games.lotto.lagAnalysis;
  const stamp = (row, quantiles) => { row.history.forEach((h, i) => { if (quantiles[i] !== null) Object.assign(h, { lags: 30, z_flat: 2.05, z_quantile: quantiles[i] }); }); row.peak = row.history[row.history.length - 1]; };
  stamp(la['A Model'], [null, null, 0.41, 0.52, 0.993]);          // two runs from before the quantile, then three with it
  stamp(la['Young Model'], [0.3, 0.6]);
  const pg = admin.phaseShiftGame(flatReport, 'lotto');
  const a = pg.rows.find((r) => r.row === 'A Model');
  ok(a.peak.zQuantile === 0.993 && a.peak.zFlat === 2.05 && a.peak.lags === 30 && a.peak.z === 2.4, `phase shift: the peak's z with a flat profile's and its place among them: ${JSON.stringify(a.peak)}`);
  // A's trail: +5 x3 (its newest run of the three has a quantile), +7, +5
  ok(JSON.stringify(a.trail.map((s) => [s[0], s[1], s.length, s[6]])) === JSON.stringify([[5, 3, 7, 0.41], [7, 1, 7, 0.52], [5, 1, 7, 0.99]]),
    `phase shift: every step carries its newest run's quantile: ${JSON.stringify(a.trail)}`);
  const goneRow = pg.rows.find((r) => r.row === 'Gone Model');
  ok(goneRow.peak.zQuantile === null && goneRow.peak.zFlat === null && goneRow.peak.lags === null && goneRow.trail.every((s) => s.length === 6), 'phase shift: a run from before the quantile reads as before');
  const flat = admin.phaseShiftSummary(flatReport).games.find((g) => g.game === 'lotto').flat;
  ok(flat.rows === 2 && flat.above === 1 && flat.expected === 0.1 && flat.medianFlat === 2.05 && psl.flat === null,
    `phase shift: the rows above 95% of the flat profiles, beside what chance puts there: ${JSON.stringify(flat)}`);
  // the pages: no chip that cannot change, no fixed tripwire, no "z near 1"
  const src = (...parts) => fs.readFileSync(path.join(__dirname, '..', ...parts), 'utf-8');
  const randomPage = src('web', 'src', 'pages', 'admin', 'RandomnessPage.tsx');
  const phasePage = src('web', 'src', 'pages', 'admin', 'PhaseShiftPage.tsx');
  const adminSource = src('admin.js');
  ok(!/<Chip>normal<\/Chip>/.test(randomPage) && !/status === 'normal'/.test(randomPage) && !/tripwires\./.test(randomPage) && /falseAlarm/.test(randomPage) && /by chance/.test(randomPage),
    'the Randomness page: no "normal" chip, the rate each test rings at');
  ok(!/z near 1 means a flat/.test(phasePage) && /zQuantile/.test(phasePage) && /d\.meta\.flat/.test(phasePage), 'the Phase-shift page: the z among flat profiles, no "z near 1"');
  ok(!/ENTROPY_LOW|KL_HIGH/.test(adminSource) && !/entropy_norm < /.test(adminSource) && !/kl_vs_history > /.test(adminSource), 'admin.js: no fixed entropy or KL tripwire');
}

// a game whose combination search found no set: the note and how many established rows were tried (the old "(N established rows)")
const noSet = JSON.parse(JSON.stringify(report));
noSet.games.lotto.combinations = { metric: 'avg_best_hits', minDrawsForRanking: 10, candidateRows: ['A Model'], evaluated: 0, note: 'fewer than two established rows', best: null };
const noSetCombo = admin.modelsGame(noSet, 'lotto').combination;
ok(noSetCombo.best === null && noSetCombo.note === 'fewer than two established rows' && noSetCombo.candidateRows === 1 && all.combination.candidateRows === 3,
  `combination: no set found keeps its note and the established rows tried: ${JSON.stringify(noSetCombo)}`);

// a market row's live draws: the report's own count over the whole record; the since record stands in only while
// the freeze is on or before the day the markets went live
const withLive = JSON.parse(JSON.stringify(report));
withLive.games.crypto.models.forEach((x, i) => { x.live_draws = [12, 33, 0][i]; });
ok(admin.modelsGame(withLive, 'crypto').rows.map((r) => r.live).join() === '12,33,0', 'live draws from the report\'s live_draws');
const laterFreeze = JSON.parse(JSON.stringify(report));
laterFreeze.games.crypto.since.date = '2026-11-02';
ok(admin.modelsGame(laterFreeze, 'crypto').rows.every((r) => r.live === undefined), 'a later freeze without live_draws: no live split rather than a wrong one');

// a lottery row's live record (src/Liveness.py, 27 Oct 2026): live_draws (live as stored + recovered), live.recovered,
// and - when the report ranks on it (rankedOn 'live', decision 1) - the live value as the ranking value
// with every stored draw's beside it, the 10-draw guard on live draws. A report without it shows no split.
const lotLive = {
  generatedAt: '2026-10-27T09:00:00', games: { vikinglotto: {
    metric: 'avg_hits', minDrawsForRanking: 10, bestModel: 'Meta Model', rankedOn: 'live',
    live: { metric: 'avg_hits', minDrawsForRanking: 10, bestModel: 'Meta Model', models: [] },
    liveness: { checked: 'stamp+git', error: null, draws: 48, allLive: 32, allCounted: 40, rowsLive: 418, rowsRecovered: 67, rowsNotLive: 57, newestNotLive: '2026-06-10',
      rewriteAudit: { rows: 67, hitsAtClose: 42, hitsStored: 57 }, unscheduled: [] },
    // the row tests on the live record (the 26 Oct 2026 production figures: Bayes 0.878 on 41 live draws, p 0.166)
    chance: summary('exact', { family: 2, liveMax: 41, under: 0, expected: 0.36 }),
    models: [
      { name: 'Meta Model', draws: 10, avg_hits: 1.0, best_hits: 2, live_draws: 10, live: { draws: 10, recovered: 0, not_live: 0, avg_hits: 1.0, best_hits: 2 },
        ...tested(10, 0, 1.0, 0.75, 0.2, 0.33) },
      { name: 'Bayes Model', draws: 48, avg_hits: 1.021, best_hits: 3, live_draws: 41, live: { draws: 41, recovered: 8, not_live: 7, avg_hits: 0.878, best_hits: 3 },
        ...tested(41, 7, 0.878, 0.75, 0.166, 0.33) },
      { name: 'New Model', draws: 12, avg_hits: 1.5, best_hits: 3, live_draws: 4, live: { draws: 4, recovered: 0, not_live: 8, avg_hits: 1.25, best_hits: 2 },
        ...tested(4, 8, 1.25, 0.75, 0.3, null) },
    ] } },
};
const vq = admin.controlsDrawer('vikinglotto', { q0: { synthetic: { best_row_mean: 0.86, best_row_sd_across_seeds: 0.07, generated_at: '2026-10-25T10:00:00', rows_compared: 8,
  seeds: [1, 2, 3], days: 120 } } }, lotLive).q0;
const vBayes = vq.table.find((r) => r.row === 'Bayes Model');
ok(vBayes && vBayes.live === 41 && vBayes.notLive === 7 && vBayes.recovered === 8 && vBayes.mean === 0.878 && vq.table.length === 2 && vq.rows.length === 0 && vq.band.ceiling === 1,
  `Q0: a lottery row tested on its live draws (the recovered ones as they stood at the close), its back-built or late ones apart; over 5%, not named on the card: ${JSON.stringify(vBayes)}`);
const vm = admin.modelsGame(lotLive, 'vikinglotto');
const vrow = (name) => vm.rows.find((r) => r.row === name);
ok(vm.rankedOn === 'live' && vm.minDraws === 10 && vrow('Bayes Model').value === 0.878 && vrow('Bayes Model').allValue === 1.021 && vrow('Bayes Model').liveDraws === 41
  && vrow('Bayes Model').draws === 48 && vrow('Bayes Model').live === 41 && vrow('Bayes Model').recovered === 8 && vrow('Bayes Model').young === false
  && vrow('New Model').young === true && vrow('New Model').value === 1.25 && vrow('New Model').allValue === 1.5 && /saved before the sales close/.test(vm.window),
  'models: ranked on the live record - the live value, every stored draw\'s beside it, the guard on live draws (12 stored, 4 live: short)');
ok(vm.liveness.checked === 'stamp+git' && vm.liveness.rowsRecovered === 67 && vm.liveness.rewriteAudit.hitsAtClose === 42 && vm.liveness.newestNotLive === '2026-06-10',
  'models: the game\'s liveness line - how it was judged, the rows recovered and their audit, the newest not live');
const vs = admin.modelsSummary(lotLive).games.find((g) => g.game === 'vikinglotto');
ok(vs.rankedOn === 'live' && vs.best.row === 'Meta Model' && vs.best.value === 1.0 && vs.best.allValue === 1.0 && vs.best.live === 10 && vs.rankedRows === 2,
  'the overview: the best row by the live record, its all-draws value beside it, ranked rows counted on live draws');
const noLive = JSON.parse(JSON.stringify(lotLive));
delete noLive.games.vikinglotto.rankedOn;
noLive.games.vikinglotto.models.forEach((m) => { delete m.live_draws; delete m.live; });
const nm = admin.modelsGame(noLive, 'vikinglotto');
ok(nm.rankedOn === 'all' && nm.rows.every((r) => r.live === undefined && r.recovered === undefined && r.allValue === null) && vrow('Bayes Model').value !== nm.rows.find((r) => r.row === 'Bayes Model').value,
  'a lottery report without a live record (before 27 Oct, or not judged): every stored draw, no split');
// a live record that reads 'unchecked' (no git, no earlier check: every unchecked draw counted not live) is no evidence
// of back-built or late tickets: no split, in the models nor in Q0
const uncheckedLive = JSON.parse(JSON.stringify(lotLive));
delete uncheckedLive.games.vikinglotto.rankedOn;
uncheckedLive.games.vikinglotto.liveness.checked = 'unchecked';
uncheckedLive.games.vikinglotto.since = { date: '2026-09-27', label: 'September 2026 design freeze', metric: 'avg_hits', minDrawsForRanking: 10, bestModel: 'Bayes Model',
  models: [{ name: 'Bayes Model', draws: 12, avg_hits: 1.1, best_hits: 3 }] };
// the report tests nothing on an unchecked record (Helpers.py: a chance block with its reason, no row block)
uncheckedLive.games.vikinglotto.chance = { method: 'exact', alpha: 0.05, verdictAlpha: 0.01, error: 'liveness not checked: git failed', family: 0 };
uncheckedLive.games.vikinglotto.models.forEach((m) => { delete m.chance; });
const um = admin.modelsGame(uncheckedLive, 'vikinglotto');
const uq = admin.q0Of('vikinglotto', { synthetic: { best_row_mean: 0.86, best_row_sd_across_seeds: 0.07, generated_at: '2026-10-25T10:00:00', rows_compared: 8, seeds: [1, 2, 3], days: 120 } },
  uncheckedLive.games.vikinglotto);
ok(um.rankedOn === 'all' && um.rows.every((r) => r.live === undefined && r.recovered === undefined && r.chance === null) && um.since.live === null && um.liveness.checked === 'unchecked'
  && um.chance.test === null && um.chance.error === 'liveness not checked: git failed' && uq.test === null && uq.error === 'liveness not checked: git failed' && uq.rows.length === 0,
  'an unchecked live record: no live split ("back-built or late" would be a claim without evidence) and no row test, the line says why');

// one broken record costs its own cell, never the page
const broken = admin.readAll(admin.resolveDirs({ dataDir }));
broken.crypto = { ...broken.crypto, rows: { market: 'crypto', rows: [null] } };
const bc = admin.controlsOverview(broken, report).groups[1].games.find((g) => g.game === 'crypto');
ok(bc.errors.join() === 'rows' && bc.rows === null && bc.q0.band !== null, 'a broken rows record: the overview still builds, the part is named');
// a record caught half written (the writers do not replace files atomically) reads "unreadable", not "no record
// yet"; a band left with one control says so
const cutDir = path.join(tmp, 'cut');
fs.cpSync(path.join(dataDir, 'controls'), cutDir, { recursive: true });
['results/lotto-synthetic.json', 'discrimination/lotto-w10.json', 'features/lotto.json', 'markets/crypto-rows.json'].forEach((f) => {
  fs.writeFileSync(path.join(cutDir, f), fs.readFileSync(path.join(cutDir, f), 'utf-8').slice(0, 40));
});
const cutDirs = admin.resolveDirs({ dataDir, controlsDir: cutDir });
const cut = admin.controlsOverview(admin.readAll(cutDirs), report);
const cutGames = Object.fromEntries(cut.groups.flatMap((g) => g.games).map((g) => [g.game, g]));
ok(cutGames.lotto.errors.join() === 'q2,fc' && cutGames.crypto.errors.join() === 'rows' && cut.tiles.q2.unreadable.join() === 'lotto' && cut.tiles.fc.unreadable.join() === 'lotto'
  && cut.tiles.rows.unreadable.join() === 'crypto' && cut.tiles.q2.missing.includes('euromillions') && !cut.tiles.q2.missing.includes('lotto'),
  `a half-written record is named unreadable, apart from the games with no record yet: ${JSON.stringify(cutGames.lotto.errors)}`);
ok(JSON.stringify(cutGames.lotto.q0.band.missing) === '[{"mode":"synthetic","unreadable":true}]' && cutGames.lotto.q0.band.from === 'shuffled'
  && JSON.stringify(cg.keno.q0.band.missing) === '[{"mode":"shuffled","unreadable":false}]' && cg.lotto.q0.band.missing.length === 0
  && cut.tiles.q0.band.oneControl.map((x) => x.game).join() === 'lotto,keno,crypto' && cutGames.lotto.q0.test.family === 6 && !cutGames.lotto.errors.includes('q0'),
  'a band from one control (context) names the other and why it is not there; the tile names the games; the row test is untouched by it');
const cutDrawer = admin.controlsDrawer('lotto', admin.readControls(cutDirs, 'lotto'), report);
ok(cutDrawer.errors.join() === 'q2,fc' && cutDrawer.q0.band.missing[0].unreadable === true, 'the drawer: the same parts unreadable, the band from one control');
// no band record read at all: only the context goes (bandUnreadable), never Q0 itself - it is the report's row test
const noBandDir = path.join(tmp, 'noband');
fs.cpSync(cutDir, noBandDir, { recursive: true });
fs.writeFileSync(path.join(noBandDir, 'results/lotto-shuffled.json'), '{"report": {"best_row_mean": ');
const noBand = admin.controlsOverview(admin.readAll(admin.resolveDirs({ dataDir, controlsDir: noBandDir })), report).groups[0].games.find((g) => g.game === 'lotto');
ok(noBand.q0.band === null && noBand.q0.bandUnreadable === true && !noBand.errors.includes('q0') && noBand.q0.test.under === 3,
  'both band records unreadable: the band (context) is missing and said so; Q0 is no error');
ok(admin.modelsGame(report, 'lotto', 'all', admin.readControls(cutDirs, 'lotto')).band === undefined, 'the Models page has no band any more');
const brokenQ2 = { ...broken.lotto, q2: { ...broken.lotto.q2, verdict: { ...broken.lotto.q2.verdict, per_seed_real: 5 } } };
ok(admin.controlsDrawer('lotto', brokenQ2, report).q2.perSeed.real.length === 0, 'a per-seed field that is not a list reads as none');
// a version-2 Q2 record (the 1 Nov 2026 run on, RandomnessDiscrimination.compute_verdict): its own status, the threshold
// with its standard error, k of both bounds, the seeds each comparison scored; a failed run reads failed - in the tile
// too - and never within
const q2v2 = (over) => ({ ...broken.lotto.q2, repetitions: 20, seeds: Array.from({ length: 20 }, (_, i) => 2026440001 + i), generated_at: '2026-11-01T10:17:37',
  verdict: { version: 2, status: 'within', metric: 'best AUC of the classifier suite, per repetition', real_max_of_suite_mean: 0.5671, real_max_of_suite_sd: 0.0502,
    null_max_of_suite_mean: 0.5762, null_max_of_suite_sd: 0.0441, shuffled_max_of_suite_mean: 0.5881, shuffled_max_of_suite_sd: 0.0589,
    seeds_scored: { real: 20, null: 20, shuffled: 20 }, band_coverage: 0.97725, band_k: 2.193, shuffled_k: 2.193, null_threshold: 0.6729, null_threshold_se: 0.0186,
    shuffled_threshold: 0.7173, per_seed_real: [0.58, 0.55], per_seed_null: [0.57, 0.6], per_seed_shuffled: [0.59, 0.6],
    above_null_band: false, survives_marginals_control: false, too_few_draws: false, few_windows: FEW, windows_test: 496, ...over } });
const d2 = admin.controlsDrawer('lotto', { ...broken.lotto, q2: q2v2({}) }, report).q2;
ok(d2.status === 'within' && d2.rule === 2 && d2.threshold === 0.673 && d2.thresholdExact === 0.6729 && d2.thresholdSe === 0.019 && d2.bandK === 2.19 && d2.shuffledK === 2.19
  && d2.shuffledThreshold === 0.717 && JSON.stringify(d2.seedsScored) === '{"real":20,"null":20,"shuffled":20}' && d2.seeds === 20 && d2.minWindows === FEW && d2.label === 'within the null band',
  `the drawer: a version-2 record's threshold, its error, k and the shuffled bound: ${JSON.stringify(d2)}`);
// a version-4 record (2026-12-23 on the page): what a "within" rules out - the smallest planted bias the experiment saw -
// and the held-out windows that share no draw; null on an older record and on a game that was not measured
const d4 = admin.controlsDrawer('lotto', { ...broken.lotto, q2: q2v2({ version: 4, independent_windows_test: 49.6, smallest_detected: { measured: '2026-12-22', share: 0.8, suite: 'full',
  frequency: { smallest: 1.75, unit: '5 numbers this many times as likely per pick' }, serial: { smallest: null, unit: 'this share of the draws keep 2 numbers of the draw before' } } }) }, report).q2;
ok(d4.status === 'within' && d4.rule === 4 && d4.independentWindows === 49.6 && d4.sees.share === 0.8 && d4.sees.frequency.smallest === 1.75 && d4.sees.serial.smallest === null
  && /keep 2 numbers/.test(d4.sees.serial.unit) && d2.sees === null && d2.independentWindows === null, `the drawer: what "within" rules out: ${JSON.stringify(d4.sees)}`);
{
  const drawer = fs.readFileSync(path.join(__dirname, '..', 'web', 'src', 'pages', 'admin', 'ControlsDrawer.tsx'), 'utf-8');
  ok(/rules out: a bias this test saw in/.test(drawer) && /q\.independentWindows/.test(drawer), 'the drawer writes it beside the verdict');
}
ok(admin.controlsDrawer('lotto', brokenQ2, report).q2.seedsScored === null && admin.controlsDrawer('lotto', brokenQ2, report).q2.bandK === null, 'a version-1 record has none of them');
const failedQ2 = { ...broken, lotto: { ...broken.lotto, q2: q2v2({ status: 'failed', real_max_of_suite_mean: null, real_max_of_suite_sd: null, null_threshold: null, null_threshold_se: null,
  band_k: null, shuffled_threshold: null, seeds_scored: { real: 20, null: 1, shuffled: 20 } }) } };
const failedView = admin.controlsOverview(failedQ2, report);
const fl = failedView.groups[0].games.find((g) => g.game === 'lotto').q2;
ok(fl.status === 'failed' && fl.real === null && fl.threshold === null && failedView.tiles.q2.failedGames.join() === 'lotto' && failedView.tiles.q2.above === 0
  && admin.weekReading(failedQ2, report).games.lotto.q2.status === 'failed', 'a failed Q2 run reads failed on the card, in the tile and in the reading');
const brokenSince = JSON.parse(JSON.stringify(report));
brokenSince.games.lotto.since.models = { a: 1 };
ok(admin.modelsSummary(brokenSince).games.length === 3 && admin.modelsGame(brokenSince, 'lotto').rows.length === 7, 'a since record whose models are not a list');

// a report caught half written keeps the last good one
const good = rankings.loadReport(db);
fs.writeFileSync(path.join(db, 'modelPerformance.json'), '{"games": {"lotto"');
fs.utimesSync(path.join(db, 'modelPerformance.json'), new Date(), new Date(Date.now() + 20000));
ok(rankings.loadReport(db) === good && rankings.rankingFor(db, 'lotto').names.length === 7, 'a half-written report: the last good ranking stays');
write('database/modelPerformance.json', report);
fs.utimesSync(path.join(db, 'modelPerformance.json'), new Date(), new Date(Date.now() + 30000));

// --- phase P2: week over week, the runs, the tuning gates -----------------------------------------------------
const readings = require('../readings');
const gates = require('../gates');
const { execFileSync } = require('child_process');
const brussels = require('../brussels');

// Brussels days and the instants they start at, whatever this process's zone
ok(brussels.dayOf(Date.parse('2026-10-18T22:30:00Z')) === '2026-10-19' && brussels.lastWeekday(Date.parse('2026-10-18T22:30:00Z'), 0) === '2026-10-18'
  && brussels.instant('2026-10-26') === Date.parse('2026-10-25T23:00:00Z') && brussels.instant('2026-10-25', 9) === Date.parse('2026-10-25T08:00:00Z')
  && brussels.isDay('2026-10-18') && !brussels.isDay('2026-02-30'), 'Brussels days: Monday 00:30 is Monday, the clocks go back on 25 Oct');
ok(admin.sundayOf('2026-10-18T22:45:39Z') === '2026-10-18' && admin.sundayOf('2026-10-20T06:00:00Z') === '2026-10-18' && admin.sundayOf('nonsense') === null,
  'a control record belongs to the Sunday on or before it: a Monday or Tuesday catch-up is still that weekend\'s');

// stored readings: 4 and 11 Oct, built by the same builder from these records moved to their own week (every record
// time a week or two earlier) and changed by hand; a broken file and a file that is not a Sunday's next to them
const readingsDir = path.join(dataDir, 'readings');
const moveBack = (x, days) => {
  if (!x || typeof x !== 'object') return;
  Object.keys(x).forEach((k) => {
    if (k === 'at' && typeof x[k] === 'string') x[k] = new Date(Date.parse(x[k]) - days * 86400000).toISOString().replace(/\.\d{3}Z$/, 'Z');
    else moveBack(x[k], days);
  });
};
const storedWeek = (sunday, change) => {
  const r = admin.weekReading(admin.readAll(admin.resolveDirs({ dataDir })), report, { sunday, now: new Date(`${sunday}T23:00:00Z`) });
  moveBack(r.games, (Date.parse('2026-10-18') - Date.parse(sunday)) / 86400000);
  change(r.games);
  return readings.writeReading(r, { outDir: readingsDir });
};
// 11 Oct: lotto's A not followed yet (B confirmed already); 4 Oct: a reading written under the band rule (no q0.rule), as
// the stored readings of 18 and 25 Oct 2026 are - Q0's weeks start again at the first reading of the row tests
storedWeek('2026-10-11', (g) => { g.lotto.q0.rows = g.lotto.q0.rows.filter((r) => r.row !== 'A Model'); g.lotto.q2.status = 'within'; g.crypto.rows = null; });
storedWeek('2026-10-04', (g) => { Object.values(g).forEach((x) => { if (x.q0) { delete x.q0.rule; x.q0.above = []; } }); });
fs.writeFileSync(path.join(readingsDir, '2026-10-25.json'), '{"version": 1, "sunday": "2026-10-');
fs.writeFileSync(path.join(readingsDir, '2026-10-20.json'), JSON.stringify({ version: 1, sunday: '2026-10-20', games: {} }));
const stored = admin.loadReadings(readingsDir);
ok(stored.sundays.join() === '2026-10-04,2026-10-11' && stored.unreadable.join() === '2026-10-20.json,2026-10-25.json', 'the stored readings, and the files that are not one');

const ch = request(app, '/api/admin/controls', ADMIN).body;
const hg = Object.fromEntries(ch.groups.flatMap((g) => g.games).map((g) => [g.game, g]));
ok(JSON.stringify(hg.lotto.history.q0) === '{"state":"confirmed: B · followed: A","sunday":"2026-10-18","weeks":1,"changed":true,"last":"confirmed: B · followed: none","live":true}',
  `Q0: the rows confirmed and followed - A followed since last week is the change; no reading of 18 Oct yet, so the report on disk: ${JSON.stringify(hg.lotto.history.q0)}`);
ok(hg.lotto.q0.rows.every((r) => r.weeks === undefined), 'no row carries a "kth week" any more: one record re-read week after week is no streak');
ok(JSON.stringify(hg.lotto.history.q2) === '{"state":"above","sunday":"2026-10-18","weeks":1,"changed":true,"last":"within"}',
  'a change from last week carries what it read then - the only thing the page colours');
ok(hg.lotto.history.fc.state === 'lr fit · qk ignored' && hg.lotto.history.fc.weeks === 3 && hg.lotto.history.fc.changed === false && hg.lotto.history.fc.last === undefined,
  'a state that holds every week: its count of weeks, no change, nothing to colour');
ok(hg.crypto.history.rows.state === 'beat GARCH: none · GARCH vs uniform: better' && hg.crypto.history.rows.changed === true && hg.crypto.history.rows.last === null
  && hg.keno.history.q0.weeks === 2 && hg.keno.history.q0.state === 'confirmed: none · followed: K2' && hg.euromillions.history.q0 === null && hg.lotto.history.rows === undefined,
  'a record where last week had none is a change (last: null); Q0 counts back to the reading under the band rule and no further; a game without a ranking has no history; a lottery game no rows');
ok(admin.stateOf('q0', stored.bySunday.get('2026-10-04').games.keno) === 'band rule' && admin.stateOf('q0', { q0: { rule: 'row test', test: null, rows: [] } }) === 'no row test',
  'a stored reading without a Q0 rule reads "band rule" (the streak restarts on Sun 1 Nov 2026); a reading without a test says so');
const fromBand = admin.streakOf({ bySunday: new Map([['2026-10-11', JSON.parse(JSON.stringify(stored.bySunday.get('2026-10-04')))]]) }, 'keno', 'q0',
  admin.weekReading(admin.readAll(admin.resolveDirs({ dataDir })), report).games.keno);
ok(fromBand.weeks === 1 && fromBand.changed === null && fromBand.noRunBefore === true,
  `a band-rule reading dated by its band records of another week is no reading of Q0 that week: ${JSON.stringify(fromBand)}`);
ok(ch.readings.stored === 2 && ch.readings.unreadable.length === 2 && ch.readings.newestRecords === '2026-10-18', 'the page says how many weeks it reads, and which files it could not');
ok(JSON.stringify(admin.streakOf({ bySunday: new Map([['2026-10-04', stored.bySunday.get('2026-10-04')]]) }, 'lotto', 'q2', admin.weekReading(admin.readAll(admin.resolveDirs({ dataDir })), report).games.lotto))
  === '{"state":"above","sunday":"2026-10-18","weeks":1,"changed":null}', 'a missing week ends the run and leaves nothing to compare: weeks 1, changed null');
const none = admin.withHistory(admin.controlsOverview(admin.readAll(admin.resolveDirs({ dataDir })), report), admin.weekReading(admin.readAll(admin.resolveDirs({ dataDir })), report),
  admin.loadReadings(path.join(tmp, 'no-readings')));
ok(none.readings.stored === 0 && none.groups[0].games[0].history.q0.weeks === 1 && none.groups[0].games[0].history.q0.changed === null, 'with no reading at all: the first week on record');
// the controls are overwritten while they run: a part whose record is from an earlier week than the newest says so
const midRun = admin.weekReading(admin.readAll(admin.resolveDirs({ dataDir })), report);
midRun.games.lotto.q2 = { ...midRun.games.lotto.q2, at: '2026-10-25T08:48:16Z' };
const mh = admin.historyOf(midRun, stored);
ok(mh.newest === '2026-10-25' && mh.games.lotto.q2.sunday === '2026-10-25' && mh.games.lotto.q0.behind === true && mh.games.lotto.q2.behind === undefined,
  'mid-run on a Sunday: the cells still from last week are marked behind');
// Q0's time is the report that ran the row tests (27 Oct 2026); a reading under the band rule is still dated by its older
// band record - NullControls rewrote a game's synthetic record hours before its shuffled one, so half rewritten, it was last week's
ok(midRun.games.lotto.q0.at === '2026-10-21T08:48:01Z' && midRun.games.lotto.q0.rule === 'row test', 'a reading\'s Q0 time is the report\'s');
const halfQ0 = JSON.parse(JSON.stringify(midRun));
delete halfQ0.games.lotto.q0.rule;
halfQ0.games.lotto.q0.modes.synthetic.at = '2026-10-25T10:11:55Z';
const hh = admin.historyOf(halfQ0, stored);
ok(hh.games.lotto.q0.sunday === '2026-10-18' && hh.games.lotto.q0.behind === true && hh.games.lotto.q0.state === 'band rule',
  `a band-rule reading half rewritten is behind, not this week's: ${JSON.stringify(hh.games.lotto.q0)}`);

// a stored week whose reading holds an older record of a control (it failed or skipped the game that Sunday, so last
// week's record was still on disk) is no reading of that control: it ends the run, it is not one more week
const staleStored = { ...stored, bySunday: new Map([...stored.bySunday].map(([day, r]) => [day, JSON.parse(JSON.stringify(r))])) };
const r11 = staleStored.bySunday.get('2026-10-11');
r11.games.lotto.q2 = { ...staleStored.bySunday.get('2026-10-04').games.lotto.q2 };
r11.games.lotto.fc = { ...staleStored.bySunday.get('2026-10-04').games.lotto.fc };
r11.games.lotto.q0 = JSON.parse(JSON.stringify(staleStored.bySunday.get('2026-10-04').games.lotto.q0));
const cur18 = admin.weekReading(admin.readAll(admin.resolveDirs({ dataDir })), report);
const sf = admin.streakOf(staleStored, 'lotto', 'fc', cur18.games.lotto);
ok(JSON.stringify(sf) === '{"state":"lr fit · qk ignored","sunday":"2026-10-18","weeks":1,"changed":null,"noRunBefore":true}',
  `a stale copy is not counted twice: weeks 1, nothing to compare, said: ${JSON.stringify(sf)}`);
ok(admin.streakOf(staleStored, 'lotto', 'q2', cur18.games.lotto).changed === null && admin.streakOf(staleStored, 'lotto', 'q0', cur18.games.lotto).weeks === 1,
  'the same for Q2 and Q0');
const staleView = admin.withHistory(admin.controlsOverview(admin.readAll(admin.resolveDirs({ dataDir })), report), cur18, staleStored);
ok(staleView.groups[0].games[0].history.q0.weeks === 1 && staleView.groups[0].games[0].history.q0.noRunBefore === true, 'a stale Q0 copy gets no extra week');

// Q2's rule (27 Oct 2026): a reading stores the verdict version its status was read under (q2.rule; none = 1). The week
// after a change of rule is another measurement - 3 seeds against 20 - so the run of weeks stops there, and the change
// is said (ruleChanged, with the rule and the seeds of the week before) whether the status changed with it or not
ok(stored.bySunday.get('2026-10-11').games.lotto.q2.rule === 1 && stored.bySunday.get('2026-10-11').games.lotto.q2.thresholdSe === null
  && cur18.games.lotto.q2.rule === 1 && cur18.games.lotto.q2.shuffledThreshold === null, 'a reading of a version-1 record holds rule 1 and none of the version-2 numbers');
const v2Now = (status) => ({ ...cur18.games.lotto, q2: { ...cur18.games.lotto.q2, status, rule: 2, seeds: 20, thresholdSe: 0.019 } });
const ruled = admin.streakOf(stored, 'lotto', 'q2', v2Now('above'));
ok(JSON.stringify(ruled) === '{"state":"above","sunday":"2026-10-18","weeks":1,"changed":true,"last":"within","ruleChanged":true,"lastRule":1,"lastSeeds":3}',
  `the first week under rule 2: what changed, and that the week before was read under rule 1 on 3 seeds: ${JSON.stringify(ruled)}`);
const steady = admin.streakOf(stored, 'lotto', 'q2', v2Now('within'));
ok(steady.weeks === 1 && steady.changed === false && steady.ruleChanged === true
  && admin.streakOf(stored, 'lotto', 'q2', { ...cur18.games.lotto, q2: { ...cur18.games.lotto.q2, status: 'within' } }).weeks === 2,
  'the same status under a new rule starts a new run (weeks 1, unchanged); under the same rule it counts on (2nd week)');
const unruled = { ...stored, bySunday: new Map([...stored.bySunday].map(([day, r]) => { const x = JSON.parse(JSON.stringify(r)); delete x.games.lotto.q2.rule; return [day, x]; })) };
ok(admin.streakOf(unruled, 'lotto', 'q2', cur18.games.lotto).ruleChanged === undefined && admin.streakOf(unruled, 'lotto', 'q2', v2Now('above')).ruleChanged === true,
  'a reading written before 27 Oct 2026 has no rule: it was read under rule 1');
ok(admin.streakOf(stored, 'lotto', 'fc', cur18.games.lotto).ruleChanged === undefined, 'only Q2 has a rule');
// the lottery games' quantum models at another width (2026-12-29): the verdict's rule is version 4's, under version 6, so
// that the week before is no week of the same series
{
  const at = (rule) => ({ ...cur18.games.lotto, q2: { ...cur18.games.lotto.q2, status: 'within', rule, seeds: 20 } });
  const four = { ...stored, bySunday: new Map([...stored.bySunday].map(([day, r]) => { const x = JSON.parse(JSON.stringify(r)); x.games.lotto.q2.rule = 4; return [day, x]; })) };
  const six = admin.streakOf(four, 'lotto', 'q2', at(6));
  ok(six.weeks === 1 && six.changed === false && six.ruleChanged === true && six.lastRule === 4 && admin.streakOf(four, 'lotto', 'q2', at(4)).weeks === 2,
    `a lottery week of pipeline 3 starts a new run of weeks: ${JSON.stringify(six)}`);
}
// verdict rule 7 (pipeline 4, every game, 2026-12-30): both bounds from histories read as the real one is. Hand-made
// records in the contract's shape (test/q2rule7.js: 20 seeds, 12 histories), a lottery game on the AUC scale and a
// market on the logit scale, through every view that shows Q2
{
  const rule7 = require('./q2rule7');
  const in7 = { ...broken, lotto: { ...broken.lotto, q2: rule7.lottery() }, crypto: { ...broken.crypto, q2: rule7.market() } };
  // the Controls page: the status and the bounds as written, the fair histories behind the threshold beside the seeds
  const over7 = admin.controlsOverview(in7, report);
  const [l7, c7] = [over7.groups[0].games.find((g) => g.game === 'lotto').q2, over7.groups[1].games.find((g) => g.game === 'crypto').q2];
  ok(JSON.stringify(l7) === '{"status":"within","rule":7,"real":0.569,"threshold":0.628,"thresholdSe":0.009,"shuffled":0.579,"shuffledThreshold":0.637,"bandK":2.35,"seeds":20,'
    + '"windowsTest":496,"fewWindows":false,"minWindows":250,"window":10,"drawsCap":1000,"drawsUsed":1000,"quantum":true,"at":"2027-01-03T08:19:18Z","histories":12}',
    `rule 7 on the Controls card, a lottery game: ${JSON.stringify(l7)}`);
  ok(c7.status === 'above' && c7.rule === 7 && c7.real === 0.973 && c7.threshold === 0.841 && c7.shuffledThreshold === 0.911 && c7.histories === 12 && c7.seeds === 20 && c7.direct.clusters === true
    && over7.tiles.q2.aboveGames.join() === 'crypto' && over7.tiles.q2.failedGames.length === 0, `rule 7 on the Controls card, a market: ${JSON.stringify(c7)}`);
  // the drawer: the real figures over seeds, the null and shuffled ones over histories - the history means where an older
  // record has its per-seed values, the histories counted and the real history's rank among them
  const d7 = admin.controlsDrawer('lotto', in7.lotto, report).q2;
  ok(d7.status === 'within' && d7.rule === 7 && d7.scale === 'auc' && d7.realMean === 0.5686 && d7.realSd === 0.0426 && d7.nullMean === 0.593 && d7.nullSd === 0.0147 && d7.thresholdExact === 0.6276
    && d7.shuffledK === 2.35 && d7.label === 'within the null band' && d7.independentWindows === 49.6 && d7.sees.frequency.smallest === 1.75,
    `rule 7 in the drawer: the means, spreads and bounds: ${JSON.stringify([d7.realMean, d7.nullMean, d7.thresholdExact])}`);
  ok(d7.perSeed.real.length === 20 && d7.perSeed.null.length === 0 && d7.perSeed.shuffled.length === 0 && d7.perHistory.null.length === 12 && d7.perHistory.shuffled.length === 12
    && d7.perHistory.null[4] === 0.6132 && JSON.stringify(d7.historiesScored) === '{"null":12,"shuffled":12}' && JSON.stringify(d7.historiesAbove) === '{"null":11,"shuffled":9}'
    && JSON.stringify(d7.seedsScored) === '{"real":20,"null":20,"shuffled":20}',
    `rule 7 in the drawer: per seed for the real draws only, per history for both controls, and the rank: ${JSON.stringify([d7.historiesScored, d7.historiesAbove])}`);
  const m7 = admin.controlsDrawer('crypto', in7.crypto, report).q2;
  ok(m7.status === 'above' && m7.rule === 7 && m7.scale === 'logit' && m7.aboveBand && m7.survivesShuffled && m7.historiesAbove.null === 0 && m7.historiesAbove.shuffled === 0
    && m7.perHistory.shuffled[11] === 0.8902 && m7.sees === null && m7.label === 'ABOVE both controls', 'rule 7 in the drawer, a market: the logit scale, no fair history reads as high');
  // a failed run: fewer than 2 fair histories scored - failed everywhere, with its own words, and nothing crashes on the nulls
  const f7 = { ...in7, lotto: { ...broken.lotto, q2: rule7.failed() } };
  const fd7 = admin.controlsDrawer('lotto', f7.lotto, report).q2;
  ok(fd7.status === 'failed' && fd7.label === 'failed: fewer than 2 real seeds, fair histories or reorderings scored' && fd7.threshold === null && fd7.historiesScored.null === 1
    && fd7.historiesAbove.null === null && fd7.seedsScored.null === 3 && fd7.perHistory.null.length === 1 && admin.controlsOverview(f7, report).tiles.q2.failedGames.join() === 'lotto'
    && admin.weekReading(f7, report).games.lotto.q2.status === 'failed', `a failed rule-7 run reads failed in the drawer, the tile and the reading: ${fd7.label}`);
  // review, 2026-12-30: each control keeps its own count of histories (here 1 fair history and 12 reorderings), and the
  // card's count is the fair histories' - the ones the threshold is made from
  ok(JSON.stringify(fd7.historiesScored) === '{"null":1,"shuffled":12}' && fd7.histories === 1, `the drawer counts the fair histories and the reorderings apart: ${JSON.stringify(fd7.historiesScored)}`);
  // the week's reading keeps the histories with the seeds; the Randomness watch rings on an above as before
  const r7 = admin.weekReading(in7, report).games;
  ok(r7.lotto.q2.rule === 7 && r7.lotto.q2.histories === 12 && r7.lotto.q2.seeds === 20 && r7.lotto.q2.threshold === 0.628 && r7.crypto.q2.histories === 12 && r7.crypto.q2.direct.clusters === true
    && admin.stateOf('q2', r7.lotto) === 'within' && admin.stateOf('q2', r7.crypto) === 'above', `rule 7 in the reading: ${JSON.stringify(r7.lotto.q2)}`);
  const w7 = admin.randomnessSummary(report, { lotto: in7.lotto.q2, crypto: in7.crypto.q2 }).games;
  const [wl, wc] = [w7.find((g) => g.game === 'lotto'), w7.find((g) => g.game === 'crypto')];
  ok(wl.q2.status === 'within' && !wl.reasons.includes('q2') && wl.canRing.includes('q2') && wl.q2.histories === 12 && wl.q2.nullSd === 0.015 && wl.q2.realSd === 0.043
    && wc.reasons.includes('q2') && wc.q2.histories === 12 && wc.q2.label === 'ABOVE both controls', 'rule 7 on the Randomness watch: within is quiet, above rings, the histories come with it');
  // This week's matrix: the cell gets the rule and the histories from rule 7 on, and neither before
  const matrix = (inputs) => admin.weekView({ controlsView: admin.withHistory(admin.controlsOverview(inputs, report), admin.weekReading(inputs, report), stored), tuning: null }).matrix.games;
  const [mq7, mq1] = [matrix(in7).find((g) => g.game === 'lotto').q2, matrix(broken).find((g) => g.game === 'lotto').q2];
  ok(mq7.status === 'within' && mq7.rule === 7 && mq7.histories === 12 && mq7.seeds === 20 && mq7.threshold === 0.628 && mq1.status === 'above' && !('rule' in mq1) && !('histories' in mq1),
    `rule 7 in the week's matrix: ${JSON.stringify({ ...mq7, history: undefined })}`);
  // an older record's view holds none of the new keys: it reads as it did
  ok(!('histories' in d2) && !('historiesScored' in d2) && !('perHistory' in d2) && !('historiesAbove' in d2) && !('histories' in d4) && !('histories' in cur18.games.lotto.q2)
    && !('histories' in cg.lotto.q2) && !('histories' in rl.q2) && d4.perSeed.null.length === 2, 'a record of an older rule has no histories in any view');
  // the series break: a week under rule 7 is no week of the run before it, from the lottery games' rule 6 and from the
  // markets' rule 5 alike; the change is said with both rules, and a second week under rule 7 counts on
  const at = (game, rule, status = 'within') => ({ ...cur18.games[game], q2: { ...cur18.games.lotto.q2, status, rule, seeds: 20, ...(rule >= 7 ? { histories: 12 } : {}) } });
  const under = (game, rule) => ({ ...stored, bySunday: new Map([...stored.bySunday].map(([day, r]) => {
    const x = JSON.parse(JSON.stringify(r)); x.games[game].q2 = { ...x.games.lotto.q2, status: 'within', rule, seeds: 20, ...(rule >= 7 ? { histories: 12 } : {}) }; return [day, x];
  })) });
  const from6 = admin.streakOf(under('lotto', 6), 'lotto', 'q2', at('lotto', 7));
  ok(JSON.stringify(from6) === '{"state":"within","sunday":"2026-10-18","weeks":1,"changed":false,"ruleChanged":true,"lastRule":6,"lastSeeds":20,"rule":7}',
    `a lottery week under rule 7 after one under rule 6 starts a new run of weeks and names both rules: ${JSON.stringify(from6)}`);
  const from5 = admin.streakOf(under('crypto', 5), 'crypto', 'q2', at('crypto', 7, 'above'));
  ok(from5.weeks === 1 && from5.changed === true && from5.last === 'within' && from5.ruleChanged === true && from5.lastRule === 5 && from5.rule === 7,
    `a market week under rule 7 after one under rule 5: ${JSON.stringify(from5)}`);
  const on7 = admin.streakOf(under('lotto', 7), 'lotto', 'q2', at('lotto', 7));
  ok(on7.weeks === 3 && on7.changed === false && on7.ruleChanged === undefined && on7.rule === undefined, `further weeks under rule 7 count on (both stored weeks here), with nothing said of the rule: ${JSON.stringify(on7)}`);
  ok(admin.streakOf(under('lotto', 4), 'lotto', 'q2', at('lotto', 6)).rule === undefined, 'a change between older rules reads as it did: the week before\'s rule only');
  // the rule's text, and what the pages say with it
  // 2026-12-31: rule 8's sentence follows it
  ok(c.meta.q2.rule.includes('Rule 7, every game from 30 Dec 2026 on: both bounds from histories read as the real one is (M fair histories and M reorderings, each over the same seeds), '
    + 'where a mean over seeds was held against the bound for a single run; failed there on fewer than 2 real seeds, fair histories or reorderings scored. Rule 8')
    && c.meta.q2.rule.includes('Rule 6, the lottery games from 29 Dec 2026 on: rule 4 with the quantum models at the width the served rows use. Rule 7'), 'Q2 meta: rule 7 after rule 6');
  const web = (rel) => fs.readFileSync(path.join(__dirname, '..', 'web', 'src', rel), 'utf-8');
  ok(/verdict rule \$\{r\.now\} this week/.test(web('components/admin/Streak.tsx')) && /now: opt\(r\.rule\)/.test(web('api.ts')) && /histories: opt\(r\.histories\)/.test(web('api.ts'))
    && /perHistory: has\(x\.perHistory\)/.test(web('api.ts')) && /historiesAbove: has\(x\.historiesAbove\)/.test(web('api.ts')), 'the web reader takes the rule-7 fields, and the chip names the new rule');

  // verdict rule 8 (pipeline 5, every game, 2026-12-31): the null bound is a rank among the fair histories - the real
  // history must read above every one of the 39. Hand-made records (test/q2rule7.js, rule8: 20 seeds, 39 fair histories,
  // 20 reorderings) through the same views: the threshold comes without a k or an error of its own, the fair histories
  // at or above the real one and how many may be come with it, and a record of rule 7 or older gets none of the new keys
  const rule8 = rule7.rule8;
  const in8 = { ...broken, lotto: { ...broken.lotto, q2: rule8.lottery() }, crypto: { ...broken.crypto, q2: rule8.market() } };
  const over8 = admin.controlsOverview(in8, report);
  const [l8, c8] = [over8.groups[0].games.find((g) => g.game === 'lotto').q2, over8.groups[1].games.find((g) => g.game === 'crypto').q2];
  ok(JSON.stringify(l8) === '{"status":"within","rule":8,"real":0.62,"threshold":0.63,"thresholdSe":null,"shuffled":0.583,"shuffledThreshold":0.624,"bandK":null,"seeds":20,'
    + '"windowsTest":496,"fewWindows":false,"minWindows":250,"window":10,"drawsCap":1000,"drawsUsed":1000,"quantum":true,"at":"2027-01-03T08:19:18Z","histories":39,'
    + '"reorderings":20,"fairAbove":2,"rankAllowed":0,"rankOneIn":40}', `rule 8 on the Controls card, a lottery game within with 2 fair histories above: ${JSON.stringify(l8)}`);
  ok(c8.status === 'above' && c8.rule === 8 && c8.real === 0.975 && c8.threshold === 0.839 && c8.thresholdSe === null && c8.bandK === null && c8.shuffledThreshold === 0.901 && c8.histories === 39
    && c8.reorderings === 20 && c8.fairAbove === 0 && c8.rankAllowed === 0 && c8.direct.clusters === true && over8.tiles.q2.aboveGames.join() === 'crypto' && over8.tiles.q2.failedGames.length === 0,
    `rule 8 on the Controls card, a market above: ${JSON.stringify(c8)}`);
  const d8 = admin.controlsDrawer('lotto', in8.lotto, report).q2;
  ok(d8.status === 'within' && d8.rule === 8 && d8.realMean === 0.6204 && d8.realSd === 0.0344 && d8.nullMean === 0.5959 && d8.nullSd === 0.0165 && d8.thresholdExact === 0.6296 && d8.thresholdSe === null
    && d8.bandK === null && d8.shuffledK === 2.19 && d8.rankP === 0.075 && d8.thresholdNormal === 0.6305 && d8.label === 'within the null band' && d8.sees === null && !d8.aboveBand,
    `rule 8 in the drawer: the rank bound, its share and rule 7's bound as context: ${JSON.stringify([d8.thresholdExact, d8.rankP, d8.thresholdNormal])}`);
  ok(d8.perSeed.real.length === 20 && d8.perSeed.null.length === 0 && d8.perHistory.null.length === 39 && d8.perHistory.shuffled.length === 20 && d8.perHistory.null[4] === 0.6296
    && JSON.stringify(d8.historiesScored) === '{"null":39,"shuffled":20}' && JSON.stringify(d8.historiesAbove) === '{"null":2,"shuffled":0}' && d8.fairAbove === 2 && d8.rankAllowed === 0 && d8.rankOneIn === 40,
    `rule 8 in the drawer: the 39 means, the reorderings' own count and the deciding rank: ${JSON.stringify([d8.historiesScored, d8.historiesAbove])}`);
  const m8 = admin.controlsDrawer('crypto', in8.crypto, report).q2;
  ok(m8.status === 'above' && m8.rule === 8 && m8.scale === 'logit' && m8.aboveBand && m8.survivesShuffled && m8.historiesAbove.null === 0 && m8.rankP === 0.025 && m8.thresholdNormal === 0.8454
    && m8.label === 'ABOVE both controls', 'rule 8 in the drawer, a market above: no fair history reads as high');
  // no view of a rule-8 record carries a figure that would print as NaN, and the null bound has no k and no ± anywhere
  ok(![l8, c8, d8, m8].some((v) => /NaN|undefined/.test(JSON.stringify(v)) || v.thresholdSe !== null || v.bandK !== null), 'rule 8: no k and no error on the null bound in any view');
  // a failed run: 38 fair histories scored, one too few for a rank at 1 in 40
  const f8 = { ...in8, lotto: { ...broken.lotto, q2: rule8.failed() } };
  const fd8 = admin.controlsDrawer('lotto', f8.lotto, report).q2;
  ok(fd8.status === 'failed' && fd8.label === 'failed: fewer than 2 real seeds, 39 fair histories or 2 reorderings scored' && fd8.threshold === null && fd8.histories === 38 && fd8.reorderings === 20
    && fd8.rankAllowed === null && fd8.fairAbove === null && fd8.rankP === null && fd8.thresholdNormal === null && fd8.perHistory.null.length === 38
    && admin.controlsOverview(f8, report).tiles.q2.failedGames.join() === 'lotto' && admin.weekReading(f8, report).games.lotto.q2.status === 'failed',
    `a failed rule-8 run (38 fair histories) reads failed in the drawer, the tile and the reading: ${fd8.label}`);
  // the week's reading keeps the deciding number with the counts; the Randomness watch rings on an above as before
  const r8 = admin.weekReading(in8, report).games;
  ok(JSON.stringify(r8.lotto.q2) === '{"status":"within","rule":8,"real":0.62,"shuffled":0.583,"shuffledThreshold":0.624,"threshold":0.63,"thresholdSe":null,"seeds":20,"windowsTest":496,"window":10,'
    + '"drawsUsed":1000,"at":"2027-01-03T08:19:18Z","histories":39,"reorderings":20,"fairAbove":2,"rankAllowed":0,"rankOneIn":40}'
    && r8.crypto.q2.fairAbove === 0 && r8.crypto.q2.direct.clusters === true && admin.stateOf('q2', r8.lotto) === 'within' && admin.stateOf('q2', r8.crypto) === 'above',
    `rule 8 in the reading: ${JSON.stringify(r8.lotto.q2)}`);
  const w8 = admin.randomnessSummary(report, { lotto: in8.lotto.q2, crypto: in8.crypto.q2 }).games;
  const [wl8, wc8] = [w8.find((g) => g.game === 'lotto'), w8.find((g) => g.game === 'crypto')];
  ok(wl8.q2.status === 'within' && !wl8.reasons.includes('q2') && wl8.canRing.includes('q2') && wl8.q2.histories === 39 && wl8.q2.fairAbove === 2 && wl8.q2.rankAllowed === 0 && wl8.q2.nullSd === 0.017
    && wc8.reasons.includes('q2') && wc8.q2.fairAbove === 0 && wc8.q2.label === 'ABOVE both controls', 'rule 8 on the Randomness watch: within is quiet, above rings, the rank comes with it');
  const mq8 = matrix(in8).find((g) => g.game === 'lotto').q2;
  ok(mq8.status === 'within' && mq8.rule === 8 && mq8.histories === 39 && mq8.seeds === 20 && mq8.threshold === 0.63 && !('rankAllowed' in mq8), `rule 8 in the week's matrix: ${JSON.stringify({ ...mq8, history: undefined })}`);
  // a record of rule 7 or older holds none of the rule-8 keys in any view
  const NEW8 = ['reorderings', 'fairAbove', 'rankAllowed', 'rankOneIn', 'rankP', 'thresholdNormal'];
  ok([l7, c7, d7, m7, fd7, r7.lotto.q2, wl.q2, mq7, d2, d4, cur18.games.lotto.q2, cg.lotto.q2, rl.q2].every((v) => NEW8.every((k) => !(k in v))), 'a record of rule 7 or older has no rule-8 key in any view');
  // the series break: the first week under rule 8 is no week of the run before it, after rule 7 as after an older rule
  const at8 = (game, status = 'within') => ({ ...at(game, 8, status), q2: { ...at(game, 8, status).q2, histories: 39, reorderings: 20, fairAbove: status === 'above' ? 0 : 2, rankAllowed: 0, rankOneIn: 40 } });
  const from7 = admin.streakOf(under('lotto', 7), 'lotto', 'q2', at8('lotto'));
  ok(JSON.stringify(from7) === '{"state":"within","sunday":"2026-10-18","weeks":1,"changed":false,"ruleChanged":true,"lastRule":7,"lastSeeds":20,"rule":8}',
    `a week under rule 8 after one under rule 7 starts a new run of weeks and names both rules: ${JSON.stringify(from7)}`);
  const from6to8 = admin.streakOf(under('crypto', 6), 'crypto', 'q2', at8('crypto', 'above'));
  ok(from6to8.weeks === 1 && from6to8.changed === true && from6to8.last === 'within' && from6to8.ruleChanged === true && from6to8.lastRule === 6 && from6to8.rule === 8,
    `a week under rule 8 after one under an older rule: ${JSON.stringify(from6to8)}`);
  const on8 = admin.streakOf(under('lotto', 8), 'lotto', 'q2', at8('lotto'));
  ok(on8.weeks === 3 && on8.changed === false && on8.ruleChanged === undefined && on8.rule === undefined, `further weeks under rule 8 count on, with nothing said of the rule: ${JSON.stringify(on8)}`);
  // the rule's text and what the pages say with it
  ok(c.meta.q2.rule.endsWith('Rule 8, every game from 31 Dec 2026 on: the real history must score above every one of the 39 fair histories read over the same seeds, so 1 fair history in 40 passes by luck, '
    + 'exactly (above all but 1 from 79 fair histories on); the reorderings\' bound as in rule 7 (mean + k sd + 2 standard errors, over 20 reorderings); '
    + 'failed there on fewer than 2 real seeds, 39 fair histories or 2 reorderings scored'), 'Q2 meta: rule 8 after rule 7');
  ok(/8: ' \(rank among fair histories\)'/.test(web('components/admin/Streak.tsx')) && /rankAllowed: opt\(r\.rankAllowed\)/.test(web('api.ts')) && /fairAbove: opt\(r\.fairAbove\)/.test(web('api.ts'))
    && /rankP: opt\(x\.rankP\)/.test(web('api.ts')), 'the web reader takes the rule-8 fields, and the chip names rule 8');

  // The drawer's Q2 section as it is read (2026-12-31): the route's view through api.ts's reader, rendered by
  // ControlsDrawer.tsx itself, and the shared words of bits.tsx and Streak.tsx - compiled with the web app's esbuild, as
  // test/backtestRecord.test.js does. A pattern in the source says a sentence is there, not which record gets it: "at
  // most" on the wrong side, the rule-7 sentence beside the rule-8 one, the 1st for the 2nd highest would all pass it.
  {
    const webDir = path.join(__dirname, '..', 'web');
    const esbuild = require(path.join(webDir, 'node_modules', 'esbuild'));
    const built = esbuild.buildSync({ stdin: { contents: "import { createElement } from 'react'; import { renderToStaticMarkup } from 'react-dom/server'; import { Q2Section } from './src/pages/admin/ControlsDrawer'; "
      + "export { q2FailedText, q2RankRule } from './src/pages/admin/bits'; export { ruleNote } from './src/components/admin/Streak'; "
      + 'export const q2 = (d) => renderToStaticMarkup(createElement(Q2Section, { d }));', resolveDir: webDir, loader: 'ts' },
    bundle: true, write: false, platform: 'node', format: 'cjs', jsx: 'automatic', logLevel: 'silent' });
    const page = { exports: {} };
    new Function('module', 'exports', 'require', built.outputFiles[0].text)(page, page.exports, require);   // eslint-disable-line no-new-func
    const reader = { exports: {} };
    new Function('module', 'exports', esbuild.transformSync(`${web('api.ts')}\nexport { normControlsGame };`, { loader: 'ts', format: 'cjs' }).code)(reader, reader.exports);   // eslint-disable-line no-new-func
    const { q2FailedText, q2RankRule, ruleNote } = page.exports;
    // what the drawer says of one record: the view as the route sends it (JSON), read by the web reader, rendered, without the tags
    const said = (record) => page.exports.q2(reader.exports.normControlsGame(JSON.parse(JSON.stringify(admin.controlsDrawer('lotto', { q2: record }, report))), 'lotto'))
      .replace(/<[^>]+>/g, '').replace(/&#x27;/g, "'").replace(/&amp;/g, '&');
    const within = said(rule8.lottery());
    ok(within.includes('0.620 (the real mean over 20 seeds) vs threshold 0.630 (the highest of 39 fair histories, each read over the same seeds: 1 fair history in 40 passes it by luck)')
      && within.includes('2 of 39 fair histories at or above the real one: within · 0 of 20 reorderings at or above') && within.includes('rules out was not measured for this game.')
      && !/allowed|at most|97\.7%|sd across them: the|threshold 0\.630 ±|no rank|NaN|undefined/.test(within), `the drawer, rule 8 within: the rank bound, exact at 39, and the deciding count: ${within.slice(0, 400)}`);
    ok(within.includes('Shuffled control: bound 0.624 (the mean of 20 reorderings of the real draws, each read over the same seeds, + 2.19 sd across them, plus two standard errors of that bound)')
      && within.includes('0.596 ± 0.017over 39 histories') && within.includes('0.583 ± 0.014over 20 reorderings'), 'the drawer, rule 8: the reorderings\' bound as under rule 7, the lanes with their own counts');
    const one = { histories_scored: { null: 79, shuffled: 20 }, null_threshold: 0.6207, rank_allowed: 1 };
    const passes = said(rule8.lottery({ ...one, status: 'above', real_max_of_suite_mean: 0.6262, null_histories_above: 1, null_rank_p: 0.025, above_null_band: true, survives_marginals_control: true }));
    ok(passes.includes('vs threshold 0.621 (the 2nd highest of 79 fair histories, each read over the same seeds: 1 fair history in 40 passes it by luck)')
      && passes.includes('1 of 79 fair histories at or above the real one: passes (1 allowed) · 0 of 20 reorderings at or above') && !/at most/.test(passes),
    `the drawer, 79 fair histories with one allowed: the 2nd highest, still exact, and passes: ${passes.slice(0, 400)}`);
    ok(said(rule8.lottery({ ...one, null_histories_above: 2, null_rank_p: 0.0375 })).includes('2 of 79 fair histories at or above the real one: within (1 allowed) · 0 of 20 reorderings at or above'),
      'the drawer, 79 fair histories with two at or above: within');
    const fifty = said(rule8.lottery({ status: 'above', histories_scored: { null: 50, shuffled: 20 }, real_max_of_suite_mean: 0.6401, null_histories_above: 0, null_rank_p: 0.0196, above_null_band: true, survives_marginals_control: true }));
    ok(fifty.includes('(the highest of 50 fair histories, each read over the same seeds: at most 1 fair history in 40 passes it by luck)') && fifty.includes('0 of 50 fair histories at or above the real one: passes · '),
      `the drawer, a count that does not fill the level: "at most": ${fifty.slice(0, 300)}`);
    const few = said(rule8.lottery({ status: 'too few draws', too_few_draws: true, windows_test: 120 }));
    const notShuffled = said(rule8.lottery({ status: 'above band, not shuffled', real_max_of_suite_mean: 0.6301, null_histories_above: 0, null_rank_p: 0.025, above_null_band: true, shuffled_threshold: 0.6342 }));
    ok(few.includes('2 of 39 fair histories at or above the real one · 0 of 20 reorderings at or above') && !/at or above the real one: /.test(few)
      && notShuffled.includes('0 of 39 fair histories at or above the real one: passes · 0 of 20 reorderings at or above') && notShuffled.includes('whether their order adds to it, this test cannot tell'),
    'the drawer: no verdict word on the rank line under too few draws, and "passes" for the first tick alone when the reorderings\' bound is not passed');
    const failed8 = said(rule8.failed());
    ok(failed8.includes('vs threshold — (no rank: 38 fair histories scored, it needs 39)')
      && failed8.includes('Shuffled control: no bound (20 reorderings of the real draws scored). Failed: fewer than 2 real seeds, 39 fair histories or 2 reorderings scored '
        + '(20 of 20 real seeds, 38 fair histories, 20 reorderings), so there is no bound - the run\'s log says why.')
      && !/no band|at or above|± —|sd across them|NaN|undefined/.test(failed8), `the drawer, a failed rule-8 run: its own sentence once, no rank line, no ± without a spread: ${failed8.slice(0, 500)}`);
    const noReorderings = said(rule8.failed({ histories_scored: { null: 39, shuffled: 1 }, per_history_null: rule8.lottery().verdict.per_history_null, per_history_shuffled: [0.58] }));
    ok(noReorderings.includes('(no rank: 39 fair histories scored)') && noReorderings.includes('no bound (1 reordering of the real draws scored)')
      && noReorderings.includes('(20 of 20 real seeds, 39 fair histories, 1 reordering)') && !/it needs/.test(noReorderings), 'the drawer, failed on the reorderings: 39 fair histories are enough, and it does not ask for more');
    // 2026-12-31, review - the records as compute_verdict writes them. Rule 8 reads both controls over the seeds the real
    // history scored on, so seeds_scored's null and shuffled are counted among those: a real history that lost a seed
    // (19 of 20) with every control read on all 19 is no thin history, and one fair history read on 17 of the 19 is
    const lostSeed = said(rule8.lottery({ seeds_scored: { real: 19, null: 19, shuffled: 19 } }));
    ok(lostSeed.includes('(the real mean over 19 seeds)') && !/Not every history/.test(lostSeed)
      && lostSeed.includes('rules out was not measured for this game as this record was read: over 19 of its 20 seeds.'),
    `the drawer, rule 8 with a real seed lost: the controls are not called thin, and "within" has no figure at that design: ${lostSeed.slice(0, 700)}`);
    const thin8 = said(rule8.lottery({ seeds_scored: { real: 19, null: 17, shuffled: 19 } }));
    ok(thin8.includes('Not every history was read over all 19 seeds: the fewest that scored in one fair history is 17, in one reordering 19.'),
      `the drawer, rule 8: a fair history read on fewer seeds than the real one is said, against the real one's count: ${thin8.slice(0, 700)}`);
    // the real history scored on no seed: the controls are counted as they scored, so the sentence names the leg that failed
    const noReal = said(rule8.failed({ seeds_scored: { real: 0, null: 20, shuffled: 20 }, histories_scored: { null: 39, shuffled: 20 },
      per_history_null: rule8.lottery().verdict.per_history_null, per_seed_real: [] }));
    ok(noReal.includes('(no rank: 39 fair histories scored)') && noReal.includes('(0 of 20 real seeds, 39 fair histories, 20 reorderings)') && !/it needs/.test(noReal),
      `the drawer, a failed rule-8 run whose real history scored on no seed: ${noReal.slice(0, 500)}`);
    // what a "within" rules out, as the verdict of a lotto record at the table's design carries it (pipeline 5, the seven
    // models, 20 seeds, 39 fair histories: SMALLEST_DETECTED's row of 2026-12-31)
    const sees8 = said(rule8.lottery({ smallest_detected: { measured: '2026-12-31', share: 0.8, suite: 'full', frequency: { smallest: 1.5, unit: '5 numbers this many times as likely per pick' },
      serial: { smallest: 0.2, unit: 'this share of the draws keep 2 numbers of the draw before' } } }));
    ok(sees8.includes('rules out: a bias this test saw in 80% of planted histories - 5 numbers this many times as likely per pick: 1.5; this share of the draws keep 2 numbers of the draw before: 0.2. A weaker one reads within too.')
      && !/was not measured/.test(sees8), `the drawer, rule 8 within at the measured design: both figures with their units: ${sees8.slice(0, 900)}`);
    const [old7, oldFailed7] = [said(rule7.lottery()), said(rule7.failed())];
    ok(old7.includes('vs threshold 0.628 ± 0.009 (the mean of 12 fair histories, each read over the same seeds, + 2.35 sd across them: the 97.7% bound for one more fair history)')
      && old7.includes('11 of 12 fair histories read at least as high as the real draws; 9 of 12 reorderings of the real draws did.') && oldFailed7.includes('fair histories or reorderings scored (')
      && oldFailed7.includes('so there is no band') && ![old7, oldFailed7].some((t) => /passes it by luck|at or above|no rank|no bound/.test(t)), 'the drawer, a record of rule 7: its own words, none of rule 8\'s');
    // the shared words, by rule
    ok(q2FailedText(8) === 'failed: under 2 real seeds, 39 fair histories or 2 reorderings scored' && q2FailedText(7) === 'failed: under 2 real seeds, fair histories or reorderings scored'
      && q2FailedText(6) === 'failed: a comparison scored under 2 seeds' && q2FailedText(null) === 'failed: a comparison scored under 2 seeds', `failed on the card, the tile and the week cell, by rule: ${q2FailedText(8)}`);
    ok(q2RankRule(39, 0) === 'above every one of the 39 fair histories' && q2RankRule(79, 1) === 'above all but 1 of the 79 fair histories' && q2RankRule(39, null) === 'above every one of the 39 fair histories',
      `the rule in the Randomness drawer's words: ${q2RankRule(39, 0)} / ${q2RankRule(79, 1)}`);
    const note = (rule, now) => ruleNote({ ruleChanged: { rule, seeds: 20, now } });
    ok(note(7, 8) === 'verdict rule 8 this week (rank among fair histories), rule 7 the week before' && note(4, 8) === 'verdict rule 8 this week (rank among fair histories), rule 4 the week before'
      && note(6, 7) === 'verdict rule 7 this week (bounds from histories), rule 6 the week before' && ruleNote({ ruleChanged: null }) === '', `the rule-change note: ${note(4, 8)}`);
  }
}

// Q0 once the reading of its own Sunday is stored: the state is that reading's (that Sunday's report), never today's;
// where today's report follows or confirms other rows is said apart (sinceReading)
const r18 = admin.weekReading(admin.readAll(admin.resolveDirs({ dataDir })), report, { sunday: '2026-10-18' });
r18.games.lotto.q0.rows = r18.games.lotto.q0.rows.filter((r) => r.row !== 'A Model');
r18.rankingAt = '2026-10-18T08:47:31Z';
const withOwn = { ...stored, bySunday: new Map([...stored.bySunday, ['2026-10-18', r18]]) };
const own = admin.streakOf(withOwn, 'lotto', 'q0', cur18.games.lotto);
ok(JSON.stringify(own) === '{"state":"confirmed: B · followed: none","sunday":"2026-10-18","weeks":2,"changed":false,"sinceReading":{"now":"confirmed: B · followed: A","added":["A Model"],"dropped":[],"rankingAt":"2026-10-18T08:47:31Z"}}',
  `Q0 reads its own Sunday's reading, the report's newly followed row said apart: ${JSON.stringify(own)}`);
r18.games.lotto.q0.rows = [];
const flipped = admin.streakOf(withOwn, 'lotto', 'q0', cur18.games.lotto);
ok(flipped.state === 'confirmed: none · followed: none' && flipped.changed === true && flipped.last === 'confirmed: B · followed: none'
  && flipped.sinceReading.now === 'confirmed: B · followed: A' && flipped.sinceReading.added.join() === 'B Model,A Model',
  'a later report never rewrites a stored reading: the change is the readings\' own');
const ownView = admin.withHistory(admin.controlsOverview(admin.readAll(admin.resolveDirs({ dataDir })), report), cur18, withOwn);
ok(ownView.groups[0].games[0].history.q0.sinceReading.added.join() === 'B Model,A Model', 'the page carries the same history');

// the band (context) names each control record's time
const lives = admin.q0Of('crypto', { synthetic: { best_row_mean: 1, best_row_sd_across_seeds: 0.1, generated_at: '2026-10-18T10:00:00', rows_compared: 5, seeds: [1, 2, 3], days: 100 } },
  { metric: 'avg_hits', minDrawsForRanking: 10, models: [{ name: 'A Model', avg_hits: 2, draws: 50, live_draws: 20 }] });
ok(lives.band.modes.length === 1 && lives.band.modes[0].at === '2026-10-18T10:00:00Z' && lives.test === null && lives.error === 'not in this report - written before 27 Oct 2026, or its test failed',
  'Q0: the band names each control record\'s time; a report without row tests has no test, and says so');

// the runs: three jobs, the scheduler's history and their logs
const TEST_JOBS = [
  { key: 'predictor', name: 'Daily predictor', log: 'predictor.log', daily: { hour: 9, minute: 0 } },
  { key: 'hyperoptStatistics', name: 'Weekly tuning: statistical models', log: 'hyperoptStatistics.log', plan: 'weeklyTuning' },
  // monthly since 1 Nov 2026 (jobs.js monthly; admin's job list adds the plan's weekday): weekly before it
  { key: 'nullControls', name: 'Monthly controls: null histories (Q0 band, context)', log: 'nullControls.log', plan: 'weeklyControls', monthly: { since: '2026-11-01', weekday: 0 } },
];
const Z = (iso) => Date.parse(iso);
const runOf = (key, startIso, minutes, exit = 0, extra = {}) => ({ at: Z(startIso), finishedAt: Z(startIso) + minutes * 60000, key, name: key, reason: 'test', seconds: minutes * 60, exit, sha: 'abc12345', ...extra });
const history = [
  ...[12, 13, 14, 15, 16].map((d, i) => runOf('predictor', `2026-10-${d}T07:00:00Z`, [100, 110, 120, 130, 140][i])),
  runOf('predictor', '2026-10-17T07:00:00Z', 121), runOf('hyperoptStatistics', '2026-10-17T09:00:00Z', 300),
  runOf('predictor', '2026-10-18T07:00:00Z', 100), runOf('nullControls', '2026-10-18T10:00:00Z', 760, 1),
  runOf('predictor', '2026-10-19T07:00:00Z', 98), runOf('predictor', '2026-10-20T07:00:00Z', 112), runOf('predictor', '2026-10-21T07:00:00Z', 108),
  { at: Z('2026-10-17T12:00:00Z'), key: 'hyperoptStatistics', name: 'x', reason: 'r', dry: true },
  { at: Z('2026-10-18T01:00:00Z'), finishedAt: Z('2026-10-18T07:00:00Z'), key: 'nullControls', name: 'x', reason: 'r', seconds: 21600, exit: null, blocked: true },
].reverse();
fs.mkdirSync(path.join(tmp, 'config'));
fs.writeFileSync(path.join(tmp, 'config', 'scheduler.json'), JSON.stringify({ version: 1, history, current: null, queue: [{ key: 'predictor', reason: 'by hand', queuedAt: Z('2026-10-21T17:00:00Z'), manual: true }] }));
fs.mkdirSync(path.join(tmp, 'log'));
const slice = (name, start, lines, status = 0, seconds = 60) => [`=== scheduler: ${name} started ${start} abc12345 UTC ===`, ...lines,
  ...(status === null ? [] : [`=== scheduler: ${name} finished status=${status} after ${seconds}s ===`])].join('\n');
const writeLog = (file, parts) => fs.writeFileSync(path.join(tmp, 'log', file), `${parts.join('\n')}\n`);
writeLog('hyperoptStatistics.log.1', [slice('Weekly tuning: statistical models', '2026-10-03 08:38:29', ['Traceback (most recent call last):', 'ValueError: boom'], 0, 6000)]);
writeLog('hyperoptStatistics.log', [
  slice('Weekly tuning: statistical models', '2026-10-10 08:52:22', ['LOCKBOX: 2 days withheld', 'LOCKBOX: again', '/x/foo.py:12: UserWarning: careful'], 0, 7200),
  slice('Weekly tuning: statistical models', '2026-10-17 09:00:01', ['LOCKBOX: 1 day withheld', '/src/MarketModels.py:448: RuntimeWarning: invalid value encountered in divide',
    'Traceback (most recent call last):', '  the gate: standard error 0.0883', 'TF-TRT Warning: Could not find TensorRT'], 0, 18000)]);
writeLog('nullControls.log', [slice('Monthly controls: null histories (Q0 band, context)', '2026-10-18 10:00:01', ['/src/MarketModels.py:448: RuntimeWarning: invalid value'], 1, 45600)]);
writeLog('predictor.log', ['2026-10-12', '2026-10-16', '2026-10-17', '2026-10-18', '2026-10-19', '2026-10-20', '2026-10-21']
  .map((d) => slice('Daily predictor', `${d} 07:00:02`, ['saving_lib.py:1: UserWarning: keras', ...(d === '2026-10-21' ? ['Traceback (most recent call last):'] : [])], 0, 6000)));
ok(admin.slicesOf('=== scheduler: J started 2026-10-18 10:00:01 UTC ===\nZeroDivisionError: x\n=== scheduler: J started 2026-10-18 11:00:01 abc UTC ===\nstill running').map((s) => `${s.status}:${Object.keys(s.sig)}`).join('|')
  === 'null:ZeroDivisionError|null:', 'a slice without its finished marker (killed, or still running) is kept, without a status');

// the tuning gates: lotto's bestParams in a git repository of the tuners' save commits, and an uncommitted working tree
const gate = (date, decision, chScore, inc, def, { margin = 0, se = 0.08, kind = 'hits', days = 90, tuner = null } = {}) => ({
  date, ...(tuner ? { tuner } : {}), window_days: days, study_best: 1, margin, decision, run_trials: 15, study_trials: 105, reason: 'the numbers again', trial: 7,
  challenger: chScore, incumbent: inc, default: def,
  challenger_tuning: { score: chScore, kind, days, score_se: se }, incumbent_tuning: inc === null ? null : { score: inc, kind, days, score_se: se },
  default_tuning: def === null ? null : { score: def, kind, days: days - 3, score_se: se } });
const bestParams = (records) => fs.writeFileSync(path.join(tmp, 'bestParams_lotto.json'), JSON.stringify({ someKnob: 1, tuningGate: records }, null, 2));
const git = (args, when) => execFileSync('git', ['-c', 'user.name=t', '-c', 'user.email=t@t', '-c', 'commit.gpgsign=false', ...args],
  { cwd: tmp, stdio: 'pipe', env: { PATH: process.env.PATH, HOME: process.env.HOME || '/root', GIT_AUTHOR_DATE: when, GIT_COMMITTER_DATE: when } });
const commit = (subject, when, records) => { bestParams(records); git(['add', 'bestParams_lotto.json'], when); git(['commit', '-q', '--allow-empty', '-m', subject], when); };
git(['init', '-q'], '2026-10-01T00:00:00Z');
const markov10 = gate('2026-10-10T10:00:00+00:00', 'replaced', 0.8, 0.6, 0.65);
const xgb10 = gate('2026-10-10T20:00:00+00:00', 'kept', 0.5, 0.7, 0.6, { margin: 0.08 });
commit('Saving latest statistical hyperopt', '2026-10-10T12:00:00Z', { 'Markov Model': markov10 });
commit('Saving latest boosting hyperopt', '2026-10-10T22:00:00Z', { 'Markov Model': markov10, 'XGBoost Model': xgb10 });
commit('saving last predictions', '2026-10-11T09:00:00Z', { 'Markov Model': markov10, 'XGBoost Model': xgb10 });
const markov17 = gate('2026-10-17T10:00:00+00:00', 'kept', 0.7, 0.75, 0.65);
const mystery = gate('2026-10-17T10:30:00+00:00', 'replaced', 0.9, 0.5, 0.85);
commit('Saving latest statistical hyperopt', '2026-10-17T12:00:00Z', { 'Markov Model': markov17, 'XGBoost Model': xgb10, 'Mystery Model': mystery });
// the boosting tuner did not commit this weekend: its XGBoost record first rides in the RL ticket tuner's commit
const xgb17 = gate('2026-10-17T23:00:00+00:00', 'replaced', 0.9, 0.7, 0.6, { margin: 0.08 });
const rl17 = gate('2026-10-17T23:30:00+00:00', 'replaced', 0.71, 0.70, 0.5);
commit('Saving latest RL ticket hyperopt', '2026-10-18T01:00:00Z', { 'Markov Model': markov17, 'XGBoost Model': xgb17, 'Mystery Model': mystery, 'RL Ticket Model': rl17 });
bestParams({ 'Markov Model': markov17, 'XGBoost Model': xgb17, 'Mystery Model': mystery, 'RL Ticket Model': rl17,
  'LaplaceMonteCarlo Model': gate('2026-10-17T10:15:00+00:00', 'reverted', 0.6, 0.55, 0.62),   // in no commit: the statistical run's window confirms it
  'QuantumVQC Model': gate('2026-10-18T02:00:00+00:00', 'reverted', 0.5, 0.4, 0.6, { margin: 0.08, tuner: 'HyperoptQuantum' }),
  'ClassicalSVM Model': gate('2026-10-18T02:10:00+00:00', 'kept', 0.5, 0.6, 0.55, { margin: 0.08, tuner: 'Elsewhere.py' }),
  'PoissonMarkov Model': gate('2026-10-03T10:00:00+00:00', 'kept', 0.5, 0.6, 0.55) });
// a checkout with the same files but no git
const bare = fs.mkdtempSync(path.join(os.tmpdir(), 'admin-bare-'));
fs.copyFileSync(path.join(tmp, 'bestParams_lotto.json'), path.join(bare, 'bestParams_lotto.json'));

ok(gates.familyOf('Markov Model') === 'statistical' && gates.familyOf('Mystery Model') === null && gates.tunerOfScript('HyperoptRLTicket') === 'RL ticket'
  && gates.tunerOfScript('/x/HyperoptBoost.py') === 'boosting' && gates.tunerOfSubject('Saving latest subset ensemble hyperopt') === 'ensemble'
  && gates.tunerOfSubject('Saving latest deep learning hyperopt') === null && gates.weekendOf(Z('2026-10-18T04:03:29Z')) === '2026-10-17',
  'the tuners by row, by script and by commit subject; a Sunday-night decision belongs to Saturday\'s weekend');
const d = gates.describe('Mystery Model', mystery);
ok(d.bar === 0.85 && Math.abs(d.gainSe - 5) < 1e-9 && Math.abs(d.gainBestSe - 0.625) < 1e-9 && d.gainBarSe === d.gainBestSe && d.marginSe === 0 && d.default.days === 87 && d.weekend === '2026-10-17',
  `one decision's numbers: the bar is the better reference plus the margin, the gains in the challenger's SE: ${JSON.stringify(d)}`);
ok(gates.attribute('Markov Model', markov17, { carrier: { tuner: 'statistical' } }).by === 'family + commit'
  && gates.attribute('XGBoost Model', xgb17, { carrier: { tuner: 'RL ticket' } }).tuner === 'unattributed'
  && gates.attribute('Markov Model', markov17, { run: { tuner: 'statistical' } }).by === 'family + run'
  && gates.attribute('Markov Model', markov17).tuner === 'unattributed' && gates.attribute('Mystery Model', mystery, { carrier: { tuner: 'statistical' } }).tuner === 'unattributed'
  && gates.attribute('Anything', { tuner: 'HyperoptQuantum' }).by === 'record',
  'attribution: the family confirmed by a commit or a run, the record\'s own tuner, otherwise unattributed - never the time alone');
ok(gates.runOf(Z('2026-10-17T14:00:30Z'), history)?.tuner === 'statistical' && gates.runOf(Z('2026-10-17T14:02:00Z'), history) === null && gates.runOf(Z('2026-10-17T10:00:00Z'), [])  === null,
  'a run\'s window holds a decision; a minute of slack only past its end');

async function phaseTwo() {
  // the routes that answer later: the guard first, then 200
  const app2 = fakeApp();
  const events = [{ at: '2026-10-21T10:00:00Z', event: 'login.failed', user: 'mallory', ip: '203.0.113.9' }, { at: '2026-10-20T10:00:00Z', event: 'login.ok', user: 'admin', ip: '198.51.100.7' },
    { at: '2026-10-16T10:00:00Z', event: 'login.locked', user: 'mallory', ip: '203.0.113.9' }];
  admin.install(app2, { dataDir, root: tmp, jobs: { JOBS: TEST_JOBS, status: () => ({ lock: { pid: 4242, script: 'Predictor.py', key: 'predictor' }, current: null, queue: [] }) },
    services: { status: async () => [{ key: 'councilApi', name: 'Council API', status: 'running', healthy: true, summary: 'models ready (3/3 members)', since: Z('2026-10-20T20:16:00Z'), restarts: 0, lastExit: null, lastError: null }] },
    audit: { recent: () => events } });
  for (const url of ['/api/admin/week', '/api/admin/tuning', '/api/admin/tuning/lotto']) {
    const u = await requestAsync(app2, url, USER);
    ok(u.statusCode === 403 && u.body.error === 'admin only', `${url}: 403 for a user`);
    const a = await requestAsync(app2, url, ADMIN);
    ok(a.statusCode === 200 && a.headers['Cache-Control'] === 'no-store' && !/NaN|undefined/.test(JSON.stringify(a.body)), `${url}: 200 for the administrator`);
  }
  const untuned = await requestAsync(app2, '/api/admin/tuning/keno', ADMIN);
  ok((await requestAsync(app2, '/api/admin/tuning/bingo', ADMIN)).statusCode === 404 && untuned.statusCode === 200 && untuned.body.untuned === true
    && untuned.body.rows.length === 0 && (await requestAsync(app2, '/api/admin/tuning/lotto', ADMIN)).body.untuned === false,
    'tuning: an unknown game is a 404; a game without a bestParams file is a view with no rows that says it is not tuned yet');

  // --- the tuning gates
  const t = (await requestAsync(app2, '/api/admin/tuning', ADMIN)).body;
  ok(t.weekend === '2026-10-17' && t.tiles.n === 7 && t.tiles.replaced === 3 && t.tiles.kept === 2 && t.tiles.reverted === 2 && t.tiles.notThisWeekend === 1 && t.tiles.marginZero === 4,
    `tuning: this weekend's decisions; a record from an earlier weekend is not counted as kept: ${JSON.stringify(t.tiles)}`);
  ok(t.tiles.replacedUnder1Se === 1 && t.tiles.replacedUnder1SeVsBetterReference === 2 && t.tiles.under1SeTuners.join() === 'RL ticket',
    'tuning: replacements that gained under one SE, over the incumbent and over the better reference');
  ok(JSON.stringify(t.tiles.heldFromLastWeekend) === '{"weekend":"2026-10-10","replaced":1,"kept":1,"replacedAgain":0,"reverted":0,"notDecided":0}',
    'tuning: what this weekend did with last weekend\'s replacements');
  const tun = Object.fromEntries(t.byTuner.map((x) => [x.tuner, x]));
  ok(tun.statistical.n === 2 && tun.boosting.n === 0 && tun['RL ticket'].n === 1 && tun.quantum.n === 1 && tun.unattributed.n === 3 && t.byTuner.reduce((s, x) => s + x.n, 0) === t.tiles.n,
    `tuning: by tuner, the unattributed apart, the counts adding up to the tile: ${t.byTuner.map((x) => `${x.tuner} ${x.n}`).join(', ')}`);
  ok(tun.statistical.run.minutes === 300 && tun.statistical.run.result === 'ok' && tun.statistical.revertedRows.lotto.join() === 'LaplaceMonteCarlo Model' && tun.boosting.run === null,
    'tuning: each tuner\'s run of that weekend, its replaced and reverted rows by game');
  ok(t.unattributed.map((x) => x.row).sort().join() === 'ClassicalSVM Model,Mystery Model,PoissonMarkov Model,XGBoost Model'
    && /RL ticket tuner/.test(t.unattributed.find((x) => x.row === 'XGBoost Model').why), 'tuning: every unattributed record with why');
  ok(t.history.weekends.join() === '2026-10-17,2026-10-10' && t.history.error === null && t.history.commits === 4, 'tuning: the weekends read from git');
  const lotto2 = t.byGame.find((x) => x.game === 'lotto');
  ok(lotto2.n === 7 && lotto2.notThisWeekend === 1 && t.byGame.find((x) => x.game === 'keno').noFile === true && t.byGame.reduce((s, x) => s + x.replaced, 0) === t.tiles.replaced,
    'tuning: by game, the games without a file named');
  const tl = (await requestAsync(app2, '/api/admin/tuning/lotto', ADMIN)).body;
  const by = Object.fromEntries(tl.rows.map((r) => [r.row, r]));
  ok(tl.rows.length === 8 && tl.weekends.join() === '2026-10-17,2026-10-10' && by['Markov Model'].history.join() === 'kept,replaced' && by['XGBoost Model'].history.join() === 'replaced,kept'
    && JSON.stringify(by['Mystery Model'].history) === '["replaced",null]' && JSON.stringify(by['PoissonMarkov Model'].history) === '[null,null]',
    'one game: each row\'s last weekends (null: not decided that weekend)');
  ok(by['Markov Model'].by === 'family + commit' && by['LaplaceMonteCarlo Model'].by === 'family + run' && by['QuantumVQC Model'].by === 'record' && by['QuantumVQC Model'].script === 'HyperoptQuantum'
    && by['ClassicalSVM Model'].tuner === 'unattributed' && by['PoissonMarkov Model'].thisWeekend === false && by['PoissonMarkov Model'].weekend === '2026-10-03',
    'one game: who decided each row and how that is known; a stale record says its own weekend');
  const m = by['Mystery Model'];
  ok(m.challenger.score === 0.9 && m.challenger.se === 0.08 && m.default.days === 87 && m.bar === 0.85 && m.gainSe === 5 && m.gainBestSe === 0.63 && m.margin === 0 && m.kind === 'hits'
    && m.windowDays === 90 && m.runTrials === 15 && m.studyTrials === 105 && m.reason === undefined, 'one game: the scores with their SE and days, the bar, the gains, the trials; no reason text');
  ok(tl.rows.map((r) => r.tuner).join() === 'statistical,statistical,RL ticket,quantum,unattributed,unattributed,unattributed,unattributed', 'one game: rows in chain order');
  ok(tl.unit === 'draws', 'one game: the unit its gate window counts in');
  ok(JSON.stringify(tun.statistical.windowByUnit) === '{"draws":{"min":90,"max":90}}' && tun.statistical.aboveFair === 0 && tun.statistical.fairPerBet === null,
    'tuning: the gate window per unit (draws, days, trading days, weeks), never pooled under one word');
  // keno: a capped-profit score is measured above a fair ticket - the side carries that ticket's value and the raw profit
  const kenoGate = { date: '2026-10-17T10:29:23+00:00', window_days: 90, margin: 0, decision: 'replaced', challenger: 0.0566, incumbent: -0.0616, default: -0.2016,
    challenger_tuning: { score: 0.0566, kind: 'capped_profit', days: 90, profit_per_bet: -0.1444, fair_capped_per_bet: -0.6435, score_se: 0.1869 },
    incumbent_tuning: { score: -0.0616, kind: 'capped_profit', days: 90, profit_per_bet: -0.6074, fair_capped_per_bet: -0.6435, score_se: 0.0977 }, default_tuning: null };
  const kh = { weekends: ['2026-10-17'], newest: '2026-10-17', decisions: {}, carriers: {}, commits: 0, error: null };
  const krecs = admin.tuningRecords({ keno: { 'Markov Model': kenoGate } }, kh, [{ key: 'hyperoptStatistics', at: Z('2026-10-17T09:00:00Z'), finishedAt: Z('2026-10-17T14:00:00Z') }]);
  const kt = admin.tuningGame(krecs, 'keno', kh).rows[0];
  const ks = admin.tuningSummary(krecs, kh).byTuner.find((x) => x.tuner === 'statistical');
  ok(kt.challenger.fairPerBet === -0.6435 && kt.challenger.profitPerBet === -0.1444 && kt.incumbent.profitPerBet === -0.6074 && kt.default.fairPerBet === undefined
    && m.challenger.fairPerBet === undefined && ks.aboveFair === 1 && ks.fairPerBet.min === -0.6435 && JSON.stringify(ks.windowByUnit) === '{"days":{"min":90,"max":90}}',
    'keno: a capped-profit side carries the fair ticket it is measured above and its raw profit per bet; a hits side neither');
  // mid-chain on Saturday: the tuners that have not written yet count no gate, with no margin to speak of
  ok(t.byTuner.find((x) => x.tuner === 'boosting').n === 0 && t.byTuner.find((x) => x.tuner === 'boosting').marginZero === 0, 'a tuner with no decision this weekend: n 0');
  // the keno sub-selection step, its own job since 26 Oct 2026: its KenoSubsetTuning record says HyperoptStatistics like the
  // statistical job's and commits as "statistical", so the row tells them apart - the keno step's from the day it joined
  // the chain, the statistical job's before (that job tuned the row until then)
  const ms31 = Z('2026-10-31T21:40:00Z');
  const k31 = { ...kenoGate, date: '2026-10-31T21:40:00+00:00', tuner: 'HyperoptStatistics' };
  const k24 = { ...kenoGate, date: '2026-10-24T12:17:00+00:00', tuner: 'HyperoptStatistics' };
  const m31 = { ...kenoGate, date: '2026-10-31T10:16:00+00:00', tuner: 'HyperoptStatistics' };
  ok(gates.familyOf('KenoSubsetTuning', ms31) === 'keno sub-selections' && gates.familyOf('KenoSubsetTuning', Z('2026-10-24T12:17:00Z')) === 'statistical'
    && gates.tunerOfScript('HyperoptStatistics', 'KenoSubsetTuning', ms31) === 'keno sub-selections' && gates.tunerOfScript('HyperoptStatistics', 'Markov Model', ms31) === 'statistical'
    && gates.tunerOfScript('/x/HyperoptStatistics.py') === 'statistical' && gates.tunerOfJob('kenoSubsetTuning') === 'keno sub-selections',
    'the keno step by its row from 26 Oct 2026 on, the statistical job by its script; the keno job is the keno step');
  ok(gates.attribute('KenoSubsetTuning', k31).tuner === 'keno sub-selections' && gates.attribute('KenoSubsetTuning', k24).tuner === 'statistical'
    && gates.attribute('KenoSubsetTuning', { ...k31, tuner: undefined }, { carrier: { tuner: 'statistical' } }).by === 'family + commit',
    'a KenoSubsetTuning record: the keno step\'s since it runs on its own, the statistical job\'s before; a "statistical" commit confirms either');
  // the cut-over day is written twice (gates.js TUNERS, jobs.js JOBS): every tuner's job is a scheduled job, and a tuner
  // that joined later says the same day as its job, or the Tuning page and This week would disagree about a weekend
  const jobsByKey = Object.fromEntries(require('../jobs').JOBS.map((j) => [j.key, j]));
  ok(gates.TUNERS.every((x) => jobsByKey[x.job] && (x.since || null) === (jobsByKey[x.job].since || null)),
    'every tuner of gates.js is a job of jobs.js, with the same since');
  const kh31 ={ weekends: ['2026-10-31'], newest: '2026-10-31', decisions: {}, carriers: {}, commits: 0, error: null };
  const runs31 = [{ key: 'hyperoptStatistics', at: Z('2026-10-31T09:00:00Z'), finishedAt: Z('2026-10-31T14:00:00Z'), exit: 0, seconds: 18000 },
    { key: 'kenoSubsetTuning', at: Z('2026-10-31T21:30:00Z'), finishedAt: Z('2026-10-31T21:45:00Z'), exit: 0, seconds: 900 }];
  const s31 = admin.tuningSummary(admin.tuningRecords({ keno: { 'Markov Model': m31, KenoSubsetTuning: k31 } }, kh31, runs31), kh31, runs31);
  const kenoStep = s31.byTuner.find((x) => x.tuner === 'keno sub-selections');
  const stat31 = s31.byTuner.find((x) => x.tuner === 'statistical');
  ok(kenoStep && kenoStep.job === 'kenoSubsetTuning' && kenoStep.n === 1 && kenoStep.replacedRows.keno.join() === 'KenoSubsetTuning' && kenoStep.run.minutes === 15
    && stat31.n === 1 && stat31.replacedRows.keno.join() === 'Markov Model' && stat31.run.minutes === 300 && s31.byTuner.map((x) => x.tuner).pop() === 'keno sub-selections',
    `each run's drawer counts its own decisions: the keno step its KenoSubsetTuning record, the statistical job the rest (${s31.byTuner.map((x) => `${x.tuner} ${x.n}`).join(', ')})`);
  const kh24 = { weekends: ['2026-10-24'], newest: '2026-10-24', decisions: {}, carriers: {}, commits: 0, error: null };
  const s24 = admin.tuningSummary(admin.tuningRecords({ keno: { KenoSubsetTuning: k24 } }, kh24, []), kh24);
  ok(!s24.byTuner.some((x) => x.tuner === 'keno sub-selections') && s24.byTuner.find((x) => x.tuner === 'statistical').n === 1,
    'the weekend before the keno step existed: no card of its own, its row the statistical job\'s decision');
  // the lockbox days a decision did not score (26 Oct 2026): out of the window for a row tuner, out of the quantum
  // tuner's score table before its holdout was cut; an older record has no count
  const lockRow = gates.describe('Markov Model', { ...markov17, lockbox_days_withheld: 22 });
  const lockQ = gates.describe('QuantumVQC Model', { ...markov17, lockbox_days_withheld: 60, lockbox_withheld_from: 'table' });
  const lockGame = admin.tuningGame(admin.tuningRecords({ keno: { KenoSubsetTuning: { ...k31, lockbox_days_withheld: 22 } } }, kh31, runs31), 'keno', kh31).rows[0];
  ok(lockRow.lockboxDays === 22 && lockRow.lockboxFrom === 'window' && lockQ.lockboxDays === 60 && lockQ.lockboxFrom === 'table'
    && gates.describe('Mystery Model', mystery).lockboxDays === null && gates.describe('Mystery Model', mystery).lockboxFrom === null
    && lockGame.lockboxDays === 22 && lockGame.lockboxFrom === 'window' && m.lockboxDays === null && m.lockboxFrom === null,
    'the lockbox days a decision withheld and out of what, on the drawer\'s row; an older record has neither');

  // the margins of 27 Oct 2026: every tuner asks for k standard errors (margin_se: 1, quantum 2.5), a revert takes its
  // own margin (revert_margin: 0 for statistical, RL and ensemble), a challenger without an SE is kept (fail closed),
  // and the RL Position row says whether its sizing sits out. An older record has none of the keys.
  const at31 = (h) => `2026-10-31T${h}:00+00:00`;
  const q31 = { ...gate(at31('23:10'), 'kept', 0.9, 0.75, 0.7, { margin: 0.2, tuner: 'HyperoptQuantum' }), margin_se: 2.5, revert_margin: 0.2 };
  const vqc31 = { ...gate(at31('23:20'), 'replaced', 1.1, 0.75, 0.7, { margin: 0.2, tuner: 'HyperoptQuantum' }), margin_se: 2.5, revert_margin: 0.2 };
  const rev31 = { ...gate(at31('10:00'), 'reverted', 0.7, 0.6, 0.65, { margin: 0.08, tuner: 'HyperoptStatistics' }), margin_se: 1, revert_margin: 0 };
  const noSe31 = { ...gate(at31('10:05'), 'kept', 0.9, 0.6, 0.5, { margin: 0, se: null, tuner: 'HyperoptStatistics' }), margin_se: 1, revert_margin: 0,
    reason: 'no standard error - kept: challenger +0.9000 has none, so its margin of 1 standard error cannot be measured' };
  const pos31 = { ...gate(at31('22:00'), 'kept', 0.0084, 0.0083, -0.17, { margin: 0.08, kind: 'capped_profit', days: 40, tuner: 'HyperoptRLTicket' }),
    margin_se: 1, revert_margin: 0, sit_out: true, sit_out_reason: 'served sizing +0.0083 (SE 0.0800) does not beat the 0 of never betting by one standard error of its own - the row sits out' };
  const dq = gates.describe('QuantumMetaLearner Model', q31);
  const dr = gates.describe('Markov Model', rev31);
  const dn = gates.describe('MarkovBayesian Model', noSe31);
  const dp = gates.describe('RL Position Model', pos31);
  const dOld = gates.describe('Mystery Model', mystery);
  ok(Math.abs(dq.marginSe - 2.5) < 1e-9 && dq.marginK === 2.5 && dq.revertMargin === 0.2 && dr.marginK === 1 && Math.abs(dr.marginSe - 1) < 1e-9 && dr.revertMargin === 0
    && dn.marginSe === null && dn.marginK === 1 && dp.sitOut === true && /sits out$/.test(dp.sitOutReason) && dq.sitOut === null && dq.sitOutReason === null
    && gates.describe('RL Position Model', { ...pos31, sit_out: false }).sitOut === false,
    `a record's k, its revert margin and the RL Position sit-out: ${JSON.stringify({ dq, dn, dp })}`);
  ok(dOld.marginK === null && dOld.revertMargin === null && dOld.sitOut === null && dOld.sitOutReason === null && dOld.marginSe === 0,
    'an older record without the new keys: no k, no revert margin, no sit-out - and its marginSe as before');
  const h31 = { weekends: ['2026-10-31'], newest: '2026-10-31', decisions: {}, carriers: {}, commits: 0, error: null };
  const recs31 = admin.tuningRecords({ lotto: { 'QuantumMetaLearner Model': q31, 'QuantumVQC Model': vqc31, 'Markov Model': rev31, 'MarkovBayesian Model': noSe31 },
    crypto: { 'RL Position Model': pos31 } }, h31, []);
  const sum31 = Object.fromEntries(admin.tuningSummary(recs31, h31).byTuner.map((x) => [x.tuner, x]));
  ok(JSON.stringify(sum31.quantum.marginSeCounts) === '{"2.5":2}' && sum31.quantum.marginOneSe === 0 && sum31.quantum.marginZero === 0
    && JSON.stringify(sum31.statistical.marginSeCounts) === '{"1":2}' && sum31.statistical.marginOneSe === 1 && sum31.statistical.marginZero === 0
    && JSON.stringify(sum31['RL ticket'].marginSeCounts) === '{"1":1}' && JSON.stringify(sum31.boosting.marginSeCounts) === '{}',
    `the margin chips by k: quantum at 2.5 SE, a row kept for want of a challenger SE at its k, never at margin 0: ${JSON.stringify(Object.values(sum31).map((x) => [x.tuner, x.marginSeCounts, x.marginZero]))}`);
  const game31 = Object.fromEntries(admin.tuningGame(recs31, 'lotto', h31).rows.map((r) => [r.row, r]));
  const pos31row = admin.tuningGame(recs31, 'crypto', h31).rows[0];
  ok(game31['QuantumMetaLearner Model'].marginSe === 2.5 && game31['QuantumMetaLearner Model'].marginK === 2.5 && game31['QuantumMetaLearner Model'].revertMargin === 0.2
    && game31['Markov Model'].revertMargin === 0 && game31['MarkovBayesian Model'].marginK === 1 && game31['MarkovBayesian Model'].marginSe === null
    && pos31row.sitOut === true && /never betting/.test(pos31row.sitOutReason) && game31['Markov Model'].sitOut === null
    && m.marginK === null && m.revertMargin === null && m.sitOut === null && m.sitOutReason === null,
    'one game: each row\'s k, revert margin and sit-out for the drawer; an older record\'s all null');
  ok(JSON.stringify(tun.statistical.marginSeCounts) === '{}' && tun.statistical.marginZero === 2 && JSON.stringify(tun.quantum.marginSeCounts) === '{"1":1}',
    'older records: margin 0 counted as before, a margin of one challenger SE as 1');

  // a commit whose file is not JSON (Python's json.dump writes NaN) is a fact about that commit, kept: no decision read
  // there; a file not in a commit the same - neither is a git failure. A git that fails otherwise is not kept.
  const nanRepo = fs.mkdtempSync(path.join(os.tmpdir(), 'admin-nan-'));
  const nanGit = (args) => String(execFileSync('git', ['-c', 'user.name=t', '-c', 'user.email=t@t', '-c', 'commit.gpgsign=false', ...args],
    { cwd: nanRepo, stdio: 'pipe', env: { PATH: process.env.PATH, HOME: process.env.HOME || '/root', GIT_AUTHOR_DATE: '2026-10-10T12:00:00Z', GIT_COMMITTER_DATE: '2026-10-10T12:00:00Z' } }));
  try {
    nanGit(['init', '-q']);
    fs.writeFileSync(path.join(nanRepo, 'bestParams_lotto.json'), '{"tuningGate": {"Markov Model": {"date": "2026-10-10T10:00:00+00:00", "decision": "kept", "x": NaN}}}');
    nanGit(['add', 'bestParams_lotto.json']);
    nanGit(['commit', '-q', '-m', 'Saving latest statistical hyperopt']);
    const nanSha = nanGit(['rev-parse', 'HEAD']).trim();
    ok(await gates.gatesAt(nanRepo, nanSha, 'lotto') === null && await gates.gatesAt(nanRepo, nanSha, 'lotto') === null && await gates.gatesAt(nanRepo, nanSha, 'keno') === null,
      'a file that is not JSON in a commit, or not in it at all: null, read again from the cache - never a rejection');
    const nh = await gates.history(nanRepo, ['lotto'], { lotto: { 'Markov Model': markov17 } });
    ok(nh.error === null && nh.weekends.join() === '2026-10-17,2026-10-10' && JSON.stringify(nh.decisions.lotto['Markov Model']) === '["kept",null]',
      `the history reads on: that weekend did not decide the row, git did not fail: ${JSON.stringify(nh)}`);
    const failed = [];
    for (let i = 0; i < 2; i += 1) { try { await gates.gatesAt(bare, nanSha, 'lotto'); } catch (e) { failed.push(e.code); } }
    ok(failed.length === 2 && failed.every((c) => typeof c === 'number'), 'a git that fails for another reason (here: no repository) rejects each time: never kept as "not in that commit"');
  } finally {
    fs.rmSync(nanRepo, { recursive: true, force: true });
  }

  // git missing or broken: the working tree's weekend still reads, the history says why it stops there
  const app3 = fakeApp();
  admin.install(app3, { dataDir, root: bare });
  const tb = (await requestAsync(app3, '/api/admin/tuning', ADMIN)).body;
  ok(tb.history.weekends.join() === '2026-10-17' && /^(git exited with code \d+|git failed|git is not installed here)$/.test(tb.history.error) && tb.tiles.n === 7 && tb.tiles.unattributed === 6,
    `no git: this weekend only, said why in a fixed phrase (never git's own words or a path); without a commit or a run nothing is attributed by family alone: ${tb.history.error}`);

  // --- the week
  const live = { lock: { pid: 4242, script: 'Predictor.py', key: 'predictor' }, current: null, queue: [], council: { status: 'running' }, events };
  const view = (nowIso, extra = {}, jobs = TEST_JOBS) => {
    const inputs = admin.readAll(admin.resolveDirs({ dataDir }));
    const dirs = admin.resolveDirs({ dataDir, root: tmp });
    return admin.weekView({ jobs, sched: admin.readScheduler(dirs), slices: Object.fromEntries(jobs.map((j) => [j.key, admin.readSlices(dirs, j)])),
      controlsView: admin.withHistory(admin.controlsOverview(inputs, report), admin.weekReading(inputs, report), admin.loadReadings(readingsDir)), tuning: t, live: { ...live, ...extra }, now: new Date(nowIso) });
  };
  const w = view('2026-10-21T18:00:00Z');
  const we = w.tiles.weekend;
  ok(w.weekend.saturday === '2026-10-17' && we.runs === 4 && we.ok === 3 && we.expected === 4 && we.missing.length === 0 && we.notOk[0].key === 'nullControls' && we.notOk[0].result === 'exit 1'
    && we.from === '2026-10-17T07:00:00Z' && we.to === '2026-10-18T22:40:00Z' && we.hours === 39.67, `week: the weekend's runs n/n ok and its window: ${JSON.stringify(we)}`);
  const stat = w.runs.find((r) => r.key === 'hyperoptStatistics');
  ok(JSON.stringify(stat.usual) === '{"median":110,"min":100,"max":120,"n":2,"from":"2026-10-03T08:38:29Z","to":"2026-10-10T08:52:22Z","basis":"earlier runs in the job log"}'
    && stat.minutes === 300 && stat.overUsual === true && stat.vsMedian === 2.73 && we.slowest.key === 'hyperoptStatistics',
    `week: a weekly job against the median of its earlier weekends, from its log: ${JSON.stringify(stat.usual)}`);
  ok(JSON.stringify(stat.warnings) === '[{"sig":"LOCKBOX","n":1,"new":false},{"sig":"RuntimeWarning (MarketModels.py)","n":1,"new":true},{"sig":"Traceback","n":1,"new":false}]'
    && stat.noiseFiltered === 2 && stat.comparedWith.runs === 2,
    `week: warning signatures, new only when absent from every earlier weekend the logs hold (Traceback was there on 3 Oct, in the rotated log): ${JSON.stringify(stat.warnings)}`);
  const q0run = w.runs.find((r) => r.key === 'nullControls');
  ok(q0run.usual === null && q0run.warnings[0].new === null && q0run.comparedWith === null && we.newWarnings.map((x) => `${x.key}:${x.sig}`).join() === 'hyperoptStatistics:RuntimeWarning (MarketModels.py)',
    'week: with nothing earlier to compare, neither usual nor new is claimed');
  const sat = w.runs.find((r) => r.key === 'predictor');
  ok(sat.usual.median === 120 && sat.usual.n === 5 && sat.usual.basis === 'earlier runs in the scheduler history' && sat.warnings[0].new === false && w.runs.length === 4,
    'week: the predictor against its earlier runs; dry and blocked entries are not runs');
  ok(w.tiles.today.day === '2026-10-21' && w.tiles.today.run.minutes === 108 && w.tiles.today.run.warnings.find((x) => x.sig === 'Traceback').new === true && w.tiles.today.running === null,
    'week: today\'s predictor, a new Traceback in it flagged');
  ok(w.since.from === '2026-10-18T22:00:00Z' && w.since.predictorRuns.length === 3 && JSON.stringify(w.since.lock) === '{"held":true,"pid":4242,"script":"Predictor.py","key":"predictor"}'
    && w.since.council.status === 'running' && w.since.queue.length === 0, 'week: since Monday (Brussels): the predictor runs, the lock holder, the Council API');
  ok(JSON.stringify(w.since.signIns) === '{"failed":1,"locked":0,"ok":1,"last7Days":{"failed":1,"locked":1},"scanned":3,"oldestScanned":"2026-10-16T10:00:00Z"}'
    && !/mallory|203\.0\.113/.test(JSON.stringify(w)), 'week: sign-ins counted, with no name or address sent');
  ok(w.tiles.tuners.replaced === 3 && w.tiles.tuners.replacedUnder1Se === 1 && w.tiles.tuners.byTuner.length === t.byTuner.length && w.tiles.q0.confirmed === ch.tiles.q0.confirmed
    && w.tiles.q2.above === ch.tiles.q2.above, 'week: the tuners\' and controls\' tiles are the Tuning and Controls pages\' own');
  ok(w.tiles.tuners.byTuner.every((x, i) => x.job === t.byTuner[i].job && x.games === t.byTuner[i].games && x.marginOneSe === t.byTuner[i].marginOneSe
      && JSON.stringify(x.marginSeCounts) === JSON.stringify(t.byTuner[i].marginSeCounts))
    && w.rankingAt === ch.rankingAt && typeof w.rankingAt === 'string',
    'week: each tuner\'s job, games and 1-SE margins as on the Tuning page; the ranking time the Q0 tile reads against');
  const lm = w.matrix.games.find((g) => g.game === 'lotto');
  ok(w.matrix.games.length === 11 && lm.q0.test.confirmed === 1 && lm.q0.test.under === 3 && lm.q0.confirmedRows.join() === 'B Model' && lm.q0.followedRows.join() === 'A Model'
    && lm.q0.history.changed === true && lm.q0.at === w.rankingAt && lm.q0.band.at === '2026-10-18T10:11:55Z' && lm.q2.history.changed === true && lm.gates.replaced === 3
    && lm.gates.notThisWeekend === 1 && w.readings.stored === 2, 'week: the controls matrix - Q0 the row test\'s cell at the report\'s time, its band times apart; colour only where changed');
  const em = w.matrix.games.find((g) => g.game === 'euromillions').q0;
  ok(em.test === null && em.error === 'no ranking for this game yet' && em.band === null && em.at === null, 'week: a game without a row test says why, never a count of none');
  // before Saturday's first run the page stays on last weekend; once a job of it runs, on this one
  ok(view('2026-10-24T05:00:00Z').weekend.saturday === '2026-10-17', 'week: on Saturday morning, still last weekend');
  const sat24 = view('2026-10-24T08:00:00Z', { current: { key: 'predictor', name: 'Daily predictor', startedAt: Z('2026-10-24T07:00:00Z') } });
  ok(sat24.weekend.saturday === '2026-10-24' && sat24.tiles.weekend.runs === 0 && sat24.tiles.weekend.running.key === 'predictor'
    && sat24.tiles.weekend.missing.map((e) => `${e.key}${e.day ? `@${e.day}` : ''}`).join() === 'predictor@2026-10-25,hyperoptStatistics,nullControls',
    'week: once Saturday\'s predictor runs, the new weekend - the running job is not missing, Sunday\'s still is');
  // a job that joined its plan after a weekend (jobs.js since: the keno step on 26 Oct 2026) is no run missing from that
  // weekend - only from the weekends whose Saturday is that day or later
  const late = [...TEST_JOBS, { key: 'kenoSubsetTuning', name: 'Weekly tuning: keno sub-selections', log: 'kenoSubsetTuning.log', plan: 'weeklyTuning', since: '2026-10-19' }];
  const before = view('2026-10-21T18:00:00Z', {}, late).tiles.weekend;
  const after = view('2026-10-24T08:00:00Z', { current: { key: 'predictor', name: 'Daily predictor', startedAt: Z('2026-10-24T07:00:00Z') } }, late).tiles.weekend;
  ok(before.expected === 4 && before.missing.length === 0 && after.expected === 5
    && after.missing.map((e) => `${e.key}${e.day ? `@${e.day}` : ''}`).join() === 'predictor@2026-10-25,hyperoptStatistics,nullControls,kenoSubsetTuning',
    'week: a job that joined its plan on Mon 19 Oct is not expected of the weekend of 17 Oct, and is of the next one');
  // a since inside a weekend (its Sunday) is after that weekend's Saturday: not expected there; on the Saturday itself it is
  const joined = (since) => view('2026-10-24T08:00:00Z', { current: { key: 'predictor', name: 'Daily predictor', startedAt: Z('2026-10-24T07:00:00Z') } },
    [...TEST_JOBS, { ...late[late.length - 1], since }]).tiles.weekend;
  ok(joined('2026-10-25').expected === 4 && !joined('2026-10-25').missing.some((e) => e.key === 'kenoSubsetTuning')
    && joined('2026-10-24').expected === 5 && joined('2026-10-24').missing.some((e) => e.key === 'kenoSubsetTuning'),
    'week: a job that joined on the Sunday of a weekend is not expected of it, one that joined on its Saturday is');
  // the monthly Q0 band (30 Oct 2026): expected of the weekend whose Sunday is the month's first, not of the others -
  // there it is not due (never missing), with the Sunday it runs next
  const satAt = (iso) => view(iso, { current: { key: 'predictor', name: 'Daily predictor', startedAt: Z(iso) - 3600000 } }).tiles.weekend;
  const firstSunday = satAt('2026-10-31T08:00:00Z');
  ok(firstSunday.expected === 4 && firstSunday.missing.map((e) => `${e.key}${e.day ? `@${e.day}` : ''}`).join() === 'predictor@2026-11-01,hyperoptStatistics,nullControls'
    && firstSunday.notDue.length === 0, `week: the weekend of the first Sunday (1 Nov 2026) expects the band, and lists it while it has not run: ${JSON.stringify(firstSunday.missing)}`);
  const secondSunday = satAt('2026-11-07T08:00:00Z');
  ok(secondSunday.expected === 3 && !secondSunday.missing.some((e) => e.key === 'nullControls')
    && JSON.stringify(secondSunday.notDue) === '[{"key":"nullControls","monthly":true,"next":"2026-12-06"}]',
    `week: a second Sunday's weekend does not list the band as missing - not due, next on the first Sunday of December: ${JSON.stringify(secondSunday)}`);
  ok(satAt('2026-11-28T08:00:00Z').notDue[0].next === '2026-12-06' && satAt('2026-12-05T08:00:00Z').missing.some((e) => e.key === 'nullControls'),
    'week: the last weekend of November names 6 Dec, and the weekend of 6 Dec expects the band again');
  // the tuners every four weeks since 26 Dec 2026 (jobs.js everyWeeks): the Saturdays between run the retrain alone - the
  // tuners are not due there, never "no run", and the page names the Saturday they run next
  {
    const JOBS = require('../jobs');
    const every = [...TEST_JOBS.map((j) => (j.key === 'hyperoptStatistics' ? { ...j, everyWeeks: { weeks: 4, since: '2026-12-26' } } : j)),
      { key: 'trainMetaLearner', name: 'Weekly retrain: meta-learner', log: 'TrainMetaLearner.log', plan: 'weeklyTuning' }];
    const weekendOf = (iso) => view(iso, { current: { key: 'predictor', name: 'Daily predictor', startedAt: Z(iso) - 3600000 } }, every).tiles.weekend;
    const keysOf = (we) => we.missing.map((e) => e.key).join();
    const tuned = weekendOf('2026-12-26T09:00:00Z');
    ok(keysOf(tuned) === 'predictor,hyperoptStatistics,trainMetaLearner' && !tuned.notDue.some((e) => e.everyWeeks), `week: the weekend of 26 Dec 2026 (ISO week 52) expects the tuners: ${keysOf(tuned)}`);
    const between = weekendOf('2027-01-09T09:00:00Z');
    ok(keysOf(between) === 'predictor,trainMetaLearner' && between.expected === 3
      && JSON.stringify(between.notDue.find((e) => e.key === 'hyperoptStatistics')) === '{"key":"hyperoptStatistics","monthly":false,"everyWeeks":4,"next":"2027-01-30"}',
      `week: the weekend of 9 Jan 2027 (ISO week 1) runs the retrain only - the tuner is not due, next on 30 Jan: ${JSON.stringify(between.notDue)}`);
    ok(weekendOf('2026-12-19T09:00:00Z').missing.some((e) => e.key === 'hyperoptStatistics'), 'week: before 26 Dec 2026 the tuners were weekly');
    // the pages' reading of a plan's days is the scheduler's, for every job of the two weekly plans, week by week to 2032
    let wrong = 0;
    let read = 0;
    JOBS.JOBS.filter((j) => j.plan).forEach((j) => {
      ok(JOBS._internals.PLANS[j.plan].weekday === admin.PLAN_WEEKDAY[j.plan], `${j.key}: the plan's weekday`);
      for (let d = Date.parse(j.plan === 'weeklyTuning' ? '2026-08-01T12:00:00Z' : '2026-08-02T12:00:00Z'); d < Date.parse('2032-01-01'); d += 7 * 86400000) {
        const day = new Date(d).toISOString().slice(0, 10);
        read += 1;
        if (admin.runsOn(j, day) !== JOBS._internals.runsOnDay(j, day)) wrong += 1;
      }
    });
    ok(read > 2500 && wrong === 0, `the pages and the scheduler agree on ${read} plan days: ${wrong} differ`);
    // the Tuning gates page: the rhythm and the next tuning Saturday, not the one whose decisions it shows
    const cad = (weekend, iso) => JSON.stringify(admin.tuningCadence(JOBS.JOBS, weekend, new Date(iso)));
    ok(cad('2026-12-19', '2026-12-23T10:00:00Z') === '{"weeks":4,"next":"2026-12-26"}' && cad('2026-12-19', '2026-12-26T10:00:00Z') === '{"weeks":4,"next":"2026-12-26"}'
      && cad('2026-12-26', '2026-12-26T18:00:00Z') === '{"weeks":4,"next":"2027-01-30"}' && cad('2026-12-26', '2027-01-16T10:00:00Z') === '{"weeks":4,"next":"2027-01-30"}'
      && admin.tuningCadence(TEST_JOBS, '2026-12-19') === null, 'tuning: the next tuning Saturday, once this one\'s decisions are the newest the one after');
    ok(admin.dueFrom(JOBS.JOBS.find((j) => j.key === 'trainMetaLearner'), '2026-12-27') === '2027-01-02' && admin.dueFrom({ key: 'x' }, '2026-12-27') === null, 'the retrain runs every Saturday; a job of no weekly plan has no plan day');
  }
  // --- a job per lottery game (16 Nov 2026): the week reads the games' morning as one run a day, under the one job's key
  {
    const LOT_JOBS = [
      { key: 'kenoPredictor', group: 'lottery', game: 'keno', name: 'Morning predictor: Keno', log: 'kenoPredictor.log', daily: true },
      { key: 'lottoPredictor', group: 'lottery', game: 'lotto', name: 'Morning predictor: Lotto', log: 'lottoPredictor.log', daily: true },
      ...TEST_JOBS.slice(1),
      { key: 'predictor', group: 'lottery', legacy: true, name: 'Morning predictor: lottery games', log: 'predictor.log', daily: true },
    ];
    const lotHistory = [
      ...[12, 13, 14, 15, 16].map((d, i) => runOf('predictor', `2026-10-${d}T07:00:00Z`, [100, 110, 120, 130, 140][i])),
      runOf('kenoPredictor', '2026-10-17T07:00:00Z', 20), runOf('lottoPredictor', '2026-10-17T07:21:00Z', 90), runOf('hyperoptStatistics', '2026-10-17T09:00:00Z', 300),
      runOf('kenoPredictor', '2026-10-18T07:00:00Z', 3, 74, { note: 'no data from the lottery API: tries again at 10:03 (retry 1 of 6)' }), runOf('lottoPredictor', '2026-10-18T07:04:00Z', 80),
      runOf('kenoPredictor', '2026-10-18T08:03:00Z', 3, 74, { note: 'no data from the lottery API on retry 6 of 6', retry: 6 }),
      runOf('kenoPredictor', '2026-10-19T07:00:00Z', 22),
      runOf('kenoPredictor', '2026-10-20T07:00:00Z', 25), runOf('lottoPredictor', '2026-10-20T07:26:00Z', 85),
      runOf('kenoPredictor', '2026-10-21T07:00:00Z', 24),
    ].reverse();
    const gameLog = (name, days) => admin.slicesOf(days.map((d) => slice(name, `${d}`, ['saving_lib.py:1: UserWarning: keras'], 0, 600)).join('\n'));
    const lotSlices = { kenoPredictor: gameLog('Morning predictor: Keno', ['2026-10-17 07:00:02', '2026-10-20 07:00:02']),
      lottoPredictor: gameLog('Morning predictor: Lotto', ['2026-10-17 07:21:02', '2026-10-20 07:26:02']) };
    const inputs = admin.readAll(admin.resolveDirs({ dataDir }));
    const lotView = (nowIso, extra = {}) => admin.weekView({ jobs: LOT_JOBS, sched: { history: lotHistory, current: null, queue: [] }, slices: lotSlices,
      controlsView: admin.withHistory(admin.controlsOverview(inputs, report), admin.weekReading(inputs, report), admin.loadReadings(readingsDir)), tuning: t,
      live: { ...live, ...extra }, now: new Date(nowIso) });
    const running = { current: { key: 'lottoPredictor', name: 'Morning predictor: Lotto', startedAt: Z('2026-10-21T07:25:00Z') } };
    const lw = lotView('2026-10-21T08:00:00Z', running);
    const lwe = lw.tiles.weekend;
    ok(lw.weekend.saturday === '2026-10-17' && lwe.runs === 3 && lwe.expected === 4 && lwe.missing.map((e) => e.key).join() === 'nullControls'
      && lw.runs.map((r) => r.key).join() === 'predictor,hyperoptStatistics,predictor',
      `lottery games: the weekend still expects "the predictor" on Saturday and on Sunday, and has one line a day for it: ${lw.runs.map((r) => r.key).join()}`);
    const lsat = lw.runs[0];
    ok(lsat.job === 'Morning predictor: lottery games' && lsat.start === '2026-10-17T07:00:00Z' && lsat.end === '2026-10-17T08:51:00Z' && lsat.minutes === 110 && lsat.result === 'ok'
      && lsat.usual.median === 120 && lsat.usual.n === 5 && lsat.overUsual === false && lsat.gamesOf === 2 && lsat.gamesMade === 2 && lsat.open === false,
      `lottery games: a day's line runs from its first start to its last end, its minutes all its runs together, against the one job's earlier days: ${JSON.stringify(lsat.usual)}`);
    ok(lsat.games.map((g) => `${g.label}:${g.game}:${g.result}:${g.minutes}:${g.tries}`).join() === 'Keno:keno:ok:20:1,Lotto:lotto:ok:90:1'
      && JSON.stringify(lsat.warnings) === '[{"sig":"UserWarning (saving_lib.py)","n":2,"new":null}]', `lottery games: each game's run in the line, the warnings of both logs together: ${JSON.stringify(lsat.warnings)}`);
    const lsun = lw.runs[2];
    ok(lsun.result === '1 of 2 games exit 74' && lsun.minutes === 86 && lsun.games[0].tries === 2 && lsun.games[0].result === 'exit 74' && /^Keno: no data from the lottery API on retry 6 of 6$/.test(lsun.note)
      && lwe.ok === 2 && lwe.notOk.some((x) => x.key === 'predictor' && x.result === '1 of 2 games exit 74') && lsun.warnings === null,
      `lottery games: a game without data counts by its last try, and the day says how many games were not ok: ${lsun.result} / ${lsun.note}`);
    const since = lw.since.predictorRuns;
    ok(since.map((r) => r.result).join('|') === '1 of 2 games ran|ok|ok' && since[0].games[1].result === null && since[2].open === true && since[2].note === '1 of 2 games so far'
      && since[1].usual.n === 6 && since[1].warnings[0].n === 2 && since[1].warnings[0].new === false,
      `lottery games: a past day short of a game says so and is no usual duration; today's is open while its games are made: ${since.map((r) => r.result).join('|')}`);
    ok(lw.tiles.today.run.minutes === 24 && lw.tiles.today.run.open === true && lw.tiles.today.running.key === 'lottoPredictor' && lw.tiles.today.running.name === 'Morning predictor: Lotto'
      && lw.since.running.name === 'Morning predictor: Lotto', 'lottery games: today names the game being made');
    const lsat24 = lotView('2026-10-24T08:00:00Z', { current: { key: 'kenoPredictor', name: 'Morning predictor: Keno', startedAt: Z('2026-10-24T07:00:00Z') } });
    ok(lsat24.weekend.saturday === '2026-10-24' && lsat24.tiles.weekend.running.key === 'predictor' && !lsat24.tiles.weekend.missing.some((e) => e.key === 'predictor' && e.day === '2026-10-24')
      && lsat24.tiles.weekend.missing.some((e) => e.key === 'predictor' && e.day === '2026-10-25'),
      'lottery games: a game running on Saturday morning opens the weekend as the predictor running');
    const lot = admin.lotteryOf(LOT_JOBS);
    ok(admin.lotteryOf(TEST_JOBS) === null && lot.games.length === 2 && lot.keys.has('predictor') && lot.job.key === 'predictor'
      && admin.lotteryDays(lotHistory, lot).filter((h) => h.parts).length === 10 && !/NaN|undefined/.test(JSON.stringify(lw.runs)),
      'lottery games: a job list without the group is read as before; ten days, one entry each');
  }
  const weekRoute = (await requestAsync(app2, '/api/admin/week', ADMIN)).body;
  ok(weekRoute.since.council.healthy === true && weekRoute.since.council.since === '2026-10-20T20:16:00Z' && weekRoute.since.lock.held === true && weekRoute.matrix.games.length === 11,
    'week route: the live parts from the modules the server passes');
  const app4 = fakeApp();
  admin.install(app4, { dataDir, root: tmp, services: { status: () => Promise.reject(new Error('probe failed')) } });
  const w4 = (await requestAsync(app4, '/api/admin/week', ADMIN)).body;
  ok(w4.runs.length === 0 && w4.since.lock === null && w4.since.council.error === 'probe failed' && w4.since.signIns === null,
    'week route: without the job list there are no runs; what is not known here reads null, a failed probe says so');
  const app5 = fakeApp();
  admin.install(app5, { dataDir, root: tmp, services: { status: async () => [{ key: 'councilApi', name: 'Council API', status: 'stopped', healthy: false, summary: '', since: null, restarts: 2,
    lastExit: null, lastError: 'cannot open /root/sequencePredictor/log/council-api.log: ENOENT: no such file or directory, open \'/root/sequencePredictor/log/council-api.log\'' }] } });
  const w5 = (await requestAsync(app5, '/api/admin/week', ADMIN)).body;
  ok(w5.since.council.lastError === 'cannot open council-api.log: ENOENT: no such file or directory, open \'council-api.log\'',
    `week route: the Council's last error without the server's paths: ${w5.since.council.lastError}`);
  ok(w5.matrix.fewWindows === FEW && w5.matrix.games.find((g) => g.game === 'lotto').q0.band.modes.map((x) => x.mode).sort().join() === 'shuffled,synthetic',
    'week route: Q2\'s power rule (controlRules.json), and each Q0 band record\'s time for what a NullControls run wrote');
  const cm = w5.matrix.games.find((g) => g.game === 'crypto').q2;
  ok(cm.status === 'too few draws' && cm.fewWindows === true && cm.minWindows === FEW && w5.tiles.q2.aboveFewWindows === undefined,
    'week route: a Q2 cell on too few test windows reads too few draws, with the windows it was judged by');
}

// production's own files for phase P2, read-only: the week and the tuning gates with production's root (git read-only)
async function phaseTwoOnProduction() {
  const PROD_ROOT = '/root/sequencePredictor';
  if (!fs.existsSync(path.join(PROD_ROOT, 'config', 'scheduler.json'))) return;
  const jobs = require('../jobs');
  const sizes = [];
  for (const readingsAt of [path.join(PROD_ROOT, 'data', 'readings'), path.join(__dirname, '..', 'data', 'readings')]) {
    const prod = fakeApp();
    admin.install(prod, { root: PROD_ROOT, readingsDir: readingsAt, jobs: { JOBS: jobs.JOBS } });
    for (const url of ['/api/admin/week', '/api/admin/tuning', ...admin.GAMES.map((g) => `/api/admin/tuning/${g}`), '/api/admin/controls']) {
      const r = await requestAsync(prod, url, ADMIN);
      const text = JSON.stringify(r.body);
      sizes.push([url, text.length]);
      ok(r.statusCode === 200 && !/NaN|undefined/.test(text), `production ${url} (${fs.existsSync(readingsAt) ? 'with' : 'without'} readings): ${r.statusCode}`);
      // the week page carries each morning's run with its seven per-game parts since the predictor became one job a
      // game (16 Nov 2026): about 3.3 KB a morning, so a full week is near 50 KB. It gets 100 KB, the rest stay at 40 KB
      // 2026-12-23: the Controls overview carries a line per followed row; with every short verdict reopened it measured 40.7 KB
      // on production's record under the new rule, so it gets 60 KB
      const limit = url === '/api/admin/week' ? 100 : url === '/api/admin/controls' ? 60 : 40;
      ok(text.length < limit * 1024, `production ${url}: ${text.length} bytes, under ${limit} KB`);
    }
    const t = (await requestAsync(prod, '/api/admin/tuning', ADMIN)).body;
    ok(t.byTuner.reduce((s, x) => s + x.n, 0) === t.tiles.n && t.byGame.reduce((s, x) => s + x.n, 0) === t.tiles.n
      && t.byGame.reduce((s, x) => s + x.replaced, 0) === t.tiles.replaced, 'production: the tuning tiles count the rows of the cards');
    const w = (await requestAsync(prod, '/api/admin/week', ADMIN)).body;
    ok(w.tiles.weekend.runs === w.runs.length && w.tiles.weekend.ok === w.runs.filter((r) => r.result === 'ok').length && w.matrix.games.length === 11
      && w.tiles.tuners.n === t.tiles.n, 'production: the week\'s tiles count its runs and match the Tuning page');
    const kenoSince = jobs.JOBS.find((j) => j.key === 'kenoSubsetTuning').since;
    ok(w.weekend.saturday >= kenoSince || !w.tiles.weekend.missing.some((e) => e.key === 'kenoSubsetTuning'),
      `production: the keno step is no run missing from a weekend before it joined the chain (weekend of ${w.weekend.saturday})`);
  }
  const biggest = sizes.sort((a, b) => b[1] - a[1])[0];
  console.log(`admin.js phase P2 on production: ${sizes.length} views, the largest ${biggest[0]} at ${biggest[1]} bytes`);
}

// --- production's own files, read-only, when this checkout runs next to them --------------------------------
const PROD = '/root/sequencePredictor/data';
if (fs.existsSync(path.join(PROD, 'database', 'modelPerformance.json'))) {
  sameRanking(path.join(PROD, 'database'), admin.GAMES, 'production');
  const prod = fakeApp();
  admin.install(prod, { dataDir: PROD });
  const sizes = [];
  const urls = ['/api/admin/signals', '/api/admin/controls', '/api/admin/models', '/api/admin/phase-shift', '/api/admin/randomness']
    .concat(admin.GAMES.flatMap((g) => [`/api/admin/controls/${g}`, `/api/admin/models/${g}`, `/api/admin/models/${g}?scope=top`, `/api/admin/phase-shift/${g}`, `/api/admin/randomness/${g}`]));
  urls.forEach((url) => {
    const r = request(prod, url, ADMIN);
    if (r.statusCode === 404 && /randomness\/|phase-shift\//.test(url)) return;   // a game without that record
    const text = JSON.stringify(r.body);
    sizes.push([url, text.length]);
    ok(r.statusCode === 200 && !/NaN|undefined/.test(text), `production ${url}: ${r.statusCode}`);
    // the plan's target is ~20 KB a page; the limit leaves room for the records to grow (more rows, more weeks)
    // so a normal week's growth does not fail the suite - a jump past it means raw records leaked into a response
    // a game's model list grew with research step 1 (the memorise and sampled rows, first in production 9 Nov 2026:
    // keno's 32 rows became 80, 54 KB): those pages get 100 KB, the rest stay at 40 KB
    // a game's phase-shift page is one line per row too: keno's reached 87 rows and 42.8 KB on 3 Dec 2026 (about
    // 480 bytes a row, no raw records), so those pages got 60 KB. 2026-12-22: keno's stands at 49.6 KB with 569 of its
    // 696 trail steps filled, and each row and each step now carries the z's place among flat profiles (about 63 KB
    // with every trail full), so those pages get 80 KB
    const limit = /^\/api\/admin\/models\/[a-z]+(\?|$)/.test(url) ? 100 : /^\/api\/admin\/phase-shift\/[a-z]+$/.test(url) ? 80 : url === '/api/admin/controls' ? 60 : 40;
    ok(text.length < limit * 1024, `production ${url}: ${text.length} bytes, under ${limit} KB`);
  });
  console.log(`admin.js on production: the largest model page ${sizes.filter(([u]) => /\/models\//.test(u)).sort((x, y) => y[1] - x[1]).slice(0, 3).map(([u, n]) => `${u} ${n}`).join(', ')}`);
  const pc = request(prod, '/api/admin/controls', ADMIN).body;
  const games = pc.groups.flatMap((g) => g.games);
  const prodHeadline = games.filter((g) => g.q0.test && g.q0.inTile);
  ok(pc.tiles.q0.confirmed === prodHeadline.reduce((s, g) => s + g.q0.confirmed.length, 0) && pc.tiles.q0.under === prodHeadline.reduce((s, g) => s + g.q0.test.under, 0)
    && pc.tiles.q0.noTest.length + prodHeadline.length + pc.tiles.q0.payout.games.length === games.length
    && pc.tiles.fc.variants === games.reduce((s, g) => s + (g.fc ? g.fc.variants.length : 0), 0), 'production: the tiles count the rows of the cards');
  const pm = request(prod, '/api/admin/models', ADMIN).body;
  const report0 = rankings.loadReport(path.join(PROD, 'database'));
  // the users' five as /lottery picks them: server.js dayFiles' newest file, generateTable's old rule on its names
  const newestNames = (game) => {
    const dir = path.join(PROD, 'database', game);
    const files = fs.readdirSync(dir).filter((f) => f.endsWith('.json')).sort((a, b) => new Date(b.replace('.json', '')) - new Date(a.replace('.json', '')));
    return [...new Set((JSON.parse(fs.readFileSync(path.join(dir, files[0]), 'utf-8')).newPrediction || []).map((x) => x.name || 'not known'))];
  };
  ok(pm.games.every((g) => JSON.stringify(g.top) === JSON.stringify(oldTop(oldRankingFor(path.join(PROD, 'database'), g.game), newestNames(g.game))))
    // the month games are in the report since production's first month run (18 Nov 2026) and not on the admin pages (admin.js GAMES)
    && pm.games.length === Object.keys(report0.games).filter((g) => admin.GAMES.includes(g)).length, 'production: every game\'s top five is the five its newest day\'s table shows a user');
  const markets = require('../markets');
  // from 28 Dec 2026 a plan can wait (no book ahead of the market): row null, waits true (2026-12-23)
  const picked = (pick) => JSON.stringify([pick.model ? pick.model.name : null, !pick.model]);
  const said = (f) => JSON.stringify([f.row, f.waits]);
  const pickedPlan = picked(markets.pickPlan(markets.describeMarket(markets.loadMarket(path.join(PROD, 'markets'), 'crypto')), 'crypto'));
  const pickedWeek = picked(markets.pickWeek(markets.describeMarket(markets.loadMarket(path.join(PROD, 'markets'), 'sharesweek')), 'shares'));
  ok(said(pm.games.find((g) => g.game === 'crypto').follows) === pickedPlan && said(pm.games.find((g) => g.game === 'sharesweek').follows) === pickedWeek
    && pm.games.find((g) => g.game === 'lotto').follows === undefined, 'production: a market game names the row its users\' page follows');
  const biggest = sizes.sort((a, b) => b[1] - a[1])[0];
  console.log(`admin.js on production: ${sizes.length} views, the largest ${biggest[0]} at ${biggest[1]} bytes`);
}

// --- the same routes through express itself, when it can be loaded (NODE_PATH) --------------------------------
let express = null;
try { express = require('express'); } catch (e) { express = null; }
const cleanUp = () => { fs.rmSync(tmp, { recursive: true, force: true }); fs.rmSync(bare, { recursive: true, force: true }); };
function throughExpress() {
  if (!express) {
    cleanUp();
    console.log(`admin.js: ${checks} checks passed (express not installed here: the route checks ran on the stand-in)`);
    return Promise.resolve();
  }
  const real = express();
  real.use((req, res, next) => { const who = req.get('x-test-user'); req.user = who === 'admin' ? ADMIN : (who === 'user' ? USER : undefined); next(); });
  admin.install(real, { dataDir, root: tmp, jobs: { JOBS: TEST_JOBS } });
  return new Promise((resolve) => {
    const server = real.listen(0, '127.0.0.1', async () => {
      const base = `http://127.0.0.1:${server.address().port}`;
      try {
        const get = async (url, who) => { const r = await fetch(base + url, { headers: who ? { 'x-test-user': who } : {} }); return { status: r.status, body: await r.json() }; };
        ok((await get('/api/admin/models/lotto?scope=top', 'user')).status === 403, 'express: 403 for a user');
        ok((await get('/api/admin/models/lotto?scope=top')).status === 401, 'express: 401 without a session');
        const r = await get('/api/admin/models/lotto?scope=top', 'admin');
        ok(r.status === 200 && r.body.shown === 5, 'express: 200 for the administrator, the scope read from the query');
        ok((await get('/api/admin/controls/bingo', 'admin')).status === 404 && (await get('/api/admin/else', 'admin')).body.error === 'not found', 'express: the JSON 404s');
        const wk = await get('/api/admin/week', 'admin');
        const tg = await get('/api/admin/tuning/lotto', 'admin');
        ok(wk.status === 200 && wk.body.matrix.games.length === 11 && tg.status === 200 && tg.body.rows.length === 8 && (await get('/api/admin/tuning', 'user')).status === 403
          && (await get('/api/admin/tuning/bingo', 'admin')).status === 404, 'express: the routes that answer later, the guard and the 404 in front of them');
        console.log(`admin.js: ${checks} checks passed (express included)`);
      } catch (e) {
        console.error(e); process.exitCode = 1;
      } finally {
        server.close();
        cleanUp();
        resolve();
      }
    });
  });
}
phaseTwo().then(phaseTwoOnProduction).then(throughExpress).catch((e) => {
  console.error(e);
  process.exitCode = 1;
  cleanUp();
});
