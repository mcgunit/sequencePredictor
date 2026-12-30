// Hand-made Q2 records of verdict version 7 (pipeline 4, decided 2026-12-30), in the shape of the record contract:
// both bounds from histories read as the real one is. The real leg is n seeds; the null leg M fair histories and the
// shuffled leg M reorderings of the real draws, each read over the same n seeds, so the verdict carries
// per_history_null / per_history_shuffled (the M history means) where an older one has per_seed_null /
// per_seed_shuffled, with histories_scored and the real history's rank among them (null_histories_above). The two
// grids are stored compactly under "runs" (no page reads them). Here n = 20 seeds and M = 12 histories, so a page that
// writes one count for the other shows.
//   lottery(over)  lotto, the AUC scale, "within": 11 of the 12 fair histories read at least as high
//   market(over)   crypto, the logit scale given back as AUCs, "above": no fair history and no reordering reads as high
//   failed(over)   lotto, one fair history scored (on 3 of its seeds): no band
// over: keys laid over the verdict. Shared by the tests of every page that shows Q2.
'use strict';

const MODELS = ['logistic', 'rbf_svm', 'random_forest', 'gradient_boosting', 'small_nn', 'quantum_kernel', 'quantum_vqc'];
const SEEDS = Array.from({ length: 20 }, (_, i) => 2026520001 + i);
const HISTORIES = 12;
const list = (x) => (Array.isArray(x) ? x : []);   // a test may lay a broken list over the verdict
// a compact grid: M lists of n lists with one AUC per model; `empty` puts null where a fit failed
function grid(offset, means, empty = () => false) {
  let errors = 0;
  const auc = means.map((mean, m) => SEEDS.map((_, s) => MODELS.map((__, k) => {
    if (empty(m, s)) { errors += 1; return null; }
    return Number((k === (m + s) % MODELS.length ? mean : 0.5 + (mean - 0.5) * 0.4).toFixed(4));
  })));
  return { grid: true, models: MODELS, history_seeds: means.map((_, m) => SEEDS[0] + offset + m), auc, errors };
}
const realRuns = (scores) => scores.map((score, s) => Object.fromEntries(MODELS.map((name, k) => [name,
  { auc: k === s % MODELS.length ? score : Number((0.5 + (score - 0.5) * 0.4).toFixed(4)), balanced_accuracy: 0.5, seconds: 0.3 }])));

const RULE = 'a seed is read on its best 0.5 + |AUC - 0.5| over the suite; above = the real mean over the seeds above the bound for one more fair history read over the same '
  + 'seeds (the mean of the fair histories\' means + k sd, k from the history count) and above the same bound from reorderings of the real draws, plus 2 standard errors of that bound';
const POWER_RULE = 'too few draws under 250 held-out windows at stride 1, both classes together - 25 windows that share no draw';

function record(game, at, features, verdict, direct = null) {
  return {
    game, window: 10, draws: 1000, repetitions: SEEDS.length, seeds: SEEDS, histories: HISTORIES, quantum: true, pipeline: 4, generated_at: at,
    runs: { real_vs_synthetic: realRuns(list(verdict.per_seed_real)), synthetic_vs_synthetic: grid(1000, list(verdict.per_history_null)), shuffled_vs_synthetic: grid(0, list(verdict.per_history_shuffled)) },
    shape: { windows_train: 1486, windows_test: 496, features, windows_purged: 18, windows_fitted: 1468, independent_windows_test: 49.6 },
    verdict, direct_tests: direct,
  };
}
const common = { version: 7, pipeline: 4, metric: 'best 0.5 + |AUC - 0.5| of the classifier suite, per repetition', band_coverage: 0.97725, shuffled_margin_se: 2.0,
  undecidable: false, too_few_draws: false, few_windows: 250, windows_test: 496, independent_windows_test: 49.6, few_independent_windows: 25.0, rule: RULE, power_rule: POWER_RULE };

const lottery = (over = {}, at = '2027-01-03T08:19:18') => record('lotto', at, 48, {
  ...common, status: 'within', scale: 'auc',
  real_max_of_suite_mean: 0.5686, real_max_of_suite_sd: 0.0426, null_max_of_suite_mean: 0.593, null_max_of_suite_sd: 0.0147,
  shuffled_max_of_suite_mean: 0.5793, shuffled_max_of_suite_sd: 0.0164,
  seeds_scored: { real: 20, null: 20, shuffled: 20 }, histories_scored: { null: 12, shuffled: 12 }, seeds_inverted: { real: 0, null: 71, shuffled: 77 },
  band_k: 2.347, shuffled_k: 2.347, null_threshold: 0.6276, null_threshold_se: 0.0085,
  shuffled_threshold: 0.6369, shuffled_threshold_plain: 0.6179, shuffled_threshold_se: 0.0095,
  per_seed_real: [0.501, 0.5499, 0.6117, 0.5992, 0.5936, 0.5013, 0.529, 0.5508, 0.6189, 0.6283, 0.5856, 0.6134, 0.5861, 0.5469, 0.5521, 0.5382, 0.5847, 0.5018, 0.5468, 0.6335],
  per_history_null: [0.5898, 0.5908, 0.5794, 0.5978, 0.6132, 0.611, 0.6009, 0.5978, 0.565, 0.5733, 0.5907, 0.606],
  per_history_shuffled: [0.5767, 0.5575, 0.5755, 0.5935, 0.5654, 0.5751, 0.5872, 0.5503, 0.5965, 0.5758, 0.6048, 0.5936],
  null_histories_above: 11, shuffled_histories_above: 9, above_null_band: false, survives_marginals_control: false,
  smallest_detected: { measured: '2026-12-30', share: 0.8, suite: 'full', frequency: { smallest: 1.75, unit: '5 numbers this many times as likely per pick' },
    serial: { smallest: 0.25, unit: 'this share of the draws keep 2 numbers of the draw before' } },
  ...over,
});

// the logit scale of version 5: every mean and bound worked out there and given back as an AUC
const market = (over = {}, at = '2027-01-03T10:56:55') => record('crypto', at, 65, {
  ...common, status: 'above', scale: 'logit',
  real_max_of_suite_mean: 0.9726, real_max_of_suite_sd: 0.048, null_max_of_suite_mean: 0.8051, null_max_of_suite_sd: 0.017,
  shuffled_max_of_suite_mean: 0.8313, shuffled_max_of_suite_sd: 0.0276,
  seeds_scored: { real: 20, null: 20, shuffled: 20 }, histories_scored: { null: 12, shuffled: 12 }, seeds_inverted: { real: 0, null: 70, shuffled: 86 },
  band_k: 2.347, shuffled_k: 2.347, null_threshold: 0.8414, null_threshold_se: 0.0082,
  shuffled_threshold: 0.9106, shuffled_threshold_plain: 0.8891, shuffled_threshold_se: 0.0118,
  per_seed_real: [0.9827, 0.9379, 0.9995, 0.9782, 0.9985, 0.9446, 0.9995, 0.9266, 0.8685, 0.8998, 0.8827, 0.9908, 0.9552, 0.925, 0.8918, 0.9995, 0.9449, 0.9559, 0.8467, 0.8959],
  per_history_null: [0.8003, 0.8121, 0.8214, 0.8039, 0.8052, 0.8042, 0.8265, 0.8207, 0.7895, 0.7827, 0.7704, 0.8186],
  per_history_shuffled: [0.8325, 0.8488, 0.8074, 0.8029, 0.817, 0.8391, 0.8435, 0.8452, 0.7841, 0.8099, 0.8333, 0.8902],
  null_histories_above: 0, shuffled_histories_above: 0, above_null_band: true, survives_marginals_control: true, smallest_detected: null,
  ...over,
}, { version: 1, family: 'holm', tests: [{ name: 'size of moves, one step to the next', size: 0.0913, p: 0.00025, smallest_detected: 0.0636, alpha: 0.01, clusters: true, draws: 1000, block: 50 }] });

// one fair history scored, and that on 3 of its 20 seeds: no spread across histories, so no band
function failed(over = {}) {
  const rec = lottery({ status: 'failed', real_max_of_suite_mean: null, real_max_of_suite_sd: null, null_max_of_suite_mean: null, null_max_of_suite_sd: null,
    shuffled_max_of_suite_mean: null, shuffled_max_of_suite_sd: null, seeds_scored: { real: 20, null: 3, shuffled: 20 }, histories_scored: { null: 1, shuffled: 12 },
    band_k: null, shuffled_k: null, null_threshold: null, null_threshold_se: null, shuffled_threshold: null, shuffled_threshold_plain: null, shuffled_threshold_se: null,
    per_history_null: [0.57], null_histories_above: null, shuffled_histories_above: null, ...over });
  rec.runs.synthetic_vs_synthetic = grid(1000, Array.from({ length: HISTORIES }, () => 0.57), (m, s) => m > 0 || s > 2);
  return rec;
}

module.exports = { lottery, market, failed, SEEDS, HISTORIES, MODELS };
