// controls.js - reads the outputs of the control experiments for the admin
// pages and turns them into the numbers the pages show:
//
//   Q0  src/RowChance.py           -> modelPerformance.json, per game and per model "chance"
//       Since 27 Oct 2026 the daily report's row test: each ranked row on its
//       live draws against the fair draw (lottery, exact) or its own tickets
//       shuffled within blocks of 7 live days (markets), Holm over the card,
//       and a fixed-length verdict on new draws for a row that read p < 0.05.
//       NullControls.py            -> data/controls/results/<game>-<mode>.json
//       What the BEST of 8 untuned rows scores on 120 fair draws: the old band,
//       context only since 27 Oct 2026 (the Controls drawer) - it knows neither
//       a row's record length nor its own fair level, so nothing is labelled,
//       greyed or counted on it any more.
//   Q2  RandomnessDiscrimination.py -> data/controls/discrimination/<game>-w<N>.json
//       Whether a classifier suite separates real draw windows from fair
//       simulated ones better than the same suite separates two fair
//       histories. The controlled verdict next to the daily entropy tripwire
//       on the "Randomness watch" card.
//   FC  IrrelevantFeatureControl.py -> data/controls/features/<game>.json
//       Whether any meta-learner variant gives noise columns appended to its
//       table stable importance, and which base models matter more than
//       noise does. The "Meta-learner feature control" card.
//
// Pure functions over parsed records, so the rules are testable
// (test/controls.test.js); the readers swallow missing or broken files - the
// experiments are optional and a page must never fail because of them.
'use strict';

const fs = require('fs');
const path = require('path');

const MODES = ['synthetic', 'shuffled'];
// Q2's power rule: a record on fewer held-out windows than this reads "too few draws". One number, shared with
// RandomnessDiscrimination.py through controlRules.json (27 Oct 2026); admin.js takes it from here.
const FEW_WINDOWS = require('./controlRules.json').q2.few_windows;

function readJson(file) {
  try { return JSON.parse(fs.readFileSync(file, 'utf-8')); } catch (e) { return null; }
}

// --- Q0 ---------------------------------------------------------------------
// pick3's band counts digits in place since 22 Dec 2026 (NullControls.PICK3_METRIC), as the report's avg_hits and the
// row test do from that day. A pick3 record written before carries 'hits per draw' - the distinct digits shared,
// about 0.8 a draw against 0.3 - and is another scale: not read, so no band stands beside figures it was not measured
// in (a series break; the next NullControls run brings the band back).
const PICK3_METRIC = 'digits in place per draw';
function loadNullControls(dir, game) {
  const reports = {};
  MODES.forEach((mode) => {
    const record = readJson(path.join(dir, 'results', `${game}-${mode}.json`));
    const report = record && record.report;
    if (game === 'pick3' && report && report.metric !== PICK3_METRIC) return;
    if (report && typeof report.best_row_mean === 'number' && Number.isFinite(report.best_row_mean)) reports[mode] = report;
  });
  return reports;
}

// The band: the mean over control histories of the best row's score, plus two
// standard deviations across them, taken over whichever control is higher
// (shuffled usually is: the marginals survive there) - what the best of N
// worthless rows scores: the selection effect, shown as context next to the
// row tests (until 27 Oct 2026 a row at or below it was "within the band").
function nullBand(reports) {
  const modes = Object.keys(reports || {});
  if (!modes.length) return null;
  const per = {};
  let ceiling = -Infinity;
  let from = null;
  let generatedAt = '';
  modes.forEach((mode) => {
    const r = reports[mode];
    const best = Number(r.best_row_mean);
    if (!Number.isFinite(best)) return;
    const sd = Number(r.best_row_sd_across_seeds) || 0;
    const top = best + 2 * sd;
    per[mode] = {
      best, sd, ceiling: top,
      rows: r.rows_compared, seeds: Array.isArray(r.seeds) ? r.seeds.length : 0, days: r.days,
      random: r.random_baseline, generatedAt: r.generated_at || null,
      metric: r.metric || 'hits per draw',
    };
    if (top > ceiling) { ceiling = top; from = mode; }
    if (String(r.generated_at || '') > generatedAt) generatedAt = String(r.generated_at || '');
  });
  if (from === null) return null;
  return { ceiling, from, modes: per, metric: per[from].metric, generatedAt: generatedAt || null };
}

// The row tests of one game, as the daily report wrote them (src/RowChance.py, 27 Oct 2026): test, the game's summary
// (or, without one, error: why there is no test - a report from before, a game whose liveness could not be judged, a
// test that failed); rows, each model's block by name. Numbers that are not numbers read null, never NaN; a fresh state
// this reader does not know drops the fresh block rather than claim one. null without a ranking for the game.
const ALPHA = 0.05;
const VERDICT_ALPHA = 0.01;
const FRESH_STATES = ['running', 'stopped', 'confirmed', 'not confirmed'];
const date = (x) => (typeof x === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(x) ? x : null);
// The re-testable verdict (22 Dec 2026, src/RowChance.py): a fresh record also carries its attempt (of attempts), the
// attempt's level (alpha), the verdict's power at +edge hits per draw, the earlier verdicts (past: 'not confirmed', or a
// verdict on too few draws that was reopened), a follow-up started again at a series break (freshFrom, setAside: the
// draws before it), and for a market row the forward p beside the flag's and the verdict's block p. Each only when the
// report wrote it: a report from before reads as it did, an attempt-less record being a first attempt at 0.01.
function pastOf(x) {
  return { attempt: num(x.attempt), state: FRESH_STATES.includes(x.state) ? x.state : null, since: date(x.since), verdictAt: date(x.verdictAt),
    verdictLength: num(x.verdictLength), p: num(x.p), mean: num(x.mean), null: num(x.null), reopened: x.reopened === true };
}
function freshOf(f) {
  if (!f || typeof f !== 'object' || !FRESH_STATES.includes(f.state)) return null;
  const out = { state: f.state, since: date(f.since), flagDraws: num(f.flagDraws), flagP: num(f.flagP), flagMean: num(f.flagMean), flagNull: num(f.flagNull),
    verdictLength: num(f.verdictLength), draws: num(f.draws) || 0, last: date(f.last), verdictAt: date(f.verdictAt), decidedOn: date(f.decidedOn),
    p: num(f.p), mean: num(f.mean), null: num(f.null) };
  if (num(f.attempt) !== null) Object.assign(out, { attempt: num(f.attempt), attempts: num(f.attempts), alpha: num(f.alpha), power: num(f.power), edge: num(f.edge) });
  if (f.reopened === true) out.reopened = true;
  if (date(f.freshFrom)) Object.assign(out, { freshFrom: date(f.freshFrom), setAside: num(f.setAside) || 0 });
  const past = Array.isArray(f.past) ? f.past.filter((x) => x && typeof x === 'object').map(pastOf) : [];
  if (past.length) out.past = past;
  ['flagForwardP', 'forwardP', 'forwardDiff'].forEach((key) => { if (num(f[key]) !== null) out[key] = num(f[key]); });
  return out;
}
// A market row beside its block p (22 Dec 2026): the forward difference - its hits on its own day minus the same
// ticket's on the next days, which it cannot have seen - with its sign-flip p, the ticket's hits on the days before
// (seen) and after (unseen) and their gap, and the row against yesterday's outcome played today. Recorded, not used:
// the flag and the verdict stay on the block p. null on a lottery row and on a report from before.
function forwardOf(f) {
  if (!f || typeof f !== 'object' || num(f.p) === null) return null;
  const k = f.persistence && typeof f.persistence === 'object' ? f.persistence : {};
  return { diff: num(f.diff), p: num(f.p), days: num(f.days), seen: num(f.seen), unseen: num(f.unseen), gap: num(f.gap),
    persistence: { diff: num(k.diff), p: num(k.p), days: num(k.days) } };
}
function describeChance(info) {
  if (!info || !Array.isArray(info.models)) return null;
  const c = info.chance && typeof info.chance === 'object' ? info.chance : null;
  const error = !c ? 'not in this report - written before 27 Oct 2026, or its test failed' : (c.error ? String(c.error) : null);
  const test = c && !error ? {
    method: c.method === 'permutation' ? 'permutation' : 'exact', alpha: num(c.alpha) ?? ALPHA, verdictAlpha: num(c.verdictAlpha) ?? VERDICT_ALPHA,
    minDraws: num(c.minDraws), permutations: num(c.permutations), block: num(c.block), family: num(c.family) || 0, liveMax: num(c.liveMax) || 0,
    under: num(c.under) || 0, expected: num(c.expected) || 0, holds: num(c.holds) || 0, followed: num(c.followed) || 0, running: num(c.running) || 0,
    stopped: num(c.stopped) || 0, confirmed: num(c.confirmed) || 0, notConfirmed: num(c.notConfirmed) || 0,
    checkedThrough: date(c.checkedThrough), stored: typeof c.stored === 'string' ? c.stored : null,
  } : null;
  if (test && Array.isArray(c.verdictLevels)) {
    // the re-testable verdict's rule (22 Dec 2026): each attempt's level, the edge and the power a verdict's length is
    // set for, its shortest and longest; series: the day the game's hit scale changed (pick3: digits in place)
    Object.assign(test, { verdictLevels: c.verdictLevels.map(num).filter((x) => x !== null), edge: num(c.edge), powerWanted: num(c.powerWanted),
      minVerdict: num(c.minVerdict), maxVerdict: num(c.maxVerdict), series: date(c.series) });
    if (num(c.forward) !== null) Object.assign(test, { forward: num(c.forward), forwardUnder: num(c.forwardUnder) || 0 });
  }
  const rows = {};
  if (test) {
    info.models.forEach((m) => {
      const b = m && m.chance;
      if (!b || typeof b !== 'object') return;
      rows[m.name] = { draws: num(b.draws) || 0, notLive: num(b.notLive) || 0, mean: num(b.mean), null: num(b.null), nullSd: num(b.nullSd), p: num(b.p),
        pHolm: num(b.pHolm), inFamily: b.inFamily === true, last: date(b.last), fresh: freshOf(b.fresh) };
      const forward = forwardOf(b.forward);
      if (forward) rows[m.name].forward = forward;
      // the first draw of the row's current method (RowChance.SERIES_BREAKS): its flags and follow-ups read from there
      if (date(b.seriesBreak)) rows[m.name].seriesBreak = date(b.seriesBreak);
    });
  }
  return { test, error, rows };
}

// --- Q2 ---------------------------------------------------------------------
// The newest record for the game, whatever window it was run with.
function loadDiscrimination(dir, game) {
  const folder = path.join(dir, 'discrimination');
  let files;
  try { files = fs.readdirSync(folder); } catch (e) { return null; }
  const records = files
    .filter((f) => f.startsWith(`${game}-w`) && f.endsWith('.json'))
    .map((f) => readJson(path.join(folder, f)))
    .filter((r) => r && r.verdict && r.game === game);
  if (!records.length) return null;
  records.sort((a, b) => String(b.generated_at || '').localeCompare(String(a.generated_at || '')));
  return records[0];
}

// The statuses a record reads (admin.js q2Of, the readings' Q2 state): RandomnessDiscrimination.STATUSES.
const Q2_STATUSES = ['above', 'above band, not shuffled', 'within', 'cannot be decided', 'too few draws', 'failed'];
const Q2_LABELS = {
  above: 'ABOVE both controls',
  // not clearly above it is no proof that the order carries nothing (2026-12-28)
  'above band, not shuffled': 'above the band, not clearly above the shuffled control',
  within: 'within the null band',
  'cannot be decided': 'cannot be decided: no score could have passed the bound',
  'too few draws': 'too few draws',
  failed: 'failed: a comparison scored fewer than 2 seeds',
};
// rule 7 (2026-12-30): a run fails on fewer than 2 real seeds, fair histories or reorderings scored
const Q2_FAILED_7 = 'failed: fewer than 2 real seeds, fair histories or reorderings scored';
// rule 8 (2026-12-31): the null bound is a rank among the fair histories, which decides nothing under one-in - 1 of
// them (39 at 1 in 40) - so a run fails there on fewer real seeds than 2, fair histories than that or reorderings than 2
const Q2_RANK_ONE_IN = 40;
const q2Failed8 = (oneIn) => `failed: fewer than 2 real seeds, ${oneIn - 1} fair histories or 2 reorderings scored`;

// Evidence needs both: clearing the null band AND beating the shuffled history, otherwise the classifier is reading
// marginals a fair process reproduces anyway. A record written from 1 Nov 2026 on (verdict version 2) carries its
// status, computed by RandomnessDiscrimination.compute_verdict - read as it is, one source of truth. An older record
// (version 1: mean + 2 sd of 3 seeds, 5 for the markets, and the bare shuffled mean) has its status derived here from
// its flags, with one rule of version 2 applied to it too: too few draws under FEW_WINDOWS held-out windows, a property
// of the history and not of the run - so the 25 Oct 2026 eurodreams "above" on 150 windows reads "too few draws". A
// record without a window count falls back to its own flag, or to the band rule it was written under (0.8 or more).
// 2026-12-28: a score stops at 1, so a shuffled bound of 1 or more decides nothing - crypto's stood at 1.009 on 27 Dec
// and its record read "above band, not shuffled". A record written before that day has its status read so here too; one
// written since carries it (RandomnessDiscrimination.py, verdict version 5 for the market games).
// 2026-12-30, verdict version 7 (pipeline 4, every game): both bounds come from histories read exactly as the real one
// is. The real mean is over the seeds, as before; the null mean and sd are over M fair HISTORIES, each read over the
// same seeds, and the shuffled ones over M reorderings of the real draws - so nullSd and shuffledSd are another kind of
// spread than realSd, and the pages label them. grid: null on an older record, else the histories counted on each
// side, how many of them read at least as high as the real mean (an exact rank: the real history is one of M + 1) and
// the history means themselves, which stand where an older record has its per-seed values.
// 2026-12-31, verdict version 8 (pipeline 5, every game): the null bound is a rank. The real mean must be above all but
// `allowed` of the M fair histories' means (allowed 0 at 39 to 78 histories: above every one of them), so one fair
// history in `oneIn` (40) passes by luck whatever the spread of the means - exact, where rule 7's mean + k sd let 3.9%
// pass for 2.3% aimed at. threshold is then the fair history mean the real one must be above; it has no k and no
// standard error (bandK and thresholdSe are null) and nullMean / nullSd are context. rank: absent on an older record,
// else oneIn, allowed, p (the real history's rank as a share, (1 + above) / (M + 1)) and normal (rule 7's bound over
// the same means: context, never deciding). The shuffled bound is rule 7's, over R reorderings - their own count.
const boundOutOfReach = (status, shuffledBound) => status === 'above band, not shuffled' && num(shuffledBound) !== null && num(shuffledBound) >= 1;
const numbers = (x) => (Array.isArray(x) ? x.map(num).filter((v) => v !== null) : []);
function gridOf(record, v) {
  const scored = v.histories_scored && typeof v.histories_scored === 'object' ? v.histories_scored : {};
  const perHistory = { null: numbers(v.per_history_null), shuffled: numbers(v.per_history_shuffled) };
  // the histories counted: the verdict's own count, else the means it lists, else what the run asked for (from
  // pipeline 5 on the reorderings have their own number)
  const asked = (side) => num(side === 'shuffled' && record.reorderings !== undefined ? record.reorderings : record.histories);
  const counted = (side) => num(scored[side]) ?? (perHistory[side].length || asked(side));
  return { histories: { null: counted('null'), shuffled: counted('shuffled') },
    above: { null: num(v.null_histories_above), shuffled: num(v.shuffled_histories_above) }, perHistory };
}
// a whole number the record gives, never a guess: null when it is none
const whole = (x) => (Number.isInteger(num(x)) ? num(x) : null);
function rankOf(v) {
  const oneIn = whole(v.rank_one_in);
  return { oneIn: oneIn !== null && oneIn >= 2 ? oneIn : Q2_RANK_ONE_IN, allowed: whole(v.rank_allowed), p: num(v.null_rank_p), normal: num(v.null_threshold_normal) };
}
function describeDiscrimination(record) {
  const v = record.verdict;
  const version = num(v.version) || 1;
  const aboveBand = Boolean(v.above_null_band);
  const survivesMarginals = Boolean(v.survives_marginals_control);
  const windowsTest = num(v.windows_test !== undefined ? v.windows_test : (record.shape || {}).windows_test);   // older records carry it in shape only
  const threshold = num(v.null_threshold !== undefined ? v.null_threshold : v.null_threshold_2sd);
  // the windows the record was judged by: its own (version 2), else today's rule
  const fewWindows = num(v.few_windows) ?? FEW_WINDOWS;
  const rank = version >= 8 ? rankOf(v) : null;
  let status;
  if (version >= 2) {
    // a status this reader does not know is no reading: never a clean "within"
    status = Q2_STATUSES.includes(v.status) ? v.status : 'failed';
    if (boundOutOfReach(status, v.shuffled_threshold)) status = 'cannot be decided';
  } else {
    const tooFew = windowsTest !== null ? windowsTest < fewWindows
      : (v.too_few_draws === undefined ? (threshold !== null && threshold >= 0.8) : Boolean(v.too_few_draws));
    status = tooFew ? 'too few draws' : (aboveBand && survivesMarginals ? 'above' : (aboveBand ? 'above band, not shuffled' : 'within'));
  }
  return {
    status, version, evidence: status === 'above', aboveBand, survivesMarginals, tooFew: status === 'too few draws', failed: status === 'failed',
    windowsTest, fewWindows,
    real: num(v.real_max_of_suite_mean), realSd: num(v.real_max_of_suite_sd),
    nullMean: num(v.null_max_of_suite_mean), nullSd: num(v.null_max_of_suite_sd),
    shuffled: num(v.shuffled_max_of_suite_mean), shuffledSd: num(v.shuffled_max_of_suite_sd),
    // version 2: the threshold's standard error, k of each bound and the shuffled control's own bound (null before)
    threshold, thresholdSe: num(v.null_threshold_se), bandK: num(v.band_k), shuffledK: num(v.shuffled_k), shuffledThreshold: num(v.shuffled_threshold),
    window: record.window, repetitions: record.repetitions, draws: record.draws,
    quantum: Boolean(record.quantum), generatedAt: record.generated_at || null,
    label: status === 'failed' && rank ? q2Failed8(rank.oneIn) : status === 'failed' && version >= 7 ? Q2_FAILED_7 : Q2_LABELS[status],
    grid: version >= 7 ? gridOf(record, v) : null,
    // rule 8 only: a record of an older rule has no such key, and reads as it did
    ...(rank ? { rank } : {}),
    // the scale the means and bounds were worked out on (version 5: 'logit', given back as AUCs)
    scale: v.scale === 'logit' ? 'logit' : 'auc',
    direct: sizeClusterOf(record),
  };
}
// The direct test beside Q2 on a market game (RandomnessDiscrimination.size_cluster_test, 2026-12-28): whether the size
// of moves clusters from one day or week to the next. size: that correlation, less what a slow drift alone gives; sees:
// the size the test finds in 80% of histories this long. Known volatility clustering: a fact shown beside Q2, never a
// signal, and nothing about up or down. null on a lottery game and on a record from before.
function sizeClusterOf(record) {
  const tests = record && record.direct_tests && Array.isArray(record.direct_tests.tests) ? record.direct_tests.tests : [];
  const t = tests.find((x) => x && String(x.name).startsWith('size of moves'));
  if (!t || num(t.size) === null || num(t.p) === null) return null;
  return { clusters: t.clusters === true, size: num(t.size), p: num(t.p), sees: num(t.smallest_detected), alpha: num(t.alpha), draws: num(t.draws), block: num(t.block) };
}

// --- irrelevant-feature control ---------------------------------------------
// The served row each variant key stands for, in the words the History page
// uses for the rows themselves.
const VARIANT_LABELS = {
  logistic: 'MetaLearner (logistic)',
  gradient_boosting: 'MetaLearnerV2 (gradient boosting)',
  quantum_kernel: 'QuantumMetaLearner (quantum kernel)',
  quantum_vqc: 'QuantumVQC',
  classical_svm: 'ClassicalSVM (RBF control)',
};

function loadFeatureControl(dir, game) {
  const record = readJson(path.join(dir, 'features', `${game}.json`));
  return record && record.game === game && record.variants && typeof record.variants === 'object' ? record : null;
}

const num = (x) => {
  const v = Number(x);
  return x === null || x === undefined || !Number.isFinite(v) ? null : v;
};

// One row per variant; a variant that failed carries its error and nothing
// else. Missing numbers read as null, never as NaN in the page.
function describeFeatureControl(record) {
  const variants = Object.keys(record.variants || {}).map((key) => {
    const v = record.variants[key] || {};
    const noise = v.noise || {};
    const fitsNoise = Boolean(v.fits_noise);
    // "inconclusive" (FeatureControl.summarise, 14 Oct 2026): the noise ratio is exceeded but not the t limit;
    // an older record without the field is read by the same rule
    const ratio = num(noise.noise_to_real_ratio);
    const inconclusive = !fitsNoise && (v.inconclusive === undefined ? (ratio !== null && ratio > 0.1) : Boolean(v.inconclusive));
    return {
      key, label: VARIANT_LABELS[key] || key,
      error: v.error || null,
      fitsNoise, inconclusive, verdict: v.error ? 'failed' : (fitsNoise ? 'fits noise' : (inconclusive ? 'inconclusive' : 'noise ignored')),
      noiseShare: num(noise.share_of_train_importance), noiseRatio: num(noise.noise_to_real_ratio),
      noiseT: num(noise.train_t), band: num(noise.heldout_band),
      above: Array.isArray(v.real_above_noise_band) ? v.real_above_noise_band.map(String) : [],
      heldoutWithout: num(v.heldout_auc_without_noise), heldoutWith: num(v.heldout_auc_with_noise_mean),
      cost: num(v.heldout_cost_of_noise), seconds: num(v.seconds),
      realColumns: v.columns && typeof v.columns === 'object' ? Object.keys(v.columns).length : null,   // the base-model columns tested
      // a record written before the third verdict existed carries a rule without it; the tooltip gets the clause anyway
      rule: (v.rule || '') + (inconclusive && !/inconclusive/.test(v.rule || '') ? ' Inconclusive: the noise ratio is exceeded but the pooled noise importance is not two standard errors above zero - the repeats disagree, too few to say.' : ''),
    };
  });
  const table = record.table || {};
  return {
    game: record.game, generatedAt: record.generated_at || null,
    repeats: num(record.repeats), noiseColumns: num(record.noise_columns),
    tableDays: num(table.days), positional: Boolean(table.positional), behind: num(table.behind_file_by),
    lockboxDays: num(table.lockbox_days_withheld),
    variants, anyFitsNoise: variants.some((v) => v.fitsNoise),
  };
}

module.exports = { MODES, FEW_WINDOWS, Q2_STATUSES, FRESH_STATES, PICK3_METRIC, loadNullControls, nullBand, describeChance, loadDiscrimination, describeDiscrimination, boundOutOfReach,
  VARIANT_LABELS, loadFeatureControl, describeFeatureControl };
