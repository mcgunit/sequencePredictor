// The rules the admin pages apply to the control experiments (controls.js):
// Q0's row tests as the daily report writes them (27 Oct 2026, src/RowChance.py)
// with the old band read as context, the Q2 verdict on the "Randomness watch"
// card, the feature control. Fixtures are production-shaped records, written to
// a temp dir so the readers run too.
//   node test/controls.test.js
'use strict';
const assert = require('assert');
const fs = require('fs');
const os = require('os');
const path = require('path');
const controls = require('../controls');

let passed = 0;
function ok(condition, message) { assert.ok(condition, message); passed += 1; }

const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'controls-'));
fs.mkdirSync(path.join(dir, 'results'));
fs.mkdirSync(path.join(dir, 'discrimination'));
const write = (rel, obj) => fs.writeFileSync(path.join(dir, rel), JSON.stringify(obj));

// --- Q0 ---------------------------------------------------------------------
const synthetic = { rows_compared: 8, row_mean: 0.7809, best_row_mean: 0.8833, selection_gain: 0.1024,
  random_baseline: 0.7944, best_row_sd_across_seeds: 0.0507, game: 'lotto', mode: 'synthetic',
  seeds: [1, 2, 3], days: 120, generated_at: '2026-09-21T22:12:00' };
const shuffled = { rows_compared: 8, row_mean: 0.8208, best_row_mean: 0.9639, selection_gain: 0.1431,
  random_baseline: 0.7944, best_row_sd_across_seeds: 0.0192, game: 'lotto', mode: 'shuffled',
  seeds: [1, 2, 3], days: 120, generated_at: '2026-09-21T22:29:32' };
write('results/lotto-synthetic.json', { report: synthetic, per_seed: [] });
write('results/lotto-shuffled.json', { report: shuffled, per_seed: [] });
write('results/keno-synthetic.json', { report: { best_row_mean: null, rows_compared: 0 }, per_seed: [] });
fs.writeFileSync(path.join(dir, 'results', 'pick3-synthetic.json'), '{not json');

const lotto = controls.loadNullControls(dir, 'lotto');
ok(Object.keys(lotto).sort().join(',') === 'shuffled,synthetic', 'both controls of a game are read');
ok(Object.keys(controls.loadNullControls(dir, 'keno')).length === 0, 'a control that produced no score is not a control');
ok(Object.keys(controls.loadNullControls(dir, 'pick3')).length === 0, 'a broken file is ignored');
ok(Object.keys(controls.loadNullControls(dir, 'vikinglotto')).length === 0, 'a game never run has no controls');

const band = controls.nullBand(lotto);
ok(band.from === 'shuffled', 'the band comes from the higher control');
ok(Math.abs(band.ceiling - (0.9639 + 2 * 0.0192)) < 1e-9, 'ceiling = best row on nothing + 2 sd across seeds');
ok(Math.abs(band.modes.synthetic.ceiling - (0.8833 + 2 * 0.0507)) < 1e-9, 'each control keeps its own ceiling');
ok(band.generatedAt === '2026-09-21T22:29:32' && band.modes.shuffled.rows === 8 && band.modes.shuffled.seeds === 3, 'the band carries its provenance');
ok(band.metric === 'hits per draw', 'metric defaults to hits per draw for records written before the field existed');
ok(controls.nullBand({}) === null && controls.nullBand(null) === null, 'no controls, no band');
ok(controls.nullBand({ synthetic: { best_row_mean: 'n/a' } }) === null, 'a non-numeric best row is no band, not a crash');
write('results/eurodreams-synthetic.json', { report: { best_row_mean: 'n/a', rows_compared: 8 }, per_seed: [] });
ok(Object.keys(controls.loadNullControls(dir, 'eurodreams')).length === 0, 'a record with a non-numeric best row is not a control');
ok(controls.nullBand({ synthetic: { best_row_mean: 0.5, seeds: [1] } }).ceiling === 0.5, 'a single seed has no spread: the ceiling is the best row itself');

ok(controls.withinBand === undefined, 'the band labels nothing since 27 Oct 2026: no "within the band" rule is exported');

// The row tests (src/RowChance.py): the blocks of the 27 Oct 2026 report on a scratch clone of production, as written
const lottoChance = { method: 'exact', alpha: 0.05, verdictAlpha: 0.01, minDraws: 10, permutations: null, block: null, family: 27, liveMax: 75, under: 1,
  expected: 1.1, holds: 0, followed: 3, running: 3, stopped: 0, confirmed: 0, notConfirmed: 0, checkedThrough: '2026-10-25', stored: 'written' };
const autoencoder = { draws: 16, notLive: 0, mean: 1.1875, null: 0.8, nullSd: 0.196, p: 0.03892, inFamily: true, pHolm: 1.0, last: '2026-10-24',
  fresh: { since: '2026-10-18', flagDraws: 14, flagP: 0.01972, flagMean: 1.2857, flagNull: 0.8, verdictLength: 14, draws: 2, last: '2026-10-24', state: 'running',
    verdictAt: null, decidedOn: null, p: null, mean: 0.5, null: 0.8 } };
const markov = { draws: 74, notLive: 25, mean: 0.8919, null: 0.8541, nullSd: 0.0936, p: 0.3655, inFamily: true, pHolm: 1.0, last: '2026-10-24' };
const info = { metric: 'avg_hits', minDrawsForRanking: 10, chance: lottoChance,
  models: [{ name: 'Autoencoder Model', draws: 16, chance: autoencoder }, { name: 'Markov Model', draws: 99, chance: markov }, { name: 'New Model', draws: 2 },
    { name: 'Odd Model', draws: 30, chance: { ...markov, p: 'n/a', fresh: { ...autoencoder.fresh, state: 'maybe' } } }] };
const dc = controls.describeChance(info);
ok(dc.error === null && dc.test.family === 27 && dc.test.under === 1 && dc.test.expected === 1.1 && dc.test.method === 'exact' && dc.test.checkedThrough === '2026-10-25',
  `the game's summary as written: ${JSON.stringify(dc.test)}`);
ok(dc.rows['Autoencoder Model'].p === 0.03892 && dc.rows['Autoencoder Model'].fresh.state === 'running' && dc.rows['Autoencoder Model'].fresh.verdictLength === 14
  && dc.rows['Markov Model'].notLive === 25 && dc.rows['Markov Model'].fresh === null && dc.rows['New Model'] === undefined,
  'each row\'s block by name: its p, its live and not-live draws, a followed row\'s fresh record; a row without a block has none');
ok(dc.rows['Odd Model'].p === null && dc.rows['Odd Model'].fresh === null, 'a p that is not a number reads null, a fresh state this reader does not know drops the fresh record');
const before = controls.describeChance({ metric: 'avg_hits', models: [{ name: 'A Model', draws: 40 }] });
ok(before.test === null && before.error === 'not in this report - written before 27 Oct 2026, or its test failed' && Object.keys(before.rows).length === 0, 'a report from before 27 Oct 2026: no test, said why');
const unchecked = controls.describeChance({ metric: 'avg_hits', chance: { method: 'exact', error: 'liveness not checked: git failed', family: 0 },
  models: [{ name: 'A Model', draws: 40, chance: markov }] });
ok(unchecked.test === null && unchecked.error === 'liveness not checked: git failed' && Object.keys(unchecked.rows).length === 0,
  'a lottery game whose liveness could not be judged: no test, its reason, no row read as tested');
ok(controls.describeChance(null) === null && controls.FRESH_STATES.join() === 'running,stopped,confirmed,not confirmed', 'no ranking, nothing; the fresh states');

// The row test since 22 Dec 2026 (src/RowChance.py): what the report writes beside the fields above, read as written.
//   a fresh record's attempt (of attempts), its level, the verdict's power at +edge hits, the earlier verdicts (past),
//   a follow-up started again at a method change (freshFrom, setAside), a market row's forward p beside the block p of
//   its flag and of its verdict; a market row's forward block; a row's series break; the game's rule (verdictLevels,
//   edge, powerWanted, minVerdict, maxVerdict, series; forward and forwardUnder for a market)
const retested = { since: '2026-11-22', flagDraws: 31, flagP: 0.041, flagMean: 1.1, flagNull: 0.8, verdictLength: 104, draws: 104, last: '2026-12-19', state: 'not confirmed',
  verdictAt: '2026-12-19', decidedOn: '2026-12-20', p: 0.31, mean: 0.83, null: 0.8, attempt: 2, attempts: 3, alpha: 0.005, power: 0.3742, edge: 0.16,
  past: [{ attempt: 1, state: 'not confirmed', since: '2026-10-18', verdictAt: '2026-11-07', verdictLength: 10, p: 0.72, mean: 0.7, null: 0.8, reopened: true },
    { attempt: 1, state: 'not confirmed', since: '2026-10-18', verdictAt: '2026-11-18', verdictLength: 52, p: 'x', mean: 0.8, null: 0.8 }, null, 7] };
const restarted = { ...autoencoder.fresh, attempt: 1, attempts: 3, alpha: 0.01, power: 0.4437, edge: 0.18, reopened: true, freshFrom: '2026-12-25', seriesBreak: '2026-12-25', setAside: 16 };
const followerForward = { diff: 0.0212, p: 0.31, days: 67, seen: 0.736, unseen: 0.64, gap: 0.096, persistence: { diff: -0.05, p: 0.8, days: 67 } };
const marketInfo = { metric: 'avg_hits', minDrawsForRanking: 10,
  chance: { ...lottoChance, method: 'permutation', permutations: 20000, block: 7, verdictLevels: [0.01, 0.005, 0.0025, 'x'], edge: 0.2, powerWanted: 0.5, minVerdict: 52, maxVerdict: 156,
    series: null, forward: 6, forwardUnder: 2 },
  models: [{ name: 'Follower Model', draws: 68, chance: { ...markov, forward: followerForward,
    fresh: { ...retested, flagForwardP: 0.2, forwardP: 0.44, forwardDiff: -0.01 } } },
  { name: 'Plain Model', draws: 68, chance: { ...markov, forward: { diff: 0.1 } } },
  { name: 'Changed Model', draws: 68, chance: { ...markov, seriesBreak: '2026-12-25', fresh: restarted } }] };
const mc = controls.describeChance(marketInfo);
const followerFresh = mc.rows['Follower Model'].fresh;
ok(followerFresh.state === 'not confirmed' && followerFresh.attempt === 2 && followerFresh.attempts === 3 && followerFresh.alpha === 0.005 && followerFresh.power === 0.3742
  && followerFresh.edge === 0.16 && followerFresh.verdictLength === 104 && followerFresh.p === 0.31,
  `"not confirmed" is read with its draws, its attempt, its level and its power at the stated edge: ${JSON.stringify(followerFresh)}`);
ok(followerFresh.past.length === 2 && followerFresh.past[0].reopened === true && followerFresh.past[0].verdictLength === 10 && followerFresh.past[1].reopened === false
  && followerFresh.past[1].p === null && followerFresh.past[1].verdictAt === '2026-11-18',
  'the earlier verdicts: each with its length and figures, a short one marked reopened; what is no verdict is dropped, a p that is no number reads null');
ok(followerFresh.flagForwardP === 0.2 && followerFresh.forwardP === 0.44 && followerFresh.forwardDiff === -0.01, 'a market verdict keeps the forward p beside its block p, at the flag and at the verdict');
ok(JSON.stringify(mc.rows['Follower Model'].forward) === JSON.stringify({ diff: 0.0212, p: 0.31, days: 67, seen: 0.736, unseen: 0.64, gap: 0.096, persistence: { diff: -0.05, p: 0.8, days: 67 } })
  && mc.rows['Follower Model'].p === 0.3655 && mc.rows['Plain Model'].forward === undefined,
  'a market row\'s forward difference with the seen-minus-unseen gap, beside its block p; a block without a p is none');
const changed = mc.rows['Changed Model'];
ok(changed.seriesBreak === '2026-12-25' && changed.fresh.freshFrom === '2026-12-25' && changed.fresh.setAside === 16 && changed.fresh.reopened === true && changed.fresh.state === 'running'
  && changed.fresh.past === undefined && changed.fresh.forwardP === undefined,
  `a follow-up started again at a method change: the day and the draws set aside: ${JSON.stringify(changed.fresh)}`);
ok(JSON.stringify(mc.test.verdictLevels) === '[0.01,0.005,0.0025]' && mc.test.edge === 0.2 && mc.test.powerWanted === 0.5 && mc.test.minVerdict === 52 && mc.test.maxVerdict === 156
  && mc.test.series === null && mc.test.forward === 6 && mc.test.forwardUnder === 2,
  `the game's rule: each attempt's level, the edge and the power a verdict's length is set for, the forward days: ${JSON.stringify(mc.test)}`);
ok(controls.describeChance({ ...info, chance: { ...lottoChance, verdictLevels: [0.01, 0.005, 0.0025], series: '2026-12-22' } }).test.series === '2026-12-22'
  && controls.describeChance({ ...info, chance: { ...lottoChance, verdictLevels: [0.01], series: '22 Dec' } }).test.series === null
  && controls.describeChance({ ...info, chance: { ...lottoChance, verdictLevels: [0.01] } }).test.forward === undefined,
  'a game whose hit scale changed carries the date (pick3); a lottery game has no forward figures');
// a report from before 22 Dec 2026 reads as it did: no key is invented (an attempt-less record is a first attempt at 0.01)
ok(dc.test.verdictLevels === undefined && dc.test.series === undefined && dc.rows['Autoencoder Model'].forward === undefined && dc.rows['Autoencoder Model'].seriesBreak === undefined
  && JSON.stringify(Object.keys(dc.rows['Autoencoder Model'].fresh)) === JSON.stringify(['state', 'since', 'flagDraws', 'flagP', 'flagMean', 'flagNull', 'verdictLength', 'draws', 'last',
    'verdictAt', 'decidedOn', 'p', 'mean', 'null']),
  'a report from before 22 Dec 2026: the fresh record and the summary exactly as they were read');

// pick3's band (NullControls.py) counts digits in place since 22 Dec 2026: a record of that scale says so in its metric
// and is read; one from before counted the distinct digits shared (about 0.8 a draw against 0.3) and is not read, so no
// band stands beside figures it was not measured in. Every other game's record is read whatever its metric says.
const pickRecord = (metric) => ({ report: { rows_compared: 8, row_mean: 0.3, best_row_mean: 0.34, best_row_sd_across_seeds: 0.02, random_baseline: 0.3, seeds: [1, 2, 3], days: 120,
  generated_at: '2026-12-27T10:00:00', ...(metric ? { metric } : {}) }, per_seed: [] });
write('results/pick3-shuffled.json', pickRecord('hits per draw'));
ok(Object.keys(controls.loadNullControls(dir, 'pick3')).length === 0, 'pick3: a band record on the digits shared (hits per draw) is not read');
write('results/pick3-shuffled.json', pickRecord(null));
ok(Object.keys(controls.loadNullControls(dir, 'pick3')).length === 0, 'pick3: nor one that names no metric (written before the field existed)');
write('results/pick3-shuffled.json', pickRecord(controls.PICK3_METRIC));
const pickBand = controls.nullBand(controls.loadNullControls(dir, 'pick3'));
ok(controls.PICK3_METRIC === 'digits in place per draw' && pickBand.from === 'shuffled' && pickBand.metric === 'digits in place per draw' && Math.abs(pickBand.ceiling - 0.38) < 1e-9,
  `pick3: a record on digits in place is read, with its metric as the band's label: ${JSON.stringify(pickBand)}`);
ok(Object.keys(lotto).length === 2 && band.metric === 'hits per draw', 'every other game: read as before');
// NullControls.py writes that very text (PICK3_METRIC), so the reader and the writer cannot drift apart unseen
ok(new RegExp(`^PICK3_METRIC = "${controls.PICK3_METRIC}"$`, 'm').test(fs.readFileSync(path.join(__dirname, '..', 'NullControls.py'), 'utf-8')),
  'NullControls.py writes the metric the page reads');

// --- Q2 ---------------------------------------------------------------------
const verdict = (over) => Object.assign({
  metric: 'best AUC of the classifier suite, per repetition',
  real_max_of_suite_mean: 0.588, real_max_of_suite_sd: 0.0491,
  null_max_of_suite_mean: 0.5648, null_max_of_suite_sd: 0.0761,
  shuffled_max_of_suite_mean: 0.5817, shuffled_max_of_suite_sd: 0.0469,
  null_threshold_2sd: 0.7169, above_null_band: false, survives_marginals_control: true,
}, over);
write('discrimination/lotto-w10.json', { game: 'lotto', window: 10, draws: 1000, repetitions: 5, quantum: true,
  generated_at: '2026-09-21T22:12:00', verdict: verdict({}) });
write('discrimination/lotto-w20.json', { game: 'lotto', window: 20, draws: 1000, repetitions: 3, quantum: false,
  generated_at: '2026-09-28T04:00:00', verdict: verdict({ above_null_band: true, real_max_of_suite_mean: 0.74 }) });
write('discrimination/pick3-w10.json', { game: 'pick3', window: 10, generated_at: '2026-09-21T22:12:00',
  verdict: verdict({ real_max_of_suite_mean: 0.4955, above_null_band: false, survives_marginals_control: false }) });
fs.writeFileSync(path.join(dir, 'discrimination', 'keno-w10.json'), '{');

const newest = controls.loadDiscrimination(dir, 'lotto');
ok(newest && newest.window === 20, 'the newest record of a game wins, whatever its window');
ok(controls.loadDiscrimination(dir, 'keno') === null && controls.loadDiscrimination(dir, 'jokerplus') === null,
  'a broken or missing record is no record');
ok(controls.loadDiscrimination(path.join(dir, 'nowhere'), 'lotto') === null, 'a missing folder is no record');

const d20 = controls.describeDiscrimination(newest);
ok(d20.evidence && d20.aboveBand && d20.survivesMarginals && d20.status === 'above' && d20.label === 'ABOVE both controls', 'above band + beats shuffled = evidence');
ok(d20.real === 0.74 && d20.threshold === 0.7169 && d20.window === 20 && d20.quantum === false, 'the description carries the numbers');
const d10 = controls.describeDiscrimination(JSON.parse(fs.readFileSync(path.join(dir, 'discrimination', 'lotto-w10.json'))));
ok(!d10.evidence && d10.label === 'within the null band', 'inside the band is no evidence, whatever the shuffled control says');
const dpick3 = controls.describeDiscrimination(controls.loadDiscrimination(dir, 'pick3'));
ok(!dpick3.evidence && !dpick3.survivesMarginals && dpick3.label === 'within the null band', 'pick3: below everything');
const dMarginals = controls.describeDiscrimination({ game: 'x', verdict: verdict({ above_null_band: true, survives_marginals_control: false }) });
ok(!dMarginals.evidence && dMarginals.aboveBand && dMarginals.label.includes('shuffled control'),
  'above the band but not the shuffled history is marginals, not time - said so');
// too few draws (14 Oct 2026): the flag from RandomnessDiscrimination.compute_verdict, else the same rule on the band
const dTooFew = controls.describeDiscrimination({ game: 'x', verdict: verdict({ above_null_band: true, survives_marginals_control: true, real_max_of_suite_mean: 0.93, null_threshold_2sd: 0.9724, too_few_draws: true, windows_test: 106 }) });
ok(!dTooFew.evidence && dTooFew.tooFew && dTooFew.windowsTest === 106 && dTooFew.label === 'too few draws',
  'an underpowered record is no evidence even above both controls, and says why');
const dOldTooFew = controls.describeDiscrimination({ game: 'x', shape: { windows_test: 148 }, verdict: verdict({ above_null_band: false, null_threshold_2sd: 0.8934 }) });
ok(dOldTooFew.tooFew && dOldTooFew.label === 'too few draws' && dOldTooFew.windowsTest === 148, 'an older record without the flag is read by the windows rule, its window count from its shape');
ok(controls.describeDiscrimination({ game: 'x', verdict: verdict({ null_threshold_2sd: 0.8934 }) }).windowsTest === null, 'no shape, no window count');
ok(!controls.describeDiscrimination({ game: 'x', verdict: verdict({ null_threshold_2sd: 0.7515 }) }).tooFew, 'a band under 0.8 is powered');
ok(controls.describeDiscrimination({ game: 'x', verdict: verdict({ null_threshold_2sd: 0.7515, too_few_draws: true }) }).tooFew
  && !controls.describeDiscrimination({ game: 'x', verdict: verdict({ null_threshold_2sd: 0.8934, too_few_draws: false }) }).tooFew,
  'an older record without a window count keeps its own flag');

// Q2's power rule from 27 Oct 2026: one number, shared with RandomnessDiscrimination.py through controlRules.json, and
// applied to the older (version 1) records too where their window count is known - a property of the history
const RULES = require('../controlRules.json');
ok(controls.FEW_WINDOWS === RULES.q2.few_windows && Number.isInteger(controls.FEW_WINDOWS) && controls.FEW_WINDOWS > 0, 'the power rule is controlRules.json\'s');
// the 25 Oct 2026 eurodreams record: version 1 read it "above" (0.704 against 0.687, 3 seeds) on 150 test windows
const eurodreams25 = { game: 'eurodreams', window: 10, draws: 1000, repetitions: 3, shape: { windows_train: 452, windows_test: 150, features: 40 },
  verdict: verdict({ real_max_of_suite_mean: 0.7042, real_max_of_suite_sd: 0.147, null_max_of_suite_mean: 0.5535, null_max_of_suite_sd: 0.0668,
    shuffled_max_of_suite_mean: 0.6948, null_threshold_2sd: 0.687, above_null_band: true, survives_marginals_control: true, too_few_draws: false, windows_test: 150 }) };
const de = controls.describeDiscrimination(eurodreams25);
ok(de.status === 'too few draws' && de.tooFew && !de.evidence && de.version === 1 && de.fewWindows === controls.FEW_WINDOWS && de.threshold === 0.687 && de.thresholdSe === null,
  `a version-1 "above" on 150 test windows reads too few draws: ${JSON.stringify([de.status, de.fewWindows])}`);
const v1 = (over) => controls.describeDiscrimination({ game: 'x', shape: { windows_test: 496 }, verdict: verdict(over) });
ok(v1({ above_null_band: true, survives_marginals_control: true, too_few_draws: false }).status === 'above' && v1({}).status === 'within'
  && v1({ above_null_band: true, survives_marginals_control: false }).status === 'above band, not shuffled'
  && v1({ above_null_band: true, survives_marginals_control: true, too_few_draws: true }).status === 'above',
  'a version-1 record on enough windows keeps what its flags said; the windows decide too few, not its old flag');
ok(v1({}).version === 1 && v1({}).bandK === null && v1({}).shuffledThreshold === null, 'a version-1 record has none of the version-2 numbers');
// the edge, as compute_verdict draws it: FEW_WINDOWS test windows are enough, one fewer is too few
const atEdge = (windows) => controls.describeDiscrimination({ game: 'x', shape: { windows_test: windows }, verdict: verdict({ above_null_band: true, survives_marginals_control: true }) }).status;
ok(atEdge(controls.FEW_WINDOWS) === 'above' && atEdge(controls.FEW_WINDOWS - 1) === 'too few draws', `${controls.FEW_WINDOWS} test windows are enough, ${controls.FEW_WINDOWS - 1} are too few`);
// a version-2 record (1 Nov 2026 on) carries its own status and the numbers it was read from: read as they are
const v2 = (over) => ({ version: 2, status: 'within', metric: 'best AUC of the classifier suite, per repetition',
  real_max_of_suite_mean: 0.567, real_max_of_suite_sd: 0.05, null_max_of_suite_mean: 0.576, null_max_of_suite_sd: 0.044,
  shuffled_max_of_suite_mean: 0.588, shuffled_max_of_suite_sd: 0.059, seeds_scored: { real: 20, null: 20, shuffled: 20 }, band_coverage: 0.97725,
  band_k: 2.193, shuffled_k: 2.193, null_threshold: 0.6725, null_threshold_se: 0.0185, shuffled_threshold: 0.7174,
  above_null_band: false, survives_marginals_control: false, too_few_draws: false, few_windows: 250, windows_test: 496, ...over });
const dv2 = controls.describeDiscrimination({ game: 'lotto', window: 10, repetitions: 20, shape: { windows_test: 496 }, verdict: v2({}) });
ok(dv2.status === 'within' && dv2.version === 2 && dv2.threshold === 0.6725 && dv2.thresholdSe === 0.0185 && dv2.bandK === 2.193 && dv2.shuffledK === 2.193
  && dv2.shuffledThreshold === 0.7174 && dv2.fewWindows === 250 && dv2.label === 'within the null band',
  `version 2: the threshold from null_threshold, its error, k and the shuffled bound pass through: ${JSON.stringify(dv2)}`);
const crypto2 = controls.describeDiscrimination({ game: 'crypto', verdict: v2({ status: 'above', real_max_of_suite_mean: 0.938, above_null_band: true, survives_marginals_control: true }) });
ok(crypto2.status === 'above' && crypto2.evidence && crypto2.label === 'ABOVE both controls', 'version 2: above both controls');
ok(controls.describeDiscrimination({ game: 'x', verdict: v2({ status: 'within', above_null_band: true, survives_marginals_control: true }) }).status === 'within',
  'version 2: the record\'s status is the one source, the flags are not read again');
const failed = controls.describeDiscrimination({ game: 'x', verdict: v2({ status: 'failed', real_max_of_suite_mean: null, null_threshold: null, null_threshold_se: null, band_k: null }) });
ok(failed.status === 'failed' && failed.failed && !failed.tooFew && !failed.evidence && failed.threshold === null && failed.real === null && /^failed/.test(failed.label),
  'version 2: a run where a comparison scored fewer than 2 seeds reads failed, never within');
ok(controls.describeDiscrimination({ game: 'x', verdict: v2({ status: 'something new' }) }).status === 'failed', 'a status this reader does not know is no reading');
ok(controls.describeDiscrimination({ game: 'x', verdict: v2({ status: 'too few draws', few_windows: 500, too_few_draws: true }) }).fewWindows === 500
  && controls.describeDiscrimination({ game: 'x', verdict: v2({ status: 'too few draws', few_windows: 500 }) }).tooFew,
  'version 2: the windows the record was judged by are its own, not today\'s');
ok(controls.Q2_STATUSES.every((s) => typeof s === 'string') && controls.Q2_STATUSES.length === 6 && controls.Q2_STATUSES.includes('failed') && controls.Q2_STATUSES.includes('cannot be decided'),
  'six statuses, failed and cannot be decided among them');
// 2026-12-28: a score stops at 1, so a shuffled bound of 1 or more decides nothing. Crypto's record of 27 Dec 2026, as stored
const crypto4 = (over) => controls.describeDiscrimination({ game: 'crypto', window: 10, verdict: v2({ version: 4, status: 'above band, not shuffled', real_max_of_suite_mean: 0.921, null_threshold: 0.6754,
  shuffled_threshold: 1.0088, above_null_band: true, survives_marginals_control: false, ...over }) });
ok(crypto4({}).status === 'cannot be decided' && !crypto4({}).evidence && crypto4({}).version === 4 && /no score could have passed/.test(crypto4({}).label), 'a stored record whose bound was out of reach is read as undecided');
ok(crypto4({ shuffled_threshold: 0.984 }).status === 'above band, not shuffled' && /not clearly above the shuffled/.test(crypto4({ shuffled_threshold: 0.984 }).label)
  && crypto4({ shuffled_threshold: 1.0088, status: 'within' }).status === 'within' && crypto4({ status: 'too few draws' }).status === 'too few draws', 'only that status, and only a bound out of reach');
const crypto5 = controls.describeDiscrimination({ game: 'crypto', window: 10, direct_tests: { version: 1, tests: [{ name: 'size of moves, one step to the next', size: 0.0913, p: 0.00025, smallest_detected: 0.0636, alpha: 0.01, clusters: true, draws: 1000, block: 50 }], family: 'holm' },
  verdict: v2({ version: 5, status: 'cannot be decided', scale: 'logit', shuffled_threshold: 0.999 }) });
ok(crypto5.status === 'cannot be decided' && crypto5.scale === 'logit' && crypto5.direct.clusters === true && crypto5.direct.size === 0.0913 && crypto5.direct.sees === 0.0636 && crypto5.direct.block === 50,
  `version 5: its status as written, the logit scale, the direct test beside it: ${JSON.stringify(crypto5.direct)}`);
ok(crypto4({}).direct === null && crypto4({}).scale === 'auc' && controls.describeDiscrimination({ game: 'lotto', direct_tests: { tests: 'x' }, verdict: v2({}) }).direct === null, 'no direct test on a record without one');

// verdict version 7 (pipeline 4, 2026-12-30): both bounds from histories read as the real one is. The real mean is over
// the seeds; the null and shuffled means and sds are over M history means, which stand where an older record has its
// per-seed values. Hand-made records in the contract's shape (test/q2rule7.js): 20 seeds, 12 histories.
{
  const rule7 = require('./q2rule7');
  const lotto7 = controls.describeDiscrimination(rule7.lottery());
  ok(lotto7.status === 'within' && lotto7.version === 7 && lotto7.scale === 'auc' && lotto7.real === 0.5686 && lotto7.threshold === 0.6276 && lotto7.thresholdSe === 0.0085
    && lotto7.shuffledThreshold === 0.6369 && lotto7.bandK === 2.347 && lotto7.shuffledK === 2.347 && lotto7.repetitions === 20 && lotto7.label === 'within the null band' && !lotto7.evidence,
    `version 7, a lottery game: its status and bounds as written: ${JSON.stringify([lotto7.status, lotto7.real, lotto7.threshold, lotto7.shuffledThreshold])}`);
  ok(JSON.stringify(lotto7.grid.histories) === '{"null":12,"shuffled":12}' && JSON.stringify(lotto7.grid.above) === '{"null":11,"shuffled":9}'
    && lotto7.grid.perHistory.null.length === 12 && lotto7.grid.perHistory.shuffled.length === 12 && lotto7.grid.perHistory.null[0] === 0.5898,
    `version 7: the histories counted, the real history's rank among them and the history means: ${JSON.stringify(lotto7.grid.above)}`);
  ok(lotto7.nullSd === 0.0147 && lotto7.realSd === 0.0426 && lotto7.nullMean === 0.593, 'version 7: the null spread is the histories\', the real spread the seeds\' - both pass through, the pages label them');
  const crypto7 = controls.describeDiscrimination(rule7.market());
  ok(crypto7.status === 'above' && crypto7.evidence && crypto7.version === 7 && crypto7.scale === 'logit' && crypto7.threshold === 0.8414 && crypto7.shuffledThreshold === 0.9106
    && crypto7.grid.above.null === 0 && crypto7.grid.histories.null === 12 && crypto7.direct.clusters === true && crypto7.label === 'ABOVE both controls',
    'version 7, a market game: the logit scale given back as AUCs, the direct test beside it');
  const failed7 = controls.describeDiscrimination(rule7.failed());
  ok(failed7.status === 'failed' && failed7.failed && failed7.threshold === null && failed7.grid.histories.null === 1 && failed7.grid.above.null === null
    && failed7.label === 'failed: fewer than 2 real seeds, fair histories or reorderings scored' && /fewer than 2 seeds$/.test(failed.label),
    `version 7: a run fails on too few histories too, and says so; an older failed record keeps its words: ${failed7.label}`);
  // the count falls back on the means listed, then on what the run asked for; a broken list reads as none
  const bare = rule7.lottery({ histories_scored: undefined });
  const none = rule7.lottery({ histories_scored: undefined, per_history_null: 5, per_history_shuffled: undefined, null_histories_above: 'x' });
  ok(controls.describeDiscrimination(bare).grid.histories.null === 12 && controls.describeDiscrimination(none).grid.histories.null === rule7.HISTORIES
    && controls.describeDiscrimination(none).grid.perHistory.null.length === 0 && controls.describeDiscrimination(none).grid.above.null === null,
    'version 7: a record without the count or the list still reads');
  ok(controls.describeDiscrimination(rule7.lottery({ status: 'cannot be decided', undecidable: true })).status === 'cannot be decided'
    && controls.describeDiscrimination(rule7.lottery({ status: 'too few draws', too_few_draws: true })).tooFew, 'version 7: the other statuses mean what they did');
  // older records: no grid, and nothing else moves (the per-seed values are theirs)
  ok(dv2.grid === null && crypto5.grid === null && crypto4({}).grid === null && d20.grid === null && failed.grid === null, 'a record of an older rule has no histories');
  // review, 2026-12-30: the rule just before (version 6) stays without histories whatever its record holds, and the two
  // controls keep their own counts - a reordering that could not be built leaves fewer of them than fair histories
  ok(controls.describeDiscrimination({ game: 'lotto', window: 10, pipeline: 3, histories: 20, verdict: v2({ version: 6, per_history_null: [0.6, 0.61], histories_scored: { null: 2, shuffled: 2 } }) }).grid === null,
    'version 6 is read as it was: no histories');
  const uneven = controls.describeDiscrimination(rule7.lottery({ histories_scored: { null: 12, shuffled: 9 }, per_history_shuffled: rule7.lottery().verdict.per_history_shuffled.slice(0, 9) }));
  ok(uneven.grid.histories.null === 12 && uneven.grid.histories.shuffled === 9 && uneven.grid.perHistory.shuffled.length === 9 && uneven.grid.perHistory.null.length === 12,
    `version 7: each control keeps its own count of histories: ${JSON.stringify(uneven.grid.histories)}`);
  // the pages: the null and shuffled values of a version-7 record are history means and are labelled so; the real
  // spread (over seeds) and the null spread (over histories) are never written as the same kind
  const page = (name) => fs.readFileSync(path.join(__dirname, '..', 'web', 'src', 'pages', 'admin', name), 'utf-8');
  const drawer = page('ControlsDrawer.tsx');
  ok(/q\.perHistory\?\.null/.test(drawer) && /q\.perHistory\?\.shuffled/.test(drawer) && /history means/.test(drawer) && /means per reordering/.test(drawer), 'the drawer draws the history means and names them');
  ok(/the real mean over \$\{many\(realSeeds, 'seed', 'seeds'\)\}/.test(drawer) && /the mean of \$\{fairText\}, each read over the same seeds/.test(drawer)
    && /the mean of \$\{reorderedText\} of the real \$\{units\(d\.unit\)\}, each read over the same seeds/.test(drawer), 'the drawer says what the three numbers are');
  ok(/of \{fairText\} read at least as high as the real \{units\(d\.unit\)\}/.test(drawer) && /above\.null/.test(drawer), 'the drawer writes the rank as one line');
  // review, 2026-12-30, each seen on a record the real compute_verdict wrote. A game with too few draws whose run scored no
  // fair history has no rank (the status stays "too few draws"): the line read "— of 0 fair histories read at least as
  // high". A history counts when one of its seeds scored, so "each read over the same seeds" is not so when fits failed:
  // the fewest seeds scored in one history (seedsScored.null / .shuffled) is then said. And one history is "1 fair history".
  ok(/\{grid && above && above\.null !== null && q\.status !== 'failed' \? \(/.test(drawer) && /\{above\.null \?\? DASH\} of \{fairText\} read at least as high/.test(drawer)
    && /\$\{above\.shuffled\} of \$\{reorderedText\} of the real \$\{units\(d\.unit\)\} did/.test(drawer), 'the drawer writes no rank line without a rank, and each rank with its own control');
  ok(/const thin = grid && q\.status !== 'failed' && \(fewer\(scored\?\.null\) \|\| fewer\(scored\?\.shuffled\)\);/.test(drawer) && /\{thin \? \(/.test(drawer)
    && /Not every history was read over all \{readOn\} seeds/.test(drawer) && /const readOn = ranked \? \(scored\?\.real \?\? q\.seeds\) : q\.seeds;/.test(drawer), 'the drawer says so when a history was read on fewer seeds than the run has');
  ok(/const fair = q\.historiesScored\?\.null \?\? q\.histories;/.test(drawer) && /const reordered = q\.historiesScored\?\.shuffled \?\? null;/.test(drawer)
    && /historiesScored: has\(x\.historiesScored\) \? \{ null: opt\(o\(x\.historiesScored\)\.null\), shuffled: opt\(o\(x\.historiesScored\)\.shuffled\) \} : null,/
      .test(fs.readFileSync(path.join(__dirname, '..', 'web', 'src', 'api.ts'), 'utf-8')), 'the drawer counts the fair histories and the reorderings each from its own count, and the web reader takes both');
  ok(/d\.q2\.histories === 1 \? 'history' : 'histories'/.test(page('RandomnessPage.tsx')), 'the Randomness drawer writes one fair history in the singular');
  ok(/\{grid \? <small>\{l\.over\}<\/small> : null\}/.test(drawer) && /over \$\{many\(realSeeds, 'seed', 'seeds'\)\}/.test(drawer) && /over \$\{many\(fair, 'history', 'histories'\)\}/.test(drawer),
    'the drawer: each lane says what its spread is across');
  const controlsPage = page('ControlsPage.tsx');
  // 2026-12-31: rule 8 is the current rule in the help; rule 7 stands under "Older records" with what its bound was
  ok(/Rule 7 \(30 Dec 2026\): bounds from\s+histories, the threshold the mean of the fair histories&apos; means \+ k sd/.test(controlsPage)
    && /a history that is high by luck stays high: a run of weeks is not independent\s+evidence/.test(controlsPage), 'the Controls page: rule 7 and the caveat on runs of weeks, behind the help');
  ok(/historiesText\(q\.rule, q\.histories\)/.test(controlsPage) && /q2FailedText\(q\.rule\)/.test(controlsPage) && /historiesText\(q\.rule, q\.histories\)/.test(page('WeekPage.tsx'))
    && /historiesText\(g\.q2\.rule, g\.q2\.histories\)/.test(page('RandomnessPage.tsx')) && /fair \$\{d\.q2\.histories === 1 \? 'history' : 'histories'\}, each read over the same seeds: mean/.test(page('RandomnessPage.tsx')),
    'the card, the week cell and the Randomness watch name the fair histories beside the seeds');
  ok(!/random(?!ness)/i.test(drawer.slice(drawer.indexOf('export function Q2Section'), drawer.indexOf('const many ='))), 'the drawer\'s Q2 section never calls the draws random');
}

// verdict version 8 (pipeline 5, 2026-12-31): the null bound is a rank among the fair histories. The threshold is the
// fair history mean the real one must be above (the highest of 39), with no k and no standard error; the deciding
// number is how many fair histories read at or above the real mean, against how many may. Hand-made records in the
// contract's shape (test/q2rule7.js, rule8): 20 seeds, 39 fair histories, 20 reorderings.
{
  const rule7 = require('./q2rule7');
  const rule8 = rule7.rule8;
  const lotto8 = controls.describeDiscrimination(rule8.lottery());
  ok(lotto8.status === 'within' && lotto8.version === 8 && lotto8.scale === 'auc' && lotto8.real === 0.6204 && lotto8.threshold === 0.6296 && lotto8.thresholdSe === null && lotto8.bandK === null
    && lotto8.shuffledThreshold === 0.6242 && lotto8.shuffledK === 2.193 && lotto8.repetitions === 20 && lotto8.label === 'within the null band' && !lotto8.evidence && !lotto8.aboveBand,
    `version 8, a lottery game within: the rank bound as written, no k and no error of its own: ${JSON.stringify([lotto8.status, lotto8.real, lotto8.threshold, lotto8.thresholdSe, lotto8.bandK])}`);
  ok(JSON.stringify(lotto8.rank) === '{"oneIn":40,"allowed":0,"p":0.075,"normal":0.6305}' && JSON.stringify(lotto8.grid.histories) === '{"null":39,"shuffled":20}'
    && JSON.stringify(lotto8.grid.above) === '{"null":2,"shuffled":0}' && lotto8.grid.perHistory.null.length === 39 && lotto8.grid.perHistory.shuffled.length === 20
    && lotto8.nullMean === 0.5959 && lotto8.nullSd === 0.0165,
    `version 8: the rank (2 of 39 at or above, none allowed, 3 of 40), the reorderings' own count, rule 7's bound as context: ${JSON.stringify(lotto8.rank)}`);
  const crypto8 = controls.describeDiscrimination(rule8.market());
  ok(crypto8.status === 'above' && crypto8.evidence && crypto8.version === 8 && crypto8.scale === 'logit' && crypto8.threshold === 0.8386 && crypto8.shuffledThreshold === 0.9008
    && crypto8.grid.above.null === 0 && crypto8.rank.allowed === 0 && crypto8.rank.p === 0.025 && crypto8.direct.clusters === true && crypto8.label === 'ABOVE both controls',
    'version 8, a market above: no fair history reads as high, the logit scale and the direct test as before');
  // 38 fair histories scored: one too few for a rank at 1 in 40
  const failed8 = controls.describeDiscrimination(rule8.failed());
  ok(failed8.status === 'failed' && failed8.failed && failed8.threshold === null && failed8.grid.histories.null === 38 && failed8.grid.histories.shuffled === 20 && failed8.rank.allowed === null
    && failed8.rank.p === null && failed8.rank.normal === null && failed8.label === 'failed: fewer than 2 real seeds, 39 fair histories or 2 reorderings scored',
    `version 8: a run fails under 39 fair histories, and says so: ${failed8.label}`);
  ok(controls.describeDiscrimination(rule7.failed()).label === 'failed: fewer than 2 real seeds, fair histories or reorderings scored', 'a failed rule-7 run keeps its own words');
  // from 79 fair histories on one of them may read above; the level the record was read at is its own
  const two = controls.describeDiscrimination(rule8.lottery({ status: 'above', histories_scored: { null: 79, shuffled: 20 }, rank_allowed: 1, null_histories_above: 1, null_rank_p: 0.025, above_null_band: true,
    survives_marginals_control: true }));
  ok(two.rank.allowed === 1 && two.grid.above.null === 1 && two.grid.histories.null === 79 && two.status === 'above', `version 8: above all but 1 of 79: ${JSON.stringify(two.rank)}`);
  const small = controls.describeDiscrimination(rule8.failed({ rank_one_in: 4, histories_scored: { null: 2, shuffled: 20 } }));
  ok(small.rank.oneIn === 4 && small.label === 'failed: fewer than 2 real seeds, 3 fair histories or 2 reorderings scored'
    && controls.describeDiscrimination(rule8.failed({ rank_one_in: undefined })).rank.oneIn === 40 && controls.describeDiscrimination(rule8.failed({ rank_one_in: 'x' })).rank.oneIn === 40,
    `version 8: the level is the record's own, 1 in 40 when it names none: ${small.label}`);
  // the counts fall back on the means listed, then on what the run asked for - the reorderings on their own number
  const bare8 = controls.describeDiscrimination(rule8.lottery({ histories_scored: undefined, per_history_null: undefined, per_history_shuffled: 7, null_histories_above: 'x', rank_allowed: 0.5, null_rank_p: null }));
  ok(bare8.grid.histories.null === rule8.HISTORIES && bare8.grid.histories.shuffled === rule8.REORDERINGS && bare8.grid.above.null === null && bare8.rank.allowed === null && bare8.rank.p === null,
    `version 8: a record without the counts or the lists still reads, and a rank that is no whole number is none: ${JSON.stringify([bare8.grid.histories, bare8.rank])}`);
  ok(controls.describeDiscrimination(rule8.lottery({ status: 'cannot be decided', undecidable: true })).status === 'cannot be decided'
    && controls.describeDiscrimination(rule8.lottery({ status: 'too few draws', too_few_draws: true })).tooFew
    && controls.describeDiscrimination(rule8.market({ status: 'above band, not shuffled', shuffled_threshold: 1.004 })).status === 'cannot be decided', 'version 8: the other statuses mean what they did');
  // a record of rule 7 or older has no rank, in the reader's own output too
  ok(!('rank' in controls.describeDiscrimination(rule7.lottery())) && !('rank' in controls.describeDiscrimination(rule7.failed())) && !('rank' in dv2) && !('rank' in crypto5) && !('rank' in d20),
    'a record of rule 7 or older has no rank');
  // the pages: the rank line decides, the threshold has no "mean + k sd" and no ±, and the words are the rule's
  const page = (name) => fs.readFileSync(path.join(__dirname, '..', 'web', 'src', 'pages', 'admin', name), 'utf-8');
  const web = (rel) => fs.readFileSync(path.join(__dirname, '..', 'web', 'src', rel), 'utf-8');
  const drawer = page('ControlsDrawer.tsx');
  ok(/const ranked = q\.rule >= 8;/.test(drawer) && /\{ranked\s+\? `\(\$\{rankBound\}\)`\s+: grid/.test(drawer)
    && /highest of \$\{fairText\}, each read over the same seeds: \$\{byLuck\}/.test(drawer) && /1 fair history in \$\{oneIn\} passes it by luck/.test(drawer)
    && /`no rank: \$\{fairText\} scored\$\{fair === null \|\| fair < oneIn - 1 \? `, it needs \$\{oneIn - 1\}` : ''\}`/.test(drawer),
    'the drawer: under rule 8 the threshold is said as the highest fair history, with what passes it by luck');
  ok(/at or above the real one\{rankVerdict\}/.test(drawer) && /q\.aboveBand \? ': passes' : ': within'/.test(drawer) && /\{above\.null\} of \{fairText\}/.test(drawer)
    && /\$\{above\.shuffled\} of \$\{reorderedText\} at or above/.test(drawer) && /\(\$\{q\.rankAllowed\} allowed\)/.test(drawer),
    'the drawer: the rank line is the deciding one - how many fair histories at or above the real one, and whether that passes');
  ok(/Failed: fewer than 2 real seeds, \$\{oneIn - 1\} fair histories or 2 reorderings scored/.test(drawer) && /so there is no bound - the run's log says why/.test(drawer)
    && /ranked && q\.shuffledThreshold === null\s+\? `Shuffled control: no bound/.test(drawer) && /ranked && \(l\.mean === null \|\| l\.sd === null\) \? fixed\(l\.mean\)/.test(drawer)
    && !/thresholdNormal/.test(drawer.replace(/\/\/.*$/gm, '')), 'the drawer: a failed rule-8 run in its own words, no ± without a spread, and rule 7\'s bound is not shown');
  const controlsPage = page('ControlsPage.tsx');
  ok(/the highest mean among the 39 fair histories read over the same seeds\. The real history must score above every one of them/.test(controlsPage)
    && /1 fair history in 40 passes the first tick by luck: exact by construction, not an estimate; how many pass\s+both ticks is at most that/.test(controlsPage)
    && /the faint tick is their bound, the mean of the 20\s+reorderings&apos; means \+ k sd \(2\.19 at 20\) plus two of its standard errors/.test(controlsPage)
    && /a history that is high by luck stays high: a run of weeks is not independent\s+evidence/.test(controlsPage), 'the Controls help: rule 8 first, its false alarms exact, the reorderings\' bound as it was, the caveat kept');
  ok(/Failed: fewer than 2 real seeds, 39 fair histories or 2 reorderings scored, so there is no bound\./.test(controlsPage)
    && /Older records: this is rule 8, every game from the first run after 31 Dec 2026 on\. Rule 7 \(30 Dec 2026\): bounds from/.test(controlsPage)
    && /Before it the real mean over the seeds was held against\s+the bound for a single run/.test(controlsPage) && !/how many pass both ticks is not measured/.test(controlsPage),
    'the Controls help: what failed means under rule 8, and the older rules after it');
  ok(/games\.every\(\(g\) => \(g\.q2\?\.rule \?\? 1\) >= 8\) \? \[\] : \[\{ mark: 'se', label: '± its error' \}\]/.test(controlsPage), 'the Q2 card: no "± its error" in the legend once every record is a rank');
  const bits = page('bits.tsx');
  ok(/export const Q2_RANK_ONE_IN = 40;/.test(bits) && /`failed: under 2 real seeds, \$\{Q2_RANK_ONE_IN - 1\} fair histories or 2 reorderings scored`/.test(bits)
    && /`above all but \$\{allowed\} of the \$\{histories \?\? DASH\} fair histories` : `above every one of the \$\{histories \?\? DASH\} fair histories`/.test(bits),
    'the shared words: failed under rule 8, and the rule itself (above every one, or all but N)');
  const randomness = page('RandomnessPage.tsx');
  ok(/d\.q2\.rule >= 8 \? \(/.test(randomness) && /the real history must score \$\{q2RankRule\(d\.q2\.histories, d\.q2\.rankAllowed\)\} read over the same seeds: \$\{d\.q2\.fairAbove \?\? DASH\} at or above/.test(randomness)
    && /\(no rank: \$\{d\.q2\.histories \?\? DASH\} fair \$\{d\.q2\.histories === 1 \? 'history' : 'histories'\} scored\)/.test(randomness), 'the Randomness drawer says the rank rule where an older record has its mean + k sd');
  ok(/rule 8, 31 Dec 2026: under 2\s+real seeds, 39 fair histories or 2 reorderings/.test(page('WeekPage.tsx')), 'This week\'s help names what failed means under rule 8');
  ok(/8: ' \(rank among fair histories\)'/.test(web('components/admin/Streak.tsx')) && /7: ' \(bounds from histories\)'/.test(web('components/admin/Streak.tsx'))
    && /\$\{RULE_NAMES\[r\.now\] \?\? ''\}/.test(web('components/admin/Streak.tsx')), 'the rule-change note names rule 8 as rule 7 is named');
  const api = web('api.ts');
  ok(/reorderings: opt\(r\.reorderings\),/.test(api) && /fairAbove: opt\(r\.fairAbove\),/.test(api) && /rankAllowed: opt\(r\.rankAllowed\),/.test(api) && /rankOneIn: opt\(r\.rankOneIn\),/.test(api)
    && /rankP: opt\(x\.rankP\), thresholdNormal: opt\(x\.thresholdNormal\),/.test(api), 'the web reader takes the rule-8 fields');
  ok(!/random(?!ness)/i.test(drawer.slice(drawer.indexOf('export function Q2Section'), drawer.indexOf('const many ='))), 'the drawer\'s Q2 section still never calls the draws random');
}

// every page that shows Q2's status says why a record right of its threshold is still no result: beside "0.92 vs 0.68" the
// bare status read as a contradiction, and the This week tile counted the game under "of 11 above" without naming it
for (const [page, says] of [['ControlsPage.tsx', /no score could have passed the bound/], ['ControlsDrawer.tsx', /no draws could have passed it/],
  ['WeekPage.tsx', /q2Undecided\.length \?[^]*cannot be decided: the bound is out of reach/], ['RandomnessPage.tsx', /no score could have passed the bound/]]) {
  ok(says.test(fs.readFileSync(path.join(__dirname, '..', 'web', 'src', 'pages', 'admin', page), 'utf-8')), `${page}: 'cannot be decided' comes with its reason`);
}

// --- irrelevant-feature control ---------------------------------------------
fs.mkdirSync(path.join(dir, 'features'));
const variant = (over) => Object.assign({
  repeats: 3, noise_columns: 3,
  noise: { train_importance_mean: 0.001, train_importance_sd: 0.0005, train_t: 3.2, share_of_train_importance: 0.03,
    noise_to_real_ratio: 0.04, heldout_importance_mean: 0.0002, heldout_importance_sd: 0.001, heldout_band: 0.0022 },
  columns: {}, real_above_noise_band: ['Markov Model', 'XGBoost Model'],
  heldout_auc_without_noise: 0.6123, heldout_auc_with_noise_mean: 0.6101, heldout_cost_of_noise: 0.0022,
  fits_noise: false, rule: 'the rule', seconds: 12.3,
}, over);
write('features/lotto.json', { game: 'lotto', generated_at: '2026-10-04T12:00:00', repeats: 3, noise_columns: 3,
  table: { days: 275, positional: false, behind_file_by: 1, lockbox_days_withheld: 25 },
  variants: {
    logistic: variant({}),
    gradient_boosting: variant({ fits_noise: true, real_above_noise_band: [],
      noise: { share_of_train_importance: 0.31, train_t: 5.5, heldout_band: 0.01 } }),
    quantum_vqc: { error: 'boom', seconds: 1 },
  } });
write('features/keno.json', { game: 'lotto', variants: {} });
fs.writeFileSync(path.join(dir, 'features', 'pick3.json'), '{');

const fc = controls.loadFeatureControl(dir, 'lotto');
ok(fc && fc.game === 'lotto', 'the feature-control record loads');
ok(controls.loadFeatureControl(dir, 'keno') === null && controls.loadFeatureControl(dir, 'pick3') === null
  && controls.loadFeatureControl(dir, 'jokerplus') === null && controls.loadFeatureControl(path.join(dir, 'nowhere'), 'lotto') === null,
  'a record naming another game, a broken file, no file or no folder is no record');
const fd = controls.describeFeatureControl(fc);
const fdv = (over) => controls.describeFeatureControl({ game: 'x', variants: { logistic: variant(over) } }).variants[0];
ok(fdv({ inconclusive: true, verdict: 'inconclusive', noise: { noise_to_real_ratio: 0.6, train_t: 1.1 } }).verdict === 'inconclusive'
   && fdv({ inconclusive: true, verdict: 'inconclusive' }).inconclusive && !fdv({ inconclusive: true }).fitsNoise,
  'a variant the script marks inconclusive reads inconclusive');
ok(fdv({ noise: { noise_to_real_ratio: 0.6, train_t: 1.1 }, rule: 'old rule' }).rule.includes('Inconclusive: the noise ratio is exceeded') && !fdv({ rule: 'old rule' }).rule.includes('Inconclusive')
   && fdv({ noise: { noise_to_real_ratio: 0.6, train_t: 1.1 } }).verdict === 'inconclusive' && fdv({}).verdict === 'noise ignored'
   && fdv({ fits_noise: true, inconclusive: false }).verdict === 'fits noise' && !fdv({ fits_noise: true }).inconclusive,
  'an older record without the field is read by the ratio rule; fits noise wins over inconclusive');
ok(fd.variants.length === 3 && fd.tableDays === 275 && fd.behind === 1 && fd.lockboxDays === 25 && fd.generatedAt === '2026-10-04T12:00:00' && fd.repeats === 3,
  'the description carries the table, the lockbox count and every variant');
const lg = fd.variants.find((v) => v.key === 'logistic');
const gb = fd.variants.find((v) => v.key === 'gradient_boosting');
const vq = fd.variants.find((v) => v.key === 'quantum_vqc');
ok(lg.label === 'MetaLearner (logistic)' && !lg.fitsNoise && lg.verdict === 'noise ignored' && lg.above.length === 2
  && lg.heldoutWithout === 0.6123 && lg.heldoutWith === 0.6101 && lg.noiseShare === 0.03 && lg.noiseRatio === 0.04 && lg.rule === 'the rule',
  'a variant that ignores noise reads as such, with its base models above the band and its numbers');
ok(gb.fitsNoise && gb.verdict === 'fits noise' && gb.noiseShare === 0.31 && gb.noiseT === 5.5 && gb.above.length === 0 && fd.anyFitsNoise,
  'a variant that fits noise is flagged, and the game with it');
ok(vq.error === 'boom' && vq.verdict === 'failed' && !vq.fitsNoise && vq.noiseShare === null && vq.above.length === 0,
  'a failed variant reads as failed, with no numbers');
const partial = controls.describeFeatureControl({ game: 'x', variants: { classical_svm: { fits_noise: false } } });
ok(partial.variants[0].label === 'ClassicalSVM (RBF control)' && partial.variants[0].noiseShare === null
  && partial.variants[0].heldoutWithout === null && partial.variants[0].above.length === 0 && !partial.anyFitsNoise
  && partial.tableDays === null, 'a record missing its numbers describes without throwing, with nulls');
ok(Object.keys(controls.VARIANT_LABELS).join(',') === 'logistic,gradient_boosting,quantum_kernel,quantum_vqc,classical_svm',
  'every served variant has a label');

fs.rmSync(dir, { recursive: true, force: true });
console.log(`controls.js: ${passed} checks passed`);
