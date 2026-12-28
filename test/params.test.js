'use strict';
// Admin › Parameters (params.js): which card every bestParams key lands on, the view's shape on stand-in files, and -
// read-only - every key of the checkout's own bestParams_<game>.json files accounted for exactly once (a card, the
// shared card, the tuners' records, "stored but not read" or "not assigned"), with nothing left unassigned.
//   node test/params.test.js
const assert = require('assert');
const fs = require('fs');
const os = require('os');
const path = require('path');
const params = require('../params');

let checks = 0;
const ok = (cond, msg) => { assert.ok(cond, msg); checks += 1; };
const rowOf = (key) => { const f = params.familyOf(key); return f ? f.rows[0] : null; };

// --- the longest prefix wins, exact keys and switches first ---------------------------------------------------------
ok(rowOf('markovAlpha') === 'Markov Model', 'markovAlpha: Markov');
ok(rowOf('markovTransitionMode') === 'Markov Model', 'markovTransitionMode: Markov (HyperoptStatistics tunes it with the Markov row)');
ok(rowOf('markovMcAlpha') === 'MarkovMonteCarlo Model', 'markovMc*: MarkovMonteCarlo, not Markov');
ok(rowOf('markovBayesianAlpha') === 'MarkovBayesian Model', 'markovBayesian*');
ok(rowOf('markovBayesianEnhancedAlpha') === 'MarkovBayesianEnhanched Model', 'markovBayesianEnhanced*: the Enhanced row');
ok(rowOf('usevMarkovBayesianEnhanced') === 'MarkovBayesianEnhanched Model', 'the Enhanced row\'s switch');
ok(rowOf('xgBoostEstimators') === 'XGBoost Model' && rowOf('xgBoostMlEstimators') === 'XGBoostMultiLabel Model', 'xgBoost vs xgBoostMl');
ok(rowOf('useBoost') === 'XGBoost Model', 'useBoost is the XGBoost row\'s switch');
ok(rowOf('catBoostMlBorderCount') === 'CatBoostMultiLabel Model' && rowOf('memoriseCatBoost') === 'CatBoost Model', 'CatBoost keys');
ok(rowOf('metaLearnerSubsetMode') === 'MetaLearner Model' && rowOf('metaLearnerV2SubsetMode') === 'MetaLearnerV2 Model', 'metaLearner vs V2');
ok(rowOf('quantumKernel_C') === 'QuantumMetaLearner Model' && rowOf('quantumVqc_epochs') === 'QuantumVQC Model', 'quantum keys');
ok(rowOf('batchSize') === 'LSTM Base Model' && rowOf('labelSmoothing') === 'LSTM Base Model', 'bare DL keys: the LSTM card');
ok(rowOf('transformer_batchSize') === 'Transformer Model' && rowOf('unifiedLstmGruTcn_gruUnits') === 'UnifiedLstmGruTcn Model', 'prefixed DL keys');
ok(rowOf('unifiedLstmTcn_tcnUnits') === 'UnifiedLstmTcn Model', 'unifiedLstmTcn_ is not unifiedLstmGruTcn_');
ok(rowOf('regimeHmmFeatures') === 'Regime HMM Model' && rowOf('garchDist') === 'GARCH Model', 'market rows');
ok(rowOf('rlTicketEpochs') === 'RL Ticket Model' && rowOf('rlPositionSitOut') === 'RL Position Model', 'the two RL rows');
ok(rowOf('use_7') === 'KenoSubsetTuning', 'keno sub-selection switches');
ok(rowOf('somethingNew') === null, 'an unknown key has no family');

// --- the view on a stand-in file ---------------------------------------------------------------------------------
const stand = {
  yearsOfHistory: 10, markovAlpha: 0.5, markovMcAlpha: 0.2, useMarkov: false, transformer_windowSize: 30, transformer_yearsOfHistory: 10,
  lstmMarkovAlpha: 0.05, somethingNew: 1, garchDist: 't', sampleTemperatures: { 'Markov Model': 0.5 },
  modelScores: { 'Markov Model': 0.84 },
  tuningGate: { 'Markov Model': { date: '2026-11-07T10:36:04+00:00', tuner: 'HyperoptStatistics', decision: 'kept', reason: 'r', window_days: 90, run_trials: 15, study_trials: 150 } },
};
const v = params.parametersView('lotto', stand, null, new Date('2026-11-08T12:00:00Z'));
const card = (id) => v.groups.flatMap((g) => g.cards).find((c) => c.id === id);
const markov = card('markov-model');
ok(markov && markov.params.length === 1 && markov.params[0].key === 'markovAlpha', 'Markov card: its own key only');
ok(markov.switches[0].key === 'useMarkov' && markov.switches[0].value === false && markov.switches[0].set, 'Markov switch: off, set');
ok(markov.gates.length === 1 && markov.gates[0].tuner === 'HyperoptStatistics' && markov.gates[0].windowDays === 90, 'Markov gate trimmed');
ok(markov.scores[0].score === 0.84, 'Markov score from modelScores');
ok(markov.variants.memorise.state === 'on' && markov.variants.sampled[0].temperature === 0.5 && markov.variants.sampled[0].set, 'Markov variants: memorise on, sampled at 0.5 (set)');
ok(card('markovmontecarlo-model').variants.sampled[0].temperature === 1 && !card('markovmontecarlo-model').variants.sampled[0].set, 'an unlisted row samples at 1, not set');
const tr = card('transformer-model');
ok(tr.params.find((p) => p.key === 'transformer_yearsOfHistory').read === true && /shared yearsOfHistory/.test(tr.params.find((p) => p.key === 'transformer_yearsOfHistory').note), 'per-model yearsOfHistory: read, falls back to the shared one');
ok(tr.params.find((p) => p.key === 'transformer_windowSize').read === true, 'transformer_windowSize is read');
ok(v.unread.length === 1 && v.unread[0].key === 'lstmMarkovAlpha', 'old LSTM key: stored but not read');
ok(v.unassigned.some((u) => u.key === 'somethingNew' && u.note === null), 'an unknown key is shown, not hidden');
ok(v.unassigned.some((u) => u.key === 'garchDist' && /does not run/.test(u.note)), 'a market key in a lottery file: shown with why');
ok(v.shared.find((s) => s.key === 'yearsOfHistory').value === 10 && v.shared.find((s) => s.key === 'memoriseWindowDraws').set === false, 'shared card');
ok(!v.groups.some((g) => g.label === 'Market rows'), 'no market cards on a lottery game');
// the validation share (15 Dec 2026): a deep-learning row's setting with a default in the code, shown and settable though the file does not hold it
const tcn = card('tcn-base-model');
const share = tcn && tcn.params.find((p) => p.key === 'tcn_validationShare');
ok(share && share.unset === true && share.value === 0.2 && share.editable && share.type === 'float' && /0 = train on every draw/.test(share.note) && tcn.stored === 0,
  'a deep-learning card with nothing stored still shows its validation share, as not set');
ok(!v.empty.includes('TCN Base Model') && card('lstm-base-model').params.some((p) => p.key === 'validationShare' && p.unset), 'so it is not among the models with nothing to show; the two LSTM rows share the bare key');
ok(!card('markov-model').params.some((p) => /validationShare/.test(p.key)), 'no validation share on a row that is not deep learning');

const m = params.parametersView('crypto', { garchDist: 't', markovAlpha: 0.3 });
ok(m.groups.some((g) => g.label === 'Market rows') && !m.variants.sampled && !m.variants.memorise, 'market: market rows, no variants');
ok(m.groups.flatMap((g) => g.cards).every((c) => c.variants.memorise.state === 'none' && !c.variants.sampled.length), 'market cards: no variant twins');
const p3 = params.parametersView('pick3', { markovAlpha: 0.3 });
ok(!p3.variants.sampled && p3.variants.memorise, 'pick3: memorise yes, sampled no (positional)');
const off = params.parametersView('lotto', { useMemoriseRows: false, markovAlpha: 1, catBoostEstimators: 9 });
ok(off.groups.flatMap((g) => g.cards).every((c) => c.variants.memorise.state !== 'on'), 'useMemoriseRows false: no memorise twin anywhere');
const cb = params.parametersView('lotto', { catBoostEstimators: 9 });
ok(cb.groups.flatMap((g) => g.cards).find((c) => c.id === 'catboost-model').variants.memorise.state === 'off', 'CatBoost memorise off unless memoriseCatBoost');
const none = params.parametersView('shares', null);
ok(!none.file.exists && none.groups.length === 0, 'no file: no cards, says so');
// the foundation rows (18 Dec 2026): Predictor.py serves Chronos and TimesFM on every game, so their cards and switches
// are on every game's page (they sat under "Market rows", market games only, and were shown on no game at all)
ok(rowOf('useChronos') === 'Chronos Model' && rowOf('useTimesFm') === 'TimesFM Model', 'the two foundation switches have their cards');
ok(params.FAMILIES.filter((f) => /^(Chronos|TimesFM) Model$/.test(f.rows[0])).every((f) => !f.games && f.group === 'Foundation models'), 'foundation cards: no game limit');
[['lotto', v, true], ['crypto', m, false], ['pick3', p3, false]].forEach(([game, view, sampled]) => {
  const group = view.groups.find((g) => g.label === 'Foundation models');
  ok(group && group.cards.map((c) => c.id).join() === 'chronos-model,timesfm-model', `${game}: both foundation cards, though nothing is stored for them`);
  const c = group.cards[0];
  ok(c.switches.length === 1 && c.switches[0].key === 'useChronos' && !c.switches[0].set && c.switches[0].editable && c.stored === 0, `${game}: the Chronos switch, not set, can be set`);
  ok(c.variants.memorise.state === 'none' && c.variants.sampled.length === (sampled ? 1 : 0), `${game}: no memorise twin, a sampled twin ${sampled ? 'on a number game' : 'nowhere else'}`);
  ok(!view.empty.some((t) => /Chronos|TimesFM/.test(t)), `${game}: not among the models with nothing to show`);
  const ctx = view.shared.find((s) => s.key === 'foundationContext');
  ok(ctx && !ctx.set && !ctx.editable && /512/.test(ctx.note), `${game}: foundationContext on the shared card, with its default`);
  ok(['useChronosFeature', 'useTimesFmFeature'].every((k) => { const s = view.shared.find((x) => x.key === k); return s && !s.set && !s.editable && /column/.test(s.note) && /not by the daily run/.test(s.note); }),
    `${game}: the two meta-learner column switches on the shared card, shown and not set by hand`);
});
ok(/not set: on/.test(v.shared.find((s) => s.key === 'useChronosFeature').note) && /not set: off/.test(v.shared.find((s) => s.key === 'useTimesFmFeature').note), 'the column switches say their defaults (ModelFactory.FOUNDATION_MODELS)');
ok(!v.groups.find((g) => g.label === 'Foundation models').cards.some((c) => c.group === 'Market rows') && !m.groups.find((g) => g.label === 'Market rows').cards.some((c) => /Chronos|TimesFM/.test(c.title)), 'the foundation cards are not market cards');
ok(none.empty.includes('Chronos Model'), 'no file: the foundation rows are listed with the other models, as before');
const held = params.parametersView('lotto', { useChronos: false, useChronosFeature: false, foundationContext: 256 });
ok(held.groups.find((g) => g.label === 'Foundation models').cards[0].switches[0].value === false && held.unassigned.length === 0
  && held.shared.find((s) => s.key === 'foundationContext').value === 256 && held.shared.find((s) => s.key === 'useChronosFeature').value === false, 'foundation keys a file holds: on the card and the shared card, none unassigned');

// --- readParams on a temp dir; a missing file is null, not an error ------------------------------------------------
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'params-test-'));
fs.writeFileSync(path.join(tmp, 'bestParams_lotto.json'), JSON.stringify({ markovAlpha: 1 }));
ok(params.readParams(tmp, 'lotto').params.markovAlpha === 1 && params.readParams(tmp, 'lotto').stat, 'readParams reads the file');
ok(params.readParams(tmp, 'keno').params === null, 'readParams: no file is null');
fs.rmSync(tmp, { recursive: true, force: true });

// --- the route: unknown game 404, a known one the view ------------------------------------------------------------
const routes = {};
params.install({ get: (p, h) => { routes[p] = h; } }, { root: path.join(__dirname, '..'), answer: (res, build) => res.send(build()) });
const call = (game) => { let out; routes['/api/admin/parameters/:game']({ params: { game } }, { send: (b) => { out = b; } }); return out; };
ok(call('nope').status === 404, 'unknown game: 404');

// --- every key of the checkout's files accounted for exactly once (read-only) -------------------------------------
const root = path.join(__dirname, '..');
params.GAMES.forEach((game) => {
  const { params: p } = params.readParams(root, game);
  if (!p) return;
  const view = params.parametersView(game, p);
  const counted = view.groups.flatMap((g) => g.cards).reduce((n, c) => n + c.params.filter((l) => !l.unset).length + c.switches.filter((s) => s.set).length, 0)
    + view.shared.filter((s) => s.set).length + view.unread.length + view.unassigned.length + params.RECORDS.filter((k) => k in p).length;
  ok(counted === Object.keys(p).length, `${game}: ${counted} of ${Object.keys(p).length} keys accounted for`);
  ok(view.unassigned.length === 0, `${game}: nothing unassigned (${view.unassigned.map((u) => u.key).join(', ')})`);
  ok(call(game).game === game, `${game}: the route answers its view`);
});

// --- manual overrides on a temp root: set, change, release, the refusals, the fresh-retrain requests ------------------
{
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'params-ov-'));
  fs.writeFileSync(path.join(root, 'bestParams_lotto.json'), JSON.stringify({
    yearsOfHistory: 10, markovAlpha: 0.65, markovOrder: 2, markovBlendMode: 'log', useMarkov: true, batchSize: 4, labelSmoothing: 0.08,
    gnn_windowSize: 14, gnn_yearsOfHistory: 10, subsetEnsembleModels: ['A'], sampleTemperatures: { 'Markov Model': 1.5 },
  }));
  const now = new Date('2026-11-08T21:00:00Z');
  const file = () => JSON.parse(fs.readFileSync(path.join(root, params.OVERRIDES_FILE), 'utf-8'));
  const refused = (r, re, msg) => ok(!r.ok && re.test(r.message), `${msg}: ${r.message}`);

  let r = params.setOverride(root, 'lotto', 'markovAlpha', 0.5, ' try lower ', 'alice', now);
  ok(r.ok && /0\.5/.test(r.message) && /next lottery run/.test(r.message) && !/new weights/.test(r.message), `statistical override: no retrain (${r.message})`);
  let o = file().games.lotto;
  ok(o.overrides.markovAlpha.value === 0.5 && o.overrides.markovAlpha.tuned === 0.65 && o.overrides.markovAlpha.by === 'alice'
    && o.overrides.markovAlpha.note === 'try lower' && o.overrides.markovAlpha.rows[0] === 'Markov Model' && !o.fresh, 'the override as stored');
  ok(JSON.parse(fs.readFileSync(path.join(root, 'bestParams_lotto.json'), 'utf-8')).markovAlpha === 0.65, 'the tuners\' file is never written');

  r = params.setOverride(root, 'lotto', 'batchSize', 8, '', 'alice', now);
  ok(r.ok && /LSTM Base, LSTM Smoothed train from new weights/.test(r.message) && /takes longer/.test(r.message), `DL override: both LSTM rows retrain (${r.message})`);
  o = file().games.lotto;
  ok(o.fresh['LSTM Base Model'] === now.toISOString() && o.fresh['LSTM Smoothed Model'] === now.toISOString() && !o.overrides.batchSize.note, 'fresh requests for both LSTM rows');
  r = params.setOverride(root, 'lotto', 'labelSmoothing', 0.0, null, 'alice', now);
  ok(r.ok && /LSTM Smoothed trains/.test(r.message) && file().games.lotto.overrides.labelSmoothing.rows.join() === 'LSTM Smoothed Model', 'labelSmoothing: the Smoothed row only');
  r = params.setOverride(root, 'lotto', 'yearsOfHistory', 5, null, 'alice', now);
  ok(r.ok && /LSTM Base/.test(r.message) && !/GNN/.test(r.message), `shared yearsOfHistory: the rows without their own key retrain, not GNN (${r.message})`);
  ok(params.setOverride(root, 'lotto', 'useMarkov', false, null, 'bob', now).ok, 'a switch can be set');
  ok(params.setOverride(root, 'lotto', 'useMarkovMonteCarlo', false, null, 'bob', now).ok, 'a switch the file does not have can be set too');
  ok(params.setOverride(root, 'lotto', 'sampleTemperatures/Markov Model', 0.7, null, 'bob', now).ok, 'a sample temperature');
  ok(params.setOverride(root, 'lotto', 'markovBlendMode', 'linear', null, 'bob', now).ok, 'a word setting');

  refused(params.setOverride(root, 'lotto', 'markovOrder', 1.5, null, 'x', now), /whole number/, 'an int stays an int');
  refused(params.setOverride(root, 'lotto', 'markovAlpha', -1, null, 'x', now), /at least 0/, 'no negative number');
  refused(params.setOverride(root, 'lotto', 'markovAlpha', '0.5', null, 'x', now), /is a number/, 'a number, not a string');
  refused(params.setOverride(root, 'lotto', 'useMarkov', 'false', null, 'x', now), /true or false/, 'a switch is boolean');
  refused(params.setOverride(root, 'lotto', 'sampleTemperatures/Markov Model', 0, null, 'x', now), /above 0/, 'temperature above 0');
  refused(params.setOverride(root, 'lotto', 'subsetEnsembleModels', ['B'], null, 'x', now), /list or an object/, 'lists are not editable');
  refused(params.setOverride(root, 'lotto', 'markovRecencyWeight', 1, null, 'x', now), /not in bestParams_lotto/, 'only keys in the file');
  refused(params.setOverride(root, 'lotto', 'garchDist', 't', null, 'x', now), /not a setting of a model lotto runs/, 'a market key on a lottery game');
  refused(params.setOverride(root, 'lotto', 'tuningGate', 1, null, 'x', now), /cannot be overridden/, 'the tuners\' records');
  refused(params.setOverride(root, 'lotto', 'lstmMarkovAlpha', 1, null, 'x', now), /cannot be overridden/, 'an unread key');
  refused(params.setOverride(root, 'pick3', 'sampleTemperatures/Markov Model', 1, null, 'x', now), /no sampled rows/, 'no temperature on pick3');
  ok(params.setOverride(root, 'nope', 'markovAlpha', 1, null, 'x', now).status === 404, 'unknown game: 404');

  // the view: tuned values shown, manual ones on top, the served merge and the pending retrains
  const view = params.gameView(root, 'lotto');
  const cards = view.groups.flatMap((g) => g.cards);
  const markov = cards.find((c) => c.id === 'markov-model');
  const alpha = markov.params.find((p) => p.key === 'markovAlpha');
  ok(alpha.value === 0.65 && alpha.override.value === 0.5 && alpha.override.by === 'alice' && alpha.editable && alpha.type === 'float', 'view: tuned value with the override');
  ok(markov.switches[0].override.value === false && markov.manual === 4, `view: switch override, 4 manual on the Markov card (${markov.manual})`);
  ok(markov.variants.sampled[0].temperature === 1.5 && markov.variants.sampled[0].override.value === 0.7, 'view: temperature tuned 1.5, manual 0.7');
  const lstm = cards.find((c) => c.id === 'lstm-base-model');
  ok(lstm.retrain.length === 2 && lstm.retrain.every((x) => x.pending) && lstm.deepLearning, 'view: both LSTM rows pending a fresh retrain');
  ok(view.overrides.length === 8 && view.overrides.find((x) => x.key === 'batchSize').retrains.length === 2, `view: every override listed (${view.overrides.length})`);
  ok(view.shared.find((x) => x.key === 'yearsOfHistory').override.value === 5, 'view: shared override');
  ok(params.served({ a: 1, sampleTemperatures: { x: 2 } }, { a: { value: 3 }, 'sampleTemperatures/y': { value: 4 }, b: 'bad' }).a === 3, 'served: override wins');

  // the predictor honours a request once: data/models/fresh-lotto.json
  fs.mkdirSync(path.join(root, 'data', 'models'), { recursive: true });
  fs.writeFileSync(path.join(root, 'data', 'models', 'fresh-lotto.json'), JSON.stringify({ 'LSTM Base Model': now.toISOString() }));
  const after = params.gameView(root, 'lotto').groups.flatMap((g) => g.cards).find((c) => c.id === 'lstm-base-model');
  ok(!after.retrain.find((x) => x.row === 'LSTM Base Model').pending && after.retrain.find((x) => x.row === 'LSTM Smoothed Model').pending, 'view: one done, one pending');

  const later = new Date('2026-11-09T08:00:00Z');
  r = params.releaseOverride(root, 'lotto', 'batchSize', 'carol', later);
  ok(r.ok && /tuned value 4/.test(r.message) && /new weights/.test(r.message), `release: the tuned value is back, the LSTM rows retrain (${r.message})`);
  o = file().games.lotto;
  ok(!o.overrides.batchSize && o.fresh['LSTM Base Model'] === later.toISOString(), 'release: removed, a new fresh request');
  r = params.releaseOverride(root, 'lotto', 'markovAlpha', 'carol', later);
  ok(r.ok && !/new weights/.test(r.message) && !file().games.lotto.overrides.markovAlpha, 'release a statistical override');
  ok(params.releaseOverride(root, 'lotto', 'markovAlpha', 'carol', later).status === 409, 'release twice: 409');
  ok(/code default/.test(params.releaseOverride(root, 'lotto', 'useMarkovMonteCarlo', 'c', later).message), 'release of a key not in the file: the code default');
  // the validation share: settable while the file does not hold it, 0 to 0.5, and the row trains from new weights
  r = params.setOverride(root, 'lotto', 'transformer_validationShare', 0, 'all draws', 'alice', later);
  ok(r.ok && /transformer_validationShare is set to 0 for lotto/.test(r.message) && /Transformer trains from new weights/.test(r.message), `the validation share set to 0 (${r.message})`);
  ok(params.served({ a: 1 }, params.gameOverrides(root, 'lotto').overrides).transformer_validationShare === 0, 'and served to the predictor');
  ok(/at most 0.5/.test(params.setOverride(root, 'lotto', 'transformer_validationShare', 0.6, null, 'alice', later).message), 'above 0.5 refused');
  ok(/at least 0/.test(params.setOverride(root, 'lotto', 'validationShare', -0.1, null, 'alice', later).message), 'below 0 refused');
  ok(params.setOverride(root, 'lotto', 'validationShare', 0.1, null, 'alice', later).ok, 'the LSTM rows\' bare key');
  ok(/not a setting/.test(params.setOverride(root, 'lotto', 'markov_validationShare', 0, null, 'alice', later).message) || /not in bestParams/.test(params.setOverride(root, 'lotto', 'markov_validationShare', 0, null, 'alice', later).message), 'no validation share on a statistical row');
  // the foundation rows on a lottery game (18 Dec 2026): the switch and the sampled twin's temperature can be set, as
  // the predictor reads them there; the meta-learner column switches and the context are shown only
  r = params.setOverride(root, 'lotto', 'useChronos', false, null, 'alice', later);
  ok(r.ok && /useChronos is set to false for lotto/.test(r.message) && /next lottery run/.test(r.message) && !/new weights/.test(r.message), `the Chronos row switched off on a lottery game (${r.message})`);
  ok(params.served({}, params.gameOverrides(root, 'lotto').overrides).useChronos === false, 'and served to the predictor');
  ok(params.gameView(root, 'lotto').groups.find((g) => g.label === 'Foundation models').cards[0].switches[0].override.value === false, 'and shown on its card');
  ok(params.setOverride(root, 'lotto', 'sampleTemperatures/TimesFM Model', 0.5, null, 'alice', later).ok, 'the sample temperature of a foundation row on a number game');
  ok(params.setOverride(root, 'pick3', 'useTimesFm', false, null, 'alice', later).ok && params.setOverride(root, 'cryptoweek', 'useTimesFm', false, null, 'alice', later).ok, 'the TimesFM switch on a positional and on a market game');
  ['useChronosFeature', 'useTimesFmFeature', 'foundationContext'].forEach((k) => refused(params.setOverride(root, 'lotto', k, k === 'foundationContext' ? 256 : false, null, 'x', later), /cannot be overridden/, `${k}: shown, not set by hand`));
  fs.rmSync(root, { recursive: true, force: true });
}

// --- the LSTM rows' six bare keys the network never reads (2026-12-23, audit finding dl-core-and-fixes-5) ---------
// optimizer_type, l2Regularization and bidirectional_lstm_units were tuned and overridable on the LSTM card;
// num_lstm_layers, num_bidirectional_layers and useFinalLSTMLayer sat there too. src/LSTM.py reads none of them:
// "Stored but not read", no manual value, and a manual value set before is listed as having no effect - its removal
// retrains nothing.
const DEAD_STATISTICAL = ['markovSubsetSelectionMode', 'markovMcPairDecayFactor', 'poissonMonteCarloNumberOfSimulations', 'poissonMarkovNumberOfSimulations',
  'markovBayesianDecayRate', 'markovBayesianLambdaDecay', 'markovBayesianNgramOrder'];
const DEAD_BOOSTING = ['xgBoostTopK', 'lightGbmTopK', 'catBoostTopK', 'xgBoostMlTopK', 'lightGbmMlTopK', 'catBoostMlTopK'];
{
  const DEAD = ['optimizer_type', 'l2Regularization', 'bidirectional_lstm_units', 'num_lstm_layers', 'num_bidirectional_layers', 'useFinalLSTMLayer'];
  DEAD.forEach((k) => ok(typeof params.UNREAD[k] === 'string' && /^not read/.test(params.UNREAD[k]), `${k}: stored but not read`));
  // the predictor's side of the same list (src/ParamOverrides.NOT_READ: no "manual" label on the rows, "no effect" in the log)
  const po = fs.readFileSync(path.join(__dirname, '..', 'src', 'ParamOverrides.py'), 'utf-8');
  const notRead = [...(po.match(/^NOT_READ = \(([\s\S]*?)\)$/m) || ['', ''])[1].matchAll(/"(\w+)"/g)].map((m) => m[1]);
  ok(JSON.stringify(notRead.sort()) === JSON.stringify([...DEAD, ...DEAD_STATISTICAL, ...DEAD_BOOSTING].sort())
    && DEAD_BOOSTING.every((k) => /^not read/.test(params.UNREAD[k])), `src/ParamOverrides.NOT_READ is the same nineteen keys: ${notRead.join(', ')}`);
  const onSets = [...(po.match(/^NOT_READ_ON_SETS = \(([\s\S]*?)\)$/m) || ['', ''])[1].matchAll(/"(\w+)"/g)].map((m) => m[1]);
  ok(onSets.length === 4 && JSON.stringify(onSets.sort()) === JSON.stringify(Object.keys(params.UNREAD_ON_SETS).sort()), `and NOT_READ_ON_SETS the same four: ${onSets.join(', ')}`);
  const lstmPy = fs.readFileSync(path.join(__dirname, '..', 'src', 'LSTM.py'), 'utf-8');
  const outOfFingerprint = [...(lstmPy.match(/^UNREAD_FINGERPRINT_KEYS = \(([\s\S]*?)\)$/m) || ['', ''])[1].matchAll(/"(\w+)"/g)].map((m) => m[1]);
  ok(DEAD.filter((k) => k !== 'optimizer_type' && k !== 'l2Regularization').every((k) => outOfFingerprint.includes(k))
    && /^UNREAD_SETTINGS = \("optimizer_type", "l2Regularization"\) \+ UNREAD_FINGERPRINT_KEYS$/m.test(lstmPy),
  `src/LSTM.py names them as unread and keeps them out of the weights fingerprint: ${outOfFingerprint.join(', ')}`);
  const lstmFamily = params.FAMILIES.find((f) => f.rows[0] === 'LSTM Base Model');
  ok(DEAD.every((k) => !lstmFamily.keys.includes(k)) && ['lstm_units', 'windowSize', 'learningRate', 'dropout', 'batchSize'].every((k) => lstmFamily.keys.includes(k)),
    'the LSTM card keeps the keys the network reads');
  const file = { yearsOfHistory: 10, lstm_units: 32, windowSize: 12, learningRate: 0.001, optimizer_type: 'adagrad', l2Regularization: 0.0093,
    bidirectional_lstm_units: 128, num_lstm_layers: 1, num_bidirectional_layers: 1, useFinalLSTMLayer: false, unifiedLstmTcn_l2Regularization: 0.0001 };
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'params-unread-'));
  fs.writeFileSync(path.join(root, 'bestParams_pick3.json'), JSON.stringify(file));
  fs.mkdirSync(path.join(root, 'config'));
  // production's pick3 holds such a manual value since 3 Dec 2026 (optimizer_type = adam over the tuned adagrad)
  fs.writeFileSync(path.join(root, params.OVERRIDES_FILE), JSON.stringify({ version: 1, games: { pick3: { overrides: {
    optimizer_type: { value: 'adam', rows: ['LSTM Base Model', 'LSTM Smoothed Model'], tuned: 'adagrad', by: 'alice', at: '2026-12-03T10:00:00.000Z', note: 'tried in backtest' } } } } }));
  const view = params.gameView(root, 'pick3');
  ok(DEAD.every((k) => view.unread.some((u) => u.key === k)) && view.unread.length === DEAD.length, `the six keys are on "Stored but not read" (${view.unread.map((u) => u.key).join(', ')})`);
  const lstm = view.groups.flatMap((g) => g.cards).find((c) => c.id === 'lstm-base-model');
  ok(lstm.params.map((x) => x.key).sort().join() === 'learningRate,lstm_units,validationShare,windowSize', `the LSTM card: the read keys only (${lstm.params.map((x) => x.key).join(', ')})`);
  ok(lstm.manual === 0, 'a manual value on an unread key is no manual setting of the card');
  const ult = view.groups.flatMap((g) => g.cards).find((c) => c.id === 'unifiedlstmtcn-model');
  ok(ult.params.some((x) => x.key === 'unifiedLstmTcn_l2Regularization' && x.read && x.editable), 'a prefixed row reads its own L2 penalty: unchanged');
  const listed = view.overrides.find((x) => x.key === 'optimizer_type');
  ok(listed && listed.orphan === true && /^not read/.test(listed.unread) && listed.retrains.length === 0 && listed.tuned === 'adagrad',
    `the old manual value is listed as without effect: ${JSON.stringify(listed)}`);
  DEAD.forEach((k) => ok(/cannot be overridden/.test(params.setOverride(root, 'pick3', k, k === 'optimizer_type' ? 'adam' : 1, null, 'x', new Date('2026-12-23T10:00:00Z')).message), `${k}: no new manual value`));
  const r = params.releaseOverride(root, 'pick3', 'optimizer_type', 'carol', new Date('2026-12-23T10:00:00Z'));
  const left = JSON.parse(fs.readFileSync(path.join(root, params.OVERRIDES_FILE), 'utf-8')).games.pick3;
  ok(r.ok && /had no effect and nothing retrains/.test(r.message) && !/new weights/.test(r.message) && !left.overrides.optimizer_type && !(left.fresh || {})['LSTM Base Model'],
    `its removal asks for no fresh retrain (${r.message})`);
  fs.rmSync(root, { recursive: true, force: true });
}

// --- the statistical settings no row reads, and the kind of a setting stored as 1.0 (28 Dec 2026) -------------------
{
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'params-kinds-'));
  const at = new Date('2026-12-28T10:00:00Z');
  // as production's files read since the reset of 23 Dec 2026: 1.0 and 0.0 in the file, 1 and 0 once parsed
  const text = `{"markovAlpha": 0.4, "markovSoftMaxTemperature": 0.7, "markovPairDecayFactor": 0.5, "markovPairScoringWeight": 0.0, "markovRecencyWeight": 1.0,
    "markovOrder": 1, "markovSubsetSelectionMode": "softmax", "markovMcPairDecayFactor": 0.3, "markovMcRecencyWeight": 1.0, "poissonMonteCarloWeightFactor": 1.0,
    "poissonMonteCarloNumberOfSimulations": 300, "poissonMarkovNumberOfSimulations": 100, "markovBayesianDecayRate": 0.3, "markovBayesianLambdaDecay": 0.01,
    "markovBayesianNgramOrder": 2, "xgBoostSubsample": 1.0, "xgBoostRegLambda": 1.0, "xgBoostMaxdepth": 6, "autoencoder_labelSmoothing": 0.0, "ownThing": 3, "catBoostBorderCount": 254}`;
  ['lotto', 'keno', 'pick3'].forEach((g) => fs.writeFileSync(path.join(root, `bestParams_${g}.json`), text));
  const set = (game, key, value) => params.setOverride(root, game, key, value, null, 'x', at);
  // stats-4: a fraction is accepted where the search space of any tuner and game says float; a whole number stays one
  ['xgBoostSubsample', 'xgBoostRegLambda', 'markovRecencyWeight', 'markovMcRecencyWeight', 'markovPairScoringWeight', 'autoencoder_labelSmoothing'].forEach((k) => {
    const game = params.UNREAD_ON_SETS[k] ? 'pick3' : 'lotto';
    const r = set(game, k, 0.85);
    ok(r.ok, `${game} ${k} takes 0.85 though the file holds a whole value (${r.message})`);
  });
  ['markovOrder', 'xgBoostMaxdepth', 'catBoostBorderCount'].forEach((k) => ok(/whole number/.test(set('lotto', k, 1.5).message), `${k} 1.5 stays refused`));
  const card = params.gameView(root, 'lotto').groups.flatMap((g) => g.cards).find((c) => c.id === 'xgboost-model');
  ok(card.params.find((p) => p.key === 'xgBoostSubsample').type === 'float' && card.params.find((p) => p.key === 'xgBoostMaxdepth').type === 'int', 'and the page is told the same kind');
  // stats-5: the settings no row reads are "stored but not read", refuse a manual value and count as no manual setting
  const ON_SETS = Object.keys(params.UNREAD_ON_SETS);
  [['keno', [...DEAD_STATISTICAL, ...ON_SETS]], ['pick3', DEAD_STATISTICAL]].forEach(([game, dead]) => {
    const view = params.gameView(root, game);
    ok(JSON.stringify(view.unread.map((u) => u.key).sort()) === JSON.stringify([...dead].sort()) && view.unread.every((u) => /^not read/.test(u.note)),
      `${game}: not read are ${view.unread.map((u) => u.key).join(', ')}`);
    dead.forEach((k) => ok(/cannot be overridden here: it is stored but not read/.test(set(game, k, 0.5).message), `${game} ${k}: no manual value`));
  });
  ON_SETS.forEach((k) => ok(set('pick3', k, 0.5).ok, `${k} is read on Pick3 and can be set there`));
  ok(!params.unreadOn('crypto', 'markovPairDecayFactor') && params.unreadOn('vikinglotto', 'markovPairDecayFactor')
    && !params.unreadOn('crypto', 'markovPairScoringWeight') && params.unreadOn('lotto', 'markovPairScoringWeight'), 'a market game scores pairs, a set game does not');
  fs.rmSync(root, { recursive: true, force: true });
}

console.log(`params.test.js: ${checks} checks passed`);
