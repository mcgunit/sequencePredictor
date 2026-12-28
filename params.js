'use strict';
// Admin › Parameters (roadmap step 2, 8 Nov 2026): every setting in a game's bestParams_<game>.json, one card
// per model, the settings several models read in a card of their own. Read-only: the manual overrides (step 3) come
// later and will write next to this, never into the tuners' file.
//
// Which model a key belongs to is the code that reads it (Predictor.py, the tuners), written down once here as
// FAMILIES. A key no family claims is shown under "Not assigned" rather than hidden, and a key the predictor stores
// but never reads (the four LSTM keys of an old design) is shown in a card of its own. Since 8 Nov 2026 every
// deep-learning row reads its own "<prefix>_yearsOfHistory" (Predictor.rowYearsOfHistory); the LSTM rows read the bare
// yearsOfHistory, which is also every other row's fallback. Values are the file's; a key the file does not have is
// "not set", and the model then runs on its code default, which this page does not repeat (it lives in the code, and
// a copy here would go stale).
const fs = require('fs');
const path = require('path');

const LOTTERY_GAMES = ['lotto', 'euromillions', 'eurodreams', 'vikinglotto', 'jokerplus', 'pick3', 'keno'];
const MARKET_GAMES = ['crypto', 'shares', 'cryptoweek', 'sharesweek', 'cryptomonth', 'sharesmonth'];
const GAMES = [...LOTTERY_GAMES, ...MARKET_GAMES];
// the games whose rows get a "· Sampled" twin: the number games ranked by probability (Predictor.probabilityOrder);
// Pick3 and Joker+ are positional (digits in drawn order), the markets are settled into paper books
const SAMPLED_GAMES = ['lotto', 'euromillions', 'eurodreams', 'vikinglotto', 'keno'];

// The bare keys of the two LSTM rows (Predictor.configureLstmModel) that the network reads (src/LSTM.py: one
// bidirectional LSTM layer of lstm_units, Adam, no regulariser). labelSmoothing is read by LSTM Smoothed only. The six
// bare keys the rows store without reading them are in UNREAD since 2026-12-23 (audit finding dl-core-and-fixes-5).
const LSTM_KEYS = ['batchSize', 'epochs', 'lstm_units', 'learningRate', 'dropout', 'earlyStopPatience',
  'reduceLearningRatePatience', 'reduceLearningRateFactor', 'windowSize', 'labelSmoothing'];

// The validation share of a deep-learning row (src/ValidationSplit.py, 15 Dec 2026): the share of its newest draws
// held back from training, 0.2 in the code when the file does not name it, 0 = it trains on every draw. No tuner
// writes it, so unlike every other row setting it can be set while the file does not hold it.
const VALIDATION = 'validationShare';
const VALIDATION_DEFAULT = 0.2;
const VALIDATION_MAX = 0.5;
const VALIDATION_NOTE = `share of the newest draws held back from training, 0 to ${VALIDATION_MAX}; 0 = train on every draw (not set: ${VALIDATION_DEFAULT})`;
const isValidation = (key) => key === VALIDATION || key.endsWith(`_${VALIDATION}`);

// Settings read by more than one model, or by the run itself.
const SHARED = [
  { key: 'yearsOfHistory', note: 'years of draws the LSTM rows train on, and every other deep-learning row without its own <prefix>_yearsOfHistory' },
  { key: 'useMemoriseRows', note: 'the memorise rows on or off for this game (not set: on)', fallback: true },
  { key: 'memoriseWindowDraws', note: 'the newest draws a statistical memorise row reads (not set: 30)', fallback: 30 },
  { key: 'sampleTemperatures', note: 'per row, the temperature its sampled twin draws with (a row not listed: 1)', fallback: {} },
  // The foundation models' settings that are not a row's switch (18 Dec 2026: no card showed them). Read on every
  // game. Shown, not set by hand: the two column switches are read where the meta-learners' score tables are collected
  // (src/ModelFactory.py FOUNDATION_MODELS, through TrainMetaLearner.py, HyperoptQuantum.py, HyperoptStatistics.py's
  // keno table, MarketRows.py, IrrelevantFeatureControl.py), not by the daily run, and an override reaches the first
  // of those only; a context served by hand differs from the one the trained meta-learner's column was collected with.
  { key: 'foundationContext', note: 'past draws the Chronos and TimesFM models are shown, for their rows and their meta-learner columns (not set: 512)', fallback: 512 },
  { key: 'useChronosFeature', note: 'the meta-learners\' Chronos column on or off, not the row (not set: on); read where their score tables are collected, not by the daily run', fallback: true },
  { key: 'useTimesFmFeature', note: 'the meta-learners\' TimesFM column on or off, not the row (not set: off); read where their score tables are collected, not by the daily run', fallback: false },
];
// The tuners' own bookkeeping, not settings: shown as the cards' "last tuned" and score lines.
const RECORDS = ['tuningGate', 'modelScores'];
// Stored by an older LSTM design; nothing in the predictor reads them (two are still read by the deep-learning tuner).
const UNREAD = {
  lstmMarkovAlpha: 'not read anywhere',
  useLstmMarkovPrediction: 'not read anywhere',
  useTopPrediction: 'no longer read (the top-3 tuning ticket was removed on 21 Dec 2026); kept so stored values still load',
  outputActivation: 'read by HyperoptDeepLearning.py only, not by the predictor',
  // 2026-12-23 (audit finding dl-core-and-fixes-5): set on the LSTM rows and read by nothing in src/LSTM.py - the
  // network is one bidirectional LSTM layer of lstm_units trained with Adam and no regulariser whatever these say.
  // The tuner no longer searches the first three; none is in the weights fingerprint any more, so a changed value
  // does not even retrain the rows. A manual value set on one of them before stays listed, to be removed.
  optimizer_type: 'not read: the LSTM rows always train with Adam',
  l2Regularization: 'not read: the LSTM rows have no L2 penalty (every other row reads its own <prefix>_l2Regularization)',
  bidirectional_lstm_units: 'not read: the LSTM rows\' one bidirectional layer takes lstm_units',
  num_lstm_layers: 'not read: the LSTM network is fixed at one layer',
  num_bidirectional_layers: 'not read: the LSTM network is fixed at one bidirectional layer',
  useFinalLSTMLayer: 'not read: the LSTM network has no final LSTM layer to switch',
  // 2026-12-28 (audit finding stats-5): settings of the statistical rows that move no ticket and no score on any game.
  // src/ParamOverrides.py NOT_READ holds the same keys.
  markovSubsetSelectionMode: 'not read since 7 Oct 2026: the keno sub-selections are the row\'s top-scored numbers',
  markovMcPairDecayFactor: 'not read: MarkovMonteCarlo\'s chain scores no number pairs',
  poissonMonteCarloNumberOfSimulations: 'not read: PoissonMonteCarlo calculates its chances exactly',
  poissonMarkovNumberOfSimulations: 'not read: PoissonMarkov calculates its chances exactly',
  markovBayesianDecayRate: 'not read anywhere (left from an older MarkovBayesian)',
  markovBayesianLambdaDecay: 'not read anywhere (left from an older MarkovBayesian)',
  markovBayesianNgramOrder: 'not read anywhere (left from an older MarkovBayesian)',
  // the boosting rows' TopK refilled a ticket whose slots picked the same number; the ticket is the numbers with the
  // highest summed probability since that day (src/BoostingBase.unread_suffixes)
  ...Object.fromEntries(['xgBoost', 'lightGbm', 'catBoost', 'xgBoostMl', 'lightGbmMl', 'catBoostMl']
    .map((prefix) => [`${prefix}TopK`, 'not read: a boosting ticket is the row\'s most probable numbers'])),
};
// Read on the positional games only (Pick3, Joker+, the markets); src/ParamOverrides.py NOT_READ_ON_SETS holds the same.
const UNREAD_ON_SETS = {
  markovSoftMaxTemperature: 'not read on this game: a set game\'s Markov ticket is its top-scored numbers, nothing is sampled',
  markovPairDecayFactor: 'not read on this game: Markov scores number pairs on the games with drawn-order digits only',
  markovPairScoringWeight: 'not read on this game: Markov scores number pairs on the games with drawn-order digits only',
  poissonMonteCarloWeightFactor: 'not read on this game: the scores are each number\'s share of the last draws',
};
// Why no row of this game reads the setting, or null when one does.
const unreadOn = (game, key) => UNREAD[key] || (SAMPLED_GAMES.includes(game) && UNREAD_ON_SETS[key]) || null;

// One family per card. prefixes claim every key that starts with them (the longest matching prefix wins, so
// "markovMc" goes to MarkovMonteCarlo, not Markov); keys claims exact names; switch is the use-flag that turns the row
// on or off; rows are the row names the card covers (gate records and scores are looked up under them); games limits
// the family to lottery or market games: its card is not built for another game, and the server refuses to set its
// switch, its keys and its row's sample temperature there ("not a setting of a model <game> runs"), so games must say
// where the predictor runs the row, no more and no less; memorise says whether the row has a memorise twin ('dl',
// 'stat', 'boost', 'catboost' when only on with memoriseCatBoost); untuned marks a row no tuner writes a key for,
// whose card is shown all the same (its switch is the one thing to set).
const DL_PREFIXES = [
  ['tcn', 'TCN Base Model', 'useTcn'],
  ['unifiedLstmTcn', 'UnifiedLstmTcn Model', 'useUnifiedLstmTcn'],
  ['unifiedLstmGruTcn', 'UnifiedLstmGruTcn Model', 'useUnifiedLstmGruTcn'],
  ['transformer', 'Transformer Model', 'useTransformer'],
  ['gnn', 'GNN Model', 'useGnn'],
  ['autoencoder', 'Autoencoder Model', 'useAutoencoder'],
];
const boosting = (prefix, base, sw, mlSw) => [
  { group: 'Boosting', rows: [`${base} Model`], prefixes: [prefix], switches: [sw], memorise: prefix.startsWith('catBoost') ? 'catboost' : 'boost',
    ...(prefix.startsWith('catBoost') ? { keys: ['memoriseCatBoost'] } : {}) },
  { group: 'Boosting', rows: [`${base}MultiLabel Model`], prefixes: [`${prefix}Ml`], switches: [mlSw], memorise: prefix.startsWith('catBoost') ? 'catboost' : 'boost' },
];
const FAMILIES = [
  // statistical rows (Predictor.statisticalMethod; tuned by HyperoptStatistics.py)
  { group: 'Statistical', rows: ['Markov Model'], prefixes: ['markov'], switches: ['useMarkov'], memorise: 'stat' },
  { group: 'Statistical', rows: ['MarkovMonteCarlo Model'], prefixes: ['markovMc'], switches: ['useMarkovMonteCarlo'], memorise: 'stat' },
  { group: 'Statistical', rows: ['MarkovBayesian Model'], prefixes: ['markovBayesian'], switches: ['useMarkovBayesian'], memorise: 'stat' },
  { group: 'Statistical', rows: ['MarkovBayesianEnhanched Model'], prefixes: ['markovBayesianEnhanced'], switches: ['usevMarkovBayesianEnhanced'], memorise: 'stat' },
  { group: 'Statistical', rows: ['PoissonMonteCarlo Model'], prefixes: ['poissonMonteCarlo'], switches: ['usePoissonMonteCarlo'], memorise: 'stat' },
  { group: 'Statistical', rows: ['PoissonMarkov Model'], prefixes: ['poissonMarkov'], switches: ['usePoissonMarkov'], memorise: 'stat' },
  { group: 'Statistical', rows: ['LaplaceMonteCarlo Model'], prefixes: ['laplaceMonteCarlo'], switches: ['useLaplaceMonteCarlo'], memorise: 'stat' },
  { group: 'Statistical', rows: ['HybridStatisticalModel'], prefixes: ['hybridStatisticalModel'], switches: ['useHybridStatisticalModel'] },
  { group: 'Statistical', rows: ['ClassicalSVM Model'], prefixes: ['classicalSvm'] },
  // boosting rows (tuned by HyperoptBoost.py); the XGBoost row's switch is the old "useBoost"
  ...boosting('xgBoost', 'XGBoost', 'useBoost', 'useXgBoostMultiLabel'),
  ...boosting('lightGbm', 'LightGBM', 'useLightGbm', 'useLightGbmMultiLabel'),
  ...boosting('catBoost', 'CatBoost', 'useCatBoost', 'useCatBoostMultiLabel'),
  // deep learning (tuned by HyperoptDeepLearning.py); the two LSTM rows share their bare keys
  { group: 'Deep learning', rows: ['LSTM Base Model', 'LSTM Smoothed Model'], keys: [...LSTM_KEYS, VALIDATION], switches: ['useLstm', 'useLstmSmoothed'], memorise: 'dl',
    defaulted: [VALIDATION], notes: { labelSmoothing: 'read by LSTM Smoothed Model only', [VALIDATION]: VALIDATION_NOTE } },
  ...DL_PREFIXES.map(([prefix, row, sw]) => ({ group: 'Deep learning', rows: [row], prefixes: [`${prefix}_`], switches: [sw], memorise: 'dl',
    defaulted: [`${prefix}_${VALIDATION}`],
    notes: { [`${prefix}_yearsOfHistory`]: 'years of draws this row trains on (not set: the shared yearsOfHistory)', [`${prefix}_${VALIDATION}`]: VALIDATION_NOTE } })),
  // quantum (tuned by HyperoptQuantum.py; the kernel's settings are read by TrainMetaLearner.py's quantum meta-learner)
  { group: 'Quantum', rows: ['QuantumVQC Model'], prefixes: ['quantumVqc'] },
  { group: 'Quantum', rows: ['QuantumMetaLearner Model'], prefixes: ['quantumMetaLearner', 'quantumKernel_'],
    notes: { 'quantumKernel_*': 'the quantum kernel the meta-learner is trained with (TrainMetaLearner.py)' } },
  // the rows built on other rows
  { group: 'Ensembles and meta-learners', rows: ['MetaLearner Model'], prefixes: ['metaLearner'] },
  { group: 'Ensembles and meta-learners', rows: ['MetaLearnerV2 Model'], prefixes: ['metaLearnerV2'] },
  { group: 'Ensembles and meta-learners', rows: ['WeightedEnsemble Model'], prefixes: ['weightedEnsemble'] },
  { group: 'Ensembles and meta-learners', rows: ['SubsetEnsemble Model'], prefixes: ['subsetEnsemble'],
    notes: { subsetEnsembleObjective: 'the tuner\'s score of the chosen subset', subsetEnsembleMean: 'the tuner\'s mean hits of the chosen subset',
      subsetEnsembleTunedOn: 'the window and search the subset was chosen on' } },
  { group: 'Ensembles and meta-learners', rows: ['RL Ticket Model'], prefixes: ['rlTicket'], switches: ['useRlTicket'], games: 'lottery' },
  { group: 'Keno sub-selections', rows: ['KenoSubsetTuning'], keys: ['use_5', 'use_6', 'use_7', 'use_8', 'use_9', 'use_10'], title: 'Keno sub-selections',
    notes: { use_5: 'play the 5-number selection', use_10: 'play the 10-number selection' }, games: ['keno'] },
  // market rows
  { group: 'Market rows', rows: ['GARCH Model'], prefixes: ['garch'], switches: ['useGarch'], games: 'market' },
  { group: 'Market rows', rows: ['Regime HMM Model', 'Regime HMM ZeroMean Model', 'Regime HMM Single Model'], prefixes: ['regimeHmm'], switches: ['useRegimeHmm'], games: 'market',
    title: 'Regime HMM Model (and its two ablations)' },
  { group: 'Market rows', rows: ['RL Position Model'], prefixes: ['rlPosition'], switches: ['useRlPosition'], games: 'market' },
  // foundation rows (Predictor.py's foundation row loop: both rows on every game, switch on unless the file says false).
  // Until 18 Dec 2026 the two cards sat under "Market rows" with games: 'market', while the day files of all seven
  // lottery games carry both rows: a lottery game had no card for them and the server refused their switch and their
  // sampled twin's temperature there; a market game listed them under "Nothing stored for", without a switch to set.
  { group: 'Foundation models', rows: ['Chronos Model'], switches: ['useChronos'], untuned: true },
  { group: 'Foundation models', rows: ['TimesFM Model'], switches: ['useTimesFm'], untuned: true },
];
const GROUP_ORDER = ['Statistical', 'Boosting', 'Deep learning', 'Foundation models', 'Quantum', 'Ensembles and meta-learners', 'Keno sub-selections', 'Market rows'];

const isMarket = (game) => MARKET_GAMES.includes(game);
const appliesTo = (f, game) => !f.games || (f.games === 'market' ? isMarket(game) : f.games === 'lottery' ? !isMarket(game) : f.games.includes(game));

// The family that claims a key: an exact key or switch first, then the longest matching prefix.
function familyOf(key) {
  const exact = FAMILIES.find((f) => (f.keys || []).includes(key) || (f.switches || []).includes(key));
  if (exact) return exact;
  let best = null;
  let length = 0;
  FAMILIES.forEach((f) => (f.prefixes || []).forEach((p) => {
    if (key.startsWith(p) && p.length > length) { best = f; length = p.length; }
  }));
  return best;
}

const noteOf = (f, key) => {
  const notes = f.notes || {};
  if (notes[key]) return notes[key];
  const wild = Object.keys(notes).find((k) => k.endsWith('*') && key.startsWith(k.slice(0, -1)));
  return wild ? notes[wild] : null;
};

// A gate record, trimmed to what a card says: when, which tuner, what it decided and why.
function gateOf(rec) {
  if (!rec || typeof rec !== 'object') return null;
  const num = (v) => (typeof v === 'number' && Number.isFinite(v) ? v : null);
  return {
    date: typeof rec.date === 'string' ? rec.date : null, tuner: typeof rec.tuner === 'string' ? rec.tuner : null,
    decision: typeof rec.decision === 'string' ? rec.decision : null, reason: typeof rec.reason === 'string' ? rec.reason : null,
    windowDays: num(rec.window_days), runTrials: num(rec.run_trials), studyTrials: num(rec.study_trials), trial: num(rec.trial),
  };
}

// What the variant rows of this card's model are for this game (src/RowVariants.py, Predictor's memorise rows).
function variantsOf(f, game, params) {
  const sampledGame = SAMPLED_GAMES.includes(game);
  const temps = params.sampleTemperatures && typeof params.sampleTemperatures === 'object' ? params.sampleTemperatures : {};
  const memoriseOn = !isMarket(game) && params.useMemoriseRows !== false;
  const memorise = (() => {
    if (!f.memorise || isMarket(game)) return { state: 'none', why: isMarket(game) ? 'no variant rows on the market games' : 'no memorise variant for this model' };
    if (!memoriseOn) return { state: 'off', why: 'useMemoriseRows is off for this game' };
    if (f.memorise === 'catboost' && !params.memoriseCatBoost) return { state: 'off', why: 'off unless memoriseCatBoost is set (CatBoost is slow)' };
    return { state: 'on', why: { dl: 'fresh shallow network, 120 s, no dropout, L2 or smoothing', stat: `the newest ${Number(params.memoriseWindowDraws) || 30} draws, no smoothing`,
      boost: 'deep trees fitted to the training draws', catboost: 'deep unregularised trees' }[f.memorise] };
  })();
  // the LSTM card covers two rows; LSTM Smoothed has no memorise twin (it would be LSTM Base's)
  const sampled = sampledGame
    ? f.rows.filter((r) => r !== 'KenoSubsetTuning').map((row) => ({ row, temperature: Object.prototype.hasOwnProperty.call(temps, row) ? temps[row] : 1, set: Object.prototype.hasOwnProperty.call(temps, row) }))
    : [];
  return { sampled, sampledWhy: sampledGame ? null : (isMarket(game) ? 'no variant rows on the market games' : 'no sampled rows on a positional game (digits in drawn order)'), memorise };
}

// --- manual overrides (roadmap step 3, 8 Nov 2026) ---------------------------------------------------------
// config/paramOverrides.json, read by the predictor (src/ParamOverrides.py) and written here only:
//   {"version": 1, "games": {"<game>": {"overrides": {"<key>": {value, rows, tuned, by, at, note}}, "fresh": {"<row>": at}}}}
// An override wins over bestParams_<game>.json until it is released; the tuners keep writing their file underneath.
// A key "sampleTemperatures/<row>" sets that row's sample temperature. "fresh" asks a deep-learning row to train once
// from new weights; the predictor records each request it honoured in data/models/fresh-<game>.json.
const OVERRIDES_FILE = path.join('config', 'paramOverrides.json');
const TEMPERATURE = 'sampleTemperatures/';
const NOTE_MAX = 200;
const DL_ROWS = ['LSTM Base Model', 'LSTM Smoothed Model', ...DL_PREFIXES.map(([, row]) => row)];
const DL_PREFIX_OF = Object.fromEntries(DL_PREFIXES.map(([prefix, row]) => [row, prefix]));
const has = (o, k) => Object.prototype.hasOwnProperty.call(o, k);

function readJson(file, fallback) {
  try { return JSON.parse(fs.readFileSync(file, 'utf-8')); } catch (e) {
    if (e.code === 'ENOENT') return fallback;
    throw e;
  }
}
function readOverrides(root) {
  const data = readJson(path.join(root, OVERRIDES_FILE), {});
  return data && typeof data === 'object' && data.games && typeof data.games === 'object' ? data : { version: 1, games: {} };
}
function gameOverrides(root, game) {
  const g = readOverrides(root).games[game] || {};
  return { overrides: g.overrides && typeof g.overrides === 'object' ? g.overrides : {}, fresh: g.fresh && typeof g.fresh === 'object' ? g.fresh : {} };
}
function writeOverrides(root, data) {
  const file = path.join(root, OVERRIDES_FILE);
  fs.mkdirSync(path.dirname(file), { recursive: true });
  const tmp = `${file}.tmp`;
  fs.writeFileSync(tmp, `${JSON.stringify(data, null, 1)}\n`);
  fs.renameSync(tmp, file);
}
// the fresh-retrain requests the predictor has honoured (data/models/fresh-<game>.json, written by Predictor.py)
function freshDone(root, game) {
  try { return readJson(path.join(root, 'data', 'models', `fresh-${game}.json`), {}) || {}; } catch (e) { return {}; }
}

// The file with every override in place: what the predictor serves (the same merge as ParamOverrides.apply).
function served(params, overrides) {
  const out = { ...(params || {}) };
  Object.keys(overrides || {}).sort().forEach((key) => {
    const rec = overrides[key];
    if (!rec || typeof rec !== 'object' || !has(rec, 'value')) return;
    if (key.startsWith(TEMPERATURE)) {
      const table = out.sampleTemperatures && typeof out.sampleTemperatures === 'object' ? out.sampleTemperatures : {};
      out.sampleTemperatures = { ...table, [key.slice(TEMPERATURE.length)]: rec.value };
    } else out[key] = rec.value;
  });
  return out;
}

// The settings shared by several rows that an override may set, with the rows each one moves.
const SHARED_TARGETS = {
  yearsOfHistory: { type: 'int', min: 1, max: 40, rows: (p) => DL_ROWS.filter((r) => !DL_PREFIX_OF[r] || !has(p, `${DL_PREFIX_OF[r]}_yearsOfHistory`)) },
  memoriseWindowDraws: { type: 'int', min: 2, max: 10000, rows: () => [] },
  useMemoriseRows: { type: 'bool', rows: () => [] },
};
// The kind of a stored value: what the tuners' search spaces say of the key (hyperoptSpaces.json, any tuner and any game),
// then what the file holds. Until 2026-12-28 it was the stored value alone, and JSON has one kind of number: a setting
// stored as 1.0 (most of them since the reset of 23 Dec 2026) read as a whole number and refused 0.85.
const SPACES_FILE = path.join(__dirname, 'hyperoptSpaces.json');
let kindsCache = null;
function kinds() {
  let mtime = 0;
  try { mtime = fs.statSync(SPACES_FILE).mtimeMs; } catch (e) { return {}; }
  if (!kindsCache || kindsCache.mtime !== mtime) {
    const found = {};
    try {
      const text = fs.readFileSync(SPACES_FILE, 'utf-8');
      Object.values(JSON.parse(text)).forEach((rows) => Object.values(rows).forEach((games) => Object.values(games).forEach((knobs) => knobs.forEach((k) => {
        if (k.kind === 'float' || (k.kind === 'int' && !found[k.key])) found[k.key] = k.kind;
      }))));
      // a list held to one fraction, 0.0, is a fraction only in the text (the file is written by Python)
      for (const m of text.matchAll(/"choices": \[([^\]]*)\], "key": "(\w+)"/g)) if (/^[\d., -]*\d\.\d/.test(m[1])) found[m[2]] = 'float';
    } catch (e) { /* a file that does not read says nothing: the stored value decides */ }
    kindsCache = { mtime, found };
  }
  return kindsCache.found;
}
const kindOf = (key, v) => { const stored = typeOf(v); return stored === 'int' || stored === 'float' ? kinds()[key] || stored : stored; };
const typeOf = (v) => (typeof v === 'boolean' ? 'bool' : typeof v === 'number' ? (Number.isInteger(v) ? 'int' : 'float') : typeof v === 'string' ? 'string' : null);

// What overriding `key` in this game means: { rows, type, tuned, dl (rows that retrain from new weights) } or
// { error }. Only a setting the page shows can be set: a key in the file, a model's switch, a shared setting, or a row's
// sample temperature on a game with sampled rows. Lists and objects are not editable here.
function targetOf(game, params, key) {
  const p = params || {};
  if (typeof key !== 'string' || !key || key.length > 120) return { error: 'name a setting' };
  if (key.startsWith(TEMPERATURE)) {
    const row = key.slice(TEMPERATURE.length);
    if (!SAMPLED_GAMES.includes(game)) return { error: `${game} has no sampled rows` };
    if (!FAMILIES.some((f) => appliesTo(f, game) && f.rows.includes(row)) || row === 'KenoSubsetTuning') return { error: `no row called ${row}` };
    const temps = p.sampleTemperatures && typeof p.sampleTemperatures === 'object' ? p.sampleTemperatures : {};
    return { rows: [row], type: 'float', min: 0, minOpen: true, max: 100, tuned: has(temps, row) ? temps[row] : null, dl: [] };
  }
  if (SHARED_TARGETS[key]) {
    const t = SHARED_TARGETS[key];
    const rows = t.rows(p);
    return { rows, type: t.type, min: t.min, max: t.max, tuned: has(p, key) ? p[key] : null, dl: key === 'yearsOfHistory' ? rows : [] };
  }
  if (RECORDS.includes(key) || SHARED.some((x) => x.key === key)) return { error: `${key} cannot be overridden here` };
  if (unreadOn(game, key)) return { error: `${key} cannot be overridden here: it is stored but ${unreadOn(game, key)}` };
  const f = familyOf(key);
  if (!f || !appliesTo(f, game)) return { error: `${key} is not a setting of a model ${game} runs` };
  const isSwitch = (f.switches || []).includes(key);
  // a setting with a default in the code (the validation share) can be set though the file does not hold it
  if ((f.defaulted || []).includes(key) && isValidation(key)) {
    return { rows: f.rows, type: 'float', min: 0, max: VALIDATION_MAX, tuned: has(p, key) ? p[key] : null, dl: f.rows.filter((r) => DL_ROWS.includes(r)) };
  }
  if (!isSwitch && !has(p, key)) return { error: `${key} is not in bestParams_${game}.json` };
  const type = isSwitch ? 'bool' : kindOf(key, p[key]);
  if (!type) return { error: `${key} holds a list or an object, which cannot be edited here` };
  const rows = key === 'labelSmoothing' ? ['LSTM Smoothed Model'] : f.rows;
  return { rows, type, min: type === 'int' || type === 'float' ? 0 : undefined, tuned: has(p, key) ? p[key] : null, dl: rows.filter((r) => DL_ROWS.includes(r)) };
}

// The value as the override stores it, or { error }: same kind as the tuned value; numbers finite and not negative.
function checkValue(t, value) {
  if (t.type === 'bool') return typeof value === 'boolean' ? { value } : { error: 'the value is true or false' };
  if (t.type === 'string') {
    return typeof value === 'string' && value.trim() && value.length <= 64 ? { value: value.trim() } : { error: 'the value is a word of at most 64 characters' };
  }
  if (typeof value !== 'number' || !Number.isFinite(value)) return { error: 'the value is a number' };
  if (t.type === 'int' && !Number.isInteger(value)) return { error: 'the value is a whole number' };
  if (t.min !== undefined && (t.minOpen ? value <= t.min : value < t.min)) return { error: `the value is ${t.minOpen ? 'above' : 'at least'} ${t.min}` };
  if (t.max !== undefined && value > t.max) return { error: `the value is at most ${t.max}` };
  return { value };
}

// When the change is used: the game's next predictor run (jobs.js: crypto 00:05 UTC, the lottery games 06:00 Brussels,
// the stocks 18:05 Brussels on weekdays).
const nextRun = (game) => (game.startsWith('crypto') ? 'the next crypto run (00:05 UTC)' : game.startsWith('shares') ? 'the next stocks run (18:05, Monday to Friday)' : 'the next lottery run (06:00)');
const retrainText = (game, rows) => (rows.length
  ? ` ${rows.map((r) => r.replace(/ Model$/, '')).join(', ')} ${rows.length === 1 ? 'trains' : 'train'} from new weights on ${nextRun(game)}, so that run takes longer than usual.`
  : '');
const shown = (v) => (typeof v === 'string' ? v : JSON.stringify(v));

// Asks for a training from new weights: each row's request in the game's entry (in place)
function askFresh(entry, rows, at) {
  if (!rows.length) return;
  entry.fresh = entry.fresh || {};
  rows.forEach((row) => { entry.fresh[row] = at; });
}
// The same request on its own (28 Dec 2026): Apply on Hyperopts writes a row's settings into the tuners' file, not as an override
function requestFresh(root, game, rows, now = new Date()) {
  if (!rows.length) return;
  const data = readOverrides(root);
  askFresh(data.games[game] || (data.games[game] = {}), rows, now.toISOString());
  data.version = 1;
  writeOverrides(root, data);
}

// Sets one override; { ok, message, detail } or { ok: false, status, message }.
function setOverride(root, game, key, value, note, user, now = new Date()) {
  if (!GAMES.includes(game)) return { ok: false, status: 404, message: 'unknown game' };
  const { params } = readParams(root, game);
  const t = targetOf(game, params, key);
  if (t.error) return { ok: false, status: 400, message: t.error };
  const v = checkValue(t, value);
  if (v.error) return { ok: false, status: 400, message: `${key}: ${v.error}` };
  if (note !== undefined && note !== null && typeof note !== 'string') return { ok: false, status: 400, message: 'the note is text' };
  const at = now.toISOString();
  const data = readOverrides(root);
  const entry = data.games[game] || (data.games[game] = {});
  entry.overrides = entry.overrides || {};
  entry.overrides[key] = { value: v.value, rows: t.rows, tuned: t.tuned, by: String(user || 'admin').slice(0, 64), at, ...(note && note.trim() ? { note: note.trim().slice(0, NOTE_MAX) } : {}) };
  askFresh(entry, t.dl, at);
  data.version = 1;
  writeOverrides(root, data);
  return { ok: true, detail: `${game} ${key} = ${shown(v.value)}`,
    message: `${key} is set to ${shown(v.value)} for ${game}; it wins over the tuners until it is removed. Used from ${nextRun(game)}.${retrainText(game, t.dl)}` };
}

// Releases one override: the tuned value is served again from the next run.
function releaseOverride(root, game, key, user, now = new Date()) {
  if (!GAMES.includes(game)) return { ok: false, status: 404, message: 'unknown game' };
  const data = readOverrides(root);
  const entry = data.games[game];
  if (!entry || !entry.overrides || !has(entry.overrides, key)) return { ok: false, status: 409, message: `${key} has no manual value for ${game} (removed already?)` };
  const rec = entry.overrides[key];
  delete entry.overrides[key];
  // a deep-learning row trains from new weights again: its value goes back to the tuned one
  const { params } = readParams(root, game);
  const t = targetOf(game, params, key);
  // a key the rows never read (UNREAD): its manual value changed nothing, so its removal retrains nothing (2026-12-23)
  const unread = unreadOn(game, key);
  const dl = unread ? [] : t.error ? (rec.rows || []).filter((r) => DL_ROWS.includes(r)) : t.dl;
  askFresh(entry, dl, now.toISOString());
  writeOverrides(root, data);
  if (unread) {
    return { ok: true, detail: `${game} ${key} released by ${String(user || 'admin').slice(0, 64)}`,
      message: `The manual value of ${key} is removed for ${game}. The setting is stored but ${unread}, so the manual value had no effect and nothing retrains.` };
  }
  return { ok: true, detail: `${game} ${key} released by ${String(user || 'admin').slice(0, 64)}`,
    message: `The manual value of ${key} is removed for ${game}: the tuned value${t.tuned === null || t.tuned === undefined ? ' (or the code default)' : ` ${shown(t.tuned)}`} is used again from ${nextRun(game)}.${retrainText(game, dl)}` };
}

// One game's view. params: the parsed file (null when there is none); stat: its fs.Stats or null; manual: the game's
// overrides and fresh requests ({ overrides, fresh, done }).
function parametersView(game, params, stat = null, now = new Date(), manual = {}) {
  const p = params && typeof params === 'object' ? params : {};
  const overrides = manual.overrides || {};
  const fresh = manual.fresh || {};
  const done = manual.done || {};
  const live = served(p, overrides);
  const ov = (key) => {
    const r = overrides[key];
    return r && typeof r === 'object' && has(r, 'value') ? { value: r.value, by: r.by || null, at: r.at || null, note: r.note || null } : null;
  };
  const gates = p.tuningGate && typeof p.tuningGate === 'object' ? p.tuningGate : {};
  const scores = p.modelScores && typeof p.modelScores === 'object' ? p.modelScores : {};
  const families = FAMILIES.filter((f) => appliesTo(f, game));
  const byFamily = new Map(families.map((f) => [f, []]));
  const unassigned = [];
  const unread = [];
  Object.keys(p).forEach((key) => {
    if (RECORDS.includes(key) || SHARED.some((s) => s.key === key)) return;
    if (unreadOn(game, key)) { unread.push({ key, value: p[key], note: unreadOn(game, key) }); return; }
    const f = familyOf(key);
    if (f && byFamily.has(f)) byFamily.get(f).push(key);
    else unassigned.push({ key, value: p[key], note: f ? `belongs to ${f.rows[0]}, which this game does not run` : null });
  });
  const editable = (key) => !targetOf(game, p, key).error;
  const cards = families.map((f) => {
    const keys = byFamily.get(f);
    const switches = (f.switches || []).map((key) => ({ key, value: has(p, key) ? p[key] : null, set: has(p, key), override: ov(key), editable: editable(key) }));
    const switchKeys = new Set(switches.map((s) => s.key));
    const list = keys.filter((k) => !switchKeys.has(k)).map((key) => ({ key, value: p[key], read: true, note: noteOf(f, key), override: ov(key), editable: editable(key), type: kindOf(key, p[key]) }));
    // the settings the code has a default for and the file does not hold: shown as not set, and settable
    (params && typeof params === 'object' ? f.defaulted || [] : []).filter((key) => !has(p, key)).forEach((key) => list.push({ key, value: VALIDATION_DEFAULT, unset: true, read: true, note: noteOf(f, key), override: ov(key), editable: true, type: 'float' }));
    const storedCount = list.filter((l) => !l.unset).length;
    const gate = f.rows.map((r) => ({ row: r, ...gateOf(gates[r]) })).filter((g) => g.date || g.decision);
    const score = f.rows.map((r) => ({ row: r, score: typeof scores[r] === 'number' ? scores[r] : null })).filter((s) => s.score !== null);
    const variants = variantsOf(f, game, live);
    const temps = p.sampleTemperatures && typeof p.sampleTemperatures === 'object' ? p.sampleTemperatures : {};
    variants.sampled = variants.sampled.map((s) => ({ ...s, temperature: has(temps, s.row) ? temps[s.row] : 1, set: has(temps, s.row), key: `${TEMPERATURE}${s.row}`, override: ov(`${TEMPERATURE}${s.row}`) }));
    const retrain = f.rows.filter((r) => DL_ROWS.includes(r) && fresh[r]).map((r) => ({ row: r, asked: fresh[r], pending: done[r] !== fresh[r] }));
    const manualCount = list.filter((l) => l.override).length + switches.filter((x) => x.override).length + variants.sampled.filter((x) => x.override).length;
    return {
      id: f.rows[0].toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, ''),
      title: f.title || f.rows.join(' and '), group: f.group, rows: f.rows, switches, params: list,
      stored: storedCount + switches.filter((x) => x.set).length, gates: gate, scores: score, variants, retrain, manual: manualCount,
      deepLearning: f.rows.some((r) => DL_ROWS.includes(r)),
      // the card's rows a backtest can be started for (backtests.js / RunBacktest.py)
      backtest: f.rows.filter((r) => require('./backtests').canBacktest(game, r)),
      // their draw limits (the deep-learning rows: 3 by default, 30 at most, on the GPU worker)
      backtestLimits: Object.fromEntries(f.rows.filter((r) => require('./backtests').canBacktest(game, r))
        .map((r) => [r, require('./backtests').limitsFor(r, Boolean(require('./workers').configOf('cpu')))])),
    };
  });
  // a card is shown when it has something to show; an untuned row's card (the foundation rows) also when the game has
  // a file at all, as the validation share is: nothing is ever stored for it, and its switch would have no place
  const untuned = new Set(params && typeof params === 'object' ? families.filter((f) => f.untuned).map((f) => f.rows[0]) : []);
  const shownCard = (c) => Boolean(c.stored || c.gates.length || c.manual || c.params.length || untuned.has(c.rows[0]));
  const groups = GROUP_ORDER.map((label) => ({ label, cards: cards.filter((c) => c.group === label && shownCard(c)) }))
    .filter((g) => g.cards.length);
  // the models this game can run that have nothing in the file: they run entirely on their code defaults
  const empty = cards.filter((c) => !shownCard(c)).map((c) => c.title);
  const shared = SHARED.map((s) => ({ key: s.key, value: has(p, s.key) ? p[s.key] : null, set: has(p, s.key), note: s.note, override: ov(s.key),
    editable: !!SHARED_TARGETS[s.key], type: SHARED_TARGETS[s.key] ? SHARED_TARGETS[s.key].type : null, retrains: SHARED_TARGETS[s.key] ? targetOf(game, p, s.key).dl : [] }));
  // every override of the game in one list, including one whose setting is no longer shown (so it can be released)
  const active = Object.keys(overrides).filter((k) => ov(k)).sort().map((key) => {
    const t = targetOf(game, p, key);
    // unread (2026-12-23): the override is on a key its rows store without reading - it has no effect, and removing it retrains nothing
    return { key, ...ov(key), tuned: t.error ? (overrides[key].tuned ?? null) : t.tuned, rows: overrides[key].rows || [], orphan: !!t.error,
      unread: unreadOn(game, key),
      retrains: unreadOn(game, key) ? [] : t.error ? (overrides[key].rows || []).filter((r) => DL_ROWS.includes(r)) : t.dl };
  });
  return {
    game, group: isMarket(game) ? 'Markets' : 'Lottery', builtAt: now.toISOString(),
    file: { name: `bestParams_${game}.json`, exists: !!params, modified: stat ? stat.mtime.toISOString() : null, keys: Object.keys(p).length },
    shared, groups, empty, unread, unassigned, overrides: active, nextRun: nextRun(game),
    variants: { sampled: SAMPLED_GAMES.includes(game), memorise: !isMarket(game) && live.useMemoriseRows !== false },
  };
}

// The file as the predictor reads it; null when the game has none yet (a game not tuned since a switch).
function readParams(root, game) {
  const file = path.join(root, `bestParams_${game}.json`);
  try {
    const stat = fs.statSync(file);
    return { params: JSON.parse(fs.readFileSync(file, 'utf-8')), stat };
  } catch (e) {
    if (e.code === 'ENOENT') return { params: null, stat: null };
    throw e;
  }
}

function gameView(root, game) {
  const { params, stat } = readParams(root, game);
  const g = gameOverrides(root, game);
  return parametersView(game, params, stat, new Date(), { ...g, done: freshDone(root, game) });
}

// GET /api/admin/parameters/:game (admin only: install is called inside admin.js's guard). The two POSTs (set and
// release an override) are installed by system.js, which has the form token, the JSON body and the audit log.
function install(app, { root, answer }) {
  app.get('/api/admin/parameters/:game', (req, res) => answer(res, () => {
    const game = String(req.params.game || '');
    if (!GAMES.includes(game)) return { error: 'unknown game', status: 404 };
    return gameView(root, game);
  }));
}

module.exports = { GAMES, FAMILIES, SHARED, UNREAD, UNREAD_ON_SETS, unreadOn, RECORDS, OVERRIDES_FILE, familyOf, parametersView, readParams, readOverrides, gameOverrides,
  served, targetOf, checkValue, setOverride, releaseOverride, requestFresh, retrainText, gameView, install };
