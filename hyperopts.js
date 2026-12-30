'use strict';
// Hyperopts started from the admin pages (11 Nov 2026; docs/operations.md, The workers). One tuner on one game
// (and, where the tuner has several rows, one row), run on a worker beside the schedule (no process.lock here):
//   deep learning  HyperoptDeepLearning.py, one model, on the GPU worker (workers.js gpu lane, the deep-learning
//                  backtests' queue) - since 11 Nov 2026
//   statistics, boosting, ensemble, quantum, RL  the other five tuners (12 Nov 2026), on the CPU worker (the
//                  DL360, workers.js cpu lane, the statistical and boosting backtests' queue) - or on this server in a
//                  folder of its own when the DL360 does not come up (the fallback; worker/remote-hyperopt.sh)
//
// Record only (the decision): the run writes nothing that is served. The worker's copy of
// bestParams_<game>.json is thrown away; the tuner's --result-file (src/TuningResult.py) comes back as
// config/hyperopts/<id>.result.json (per study: trials done, what is scored now, this run's best, the gate's verdict and
// what it would write), and the page shows it. Apply writes that - the gate's, or this run's best trial against the
// gate where the tuner offers it - with the gate's record into bestParams_<game>.json on this server; the next pipeline
// run commits it (its git add -A), as every tuner write. Apply is refused while a job holds process.lock (a tuner or
// the predictor may be writing the same file), and warns when a value it would replace was changed since the run
// started (the served file is snapshotted then).
//
// The variety line (12 Nov 2026): a setting - config/tuning.json {"varietyLine"} is what the weekly chain uses
// (src/TuningResult.load_variety_line), and every run from this page passes its own (--variety-line, the form's field,
// the setting by default).
//
// History (2026-12-22; src/StudyArchive.py, docs/tuning.md): every start says "continue" (the default: the row's
// study keeps its trials) or "start fresh" - the study's trials are archived (data/hyperoptArchive/ on the machine
// that runs it) and removed before the run, and what is served and the gate's records stay. Each machine that tunes
// has its own db.sqlite3 (this server for the weekly chain, the GPU worker, the DL360, the fallback folder), so a
// fresh start is a stamp on the row: config/hyperoptFresh.json {"<tuner>/<row>/<game>/<aim>/<tag>": {at, by}}. The run
// gets it as --history-from, every later run of the row gets it again, and the weekly chain's tuners read the file
// themselves: the row's study is started fresh once on each machine, the first time it is opened there after the
// stamp. Since 23 Dec 2026 the choice a form opens on is what the row's tuner does by itself (historyOwn): the boosting,
// quantum, RL and ensemble tuners and the lottery rows of the statistics tuner start their studies fresh on every run
// (they score a fixed design; no earlier trial is read), so "continue" reaches them as --continue-history; deep
// learning, GARCH and the Regime HMM continue. This one switch replaces the deep-learning form's "Fresh" (a new run counter on the same study) and the
// "new, empty study" of the search ranges (a study beside the old one, named n<time>).
//
// Files (all gitignored, under config/hyperopts/): <id>.json the request and its status (the server writes it,
// remote-hyperopt.sh marks running/done/failed/stopped), <id>.result.json the tuner's result, <id>.served.json the
// served file when the run was queued. The run's output: log/hyperopts/<id>.log.
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');

const DIR = path.join('config', 'hyperopts');
const LOG_DIR = path.join('log', 'hyperopts');
const SETTINGS_FILE = path.join('config', 'tuning.json');
const KEPT = 100;
const GAMES = ['lotto', 'euromillions', 'eurodreams', 'vikinglotto', 'jokerplus', 'pick3', 'keno'];
const MARKETS = ['crypto', 'shares', 'cryptoweek', 'sharesweek'];
// the month games (1 Dec 2026): the statistics tuner only, and only from this page - the weekend chain does not name
// them (HyperoptStatistics.BY_HAND_GAME_CONFIG)
const MONTHS = ['cryptomonth', 'sharesmonth'];
const POSITIONAL = ['pick3', 'jokerplus', ...MARKETS, ...MONTHS];
// HyperoptDeepLearning.MODEL_DISPLAY_NAMES (test/hyperopts.test.js checks it against the file)
const MODELS = {
  lstm_model: 'LSTM Base Model',
  tcn_model: 'TCN Base Model',
  unified_lstm_tcn_model: 'UnifiedLstmTcn Model',
  unified_lstm_gru_tcn_model: 'UnifiedLstmGruTcn Model',
  transformer_model: 'Transformer Model',
  gnn_model: 'GNN Model',
  autoencoder_model: 'Autoencoder Model',
};
// the variety line, as a percentage on the form (src/TuningResult.clamp_line: 50-100%, 95 by default)
const VARIETY = { default: 95, min: 50, max: 100, integer: false };
const common = (trials, days, trialTimeout, se, maxDays = 1000) => ({
  trials: { default: trials, min: 1, max: 200, integer: true },
  days: { default: days, min: 5, max: maxDays, integer: true },
  trialTimeout: { default: trialTimeout, min: 60, max: 6 * 3600, integer: true },
  gateSeMargin: { default: se, min: 0, max: 5, integer: false },
});
// the deep-learning form's fields: {default, min, max} - the defaults are the tuner's own (HyperoptDeepLearning.py,
// src/DeepLearningTuning.py)
// trials 12 since 2026-12-23 (15 until then): the points of the row's fixed design (src/DeepLearningTuning.TRIALS). days: 3 under
// the skill aim, 5 under the variety aim when the form names none (DAYS_BY_AIM; parse) - the field's own default is the skill aim's.
const DAYS_BY_AIM = { skill: 3, variety: 5 };
const FIELDS = {
  trials: { default: 12, min: 1, max: 100, integer: true },
  days: { default: DAYS_BY_AIM.skill, min: 1, max: 30, integer: true },
  trainSeconds: { default: 240, min: 30, max: 3600, integer: true },
  pruneAfterDays: { default: 2, min: 0, max: 30, integer: true },
  trialTimeout: { default: 7200, min: 600, max: 6 * 3600, integer: true },
  gateSeMargin: { default: 1, min: 0, max: 5, integer: false },
};
// The deep-learning tuner's aim (14 Nov 2026; src/DeepLearningTuning.AIMS): variety - how much the tickets
// follow the input, within a tolerance of the counts' loss (nats of mean excess validation loss) - or skill, the score
// until then (minus the excess loss). Each aim has its own Optuna studies. A record from before has no aim: skill.
const AIMS = { variety: 'Variety: tickets that follow the input, within the loss tolerance', skill: 'Skill: the lowest loss against the counts' };
const AIM_DEFAULT = 'variety';
const TOLERANCE = { default: 0.025, min: 0.001, max: 1, integer: false };
const aimOf = (p) => (p && p.tuner && p.tuner !== 'deeplearning' ? null : p && p.aim === 'variety' ? 'variety' : 'skill');
const num = (v) => String(v);
// Trials and draws left to the tuner (2026-12-23). The tuners hold their own tables since the default search of 22 Dec
// 2026 - points of the fixed design per row, scored draws per game - and a run that passes no -t / -d gets them. The form
// shows those numbers (each tuner's `own`, held against the Python tables by test/hyperopts.test.js); a field left at them, or
// not named at all, is recorded in `defaulted` and its argument is not passed. A record from before has no such list:
// its numbers are passed as they were.
const DESIGN_FIELDS = ['trials', 'days'];
const asked = (p, k, flag) => ((p.defaulted || []).includes(k) ? [] : [flag, num(p[k])]);
const STAT_TRIALS = {   // HyperoptStatistics.ROW_TRIALS
  Markov: 8, MarkovMonteCarlo: 8, MarkovBayesian: 6, MarkovBayesianEnhanced: 6, PoissonMarkov: 2, PoissonMonteCarlo: 1, LaPlaceMonteCarlo: 1, HybridStatistical: 1,
  KenoSubsetTuning: 8, Garch: 4, RegimeHmm: 10,
};
const STAT_HAND_TRIALS = 4;   // HyperoptStatistics.HAND_TRIALS: a row of one point whose ranges a run opens without naming a count
const STAT_DAYS = {   // HyperoptStatistics.SCORED_DAYS; 90 for the month games and the keno sub-selections
  keno: 360, pick3: 360, jokerplus: 360, crypto: 360, shares: 360, lotto: 300, euromillions: 300, eurodreams: 150, vikinglotto: 150, cryptoweek: 100, sharesweek: 200,
};
const RL_DAYS = { keno: 80, pick3: 80 };   // HyperoptRLTicket.TICKET_DAYS; 40 elsewhere
// Search ranges (1 Dec 2026; src/SearchRanges.py): hyperoptSpaces.json lists what each row's objective searches
// on each game ({tuner: {row: {game: [{key, kind, low, high, step?, log?} | {key, kind: 'choice', choices}]}}}, written by
// python3 -m src.SearchRanges --write and checked against the tuners by the tests). A run may name another minimum and
// maximum for the number knobs (--ranges) and, since 6 Dec 2026, the values to keep of a list knob (--choices); such a run gets a study of its own, one per set of ranges (--study-tag
// r<hash>). Kept on 2026-12-22, when "new study" (an empty one, n<time>) gave way to "History: start fresh": a list
// held to other values cannot share a study at all (Optuna refuses a categorical whose choices changed), and the
// remembered ranges of a row continue their own study run after run. A run again of an old n<time> run still carries
// that study on. A tuner without an entry there offers no ranges: the ensemble tuner, whose search is over which
// rows to include, not over numbers.
const SPACES_FILE = path.join(__dirname, 'hyperoptSpaces.json');
const RANGE_MAX = 1e9;
// A list value as the command line names it (src/SearchRanges.py _same): a number, true, false, none or a word
const choiceToken = (c) => (c === null ? 'none' : String(c));
const CHOICE_TOKEN = /^[A-Za-z0-9._-]+$/;
let spacesCache = null;
function spaces() {
  let mtime = 0;
  try { mtime = fs.statSync(SPACES_FILE).mtimeMs; } catch (e) { return {}; }
  if (!spacesCache || spacesCache.mtime !== mtime) {
    let data = {};
    try { data = JSON.parse(fs.readFileSync(SPACES_FILE, 'utf-8')); } catch (e) { data = {}; }
    spacesCache = { mtime, data };
  }
  return spacesCache.data;
}
// The file leaves a bound of 0 out (src/SearchRanges.ProbeTrial drops it with the empty fields): a number knob without one
// is 0 there (2026-12-23 - the Bayesian rows' minimum is held at 0..0).
const spaceOf = (tuner, model, game) => (((spaces()[tuner] || {})[model] || {})[game] || []).map((k) => (k.kind === 'choice' ? k : { ...k, low: k.low ?? 0, high: k.high ?? 0 }));
// The form's ranges, checked against the row's knobs: {ranges: [{key, low, high, defaultLow, defaultHigh}]} - only
// those that differ from the tuner's own - or {error}
function rangesOf(tuner, model, game, raw) {
  if (raw === undefined || raw === null || raw === '') return { ranges: [] };
  if (typeof raw !== 'object' || Array.isArray(raw)) return { error: 'ranges are {key: {low, high}} or {key: {choices}}' };
  const knobs = Object.fromEntries(spaceOf(tuner, model, game).map((k) => [k.key, k]));
  const out = [];
  for (const key of Object.keys(raw).sort()) {
    const k = knobs[key];
    if (!k) return { error: `${key} is not a setting this row searches on ${game}` };
    if (k.kind === 'choice') {
      // a list knob (6 Dec 2026): held to some of the tuner's own values, in the tuner's order
      const picked = (raw[key] || {}).choices;
      if (!Array.isArray(picked)) return { error: `${key} is a list: name the values to keep, not a range` };
      const names = picked.map(choiceToken);
      const stray = names.find((n) => !k.choices.some((c) => choiceToken(c) === n));
      if (stray !== undefined) return { error: `${key}: ${stray} is not one of ${k.choices.map(choiceToken).join(', ')}` };
      const kept = k.choices.filter((c) => names.includes(choiceToken(c)));
      if (!kept.length) return { error: `${key}: keep at least one value` };
      if (kept.some((c) => !CHOICE_TOKEN.test(choiceToken(c)))) return { error: `${key}: its values cannot be named on a command line` };
      if (kept.length !== k.choices.length) out.push({ key, choices: kept, defaultChoices: k.choices });
      continue;
    }
    const low = Number((raw[key] || {}).low);
    const high = Number((raw[key] || {}).high);
    if ((raw[key] || {}).low === '' || (raw[key] || {}).high === '' || !Number.isFinite(low) || !Number.isFinite(high)) return { error: `${key}: the minimum and the maximum are numbers` };
    if (Math.abs(low) > RANGE_MAX || Math.abs(high) > RANGE_MAX) return { error: `${key}: a range stays within ${RANGE_MAX}` };
    if (k.kind === 'int' && !(Number.isInteger(low) && Number.isInteger(high))) return { error: `${key} is a whole number: so are its minimum and maximum` };
    if (low > high) return { error: `${key}: the minimum ${low} is above the maximum ${high}` };
    if (k.log && low <= 0) return { error: `${key} is searched on a log scale: its minimum is above 0` };
    if (low !== k.low || high !== k.high) out.push({ key, low, high, defaultLow: k.low, defaultHigh: k.high });
  }
  return { ranges: out };
}
// number ranges keep the tag they had before lists could be held (6 Dec 2026)
const rangeTag = (ranges) => `r${crypto.createHash('sha1').update(ranges.map((r) => (r.choices ? `${r.key},c,${r.choices.map(choiceToken).join(',')}` : `${r.key},${r.low},${r.high}`)).join(',')).digest('hex').slice(0, 10)}`;
const rangeText = (r) => (r.choices ? `${r.key} ${r.choices.map(choiceToken).join('/')}` : `${r.key} ${r.low}..${r.high}`);
const rangeArgs = (p) => [
  ...((p.ranges || []).some((r) => !r.choices) ? ['--ranges', p.ranges.filter((r) => !r.choices).map((r) => `${r.key},${num(r.low)},${num(r.high)}`).join(',')] : []),
  ...((p.ranges || []).some((r) => r.choices) ? ['--choices', p.ranges.filter((r) => r.choices).map((r) => `${r.key},${r.choices.length},${r.choices.map(choiceToken).join(',')}`).join(',')] : []),
  ...(p.studyTag ? ['--study-tag', p.studyTag] : []),
];
const tagged = (name, p) => (p.studyTag ? `${name}-${p.studyTag}` : name);
// History (2026-12-22): the stamp(s) the run's studies are started fresh for unless they already carry them
const historyArgs = (p) => [...(!p.fresh && historyOwn(p.tuner || 'deeplearning', p.model) === 'fresh' ? ['--continue-history'] : []), ...(p.historyFrom ? ['--history-from', p.historyFrom] : [])];
const gateArgs = (p) => (p.gate ? ['--gate-se-margin', num(p.gateSeMargin)] : ['--no-gate']);
const varietyArg = (p) => ['--variety-line', num(Math.round(p.varietyLine * 10) / 1000)];
// The tuners (test/hyperopts.test.js checks the rows and games against the Python files). Per tuner: its script, its
// lane, its rows (CLI name -> the tuningGate row / display name; '' = every row the tuner has for the game), the games
// a row applies to (rowGames; every game of the tuner otherwise), the form's fields, the gate's reference count (for
// the budget), its arguments and its study keys in the result file.
const TUNERS = {
  deeplearning: {
    label: 'Deep learning', script: 'HyperoptDeepLearning.py', lane: 'gpu', rowWord: 'Model', rows: MODELS, games: GAMES, rowGames: {},
    fields: FIELDS, references: 2,
    own: (model, game, aim) => ({ trials: FIELDS.trials.default, days: DAYS_BY_AIM[aim === 'variety' ? 'variety' : 'skill'] }), history: () => 'continue',
    args: (p) => ['-g', p.game, '-m', p.model, ...asked(p, 'trials', '-t'), ...asked(p, 'days', '-d'), '--train-seconds', num(p.trainSeconds),
      '--prune-after-days', num(p.pruneAfterDays), '--trial-timeout', num(p.trialTimeout), '--gate', p.gate ? 'true' : 'false',
      '--gate-se-margin', num(p.gateSeMargin), ...varietyArg(p),
      '--aim', aimOf(p), ...(aimOf(p) === 'variety' ? ['--loss-tolerance', num(p.lossTolerance ?? TOLERANCE.default)] : []), ...rangeArgs(p), ...historyArgs(p)],
    studyKeys: (p) => [tagged(studyKey(p.game, p.model, aimOf(p)), p)],
  },
  statistics: {
    label: 'Statistics', script: 'HyperoptStatistics.py', lane: 'cpu', rowWord: 'Strategy',
    rows: {
      Markov: 'Markov Model', MarkovMonteCarlo: 'MarkovMonteCarlo Model', MarkovBayesian: 'MarkovBayesian Model',
      MarkovBayesianEnhanced: 'MarkovBayesianEnhanched Model', PoissonMonteCarlo: 'PoissonMonteCarlo Model', PoissonMarkov: 'PoissonMarkov Model',
      LaPlaceMonteCarlo: 'LaplaceMonteCarlo Model', HybridStatistical: 'HybridStatisticalModel', KenoSubsetTuning: 'KenoSubsetTuning',
      Garch: 'GARCH Model', RegimeHmm: 'Regime HMM Model',
    },
    games: [...GAMES, ...MARKETS, ...MONTHS],
    rowGames: {
      KenoSubsetTuning: ['keno'], Garch: [...MARKETS, ...MONTHS], RegimeHmm: [...MARKETS, ...MONTHS],
      ...Object.fromEntries(['MarkovBayesian', 'MarkovBayesianEnhanced', 'PoissonMarkov', 'HybridStatistical'].map((r) => [r, GAMES.filter((g) => !POSITIONAL.includes(g))])),
    },
    fields: common(15, 90, 1200, 1), references: 2,
    // a row the search does not search scores its one configuration; ranges opened by hand give it STAT_HAND_TRIALS points
    own: (model, game, aim, ranges) => ({
      trials: STAT_TRIALS[model] === 1 && (ranges || []).some((r) => (r.choices ? r.choices.length > 1 : r.low < r.high)) ? STAT_HAND_TRIALS : STAT_TRIALS[model] ?? 15,
      days: model === 'KenoSubsetTuning' ? 90 : STAT_DAYS[game] ?? 90,
    }),
    history: (model) => (model === 'Garch' || model === 'RegimeHmm' ? 'continue' : 'fresh'),   // HyperoptStatistics.CONTINUED_ROWS
    args: (p) => ['-g', p.game, '-s', p.model, ...asked(p, 'trials', '-t'), ...asked(p, 'days', '-d'), '--trial-timeout', num(p.trialTimeout), ...gateArgs(p), ...varietyArg(p), ...rangeArgs(p), ...historyArgs(p)],
    studyKeys: (p) => [tagged(`${p.game}_${p.model}`, p)],
  },
  boost: {
    label: 'Boosting', script: 'HyperoptBoost.py', lane: 'cpu', rowWord: 'Model',
    rows: {
      XGBoost: 'XGBoost Model', XGBoostMultiLabel: 'XGBoostMultiLabel Model', LightGBM: 'LightGBM Model',
      LightGBMMultiLabel: 'LightGBMMultiLabel Model', CatBoost: 'CatBoost Model', CatBoostMultiLabel: 'CatBoostMultiLabel Model',
    },
    games: GAMES,
    rowGames: Object.fromEntries(['XGBoostMultiLabel', 'LightGBMMultiLabel', 'CatBoostMultiLabel'].map((r) => [r, GAMES.filter((g) => !POSITIONAL.includes(g))])),
    fields: common(8, 90, 1200, 1), references: 2,
    own: () => ({ trials: 8, days: 90 }), history: () => 'fresh',
    args: (p) => ['-g', p.game, '-s', p.model, ...asked(p, 'trials', '-t'), ...asked(p, 'days', '-d'), '--trial-timeout', num(p.trialTimeout), ...gateArgs(p), ...varietyArg(p), ...rangeArgs(p), ...historyArgs(p)],
    studyKeys: (p) => [tagged(`${p.game}_${p.model}`, p)],
  },
  ensemble: {
    label: 'Ensemble', script: 'HyperoptEnsemble.py', lane: 'cpu', rowWord: 'Row', rows: { '': 'SubsetEnsemble Model' }, games: GAMES, rowGames: {},
    // -t is the search's evaluations of row combinations (pure numpy over the stored predictions: minutes)
    fields: { trials: { default: 16384, min: 16, max: 100000, integer: true }, days: { default: 120, min: 10, max: 1000, integer: true },
      gateSeMargin: { default: 1, min: 0, max: 5, integer: false } },
    budget: () => 6 * 3600,
    // its search is an enumeration and its study only holds the ranking: every run starts it fresh, there is nothing to continue
    own: () => ({ trials: 16384, days: 120 }), history: () => 'fresh', alwaysFresh: true,
    args: (p) => ['-g', p.game, ...asked(p, 'trials', '-t'), ...asked(p, 'days', '-d'), ...gateArgs(p), ...varietyArg(p), ...(p.historyFrom ? ['--history-from', p.historyFrom] : [])],
    studyKeys: null,   // every study in the result file
  },
  quantum: {
    label: 'Quantum', script: 'HyperoptQuantum.py', lane: 'cpu', rowWord: 'Row',
    rows: { '': 'all three rows', quantum_kernel: 'QuantumMetaLearner Model', quantum_vqc: 'QuantumVQC Model', classical_svm: 'ClassicalSVM Model' },
    games: [...GAMES, 'crypto', 'shares'], rowGames: {},
    // seeds: a trial and a gate reference are each the mean of three fits (2026-12-22), and the time limit is one fit's
    fields: common(4, 300, 1800, 2.5), references: 2, seeds: 3,
    own: () => ({ trials: 4, days: 300 }), history: () => 'fresh',
    args: (p) => ['-g', p.game, ...(p.model ? ['-v', p.model] : []), ...asked(p, 'trials', '-t'), ...asked(p, 'days', '-d'), '--trial-timeout', num(p.trialTimeout), ...gateArgs(p), ...varietyArg(p), ...rangeArgs(p), ...historyArgs(p)],
    studyKeys: null,
  },
  rlticket: {
    label: 'RL ticket and position', script: 'HyperoptRLTicket.py', lane: 'cpu', rowWord: 'Rows', rows: { '': 'RL Ticket (lottery) or RL Position (markets)' },
    // no Joker+ (2026-12-23): HyperoptRLTicket.GAME_CONFIG has none, so a run of it tuned nothing
    games: [...GAMES.filter((g) => g !== 'jokerplus'), ...MARKETS], rowGames: {},
    // pure numpy, minutes not hours: no per-trial time limit of its own
    fields: { trials: { default: 4, min: 1, max: 500, integer: true }, days: { default: 40, min: 5, max: 1000, integer: true },
      gateSeMargin: { default: 1, min: 0, max: 5, integer: false } },
    budget: () => 6 * 3600,
    own: (model, game) => ({ trials: MARKETS.includes(game) ? 3 : 4, days: RL_DAYS[game] ?? 40 }), history: () => 'fresh',
    args: (p) => ['-g', p.game, ...asked(p, 'trials', '-t'), ...asked(p, 'days', '-d'), ...gateArgs(p), ...varietyArg(p), ...rangeArgs(p), ...historyArgs(p)],
    studyKeys: null,
  },
};
const tunerOf = (rec) => TUNERS[(rec && rec.tuner) || 'deeplearning'] || TUNERS.deeplearning;
// What a run of the row does without being told (2026-12-23): the design's points and scored draws, and its study's history
const ownOf = (tuner, model, game, aim, ranges) => TUNERS[tuner].own(model, game, aim, ranges);
function historyOwn(tuner, model) { return TUNERS[tuner] ? TUNERS[tuner].history(model) : 'continue'; }
const BUDGET_MAX = 14 * 24 * 3600;
// the run's wall-clock budget: every trial at its timeout, the gate's references (full trials), an hour to start - and
// on the DL360 half an hour more to switch it on
// A deep-learning run ends with the planted control of its result (2026-12-23, src/PlantedControl.py; HyperoptDeepLearning's
// --planted-control ladder): at most 3 strengths x 3 seeds x 2 warm-started days, each training capped at the run's train seconds
// (a minute beside each for loading and the learning check).
const PLANTED_RUNS = 18;
const plantedBudget = (p) => (tunerOf(p) === TUNERS.deeplearning ? PLANTED_RUNS * ((Number(p.trainSeconds) || FIELDS.trainSeconds.default) + 60) : 0);
const budgetOf = (p) => {
  const tn = tunerOf(p);
  const wake = tn.lane === 'cpu' ? 1800 : 0;
  if (tn.budget) return Math.min(BUDGET_MAX, tn.budget(p) + wake);
  return Math.min(BUDGET_MAX, (p.trials + (p.gate ? tn.references : 0)) * p.trialTimeout * (tn.seeds || 1) + 3600 + wake + plantedBudget(p));
};
const STATUSES = ['queued', 'running', 'done', 'failed', 'out of time', 'stopped', 'lost', 'cancelled', 'ended'];

const ID = /^[A-Za-z0-9_-]{1,80}$/;
const fileOf = (root, id, kind = '') => path.join(root, DIR, `${id}${kind ? `.${kind}` : ''}.json`);
function studyKey(game, model, aim = 'skill') {   // src/DeepLearningTuning.study_name
  return `${game}-${model}-${aim === 'variety' ? 'variety' : 'skill'}`;
}
function readJson(file) {
  try { return JSON.parse(fs.readFileSync(file, 'utf-8')); } catch (e) { return null; }
}
function writeJson(file, value) {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(`${file}.tmp`, `${JSON.stringify(value, null, 1)}\n`);
  fs.renameSync(`${file}.tmp`, file);
}
const readRecord = (root, id) => (ID.test(String(id || '')) ? readJson(fileOf(root, id)) : null);

// The variety line (config/tuning.json), as a percentage: VARIETY.default without one
function settings(root) {
  const v = Number((readJson(path.join(root, SETTINGS_FILE)) || {}).varietyLine);
  const pctv = Number.isFinite(v) ? (v > 1 ? v : v * 100) : VARIETY.default;
  return { varietyLine: pctv >= VARIETY.min && pctv <= VARIETY.max ? Math.round(pctv * 10) / 10 : VARIETY.default };
}
function saveSettings(root, body, user, now = new Date()) {
  const v = Number((body || {}).varietyLine);
  if (!Number.isFinite(v) || v < VARIETY.min || v > VARIETY.max) return { ok: false, status: 400, message: `the variety line is a percentage from ${VARIETY.min} to ${VARIETY.max}` };
  const before = settings(root).varietyLine;
  const file = path.join(root, SETTINGS_FILE);
  writeJson(file, { ...(readJson(file) || {}), varietyLine: Math.round(v * 10) / 1000, changedBy: String(user || 'admin').slice(0, 64), changedAt: now.toISOString() });
  return { ok: true, status: 200, message: `Variety line ${v}%: the weekly tuning uses it from its next run, and new hyperopts start with it`, detail: `${before}% -> ${v}%` };
}
// A row's remembered search ranges (7 Dec 2026): config/searchRanges.json {"<tuner>/<row>/<game>": {ranges, by, at}},
// ranges as the form sends them. The start form of that row on that game opens with them; they are kept or removed
// by a run started with "remember" ticked, and a run uses only what its own form sends. A remembered entry the tuner
// no longer accepts (a knob gone, a value no longer in its list) is left out when read.
const SAVED_FILE = path.join('config', 'searchRanges.json');
const savedKey = (tuner, model, game) => `${tuner}/${model}/${game}`;
function savedRanges(root, tuner, model, game) {
  const e = (readJson(path.join(root, SAVED_FILE)) || {})[savedKey(tuner, model, game)];
  if (!e || typeof e.ranges !== 'object' || !e.ranges) return null;
  const ranges = Object.entries(e.ranges).flatMap(([key, raw]) => rangesOf(tuner, model, game, { [key]: raw }).ranges || []);
  return ranges.length ? { ranges, by: typeof e.by === 'string' ? e.by : null, at: typeof e.at === 'string' ? e.at : null } : null;
}
// keeps the run's changed ranges for its row, or removes the row's entry when the run has none: 'kept', 'removed' or null
function rememberRanges(root, p, user, now = new Date()) {
  const file = path.join(root, SAVED_FILE);
  const all = readJson(file) || {};
  const key = savedKey(p.tuner, p.model, p.game);
  if (!(p.ranges || []).length) {
    if (!(key in all)) return null;
    delete all[key];
    writeJson(file, all);
    return 'removed';
  }
  all[key] = { ranges: Object.fromEntries(p.ranges.map((r) => [r.key, r.choices ? { choices: r.choices } : { low: r.low, high: r.high }])),
    by: String(user || 'admin').slice(0, 64), at: now.toISOString() };
  writeJson(file, all);
  return 'kept';
}
// A row's fresh starts (2026-12-22): config/hyperoptFresh.json {"<tuner>/<row>/<game>/<aim>/<tag>": {at, by, hyperopt, before}},
// `at` a UTC stamp of letters and digits (20261222T101500Z: remote-hyperopt.sh passes nothing else) - the key is
// src/StudyArchive.mark_key, and the tuners of the weekly chain read the file on this server themselves (load_marks:
// a fresh start whose record still says queued does not count for them yet, the entry `before` it does).
const FRESH_FILE = path.join('config', 'hyperoptFresh.json');
const STAMP = /^\d{8}T\d{6}Z$/;
const stampOf = (now) => now.toISOString().replace(/[-:]/g, '').replace(/\.\d+Z$/, 'Z');
const freshKey = (p, model = p.model) => `${p.tuner}/${model}/${p.game}/${aimOf(p) || ''}/${p.studyTag || ''}`;
function freshMarks(root) {
  const all = readJson(path.join(root, FRESH_FILE));
  return all && typeof all === 'object' && !Array.isArray(all) ? all : {};
}
const markAt = (all, key) => (all[key] && STAMP.test(String(all[key].at || '')) ? all[key].at : null);
const later = (a, b) => (a && b ? (a > b ? a : b) : a || b || null);
// What a run of the row passes as --history-from: the stamp of its last fresh start - its own or one of every row of
// the tuner on the game - and, for a run of every row (quantum's three), behind it the rows started fresh on their
// own since (row,stamp pairs: src/StudyArchive.parse_history). null: the row was never started fresh from the page.
function historyOf(root, p) {
  const all = freshMarks(root);
  const whole = markAt(all, freshKey(p, ''));
  if (p.model) return later(whole, markAt(all, freshKey(p)));
  const rows = Object.keys(TUNERS[p.tuner].rows).filter((r) => r && markAt(all, freshKey(p, r)) && markAt(all, freshKey(p, r)) > (whole || ''));
  const parts = [...(whole ? [whole] : []), ...rows.flatMap((r) => [r, markAt(all, freshKey(p, r))])];
  return parts.length ? parts.join(',') : null;
}
// The stamp a fresh start replaces is kept behind it (`before`), so a cancel puts it back: the earlier fresh start ran
// (or still waits), and a machine that has not opened the study since - this server's weekly chain - still owes it.
// Decided 2026-12-22; until then a cancel removed the row's key, and the earlier fresh start with it.
function markFresh(root, p, stamp, user, id) {
  const file = path.join(root, FRESH_FILE);
  const all = freshMarks(root);
  const key = freshKey(p);
  let before = markAt(all, key) ? all[key] : null;
  // what stands behind the replaced one matters only while that one can still be cancelled
  if (before && before.before && (readRecord(root, before.hyperopt) || {}).status !== 'queued') { const { before: gone, ...own } = before; before = own; }
  writeJson(file, { ...all, [key]: { at: stamp, by: String(user || 'admin').slice(0, 64), hyperopt: id, ...(before ? { before } : {}) } });
}
// the other runs that were handed this fresh start's stamp when they were queued: their arguments carry it
function carriers(root, rec) {
  if (!STAMP.test(String(rec.historyFrom || ''))) return [];
  const mine = allRecords(root).filter((r) => r.id !== rec.id && r.status !== 'cancelled' && (r.tuner || 'deeplearning') === (rec.tuner || 'deeplearning') && r.game === rec.game
    && String(r.historyFrom || '').split(',').includes(rec.historyFrom));
  // the one still to run first: it is what will remove the trials
  return [...mine.filter((r) => r.status === 'queued' || r.status === 'running'), ...mine.filter((r) => r.status !== 'queued' && r.status !== 'running')];
}
// A fresh start cancelled while it waited never ran: its stamp leaves the row - the one it replaced counts again -
// unless another run carries it. 'withdrawn': the row's stamp changed; 'carried': it stays, <by> will honour it;
// false: the row's stamp was not this run's (a later fresh start replaced it; this one is taken out from behind it).
function unmarkFresh(root, rec) {
  const all = freshMarks(root);
  const key = freshKey(rec);
  const chain = [];
  for (let e = all[key]; e && typeof e === 'object' && chain.length < 64; e = e.before) chain.push(e);
  const at = chain.findIndex((e) => e.hyperopt === rec.id);
  if (at < 0) return false;
  const by = carriers(root, rec);
  if (by.length) return { state: 'carried', by: by[0].id, waiting: by[0].status === 'queued' || by[0].status === 'running' };
  chain.splice(at, 1);
  const rebuilt = chain.reduceRight((before, e) => { const { before: gone, ...own } = e; return before ? { ...own, before } : own; }, null);
  if (rebuilt && markAt({ [key]: rebuilt }, key)) all[key] = rebuilt; else delete all[key];
  writeJson(path.join(root, FRESH_FILE), all);
  return at === 0 ? { state: 'withdrawn' } : false;
}
// The last run that carried a cancelled fresh start's stamp is cancelled too: nothing will honour the stamp on a
// worker, so it leaves the row as well. True when a stamp was withdrawn.
function releaseCarried(root, rec) {
  const stamps = String(rec.historyFrom || '').split(',').filter((x) => STAMP.test(x));
  let withdrawn = false;
  for (const [key, top] of Object.entries(freshMarks(root))) {
    if (!key.startsWith(`${rec.tuner || 'deeplearning'}/`) || key.split('/')[2] !== rec.game) continue;
    for (let e = top, n = 0; e && typeof e === 'object' && n < 64; e = e.before, n += 1) {
      const owner = stamps.includes(e.at) && typeof e.hyperopt === 'string' ? readRecord(root, e.hyperopt) : null;
      if (owner && owner.status === 'cancelled' && unmarkFresh(root, owner).state === 'withdrawn') withdrawn = true;
    }
  }
  return withdrawn;
}
function allRecords(root) {
  let names = [];
  try { names = fs.readdirSync(path.join(root, DIR)).filter((n) => /^[A-Za-z0-9_-]+\.json$/.test(n)); } catch (e) { return []; }
  return names.map((n) => readRecord(root, n.slice(0, -5))).filter((r) => r && r.id && r.game)
    .sort((a, b) => String(b.requestedAt || '').localeCompare(String(a.requestedAt || '')));
}

// The tuner's arguments for a record (remote-hyperopt.sh adds --save false and --result-file); records from before
// 12 Nov 2026 have no tuner and no variety line: the deep-learning tuner, the setting's default
function argsOf(rec) {
  return tunerOf(rec).args({ varietyLine: VARIETY.default, ...rec });
}

// The result file's studies of a record: the deep-learning tuner's one, or every study the tuner wrote
function studiesOf(root, rec) {
  const result = readJson(fileOf(root, rec.id, 'result'));
  const all = result && result.studies && typeof result.studies === 'object' ? result.studies : {};
  const keys = tunerOf(rec).studyKeys ? tunerOf(rec).studyKeys(rec) : Object.keys(all).sort();
  return keys.filter((k) => all[k]).map((k) => ({ key: k, ...all[k] }));
}

// What Apply writes for a study: {params, remove, scores, rows} - the gate's decision (the result file's params,
// remove, modelScores and rows; the deep-learning tuner's single record under the run's row), or this run's best trial
// (challengerParams) with the main row's record marked as applied against the gate
function writesOf(rec, study, what) {
  if (what === 'challenger') {
    const p = study.challengerParams;
    return p && typeof p === 'object' && Object.keys(p).length ? { params: p, remove: [], scores: {}, rows: {} } : null;
  }
  const params = study.params && typeof study.params === 'object' ? study.params : {};
  const remove = Array.isArray(study.remove) ? study.remove.filter((k) => typeof k === 'string') : [];
  const scores = study.modelScores && typeof study.modelScores === 'object' ? study.modelScores : {};
  if (!Object.keys(params).length && !remove.length) return null;
  const rows = study.rows && typeof study.rows === 'object' && Object.keys(study.rows).length ? study.rows
    : study.record ? { [study.row || rec.row]: study.record } : {};
  return { params, remove, scores, rows };
}
const mainRow = (rec, study) => study.row || rec.row;

// Apply's view of a finished study: what it would write, and which served values changed since the run started
function applyView(root, rec, study) {
  if (!study || study.status !== 'done') return null;
  const served = readJson(path.join(root, `bestParams_${rec.game}.json`)) || {};
  const before = readJson(fileOf(root, rec.id, 'served')) || {};
  const same = (x, y) => JSON.stringify(x) === JSON.stringify(y);
  const side = (w) => {
    if (!w) return null;
    const changes = [
      ...Object.keys(w.params).filter((k) => !same(served[k], w.params[k])).map((k) => ({ key: k, served: served[k] ?? null, value: w.params[k] })),
      ...w.remove.filter((k) => k in served).map((k) => ({ key: k, served: served[k], value: null, removed: true })),
      ...Object.keys(w.scores).filter((k) => !same((served.modelScores || {})[k], w.scores[k]))
        .map((k) => ({ key: `modelScores.${k}`, served: (served.modelScores || {})[k] ?? null, value: w.scores[k] ?? null, ...(w.scores[k] === null ? { removed: true } : {}) })),
    ];
    const keys = [...Object.keys(w.params), ...w.remove];
    return { changes, changedSince: keys.filter((k) => !same(served[k], before[k])), rows: Object.keys(w.rows) };
  };
  return { gate: side(writesOf(rec, study, 'gate')), challenger: study.decision === 'replaced' ? null : side(writesOf(rec, study, 'challenger')) };
}

// The record as the pages read it, with the lane's state (`ws`: workers.lane(<lane>).backtestState()) and the result
const LONG = ['summary', 'record', 'rows'];
function viewOf(root, rec, ws, { full = false } = {}) {
  const t = tunerOf(rec);
  const out = { ...rec, tuner: rec.tuner || 'deeplearning', tunerLabel: t.label, worker: rec.worker || t.lane };
  const studies = studiesOf(root, rec).map((st) => {
    const v = { ...st };
    if (!full) LONG.forEach((k) => delete v[k]);
    // the planted control of the study's result (2026-12-23), as the pages read it: of the settings this run would write
    if (v.planted && typeof v.planted === 'object') v.planted = plantedView(v.planted, !plantedVerdict(v.planted) || !v.planted.settings || plantedSameCode(v.planted), rec.game);
    else delete v.planted;
    return v;
  });
  out.studies = studies;
  // the table's one line: the study running now, else the first (the deep-learning tuner has only one)
  out.study = studies.find((st) => st.status === 'running' || st.status === 'gate') || studies[0] || null;
  if (ws) {
    const place = ws.queued.indexOf(rec.id);
    const running = ws.current && ws.current.id === rec.id;
    if (rec.status === 'queued' && place >= 0) out.place = place + 1;
    if (running) {
      out.runId = ws.current.runId;
      if (rec.status === 'queued') out.status = 'running';
      out.where = ws.current.local ? 'this server' : out.worker === 'cpu' ? 'the DL360' : 'the GPU worker';
    }
    if ((rec.status === 'queued' && place < 0 && !running) || (rec.status === 'running' && !running)) {
      out.status = 'ended';
      out.error = rec.status === 'running' ? `the run ended without marking its record (killed, or the server lost it) - see log/hyperopts/${rec.id}.log`
        : `no longer in the ${out.worker === 'cpu' ? 'CPU' : 'GPU'} worker's queue`;
    }
  }
  if (full) {
    const applied = rec.appliedStudies || (rec.applied ? { [studies[0] ? studies[0].key : '']: rec.applied } : {});
    out.apply = Object.fromEntries(studies.filter((st) => !applied[st.key]).map((st) => [st.key, applyView(root, rec, st)]).filter(([, v]) => v));
    out.appliedStudies = applied;
  }
  return out;
}

// laneStates: {gpu, cpu} -> each lane's backtestState() (or null)
function list(root, laneStates) {
  const ls = laneStates && (laneStates.gpu !== undefined || laneStates.cpu !== undefined) ? laneStates : { gpu: laneStates || null, cpu: null };
  const lanes = Object.fromEntries(['gpu', 'cpu'].map((k) => {
    const ws = ls[k];
    return [k, ws ? { configured: Boolean(ws.configured), host: ws.host || null, running: ws.current ? ws.current.id : null, local: Boolean(ws.current && ws.current.local), queued: ws.queued.length }
      : { configured: false, host: null, running: null, local: false, queued: 0 }];
  }));
  return {
    hyperopts: allRecords(root).slice(0, KEPT).map((r) => viewOf(root, r, ls[tunerOf(r).lane] || null)),
    games: GAMES, models: MODELS, fields: FIELDS, budgetMaxSeconds: BUDGET_MAX,
    tuners: Object.fromEntries(Object.entries(TUNERS).map(([k, t]) => [k, {
      label: t.label, script: t.script, lane: t.lane, rowWord: t.rowWord, rows: t.rows, games: t.games,
      rowGames: t.rowGames, fields: t.fields, references: t.references, fixedBudget: t.budget ? t.budget({}) : null,
      // 2026-12-23: per row and game what the tuner does when the form leaves trials and draws alone (deep learning's draws follow
      // the aim: daysByAim), per row whether its study continues or starts fresh by itself, and what the time shown counts
      own: Object.fromEntries(Object.keys(t.rows).map((row) => [row, Object.fromEntries(t.games.filter((g) => !t.rowGames[row] || t.rowGames[row].includes(g)).map((g) => [g, t.own(row, g)]))])),
      history: Object.fromEntries(Object.keys(t.rows).map((row) => [row, t.history(row)])), alwaysFresh: Boolean(t.alwaysFresh),
      seeds: t.seeds || 1, plantedRuns: k === 'deeplearning' ? PLANTED_RUNS : 0,
    }])),
    variety: { ...VARIETY, ...settings(root) },
    ranged: Object.fromEntries(Object.entries(spaces()).map(([k, rows]) => [k, Object.keys(rows)])),
    aims: AIMS, aimDefault: AIM_DEFAULT, lossTolerance: TOLERANCE, daysByAim: DAYS_BY_AIM,
    gpu: lanes.gpu, cpu: lanes.cpu,
  };
}

// The form's values, checked: {ok, params} or {ok:false, status, message}
function parse(body, root = null) {
  const b = body || {};
  const tuner = String(b.tuner || 'deeplearning');
  const t = TUNERS[tuner];
  if (!t) return { ok: false, status: 400, message: `${tuner} is not a tuner the page runs` };
  const game = String(b.game || '');
  const model = String(b.model ?? (Object.keys(t.rows).length === 1 ? Object.keys(t.rows)[0] : ''));
  if (!(model in t.rows)) {
    return { ok: false, status: 400, message: tuner === 'deeplearning' ? `${model || 'that model'} is not a deep-learning model the tuner knows` : `${model || 'that row'} is not a row the ${t.label.toLowerCase()} tuner has` };
  }
  if (!t.games.includes(game)) return { ok: false, status: 400, message: `${game || 'that game'} is not a game the ${t.label.toLowerCase()} tuner runs` };
  if (t.rowGames[model] && !t.rowGames[model].includes(game)) return { ok: false, status: 400, message: `${t.rows[model]} is not tuned on ${game}` };
  const p = { tuner, game, model };
  const own = ownOf(tuner, model, game, b.aim === undefined || b.aim === null || b.aim === '' ? AIM_DEFAULT : b.aim);
  const defaulted = [];
  for (const [k, f] of Object.entries(t.fields)) {
    let raw = b[k];
    // the tuner's own number, named or not: left to the tuner (own, `defaulted`)
    if (DESIGN_FIELDS.includes(k) && (raw === undefined || raw === null || raw === '' || Number(raw) === own[k])) { defaulted.push(k); raw = own[k]; }
    const v = raw === undefined || raw === null || raw === '' ? f.default : Number(raw);
    if (!Number.isFinite(v) || (f.integer && !Number.isInteger(v)) || v < f.min || v > f.max) {
      return { ok: false, status: 400, message: `${k} is ${f.integer ? 'a whole number' : 'a number'} from ${f.min} to ${f.max}` };
    }
    p[k] = v;
  }
  if (defaulted.length) p.defaulted = defaulted;
  if (tuner === 'deeplearning' && p.pruneAfterDays > p.days) return { ok: false, status: 400, message: 'prune after days is at most the days per trial (0 = no pruning)' };
  const vraw = b.varietyLine;
  const vl = vraw === undefined || vraw === null || vraw === '' ? (root ? settings(root).varietyLine : VARIETY.default) : Number(vraw);
  if (!Number.isFinite(vl) || vl < VARIETY.min || vl > VARIETY.max) return { ok: false, status: 400, message: `the variety line is a percentage from ${VARIETY.min} to ${VARIETY.max}` };
  p.varietyLine = Math.round(vl * 10) / 10;
  p.gate = b.gate === undefined ? true : b.gate === true || b.gate === 'true';
  // History (2026-12-22): continue or start fresh - every tuner's one switch; without a choice what the row's tuner does by
  // itself (historyOwn, 2026-12-23). Only `history` asks for it: the deep-learning form's `fresh` of before meant a new run
  // counter, and a page still open from then must not have a study removed by it.
  if (b.history !== undefined && b.history !== null && b.history !== '' && b.history !== 'continue' && b.history !== 'fresh') {
    return { ok: false, status: 400, message: 'history is continue or fresh' };
  }
  if (t.alwaysFresh && b.history === 'continue') {
    return { ok: false, status: 400, message: `the ${t.label.toLowerCase()} tuner starts its study fresh on every run: there are no trials to continue from` };
  }
  p.fresh = (b.history || t.history(model)) === 'fresh';
  if (b.newStudy === true || b.newStudy === 'true') {
    return { ok: false, status: 400, message: 'a new, empty study is "History: start fresh" since 22 Dec 2026 - reload the page' };
  }
  if (tuner === 'deeplearning') {
    p.aim = b.aim === undefined || b.aim === null || b.aim === '' ? AIM_DEFAULT : String(b.aim);
    if (!(p.aim in AIMS)) return { ok: false, status: 400, message: 'the aim is variety or skill' };
    if (p.aim === 'variety') {
      const traw = b.lossTolerance;
      const tol = traw === undefined || traw === null || traw === '' ? TOLERANCE.default : Number(traw);
      if (!Number.isFinite(tol) || tol < TOLERANCE.min || tol > TOLERANCE.max) return { ok: false, status: 400, message: `the loss tolerance is a number from ${TOLERANCE.min} to ${TOLERANCE.max} (nats over the counts)` };
      p.lossTolerance = Math.round(tol * 10000) / 10000;
    }
  }
  if (spaces()[tuner]) {
    const r = rangesOf(tuner, model, game, b.ranges);
    if (r.error) return { ok: false, status: 400, message: r.error };
    if (r.ranges.length) {
      p.ranges = r.ranges;
      if (defaulted.includes('trials')) p.trials = ownOf(tuner, model, game, p.aim, r.ranges).trials;
    }
    p.remember = b.rememberRanges === true || b.rememberRanges === 'true';
    // Run again on a run that started a new study (until 22 Dec 2026): its tag, to carry that study on
    if (/^n\d{12}$/.test(String(b.studyTag || ''))) p.studyTag = String(b.studyTag);
  } else if (b.ranges && Object.keys(b.ranges).length) {
    return { ok: false, status: 400, message: `the ${t.label.toLowerCase()} tuner does not take search ranges from this page` };
  }
  return { ok: true, params: p };
}

function start(root, body, user, workers, now = new Date()) {
  const parsed = parse(body, root);
  if (!parsed.ok) return parsed;
  const p = parsed.params;
  const t = TUNERS[p.tuner];
  const lane = workers && typeof workers.lane === 'function' ? workers.lane(t.lane) : null;
  // the CPU tuners run on this server when no DL360 is set up (the fallback); the GPU one needs its worker
  const local = t.lane === 'cpu' && !(lane && lane.config());
  if (!lane || (!local && !lane.config())) return { ok: false, status: 503, message: 'no GPU worker is set up (config/workers.json): the deep-learning hyperopts run there' };
  const slug = `${p.game}-${p.tuner === 'deeplearning' ? p.model : `${p.tuner}${p.model ? `-${p.model}` : ''}`}`.replace(/_/g, '-').toLowerCase();
  const id = `${slug}-${now.toISOString().replace(/[-:.TZ]/g, '').slice(0, 14)}`;
  if (readRecord(root, id)) return { ok: false, status: 409, message: 'a hyperopt of this row was started this very second - try again' };
  // a study of its own for changed ranges, one per set of them (the same ranges continue it)
  if (!p.studyTag && p.ranges) p.studyTag = rangeTag(p.ranges);
  const remember = p.remember;
  delete p.remember;
  // History: a fresh start stamps the row now; a run that continues passes the row's last stamp, so a machine that
  // has not opened the study since starts it fresh there too
  const stamp = stampOf(now);
  const history = p.fresh ? stamp : historyOf(root, p);
  if (history) p.historyFrom = history;
  const rec = { id, ...p, row: t.rows[p.model], budget: budgetOf(p), by: String(user || 'admin').slice(0, 64),
    requestedAt: now.toISOString(), status: 'queued', worker: t.lane };
  writeJson(fileOf(root, id), rec);
  writeJson(fileOf(root, id, 'served'), readJson(path.join(root, `bestParams_${p.game}.json`)) || {});
  const queued = lane.queue(id, rec.by, p.days, { hyperopt: { budget: rec.budget, args: [t.script, ...argsOf(rec)], ...(local ? { local: true } : {}) } });
  if (!queued.ok) {
    ['', 'served'].forEach((k) => { try { fs.unlinkSync(fileOf(root, id, k)); } catch (e) { /* gone */ } });
    return queued;
  }
  if (p.fresh) markFresh(root, p, stamp, rec.by, id);
  const what = p.tuner === 'deeplearning' ? MODELS[p.model].replace(/ Model$/, '') : `${t.label}${p.model ? ` (${t.rows[p.model]})` : ''}`;
  const remembered = remember ? rememberRanges(root, p, rec.by, now) : null;
  const rememberText = remembered === 'kept' ? ' The ranges are remembered for this row.' : remembered === 'removed' ? ' The remembered ranges of this row are removed.' : '';
  return { ok: true, status: 200, id,
    message: `${what} on ${p.game}, ${p.trials} trials of ${p.days} draws${p.aim ? `, aim ${p.aim}` : ''}${p.ranges ? `, ${p.ranges.length} search range${p.ranges.length === 1 ? '' : 's'} changed` : ''}${p.studyTag ? `, in ${p.studyTag[0] === 'n' ? 'the study an earlier run started' : 'the study of these ranges'}` : ''}${p.fresh ? ', starting fresh (the past trials are archived and removed first)' : ''}${local ? ' (on this server: no DL360 is set up)' : ''}: ${queued.message}${rememberText}`,
    detail: `${p.tuner} ${p.game} ${p.model || 'all'} t${p.trials} d${p.days}${p.trainSeconds ? ` s${p.trainSeconds}` : ''} gate ${p.gate ? p.gateSeMargin : 'off'} variety ${p.varietyLine}%${p.aim ? ` aim ${p.aim}${p.aim === 'variety' ? ` tol ${p.lossTolerance}` : ''}` : ''} history ${p.fresh ? `fresh ${stamp}` : 'continue'}${p.ranges ? ` ranges ${p.ranges.map(rangeText).join(' ')}` : ''}${p.studyTag ? ` study ${p.studyTag}` : ''}${remembered ? ` ranges ${remembered === 'kept' ? 'remembered' : 'forgotten'}` : ''}` };
}

function cancel(root, id, user, workers) {
  const rec = readRecord(root, id);
  if (!rec) return { ok: false, status: 404, message: 'no such hyperopt' };
  const kind = tunerOf(rec).lane;
  const lane = workers && typeof workers.lane === 'function' ? workers.lane(kind) : null;
  if (!lane) return { ok: false, status: 503, message: `no ${kind === 'cpu' ? 'CPU' : 'GPU'} worker is available here` };
  const ws = lane.backtestState();
  if (ws.current && ws.current.id === id) {
    const r = lane.stopRun(ws.current.runId, user);
    return r.ok ? { ...r, message: rec.fresh && historyOwn(rec.tuner || 'deeplearning', rec.model) === 'fresh' ? 'Hyperopt stopping: its finished trials stay in the study until the row\'s next run' : 'Hyperopt stopping: its finished trials stay in the study' } : r;
  }
  if (rec.status !== 'queued') return { ok: false, status: 409, message: `that hyperopt is ${rec.status}, not queued` };
  const r = lane.cancel(id, user);
  writeJson(fileOf(root, id), { ...rec, status: 'cancelled', finishedAt: new Date().toISOString(), error: `cancelled by ${String(user || 'admin').slice(0, 64)}` });
  // a fresh start that never ran removed nothing: its stamp goes with it, unless a run queued since carries it
  const unmarked = rec.fresh ? unmarkFresh(root, rec) : releaseCarried(root, rec) && { state: 'withdrawn' };
  const message = `Hyperopt cancelled${!unmarked ? '' : unmarked.state === 'carried' ? `: its fresh start stays - ${unmarked.by}, started after it, ${unmarked.waiting ? 'carries it and starts the study fresh' : 'ran with it'}`
    : ': the fresh start is withdrawn, the past trials stay'}`;
  return r.ok ? { ...r, message } : { ok: true, status: 200, message };
}

// Delete (14 Nov 2026): the run's record, its result, the served snapshot and its log. Refused while the run is
// queued or running (stop or cancel it first). What stays: the trials in the Optuna study on the worker (the next run of
// the same row still learns from them) and whatever was applied (bestParams_<game>.json is not touched).
function remove(root, id, user, workers) {
  const rec = readRecord(root, id);
  if (!rec) return { ok: false, status: 404, message: 'no such hyperopt' };
  const kind = tunerOf(rec).lane;
  const lane = workers && typeof workers.lane === 'function' ? workers.lane(kind) : null;
  const ws = lane ? lane.backtestState() : null;
  if (ws && ((ws.current && ws.current.id === rec.id) || ws.queued.includes(rec.id))) {
    return { ok: false, status: 409, message: `that hyperopt is ${ws.current && ws.current.id === rec.id ? 'running: stop' : 'queued: cancel'} it first` };
  }
  // without the lane's word (no worker module here) a record that says queued or running is left alone
  if (!ws && (rec.status === 'queued' || rec.status === 'running')) return { ok: false, status: 409, message: `that hyperopt is ${rec.status}: stop or cancel it first` };
  let names = [];
  try { names = fs.readdirSync(path.join(root, DIR)).filter((n) => n.startsWith(`${rec.id}.`)); } catch (e) { /* no folder */ }
  const files = [...names.map((n) => path.join(root, DIR, n)), path.join(root, LOG_DIR, `${rec.id}.log`)];
  let gone = 0;
  files.forEach((f) => { try { fs.unlinkSync(f); gone += 1; } catch (e) { /* not there */ } });
  const applied = rec.applied || (rec.appliedStudies && Object.keys(rec.appliedStudies).length);
  return { ok: true, status: 200,
    message: `Hyperopt deleted (${gone} files)${applied ? ' - what was applied from it stays in bestParams' : ''}. Its trials stay in the study on the worker until a run starts it fresh.`,
    detail: `${rec.id} ${rec.tuner || 'deeplearning'} ${rec.game} ${rec.model || 'all'} ${rec.status}${applied ? ' applied' : ''}` };
}

// --- The planted positive control of the deep-learning rows (2026-12-23; src/PlantedControl.py, docs/models.md) ---
// 'counts-only' on the real draws cannot tell "nothing to learn" from "cannot learn at these settings": pick3's
// UnifiedLstmTcn at window 60 read a history with a strong planted dependency exactly as it reads the draws. A control
// trains a row at its settings on histories with a known dependency and says whether it can see it. Two places hold
// one: the gate's record of a study (bestParams_<game>.json, tuningGate > row > planted_control - written by the tuner
// and by Apply) and config/plantedControls.json for a control run by hand (python3 -m src.PlantedControl --game ...
// --model ... --record: the way to check a manual override). A control speaks for a row only while the row is served
// with the settings the control ran at - the file with the manual overrides in place, the code default for a key the
// file does not hold - else the row reads "not checked at the served settings".
const PLANTED_FILE = path.join('config', 'plantedControls.json');
const PLANTED_BLIND = 'blind at these settings';
const PLANTED_STALE = 'not checked at the served settings';
// The version of a row's code (src/PlantedControl.ROW_CODE; test/hyperopts.test.js holds the two together): the mark in the
// row's own module, read from its source since 2026-12-28, so a new network is written down in one place. A control carries
// the one it ran at among its settings, under codeVersion: another one, or none, is a control of another network and not
// current. A row without a mark (the LSTM rows) has no version.
const PLANTED_MODULES = { tcn_model: 'TCN', unified_lstm_tcn_model: 'UnifiedLstmTcn', unified_lstm_gru_tcn_model: 'UnifiedLstmGruTcn',
  transformer_model: 'TransformerModel', gnn_model: 'GNN', autoencoder_model: 'AutoencoderAnomaly' };
const PLANTED_CODE = Object.fromEntries(Object.entries(PLANTED_MODULES).map(([model, module]) => {
  try { return [model, (/^(?:READER_METHOD|GRAPH_METHOD) = ["']([^"']+)["']/m.exec(fs.readFileSync(path.join(__dirname, 'src', `${module}.py`), 'utf-8')) || [])[1]]; } catch (e) { return [model, undefined]; }
}).filter(([, mark]) => mark));
const PLANTED_CODE_KEY = 'codeVersion';
// rows whose network on the set games is another one than on the positional shapes (src/PlantedControl.SET_NETWORK: the ones
// with a mark). A control on a positional shape does not describe them there; one on the game's own shape does (2026-12-28)
const PLANTED_SET_NETWORK = Object.keys(PLANTED_CODE);
const SET_GAMES = ['lotto', 'euromillions', 'eurodreams', 'vikinglotto', 'keno'];
const otherNetwork = (game, model, shape) => PLANTED_SET_NETWORK.includes(model) && SET_GAMES.includes(game) && (!shape || shape in PLANTED_CLASSES);
// values per position of the shapes a control's words are written for (src/PlantedControl.SHAPES, the positional ones)
const PLANTED_CLASSES = { pick3: 10, joker6: 10 };
// model type -> [row name, bestParams prefix (null: the LSTM rows' bare keys)] (src/PlantedControl.ROWS)
const PLANTED_ROWS = {
  lstm_model: ['LSTM Base Model', null], lstm_smoothed_model: ['LSTM Smoothed Model', null], tcn_model: ['TCN Base Model', 'tcn'],
  unified_lstm_tcn_model: ['UnifiedLstmTcn Model', 'unifiedLstmTcn'], unified_lstm_gru_tcn_model: ['UnifiedLstmGruTcn Model', 'unifiedLstmGruTcn'],
  transformer_model: ['Transformer Model', 'transformer'], gnn_model: ['GNN Model', 'gnn'], autoencoder_model: ['Autoencoder Model', 'autoencoder'],
};
// What Predictor.py serves for a key the file does not hold (src/DeepLearningTuning.predictor_defaults; test/hyperopts.test.js
// holds this table against it): the prefixed rows' shared defaults, each row's own, and the LSTM rows' bare ones.
const DL_DEFAULTS = {
  shared: { batchSize: 32, epochs: 1000, lstmUnits: 32, tcnUnits: 32, numTcnLayers: 2, gruUnits: 32, dModel: 64, numLayers: 2, ffnFactor: 4, gcnUnits: 32, numGcnLayers: 1, embeddingDim: 16, decay: 0.999, latentDim: 16, encoderUnits: 64, numEncoderLayers: 2, dropout: 0.3, l2Regularization: 0.0001, learningRate: 0.0003, earlyStopPatience: 20, reduceLearningRatePatience: 5, reduceLearningRateFactor: 0.5, windowSize: 12, labelSmoothing: 0.05, numHeads: 2, keyDim: 16 },
  rows: {
    tcn: { windowSize: 4, learningRate: 0.001, l2Regularization: 1e-05 },
    transformer: { windowSize: 30, learningRate: 0.001, l2Regularization: 0.0005, batchSize: 16, numHeads: 4, keyDim: 32 },
    autoencoder: { labelSmoothing: 0.0, windowSize: 4, dropout: 0.1, learningRate: 0.001, l2Regularization: 1e-05 },
  },
  lstm: { epochs: 1000, batchSize: 4, num_lstm_layers: 1, num_bidirectional_layers: 1, lstm_units: 16, bidirectional_lstm_units: 16, dropout: 0.2, l2Regularization: 0.0001, earlyStopPatience: 20, reduceLearningRatePatience: 5, reduceLearningRateFactor: 0.9, useFinalLSTMLayer: true, outputActivation: "softmax", optimizer_type: "adam", learningRate: 0.005, windowSize: 10, useTopPrediction: false, labelSmoothing: 0.1 },
};
// The boosting rows' control (28 Dec 2026, src/BoostingBase.boosting_row_control; python3 -m src.PlantedControl --game <game>
// --row "XGBoost Model" --record): bestParams prefix -> [row, prefix], the code defaults of the settings it is made at and the
// version of the rows whose ticket changed. test/hyperopts.test.js holds the three against src/BoostingBase.py.
const BOOST_ROWS = { xgBoost: ['XGBoost Model', 'xgBoost'], xgBoostMl: ['XGBoostMultiLabel Model', 'xgBoostMl'], lightGbm: ['LightGBM Model', 'lightGbm'],
  lightGbmMl: ['LightGBMMultiLabel Model', 'lightGbmMl'], catBoost: ['CatBoost Model', 'catBoost'], catBoostMl: ['CatBoostMultiLabel Model', 'catBoostMl'] };
const BOOST_DEFAULTS = { Estimators: 200, LearningRate: 0.1, Maxdepth: 3, PreviousDraws: 11, Subsample: 1.0, ColsampleByTree: 1.0, MinChildWeight: 1.0, RegLambda: 1.0 };
const BOOST_CODE = { xgBoost: '2026-12-28', lightGbm: '2026-12-28', catBoost: '2026-12-28' };
const plantedRow = (model) => PLANTED_ROWS[model] || BOOST_ROWS[model] || null;
function defaultOf(model, key) {
  if (BOOST_ROWS[model]) return key.startsWith(model) ? BOOST_DEFAULTS[key.slice(model.length)] : undefined;
  const row = PLANTED_ROWS[model];
  if (!row) return undefined;
  if (row[1] === null) return DL_DEFAULTS.lstm[key];
  if (!key.startsWith(`${row[1]}_`)) return undefined;
  const name = key.slice(row[1].length + 1);
  const own = DL_DEFAULTS.rows[row[1]] || {};
  return name in own ? own[name] : DL_DEFAULTS.shared[name];
}
const sameValue = (a, b) => (typeof a === 'number' && typeof b === 'number' ? Math.abs(a - b) <= 1e-12 * Math.max(1, Math.abs(a), Math.abs(b)) : JSON.stringify(a) === JSON.stringify(b));
const plantedSameCode = (record) => (record.settings[PLANTED_CODE_KEY] ?? null) === (PLANTED_CODE[record.model] ?? BOOST_CODE[record.model] ?? null);
// Whether a control still describes `served` (the file with the overrides in place): every setting it ran at is the
// served value, or - for a key the file does not hold - the code default, and the row's code is the version it ran on
// (src/PlantedControl.is_current)
function plantedCurrent(record, served) {
  if (!record || typeof record !== 'object' || !record.settings || typeof record.settings !== 'object' || !plantedRow(record.model)) return false;
  const live = served && typeof served === 'object' ? served : {};
  return plantedSameCode(record) && Object.entries(record.settings).every(([key, value]) => key === PLANTED_CODE_KEY || sameValue(key in live ? live[key] : defaultOf(record.model, key), value));
}
const plantedVerdict = (r) => Boolean(r && typeof r === 'object' && plantedRow(r.model) && (r.status === 'passed' || r.status === 'blind'));
// What a control showed in the reader's terms (25 Dec 2026): how often the planted value came at the weakest strength
// that passed, against its share without a plant, and at the strongest that failed. The record carries the words
// (src/PlantedControl.reader_words); one made before that is read from its strengths, in the same words.
const plantedShare = (x) => `${Math.floor(1000 * x + 0.5) / 10}%`;
function plantedWords(record) {
  if (typeof record.words === 'string' && record.words) return record.words;
  const k = PLANTED_CLASSES[record.shape];
  if (!k) return null;
  const at = (rho) => plantedShare(rho + (1 - rho) / k);
  const lag = (Array.isArray(record.cells) ? record.cells : []).filter((c) => c && c.plant === 'lag1');
  if (record.status === 'blind') return typeof record.strongest === 'number' ? `does not see a digit that follows the previous one, even ${at(record.strongest)} of the time instead of ${at(0)}` : null;
  if (typeof record.weakest !== 'number') return null;
  const failed = lag.find((c) => c.passed === false);
  return `sees a digit that follows the previous one ${at(record.weakest)} of the time instead of ${at(0)}${failed ? `, not ${at(failed.rho)}` : ' (nothing weaker was tried)'}${
    record.null === false ? "; it also read 'learns' on fair draws, so this is no proof" : ''}`;
}
// A control as the pages read it. outdated: why it is not current, 'code' (the row's network changed since) or
// 'settings', or 'network' (on this game the row is another network than the one the control trained). words / far: the reader's words, and what the plant five draws back showed, on its own (null: not run).
// special (2026-12-29): the same of the plant in the special numbers alone (the stars, the dream or Viking number, Joker+'s
// sign), null for a record of before or one made on another game's special numbers.
// Those plants are not among the cells, which the pages read as the strengths behind the verdict. current: it describes what is served; label: the words in place of 'counts-only'
// ('blind at these settings') or beside it - never a verdict for settings the control did not run at.
const SPECIAL_SHAPES = ['euromillions', 'eurodreams', 'vikinglotto', 'jokerplus'];
const OWN_PLANTS = ['lag5', 'special'];
function plantedView(record, isCurrent, game) {
  const other = Boolean(game && record && otherNetwork(game, record.model, record.shape));
  const current = isCurrent && !other;
  if (!plantedVerdict(record)) {
    // a control that gave no verdict (it could not be run, or was not run at the applied settings): said, never a label
    const r = record && typeof record === 'object' ? record : {};
    return { model: typeof r.model === 'string' ? r.model : null, row: plantedRow(r.model) ? plantedRow(r.model)[0] : null, status: r.status === 'not run' ? 'not run' : 'error',
      current: false, blind: false, passed: false, weakest: null, strongest: null, cross: null, fair: null, label: null, verdict: null, words: null, far: null, special: null, outdated: null,
      note: typeof r.error === 'string' ? r.error : typeof r.note === 'string' ? r.note : null,
      at: null, of: typeof r.of === 'string' ? r.of : null, shape: null, mode: null, seeds: null, days: null, epochs: null, trainSeconds: null, device: null, seconds: null,
      validationShare: null, cells: [], settings: {} };
  }
  const cells = (Array.isArray(record.cells) ? record.cells : []).filter((c) => c && typeof c === 'object' && !OWN_PLANTS.includes(c.plant))
    .map((c) => ({ plant: String(c.plant || ''), rho: Number(c.rho) || 0, learns: Number(c.learns) || 0, seeds: Number(c.seeds) || 0, passed: c.passed === true,
      recovered: typeof c.recovered === 'number' ? c.recovered : null }));
  const blind = record.status === 'blind';
  const elsewhere = Boolean(game && record.specialShape !== game && SPECIAL_SHAPES.includes(record.specialShape));
  const own = blind ? PLANTED_BLIND : typeof record.label === 'string' && record.label ? record.label : 'sees a planted signal';
  return {
    model: record.model, row: plantedRow(record.model)[0], status: record.status, current: Boolean(current), blind, passed: !blind,
    weakest: typeof record.weakest === 'number' ? record.weakest : null, strongest: typeof record.strongest === 'number' ? record.strongest : null,
    cross: typeof record.cross === 'boolean' ? record.cross : null, fair: typeof record.null === 'boolean' ? record.null : null,
    label: current ? own : PLANTED_STALE, verdict: own, note: null, words: plantedWords(record),
    far: typeof record.lag5 === 'boolean' && typeof record.lag5Words === 'string' ? { seen: record.lag5, words: record.lag5Words } : null,
    special: !elsewhere && typeof record.special === 'boolean' && typeof record.specialWords === 'string' ? { seen: record.special, words: record.specialWords } : null,
    outdated: current ? null : other ? 'network' : record.settings && typeof record.settings === 'object' && !plantedSameCode(record) ? 'code' : 'settings',
    at: typeof record.at === 'string' ? record.at : null, of: typeof record.of === 'string' ? record.of : null, shape: typeof record.shape === 'string' ? record.shape : null,
    mode: typeof record.mode === 'string' ? record.mode : null, seeds: Number(record.seedCount) || null, days: Number(record.days) || null,
    epochs: Number(record.epochs) || null, trainSeconds: Number(record.trainSeconds) || null, device: typeof record.device === 'string' ? record.device : null,
    seconds: typeof record.seconds === 'number' ? record.seconds : null, validationShare: typeof record.validationShare === 'number' ? record.validationShare : null,
    cells, settings: record.settings && typeof record.settings === 'object' ? record.settings : {},
  };
}
// {row name: view} of one game: per deep-learning row and (28 Dec 2026) per boosting row the newest control that describes what is served, else the newest
// one there is (stale). A row without any control is not in it.
function plantedRows(root, game) {
  const params = require('./params');
  const file = readJson(path.join(root, `bestParams_${game}.json`));
  const stored = file && typeof file === 'object' ? file : {};
  const live = params.served(stored, params.gameOverrides(root, game).overrides);
  const gates = stored.tuningGate && typeof stored.tuningGate === 'object' ? stored.tuningGate : {};
  const hand = readJson(path.join(root, PLANTED_FILE));
  const byHand = hand && hand.controls && typeof hand.controls === 'object' ? hand.controls : {};
  const out = {};
  Object.entries({ ...PLANTED_ROWS, ...BOOST_ROWS }).forEach(([model, [row]]) => {
    const found = [gates[row] && gates[row].planted_control, byHand[`${game}/${model}`]].filter((r) => plantedVerdict(r) && r.model === model)
      .sort((x, y) => String(y.at || '').localeCompare(String(x.at || '')));
    if (!found.length) return;
    const current = found.find((r) => plantedCurrent(r, live));
    out[row] = plantedView(current || found[0], Boolean(current), game);
  });
  return out;
}
// every game with a file: {game: {row: view}} (GET /api/admin/hyperopts?view=planted - the Models page's line)
function plantedAll(root) {
  const params = require('./params');
  return Object.fromEntries(params.GAMES.map((g) => [g, plantedRows(root, g)]).filter(([, rows]) => Object.keys(rows).length));
}

// a job holds process.lock (a live PID in it): a tuner or the predictor may be writing bestParams_<game>.json
function lockHolder(root) {
  let pid;
  try { pid = Number(String(fs.readFileSync(path.join(root, 'process.lock'), 'utf-8')).trim()); } catch (e) { return null; }
  if (!Number.isInteger(pid) || pid <= 0) return null;
  try { process.kill(pid, 0); return pid; } catch (e) { return e.code === 'EPERM' ? pid : null; }
}

// The deep-learning rows whose served settings an Apply changes (28 Dec 2026): what a run reads before and after, the
// manual overrides in place and the code default for a key the file does not hold. A value that stays the same, one an
// override hides and one no row reads change nothing. The LSTM study's settings are two rows' (labelSmoothing: one's).
function retrainedRows(root, rec, served, next, keys) {
  const params = require('./params');
  const { overrides } = params.gameOverrides(root, rec.game);
  const [before, after] = [served, next].map((file) => params.served(file, overrides));
  const valueOf = (live, key) => (key in live ? live[key] : defaultOf(rec.model, key));
  const rows = new Set();
  keys.filter((key) => !sameValue(valueOf(before, key), valueOf(after, key))).forEach((key) => {
    const target = params.targetOf(rec.game, { ...before, ...after }, key);
    if (!target.error) target.dl.forEach((row) => rows.add(row));
  });
  return [...rows];
}

// Apply: body {what: 'gate' | 'challenger', study: <key> (default: the record's first study), anyway: bool}.
function apply(root, id, body, user, now = new Date(), deps = {}) {
  const rec = readRecord(root, id);
  if (!rec) return { ok: false, status: 404, message: 'no such hyperopt' };
  const studies = studiesOf(root, rec);
  const key = (body || {}).study ? String(body.study) : studies[0] ? studies[0].key : '';
  const applied = rec.appliedStudies || (rec.applied ? { [key]: rec.applied } : {});
  if (applied[key] || (rec.applied && !rec.appliedStudies)) {
    const a = applied[key] || rec.applied;
    return { ok: false, status: 409, message: `already applied by ${a.by} on ${a.at}` };
  }
  const study = studies.find((st) => st.key === key) || null;
  if (!study || study.status !== 'done') return { ok: false, status: 409, message: 'the study has not finished: there is nothing to apply yet' };
  const what = (body || {}).what === 'challenger' ? 'challenger' : 'gate';
  const w = writesOf(rec, study, what);
  if (!w) {
    return { ok: false, status: 409, message: what === 'gate' ? `the gate kept what is served (${study.reason || 'no reason given'}): nothing to write${study.challengerParams ? ' - "Apply this run\'s best" writes the best trial against it' : ''}`
      : 'this run has no scored trial to apply' };
  }
  if (what === 'challenger' && study.decision === 'replaced') return { ok: false, status: 409, message: 'the gate already chose this run\'s best: apply the gate\'s result' };
  const holder = (deps.lockHolder || lockHolder)(root);
  if (holder) return { ok: false, status: 409, message: `a job is running (process.lock, PID ${holder}) and may be writing bestParams_${rec.game}.json - apply when it has finished` };
  const file = path.join(root, `bestParams_${rec.game}.json`);
  // a game no tuner has written for yet (a month game) has no file: the first apply makes it
  const served = fs.existsSync(file) ? readJson(file) : {};
  if (!served || typeof served !== 'object') return { ok: false, status: 500, message: `bestParams_${rec.game}.json does not read` };
  const before = readJson(fileOf(root, id, 'served')) || {};
  const changed = [...Object.keys(w.params), ...w.remove].filter((k) => JSON.stringify(served[k]) !== JSON.stringify(before[k]));
  if (changed.length && !(body || {}).anyway) {
    return { ok: false, status: 409, changed, message: `${changed.length} of these values changed since the run started (${changed.slice(0, 4).join(', ')}${changed.length > 4 ? ', ...' : ''}): the gate compared against the old ones - apply anyway?` };
  }
  const by = String(user || 'admin').slice(0, 64);
  const at = now.toISOString();
  const stamp = { by, at, what, hyperopt: id, ...(changed.length ? { changedSince: changed } : {}) };
  let rows = w.rows;
  if (what === 'challenger') {
    const record = { ...(study.record || (study.rows || {})[mainRow(rec, study)] || {}) };
    record.reason = `applied by hand by ${by} against the gate's verdict (${study.decision}: ${study.reason || record.reason || ''})`;
    record.decision = 'replaced';
    // the applied trial's own control becomes the record's (2026-12-23): the tuner kept it beside the record
    // (planted_challenger, the result file's planted); the one the record carried was of what was served until now
    delete record.planted_control;
    delete record.planted_challenger;
    const own = study.planted || (study.record || {}).planted_challenger;
    if (own && typeof own === 'object') record.planted_control = own;
    rows = { [mainRow(rec, study)]: record };
  }
  const next = { ...served, ...w.params };
  w.remove.forEach((k) => { delete next[k]; });
  // The planted control of what is applied (2026-12-23): the run's control is of the gate's write, or - when the gate
  // kept what is served - of this run's best trial. It stays on the applied record only when it ran at the settings
  // this Apply writes; another one (the gate served the defaults back and the best trial is applied against it) is
  // replaced by a record that says no control was run, so no page shows a verdict for other settings.
  let plantedSaid = '';
  rows = Object.fromEntries(Object.entries(rows).map(([name, record]) => {
    const pc = record && record.planted_control;
    if (!pc || typeof pc !== 'object') return [name, record];
    if (plantedVerdict(pc) && otherNetwork(rec.game, pc.model, pc.shape)) {
      // the verdict is of another network than this game's (26 Dec 2026); the pages say the same (plantedView)
      plantedSaid = ' Planted control: what this row can see on this game is not known; the made-up draws have the Pick3 shape, and the row is a different network here.';
      return [name, record];
    }
    if (plantedVerdict(pc) && plantedCurrent(pc, next)) {
      plantedSaid = ` Planted control: ${pc.status === 'blind' ? `${PLANTED_BLIND} - a 'counts-only' reading of this row says nothing about the draws` : (pc.label || 'sees a planted signal')}.`;
      return [name, record];
    }
    plantedSaid = ` Planted control: not run at these settings (python3 -m src.PlantedControl --game ${rec.game} --model ${pc.model || rec.model} --record).`;
    return [name, { ...record, planted_control: { version: pc.version ?? null, model: pc.model ?? null, status: 'not run', passed: null, blind: null, weakest: null, label: null,
      note: plantedVerdict(pc) ? (pc.settings && typeof pc.settings === 'object' && !plantedSameCode(pc) ? 'the control of this run was made with an older version of the row' : 'the control of this run was made at other settings than the ones applied') : `the control of this run gave no verdict (${pc.status || 'unknown'})` } }];
  }));
  if (Object.keys(w.scores).length) {
    next.modelScores = { ...(served.modelScores || {}) };
    Object.entries(w.scores).forEach(([k, v]) => { if (v === null) delete next.modelScores[k]; else next.modelScores[k] = v; });
  }
  next.tuningGate = { ...(served.tuningGate || {}), ...Object.fromEntries(Object.entries(rows).map(([k, r]) => [k, { ...r, applied: stamp }])) };
  // New training settings do not reach a row that goes on from its trained weights, so the rows whose settings change
  // train from new weights once, as after a manual value on Parameters. Asked before the file is written: a request
  // without the values costs one longer run, values without the request may never be served.
  const params = require('./params');
  const retrained = retrainedRows(root, rec, served, next, [...Object.keys(w.params), ...w.remove]);
  params.requestFresh(root, rec.game, retrained, now);
  writeJson(file, next);
  const n = Object.keys(w.params).length + w.remove.length + Object.keys(w.scores).length;
  const mark = { by, at, what, keys: n };
  const recNext = { ...rec, appliedStudies: { ...applied, [key]: mark } };
  if (tunerOf(rec) === TUNERS.deeplearning || studies.length === 1) recNext.applied = mark;
  writeJson(fileOf(root, id), recNext);
  return { ok: true, status: 200,
    message: `${n} values of ${Object.keys(rows).join(', ') || rec.row} written to bestParams_${rec.game}.json (${what === 'gate' ? `the gate's ${study.decision}` : "this run's best trial"}) - the next run serves them and its commit includes the file.${params.retrainText(rec.game, retrained)}${plantedSaid}`,
    detail: `${id} ${key} ${what}${changed.length ? ` anyway (${changed.length} changed)` : ''}` };
}

// The run's log, its last `bytes` (64 KB by default)
function logTail(root, id, bytes = 64 * 1024) {
  if (!ID.test(String(id || ''))) return null;
  const file = path.join(root, LOG_DIR, `${id}.log`);
  let fd;
  try {
    fd = fs.openSync(file, 'r');
    const size = fs.fstatSync(fd).size;
    const n = Math.min(size, bytes);
    const buf = Buffer.alloc(n);
    fs.readSync(fd, buf, 0, n, size - n);
    // progress bars rewrite one line with carriage returns (Keras also with backspaces and colour codes): drop the
    // codes and the backspaces, keep the last state of each line
    const text = buf.toString('utf-8').replace(/\x1b\[[0-9;?]*[A-Za-z]/g, '').replace(/\x08/g, '').split('\n').map((l) => l.split('\r').filter(Boolean).pop() || '').join('\n');
    return { size, text, truncated: size > n };
  } catch (e) { return { size: 0, text: '', truncated: false }; } finally { if (fd !== undefined) fs.closeSync(fd); }
}

function install(app, { root, workers = null, guard, jsonBody, csrf, safe, json, reply, audit }) {
  const laneState = (k) => (workers && typeof workers.lane === 'function' && workers.lane(k) ? workers.lane(k).backtestState() : null);
  const lanes = () => ({ gpu: laneState('gpu'), cpu: laneState('cpu') });
  // ?view=planted (2026-12-23): the planted controls of every game's deep-learning rows only - the Models page's line
  app.get('/api/admin/hyperopts', guard, safe((req, res) => json(res, req.query && req.query.view === 'planted' ? { planted: plantedAll(root) } : list(root, lanes()))));
  app.post('/api/admin/hyperopts/settings', guard, jsonBody, csrf, safe((req, res) => {
    const r = saveSettings(root, req.body, req.user.name);
    if (r.ok) audit.record('hyperopt.settings', req, req.user.name, r.detail);
    reply(res, r);
  }));
  // before /:id: the knobs a row searches on a game, with the tuner's own minimum and maximum
  // and the row's remembered ranges (7 Dec 2026), which the start form opens with
  app.get('/api/admin/hyperopts/space', guard, safe((req, res) => json(res, {
    knobs: spaceOf(String(req.query.tuner || ''), String(req.query.model || ''), String(req.query.game || '')),
    saved: savedRanges(root, String(req.query.tuner || ''), String(req.query.model || ''), String(req.query.game || '')),
  })));
  app.get('/api/admin/hyperopts/:id', guard, safe((req, res) => {
    const rec = readRecord(root, req.params.id);
    if (!rec) return json(res, { error: 'no such hyperopt' }, 404);
    return json(res, viewOf(root, rec, laneState(tunerOf(rec).lane), { full: true }));
  }));
  app.get('/api/admin/hyperopts/:id/log', guard, safe((req, res) => {
    const rec = readRecord(root, req.params.id);
    if (!rec) return json(res, { error: 'no such hyperopt' }, 404);
    return json(res, logTail(root, rec.id));
  }));
  app.post('/api/admin/hyperopts/start', guard, jsonBody, csrf, safe((req, res) => {
    const r = start(root, req.body, req.user.name, workers);
    if (r.ok) audit.record('hyperopt.started', req, req.user.name, r.detail);
    reply(res, r, r.ok ? { id: r.id } : {});
  }));
  app.post('/api/admin/hyperopts/:id/cancel', guard, jsonBody, csrf, safe((req, res) => {
    const r = cancel(root, String(req.params.id || ''), req.user.name, workers);
    if (r.ok) audit.record('hyperopt.cancelled', req, req.user.name, String(req.params.id));
    reply(res, r);
  }));
  app.post('/api/admin/hyperopts/:id/delete', guard, jsonBody, csrf, safe((req, res) => {
    const r = remove(root, String(req.params.id || ''), req.user.name, workers);
    if (r.ok) audit.record('hyperopt.deleted', req, req.user.name, r.detail);
    reply(res, r);
  }));
  app.post('/api/admin/hyperopts/:id/apply', guard, jsonBody, csrf, safe((req, res) => {
    const r = apply(root, String(req.params.id || ''), req.body, req.user.name);
    if (r.ok) audit.record('hyperopt.applied', req, req.user.name, r.detail);
    reply(res, r);
  }));
}

module.exports = { ownOf, historyOwn, STAT_TRIALS, STAT_DAYS, STAT_HAND_TRIALS, RL_DAYS, DIR, GAMES, MARKETS, MONTHS, MODELS, FIELDS, DAYS_BY_AIM, PLANTED_FILE, PLANTED_ROWS, BOOST_ROWS, BOOST_DEFAULTS, BOOST_CODE, PLANTED_BLIND, PLANTED_STALE, PLANTED_CODE, PLANTED_CLASSES, PLANTED_SET_NETWORK, SET_GAMES, plantedWords, DL_DEFAULTS, defaultOf, plantedCurrent, plantedView, plantedRows, plantedAll,
  TUNERS, VARIETY, STATUSES, AIMS, TOLERANCE, FRESH_FILE, freshKey, historyOf, budgetOf, argsOf, parse, spaces, spaceOf, rangesOf, savedRanges, rememberRanges, studyKey, studiesOf, readRecord, list, viewOf, start, cancel, remove, apply, settings, saveSettings, logTail, lockHolder, install };
