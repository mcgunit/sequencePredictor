'use strict';
// The deep-learning hyperopts started from the admin pages (hyperopts.js, 11 Nov 2026): the form's checks, the
// tuner's arguments, queueing on the GPU worker's lane, the record with the tuner's result file, Apply (the gate's
// parameters, this run's best against the gate, the changed-since warning, the process.lock refusal), and a real launch
// of the lane through setsid with a stand-in for worker/remote-hyperopt.sh (no ssh, no worker) - in a temporary folder.
//   node test/hyperopts.test.js
const assert = require('assert');
const fs = require('fs');
const os = require('os');
const path = require('path');
const hyperopts = require('../hyperopts');
const workers = require('../workers');

let checks = 0;
const ok = (cond, msg) => { assert.ok(cond, msg); checks += 1; };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'hyperopts-'));
const root = path.join(tmp, 'root');
fs.mkdirSync(root, { recursive: true });
const served0 = { yearsOfHistory: 10, gnn_gcnUnits: 48, gnn_dropout: 0.2, markovAlpha: 1, tuningGate: { 'Markov Model': { decision: 'kept' } } };
const writeServed = (v) => fs.writeFileSync(path.join(root, 'bestParams_lotto.json'), JSON.stringify(v, null, 4));
const readServed = () => JSON.parse(fs.readFileSync(path.join(root, 'bestParams_lotto.json'), 'utf-8'));
writeServed(served0);

(async () => {
  // --- the model table is the tuner's ---
  const py = fs.readFileSync(path.join(__dirname, '..', 'HyperoptDeepLearning.py'), 'utf-8');
  const block = py.slice(py.indexOf('MODEL_DISPLAY_NAMES = {'), py.indexOf('}', py.indexOf('MODEL_DISPLAY_NAMES = {')));
  const pyModels = Object.fromEntries([...block.matchAll(/"(\w+)": "([^"]+)"/g)].map((m) => [m[1], m[2]]));
  ok(JSON.stringify(pyModels) === JSON.stringify(hyperopts.MODELS), `MODELS matches HyperoptDeepLearning.MODEL_DISPLAY_NAMES: ${JSON.stringify(pyModels)}`);
  // the tuner's ticket total (17 Dec 2026): each retrain's ticket on the draw it was made for, and the trial says so
  // The other half of the pairing: the retrain of an entry never sees that entry's draw (not RebuildWindow.skip_rows,
  // which is one lower: with it every ticket would be scored on a draw it was fitted on).
  ok(/^\s+profit = backtestBook\.unit_total\(name, tickets, \[entry\[1\] for entry in historyData\], helpers\)$/m.test(py) && !/helpers\.calculate_profit\(/.test(py) && !/update_matching_numbers/.test(py)
    && /"hitsPairing": backtestBook\.PAIRING\}$/m.test(py) && /^\s+tuning\["hits_pairing"\] = dayVariety\.get\("hitsPairing"\)$/m.test(py)
    && /^\s+name, skipLastColumns, skipRows=len\(historyData\)-historyIndex, years_back=years_back/m.test(py) && !/rebuildWindow|RebuildWindow\.skip_rows\(/.test(py.replace(/#.*$/gm, '')),
  'the deep-learning tuner fits each retrain on the draws before its own and totals its tickets on their own draws');
  ok(/STUDY_SUFFIX = "skill"/.test(fs.readFileSync(path.join(__dirname, '..', 'src', 'DeepLearningTuning.py'), 'utf-8'))
    && hyperopts.studyKey('lotto', 'gnn_model') === 'lotto-gnn_model-skill', 'the study key is the tuner\'s');

  // --- the other tuners' rows are theirs (STRATEGY_DISPLAY_NAMES), and remote-hyperopt.sh runs every script ---
  const pyMap = (file, name) => {
    const src = fs.readFileSync(path.join(__dirname, '..', file), 'utf-8');
    const at = src.indexOf(`${name} = {`);
    const blk = src.slice(at, src.indexOf('}', at));
    return Object.fromEntries([...blk.matchAll(/"(\w+)": "([^"]+)"/g)].map((m) => [m[1], m[2]]));
  };
  const stat = pyMap('HyperoptStatistics.py', 'STRATEGY_DISPLAY_NAMES');
  ok(Object.entries(stat).every(([k, name]) => hyperopts.TUNERS.statistics.rows[k] === name) && Object.keys(stat).length === 8, `statistics rows match: ${JSON.stringify(stat)}`);
  const mm = fs.readFileSync(path.join(__dirname, '..', 'src', 'MarketModels.py'), 'utf-8');
  ok(mm.includes(`GARCH_NAME = "${hyperopts.TUNERS.statistics.rows.Garch}"`) && mm.includes(`HMM_NAME = "${hyperopts.TUNERS.statistics.rows.RegimeHmm}"`), 'the market rows\' names');
  ok(JSON.stringify(pyMap('HyperoptBoost.py', 'STRATEGY_DISPLAY_NAMES')) === JSON.stringify(hyperopts.TUNERS.boost.rows), 'boosting rows match');
  const rh = fs.readFileSync(path.join(__dirname, '..', 'worker', 'remote-hyperopt.sh'), 'utf-8');
  ok(Object.values(hyperopts.TUNERS).every((t) => rh.includes(t.script) && fs.existsSync(path.join(__dirname, '..', t.script))), 'every tuner script exists and remote-hyperopt.sh accepts it');

  // --- the form ---
  const p = hyperopts.parse({ game: 'lotto', model: 'gnn_model' });
  // 23 Dec 2026: 12 trials (the points of the row's fixed design), and - no days named - the aim's own: 5 for variety, 3 for skill
  ok(p.ok && p.params.trials === 12 && p.params.days === 5 && p.params.trainSeconds === 240 && p.params.pruneAfterDays === 2
    && p.params.trialTimeout === 7200 && p.params.gateSeMargin === 1 && p.params.gate === true && p.params.fresh === false, `the tuner's defaults: ${JSON.stringify(p)}`);
  ok(!hyperopts.parse({ game: 'crypto', model: 'gnn_model' }).ok, 'a market is refused');
  ok(!hyperopts.parse({ game: 'lotto', model: 'GNN Model' }).ok, 'the display name is not a model type');
  ok(!hyperopts.parse({ game: 'lotto', model: 'gnn_model', trials: 2.5 }).ok, 'trials are whole');
  ok(!hyperopts.parse({ game: 'lotto', model: 'gnn_model', trials: 101 }).ok, 'at most 100 trials');
  ok(!hyperopts.parse({ game: 'lotto', model: 'gnn_model', days: 3, pruneAfterDays: 4 }).ok, 'pruning after more days than a trial has is refused');
  ok(!hyperopts.parse({ game: 'lotto', model: 'gnn_model', trainSeconds: '240; rm -rf /' }).ok, 'not a number: refused');
  const q = hyperopts.parse({ game: 'pick3', model: 'transformer_model', trials: '4', days: '4', pruneAfterDays: 0, gate: false, history: 'fresh', gateSeMargin: '0.5' });
  ok(q.ok && q.params.trials === 4 && q.params.gate === false && q.params.fresh === true && q.params.gateSeMargin === 0.5, 'strings from the form are read');
  ok(JSON.stringify(hyperopts.argsOf(q.params)) === JSON.stringify(['-g', 'pick3', '-m', 'transformer_model', '-t', '4', '-d', '4', '--train-seconds', '240',
    '--prune-after-days', '0', '--trial-timeout', '7200', '--gate', 'false', '--gate-se-margin', '0.5', '--variety-line', '0.95', '--aim', 'variety', '--loss-tolerance', '0.025']), `the tuner's arguments: ${hyperopts.argsOf(q.params).join(' ')}`);
  // History (22 Dec 2026): fresh is a stamp the start gives the run, never the tuner's own --fresh (which would start fresh on every resume)
  ok(hyperopts.argsOf({ ...q.params, historyFrom: '20261222T101500Z' }).join(' ').endsWith('--loss-tolerance 0.025 --history-from 20261222T101500Z') && !hyperopts.argsOf({ ...q.params, historyFrom: '20261222T101500Z' }).includes('--fresh'), 'a fresh start reaches the tuner as --history-from');
  ok(hyperopts.argsOf(q.params).every((a) => /^[A-Za-z0-9,._-]+$/.test(a)), 'every argument passes remote-hyperopt.sh\'s check');
  // the aim (14 Nov 2026): variety by default with its tolerance, each aim its own study; a record without one is skill
  ok(p.params.aim === 'variety' && p.params.lossTolerance === 0.025 && /AIM = "variety"/.test(fs.readFileSync(path.join(__dirname, '..', 'src', 'DeepLearningTuning.py'), 'utf-8'))
    && /LOSS_TOLERANCE = 0\.025\b/.test(fs.readFileSync(path.join(__dirname, '..', 'src', 'DeepLearningTuning.py'), 'utf-8')), 'the default aim and tolerance are the tuner\'s');
  const sk = hyperopts.parse({ game: 'pick3', model: 'lstm_model', aim: 'skill', lossTolerance: 0.5 });
  ok(sk.ok && sk.params.aim === 'skill' && sk.params.lossTolerance === undefined && hyperopts.argsOf(sk.params).join(' ').includes('--aim skill') && !hyperopts.argsOf(sk.params).includes('--loss-tolerance'), 'skill: no tolerance');
  ok(hyperopts.parse({ game: 'pick3', model: 'lstm_model', lossTolerance: '0.04' }).params.lossTolerance === 0.04, 'the tolerance from the form');
  ok(!hyperopts.parse({ game: 'pick3', model: 'lstm_model', aim: 'hits' }).ok && !hyperopts.parse({ game: 'pick3', model: 'lstm_model', lossTolerance: 0 }).ok
    && !hyperopts.parse({ game: 'pick3', model: 'lstm_model', lossTolerance: 'x' }).ok && !hyperopts.parse({ game: 'pick3', model: 'lstm_model', lossTolerance: 2 }).ok, 'another aim or a tolerance out of range: refused');
  ok(hyperopts.studyKey('pick3', 'lstm_model', 'variety') === 'pick3-lstm_model-variety' && hyperopts.TUNERS.deeplearning.studyKeys(p.params)[0] === 'lotto-gnn_model-variety'
    && hyperopts.TUNERS.deeplearning.studyKeys({ game: 'lotto', model: 'gnn_model' })[0] === 'lotto-gnn_model-skill', 'each aim its own study; a record from before the aim is skill');
  ok(hyperopts.parse({ tuner: 'statistics', game: 'lotto', model: 'Markov' }).params.aim === undefined, 'the other tuners have no aim');
  ok(hyperopts.parse({ game: 'lotto', model: 'gnn_model', aim: 'skill' }).params.days === 3 && hyperopts.parse({ game: 'lotto', model: 'gnn_model', days: 7 }).params.days === 7
    && hyperopts.parse({ tuner: 'statistics', game: 'lotto', model: 'Markov' }).params.days !== 5 && !hyperopts.parse({ game: 'lotto', model: 'gnn_model', aim: 'skill', pruneAfterDays: 4 }).ok,
  'days per trial: the aim\'s own unless the form names them; pruning later than the aim\'s days is refused');
  {
    const dlt = fs.readFileSync(path.join(__dirname, '..', 'src', 'DeepLearningTuning.py'), 'utf-8');
    ok(/^TRIALS = 12$/m.test(dlt) && /^DAYS_BY_AIM = \{"skill": 3, "variety": 5\}$/m.test(dlt) && /^PRUNE_STARTUP_TRIALS = 5$/m.test(dlt)
      && hyperopts.FIELDS.trials.default === 12 && hyperopts.DAYS_BY_AIM.skill === 3 && hyperopts.DAYS_BY_AIM.variety === 5, 'the form\'s trials and days are the tuner\'s own');
  }
  // the budget (23 Dec 2026): the planted control of the result besides - at most 18 trainings of the train seconds and a minute each
  ok(hyperopts.budgetOf(p.params) === 14 * 7200 + 3600 + 18 * 300, 'the budget: every trial and both references at the trial timeout, an hour, and the planted control');
  ok(hyperopts.budgetOf({ ...p.params, trainSeconds: 600 }) - hyperopts.budgetOf(p.params) === 18 * 360 && hyperopts.budgetOf(hyperopts.parse({ tuner: 'statistics', game: 'lotto', model: 'Markov' }).params) % 300 === 0
    && hyperopts.budgetOf({ tuner: 'statistics', game: 'lotto', model: 'Markov', trials: 1, trialTimeout: 100, gate: false }) === 100 + 3600 + 1800, 'the control\'s time follows the train seconds; the other tuners have none');
  ok(hyperopts.budgetOf({ ...p.params, trials: 100, trialTimeout: 21600 }) === 14 * 24 * 3600, 'at most two weeks');

  // --- trials, draws and History left to the tuner (23 Dec 2026): the form's numbers are the tuners' own tables, and a
  // number left at them is not passed - so the per-row and per-game defaults apply, and a later change of a table with them ---
  {
    const { execFileSync } = require('child_process');
    const ask = (code) => JSON.parse(execFileSync('python3', ['-c', code], { cwd: path.join(__dirname, '..'), encoding: 'utf-8', stdio: ['ignore', 'pipe', 'ignore'],
      env: { ...process.env, PYTHONDONTWRITEBYTECODE: '1', CUDA_VISIBLE_DEVICES: '-1' } }).trim().split('\n').pop());
    const T = hyperopts.TUNERS;
    const cells = (tuner) => Object.fromEntries(Object.keys(T[tuner].rows).flatMap((row) => T[tuner].games.filter((g) => !T[tuner].rowGames[row] || T[tuner].rowGames[row].includes(g))
      .map((g) => { const own = hyperopts.ownOf(tuner, row, g); return [`${row}/${g}`, [own.trials, own.days]]; })));
    const same = (got, want, what) => ok(JSON.stringify(Object.entries(got).sort()) === JSON.stringify(Object.entries(want).sort()), `${what}: ${JSON.stringify(got)}`);
    same(cells('statistics'), ask(`import json, HyperoptStatistics as h; print(json.dumps({k: [h.row_trials(k.split("/")[0]), h.scored_days(*k.split("/"))] for k in ${JSON.stringify(Object.keys(cells('statistics')))}}))`), 'statistics: trials per row and draws per game');
    same(cells('boost'), ask(`import json, HyperoptBoost as h; d = [int(x) for x in __import__("re").findall(r"'-d', '--days', type=int, default=(\\d+)", open("HyperoptBoost.py").read())]; print(json.dumps({k: [h.trials_for(*k.split("/")), d[0]] for k in ${JSON.stringify(Object.keys(cells('boost')))}}))`), 'boosting');
    same(cells('quantum'), ask(`import json, HyperoptQuantum as h; d = [int(x) for x in __import__("re").findall(r"'-d', '--days', type=int, default=(\\d+)", open("HyperoptQuantum.py").read())]; print(json.dumps({k: [h.trials_for(k.split("/")[0] or "quantum_kernel", k.split("/")[1]), d[0]] for k in ${JSON.stringify(Object.keys(cells('quantum')))}}))`), 'quantum');
    same(cells('rlticket'), ask(`import json, HyperoptRLTicket as h; print(json.dumps({k: [h.trials_for(k[1:]), h.days_for(k[1:])] for k in ${JSON.stringify(Object.keys(cells('rlticket')))}}))`), 'RL ticket and position');
    ok(!T.rlticket.games.includes('jokerplus') && JSON.stringify([...T.rlticket.games].sort()) === JSON.stringify(ask('import json, HyperoptRLTicket as h; print(json.dumps(sorted(h.GAME_CONFIG)))')), 'the RL form offers the games its tuner knows');
    same(cells('ensemble'), ask(`import json, HyperoptEnsemble as h; d = [int(x) for x in __import__("re").findall(r"'-d', '--days', type=int, default=(\\d+)", open("HyperoptEnsemble.py").read())]; print(json.dumps({k: [h.DEFAULT_MAX_EVALUATIONS, d[0]] for k in ${JSON.stringify(Object.keys(cells('ensemble')))}}))`), 'ensemble');
    ok(ask('import json; from src import DeepLearningTuning as d; print(json.dumps([[d.trials_for(m, g), d.days_for(a, g)] for m in ("lstm_model", "gnn_model") for g in ("pick3", "keno", "lotto") for a in ("skill", "variety")]))')
      .every((x, i) => x[0] === 12 && x[1] === (i % 2 ? 5 : 3)) && hyperopts.ownOf('deeplearning', 'gnn_model', 'keno', 'variety').days === 5 && hyperopts.ownOf('deeplearning', 'gnn_model', 'keno', 'skill').trials === 12, 'deep learning: 12 trials, the aim\'s draws');
    ok(ask('import json, HyperoptStatistics as h, HyperoptQuantum as q; print(json.dumps([h.HAND_TRIALS, len(q.SEEDS), sorted(h.CONTINUED_ROWS)]))').join() === `${hyperopts.STAT_HAND_TRIALS},${T.quantum.seeds},Garch,RegimeHmm`,
      'the count of a one-point row opened by hand, the quantum fits per trial and the rows that continue are the tuners\'');
    // the numbers named as they are, or not at all: nothing is passed; another number is
    const markov = { tuner: 'statistics', game: 'lotto', model: 'Markov' };
    const argsFor = (body) => hyperopts.argsOf(hyperopts.parse(body).params).join(' ');
    ok(!/ -[td] /.test(argsFor(markov)) && !/ -[td] /.test(argsFor({ ...markov, trials: 8, days: '300' })) && / -t 12 /.test(argsFor({ ...markov, trials: 12 })) && !/ -d /.test(argsFor({ ...markov, trials: 12 }))
      && / -d 90 /.test(argsFor({ ...markov, days: 90 })) && hyperopts.parse({ ...markov, trials: 12 }).params.defaulted.join() === 'days' && !('defaulted' in hyperopts.parse({ ...markov, trials: 12, days: 90 }).params),
      `a number is passed only when it is not the tuner's own: ${argsFor({ ...markov, trials: 12 })}`);
    ok(['boost:XGBoost', 'quantum:', 'rlticket:', 'ensemble:', 'deeplearning:gnn_model'].every((x) => !/ -[td] /.test(argsFor({ tuner: x.split(':')[0], game: 'keno', model: x.split(':')[1] }))), 'so with every tuner');
    ok(/ -t 15 -d 90 /.test(hyperopts.argsOf({ tuner: 'statistics', game: 'lotto', model: 'Markov', trials: 15, days: 90, trialTimeout: 1200, gate: true, gateSeMargin: 1 }).join(' ')), 'a record from before carries its own numbers');
    // a one-point row whose range is opened by hand: the tuner scores four points (HAND_TRIALS), and the record says so
    const opened = hyperopts.parse({ tuner: 'statistics', game: 'lotto', model: 'PoissonMonteCarlo', trials: 1, ranges: { poissonMonteCarloWeightFactor: { low: 0.5, high: 1 } } }).params;
    ok(opened.trials === 4 && opened.defaulted.join() === 'trials,days' && !hyperopts.argsOf(opened).includes('-t') && hyperopts.parse({ tuner: 'statistics', game: 'lotto', model: 'PoissonMonteCarlo' }).params.trials === 1, 'a one-point row with an opened range: four points');
    ok(hyperopts.budgetOf({ tuner: 'quantum', trials: 4, trialTimeout: 1800, gate: true }) === 6 * 1800 * 3 + 3600 + 1800, 'a quantum trial and reference may take three fits\' time');
    // History: what the row's tuner does by itself, unless the form says otherwise
    const hist = (body) => { const q0 = hyperopts.parse(body).params; return [q0.fresh, hyperopts.argsOf(q0).includes('--continue-history')].join(); };
    const garch = { tuner: 'statistics', game: 'crypto', model: 'Garch' };
    ok([markov, { tuner: 'boost', game: 'lotto', model: 'XGBoost' }, { tuner: 'quantum', game: 'lotto' }, { tuner: 'rlticket', game: 'lotto' }].every((b) => hist(b) === 'true,false' && hist({ ...b, history: 'continue' }) === 'false,true'),
      'the tuners of a fixed design start fresh by themselves; continue passes --continue-history');
    ok([garch, { ...garch, model: 'RegimeHmm' }, { game: 'lotto', model: 'gnn_model' }].every((b) => hist(b) === 'false,false' && hist({ ...b, history: 'continue' }) === 'false,false' && hist({ ...b, history: 'fresh' }) === 'true,false'), 'GARCH, the Regime HMM and deep learning continue by themselves');
    ok(hist({ tuner: 'ensemble', game: 'lotto' }) === 'true,false' && /fresh on every run/.test(hyperopts.parse({ tuner: 'ensemble', game: 'lotto', history: 'continue' }).message), 'the ensemble tuner cannot continue, and the page says so');
    const pySrc = (n) => fs.readFileSync(path.join(__dirname, '..', `${n}.py`), 'utf-8');
    ok(['HyperoptStatistics', 'HyperoptBoost', 'HyperoptQuantum', 'HyperoptRLTicket'].every((n) => /'--continue-history', action='store_true'/.test(pySrc(n))) && ['HyperoptEnsemble', 'HyperoptDeepLearning'].every((n) => !/--continue-history'/.test(pySrc(n))),
      'the flag is known to exactly the tuners it is passed to');
    // a design point stopped under memory pressure is run again instead of a sampled trial, by every tuner that hands the
    // runner its after-trial step (HyperoptRLTicket.requeue_stopped; the boosting tuner since the review of 23 Dec 2026)
    ok(/requeue_stopped\(studyName, optunaDatabase, known_trials, parallel\)/.test(pySrc('HyperoptBoost')) && /on_trial_done=afterTrial\)/.test(pySrc('HyperoptBoost'))
      && ['HyperoptQuantum', 'HyperoptRLTicket'].every((n) => /requeue_stopped\(studyName, optunaDatabase, known_trials, parallel\)/.test(pySrc(n))), 'a stopped design point is queued again');
    // the list tells the page all of it
    const lt = hyperopts.list(root, null).tuners;
    ok(lt.statistics.own.Markov.keno.days === 360 && lt.statistics.own.Garch.lotto === undefined && lt.rlticket.own[''].crypto.trials === 3 && lt.statistics.history.Garch === 'continue' && lt.statistics.history.Markov === 'fresh'
      && lt.ensemble.alwaysFresh === true && lt.quantum.seeds === 3 && lt.deeplearning.plantedRuns === 18 && lt.boost.plantedRuns === 0, 'the list carries the tables, the histories, the fits per trial and the control\'s trainings');
    // the score tables of the retrain and the quantum tuner: a table of the columns before 23 Dec 2026 is refused (format 5)
    ok(Number((/^META_TABLE_FORMAT = (\d+)$/m.exec(pySrc('TrainMetaLearner')) || [])[1]) >= 5, 'META_TABLE_FORMAT: a format-4 table holds the old foundation and Poisson columns');
  }

  // --- start on a stub lane ---
  let queued = [];
  let laneCfg = { host: 'root@gpu.test' };
  let state = { current: null, queued: [], configured: true, host: 'gpu.test' };
  const lane = {
    config: () => laneCfg,
    queue: (id, by, days, deps) => { queued.push({ id, by, days, deps }); state.queued.push(id); return { ok: true, status: 200, message: 'Hyperopt started on the GPU worker' }; },
    cancel: (id) => { state.queued = state.queued.filter((x) => x !== id); return { ok: true, status: 200, message: 'Removed from the queue' }; },
    stopRun: (runId) => ({ ok: true, status: 200, message: `stopping ${runId}` }),
    backtestState: () => state,
  };
  const W = { lane: (k) => (k === 'gpu' ? lane : null) };
  const t0 = new Date('2026-11-11T12:00:00Z');
  const r = hyperopts.start(root, { game: 'lotto', model: 'gnn_model', trials: 5, aim: 'skill' }, 'tester', W, t0);
  ok(r.ok && r.id === 'lotto-gnn-model-20261111120000', `started: ${JSON.stringify(r)}`);
  ok(queued.length === 1 && queued[0].deps.hyperopt.budget === 7 * 7200 + 3600 + 18 * 300 && queued[0].deps.hyperopt.args.includes('gnn_model'), 'queued on the GPU lane as a hyperopt with its budget and arguments');
  const rec = hyperopts.readRecord(root, r.id);
  ok(rec.status === 'queued' && rec.row === 'GNN Model' && rec.worker === 'gpu' && rec.by === 'tester', 'the record');
  ok(fs.existsSync(path.join(root, 'config', 'hyperopts', `${r.id}.served.json`)), 'the served file is snapshotted');
  ok(hyperopts.start(root, { game: 'lotto', model: 'gnn_model' }, 'tester', W, t0).status === 409, 'the same second twice: refused');
  laneCfg = null;
  ok(hyperopts.start(root, { game: 'lotto', model: 'gnn_model' }, 'tester', W).status === 503, 'no GPU worker: refused');
  laneCfg = { host: 'root@gpu.test' };

  // --- the views ---
  let v = hyperopts.list(root, state).hyperopts[0];
  ok(v.status === 'queued' && v.place === 1 && v.study === null, 'queued, first in line, no result yet');
  state.current = { id: r.id, runId: 'gpu-hyperopt-x', type: 'hyperopt' };
  state.queued = [];
  ok(hyperopts.list(root, state).hyperopts[0].status === 'running', 'started on the lane: running before the record says so');
  const resultFile = path.join(root, 'config', 'hyperopts', `${r.id}.result.json`);
  const study = { game: 'lotto', model: 'gnn_model', status: 'running', wanted: 5, progress: { done: 2, states: { COMPLETE: 2 }, best: { trial: 7, score: 0.01, params: { gnn_gcnUnits: 64 } } } };
  fs.writeFileSync(resultFile, JSON.stringify({ studies: { 'lotto-gnn_model-skill': study } }));
  v = hyperopts.viewOf(root, hyperopts.readRecord(root, r.id), state, { full: true });
  ok(v.study.progress.done === 2 && Object.keys(v.apply).length === 0, 'the progress shows; nothing to apply while it runs');
  ok(hyperopts.apply(root, r.id, {}, 'tester', t0, { lockHolder: () => null }).status === 409, 'apply refused before the study is done');

  // the gate kept what is served: nothing to write unless this run's best is applied against it
  Object.assign(study, { status: 'done', decision: 'kept', reason: 'inside one SE', params: null, challengerParams: { gnn_gcnUnits: 64, gnn_dropout: 0.3 },
    record: { decision: 'kept', reason: 'inside one SE', challenger: 0.01, incumbent: 0.008 }, summary: 'x' });
  fs.writeFileSync(resultFile, JSON.stringify({ studies: { 'lotto-gnn_model-skill': study } }));
  state.current = null;
  const recRunning = hyperopts.readRecord(root, r.id);
  fs.writeFileSync(path.join(root, 'config', 'hyperopts', `${r.id}.json`), JSON.stringify({ ...recRunning, status: 'done' }));
  v = hyperopts.viewOf(root, hyperopts.readRecord(root, r.id), state, { full: true });
  const va = v.apply['lotto-gnn_model-skill'];
  ok(v.status === 'done' && va.gate === null && va.challenger.changes.length === 2 && va.challenger.changedSince.length === 0, `the view: no gate write, the best trial would change two values: ${JSON.stringify(v.apply)}`);
  ok(!('summary' in hyperopts.list(root, state).hyperopts[0].study), 'the list leaves the long parts out');
  let a = hyperopts.apply(root, r.id, { what: 'gate' }, 'tester', t0, { lockHolder: () => null });
  ok(!a.ok && /kept/.test(a.message), `the gate's "kept" has nothing to write: ${a.message}`);
  a = hyperopts.apply(root, r.id, { what: 'challenger' }, 'tester', t0, { lockHolder: () => 4242 });
  ok(!a.ok && /process\.lock, PID 4242/.test(a.message) && readServed().gnn_gcnUnits === 48, 'refused while a job holds process.lock, nothing written');
  // a value changed on this server since the run started: the gate compared against the old one
  writeServed({ ...served0, gnn_dropout: 0.25 });
  a = hyperopts.apply(root, r.id, { what: 'challenger' }, 'tester', t0, { lockHolder: () => null });
  ok(!a.ok && /changed since the run started \(gnn_dropout\)/.test(a.message) && readServed().gnn_gcnUnits === 48, `changed since: asks first: ${a.message}`);
  a = hyperopts.apply(root, r.id, { what: 'challenger', anyway: true }, 'tester', t0, { lockHolder: () => null });
  const after = readServed();
  ok(a.ok && after.gnn_gcnUnits === 64 && after.gnn_dropout === 0.3 && after.markovAlpha === 1 && after.yearsOfHistory === 10, `applied: only the model's values change: ${a.message}`);
  ok(after.tuningGate['Markov Model'].decision === 'kept' && after.tuningGate['GNN Model'].decision === 'replaced'
    && /applied by hand by tester against the gate's verdict \(kept/.test(after.tuningGate['GNN Model'].reason)
    && after.tuningGate['GNN Model'].applied.hyperopt === r.id && after.tuningGate['GNN Model'].applied.changedSince[0] === 'gnn_dropout', 'the gate record says it was applied by hand, against the gate');
  ok(hyperopts.readRecord(root, r.id).applied.by === 'tester', 'the hyperopt record says so');
  ok(hyperopts.apply(root, r.id, { what: 'challenger' }, 'tester', t0, { lockHolder: () => null }).status === 409, 'applied once only');
  // the row trains from new weights once, as after a manual value on Parameters (28 Dec 2026)
  const overridesOf = () => JSON.parse(fs.readFileSync(path.join(root, 'config', 'paramOverrides.json'), 'utf-8')).games;
  ok(/GNN trains from new weights on the next lottery run \(06:00\)/.test(a.message) && overridesOf().lotto.fresh['GNN Model'] === t0.toISOString()
    && Object.keys(overridesOf().lotto.fresh).length === 1, `an applied deep-learning setting asks for fresh weights: ${a.message}`);
  ok(Object.keys(hyperopts.viewOf(root, hyperopts.readRecord(root, r.id), state, { full: true }).apply).length === 0, 'and nothing more to apply');

  // a gate that replaced: its parameters are applied as the tuner would have written them
  writeServed(served0);
  const r2 = hyperopts.start(root, { game: 'lotto', model: 'gnn_model', aim: 'skill' }, 'tester', W, new Date('2026-11-11T12:00:01Z'));
  fs.writeFileSync(path.join(root, 'config', 'hyperopts', `${r2.id}.result.json`), JSON.stringify({ studies: { 'lotto-gnn_model-skill': {
    status: 'done', decision: 'replaced', reason: 'beats both', params: { gnn_gcnUnits: 96 }, challengerParams: { gnn_gcnUnits: 96 }, record: { decision: 'replaced', reason: 'beats both' } } } }));
  ok(hyperopts.viewOf(root, hyperopts.readRecord(root, r2.id), state, { full: true }).apply['lotto-gnn_model-skill'].challenger === null, 'replaced: one choice only');
  ok(hyperopts.apply(root, r2.id, { what: 'challenger' }, 'tester', t0, { lockHolder: () => null }).status === 409, 'and not as "against the gate"');
  a = hyperopts.apply(root, r2.id, { what: 'gate' }, 'tester', t0, { lockHolder: () => null });
  ok(a.ok && readServed().gnn_gcnUnits === 96 && readServed().tuningGate['GNN Model'].decision === 'replaced' && readServed().tuningGate['GNN Model'].reason === 'beats both', 'the gate\'s result is written with its own record');

  // which rows an Apply trains from new weights: those whose served settings change, and no other (28 Dec 2026)
  {
    const froot = path.join(tmp, 'freshapply');
    fs.mkdirSync(path.join(froot, 'config'), { recursive: true });
    const lstmServed = { yearsOfHistory: 10, lstm_units: 32, windowSize: 12, learningRate: 0.001, labelSmoothing: 0.05, optimizer_type: 'adagrad' };
    let n = 0;
    const applied = (values, manual = null) => {
      n += 1;
      fs.writeFileSync(path.join(froot, 'bestParams_lotto.json'), JSON.stringify(lstmServed));
      fs.writeFileSync(path.join(froot, 'config', 'paramOverrides.json'), JSON.stringify({ version: 1, games: manual ? { lotto: { overrides: manual } } : {} }));
      const rec = hyperopts.start(froot, { game: 'lotto', model: 'lstm_model', aim: 'skill' }, 'tester', W, new Date(Date.UTC(2026, 11, 28, 12, 0, n)));
      fs.writeFileSync(path.join(froot, 'config', 'hyperopts', `${rec.id}.result.json`), JSON.stringify({ studies: { 'lotto-lstm_model-skill': {
        status: 'done', decision: 'replaced', reason: 'r', params: values, record: { decision: 'replaced', reason: 'r' } } } }));
      fs.writeFileSync(path.join(froot, 'config', 'hyperopts', `${rec.id}.json`), JSON.stringify({ ...hyperopts.readRecord(froot, rec.id), status: 'done' }));
      const res = hyperopts.apply(froot, rec.id, { what: 'gate' }, 'tester', t0, { lockHolder: () => null });
      const game = JSON.parse(fs.readFileSync(path.join(froot, 'config', 'paramOverrides.json'), 'utf-8')).games.lotto || {};
      return { res, fresh: Object.keys(game.fresh || {}).sort().join(', '), overrides: game.overrides };
    };
    let f = applied({ learningRate: 0.0005, lstm_units: 32 });
    ok(f.res.ok && f.fresh === 'LSTM Base Model, LSTM Smoothed Model' && /LSTM Base, LSTM Smoothed train from new weights/.test(f.res.message), `the LSTM study's settings are two rows': ${f.res.message}`);
    f = applied({ labelSmoothing: 0.02 });
    ok(f.fresh === 'LSTM Smoothed Model' && /LSTM Smoothed trains from new weights/.test(f.res.message), 'the smoothing is read by one of them');
    f = applied({ learningRate: 0.001, lstm_units: 32, optimizer_type: 'adam', batchSize: hyperopts.defaultOf('lstm_model', 'batchSize') });
    ok(f.res.ok && f.fresh === '' && !/new weights/.test(f.res.message), `the values served already, a key nothing reads and a code default written out: nothing retrains: ${f.res.message}`);
    f = applied({ learningRate: 0.0005 }, { learningRate: { value: 0.002, rows: ['LSTM Base Model', 'LSTM Smoothed Model'] } });
    ok(f.res.ok && f.fresh === '' && f.overrides.learningRate.value === 0.002, 'a manual value hides the applied one: nothing changes for the row, and the manual value stays');
  }

  // cancel and stop
  const r3 = hyperopts.start(root, { game: 'keno', model: 'lstm_model' }, 'tester', W, new Date('2026-11-11T12:00:02Z'));
  ok(hyperopts.cancel(root, r3.id, 'tester', W).ok && hyperopts.readRecord(root, r3.id).status === 'cancelled' && !state.queued.includes(r3.id), 'a queued one is cancelled');
  state.current = { id: r2.id, runId: 'gpu-hyperopt-y', type: 'hyperopt' };
  ok(/^Hyperopt stopping: its finished trials stay/.test(hyperopts.cancel(root, r2.id, 'tester', W).message), 'the running one is stopped through the lane');
  state.current = null;
  ok(hyperopts.cancel(root, 'nope', 'tester', W).status === 404, 'unknown id');

  // delete (14 Nov 2026): refused while queued or running; the record, result, served snapshot and log go, bestParams stays
  const r4 = hyperopts.start(root, { game: 'pick3', model: 'lstm_model' }, 'tester', W, new Date('2026-11-11T12:00:03Z'));
  ok(r4.ok && hyperopts.readRecord(root, r4.id).aim === 'variety' && hyperopts.readRecord(root, r4.id).lossTolerance === 0.025 && /aim variety/.test(r4.message), `a run records its aim: ${r4.message}`);
  let d = hyperopts.remove(root, r4.id, 'tester', W);
  ok(d.status === 409 && /queued: cancel it first/.test(d.message) && hyperopts.readRecord(root, r4.id), 'a queued one is not deleted');
  state.current = { id: r4.id, runId: 'gpu-hyperopt-z', type: 'hyperopt' };
  state.queued = [];
  d = hyperopts.remove(root, r4.id, 'tester', W);
  ok(d.status === 409 && /running: stop it first/.test(d.message), 'a running one is not deleted');
  state.current = null;
  fs.mkdirSync(path.join(root, 'log', 'hyperopts'), { recursive: true });
  fs.writeFileSync(path.join(root, 'log', 'hyperopts', `${r2.id}.log`), 'x\n');
  fs.writeFileSync(path.join(root, 'config', 'hyperopts', `${r2.id}.result.json.worker`), '{}');
  const other = fs.readdirSync(path.join(root, 'config', 'hyperopts')).filter((n) => !n.startsWith(`${r2.id}.`)).sort().join(',');
  const servedBefore = JSON.stringify(readServed());
  d = hyperopts.remove(root, r2.id, 'tester', W);
  ok(d.ok && /stays in bestParams/.test(d.message) && /applied/.test(d.detail) && !hyperopts.readRecord(root, r2.id)
    && !fs.readdirSync(path.join(root, 'config', 'hyperopts')).some((n) => n.startsWith(`${r2.id}.`)) && !fs.existsSync(path.join(root, 'log', 'hyperopts', `${r2.id}.log`)),
    `an applied run is deleted with its files: ${d.message}`);
  ok(fs.readdirSync(path.join(root, 'config', 'hyperopts')).filter((n) => !n.startsWith(`${r2.id}.`)).sort().join(',') === other && JSON.stringify(readServed()) === servedBefore
    && !hyperopts.list(root, state).hyperopts.some((h) => h.id === r2.id), 'the other runs and the served values are untouched');
  ok(hyperopts.remove(root, r2.id, 'tester', W).status === 404 && hyperopts.remove(root, '../../bestParams_lotto', 'tester', W).status === 404, 'unknown id, or a path: 404');
  ok(hyperopts.remove(root, r3.id, 'tester', null).ok, 'a cancelled one goes without a lane');

  // --- the planted positive control (23 Dec 2026; src/PlantedControl.py, audit findings dl-core-and-fixes-1 and -2) ---
  // A deep-learning study's result carries the control of the settings it would write; Apply keeps it on the gate's
  // record only when it ran at what is written; the pages read a row's control only while the row is served with the
  // settings the control ran at (the file, the manual overrides, the code default for a key the file does not hold).
  {
    const { execFileSync } = require('child_process');
    const proot = path.join(tmp, 'planted');
    fs.mkdirSync(path.join(proot, 'config'), { recursive: true });
    const pfile = (v) => fs.writeFileSync(path.join(proot, 'bestParams_pick3.json'), JSON.stringify(v));
    const pread = () => JSON.parse(fs.readFileSync(path.join(proot, 'bestParams_pick3.json'), 'utf-8'));
    // the defaults table is the tuner's (what Predictor.py serves for a key the file does not hold)
    const pyDefaults = JSON.parse(execFileSync('python3', ['-c', 'import json; from src import DeepLearningTuning as d; print(json.dumps({"shared": d._PREFIXED_DEFAULTS, "rows": d._MODEL_DEFAULTS, "lstm": d._LSTM_DEFAULTS}))'],
      { cwd: path.join(__dirname, '..'), encoding: 'utf-8', stdio: ['ignore', 'pipe', 'ignore'] }));
    ok(JSON.stringify(pyDefaults) === JSON.stringify(hyperopts.DL_DEFAULTS), 'DL_DEFAULTS is src/DeepLearningTuning\'s table of code defaults');
    const pyRows = JSON.parse(execFileSync('python3', ['-c', 'import json; from src import PlantedControl as p; print(json.dumps({"rows": {k: [v[2], v[3]] for k, v in p.ROWS.items()}, "blind": p.BLIND_LABEL, "store": p.STORE, "code": p.ROW_CODE, "setRows": p.SET_NETWORK, "setGames": p.SET_GAMES, "classes": {k: s["classes"] for k, s in p.SHAPES.items() if s["kind"] == "positional"}}))'],
      { cwd: path.join(__dirname, '..'), encoding: 'utf-8', stdio: ['ignore', 'pipe', 'ignore'] }));
    ok(JSON.stringify(pyRows.rows) === JSON.stringify(hyperopts.PLANTED_ROWS) && pyRows.blind === hyperopts.PLANTED_BLIND && pyRows.store === hyperopts.PLANTED_FILE,
      'the rows, the label and the hand-run store are src/PlantedControl\'s');
    ok(JSON.stringify(pyRows.code) === JSON.stringify(hyperopts.PLANTED_CODE) && JSON.stringify(pyRows.classes) === JSON.stringify(hyperopts.PLANTED_CLASSES),
      'the rows\' code versions and the shapes\' values are src/PlantedControl\'s (25 Dec 2026)');
    ok(JSON.stringify(pyRows.setRows) === JSON.stringify(hyperopts.PLANTED_SET_NETWORK) && JSON.stringify(pyRows.setGames) === JSON.stringify(hyperopts.SET_GAMES),
      'the rows that are another network on the set games are src/PlantedControl\'s');
    ok(hyperopts.PLANTED_CODE.gnn_model && hyperopts.PLANTED_CODE.unified_lstm_tcn_model && !('lstm_model' in hyperopts.PLANTED_CODE), 'the versions are the marks in the rows\' own modules (2026-12-28); the LSTM rows have none');
    ok(hyperopts.defaultOf('tcn_model', 'tcn_windowSize') === 4 && hyperopts.defaultOf('gnn_model', 'gnn_numGcnLayers') === 1 && hyperopts.defaultOf('unified_lstm_tcn_model', 'unifiedLstmTcn_windowSize') === 12
      && hyperopts.defaultOf('transformer_model', 'transformer_windowSize') === 30 && hyperopts.defaultOf('lstm_model', 'windowSize') === 10 && hyperopts.defaultOf('tcn_model', 'windowSize') === undefined,
    'a row\'s code default: its own, else the shared one; the LSTM rows\' bare keys');

    const ultCode = { codeVersion: hyperopts.PLANTED_CODE.unified_lstm_tcn_model };
    const control = (over = {}) => ({
      version: 1, at: '2026-12-23T10:00:00+00:00', model: 'unified_lstm_tcn_model', row: 'UnifiedLstmTcn Model', shape: 'pick3', mode: 'ladder', status: 'blind', passed: false, blind: true,
      weakest: null, strongest: 0.5, cross: null, null: null, seedCount: 3, days: 2, epochs: 60, trainSeconds: 240, device: 'gpu', seconds: 1500, validationShare: 0.2,
      settings: { unifiedLstmTcn_windowSize: 60, unifiedLstmTcn_learningRate: 0.0003, unifiedLstmTcn_dropout: 0.3, unifiedLstmTcn_batchSize: 32, ...ultCode }, atDefault: ['batchSize', 'dropout'],
      label: 'blind at these settings', of: 'gate', game: 'pick3', cells: [{ plant: 'lag1', rho: 0.5, learns: 0, seeds: 3, passed: false, recovered: 0.002, achievable: 0.6257 }], ...over,
    });
    const seen = (over = {}) => control({ status: 'passed', passed: true, blind: false, weakest: 0.2, label: 'sees a planted signal down to rho 0.2',
      cells: [{ plant: 'lag1', rho: 0.5, learns: 3, seeds: 3, passed: true, recovered: 0.6 }, { plant: 'lag1', rho: 0.2, learns: 2, seeds: 3, passed: true, recovered: 0.1 }, { plant: 'lag1', rho: 0.1, learns: 0, seeds: 3, passed: false, recovered: 0 }], ...over });
    // current: every setting it ran at is what is served - by the file, or by the code default
    const servedPick3 = { yearsOfHistory: 10, unifiedLstmTcn_windowSize: 60, unifiedLstmTcn_learningRate: 0.0003 };
    ok(hyperopts.plantedCurrent(control(), servedPick3), 'the file\'s values and the code defaults (dropout 0.3, batch 32): the control describes what is served');
    ok(!hyperopts.plantedCurrent(control(), { ...servedPick3, unifiedLstmTcn_windowSize: 10 }), 'another served window: stale');
    ok(!hyperopts.plantedCurrent(control(), { ...servedPick3, unifiedLstmTcn_dropout: 0.5 }) && hyperopts.plantedCurrent(control(), { ...servedPick3, unifiedLstmTcn_dropout: 0.3 }), 'a key now in the file: its value decides');
    ok(!hyperopts.plantedCurrent(control({ settings: { ...control().settings, unifiedLstmTcn_batchSize: 16 } }), servedPick3), 'run at the code default of before (batch 16): stale now that the default is 32');
    ok(!hyperopts.plantedCurrent(control({ model: 'nope' }), servedPick3) && !hyperopts.plantedCurrent(null, servedPick3) && !hyperopts.plantedCurrent({ model: 'tcn_model' }, servedPick3), 'no record, an unknown row, no settings: never current');

    // the version of a row's code (25 Dec 2026): a control of the network before the change is not the served row's
    const ofLstm = (settings) => control({ model: 'lstm_model', settings: { windowSize: 10, ...settings } });
    for (const [model, row, key, window] of [['gnn_model', 'GNN', 'gnn_windowSize', 12], ['transformer_model', 'Transformer', 'transformer_windowSize', 30], ['tcn_model', 'TCN', 'tcn_windowSize', 4]]) {
      const code = hyperopts.PLANTED_CODE[model];
      const of = (settings) => control({ model, settings: { [key]: window, ...settings } });
      ok(code && hyperopts.plantedCurrent(of({ codeVersion: code }), {}) && !hyperopts.plantedCurrent(of({}), {}) && !hyperopts.plantedCurrent(of({ codeVersion: '2026-01-01' }), {})
        && hyperopts.plantedCurrent(ofLstm({}), {}) && !hyperopts.plantedCurrent(ofLstm({ codeVersion: code }), {}), 'a control of another version of the code, or of none, is stale; so is a version on a row that has none');
      const v = (r, current) => hyperopts.plantedView(r, current).outdated;
      const on = hyperopts.plantedView(of({ codeVersion: code }), true, 'keno');
      ok(on.current === false && on.outdated === 'network' && on.label === hyperopts.PLANTED_STALE && hyperopts.plantedView(of({ codeVersion: code }), true, 'pick3').current === true
        && hyperopts.plantedView(ofLstm({}), true, 'keno').current === true, `the ${row}'s control on Pick3's draws does not speak for a set game, where it is another network; the LSTM's does`);
      // on the game's own shape it does (2026-12-28)
      const own = hyperopts.plantedView({ ...of({ codeVersion: code }), shape: 'keno', words: 'sees it' }, true, 'keno');
      ok(own.current === true && own.outdated === null && own.words === 'sees it' && own.shape === 'keno', `the ${row}'s control on Keno's own shape speaks for Keno`);
      ok(v(of({}), false) === 'code' && v(of({ codeVersion: code, [key]: 6 }), false) === 'settings' && v(of({ codeVersion: code }), true) === null, 'the view says which of the two changed');
    }
    // the reader's words (25 Dec 2026): Python's reader_words on the record; a record from before them reads the same from its cells
    {
      const cases = [control(), seen(), seen({ weakest: 0.1, cells: seen().cells.map((c) => ({ ...c, passed: true })) }), seen({ null: false }),
        seen({ weakest: 0.05, cells: [{ plant: 'lag1', rho: 0.05, learns: 3, seeds: 3, passed: true }, { plant: 'lag1', rho: 0.025, learns: 0, seeds: 3, passed: false }] }), seen({ shape: 'custom' }), seen({ shape: 'joker6' })];
      const py = JSON.parse(execFileSync('python3', ['-c', 'import json, sys; from src import PlantedControl as p; print(json.dumps([p.reader_words(r) for r in json.load(sys.stdin)]))'],
        { cwd: path.join(__dirname, '..'), encoding: 'utf-8', input: JSON.stringify(cases), stdio: ['pipe', 'pipe', 'ignore'] }));
      ok(JSON.stringify(cases.map(hyperopts.plantedWords)) === JSON.stringify(py) && py[1] === 'sees a digit that follows the previous one 28% of the time instead of 10%, not 19%'
        && py[0] === 'does not see a digit that follows the previous one, even 55% of the time instead of 10%' && py[5] === null, `the words from the cells are Python's: ${JSON.stringify(py)}`);
      const full = hyperopts.plantedView(seen({ words: 'sees it', lag5: false, lag5Words: 'does not see it', cells: [...seen().cells, { plant: 'lag5', rho: 0.5, learns: 0, seeds: 3, passed: false }] }), true);
      ok(full.words === 'sees it' && full.far.seen === false && full.far.words === 'does not see it' && full.cells.length === 3 && full.passed && !full.blind && hyperopts.plantedView(seen(), true).far === null
        && hyperopts.plantedView({ status: 'error', model: 'gnn_model' }, false).words === null, 'the plant five draws back stands on its own: not among the strengths, and it makes no row blind');
      // the plant in the special numbers alone (2026-12-29): on its own too; a record of before it reads as it did
      const stars = (extra) => seen({ shape: 'euromillions', words: 'sees it', special: false, specialWords: 'does not see a star', specialShape: 'euromillions', cells: [...seen().cells, { plant: 'special', rho: 0.5, learns: 0, seeds: 3, passed: false }], ...extra });
      const sv = hyperopts.plantedView(stars(), true, 'euromillions');
      ok(JSON.stringify(sv.special) === JSON.stringify({ seen: false, words: 'does not see a star' }) && sv.cells.length === 3 && sv.passed && !sv.blind && sv.current && sv.words === 'sees it'
        && hyperopts.plantedView(stars({ special: true, specialWords: 'sees a star' }), true, 'euromillions').special.seen === true, `the stars' plant decides nothing: ${JSON.stringify(sv.special)}`);
      ok([seen({ shape: 'euromillions' }), stars({ special: null, specialWords: null }), stars({ specialWords: undefined })].every((r) => { const x = hyperopts.plantedView(r, true, 'euromillions'); return x.special === null && x.current && x.passed; })
        && hyperopts.plantedView({ status: 'error', model: 'gnn_model' }, false).special === null && hyperopts.plantedView(stars(), true, 'eurodreams').special === null,
      'not run, not decided, of before, or on another game\'s special numbers: nothing extra, and the control stays current');
      const { special, ...before } = hyperopts.plantedView(seen(), true, 'pick3');
      ok(special === null && JSON.stringify(before) === JSON.stringify((({ special: _, ...rest }) => rest)(hyperopts.plantedView(seen({ special: null }), true, 'pick3'))) && before.current, 'a record without the fields reads as before');
    }

    // the Models page's line: the gate record's control while it is current, 'blind at these settings'
    pfile({ ...servedPick3, tuningGate: { 'UnifiedLstmTcn Model': { decision: 'replaced', planted_control: control() }, 'GNN Model': { decision: 'kept' } } });
    let rows = hyperopts.plantedRows(proot, 'pick3');
    ok(Object.keys(rows).join() === 'UnifiedLstmTcn Model' && rows['UnifiedLstmTcn Model'].current && rows['UnifiedLstmTcn Model'].blind && rows['UnifiedLstmTcn Model'].label === 'blind at these settings'
      && rows['UnifiedLstmTcn Model'].cells[0].learns === 0 && rows['UnifiedLstmTcn Model'].seeds === 3 && rows['UnifiedLstmTcn Model'].fair === null,
    `a row whose control failed the strongest plant reads blind: ${JSON.stringify(rows)}`);
    // a manual override changes what is served: the control no longer speaks for the row
    fs.writeFileSync(path.join(proot, 'config', 'paramOverrides.json'), JSON.stringify({ version: 1, games: { pick3: { overrides: { unifiedLstmTcn_windowSize: { value: 10, rows: ['UnifiedLstmTcn Model'] } } } } }));
    rows = hyperopts.plantedRows(proot, 'pick3');
    ok(!rows['UnifiedLstmTcn Model'].current && rows['UnifiedLstmTcn Model'].label === 'not checked at the served settings' && rows['UnifiedLstmTcn Model'].verdict === 'blind at these settings',
      'after a manual override: not checked at the served settings (the old verdict is not the row\'s label)');
    // ... until a control of the served settings is run by hand (python3 -m src.PlantedControl --game pick3 --model ... --record)
    fs.writeFileSync(path.join(proot, hyperopts.PLANTED_FILE), JSON.stringify({ version: 1, controls: {
      'pick3/unified_lstm_tcn_model': seen({ at: '2026-12-23T12:00:00+00:00', of: 'served', settings: { ...control().settings, unifiedLstmTcn_windowSize: 10 } }),
      'pick3/gnn_model': control({ model: 'gnn_model', status: 'error', passed: null, blind: null }), 'lotto/autoencoder_model': seen({ model: 'autoencoder_model', shape: 'lotto', settings: { autoencoder_windowSize: 4, ...(hyperopts.PLANTED_CODE.autoencoder_model ? { codeVersion: hyperopts.PLANTED_CODE.autoencoder_model } : {}) } }) } }));
    rows = hyperopts.plantedRows(proot, 'pick3');
    ok(rows['UnifiedLstmTcn Model'].current && rows['UnifiedLstmTcn Model'].passed && !rows['UnifiedLstmTcn Model'].blind && rows['UnifiedLstmTcn Model'].weakest === 0.2
      && rows['UnifiedLstmTcn Model'].label === 'sees a planted signal down to rho 0.2' && rows['UnifiedLstmTcn Model'].of === 'served' && !('GNN Model' in rows),
    `the hand-run control of the served settings is the row's; a control without a verdict is none: ${JSON.stringify(rows['UnifiedLstmTcn Model'])}`);
    fs.writeFileSync(path.join(proot, 'bestParams_lotto.json'), JSON.stringify({ yearsOfHistory: 10 }));
    const all = hyperopts.plantedAll(proot);
    ok(Object.keys(all).sort().join() === 'lotto,pick3' && all.lotto['Autoencoder Model'].current && all.lotto['Autoencoder Model'].label === 'sees a planted signal down to rho 0.2',
      `every game with a control (the Autoencoder's at its code default window): ${JSON.stringify(Object.keys(all))}`);
    fs.rmSync(path.join(proot, 'config', 'paramOverrides.json'));

    // the boosting rows' control (2026-12-28): Python makes and stores the record, the page's view reads it as current while its
    // settings are served - a key the file does not hold at the code default - and stale after a change
    {
      const table = JSON.parse(execFileSync('python3', ['-c', `import json, sys
from src import BoostingBase as b, PlantedControl as p
root = sys.argv[1]
served = {"catBoostEstimators": 50, "catBoostMaxdepth": 2}
made = b.boosting_row_control("keno", "CatBoost Model", served=served, log=lambda *_: None,
                              runner=lambda plant, rho, seed: ([6, 5] * 60 if plant == "null" else [12, 11] * 60, None if plant == "null" else [12, 13] * 60, 9))
p.save_record(root, "keno", made)
json.dump(served, open(root + "/bestParams_keno.json", "w"))
defaults = {suffix: value for suffix, _, value in b.BOOSTING_PARAM_SUFFIXES if suffix in b.CONTROL_SUFFIXES}
print("TABLE" + json.dumps({"rows": {v[2]: [k, v[2]] for k, v in b.CONTROL_ROWS.items()}, "defaults": defaults, "code": b.CONTROL_CODE, "status": made["status"], "tilt": made["tilt"]}))`, proot],
      { cwd: path.join(__dirname, '..'), encoding: 'utf-8', stdio: ['ignore', 'pipe', 'ignore'] }).split('TABLE')[1]);
      ok(JSON.stringify(table.rows) === JSON.stringify(hyperopts.BOOST_ROWS) && JSON.stringify(table.code) === JSON.stringify(hyperopts.BOOST_CODE)
        && Object.keys(table.defaults).every((k) => table.defaults[k] === hyperopts.BOOST_DEFAULTS[k]) && Object.keys(table.defaults).length === Object.keys(hyperopts.BOOST_DEFAULTS).length,
      `the boosting rows, their versions and their defaults are src/BoostingBase's: ${JSON.stringify(table)}`);
      const cat = hyperopts.plantedAll(proot).keno['CatBoost Model'];
      ok(table.status === 'passed' && cat.current && cat.passed && cat.shape === 'keno' && /^sees a number that follows one of the previous draw/.test(cat.words) && cat.cells.some((x) => x.plant === 'tilt' && x.passed),
        `a recorded boosting control reaches the Models page: ${JSON.stringify(cat)}`);
      const changed = (values) => { fs.writeFileSync(path.join(proot, 'bestParams_keno.json'), JSON.stringify(values)); return hyperopts.plantedRows(proot, 'keno')['CatBoost Model']; };
      ok(changed({ catBoostEstimators: 50, catBoostMaxdepth: 2, catBoostLearningRate: 0.1, catBoostTopK: 9 }).current === true
        && changed({ catBoostEstimators: 20, catBoostMaxdepth: 2 }).outdated === 'settings', 'a default written out changes nothing, another number of trees does');
      fs.rmSync(path.join(proot, 'bestParams_keno.json'));
    }

    // a study's view carries the control of what the run would write, and Apply keeps it only when it ran at what is written
    pfile({ ...servedPick3 });
    const s1 = hyperopts.start(proot, { game: 'pick3', model: 'unified_lstm_tcn_model', aim: 'skill' }, 'tester', W, new Date('2026-12-23T12:00:00Z'));
    const key = 'pick3-unified_lstm_tcn_model-skill';
    const done = (over) => fs.writeFileSync(path.join(proot, 'config', 'hyperopts', `${s1.id}.result.json`), JSON.stringify({ studies: { [key]: { status: 'done', ...over } } }));
    const kept = control({ of: 'challenger', settings: { unifiedLstmTcn_windowSize: 20, unifiedLstmTcn_learningRate: 0.0003, unifiedLstmTcn_dropout: 0.5, unifiedLstmTcn_batchSize: 32, ...ultCode } });
    // the gate kept what is served: the record carries the served settings' control (here: the blind one of window 60), this run's best trial's is beside it
    done({ decision: 'kept', reason: 'inside the margin', params: null, challengerParams: { unifiedLstmTcn_windowSize: 20, unifiedLstmTcn_dropout: 0.5 }, planted: kept,
      record: { decision: 'kept', reason: 'inside the margin', planted_control: control(), planted_challenger: kept } });
    fs.writeFileSync(path.join(proot, 'config', 'hyperopts', `${s1.id}.json`), JSON.stringify({ ...hyperopts.readRecord(proot, s1.id), status: 'done' }));
    let pv = hyperopts.viewOf(proot, hyperopts.readRecord(proot, s1.id), state, { full: true });
    ok(pv.study.planted.blind && pv.study.planted.current && pv.study.planted.verdict === 'blind at these settings' && pv.study.planted.of === 'challenger'
      && hyperopts.list(proot, state).hyperopts[0].study.planted.status === 'blind', `the study's view carries its control (the list too): ${JSON.stringify(pv.study.planted)}`);
    let pa = hyperopts.apply(proot, s1.id, { what: 'challenger' }, 'tester', new Date('2026-12-23T13:00:00Z'), { lockHolder: () => null });
    ok(pa.ok && /Planted control: blind at these settings - a 'counts-only' reading of this row says nothing about the draws\.$/.test(pa.message), `Apply says what the control read: ${pa.message}`);
    ok(pread().tuningGate['UnifiedLstmTcn Model'].planted_control.status === 'blind' && pread().tuningGate['UnifiedLstmTcn Model'].planted_control.settings.unifiedLstmTcn_windowSize === 20
      && !('planted_challenger' in pread().tuningGate['UnifiedLstmTcn Model']) && pread().unifiedLstmTcn_windowSize === 20
      && hyperopts.plantedRows(proot, 'pick3')['UnifiedLstmTcn Model'].label === 'blind at these settings' && hyperopts.plantedRows(proot, 'pick3')['UnifiedLstmTcn Model'].settings.unifiedLstmTcn_windowSize === 20,
    'the applied record carries the applied trial\'s own control (not the one of what was served before); the Models line reads it');
    // the gate served the defaults back and the best trial is applied against it: the run's control was of the defaults
    pfile({ ...servedPick3 });
    const s2 = hyperopts.start(proot, { game: 'pick3', model: 'unified_lstm_tcn_model', aim: 'skill' }, 'tester', W, new Date('2026-12-23T12:00:01Z'));
    const ofGate = seen({ of: 'gate', settings: { unifiedLstmTcn_windowSize: 12, unifiedLstmTcn_learningRate: 0.0003, unifiedLstmTcn_dropout: 0.3, unifiedLstmTcn_batchSize: 32, ...ultCode } });
    fs.writeFileSync(path.join(proot, 'config', 'hyperopts', `${s2.id}.result.json`), JSON.stringify({ studies: { [key]: { status: 'done', decision: 'reverted', reason: 'the defaults score above what is served',
      params: { unifiedLstmTcn_windowSize: 12 }, challengerParams: { unifiedLstmTcn_windowSize: 4, unifiedLstmTcn_dropout: 0.1 }, planted: ofGate, record: { decision: 'reverted', planted_control: ofGate } } } }));
    fs.writeFileSync(path.join(proot, 'config', 'hyperopts', `${s2.id}.json`), JSON.stringify({ ...hyperopts.readRecord(proot, s2.id), status: 'done' }));
    pa = hyperopts.apply(proot, s2.id, { what: 'challenger' }, 'tester', new Date('2026-12-23T13:00:00Z'), { lockHolder: () => null });
    const notRun = pread().tuningGate['UnifiedLstmTcn Model'].planted_control;
    ok(pa.ok && /Planted control: not run at these settings \(python3 -m src\.PlantedControl --game pick3 --model unified_lstm_tcn_model --record\)\.$/.test(pa.message)
      && notRun.status === 'not run' && notRun.blind === null && /other settings than the ones applied/.test(notRun.note)
      && hyperopts.plantedRows(proot, 'pick3')['UnifiedLstmTcn Model'].current === false && hyperopts.plantedRows(proot, 'pick3')['UnifiedLstmTcn Model'].label === 'not checked at the served settings',
    `a control of other settings is not the applied row's: ${pa.message}`);
    // ... while the gate's own write keeps its control
    pfile({ ...servedPick3 });
    const s3 = hyperopts.start(proot, { game: 'pick3', model: 'unified_lstm_tcn_model', aim: 'skill' }, 'tester', W, new Date('2026-12-23T12:00:02Z'));
    fs.writeFileSync(path.join(proot, 'config', 'hyperopts', `${s3.id}.result.json`), JSON.stringify({ studies: { [key]: { status: 'done', decision: 'reverted', reason: 'r',
      params: { unifiedLstmTcn_windowSize: 12 }, challengerParams: { unifiedLstmTcn_windowSize: 4 }, planted: ofGate, record: { decision: 'reverted', planted_control: ofGate } } } }));
    fs.writeFileSync(path.join(proot, 'config', 'hyperopts', `${s3.id}.json`), JSON.stringify({ ...hyperopts.readRecord(proot, s3.id), status: 'done' }));
    pa = hyperopts.apply(proot, s3.id, { what: 'gate' }, 'tester', new Date('2026-12-23T13:00:00Z'), { lockHolder: () => null });
    ok(pa.ok && /Planted control: sees a planted signal down to rho 0\.2\.$/.test(pa.message) && pread().tuningGate['UnifiedLstmTcn Model'].planted_control.weakest === 0.2
      && hyperopts.plantedRows(proot, 'pick3')['UnifiedLstmTcn Model'].current, `the gate's write keeps its control: ${pa.message}`);
    // on a set game the TCN is another network than the control's (26 Dec 2026): Apply gives no verdict there, as the pages
    const s4 = hyperopts.start(proot, { game: 'lotto', model: 'tcn_model', aim: 'skill' }, 'tester', W, new Date('2026-12-26T12:00:00Z'));
    const ofPick3 = seen({ of: 'challenger', game: 'lotto', model: 'tcn_model', row: 'TCN Base Model', settings: { tcn_windowSize: 6, codeVersion: hyperopts.PLANTED_CODE.tcn_model } });
    fs.writeFileSync(path.join(proot, 'config', 'hyperopts', `${s4.id}.result.json`), JSON.stringify({ studies: { 'lotto-tcn_model-skill': { status: 'done', decision: 'kept', reason: 'r',
      params: null, challengerParams: { tcn_windowSize: 6 }, planted: ofPick3, record: { decision: 'kept', planted_challenger: ofPick3 } } } }));
    fs.writeFileSync(path.join(proot, 'config', 'hyperopts', `${s4.id}.json`), JSON.stringify({ ...hyperopts.readRecord(proot, s4.id), status: 'done' }));
    pa = hyperopts.apply(proot, s4.id, { what: 'challenger' }, 'tester', new Date('2026-12-26T13:00:00Z'), { lockHolder: () => null });
    ok(pa.ok && /what this row can see on this game is not known/.test(pa.message) && !/sees a planted signal/.test(pa.message)
      && hyperopts.plantedRows(proot, 'lotto')['TCN Base Model'].outdated === 'network', `no verdict of another network: ${pa.message}`);
    // a study from before the control (or another tuner's) has none: the view says nothing, Apply's message neither
    ok(!('planted' in hyperopts.viewOf(root, hyperopts.readRecord(root, r.id), state, { full: true }).study), 'a study without a control: no planted field');
    // the route's two answers, and the page's words
    const got = {};
    hyperopts.install({ get: (route, guard, handler) => { got[route] = handler; }, post: () => {} },
      { root: proot, workers: null, guard: null, jsonBody: null, csrf: null, safe: (f) => f, json: (res, body) => { res.body = body; }, reply: () => {}, audit: null });
    const res1 = {}; const res2 = {};
    got['/api/admin/hyperopts']({ query: { view: 'planted' } }, res1);
    got['/api/admin/hyperopts']({ query: {} }, res2);
    ok(Object.keys(res1.body).join() === 'planted' && res1.body.planted.pick3['UnifiedLstmTcn Model'].weakest === 0.2 && Array.isArray(res2.body.hyperopts) && res2.body.daysByAim.variety === 5,
      'GET /api/admin/hyperopts?view=planted answers the controls only; without it the list as before');
    const tag = fs.readFileSync(path.join(__dirname, '..', 'web', 'src', 'pages', 'admin', 'ModelsDrawer.tsx'), 'utf-8');
    const hp = fs.readFileSync(path.join(__dirname, '..', 'web', 'src', 'pages', 'admin', 'HyperoptsPage.tsx'), 'utf-8');
    ok(/l\.verdict === 'counts-only' && planted && planted\.current && planted\.blind/.test(tag) && /blind at these settings/.test(tag) && /\{s\.planted \? <PlantedLine c=\{s\.planted\} \/> : null\}/.test(hp),
      'the Models tag reads "blind at these settings" in place of "no better than the frequencies" only for a current, blind control; the Hyperopts drawer shows the study\'s control');
    // 25 Dec 2026: what the row can see stands under its name, a row without a current control says so - only once the
    // controls were read - and no page reads the label as evidence of randomness
    const sees = fs.readFileSync(path.join(__dirname, '..', 'web', 'src', 'pages', 'admin', 'planted.tsx'), 'utf-8');
    ok(/<SeesLines l=\{r\.learning\} game=\{d\.game\} row=\{r\.row\} \/>/.test(tag) && /What it can see: not checked yet at the served settings/.test(sees) && /known && game && row && !row\.includes\(' · '\) && !c\?\.current/.test(sees)
      && /known: false, data: \{\}/.test(sees) && /not that the draws hold none/.test(tag), 'the Models drawer: what the row can see, or not checked yet at the served settings');
    // 2026-12-29: the special numbers' plant on the same line, nothing when it was not run; their reading has a tag of its own words
    ok(/\$\{c\.special \? `; a rule in the \$\{specialsOf\(game\)\.name\} alone: \$\{c\.special\.seen \? 'seen' : 'not seen'\}` : ''\}/.test(sees) && /if \(!reactsSpecial\(l\)\) return REACTS;/.test(sees)
      && /if \(!r\) return '';\n  const \{ name, plural \}/.test(sees) && /<Chip kind="hi">\{reactsText\(l, game\)\}<\/Chip>/.test(tag), 'the special numbers: named apart, and nothing extra without them');
    // the plant in them runs on the game's own size: 'the draws had the Pick3 shape' stands before it, never over it; a blind row's title keeps it
    ok((sees.match(/\$\{own\}\$\{special\}/g) || []).length === 2 && /says nothing about them\.\$\{own\}\$\{special\}`/.test(sees), 'the special plant in the title of a row checked on Pick3-shaped draws, and of a blind one');
  }

  // --- the other five tuners (12 Nov 2026): the CPU lane, the DL360's fallback, the variety line ---
  ok(hyperopts.settings(root).varietyLine === 95, 'no setting: the 95% line');
  ok(!hyperopts.saveSettings(root, { varietyLine: 40 }, 'tester').ok && !hyperopts.saveSettings(root, { varietyLine: 'x' }, 'tester').ok, 'a line under 50% or not a number: refused');
  ok(hyperopts.saveSettings(root, { varietyLine: 80 }, 'tester').ok && hyperopts.settings(root).varietyLine === 80
    && JSON.parse(fs.readFileSync(path.join(root, 'config', 'tuning.json'), 'utf-8')).varietyLine === 0.8, 'the setting is stored as a share for the tuners (config/tuning.json)');
  const sp = hyperopts.parse({ tuner: 'statistics', game: 'lotto', model: 'Markov' }, root);
  ok(sp.ok && sp.params.trials === 8 && sp.params.days === 300 && sp.params.defaulted.join() === 'trials,days' && sp.params.trialTimeout === 1200 && sp.params.varietyLine === 80 && !('trainSeconds' in sp.params),
    `the statistical tuner's defaults, the line from the setting: ${JSON.stringify(sp)}`);
  ok(JSON.stringify(hyperopts.argsOf(sp.params)) === JSON.stringify(['-g', 'lotto', '-s', 'Markov', '--trial-timeout', '1200', '--gate-se-margin', '1', '--variety-line', '0.8']),
    `its arguments - no -t and no -d: the tuner's own tables apply: ${hyperopts.argsOf(sp.params).join(' ')}`);
  ok(hyperopts.argsOf({ ...sp.params, gate: false }).includes('--no-gate'), 'gate off: --no-gate');
  ok(!hyperopts.parse({ tuner: 'statistics', game: 'pick3', model: 'PoissonMarkov' }).ok, 'a strategy that does not apply to a positional game: refused');
  ok(!hyperopts.parse({ tuner: 'statistics', game: 'lotto', model: 'Garch' }).ok && hyperopts.parse({ tuner: 'statistics', game: 'crypto', model: 'Garch' }).ok, 'GARCH on the markets only');
  ok(!hyperopts.parse({ tuner: 'boost', game: 'lotto', model: 'Markov' }).ok, 'a statistical row is not a boosting one');
  ok(!hyperopts.parse({ tuner: 'nope', game: 'lotto' }).ok, 'an unknown tuner: refused');
  ok(!hyperopts.parse({ tuner: 'quantum', game: 'lotto', varietyLine: 101 }).ok, 'a line over 100%: refused');
  const qp = hyperopts.parse({ tuner: 'quantum', game: 'lotto' });
  ok(qp.ok && qp.params.model === '' && qp.params.days === 300 && qp.params.gateSeMargin === 2.5, 'quantum: every row of the game, its own defaults');
  ok(hyperopts.argsOf(qp.params).every((x) => /^[A-Za-z0-9,._-]+$/.test(x)) && hyperopts.argsOf(sp.params).every((x) => /^[A-Za-z0-9,._-]+$/.test(x)), 'every argument passes remote-hyperopt.sh\'s check');
  ok(hyperopts.budgetOf(sp.params) === 10 * 1200 + 3600 + 1800, 'a CPU budget: the trials and references at their limit, an hour, half an hour to switch the DL360 on');

  let cpuCfg = { host: 'root@dl360.test' };
  const cpuQueued = [];
  const cpuState = { current: null, queued: [], configured: true, host: 'dl360.test' };
  const cpuLane = {
    config: () => cpuCfg,
    queue: (id, by, days, deps) => { cpuQueued.push({ id, deps }); cpuState.queued.push(id); return { ok: true, status: 200, message: 'Hyperopt queued for the CPU worker' }; },
    cancel: (id) => { cpuState.queued = cpuState.queued.filter((x) => x !== id); return { ok: true, status: 200, message: 'Removed' }; },
    stopRun: () => ({ ok: true, status: 200, message: 'stopping' }),
    backtestState: () => cpuState,
  };
  const W2 = { lane: (k) => (k === 'gpu' ? lane : k === 'cpu' ? cpuLane : null) };
  writeServed({ ...served0, markovAlpha: 1, modelScores: { 'Markov Model': 0.5, 'XGBoost Model': 0.7 } });
  const s1 = hyperopts.start(root, { tuner: 'statistics', game: 'lotto', model: 'Markov', trials: 3, history: 'continue' }, 'tester', W2, new Date('2026-11-12T10:00:00Z'));
  ok(s1.ok && s1.id === 'lotto-statistics-markov-20261112100000' && cpuQueued[0].deps.hyperopt.args[0] === 'HyperoptStatistics.py' && !cpuQueued[0].deps.hyperopt.local,
    `queued on the CPU lane with the tuner's script first: ${JSON.stringify(cpuQueued[0])}`);
  const srec = hyperopts.readRecord(root, s1.id);
  ok(srec.tuner === 'statistics' && srec.row === 'Markov Model' && srec.worker === 'cpu', 'the record names the tuner, the row and the lane');
  cpuCfg = null;
  const s2 = hyperopts.start(root, { tuner: 'ensemble', game: 'keno' }, 'tester', W2, new Date('2026-11-12T10:00:01Z'));
  ok(s2.ok && cpuQueued[1].deps.hyperopt.local === true && /on this server/.test(s2.message), `no DL360 set up: it runs on this server: ${s2.message}`);
  cpuCfg = { host: 'root@dl360.test' };
  let lst = hyperopts.list(root, { gpu: state, cpu: cpuState });
  ok(lst.tuners.statistics.rows.Markov === 'Markov Model' && lst.variety.varietyLine === 80 && lst.cpu.configured && lst.hyperopts.find((h) => h.id === s1.id).place === 1,
    'the list: the tuners, the line, the CPU lane, the place in its queue');
  cpuState.current = { id: s1.id, runId: 'cpu-hyperopt-1', type: 'hyperopt', local: true };
  cpuState.queued = cpuState.queued.filter((x) => x !== s1.id);
  lst = hyperopts.list(root, { gpu: state, cpu: cpuState });
  ok(lst.hyperopts.find((h) => h.id === s1.id).status === 'running' && lst.hyperopts.find((h) => h.id === s1.id).where === 'this server', 'running on this server (the fallback): the view says where');
  ok(/stopping/.test(hyperopts.cancel(root, s1.id, 'tester', W2).message), 'stopped through the CPU lane');
  cpuState.current = null;

  // a finished statistical study: the gate replaced; Apply writes its params, the derived keys, the vote weight and the record
  fs.writeFileSync(path.join(root, 'config', 'hyperopts', `${s1.id}.result.json`), JSON.stringify({ studies: { lotto_Markov: {
    tuner: 'statistics', game: 'lotto', row: 'Markov Model', status: 'done', decision: 'replaced', reason: 'beats both by 1 SE',
    params: { markovAlpha: 3, markovSortedPrediction: true }, remove: ['gnn_dropout'], modelScores: { 'Markov Model': 0.9 },
    rows: { 'Markov Model': { decision: 'replaced', reason: 'beats both by 1 SE', variety: { rule: 'x', blind_trials: [2] } } },
    challengerParams: null, progress: { done: 3, states: { COMPLETE: 3 }, best: null } } } }));
  v = hyperopts.viewOf(root, hyperopts.readRecord(root, s1.id), cpuState, { full: true });
  const sa = v.apply.lotto_Markov;
  ok(v.studies.length === 1 && sa.gate.changes.length === 4 && sa.gate.changes.some((c) => c.key === 'gnn_dropout' && c.removed) && sa.gate.changes.some((c) => c.key === 'modelScores.Markov Model' && c.value === 0.9)
    && sa.challenger === null, `the view: values, a removed key, the vote weight: ${JSON.stringify(sa)}`);
  a = hyperopts.apply(root, s1.id, { what: 'gate', study: 'lotto_Markov' }, 'tester', t0, { lockHolder: () => null });
  const sv = readServed();
  ok(a.ok && sv.markovAlpha === 3 && sv.markovSortedPrediction === true && !('gnn_dropout' in sv) && sv.modelScores['Markov Model'] === 0.9 && sv.modelScores['XGBoost Model'] === 0.7
    && sv.tuningGate['Markov Model'].decision === 'replaced' && sv.tuningGate['Markov Model'].applied.hyperopt === s1.id && sv.tuningGate['Markov Model'].reason === 'beats both by 1 SE',
    `applied: only this row's values, weight and record change: ${a.message}`);
  ok(hyperopts.apply(root, s1.id, { what: 'gate', study: 'lotto_Markov' }, 'tester', t0, { lockHolder: () => null }).status === 409, 'applied once');

  // a quantum run: several studies, each applied on its own
  const s3 = hyperopts.start(root, { tuner: 'quantum', game: 'lotto', history: 'continue' }, 'tester', W2, new Date('2026-11-12T10:00:02Z'));
  fs.writeFileSync(path.join(root, 'config', 'hyperopts', `${s3.id}.result.json`), JSON.stringify({ studies: {
    lotto_quantum_kernel: { status: 'done', row: 'QuantumMetaLearner Model', decision: 'kept', reason: 'inside 2.5 SE', params: {}, rows: { 'QuantumMetaLearner Model': { decision: 'kept' } } },
    lotto_quantum_vqc: { status: 'done', row: 'QuantumVQC Model', decision: 'replaced', reason: 'beats both', params: { quantumVqcLayers: 3 }, rows: { 'QuantumVQC Model': { decision: 'replaced' } } },
    lotto_classical_svm: { status: 'running', row: 'ClassicalSVM Model', progress: { done: 1 } } } }));
  v = hyperopts.viewOf(root, hyperopts.readRecord(root, s3.id), cpuState, { full: true });
  ok(v.studies.length === 3 && v.study.key === 'lotto_classical_svm' && v.apply.lotto_quantum_kernel.gate === null && v.apply.lotto_quantum_vqc.gate.changes[0].key === 'quantumVqcLayers' && !v.apply.lotto_classical_svm,
    'three studies: the running one on the table line, the kept one has nothing to write, the replaced one its value');
  ok(!hyperopts.apply(root, s3.id, { what: 'gate', study: 'lotto_quantum_kernel' }, 'tester', t0, { lockHolder: () => null }).ok, 'kept: nothing to write');
  a = hyperopts.apply(root, s3.id, { what: 'gate', study: 'lotto_quantum_vqc' }, 'tester', t0, { lockHolder: () => null });
  ok(a.ok && readServed().quantumVqcLayers === 3 && readServed().tuningGate['QuantumVQC Model'].decision === 'replaced', `one study applied: ${a.message}`);
  v = hyperopts.viewOf(root, hyperopts.readRecord(root, s3.id), cpuState, { full: true });
  ok(!v.apply.lotto_quantum_vqc && v.appliedStudies.lotto_quantum_vqc.by === 'tester' && 'lotto_quantum_kernel' in v.apply, 'that study is marked applied, the others stay open');

  // the lock check, for real: this process holds it
  fs.writeFileSync(path.join(root, 'process.lock'), String(process.pid));
  ok(hyperopts.lockHolder(root) === process.pid, 'a live PID in process.lock is a holder');
  fs.writeFileSync(path.join(root, 'process.lock'), '999999999');
  ok(hyperopts.lockHolder(root) === null, 'a dead one is not');
  fs.unlinkSync(path.join(root, 'process.lock'));

  // the log, with progress bars folded to their last state
  fs.mkdirSync(path.join(root, 'log', 'hyperopts'), { recursive: true });
  fs.writeFileSync(path.join(root, 'log', 'hyperopts', `${r.id}.log`), 'start\n[#--] 1/3\r[##-] 2/3\r[###] 3/3\ndone\n');
  ok(hyperopts.logTail(root, r.id).text === 'start\n[###] 3/3\ndone\n', 'the log tail');
  fs.writeFileSync(path.join(root, 'log', 'hyperopts', `${r.id}.log`),
    'Epoch 1/9\n\r\x1b[1m  1/717\x1b[0m \x1b[37m━━\x1b[0m loss: 2.30\x08\x08\x08\r\x1b[1m717/717\x1b[0m \x1b[32m━━\x1b[0m loss: 2.29\x08\x08\nEpoch 2/9\n');
  ok(hyperopts.logTail(root, r.id).text === 'Epoch 1/9\n717/717 ━━ loss: 2.29\nEpoch 2/9\n', 'Keras bars: no colour codes, no backspaces');
  ok(hyperopts.logTail(root, '../etc') === null, 'no path out of the folder');

  // --- the lane for real: a hyperopt entry launches remote-hyperopt.sh's stand-in with its budget and arguments ---
  const cfgDir = path.join(tmp, 'config');
  const logDir = path.join(tmp, 'log');
  fs.mkdirSync(cfgDir, { recursive: true });
  fs.writeFileSync(path.join(cfgDir, 'workers.json'), JSON.stringify({ gpu: { host: 'root@gpu.test' } }));
  const fakeBt = path.join(tmp, 'fake-backtest.sh');
  const fakeHo = path.join(tmp, 'fake-hyperopt.sh');
  fs.writeFileSync(fakeBt, `#!/usr/bin/env bash\necho "backtest $*" >> ${tmp}/calls\n`);
  fs.writeFileSync(fakeHo, `#!/usr/bin/env bash\necho "hyperopt $*" >> ${tmp}/calls\necho "tuner output"\nsleep 0.3\nexit 0\n`);
  workers._internals.useDirs(cfgDir, logDir, fakeBt, path.join(tmp, 'no-power.sh'), fakeHo);
  const G = workers.lane('gpu');
  const res = G.queue('lotto-gnn-model-1', 'tester', 3, { hyperopt: { budget: 1234, args: ['-g', 'lotto', '-m', 'gnn_model', '--fresh'] } });
  ok(res.ok && /^Hyperopt started on the GPU worker/.test(res.message), `the lane says hyperopt: ${res.message}`);
  ok(G.backtestState().current.type === 'hyperopt', 'its state says what runs');
  const end = Date.now() + 8000;
  while (Date.now() < end && G.backtestState().current) { G.poll(); await sleep(100); }
  ok(!G.backtestState().current && G.state.history[0].type === 'hyperopt' && G.state.history[0].exit === 0, 'it ended, recorded as a hyperopt');
  const calls = fs.readFileSync(path.join(tmp, 'calls'), 'utf-8');
  ok(/^hyperopt lotto-gnn-model-1 1234 gpu-hyperopt-\S+ -g lotto -m gnn_model --fresh$/m.test(calls) && !/backtest/.test(calls), `the hyperopt script got id, budget, run id and the tuner's arguments: ${calls}`);
  const hlog = fs.readFileSync(path.join(logDir, 'hyperopts', 'lotto-gnn-model-1.log'), 'utf-8');
  ok(/=== gpu worker: hyperopt lotto-gnn-model-1 started/.test(hlog) && /tuner output/.test(hlog) && /finished status=0/.test(hlog), 'its own log, with markers');
  ok(!fs.existsSync(path.join(logDir, 'backtest-gpu.log')), 'the backtests\' log is left alone');

  // --- the CPU lane: the DL360 does not come up (75) - the hyperopt runs again, on this server ---
  fs.writeFileSync(path.join(cfgDir, 'workers.json'), JSON.stringify({ gpu: { host: 'root@gpu.test' }, cpu: { host: 'root@dl360.test', localDir: '/opt/test-local' } }));
  fs.writeFileSync(fakeHo, `#!/usr/bin/env bash\necho "hyperopt $WORKER_HOST $WORKER_DIR $WORKER_PYTHON \${WORKER_ILO_ENV:-noilo} $*" >> ${tmp}/calls-cpu\nsleep 0.2\n[ "$WORKER_HOST" = local ] && exit 0\nexit 75\n`);
  const C = workers.lane('cpu');
  const cres = C.queue('lotto-statistics-markov-1', 'tester', 90, { hyperopt: { budget: 999, args: ['HyperoptStatistics.py', '-g', 'lotto', '-s', 'Markov'] } });
  ok(cres.ok && C.backtestState().current.type === 'hyperopt' && !C.backtestState().current.local, `started on the DL360 first: ${cres.message}`);
  const cend = Date.now() + 15000;
  while (Date.now() < cend && (C.backtestState().current || C.backtestState().queued.length)) { C.poll(); C.startNext(); await sleep(100); }
  const ccalls = fs.readFileSync(path.join(tmp, 'calls-cpu'), 'utf-8').trim().split('\n');
  ok(ccalls.length === 2 && /^hyperopt root@dl360\.test \/opt\/sequencePredictor-worker \S+ noilo lotto-statistics-markov-1 999 cpu-hyperopt-\S+ HyperoptStatistics\.py -g lotto -s Markov$/.test(ccalls[0])
    && /^hyperopt local \/opt\/test-local python3 noilo lotto-statistics-markov-1 999 cpu-hyperopt-\S+ HyperoptStatistics\.py -g lotto -s Markov$/.test(ccalls[1]), `the DL360 first, then this server in its own folder: ${ccalls.join(' | ')}`);
  ok(C.state.history[1].exit === 75 && /moved to this server/.test(C.state.history[1].note) && C.state.history[0].exit === 0, 'the history says it moved, and that the second run ended well');

  const pySrcAll = ['HyperoptStatistics', 'HyperoptBoost', 'HyperoptQuantum', 'HyperoptRLTicket', 'HyperoptDeepLearning'].map((n) => fs.readFileSync(path.join(__dirname, '..', `${n}.py`), 'utf-8'));
  // --- search ranges (1 Dec 2026): the knob list is the tuners', a changed range is checked and gets its own study ---
  {
    const { execFileSync } = require('child_process');
    const fromPy = execFileSync('python3', ['-m', 'src.SearchRanges'], { cwd: path.join(__dirname, '..'), encoding: 'utf-8', stdio: ['ignore', 'pipe', 'ignore'], maxBuffer: 16 * 1024 * 1024 });
    ok(fromPy === fs.readFileSync(path.join(__dirname, '..', 'hyperoptSpaces.json'), 'utf-8'), 'hyperoptSpaces.json is what the tuners search now (python3 -m src.SearchRanges --write after changing a range)');
    const sp = hyperopts.spaces();
    ok(Object.keys(sp).sort().join() === 'boost,deeplearning,quantum,rlticket,statistics' && !sp.statistics.KenoSubsetTuning, 'five tuners offer their ranges; the ensemble tuner and the keno subset tuning do not');
    ok(Object.entries(sp).every(([t, rows]) => Object.keys(rows).every((r) => r in hyperopts.TUNERS[t].rows)), 'every row with ranges is a row of the form');
    ok(Object.entries(hyperopts.TUNERS).filter(([t]) => sp[t]).every(([t, T]) => Object.keys(T.rows).filter((r) => r !== 'KenoSubsetTuning').every((r) => T.games.filter((g) => !T.rowGames[r] || T.rowGames[r].includes(g)).every((g) => hyperopts.spaceOf(t, r, g).length > 0))), 'and every row the form offers on a game has its knobs there');
    ok(Object.entries(sp.boost).every(([r, games]) => Object.keys(games).every((g) => (hyperopts.TUNERS.boost.rowGames[r] || hyperopts.GAMES).includes(g))), 'on the games the form offers it for');
    const alpha = hyperopts.spaceOf('statistics', 'Markov', 'lotto').find((k) => k.key === 'markovAlpha');
    ok(alpha && alpha.kind === 'float' && alpha.low === 0.1 && alpha.high === 1 && hyperopts.spaceOf('statistics', 'Markov', 'nope').length === 0, 'a knob carries the tuner\'s own minimum and maximum');
    // history: continue - what these checks read is the ranges; the tuner itself starts a lottery row fresh (above)
    const base = { tuner: 'statistics', game: 'lotto', model: 'Markov', history: 'continue' };
    const plain = hyperopts.parse(base);
    ok(plain.ok && !plain.params.ranges && plain.params.fresh === false && !('newStudy' in plain.params) && !hyperopts.argsOf(plain.params).includes('--ranges') && hyperopts.TUNERS.statistics.studyKeys(plain.params)[0] === 'lotto_Markov', 'without ranges: the tuner\'s own study and arguments');
    const same = hyperopts.parse({ ...base, ranges: { markovAlpha: { low: 0.1, high: 1 }, markovOrder: { low: '1', high: '1' } } });
    ok(same.ok && !same.params.ranges, 'a range left at the tuner\'s own is not a change');
    const ch = hyperopts.parse({ ...base, ranges: { markovAlpha: { low: 0.2, high: 0.8 }, markovOrder: { low: 1, high: 2 } } });
    ok(ch.ok && JSON.stringify(ch.params.ranges) === JSON.stringify([{ key: 'markovAlpha', low: 0.2, high: 0.8, defaultLow: 0.1, defaultHigh: 1 }, { key: 'markovOrder', low: 1, high: 2, defaultLow: 1, defaultHigh: 1 }]), `changed ranges with what they replace, a setting the default search holds at one value opened among them; changed ranges with what they replace: ${JSON.stringify(ch.params.ranges)}`);
    for (const [bad, why] of [[{ markovAlpha: { low: 0.9, high: 0.1 } }, /above the maximum/], [{ nope: { low: 1, high: 2 } }, /not a setting/], [{ markovOrder: { low: 1.5, high: 2 } }, /whole number/],
      [{ markovRecencyMode: { low: 1, high: 2 } }, /is a list/], [{ markovRecencyMode: { choices: [] } }, /at least one/], [{ markovRecencyMode: { choices: ['cubic'] } }, /not one of linear, log, constant/], [{ markovBlendMode: { choices: ['log'] } }, /not one of linear$/], [{ markovAlpha: { low: '', high: 1 } }, /numbers/], [{ markovAlpha: { low: 0, high: 1e12 } }, /within/], [[1, 2], /ranges are/]]) {
      const r = hyperopts.parse({ ...base, ranges: bad });
      ok(!r.ok && r.status === 400 && why.test(r.message), `refused: ${r.message}`);
    }
    // a bound of 0 the file leaves out is 0 (the Bayesian rows' minimum, held at 0): left alone it is no change
    const zero = hyperopts.spaceOf('statistics', 'MarkovBayesian', 'lotto').find((k0) => k0.key === 'markovBayesianMinOccurences');
    ok(zero.low === 0 && zero.high === 0 && !hyperopts.parse({ ...base, model: 'MarkovBayesian', ranges: { markovBayesianMinOccurences: { low: 0, high: 0 } } }).params.ranges
      && hyperopts.parse({ ...base, model: 'MarkovBayesian', ranges: { markovBayesianMinOccurences: { low: 0, high: 5 } } }).params.ranges[0].defaultHigh === 0, `a setting held at 0: ${JSON.stringify(zero)}`);
    ok(/log scale/.test(hyperopts.parse({ tuner: 'boost', game: 'lotto', model: 'XGBoost', ranges: { xgBoostLearningRate: { low: 0, high: 1 } } }).message), 'a log-scale knob needs a minimum above 0');
    ok(/does not take search ranges/.test(hyperopts.parse({ tuner: 'ensemble', game: 'lotto', model: '', ranges: { x: { low: 1, high: 2 } } }).message) && hyperopts.parse({ tuner: 'ensemble', game: 'lotto', model: '' }).ok, 'a tuner without a knob list takes no ranges');
    // "new, empty study" gave way to "History: start fresh" (22 Dec 2026): a form from before is told so, on every tuner
    ok([{ ...base, newStudy: true }, { tuner: 'ensemble', game: 'lotto', model: '', newStudy: 'true' }, { game: 'lotto', model: 'gnn_model', newStudy: true }].every((body) => { const r = hyperopts.parse(body); return !r.ok && r.status === 400 && /History: start fresh/.test(r.message); }), 'a new, empty study is no longer started');
    const queuedArgs = [];
    const lane = { config: () => ({ host: 'x' }), queue: (id, by, days, o) => { queuedArgs.push(o.hyperopt.args); return { ok: true, message: 'queued' }; }, backtestState: () => ({ current: null, queued: [] }) };
    const W = { lane: () => lane };
    const t0 = new Date('2026-12-01T10:00:00Z');
    const a = hyperopts.start(root, { ...base, ranges: { markovAlpha: { low: 0.2, high: 0.8 } } }, 'tester', W, t0);
    const b2 = hyperopts.start(root, { ...base, ranges: { markovAlpha: { low: 0.2, high: 0.8 } } }, 'tester', W, new Date('2026-12-01T10:00:01Z'));
    const c2 = hyperopts.start(root, { ...base, ranges: { markovAlpha: { low: 0.3, high: 0.8 } } }, 'tester', W, new Date('2026-12-01T10:00:02Z'));
    const n = hyperopts.start(root, { ...base, studyTag: 'n261201100003' }, 'tester', W, new Date('2026-12-01T10:00:03Z'));
    const d0 = hyperopts.start(root, base, 'tester', W, new Date('2026-12-01T10:00:04Z'));
    const k = hyperopts.start(root, { ...base, studyTag: 'n261201100003', ranges: { markovAlpha: { low: 0.2, high: 0.8 } } }, 'tester', W, new Date('2026-12-01T10:00:05Z'));
    ok(hyperopts.readRecord(root, k.id).studyTag === 'n261201100003' && !hyperopts.parse({ ...base, studyTag: 'r0123456789' }).params.studyTag && !hyperopts.parse({ ...base, studyTag: 'n1; rm' }).params.studyTag, 'run again carries a new study on by its tag; no other tag is taken from the form');
    const [ra, rb, rc, rn, rd] = [a, b2, c2, n, d0].map((r) => hyperopts.readRecord(root, r.id));
    ok(a.ok && /^r[0-9a-f]{10}$/.test(ra.studyTag) && ra.studyTag === rb.studyTag && rc.studyTag !== ra.studyTag, `the same ranges share a study, other ranges get another: ${ra.studyTag} ${rc.studyTag}`);
    ok(rn.studyTag === 'n261201100003' && !rn.ranges && !('newStudy' in rn) && rd.studyTag === undefined, `a run again of a run that started a new study (until 22 Dec 2026) continues it, a plain run has no tag: ${rn.studyTag}`);
    ok(queuedArgs[0].join(' ').endsWith(`--ranges markovAlpha,0.2,0.8 --study-tag ${ra.studyTag} --continue-history`) && queuedArgs[3].join(' ').endsWith('--study-tag n261201100003 --continue-history') && !queuedArgs[4].includes('--study-tag'), `the tuner gets them: ${queuedArgs[0].join(' ')}`);
    ok(queuedArgs.every((args) => args.every((x) => /^[A-Za-z0-9,._-]+$/.test(x))), 'in characters remote-hyperopt.sh lets through');
    ok(/1 search range changed, in the study of these ranges/.test(a.message) && /in the study an earlier run started/.test(n.message) && /ranges markovAlpha 0.2..0.8 study r/.test(a.detail), `the message and the audit line say so: ${a.message}`);
    fs.writeFileSync(path.join(root, 'config', 'hyperopts', `${ra.id}.result.json`), JSON.stringify({ studies: { [`lotto_Markov-${ra.studyTag}`]: { status: 'running' }, lotto_Markov: { status: 'done' } } }));
    // a list knob held to some of its values (6 Dec 2026): the tuner's order, its own study, --choices key,count,values
    const li = hyperopts.parse({ tuner: 'deeplearning', game: 'pick3', model: 'lstm_model', aim: 'variety',
      ranges: { lstm_units: { choices: [32, 16] }, batchSize: { choices: [16, 32, 64] }, dropout: { low: 0.2, high: 0.4 } } });
    // 23 Dec 2026: the LSTM searches lstm_units on three values and - pick3 reaches few epochs in its budget - the batch sizes 16 / 32 / 64
    ok(li.ok && JSON.stringify(li.params.ranges) === JSON.stringify([{ key: 'dropout', low: 0.2, high: 0.4, defaultLow: 0.1, defaultHigh: 0.5 }, { key: 'lstm_units', choices: [16, 32], defaultChoices: [16, 32, 64] }])
      && hyperopts.argsOf({ ...li.params, studyTag: 'rabc' }).join(' ').endsWith('--ranges dropout,0.2,0.4 --choices lstm_units,2,16,32 --study-tag rabc'), `a list held to two values; a list left whole is not a change: ${JSON.stringify(li.params.ranges)}`);
    // the default search of 22 Dec 2026 as the page lists it: log scales, stepped patience and window, fixed settings as one value,
    // the three settings the LSTM rows never read among them (audit finding dl-core-and-fixes-5)
    {
      const knob = (model, game, key) => hyperopts.spaceOf('deeplearning', model, game).find((x) => x.key === key);
      ok(Object.entries({ optimizer_type: 'adam', l2Regularization: '0.0001', bidirectional_lstm_units: '16' }).every(([key, one]) => ['pick3', 'lotto'].every((g) => knob('lstm_model', g, key).choices.join() === one))
        && /not one of adam/.test(hyperopts.parse({ tuner: 'deeplearning', game: 'pick3', model: 'lstm_model', ranges: { optimizer_type: { choices: ['rmsprop'] } } }).message),
      'the LSTM search no longer searches optimizer_type, l2Regularization or bidirectional_lstm_units: each is one value');
      const lr = knob('tcn_model', 'lotto', 'tcn_learningRate');
      const l2 = knob('tcn_model', 'lotto', 'tcn_l2Regularization');
      ok(lr.log === true && lr.low === 0.0001 && lr.high === 0.003 && !lr.step && l2.log === true && l2.low === 0.00001 && l2.high === 0.01 && !l2.step, `learning rate and L2 on log scales: ${JSON.stringify([lr, l2])}`);
      const win = knob('gnn_model', 'lotto', 'gnn_windowSize');
      const twin = knob('transformer_model', 'lotto', 'transformer_windowSize');
      const cwin = knob('tcn_model', 'lotto', 'tcn_windowSize');
      const pat = knob('gnn_model', 'keno', 'gnn_earlyStopPatience');
      const red = knob('gnn_model', 'keno', 'gnn_reduceLearningRatePatience');
      ok(win.low === 4 && win.high === 20 && win.step === 8 && twin.low === 10 && twin.high === 40 && twin.step === 10 && pat.low === 10 && pat.high === 40 && pat.step === 10
        && red.low === 5 && red.high === 20 && red.step === 5 && cwin.low === 2 && cwin.high === 8 && cwin.step === 2,
      `stepped windows (the TCN's its own, shorter range) and patiences: ${JSON.stringify([win, twin, cwin, pat, red])}`);
      ok(['pick3', 'keno', 'jokerplus'].every((g) => knob('gnn_model', g, 'gnn_batchSize').choices.join() === '16,32,64' && knob('lstm_model', g, 'batchSize').choices.join() === '16,32,64')
        && ['lotto', 'euromillions', 'eurodreams', 'vikinglotto'].every((g) => knob('gnn_model', g, 'gnn_batchSize').choices.join() === '4,8,16' && knob('lstm_model', g, 'batchSize').choices.join() === '4'),
      'batch sizes by game: 16 / 32 / 64 where 240 s buys few epochs, as before elsewhere');
      const fixed = knob('gnn_model', 'lotto', 'gnn_reduceLearningRateFactor');
      const layers = knob('gnn_model', 'lotto', 'gnn_numGcnLayers');
      ok(fixed.low === 0.5 && fixed.high === 0.5 && layers.low === 1 && layers.high === 1 && knob('gnn_model', 'lotto', 'gnn_embeddingDim').choices.join() === '16'
        && knob('gnn_model', 'lotto', 'gnn_gcnUnits').choices.join() === '16,32,64', `a fixed setting is still listed, as one value: ${JSON.stringify([fixed, layers])}`);
    }
    const l1 = hyperopts.start(root, { ...base, ranges: { markovRecencyMode: { choices: ['log', 'linear'] } } }, 'tester', W, new Date('2026-12-06T10:00:00Z'));
    const l2 = hyperopts.start(root, { ...base, ranges: { markovRecencyMode: { choices: ['linear'] } } }, 'tester', W, new Date('2026-12-06T10:00:01Z'));
    const [r1, r2] = [l1, l2].map((x) => hyperopts.readRecord(root, x.id));
    ok(l1.ok && l2.ok && /^r[0-9a-f]{10}$/.test(r1.studyTag) && r1.studyTag !== r2.studyTag && /ranges markovRecencyMode linear\/log study r/.test(l1.detail)
      && hyperopts.argsOf(r1).join(' ').endsWith(`--choices markovRecencyMode,2,linear,log --study-tag ${r1.studyTag} --continue-history`), `other kept values, another study: ${l1.detail}`);
    // --- remembered ranges (7 Dec 2026): kept per tuner, row and game by a run that asks for it, the form opens with them ---
    ok(hyperopts.savedRanges(root, 'statistics', 'Markov', 'lotto') === null, 'nothing is remembered before a run asks for it (the runs above did not)');
    const m1 = hyperopts.start(root, { ...base, rememberRanges: true, ranges: { markovAlpha: { low: 0.2, high: 0.8 }, markovRecencyMode: { choices: ['log', 'linear'] } } }, 'tester', W, new Date('2026-12-08T10:00:00Z'));
    const svd = hyperopts.savedRanges(root, 'statistics', 'Markov', 'lotto');
    ok(m1.ok && /remembered for this row/.test(m1.message) && / ranges remembered$/.test(m1.detail) && svd && svd.by === 'tester' && svd.at === '2026-12-08T10:00:00.000Z'
      && svd.ranges.map((r) => r.key).join() === 'markovAlpha,markovRecencyMode' && svd.ranges[0].low === 0.2 && svd.ranges[1].choices.join() === 'linear,log'
      && !('remember' in hyperopts.readRecord(root, m1.id)), `a run with remember keeps its ranges for the row: ${JSON.stringify(svd)}`);
    ok(hyperopts.savedRanges(root, 'statistics', 'Markov', 'keno') === null && hyperopts.savedRanges(root, 'statistics', 'MarkovBayesian', 'lotto') === null, 'for that row on that game only');
    const m2 = hyperopts.start(root, { ...base, ranges: { markovAlpha: { low: 0.5, high: 0.6 } } }, 'tester', W, new Date('2026-12-08T10:00:01Z'));
    ok(m2.ok && !/remembered/.test(m2.message) && hyperopts.savedRanges(root, 'statistics', 'Markov', 'lotto').ranges[0].low === 0.2, 'a run without remember leaves them as they are');
    const savedFile = path.join(root, 'config', 'searchRanges.json');
    const rawSaved = JSON.parse(fs.readFileSync(savedFile, 'utf-8'));
    rawSaved['statistics/Markov/lotto'].ranges.goneKnob = { low: 1, high: 2 };
    rawSaved['statistics/Markov/lotto'].ranges.markovRecencyMode = { choices: ['cubic'] };
    fs.writeFileSync(savedFile, JSON.stringify(rawSaved));
    ok(hyperopts.savedRanges(root, 'statistics', 'Markov', 'lotto').ranges.map((r) => r.key).join() === 'markovAlpha', 'a remembered entry the tuner no longer accepts is left out');
    const m3 = hyperopts.start(root, { ...base, rememberRanges: true }, 'tester', W, new Date('2026-12-08T10:00:02Z'));
    const m4 = hyperopts.start(root, { ...base, rememberRanges: true }, 'tester', W, new Date('2026-12-08T10:00:03Z'));
    ok(m3.ok && /remembered ranges of this row are removed/.test(m3.message) && / ranges forgotten$/.test(m3.detail) && hyperopts.savedRanges(root, 'statistics', 'Markov', 'lotto') === null
      && m4.ok && !/remembered/.test(m4.message), 'a run with remember and the tuner\'s own ranges removes them; with nothing remembered it says nothing');
    ok(pySrcAll.every((src) => /'--choices'/.test(src) && /sranges\.parse\(args\.ranges, args\.choices\)/.test(src)), 'all five tuners take --choices');
    const sv = hyperopts.studiesOf(root, ra);
    ok(sv.length === 1 && sv[0].key === `lotto_Markov-${ra.studyTag}`, 'the page reads the run\'s own study from the result file');
    const dl = hyperopts.parse({ tuner: 'deeplearning', game: 'lotto', model: 'gnn_model', aim: 'variety', ranges: { gnn_dropout: { low: 0.2, high: 0.3 } } });
    ok(dl.ok && dl.params.ranges.length === 1 && hyperopts.argsOf({ ...dl.params, studyTag: 'rabc' }).join(' ').endsWith('--ranges gnn_dropout,0.2,0.3 --study-tag rabc')
      && hyperopts.TUNERS.deeplearning.studyKeys({ ...dl.params, studyTag: 'rabc' })[0] === 'lotto-gnn_model-variety-rabc' && hyperopts.TUNERS.deeplearning.studyKeys(dl.params)[0] === 'lotto-gnn_model-variety', 'the deep-learning tuner: ranges, and the tag after the aim in its study key');
    const qu = hyperopts.parse({ tuner: 'quantum', game: 'lotto', model: '', ranges: { quantumVqc_epochs: { low: 30, high: 60 }, classicalSvm_C: { low: 1, high: 10 } } });
    const rl = hyperopts.parse({ tuner: 'rlticket', game: 'crypto', model: '', ranges: { rlPositionRiskAversion: { low: 0, high: 0.2 } } });
    ok(qu.ok && qu.params.ranges.length === 2 && /--ranges classicalSvm_C,1,10,quantumVqc_epochs,30,60$/.test(hyperopts.argsOf(qu.params).join(' ')) && rl.ok && /--ranges rlPositionRiskAversion,0,0.2$/.test(hyperopts.argsOf(rl.params).join(' '))
      && /not a setting/.test(hyperopts.parse({ tuner: 'rlticket', game: 'lotto', model: '', ranges: { rlPositionRiskAversion: { low: 0, high: 0.2 } } }).message), 'the quantum tuner (all three rows) and the RL tuner (the game decides the knobs) take them too');
    const others = ['HyperoptQuantum.py', 'HyperoptRLTicket.py', 'HyperoptDeepLearning.py'].map((f) => fs.readFileSync(path.join(__dirname, '..', f), 'utf-8'));
    ok(others.every((src) => /'--ranges'/.test(src) && /'--study-tag'/.test(src) && /sranges\.study_name\(/.test(src) && /sranges\.(with_ranges|RangedTrial)\(/.test(src)), 'the other three tuners take the two arguments as well');
    // --- History: continue or start fresh (22 Dec 2026; src/StudyArchive.py) ---
    {
      const freshFile = path.join(root, hyperopts.FRESH_FILE);
      const marks = () => JSON.parse(fs.readFileSync(freshFile, 'utf-8'));
      const argsNow = () => queuedArgs[queuedArgs.length - 1].join(' ');
      const at = (sec) => new Date(`2026-12-22T10:15:${String(sec).padStart(2, '0')}Z`);
      ok(hyperopts.parse(base).params.fresh === false && hyperopts.parse({ ...base, history: 'continue' }).params.fresh === false && hyperopts.parse({ ...base, history: 'fresh' }).params.fresh === true
        && hyperopts.parse({ game: 'lotto', model: 'gnn_model', fresh: 'true' }).params.fresh === false && hyperopts.parse({ game: 'lotto', model: 'gnn_model', fresh: true }).params.fresh === false && hyperopts.parse({ ...base, history: 'continue', fresh: true }).params.fresh === false
        && /continue or fresh/.test(hyperopts.parse({ ...base, history: 'new' }).message), 'the form\'s one switch: continue or fresh as asked - never by the Fresh tick of a page from before, which meant a new run counter');
      ok(['ensemble', 'quantum', 'rlticket'].every((t) => hyperopts.parse({ tuner: t, game: 'lotto', model: '', history: 'fresh' }).params.fresh === true)
        && hyperopts.parse({ tuner: 'boost', game: 'lotto', model: 'XGBoost', history: 'fresh' }).params.fresh === true && hyperopts.parse({ game: 'lotto', model: 'gnn_model', history: 'fresh' }).params.fresh === true, 'every tuner has it');
      ok(Object.keys(marks()).join() === 'ensemble//keno//' && !queuedArgs.some((args) => args.includes('--history-from')), 'a row never started fresh passes no stamp (the ensemble run above was stamped: that tuner starts fresh on every run)');
      const servedThen = fs.readFileSync(path.join(root, 'bestParams_lotto.json'), 'utf-8');
      const f1 = hyperopts.start(root, { ...base, history: 'fresh' }, 'tester', W, at(0));
      const rf1 = hyperopts.readRecord(root, f1.id);
      ok(f1.ok && rf1.fresh === true && rf1.historyFrom === '20261222T101500Z' && argsNow().endsWith('--history-from 20261222T101500Z') && !argsNow().includes('--fresh'), `a fresh start stamps the run: ${argsNow()}`);
      ok(JSON.stringify({ ...marks(), 'ensemble//keno//': undefined }) === JSON.stringify({ 'statistics/Markov/lotto//': { at: '20261222T101500Z', by: 'tester', hyperopt: f1.id } }), `and the row, for the weekly chain and the other machines: ${JSON.stringify(marks())}`);
      ok(/starting fresh \(the past trials are archived and removed first\)/.test(f1.message) && / history fresh 20261222T101500Z/.test(f1.detail) && / history continue/.test(a.detail), `the message and the audit line say which: ${f1.detail}`);
      ok(fs.readFileSync(path.join(root, 'bestParams_lotto.json'), 'utf-8') === servedThen, 'what is served is not touched');
      const c1 = hyperopts.start(root, base, 'tester', W, at(1));
      const rc1 = hyperopts.readRecord(root, c1.id);
      ok(rc1.fresh === false && rc1.historyFrom === '20261222T101500Z' && argsNow().endsWith('--history-from 20261222T101500Z') && marks()['statistics/Markov/lotto//'].hyperopt === f1.id,
        'a later run that continues passes the row\'s stamp again: a machine that has not opened the study since starts it fresh once');
      hyperopts.start(root, { ...base, model: 'MarkovMonteCarlo' }, 'tester', W, at(2));
      ok(!argsNow().includes('--history-from'), 'another row is not started fresh');
      hyperopts.start(root, { ...base, game: 'keno' }, 'tester', W, at(3));
      ok(!argsNow().includes('--history-from'), 'nor the same row on another game');
      // changed ranges have a study of their own: its fresh start is its own
      const fr = hyperopts.start(root, { ...base, history: 'fresh', ranges: { markovAlpha: { low: 0.2, high: 0.8 } } }, 'tester', W, at(4));
      ok(fr.ok && marks()[`statistics/Markov/lotto//${ra.studyTag}`].at === '20261222T101504Z' && marks()['statistics/Markov/lotto//'].at === '20261222T101500Z' && argsNow().endsWith(`--study-tag ${ra.studyTag} --history-from 20261222T101504Z`), `the study of these ranges: ${argsNow()}`);
      // deep learning: each aim's study is its own, and the tuner's old --fresh is gone from the page
      const dlBase = { tuner: 'deeplearning', game: 'lotto', model: 'gnn_model' };
      hyperopts.start(root, { ...dlBase, aim: 'variety', history: 'fresh' }, 'tester', W, at(5));
      ok(marks()['deeplearning/gnn_model/lotto/variety/'].at === '20261222T101505Z' && argsNow().endsWith('--history-from 20261222T101505Z') && !argsNow().includes('--fresh'), `the deep-learning tuner: ${argsNow()}`);
      hyperopts.start(root, { ...dlBase, aim: 'skill' }, 'tester', W, at(6));
      ok(!argsNow().includes('--history-from'), 'the other aim\'s study continues');
      hyperopts.start(root, { ...dlBase, aim: 'variety' }, 'tester', W, at(7));
      ok(argsNow().endsWith('--history-from 20261222T101505Z'), 'the same stamp again: the tuner resumes or continues, it does not start fresh twice');
      // quantum: all three rows, or one of them
      const qBase = { tuner: 'quantum', game: 'lotto', history: 'continue' };
      hyperopts.start(root, { ...qBase, model: '', history: 'fresh' }, 'tester', W, at(8));
      hyperopts.start(root, { ...qBase, model: 'quantum_kernel', history: 'fresh' }, 'tester', W, at(9));
      ok(marks()['quantum//lotto//'].at === '20261222T101508Z' && marks()['quantum/quantum_kernel/lotto//'].at === '20261222T101509Z', 'a run of every row stamps them together, a run of one row that row');
      hyperopts.start(root, { ...qBase, model: 'quantum_vqc' }, 'tester', W, at(10));
      ok(argsNow().endsWith('--history-from 20261222T101508Z'), `a row continues from the fresh start of all three: ${argsNow()}`);
      hyperopts.start(root, { ...qBase, model: 'quantum_kernel' }, 'tester', W, at(11));
      ok(argsNow().endsWith('--history-from 20261222T101509Z'), 'or from its own, when that is later');
      hyperopts.start(root, { ...qBase, model: '' }, 'tester', W, at(12));
      ok(argsNow().endsWith('--history-from 20261222T101508Z,quantum_kernel,20261222T101509Z'), `a run of every row names the row started fresh on its own since: ${argsNow()}`);
      ok(queuedArgs.every((args) => args.every((x) => /^[A-Za-z0-9,._-]+$/.test(x))), 'the stamps pass remote-hyperopt.sh\'s check');
      // a fresh start cancelled while it waited removed nothing: its stamp goes; one that a later start replaced stays
      const laneQ = { ...lane, backtestState: () => ({ current: null, queued: [] }), cancel: () => ({ ok: true, status: 200, message: 'cancelled' }) };
      const WQ = { lane: () => laneQ };
      const bBase = { tuner: 'boost', game: 'lotto', model: 'XGBoost', history: 'continue' };
      const x1 = hyperopts.start(root, { ...bBase, history: 'fresh' }, 'tester', WQ, at(13));
      ok(marks()['boost/XGBoost/lotto//'].hyperopt === x1.id, 'queued, stamped');
      const cx = hyperopts.cancel(root, x1.id, 'tester', WQ);
      ok(cx.ok && /the fresh start is withdrawn/.test(cx.message) && !('boost/XGBoost/lotto//' in marks()), `cancelled before it ran: ${cx.message}`);
      const x2 = hyperopts.start(root, { ...bBase, history: 'fresh' }, 'tester', WQ, at(14));
      const x3 = hyperopts.start(root, { ...bBase, history: 'fresh' }, 'tester', WQ, at(15));
      const cx2 = hyperopts.cancel(root, x2.id, 'tester', WQ);
      ok(cx2.ok && !/withdrawn/.test(cx2.message) && marks()['boost/XGBoost/lotto//'].hyperopt === x3.id, 'the stamp of a later fresh start is not withdrawn with an earlier one');
      const cx3 = hyperopts.cancel(root, c1.id, 'tester', WQ);
      ok(cx3.ok && !/withdrawn/.test(cx3.message) && marks()['statistics/Markov/lotto//'].hyperopt === f1.id, 'cancelling a run that continues leaves the row\'s stamp');
      // a cancelled fresh start gives the row the stamp it replaced back (22 Dec 2026): the earlier fresh start ran, and
      // this server's weekly chain - which has not opened the study since - still owes it
      const setStatus = (id, status) => { const f = path.join(root, 'config', 'hyperopts', `${id}.json`); fs.writeFileSync(f, JSON.stringify({ ...JSON.parse(fs.readFileSync(f, 'utf-8')), status })); };
      setStatus(f1.id, 'done');
      const f2 = hyperopts.start(root, { ...base, history: 'fresh' }, 'tester', WQ, at(16));
      ok(marks()['statistics/Markov/lotto//'].at === '20261222T101516Z' && marks()['statistics/Markov/lotto//'].before.at === '20261222T101500Z', 'a second fresh start of the row keeps the stamp it replaces behind it');
      const cf2 = hyperopts.cancel(root, f2.id, 'tester', WQ);
      ok(cf2.ok && /the fresh start is withdrawn/.test(cf2.message) && marks()['statistics/Markov/lotto//'].at === '20261222T101500Z' && marks()['statistics/Markov/lotto//'].hyperopt === f1.id && !('before' in marks()['statistics/Markov/lotto//']),
        `cancelled: the row is back at its earlier fresh start, not without one: ${JSON.stringify(marks()['statistics/Markov/lotto//'])}`);
      hyperopts.start(root, base, 'tester', WQ, at(17));
      ok(argsNow().endsWith('--history-from 20261222T101500Z'), 'and the next run of the row passes that stamp again');
      // three waiting fresh starts of one row: the middle one cancelled is taken out from behind the last, so
      // cancelling the last goes back to the first - never to a cancelled one
      const lBase = { tuner: 'boost', game: 'lotto', model: 'LightGBM' };
      const [y1, y2, y3] = [18, 19, 20].map((sec) => hyperopts.start(root, { ...lBase, history: 'fresh' }, 'tester', WQ, at(sec)));
      const cy2 = hyperopts.cancel(root, y2.id, 'tester', WQ);
      ok(cy2.ok && !/withdrawn|stays/.test(cy2.message) && marks()['boost/LightGBM/lotto//'].hyperopt === y3.id && marks()['boost/LightGBM/lotto//'].before.hyperopt === y1.id, 'the middle one leaves the row\'s stamp and the line behind it');
      const cy3 = hyperopts.cancel(root, y3.id, 'tester', WQ);
      ok(/withdrawn/.test(cy3.message) && marks()['boost/LightGBM/lotto//'].hyperopt === y1.id && marks()['boost/LightGBM/lotto//'].at === '20261222T101518Z', `the last one cancelled: back to the first (${JSON.stringify(marks()['boost/LightGBM/lotto//'])})`);
      const cy1 = hyperopts.cancel(root, y1.id, 'tester', WQ);
      ok(/withdrawn/.test(cy1.message) && !('boost/LightGBM/lotto//' in marks()), 'and the first: the row has no fresh start left');
      // a run queued behind a fresh start was handed its stamp: cancelling the fresh start cannot take it back from
      // that run's arguments, so the stamp stays and the answer says which run will remove the trials
      const behind = hyperopts.start(root, bBase, 'tester', WQ, at(21));
      ok(hyperopts.readRecord(root, behind.id).historyFrom === '20261222T101515Z', 'the run behind carries the waiting fresh start\'s stamp');
      const cx4 = hyperopts.cancel(root, x3.id, 'tester', WQ);
      ok(cx4.ok && !/withdrawn|the past trials stay/.test(cx4.message) && cx4.message.includes(`its fresh start stays - ${behind.id}`) && /starts the study fresh/.test(cx4.message) && marks()['boost/XGBoost/lotto//'].hyperopt === x3.id,
        `a carried fresh start is not called withdrawn: ${cx4.message}`);
      // the page: one History choice on the start form, nothing left of the two switches it replaced, and the fresh
      // start's own words for a run with a study of its own (changed ranges, a run again of an n<time> run)
      const page = fs.readFileSync(path.join(__dirname, '..', 'web', 'src', 'pages', 'admin', 'HyperoptsPage.tsx'), 'utf-8');
      ok((page.match(/<select id=\{`\$\{uid\}history`\}/g) || []).length === 1 && /<option value="continue">Continue\{ownHistory === 'continue' \? ' \(the tuner’s own\)' : ''\}<\/option>\s*<option value="fresh">Start fresh\{ownHistory === 'fresh' \? ' \(the tuner’s own\)' : ''\}<\/option>/.test(page)
        && /useState<'fresh' \| 'continue' \| null>\(null\);/.test(page) && /const fresh = \(t\?\.alwaysFresh \? 'fresh' : picked \?\? ownHistory\) === 'fresh';/.test(page) && /history: fresh \? 'fresh' : 'continue'/.test(page)
        && !/newStudy|trials from zero|Start a new, empty study|\$\{uid\}resume|\$\{uid\}study/.test(page),
        'the start form has one History choice, on what the row\'s tuner does by itself when it opens (a run again too), and names it');
      ok(/const ownStudy = changed\.length > 0 \|\| Boolean\(keptTag && repeats\);/.test(page) && /\.\.\.\(fresh \? \[freshLine\] : \[\]\)/.test(page) && /Those of the tuner’s own ranges stay\./.test(page)
        && /tuner === 'deeplearning' \|\| ownStudy \|\| ownHistory === 'fresh' \? '' : '; the weekend tuning follows/.test(page), 'a fresh start with changed ranges says that only their study is emptied, and does not promise the weekly tuning follows');
      // 23 Dec 2026: a setting held at one value reads as fixed with an Open for a number and the command line for a list; the
      // numbers follow the row's own table until one is typed
      ok(/const held = knobs\.filter\(\(k\) => isFixedKnob\(k\) && !opened\.includes\(k\.key\) && !changed\.includes\(k\)\);/.test(page) && /fixed at \{k\.choices \? choiceName\(k\.choices\[0\]\) : k\.low\}/.test(page)
        && /\{k\.choices \? null : \(\s*<button[^>]*onClick=\{\(\) => setOpened\(/.test(page) && /--choices name,2,first,second/.test(page), 'fixed settings: shown as fixed, a number can be opened, a list says how on the command line');
      ok(/\[k, typed\[k\] \?\? String\(base\(k\) \?\? ''\)\]/.test(page) && /filter\(\(k\) => !from\.defaulted\?\.includes\(k\)/.test(page) && /\* t\.seeds \+ 3600 \+ wake \+ t\.plantedRuns \*/.test(page), 'trials and draws follow the tuner\'s table; the time shown counts the fits per trial and the planted control');
      // the form's words on trials and draws are the tuners' (review of 23 Dec 2026)
      ok(new RegExp(`const HAND_POINTS = ${hyperopts.STAT_HAND_TRIALS};`).test(page) && /if \(k === 'trials' && searches && own\?\.trials === 1\) return HAND_POINTS;/.test(page), 'a one-point row with an opened range: the form shows the four points and their time');
      const q0 = fs.readFileSync(path.join(__dirname, '..', 'HyperoptQuantum.py'), 'utf-8');
      ok(/^TRAIN_DAY_FRACTION = 0\.55$/m.test(q0) && /^TRAINER_REPORT_FRACTION = 0\.8$/m.test(q0) && /fitted on the first 55% of the rest and scored on the next 25%; the newest 20% stay/.test(page),
        'quantum: the draws are the score table\'s, and the form says which part of them a trial is scored on');
      const marksPy = JSON.parse(execFileSync('python3', ['-c', `import json; from src import StudyArchive as a; print(json.dumps(a.load_marks(${JSON.stringify(root)})))`],
        { cwd: path.join(__dirname, '..'), encoding: 'utf-8', stdio: ['ignore', 'pipe', 'inherit'], env: { ...process.env, PYTHONDONTWRITEBYTECODE: '1' } }));
      ok(marksPy['statistics/Markov/lotto//'] === '20261222T101500Z' && marksPy['boost/XGBoost/lotto//'] === '20261222T101515Z' && !('boost/LightGBM/lotto//' in marksPy), 'the tuners read the same stamps from the file');
      // the run that carried the cancelled fresh start is cancelled too: nothing is left to honour the stamp
      const cb = hyperopts.cancel(root, behind.id, 'tester', WQ);
      ok(cb.ok && /the fresh start is withdrawn, the past trials stay/.test(cb.message) && !('boost/XGBoost/lotto//' in marks()) && marks()['statistics/Markov/lotto//'].at === '20261222T101500Z',
        `with its last carrier the cancelled fresh start leaves the row: ${cb.message}`);
      // the tuners: all six take the two arguments and start a study fresh before they open it; the key is one
      const six = ['HyperoptStatistics', 'HyperoptBoost', 'HyperoptQuantum', 'HyperoptRLTicket', 'HyperoptEnsemble', 'HyperoptDeepLearning'].map((n) => [n, fs.readFileSync(path.join(__dirname, '..', `${n}.py`), 'utf-8')]);
      for (const [name, src] of six) {
        ok(/sarchive\.add_arguments\(parser\)/.test(src) && /= sarchive\.asked\(args[,)]/.test(src), `${name} takes --fresh and --history-from`);
        // every fresh start of a run's own study is followed at once by opening it (the statistics and the deep-learning tuner
        // have a second one, for a study whose stored trials cannot take the run's settings), and no run works on a study without
        const ensures = [...src.matchAll(/sarchive\.ensure\((?:studyName, optunaDatabase|studyKey, STORAGE),\s/g)];
        const opens = [...src.matchAll(/sarchive\.ensure\((?:studyName, optunaDatabase|studyKey, STORAGE),\s(?:[^()]|\((?:[^()]|\([^()]*\))*\))*\)\n +study = (?:open_study\(studyName, optunaDatabase|optuna\.create_study\()/g)];
        // (the tuners' self-checks open studies of their own under other names)
        const works = [...src.matchAll(/^ +fail_stale_running_trials\(study\)/gm)].filter((m) => !/sarchive\.ensure\(name, |sarchive\.ensure\("|optuna\.create_study\(direction="maximize"\)/.test(src.slice(Math.max(0, m.index - 1200), m.index)));
        ok(opens.length >= 1 && opens.length === ensures.length && works.length >= 1 && works.every((m) => /sarchive\.ensure\((?:studyName, optunaDatabase|studyKey, STORAGE),\s/.test(src.slice(Math.max(0, m.index - 3000), m.index))),
          `${name} starts a study fresh right before it opens it (${opens.length} of ${ensures.length} place${opens.length === 1 ? '' : 's'})`);
      }
      ok(!/'--fresh', action='store_true'/.test(six[5][1]) && /with_history\(dlt\.run_settings\(/.test(six[5][1]), 'the deep-learning tuner\'s own --fresh is gone: a fresh start is part of the run\'s settings');
      const tunerOfName = Object.fromEntries(six.map(([n, src]) => [n, (src.match(/sarchive\.ensure\((?:studyName|studyKey),[\s\S]{0,300}?tuner="([a-z]+)"/) || [])[1]]));
      ok(JSON.stringify(tunerOfName) === JSON.stringify({ HyperoptStatistics: 'statistics', HyperoptBoost: 'boost', HyperoptQuantum: 'quantum', HyperoptRLTicket: 'rlticket', HyperoptEnsemble: 'ensemble', HyperoptDeepLearning: 'deeplearning' }), `each under the page's name for it: ${JSON.stringify(tunerOfName)}`);
      const arch = fs.readFileSync(path.join(__dirname, '..', 'src', 'StudyArchive.py'), 'utf-8');
      const pyTuple = (name) => [...arch.slice(arch.indexOf(`${name} = (`), arch.indexOf(')', arch.indexOf(`${name} = (`))).matchAll(/"(\w+)"/g)].map((m) => m[1]);
      ok(JSON.stringify(pyTuple('STATISTICS_ROWS')) === JSON.stringify(Object.keys(hyperopts.TUNERS.statistics.rows)) && JSON.stringify(pyTuple('BOOST_ROWS')) === JSON.stringify(Object.keys(hyperopts.TUNERS.boost.rows))
        && JSON.stringify(pyTuple('DEEPLEARNING_ROWS')) === JSON.stringify(Object.keys(hyperopts.MODELS)) && JSON.stringify(pyTuple('QUANTUM_ROWS')) === JSON.stringify(Object.keys(hyperopts.TUNERS.quantum.rows).filter(Boolean)), 'the hand tool knows the page\'s rows (--tuner)');
      // the hand tool refuses while a tuner of the weekly chain runs: its list is the scheduler's jobs that run a Hyperopt script, none of them with a fresh flag
      const jobsSrc = fs.readFileSync(path.join(__dirname, '..', 'jobs.js'), 'utf-8');
      const chain = [...jobsSrc.matchAll(/key: '(\w+)',(?:(?!key: ')[\s\S])*?script: 'Hyperopt\w+\.py', args: \[([^\]]*)\]/g)];
      ok(JSON.stringify(chain.map((m) => m[1])) === JSON.stringify(pyTuple('CHAIN_TUNERS')) && chain.length === 6 && chain.every((m) => !/fresh|history/.test(m[2]))
        && !/--fresh|--history-from/.test(fs.readFileSync(path.join(__dirname, '..', 'runHyperopt.sh'), 'utf-8')), `the weekend chain's tuners, which each keep their own default history: ${chain.map((m) => m[1]).join(' ')}`);
      const keys = JSON.parse(execFileSync('python3', ['-c', 'import json; from src import StudyArchive as a; print(json.dumps([a.mark_key("statistics", "Markov", "lotto"), a.mark_key("deeplearning", "gnn_model", "lotto", "variety", "rabc"), a.mark_key("quantum", "", "lotto"), a.MARKS_FILE, a.stamp_now(__import__("datetime").datetime(2026, 12, 22, 10, 15, 0, 999000, tzinfo=__import__("datetime").timezone.utc)), a.parse_history("20261222T101508Z,quantum_kernel,20261222T101509Z")]))'],
        { cwd: path.join(__dirname, '..'), encoding: 'utf-8', stdio: ['ignore', 'pipe', 'inherit'], env: { ...process.env, PYTHONDONTWRITEBYTECODE: '1' } }));
      ok(keys[0] === hyperopts.freshKey({ tuner: 'statistics', model: 'Markov', game: 'lotto' }) && keys[1] === hyperopts.freshKey({ tuner: 'deeplearning', model: 'gnn_model', game: 'lotto', aim: 'variety', studyTag: 'rabc' })
        && keys[2] === hyperopts.freshKey({ tuner: 'quantum', model: '', game: 'lotto' }) && keys[3] === hyperopts.FRESH_FILE, `the tuners read the row's stamp under the key the page writes: ${keys.slice(0, 4).join(' ')}`);
      const half = hyperopts.start(root, { ...base, model: 'PoissonMonteCarlo', history: 'fresh' }, 'tester', W, new Date('2026-12-22T10:15:00.999Z'));
      ok(keys[4] === hyperopts.readRecord(root, half.id).historyFrom && JSON.stringify(keys[5]) === JSON.stringify({ '': '20261222T101508Z', quantum_kernel: '20261222T101509Z' }), `one stamp format, and the tuner reads a row's own behind it: ${keys[4]}`);
    }
    const pySrc = ['HyperoptStatistics.py', 'HyperoptBoost.py'].map((f) => fs.readFileSync(path.join(__dirname, '..', f), 'utf-8'));
    ok(pySrc.every((src) => /'--ranges'/.test(src) && /'--study-tag'/.test(src) && /sranges\.study_name\(f"\{dataset_name\}_\{strategy_name\}", STUDY_TAG\)/.test(src) && /sranges\.with_ranges\(strategy\["objective"\], RANGES\)/.test(src)), 'both tuners take the two arguments, name the study with the tag and lay the ranges over their objective');
  }

  // --- the month games (1 Dec 2026): the statistics tuner only, by hand only -------------------------------------------
  {
    const { execFileSync } = require('child_process');
    const T = hyperopts.TUNERS;
    ok(hyperopts.MONTHS.every((g) => T.statistics.games.includes(g) && T.statistics.rowGames.Garch.includes(g) && !T.statistics.rowGames.MarkovBayesian.includes(g)),
      'the statistics form offers the month games for the rows a market game runs');
    ok(['deeplearning', 'boost', 'ensemble', 'quantum', 'rlticket'].every((t) => hyperopts.MONTHS.every((g) => !T[t].games.includes(g))), 'no other tuner takes a month game');
    ok(hyperopts.spaceOf('statistics', 'Garch', 'cryptomonth').length > 0 && hyperopts.spaceOf('statistics', 'Markov', 'sharesmonth').length > 0, 'and its ranges are listed');
    const py = JSON.parse(execFileSync('python3', ['-c',
      'import json, HyperoptStatistics as h; print(json.dumps([sorted(h.BY_HAND_GAME_CONFIG), [g for g in h.BY_HAND_GAME_CONFIG if g in h.GAME_CONFIG], h.window_draws("cryptomonth", 52, 90), h.window_draws("x/sharesmonth", 107, 30), h.window_draws("crypto", 52, 90), h.window_draws("cryptomonth", 10, 90)]))'],
    { cwd: path.join(__dirname, '..'), encoding: 'utf-8', stdio: ['ignore', 'pipe', 'ignore'], env: { ...process.env, PYTHONDONTWRITEBYTECODE: '1' } }));
    ok(JSON.stringify(py[0]) === JSON.stringify([...hyperopts.MONTHS].sort()) && py[1].length === 0, 'the tuner knows them as by-hand games, outside the list its default run (the weekend chain) takes');
    ok(py[2] === 28 && py[3] === 30 && py[4] === 90 && py[5] === 0, 'a month game keeps 24 draws of history before the first it backtests');
    // a month game has no settings file until its first apply: apply makes it
    const src = fs.readFileSync(path.join(__dirname, '..', 'hyperopts.js'), 'utf-8');
    ok(/fs\.existsSync\(file\) \? readJson\(file\) : \{\}/.test(src), 'apply writes a first settings file for a game that has none');
  }

  fs.rmSync(tmp, { recursive: true, force: true });
  console.log(`hyperopts.test.js: ${checks} checks passed`);
})().catch((e) => { console.error(e); fs.rmSync(tmp, { recursive: true, force: true }); process.exit(1); });
