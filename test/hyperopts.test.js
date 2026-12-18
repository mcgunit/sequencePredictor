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
  ok(p.ok && p.params.trials === 15 && p.params.days === 3 && p.params.trainSeconds === 240 && p.params.pruneAfterDays === 2
    && p.params.trialTimeout === 7200 && p.params.gateSeMargin === 1 && p.params.gate === true && p.params.fresh === false, `the tuner's defaults: ${JSON.stringify(p)}`);
  ok(!hyperopts.parse({ game: 'crypto', model: 'gnn_model' }).ok, 'a market is refused');
  ok(!hyperopts.parse({ game: 'lotto', model: 'GNN Model' }).ok, 'the display name is not a model type');
  ok(!hyperopts.parse({ game: 'lotto', model: 'gnn_model', trials: 2.5 }).ok, 'trials are whole');
  ok(!hyperopts.parse({ game: 'lotto', model: 'gnn_model', trials: 101 }).ok, 'at most 100 trials');
  ok(!hyperopts.parse({ game: 'lotto', model: 'gnn_model', days: 3, pruneAfterDays: 4 }).ok, 'pruning after more days than a trial has is refused');
  ok(!hyperopts.parse({ game: 'lotto', model: 'gnn_model', trainSeconds: '240; rm -rf /' }).ok, 'not a number: refused');
  const q = hyperopts.parse({ game: 'pick3', model: 'transformer_model', trials: '4', days: '5', pruneAfterDays: 0, gate: false, fresh: true, gateSeMargin: '0.5' });
  ok(q.ok && q.params.trials === 4 && q.params.gate === false && q.params.fresh === true && q.params.gateSeMargin === 0.5, 'strings from the form are read');
  ok(JSON.stringify(hyperopts.argsOf(q.params)) === JSON.stringify(['-g', 'pick3', '-m', 'transformer_model', '-t', '4', '-d', '5', '--train-seconds', '240',
    '--prune-after-days', '0', '--trial-timeout', '7200', '--gate', 'false', '--gate-se-margin', '0.5', '--variety-line', '0.95', '--aim', 'variety', '--loss-tolerance', '0.025', '--fresh']), `the tuner's arguments: ${hyperopts.argsOf(q.params).join(' ')}`);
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
  ok(hyperopts.budgetOf(p.params) === 17 * 7200 + 3600, 'the budget: every trial and both references at the trial timeout, plus an hour');
  ok(hyperopts.budgetOf({ ...p.params, trials: 100, trialTimeout: 21600 }) === 14 * 24 * 3600, 'at most two weeks');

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
  ok(queued.length === 1 && queued[0].deps.hyperopt.budget === 7 * 7200 + 3600 && queued[0].deps.hyperopt.args.includes('gnn_model'), 'queued on the GPU lane as a hyperopt with its budget and arguments');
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

  // --- the other five tuners (12 Nov 2026): the CPU lane, the DL360's fallback, the variety line ---
  ok(hyperopts.settings(root).varietyLine === 95, 'no setting: the 95% line');
  ok(!hyperopts.saveSettings(root, { varietyLine: 40 }, 'tester').ok && !hyperopts.saveSettings(root, { varietyLine: 'x' }, 'tester').ok, 'a line under 50% or not a number: refused');
  ok(hyperopts.saveSettings(root, { varietyLine: 80 }, 'tester').ok && hyperopts.settings(root).varietyLine === 80
    && JSON.parse(fs.readFileSync(path.join(root, 'config', 'tuning.json'), 'utf-8')).varietyLine === 0.8, 'the setting is stored as a share for the tuners (config/tuning.json)');
  const sp = hyperopts.parse({ tuner: 'statistics', game: 'lotto', model: 'Markov' }, root);
  ok(sp.ok && sp.params.trials === 15 && sp.params.days === 90 && sp.params.trialTimeout === 1200 && sp.params.varietyLine === 80 && !('trainSeconds' in sp.params),
    `the statistical tuner's defaults, the line from the setting: ${JSON.stringify(sp)}`);
  ok(JSON.stringify(hyperopts.argsOf(sp.params)) === JSON.stringify(['-g', 'lotto', '-s', 'Markov', '-t', '15', '-d', '90', '--trial-timeout', '1200', '--gate-se-margin', '1', '--variety-line', '0.8']),
    `its arguments: ${hyperopts.argsOf(sp.params).join(' ')}`);
  ok(hyperopts.argsOf({ ...sp.params, gate: false }).includes('--no-gate'), 'gate off: --no-gate');
  ok(!hyperopts.parse({ tuner: 'statistics', game: 'pick3', model: 'PoissonMarkov' }).ok, 'a strategy that does not apply to a positional game: refused');
  ok(!hyperopts.parse({ tuner: 'statistics', game: 'lotto', model: 'Garch' }).ok && hyperopts.parse({ tuner: 'statistics', game: 'crypto', model: 'Garch' }).ok, 'GARCH on the markets only');
  ok(!hyperopts.parse({ tuner: 'boost', game: 'lotto', model: 'Markov' }).ok, 'a statistical row is not a boosting one');
  ok(!hyperopts.parse({ tuner: 'nope', game: 'lotto' }).ok, 'an unknown tuner: refused');
  ok(!hyperopts.parse({ tuner: 'quantum', game: 'lotto', varietyLine: 101 }).ok, 'a line over 100%: refused');
  const qp = hyperopts.parse({ tuner: 'quantum', game: 'lotto' });
  ok(qp.ok && qp.params.model === '' && qp.params.days === 300 && qp.params.gateSeMargin === 2.5, 'quantum: every row of the game, its own defaults');
  ok(hyperopts.argsOf(qp.params).every((x) => /^[A-Za-z0-9,._-]+$/.test(x)) && hyperopts.argsOf(sp.params).every((x) => /^[A-Za-z0-9,._-]+$/.test(x)), 'every argument passes remote-hyperopt.sh\'s check');
  ok(hyperopts.budgetOf(sp.params) === 17 * 1200 + 3600 + 1800, 'a CPU budget: the trials and references at their limit, an hour, half an hour to switch the DL360 on');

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
  const s1 = hyperopts.start(root, { tuner: 'statistics', game: 'lotto', model: 'Markov', trials: 3 }, 'tester', W2, new Date('2026-11-12T10:00:00Z'));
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
  const s3 = hyperopts.start(root, { tuner: 'quantum', game: 'lotto' }, 'tester', W2, new Date('2026-11-12T10:00:02Z'));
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
    ok(Object.entries(hyperopts.TUNERS).filter(([t]) => sp[t]).every(([t, T]) => Object.keys(T.rows).filter((r) => r !== 'KenoSubsetTuning').every((r) => T.games.filter((g) => !T.rowGames[r] || T.rowGames[r].includes(g)).every((g) => g === 'jokerplus' && t === 'rlticket' ? true : hyperopts.spaceOf(t, r, g).length > 0))), 'and every row the form offers on a game has its knobs there');
    ok(Object.entries(sp.boost).every(([r, games]) => Object.keys(games).every((g) => (hyperopts.TUNERS.boost.rowGames[r] || hyperopts.GAMES).includes(g))), 'on the games the form offers it for');
    const alpha = hyperopts.spaceOf('statistics', 'Markov', 'lotto').find((k) => k.key === 'markovAlpha');
    ok(alpha && alpha.kind === 'float' && alpha.low === 0.1 && alpha.high === 1 && hyperopts.spaceOf('statistics', 'Markov', 'nope').length === 0, 'a knob carries the tuner\'s own minimum and maximum');
    const base = { tuner: 'statistics', game: 'lotto', model: 'Markov' };
    const plain = hyperopts.parse(base);
    ok(plain.ok && !plain.params.ranges && plain.params.newStudy === false && !hyperopts.argsOf(plain.params).includes('--ranges') && hyperopts.TUNERS.statistics.studyKeys(plain.params)[0] === 'lotto_Markov', 'without ranges: the tuner\'s own study and arguments');
    const same = hyperopts.parse({ ...base, ranges: { markovAlpha: { low: 0.1, high: 1 }, markovOrder: { low: '1', high: '3' } } });
    ok(same.ok && !same.params.ranges, 'a range left at the tuner\'s own is not a change');
    const ch = hyperopts.parse({ ...base, ranges: { markovAlpha: { low: 0.2, high: 0.8 }, markovOrder: { low: 2, high: 2 } } });
    ok(ch.ok && JSON.stringify(ch.params.ranges) === JSON.stringify([{ key: 'markovAlpha', low: 0.2, high: 0.8, defaultLow: 0.1, defaultHigh: 1 }, { key: 'markovOrder', low: 2, high: 2, defaultLow: 1, defaultHigh: 3 }]), `changed ranges with what they replace: ${JSON.stringify(ch.params.ranges)}`);
    for (const [bad, why] of [[{ markovAlpha: { low: 0.9, high: 0.1 } }, /above the maximum/], [{ nope: { low: 1, high: 2 } }, /not a setting/], [{ markovOrder: { low: 1.5, high: 2 } }, /whole number/],
      [{ markovBlendMode: { low: 1, high: 2 } }, /is a list/], [{ markovBlendMode: { choices: [] } }, /at least one/], [{ markovBlendMode: { choices: ['cubic'] } }, /not one of linear, harmonic, log/], [{ markovAlpha: { low: '', high: 1 } }, /numbers/], [{ markovAlpha: { low: 0, high: 1e12 } }, /within/], [[1, 2], /ranges are/]]) {
      const r = hyperopts.parse({ ...base, ranges: bad });
      ok(!r.ok && r.status === 400 && why.test(r.message), `refused: ${r.message}`);
    }
    ok(/log scale/.test(hyperopts.parse({ tuner: 'boost', game: 'lotto', model: 'XGBoost', ranges: { xgBoostLearningRate: { low: 0, high: 1 } } }).message), 'a log-scale knob needs a minimum above 0');
    ok(/does not take search ranges/.test(hyperopts.parse({ tuner: 'ensemble', game: 'lotto', model: '', newStudy: true }).message) && hyperopts.parse({ tuner: 'ensemble', game: 'lotto', model: '' }).ok, 'a tuner without a knob list takes neither ranges nor a study of its own');
    const queuedArgs = [];
    const lane = { config: () => ({ host: 'x' }), queue: (id, by, days, o) => { queuedArgs.push(o.hyperopt.args); return { ok: true, message: 'queued' }; }, backtestState: () => ({ current: null, queued: [] }) };
    const W = { lane: () => lane };
    const t0 = new Date('2026-12-01T10:00:00Z');
    const a = hyperopts.start(root, { ...base, ranges: { markovAlpha: { low: 0.2, high: 0.8 } } }, 'tester', W, t0);
    const b2 = hyperopts.start(root, { ...base, ranges: { markovAlpha: { low: 0.2, high: 0.8 } } }, 'tester', W, new Date('2026-12-01T10:00:01Z'));
    const c2 = hyperopts.start(root, { ...base, ranges: { markovAlpha: { low: 0.3, high: 0.8 } } }, 'tester', W, new Date('2026-12-01T10:00:02Z'));
    const n = hyperopts.start(root, { ...base, newStudy: true }, 'tester', W, new Date('2026-12-01T10:00:03Z'));
    const d0 = hyperopts.start(root, base, 'tester', W, new Date('2026-12-01T10:00:04Z'));
    const k = hyperopts.start(root, { ...base, studyTag: 'n261201100003', ranges: { markovAlpha: { low: 0.2, high: 0.8 } } }, 'tester', W, new Date('2026-12-01T10:00:05Z'));
    ok(hyperopts.readRecord(root, k.id).studyTag === 'n261201100003' && !hyperopts.parse({ ...base, studyTag: 'r0123456789' }).params.studyTag && !hyperopts.parse({ ...base, studyTag: 'n1; rm' }).params.studyTag, 'run again carries a new study on by its tag; no other tag is taken from the form');
    const [ra, rb, rc, rn, rd] = [a, b2, c2, n, d0].map((r) => hyperopts.readRecord(root, r.id));
    ok(a.ok && /^r[0-9a-f]{10}$/.test(ra.studyTag) && ra.studyTag === rb.studyTag && rc.studyTag !== ra.studyTag, `the same ranges share a study, other ranges get another: ${ra.studyTag} ${rc.studyTag}`);
    ok(rn.studyTag === 'n261201100003' && !rn.ranges && !('newStudy' in rn) && rd.studyTag === undefined, `a new study is named after its start, a plain run has none: ${rn.studyTag}`);
    ok(queuedArgs[0].join(' ').endsWith(`--ranges markovAlpha,0.2,0.8 --study-tag ${ra.studyTag}`) && queuedArgs[3].join(' ').endsWith('--study-tag n261201100003') && !queuedArgs[4].includes('--study-tag'), `the tuner gets them: ${queuedArgs[0].join(' ')}`);
    ok(queuedArgs.every((args) => args.every((x) => /^[A-Za-z0-9,._-]+$/.test(x))), 'in characters remote-hyperopt.sh lets through');
    ok(/1 search range changed, in the study of these ranges/.test(a.message) && /in a new study/.test(n.message) && /ranges markovAlpha 0.2..0.8 study r/.test(a.detail), `the message and the audit line say so: ${a.message}`);
    fs.writeFileSync(path.join(root, 'config', 'hyperopts', `${ra.id}.result.json`), JSON.stringify({ studies: { [`lotto_Markov-${ra.studyTag}`]: { status: 'running' }, lotto_Markov: { status: 'done' } } }));
    // a list knob held to some of its values (6 Dec 2026): the tuner's order, its own study, --choices key,count,values
    const li = hyperopts.parse({ tuner: 'deeplearning', game: 'pick3', model: 'lstm_model', aim: 'variety',
      ranges: { lstm_units: { choices: [32, 16] }, bidirectional_lstm_units: { choices: [16, 32, 64, 128, 256] }, dropout: { low: 0.2, high: 0.4 } } });
    ok(li.ok && JSON.stringify(li.params.ranges) === JSON.stringify([{ key: 'dropout', low: 0.2, high: 0.4, defaultLow: 0.1, defaultHigh: 0.5 }, { key: 'lstm_units', choices: [16, 32], defaultChoices: [16, 32, 64, 128, 256] }])
      && hyperopts.argsOf({ ...li.params, studyTag: 'rabc' }).join(' ').endsWith('--ranges dropout,0.2,0.4 --choices lstm_units,2,16,32 --study-tag rabc'), `a list held to two values; a list left whole is not a change: ${JSON.stringify(li.params.ranges)}`);
    const l1 = hyperopts.start(root, { ...base, ranges: { markovBlendMode: { choices: ['log', 'linear'] } } }, 'tester', W, new Date('2026-12-06T10:00:00Z'));
    const l2 = hyperopts.start(root, { ...base, ranges: { markovBlendMode: { choices: ['linear'] } } }, 'tester', W, new Date('2026-12-06T10:00:01Z'));
    const [r1, r2] = [l1, l2].map((x) => hyperopts.readRecord(root, x.id));
    ok(l1.ok && l2.ok && /^r[0-9a-f]{10}$/.test(r1.studyTag) && r1.studyTag !== r2.studyTag && /ranges markovBlendMode linear\/log study r/.test(l1.detail)
      && hyperopts.argsOf(r1).join(' ').endsWith(`--choices markovBlendMode,2,linear,log --study-tag ${r1.studyTag}`), `other kept values, another study: ${l1.detail}`);
    // --- remembered ranges (7 Dec 2026): kept per tuner, row and game by a run that asks for it, the form opens with them ---
    ok(hyperopts.savedRanges(root, 'statistics', 'Markov', 'lotto') === null, 'nothing is remembered before a run asks for it (the runs above did not)');
    const m1 = hyperopts.start(root, { ...base, rememberRanges: true, ranges: { markovAlpha: { low: 0.2, high: 0.8 }, markovBlendMode: { choices: ['log', 'linear'] } } }, 'tester', W, new Date('2026-12-08T10:00:00Z'));
    const svd = hyperopts.savedRanges(root, 'statistics', 'Markov', 'lotto');
    ok(m1.ok && /remembered for this row/.test(m1.message) && / ranges remembered$/.test(m1.detail) && svd && svd.by === 'tester' && svd.at === '2026-12-08T10:00:00.000Z'
      && svd.ranges.map((r) => r.key).join() === 'markovAlpha,markovBlendMode' && svd.ranges[0].low === 0.2 && svd.ranges[1].choices.join() === 'linear,log'
      && !('remember' in hyperopts.readRecord(root, m1.id)), `a run with remember keeps its ranges for the row: ${JSON.stringify(svd)}`);
    ok(hyperopts.savedRanges(root, 'statistics', 'Markov', 'keno') === null && hyperopts.savedRanges(root, 'statistics', 'MarkovBayesian', 'lotto') === null, 'for that row on that game only');
    const m2 = hyperopts.start(root, { ...base, ranges: { markovAlpha: { low: 0.5, high: 0.6 } } }, 'tester', W, new Date('2026-12-08T10:00:01Z'));
    ok(m2.ok && !/remembered/.test(m2.message) && hyperopts.savedRanges(root, 'statistics', 'Markov', 'lotto').ranges[0].low === 0.2, 'a run without remember leaves them as they are');
    const savedFile = path.join(root, 'config', 'searchRanges.json');
    const rawSaved = JSON.parse(fs.readFileSync(savedFile, 'utf-8'));
    rawSaved['statistics/Markov/lotto'].ranges.goneKnob = { low: 1, high: 2 };
    rawSaved['statistics/Markov/lotto'].ranges.markovBlendMode = { choices: ['cubic'] };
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
