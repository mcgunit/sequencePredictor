'use strict';
// The backtests started from the admin pages (backtests.js): the table of rows matches RunBacktest.py's own (read by
// importing it - the script is never run), a start writes its record and queues it, every refusal says why, the list
// reconciles a record with the scheduler, cancel and stop - all on a temp root with a stand-in scheduler; the
// deep-learning rows go to a stand-in GPU worker (workers.js) with their own limits.
//   node test/backtests.test.js
const assert = require('assert');
const fs = require('fs');
const os = require('os');
const path = require('path');
const { execFileSync } = require('child_process');
const bt = require('../backtests');

let checks = 0;
const ok = (cond, msg) => { assert.ok(cond, msg); checks += 1; };

// --- the rows, as RunBacktest.py covers them (imported, not run) ----------------------------------------------------
let py = null;
try {
  py = JSON.parse(execFileSync('python3', ['-c', 'import json, RunBacktest; print(json.dumps(RunBacktest.covered(), sort_keys=True))'],
    { cwd: path.join(__dirname, '..'), encoding: 'utf-8', env: { ...process.env, CUDA_VISIBLE_DEVICES: '-1' } }));
} catch (e) { py = null; }
if (py) {
  const sorted = (o) => JSON.stringify(Object.fromEntries(Object.keys(o).sort().map((k) => [k, [...o[k]].sort()])));
  ok(sorted(py) === sorted(bt.ROWS), `backtests.js ROWS = RunBacktest.covered()`);
  const gpu = JSON.parse(execFileSync('python3', ['-c', 'import json, RunBacktest as r; print(json.dumps([sorted(r.GPU_ROWS), r.GPU_DAYS_DEFAULT, r.GPU_DAYS_MAX]))'],
    { cwd: path.join(__dirname, '..'), encoding: 'utf-8', env: { ...process.env, CUDA_VISIBLE_DEVICES: '-1' } }));
  ok(JSON.stringify(gpu) === JSON.stringify([[...bt.GPU_ROWS].sort(), bt.GPU_DAYS_DEFAULT, bt.GPU_DAYS_MAX]), 'backtests.js GPU rows and limits = RunBacktest\'s');
}
ok(bt.canBacktest('lotto', 'Markov Model') && bt.canBacktest('crypto', 'GARCH Model') && bt.canBacktest('crypto', 'Markov Model'), 'statistical and market rows');
ok(bt.canBacktest('keno', 'CatBoost Model') && !bt.canBacktest('pick3', 'XGBoostMultiLabel Model') && !bt.canBacktest('crypto', 'XGBoost Model'), 'boosting: not multi-label on pick3, none on the markets');
ok(!bt.canBacktest('lotto', 'GARCH Model') && !bt.canBacktest('lotto', 'QuantumVQC Model'), 'no market row on lotto, no quantum row yet');
ok(bt.canBacktest('lotto', 'LSTM Base Model') && bt.canBacktest('pick3', 'GNN Model') && !bt.canBacktest('crypto', 'LSTM Base Model'), 'the DL rows on the lottery games only');
ok(bt.limitsFor('Transformer Model').gpu && bt.limitsFor('Transformer Model').daysDefault === 3 && bt.limitsFor('Transformer Model').daysMax === 1000
  && !bt.limitsFor('Markov Model').gpu && bt.limitsFor('Markov Model').daysMax === 1000, 'the DL rows: GPU, 3 draws by default, no limit of their own');

// --- a stand-in scheduler -----------------------------------------------------------------------------------------
function scheduler() {
  const s = { queued: [], current: null, stopped: [], cancelled: [], refuse: null };
  s.queueBacktest = (id) => { if (s.refuse) return s.refuse; s.queued.push(id); return { ok: true, status: 200, message: `Backtest queued (number ${s.queued.length} in the queue)` }; };
  s.backtestState = () => ({ current: s.current, queued: [...s.queued], budget: 3600, nextSlotSeconds: 7200 });
  s.cancelBacktest = (id) => { s.queued = s.queued.filter((x) => x !== id); s.cancelled.push(id); return { ok: true, status: 200, message: 'Backtest removed from the queue' }; };
  s.stopRun = (runId) => { s.stopped.push(runId); return { ok: true, status: 200, message: 'stopping' }; };
  return s;
}

const root = fs.mkdtempSync(path.join(os.tmpdir(), 'backtests-'));
const jobs = scheduler();
const now = new Date('2026-11-08T21:00:00Z');
const refused = (r, re, msg) => ok(!r.ok && re.test(r.message), `${msg}: ${r.message}`);

let r = bt.start(root, { game: 'lotto', row: 'Markov Model' }, 'alice', jobs, now);
ok(r.ok && r.id === 'lotto-markov-model-20261108210000' && jobs.queued[0] === r.id && /queued/.test(r.message), `start: ${r.message}`);
let rec = bt.readRecord(root, r.id);
ok(rec.days === 90 && rec.values === 'served' && rec.by === 'alice' && rec.status === 'queued' && rec.requestedAt === now.toISOString(), 'the record: the defaults, queued');
refused(bt.start(root, { game: 'lotto', row: 'Markov Model' }, 'alice', jobs, now), /this very second/, 'the same id twice');
refused(bt.start(root, { game: 'lotto', row: 'QuantumVQC Model' }, 'a', jobs, now), /cannot be backtested here yet/, 'a quantum row');
refused(bt.start(root, { game: 'lotto', row: 'LSTM Base Model' }, 'a', jobs, now), /no GPU worker/, 'a DL row without a GPU worker');
refused(bt.start(root, { game: 'pick3', row: 'PoissonMarkov Model' }, 'a', jobs, now), /does not run/, 'a row the game does not run');
refused(bt.start(root, { game: 'lotto', row: 'Markov Model', days: 0 }, 'a', jobs, now), /1 to 1000/, 'days too few');
refused(bt.start(root, { game: 'lotto', row: 'Markov Model', days: 2.5 }, 'a', jobs, now), /whole number/, 'days not whole');
refused(bt.start(root, { game: 'lotto', row: 'Markov Model', values: 'manual' }, 'a', jobs, now), /served .* or tuned/, 'values');
refused(bt.start(root, { game: 'lotto', row: 'Markov Model' }, 'a', null, now), /not available/, 'no scheduler');
jobs.refuse = { ok: false, status: 409, message: 'the schedule is disabled' };
const later = new Date('2026-11-08T21:00:05Z');
refused(bt.start(root, { game: 'keno', row: 'XGBoost Model', days: 30, values: 'tuned' }, 'b', jobs, later), /disabled/, 'refused by the scheduler');
ok(!bt.readRecord(root, 'keno-xgboost-model-20261108210005'), 'a refused start leaves no record');
// a record written before 16 Dec 2026 with Python's -Infinity or NaN (a deep-learning backtest without a scored draw) is read, the value as null
fs.writeFileSync(path.join(root, bt.DIR, 'pick3-old-20261215172247.json'), '{\n "id": "pick3-old-20261215172247",\n "result": {\n  "score": null,\n  "tuning": {\n   "score": -Infinity,\n   "x": NaN,\n   "note": "Infinity: not a number here"\n  }\n }\n}\n');
{
  const old = bt.readRecord(root, 'pick3-old-20261215172247');
  ok(old && old.result.tuning.score === null && old.result.tuning.x === null && old.result.tuning.note === 'Infinity: not a number here', 'a record with -Infinity or NaN is read, not lost; text is left alone');
  fs.unlinkSync(path.join(root, bt.DIR, 'pick3-old-20261215172247.json'));
}
jobs.refuse = null;
const r2 = bt.start(root, { game: 'keno', row: 'XGBoost Model', days: 30, values: 'tuned' }, 'b', jobs, later);
ok(r2.ok && bt.readRecord(root, r2.id).values === 'tuned', 'a second backtest, tuned values');
ok(bt.readRecord(root, '../etc/passwd') === null && bt.readRecord(root, 'a b') === null, 'ids are names, never paths');

// --- the list: newest first, queue places, a result summarised, a lost run shown as ended --------------------------
let list = bt.list(root, jobs.backtestState());
ok(list.backtests.length === 2 && list.backtests[0].id === r2.id && list.backtests[0].place === 2 && list.backtests[1].place === 1, 'newest first, with queue places');
ok(list.rows['Markov Model'].includes('lotto') && list.daysDefault === 90 && list.scheduler.budget === 3600, 'the rows and the scheduler for the page');
bt.writeRecord(root, { ...bt.readRecord(root, r.id), status: 'done', result: { score: 0.84, tuning: { kind: 'hits' }, days: [{ date: '2026-11-04', hits: 1 }], values: { markovAlpha: 0.5 }, lockboxWithheld: 19 } });
jobs.queued = jobs.queued.filter((x) => x !== r.id);
list = bt.list(root, jobs.backtestState());
const done = list.backtests.find((b) => b.id === r.id);
ok(done.result.dayCount === 1 && done.result.days === undefined && done.result.values === undefined && done.result.score === 0.84, 'the list summarises a result (no day lines)');
const full = bt.viewOf(bt.readRecord(root, r.id), jobs.backtestState(), { full: true });
ok(full.result.days.length === 1 && full.result.values.markovAlpha === 0.5, 'the detail keeps every day');
// 8 Dec 2026: only the row's own manual values, and what a deep-learning backtest's hits count
ok(full.result.hitsUnit === 'hits' && done.result.hitsUnit === 'hits', 'lotto: hits are matching numbers');
const own = bt.viewOf({ id: 'x', game: 'pick3', row: 'GNN Model', manual: [{ key: 'gnn_gcnUnits', value: 32 }, { key: 'lstm_units', value: 16 }],
  result: { score: 0, tuning: {}, days: [], values: { gnn_gcnUnits: 32, gnn_dropout: 0.5 } } }, null);
ok(own.manual.length === 1 && own.manual[0].key === 'gnn_gcnUnits' && own.result.hitsUnit === 'eur', "a finished backtest lists the row's own manual values; pick3 hits are euro");
ok(bt.viewOf({ id: 'y', game: 'keno', row: 'GNN Model', status: 'running', manual: [{ key: 'lstm_units', value: 16 }] }, null).manual.length === 1
  && bt.viewOf({ id: 'z', game: 'jokerplus', row: 'GNN Model', result: { tuning: {}, days: [] } }, null).result.hitsUnit === 'eur', 'without a result the list stands as written; Joker+ is euro');
bt.writeRecord(root, { ...bt.readRecord(root, r2.id), status: 'running' });
jobs.queued = [];
const lost = bt.list(root, jobs.backtestState()).backtests.find((b) => b.id === r2.id);
ok(lost.status === 'ended' && /without writing a result/.test(lost.error), 'running in the record, not in the scheduler: ended');
jobs.current = { id: r2.id, runId: 'backtest-2026' };
ok(bt.list(root, jobs.backtestState()).backtests.find((b) => b.id === r2.id).runId === 'backtest-2026', 'the running one carries its run id (for Stop)');

// --- cancel and stop ------------------------------------------------------------------------------------------------
r = bt.cancel(root, r2.id, 'carol', jobs);
ok(r.ok && jobs.stopped[0] === 'backtest-2026' && /stopping/i.test(r.message), 'stop the running backtest');
jobs.current = null;
const r3 = bt.start(root, { game: 'eurodreams', row: 'LaplaceMonteCarlo Model', days: 10 }, 'c', jobs, new Date('2026-11-08T22:00:00Z'));
r = bt.cancel(root, r3.id, 'carol', jobs);
ok(r.ok && jobs.cancelled.includes(r3.id) && bt.readRecord(root, r3.id).status === 'cancelled' && /carol/.test(bt.readRecord(root, r3.id).error), 'cancel a queued one');
refused(bt.cancel(root, r3.id, 'carol', jobs), /cancelled, not queued/, 'cancel twice');
ok(bt.cancel(root, 'nope', 'x', jobs).status === 404, 'cancel an unknown one: 404');

// --- delete (14 Nov 2026): refused while queued or running, else the record goes --------------------------------
const r4 = bt.start(root, { game: 'eurodreams', row: 'LaplaceMonteCarlo Model', days: 10 }, 'c', jobs, new Date('2026-11-08T22:00:05Z'));
refused(bt.remove(root, r4.id, 'carol', jobs), /queued: cancel it first/, 'delete a queued one');
jobs.queued = jobs.queued.filter((x) => x !== r4.id);
jobs.current = { id: r4.id, runId: 'backtest-del' };
refused(bt.remove(root, r4.id, 'carol', jobs), /running: stop it first/, 'delete the running one');
jobs.current = null;
r = bt.remove(root, r3.id, 'carol', jobs);
ok(r.ok && !bt.readRecord(root, r3.id) && bt.readRecord(root, r4.id) && !bt.list(root, jobs.backtestState()).backtests.some((b) => b.id === r3.id), 'a cancelled one is deleted, the others stay');
ok(bt.remove(root, r3.id, 'carol', jobs).status === 404 && bt.remove(root, '../users', 'carol', jobs).status === 404, 'delete an unknown one, or a path: 404');
ok(bt.remove(root, r4.id, 'carol', jobs).ok, 'ended without the scheduler knowing it: deleted');

// --- the deep-learning rows: the GPU worker's queue -----------------------------------------------------------------
function gpuWorker(host = '10.0.0.9', configured = true) {
  const w = { queued: [], current: null, stopped: [], cancelled: [], days: {} };
  w.config = () => (configured ? { host: `root@${host}` } : null);
  w.queue = (id, by, days) => { w.queued.push(id); w.days[id] = days; return { ok: true, status: 200, message: `Backtest queued for the GPU worker (number ${w.queued.length})` }; };
  w.backtestState = () => ({ current: w.current, queued: [...w.queued], configured, host });
  w.cancel = (id) => { w.queued = w.queued.filter((x) => x !== id); w.cancelled.push(id); return { ok: true, status: 200, message: 'Backtest removed from the queue' }; };
  // as workers.js (lane.stopRun): a run that has not reported its PID yet cannot be stopped (18 Dec 2026)
  w.stopRun = (runId) => {
    if (!w.current || w.current.runId !== runId) return { ok: false, status: 409, message: 'that run is no longer running' };
    if (!w.current.pid) return { ok: false, status: 409, message: 'that backtest has not reported its PID yet' };
    w.stopped.push(runId);
    return { ok: true, status: 200, message: 'Backtest stopping' };
  };
  return w;
}
const gw = gpuWorker();
const noCpu = gpuWorker('10.0.0.8', false);
const W = { lane: (k) => (k === 'gpu' ? gw : noCpu) };
const t9 = new Date('2026-11-10T09:00:00Z');
const g1 = bt.start(root, { game: 'keno', row: 'GNN Model' }, 'dora', jobs, t9, W);
ok(g1.ok && gw.queued[0] === g1.id && gw.days[g1.id] === 3 && !jobs.queued.includes(g1.id) && /GPU worker/.test(g1.message), `a DL row goes to the GPU worker with 3 draws: ${g1.message}`);
ok(bt.readRecord(root, g1.id).days === 3, 'its record: 3 draws');
refused(bt.start(root, { game: 'keno', row: 'GNN Model', days: 1001 }, 'dora', jobs, new Date('2026-11-10T09:00:01Z'), W), /1 to 1000/, 'a DL row: the limit of every row (12 Dec 2026: no 30 of its own)');
refused(bt.start(root, { game: 'crypto', row: 'LSTM Base Model' }, 'dora', jobs, new Date('2026-11-10T09:00:02Z'), W), /lottery games/, 'a DL row on a market');
const g2 = bt.start(root, { game: 'lotto', row: 'LSTM Base Model', days: 60, values: 'tuned' }, 'dora', jobs, new Date('2026-11-10T09:00:03Z'), W);
ok(g2.ok && gw.days[g2.id] === 60 && !bt.readRecord(root, g2.id).reference, '60 draws allowed; no reference without a tried value');
list = bt.list(root, jobs.backtestState(), gw.backtestState());
const lg1 = list.backtests.find((b) => b.id === g1.id);
ok(lg1.worker === 'gpu' && lg1.place === 1 && list.backtests.find((b) => b.id === g2.id).place === 2, 'the GPU queue places, worker gpu');
ok(list.gpu.configured && list.gpu.host === '10.0.0.9' && list.gpu.queued === 2 && list.limits['GNN Model'].daysMax === 1000, 'the list carries the GPU worker and the limits');
ok(bt.list(root, jobs.backtestState(), null).backtests.find((b) => b.id === g1.id).status === 'queued' && !bt.list(root, null, null).gpu.configured, 'no GPU worker state: shown as recorded, not configured');
gw.current = { id: g1.id, runId: 'gpu-backtest-1' };
gw.queued = gw.queued.filter((x) => x !== g1.id);
ok(bt.list(root, jobs.backtestState(), gw.backtestState()).backtests.find((b) => b.id === g1.id).runId === 'gpu-backtest-1', 'the running GPU one carries its run id');
refused(bt.cancel(root, g1.id, 'erin', jobs, W), /has not reported its PID yet/, 'Stop before the run reported its PID: the worker\'s refusal is passed on');
gw.current = { ...gw.current, pid: 4242 };
r = bt.cancel(root, g1.id, 'erin', jobs, W);
ok(r.ok && gw.stopped[0] === 'gpu-backtest-1' && jobs.stopped.length === 1, 'Stop goes to the GPU worker, not the scheduler');
r = bt.cancel(root, g2.id, 'erin', jobs, W);
ok(r.ok && gw.cancelled.includes(g2.id) && bt.readRecord(root, g2.id).status === 'cancelled', 'cancel a queued GPU one');
ok(bt.cancel(root, g2.id, 'erin', jobs, null).status === 503 || !bt.cancel(root, g2.id, 'erin', jobs, null).ok, 'no GPU worker: cannot cancel there');

// --- with a CPU worker (the DL360): the other rows go there, not to the scheduler -----------------------------------
const cw = gpuWorker('10.0.0.8', true);
const W2 = { lane: (k) => (k === 'gpu' ? gw : cw) };
const before = jobs.queued.length;
const c1 = bt.start(root, { game: 'lotto', row: 'Markov Model' }, 'finn', jobs, new Date('2026-11-10T10:00:00Z'), W2);
ok(c1.ok && cw.queued[0] === c1.id && cw.days[c1.id] === 90 && jobs.queued.length === before && /GPU worker|queued/.test(c1.message), `a statistical row goes to the CPU worker with 90 draws: ${c1.message}`);
ok(bt.readRecord(root, c1.id).worker === 'cpu', 'its record keeps its lane');
list = bt.list(root, jobs.backtestState(), gw.backtestState(), cw.backtestState());
ok(list.backtests.find((b) => b.id === c1.id).worker === 'cpu' && list.backtests.find((b) => b.id === c1.id).place === 1 && list.cpu.configured && list.cpu.queued === 1, 'listed in the CPU lane with its place');
r = bt.cancel(root, c1.id, 'finn', jobs, W2);
ok(r.ok && cw.cancelled.includes(c1.id), 'cancelled in the CPU lane');
const s1 = bt.start(root, { game: 'lotto', row: 'Markov Model' }, 'finn', jobs, new Date('2026-11-10T10:00:01Z'), W);
ok(s1.ok && jobs.queued.includes(s1.id) && bt.readRecord(root, s1.id).worker === 'server', 'no CPU worker: the scheduler, as before');

fs.rmSync(root, { recursive: true, force: true });
// --- try settings (1 Dec 2026): tried values for one backtest, served afterwards on request ----------------------------
{
  const troot = fs.mkdtempSync(path.join(os.tmpdir(), 'backtests-tried-'));
  fs.writeFileSync(path.join(troot, 'bestParams_lotto.json'), JSON.stringify({ markovAlpha: 0.5, markovOrder: 2, markovBlendMode: 'log', xgBoostEstimators: 100 }));
  const tjobs = scheduler();
  const at = new Date('2026-12-01T10:00:00Z');
  const tryIt = (tried, row = 'Markov Model') => bt.start(troot, { game: 'lotto', row, tried }, 'dana', tjobs, at);
  refused(tryIt([1]), /table of settings/, 'tried is a table');
  refused(tryIt({ nope: 1 }), /not a setting|not in bestParams/, 'an unknown setting');
  refused(tryIt({ xgBoostEstimators: 50 }), /not a setting of Markov Model/, "another model's setting");
  refused(tryIt({ markovOrder: 1.5 }), /whole number/, 'a wrong kind of value');
  refused(tryIt({ markovBlendMode: 3 }), /word/, 'a number for a word');
  refused(tryIt({ 'sampleTemperatures/Markov Model': 2 }), /temperature/, 'a sampled temperature');
  ok(tjobs.queued.length === 0 && bt.triedOf(troot, 'lotto', 'Markov Model', {}).tried === null, 'nothing queued by a refused try; an empty table is no try');
  const t1 = tryIt({ markovOrder: 3, markovAlpha: 0.25 });
  ok(t1.ok && /trying 2 other values/.test(t1.message) && /markovAlpha=0.25 markovOrder=3/.test(t1.detail), `a try: ${t1.message}`);
  const trec = bt.readRecord(troot, t1.id);
  ok(JSON.stringify(trec.tried) === JSON.stringify({ markovAlpha: 0.25, markovOrder: 3 }) && trec.values === 'served', 'the record keeps the tried values, over the served ones');
  ok(!fs.existsSync(path.join(troot, 'config', 'paramOverrides.json')), 'a try serves nothing');
  refused(bt.serve(troot, t1.id, 'dana', at), /only a finished one/, 'serve a queued try');
  const plain = bt.start(troot, { game: 'lotto', row: 'Markov Model' }, 'dana', tjobs, new Date('2026-12-01T10:00:01Z'));
  bt.writeRecord(troot, { ...bt.readRecord(troot, plain.id), status: 'done' });
  refused(bt.serve(troot, plain.id, 'dana', at), /nothing to serve/, 'serve a backtest without tried values');
  ok(bt.serve(troot, 'nope', 'dana', at).status === 404, 'serve an unknown one: 404');
  // a finished record holds the tried values as RunBacktest.py rewrote them, [{key, value, served}] - serve reads
  // that form (until 3 Dec 2026 it read only the request's, and refused every finished try: "0 is not a setting")
  const asRun = JSON.parse(execFileSync('python3', ['-c', `import json, RunBacktest as r; print(json.dumps(r.with_tried({"markovAlpha": 0.6, "markovOrder": 1}, ${JSON.stringify(trec.tried)})[1]))`],
    { cwd: path.join(__dirname, '..'), env: { ...process.env, PYTHONDONTWRITEBYTECODE: '1' } }).toString());
  ok(Array.isArray(asRun) && asRun.length === 2 && asRun[0].key === 'markovAlpha' && asRun[0].served === 0.6, 'the script stores the tried values as lines');
  ok(JSON.stringify(bt.triedTable(asRun)) === JSON.stringify(trec.tried) && JSON.stringify(bt.triedTable(trec.tried)) === JSON.stringify(trec.tried)
    && JSON.stringify(bt.triedTable(null)) === '{}' && JSON.stringify(bt.triedTable([null, { key: 3 }])) === '{}', 'both forms read as {setting: value}');
  bt.writeRecord(troot, { ...trec, status: 'done', tried: asRun });
  const sv = bt.serve(troot, t1.id, 'erin', at);
  const over = JSON.parse(fs.readFileSync(path.join(troot, 'config', 'paramOverrides.json'), 'utf-8')).games.lotto.overrides;
  ok(sv.ok && /2 values are now served/.test(sv.message) && over.markovOrder.value === 3 && over.markovAlpha.value === 0.25
    && over.markovOrder.by === 'erin' && over.markovOrder.note === `tried in backtest ${t1.id}`, `served as manual values: ${sv.message}`);
  // the gate's aim beside its scores: a variety gate is not on a backtest's scale; an old record gets it from the file
  fs.writeFileSync(path.join(troot, 'bestParams_pick3.json'), JSON.stringify({ tuningGate: { 'LSTM Base Model': { date: 'd1', aim: 'variety' } } }));
  const gv = (gate) => bt.withGateAim(troot, { game: 'pick3', row: 'LSTM Base Model', result: { gate } }).result.gate;
  ok(gv({ date: 'd1', incumbent: 0.7 }).aim === 'variety' && gv({ date: 'd0', incumbent: 0.7 }).aim === null && gv({ date: 'd1', aim: 'skill' }).aim === 'skill'
    && bt.withGateAim(troot, { game: 'pick3', row: 'x', result: {} }).result.gate === undefined, 'the gate record\'s aim, when it is the same gate record');
  // a boosting gate beside a backtest (28 Dec 2026): only with as many draws to a fit and the same ticket; a record from
  // before then fitted every 7 draws over any window, the gate every 18 of its 90
  const fit = (result, row = 'LightGBM Model') => bt.withGateAim(troot, { game: 'lotto', row, result: { ...result, gate: { date: 'd1', windowDays: 90, incumbent: 1, aim: null, ...result.gate } } }).result.gate.sameFit;
  ok(fit({ refitEvery: 18, ticket: 'inclusion', gate: { refitEvery: 18, ticket: 'inclusion' } }) === true && fit({ gate: {} }) === false
    && fit({ refitEvery: 18, ticket: 'inclusion', gate: {} }) === false && fit({ refitEvery: 18, ticket: null, gate: {} }) === true
    && fit({ refitEvery: 7, gate: { refitEvery: 18 } }) === false && fit({ gate: {} }, 'Markov Model') === true, 'the gate beside a boosting backtest is of the same fits and ticket');
  ok(bt.readRecord(troot, t1.id).servedBy === 'erin' && bt.readRecord(troot, t1.id).servedAt === at.toISOString(), 'the record says who served it and when');
  if (py) {
    const out = JSON.parse(execFileSync('python3', ['-c', 'import json, RunBacktest as r; print(json.dumps([r.with_tried({"a": 1, "b": 2}, {"b": 3, "c": 4}), r.with_tried({"a": 1}, None)]))'],
      { cwd: path.join(__dirname, '..'), encoding: 'utf-8', env: { ...process.env, CUDA_VISIBLE_DEVICES: '-1' } }).trim().split('\n').pop());
    ok(JSON.stringify(out[0][0]) === JSON.stringify({ a: 1, b: 3, c: 4 }) && JSON.stringify(out[0][1]) === JSON.stringify([{ key: 'b', value: 3, served: 2 }, { key: 'c', value: 4, served: null }])
      && JSON.stringify(out[1]) === JSON.stringify([{ a: 1 }, []]), 'RunBacktest.with_tried: the tried values over the served ones, each with what was served');
  }
  fs.rmSync(troot, { recursive: true, force: true });
}

// --- the reference of a deep-learning try (12 Dec 2026): the served values on the same draws ------------------------
{
  const rroot = fs.mkdtempSync(path.join(os.tmpdir(), 'backtests-ref-'));
  fs.writeFileSync(path.join(rroot, 'bestParams_pick3.json'), JSON.stringify({ lstm_units: 64, dropout: 0.4 }));
  fs.mkdirSync(path.join(rroot, 'data', 'trainingData', 'pick3'), { recursive: true });
  const csv = path.join(rroot, 'data', 'trainingData', 'pick3', 'pick3-gamedata-NL-2026.csv');
  fs.writeFileSync(csv, 'x');
  fs.utimesSync(csv, new Date('2026-12-12T06:00:00Z'), new Date('2026-12-12T06:00:00Z'));
  const rg = gpuWorker();
  const RW = { lane: (k) => (k === 'gpu' ? rg : noCpu) };
  const tryAt = (iso, tried, days = 60) => bt.start(rroot, { game: 'pick3', row: 'LSTM Base Model', days, tried }, 'dana', jobs, new Date(iso), RW);
  const a1 = tryAt('2026-12-12T10:00:00Z', { lstm_units: 16 });
  const ref1 = `${a1.id}-ref`;
  ok(a1.ok && a1.reference === ref1 && JSON.stringify(rg.queued) === JSON.stringify([ref1, a1.id]) && rg.days[ref1] === 60 && /backtested first/.test(a1.message),
    `a try queues its reference in front of it: ${a1.message}`);
  const refRec = bt.readRecord(rroot, ref1);
  ok(refRec.values === 'served' && refRec.tried === undefined && refRec.referenceFor === a1.id && bt.readRecord(rroot, a1.id).reference === ref1, 'the reference: the served values, the same draws');
  const a2 = tryAt('2026-12-12T10:00:01Z', { lstm_units: 32 });
  ok(a2.ok && a2.reference === ref1 && rg.queued.length === 3 && /read against/.test(a2.message), 'a second try of the same draws shares the waiting reference');
  ok(tryAt('2026-12-12T10:00:02Z', { lstm_units: 32 }, 30).reference !== ref1 && rg.queued.length === 5, 'another number of draws: a reference of its own');
  const lines = (ex) => ex.map((e, i) => ({ date: `2026-12-${String(i + 1).padStart(2, '0')}`, hits: null, excess: e, verdict: 'counts-only', sameTicket: 0.5 }));
  const tuning = { kind: 'skill_vs_counts', distinct_tickets: 6, tickets: 3, draws_same_ticket: 0.33, same_ticket_mean: 0.5, input_blind: false, val_loss_mean: 2.3 };
  const finish = (id, ex, values, extra = {}) => bt.writeRecord(rroot, { ...bt.readRecord(rroot, id), status: 'done', startedAt: '2026-12-12T10:05:00+00:00',
    result: { score: 0, tuning, days: lines(ex), values, fromDefault: ['windowSize'], lockboxWithheld: 0 }, ...extra });
  const pending = bt.viewOf(bt.readRecord(rroot, a1.id), rg.backtestState(), { root: rroot }).reference;
  ok(pending.id === ref1 && pending.status === 'queued' && !pending.comparable && pending.why === null, 'while the reference waits: named, not compared');
  finish(ref1, [0.002, 0.001, 0.003], { lstm_units: 64, dropout: 0.4, windowSize: 16 });
  finish(a1.id, [0.001, 0.001, 0.001], { lstm_units: 16, dropout: 0.4, windowSize: 16 }, { tried: [{ key: 'lstm_units', value: 16, served: 64 }] });
  rg.queued = [];
  const cmp = bt.viewOf(bt.readRecord(rroot, a1.id), rg.backtestState(), { full: true, root: rroot }).reference;
  ok(cmp.comparable && cmp.diff.n === 3 && Math.abs(cmp.diff.mean - 0.001) < 1e-12 && cmp.diff.se > 0 && cmp.tuning.distinct_tickets === 6 && cmp.tuning.val_loss_mean === undefined
    && cmp.days.length === 3, 'compared draw by draw: the try minus the served values, above 0 = better');
  ok(bt.list(rroot, null, rg.backtestState()).backtests.find((b) => b.id === a1.id).reference.days === undefined, 'the list carries the comparison without the day lines');
  const a3 = tryAt('2026-12-12T12:00:00Z', { lstm_units: 8 });
  ok(a3.reference === ref1 && rg.queued.length === 1, 'a finished reference on the same data and served values is used again');
  // a new draw, or other served values: the finished run no longer stands for them
  fs.utimesSync(csv, new Date('2026-12-13T06:00:00Z'), new Date('2026-12-13T06:00:00Z'));
  ok(!bt.findReference(rroot, 'pick3', 'LSTM Base Model', 60), 'a draw came in since: no reference');
  fs.utimesSync(csv, new Date('2026-12-12T06:00:00Z'), new Date('2026-12-12T06:00:00Z'));
  ok(bt.findReference(rroot, 'pick3', 'LSTM Base Model', 60).id === ref1, 'the same data: found');
  fs.writeFileSync(path.join(rroot, 'bestParams_pick3.json'), JSON.stringify({ lstm_units: 64, dropout: 0.2 }));
  ok(!bt.findReference(rroot, 'pick3', 'LSTM Base Model', 60), 'the served values changed: no reference');
  fs.writeFileSync(path.join(rroot, 'bestParams_pick3.json'), JSON.stringify({ lstm_units: 64, dropout: 0.4, windowSize: 16 }));
  ok(!bt.findReference(rroot, 'pick3', 'LSTM Base Model', 60), 'a value it took from the code default is in the file now: no reference');
  // the tickets (17 Dec 2026): a try without a loss score - validation share 0 - is set beside its reference on what
  // the tickets did, per draw where the day lines hold it, on the totals where they do not
  {
    const vals = { lstm_units: 16, dropout: 0.4, windowSize: 16 };
    const refVals = { ...vals, lstm_units: 64 };
    const tried = { tried: [{ key: 'lstm_units', value: 16, served: 64 }] };
    const put = (id, days, tune, values, extra = {}) => bt.writeRecord(rroot, { ...bt.readRecord(rroot, id), status: 'done', startedAt: '2026-12-12T10:05:00+00:00',
      result: { score: null, tuning: { kind: 'skill_vs_counts', ...tune }, days, values, fromDefault: ['windowSize'], lockboxWithheld: 0 }, ...extra });
    const booked = (profits, excess = null) => profits.map((p, i) => ({ date: `2026-12-${String(i + 1).padStart(2, '0')}`, hits: p === null ? null : 1, numbers: p === null ? undefined : 3,
      ...(p === null ? {} : { profit: p, ticket: [1, 2, 3], result: [3, 4, 5] }), excess: excess ? excess[i] : null, verdict: 'unchecked', sameTicket: null }));
    const ref = () => bt.viewOf(bt.readRecord(rroot, a1.id), rg.backtestState(), { full: true, root: rroot }).reference;
    put(ref1, booked([-4, -4, 76, null]), { hits: 68, hits_draws: 3, matched: 3, numbers: 9 }, refVals);
    put(a1.id, booked([-4, 46, -4, -4]), { hits: 34, hits_draws: 4, matched: 4, numbers: 12 }, vals, tried);
    const k = ref().book;
    ok(!ref().comparable && ref().diff === undefined && ref().why === null && k.unit === 'eur' && k.draws === 3 && k.mine === 38 && k.theirs === 68
      && k.diff.n === 3 && Math.abs(k.diff.mean + 10) < 1e-9 && k.diff.se > 0 && JSON.stringify(k.matched) === JSON.stringify({ mine: 4, mineOf: 12, theirs: 3, theirsOf: 9 }),
    `no loss in either run: the tickets' profit per draw, over the draws both booked (${JSON.stringify(k)})`);
    ok(bt.list(rroot, null, rg.backtestState()).backtests.find((b) => b.id === a1.id).reference.book.diff.n === 3, 'the list carries the tickets\' comparison too');
    // a loss in both runs: both readings, each under its own name
    put(ref1, booked([-4, -4, 76], [0.002, 0.001, 0.003]), {}, refVals);
    put(a1.id, booked([-4, 46, -4], [0.001, 0.001, 0.001]), {}, vals, tried);
    ok(ref().comparable && Math.abs(ref().diff.mean - 0.001) < 1e-12 && ref().book.diff.n === 3 && ref().book.matched === null, 'a loss and tickets in both: the two differences side by side');
    // records from before the day lines held a figure: one total each, no difference per draw
    const old = (n) => Array.from({ length: n }, (_, i) => ({ date: `2026-12-${String(i + 1).padStart(2, '0')}`, hits: null, excess: null, verdict: 'unchecked', sameTicket: null }));
    put(ref1, old(3), { hits: -113, hits_draws: 2 }, refVals);
    put(a1.id, old(3), { hits: -29, hits_draws: 2 }, vals, tried);
    ok(JSON.stringify(ref().book) === JSON.stringify({ unit: 'eur', mine: -29, theirs: -113, draws: 2, diff: null, matched: null }) && ref().why === null, 'totals only: side by side, no difference per draw');
    put(a1.id, old(3), { hits: -29, hits_draws: 1 }, vals, tried);
    ok(ref().book === undefined && /do not hold their tickets' results in the same form/.test(ref().why), 'totals over another number of draws: nothing to compare, said so');
    put(ref1, old(3), {}, refVals);
    put(a1.id, old(3), {}, vals, tried);
    ok(ref().book === undefined && /no draw was scored or checked/.test(ref().why), 'no figure at all on either record: said so');
    // a record with figures per draw against an older one: the totals pair ticket and draw differently, never side by side
    put(ref1, old(3), { hits: -113, hits_draws: 3 }, refVals);
    put(a1.id, booked([-4, 46, -4]), { hits: 38, hits_draws: 3, hits_pairing: 'same draw' }, vals, tried);
    ok(ref().book === undefined && /same form/.test(ref().why), 'a total of each ticket on its own draw is not set beside one of each ticket a draw late');
    // tickets on both records, but not the same draws or other values than the tried one: no comparison of any kind
    put(ref1, booked([-4, -4, 76]), { hits: 68, hits_draws: 3, hits_pairing: 'same draw' }, refVals);
    put(a1.id, booked([-4, 46]), { hits: 42, hits_draws: 2, hits_pairing: 'same draw' }, vals, tried);
    ok(ref().book === undefined && !ref().comparable && /not the same draws/.test(ref().why), 'not the same draws: the tickets are not compared either');
    put(a1.id, booked([-4, 46, -4]), { hits: 38, hits_draws: 3, hits_pairing: 'same draw' }, { ...vals, dropout: 0.2 }, tried);
    ok(ref().book === undefined && /served values changed/.test(ref().why), 'another value than the tried one differs: the tickets are not compared either');
    // a game without payouts is read on the numbers matched; so is a paying game whose tickets held no bet
    const counted = (hits) => hits.map((h, i) => ({ date: `2026-12-${String(i + 1).padStart(2, '0')}`, hits: h, numbers: 6, ticket: [1, 2, 3, 4, 5, 6], result: [1, 2, 3, 7, 8, 9], excess: null, verdict: 'unchecked', sameTicket: null }));
    const pair = (game, mine, theirs) => {
      const base = { game, row: 'LSTM Base Model', days: 3, values: 'served', status: 'done', worker: 'gpu', requestedAt: '2026-12-12T10:00:00Z' };
      const res = (days, values) => ({ score: null, tuning: { kind: 'skill_vs_counts', matched: days.reduce((x, d) => x + d.hits, 0), numbers: 18 }, days, values, fromDefault: [], lockboxWithheld: 0 });
      bt.writeRecord(rroot, { ...base, id: `${game}-r`, result: res(counted(theirs), { lstm_units: 64 }) });
      bt.writeRecord(rroot, { ...base, id: `${game}-t`, reference: `${game}-r`, tried: [{ key: 'lstm_units', value: 16, served: 64 }], result: res(counted(mine), { lstm_units: 16 }) });
      return bt.referenceOf(rroot, bt.readRecord(rroot, `${game}-t`), null, false).book;
    };
    const lk = pair('lotto', [1, 3, 2], [1, 1, 1]);
    ok(lk.unit === 'hits' && lk.mine === 6 && lk.theirs === 3 && lk.diff.n === 3 && Math.abs(lk.diff.mean - 1) < 1e-12 && lk.matched.mineOf === 18, `a game without payouts: the numbers matched per draw (${JSON.stringify(lk)})`);
    ok(pair('keno', [5, 6, 4], [5, 5, 5]).unit === 'hits', 'keno tickets without a bet: read on the numbers matched');
    ['lotto-r', 'lotto-t', 'keno-r', 'keno-t'].forEach((id) => fs.unlinkSync(path.join(rroot, 'config', 'backtests', `${id}.json`)));
  }
  // the record a deep-learning backtest writes (RunBacktest.deep_learning_result): each ticket against its own draw
  if (py) {
    const code = `
import json
from datetime import datetime
import RunBacktest as r
from src.Helpers import Helpers
from src import Lockbox
day = lambda t: [{"name": "M", "predictions": [t]}]
hist = [(datetime(2026, 12, 10 + i), res) for i, res in enumerate([[1, 2, 3], [3, 2, 1], [9, 9, 9], [4, 5, 6]])]
tickets = [day([1, 2, 3]), day([7, 8, 0]), None, day([4, 5, 6])]
res = lambda pairing="same draw": (-11.0, float("inf"), [None] * 4, [None] * 4, ["unchecked"] * 4, {"sameTickets": [None] * 4, "tickets": tickets, **({"hitsPairing": pairing} if pairing else {})})
h = Helpers()
a = r.deep_learning_result("pick3", res(), hist, None, 0.0, h)
b = r.deep_learning_result("pick3", res(), hist, Lockbox.parse({"from": "2026-12-10", "to": "2026-12-10"}), 0.0, h)
c = r.deep_learning_result("pick3", res(), hist[1:], None, 0.0, h)
d = r.deep_learning_result("pick3", res(None), hist[1:], None, 0.0, h)
e = r.deep_learning_result("pick3", res(), hist[1:], Lockbox.parse({"from": "2026-12-10", "to": "2026-12-10"}), 0.0, h)
full = lambda extra: (-11.0, float("inf"), [None] * 4, [None] * 4, ["unchecked"] * 4, {"sameTickets": [None] * 4, "tickets": [day([1, 2, 3])] * 4, **extra})
f = r.deep_learning_result("pick3", full({}), hist[1:], None, 0.0, h)
g = r.deep_learning_result("pick3", full({"hitsPairing": "same draw", "dates": ["2026-12-09", "2026-12-10", "2026-12-11", "2026-12-12"]}), hist, None, 0.0, h)
k = r.deep_learning_result("pick3", full({"hitsPairing": "same draw", "dates": ["2026-12-10", "2026-12-11", "2026-12-12", "2026-12-13"]}), hist, None, 0.0, h)
w = r.deep_learning_result("pick3", res(), hist, None, 0.2, h)
print(json.dumps(r.json_safe([a, b, c, d, e, f, g, k, w])))`;
    const [a, b, c, d, e, f, g, k, w] = JSON.parse(execFileSync('python3', ['-c', code], { cwd: path.join(__dirname, '..'), encoding: 'utf-8', env: { ...process.env, CUDA_VISIBLE_DEVICES: '-1', PYTHONDONTWRITEBYTECODE: '1' } }).trim().split('\n').pop());
    ok(a[2] === 0 && a[3] === 4 && a[1].length === 4 && a[1][0].profit === 676 && a[1][0].hits === 3 && a[1][0].numbers === 3 && JSON.stringify(a[1][0].ticket) === '[1,2,3]'
      && JSON.stringify(a[1][0].result) === '[1,2,3]' && a[1][1].profit === -4 && a[1][1].hits === 0 && a[1][2].hits === null && a[1][2].ticket === undefined && a[1][3].profit === 676,
    'the day lines: the ticket of a draw\'s retrain against that draw, no figure without a ticket');
    ok(a[0].hits === 1348 && a[0].hits_draws === 3 && a[0].matched === 6 && a[0].numbers === 9 && a[0].hits_pairing === 'same draw' && a[0].hits_tuner === undefined && a[0].score === null
      && a[0].matched_chance > 2 && a[0].matched_chance < 3 && a[0].matched_p > 0 && a[0].matched_p < 0.05, `the totals, and what fair draws give these tickets (${a[0].matched_chance}, p ${a[0].matched_p})`);
    ok(b[2] === 1 && b[1].length === 3 && b[1][0].date === '2026-12-11' && b[0].hits === 672 && b[0].hits_draws === 2, 'a lockbox draw: left out of the lines and of the totals');
    ok(/every draw is trained on/.test(a[0].lockbox) && !/20%/.test(a[0].lockbox), 'the lockbox note of a run without validation draws speaks of no validation loss');
    // 2026-12-22 (dl-core-and-fixes-4): the record says the backtest starts from fresh weights, and at validation share 0
    // that the served row has had more training
    ok(/^starts from fresh weights/.test(a[0].weights) && /more training than this backtest/.test(a[0].weights)
      && /^starts from fresh weights/.test(w[0].weights) && !/more training/.test(w[0].weights) && /warm-start guard/.test(w[0].weights),
    `the weights note: fresh weights, and at share 0 the served row's longer training (${a[0].weights})`);
    ok(c[1].every((l) => l.hits === null && l.ticket === undefined) && c[0].hits === -11 && c[0].hits_draws === 3 && c[0].hits_pairing === 'same draw' && c[1][0].date === null,
      'draws that cannot be lined up with the retrains: the tuner\'s total (each ticket on its own draw), no figure per draw');
    ok(d[0].hits === -11 && d[0].hits_pairing === undefined, 'the pairing of the tuner\'s total is the one its own code reported: none from an older child, so the record reads as a draw late');
    ok(e[0].hits === null && e[0].hits_draws === 0 && e[2] === 0, 'no dates and a lockbox declared: the total could hold a lockbox draw, so it is left out');
    ok(f[0].hits_draws === 3 && f[0].hits_pairing === undefined && c[0].hits_draws === 3, 'an older child totalled one ticket fewer than draws; a newer one every ticket there is');
    ok(g[1].every((l) => l.ticket === undefined) && g[0].matched === undefined && k[1].every((l) => l.ticket !== undefined) && k[0].hits_draws === 4,
      'the child names its draws: other dates than the ones read here mean no figure per draw, the same dates the book');
  }
  // not the same draws, other served values, a reference that is gone
  finish(a1.id, [0.001, 0.001], { lstm_units: 16, dropout: 0.4, windowSize: 16 }, { tried: [{ key: 'lstm_units', value: 16, served: 64 }] });
  const view = () => bt.viewOf(bt.readRecord(rroot, a1.id), rg.backtestState(), { root: rroot }).reference;
  ok(!view().comparable && /not the same draws/.test(view().why), 'another number of scored draws: not compared');
  finish(a1.id, [0.001, 0.001, 0.001], { lstm_units: 16, dropout: 0.2, windowSize: 16 }, { tried: [{ key: 'lstm_units', value: 16, served: 64 }] });
  ok(!view().comparable && /served values changed/.test(view().why), 'another value than the tried one differs: not compared');
  fs.unlinkSync(path.join(rroot, 'config', 'backtests', `${ref1}.json`));
  ok(view().status === 'missing' && !view().comparable, 'a deleted reference: said so');
  fs.rmSync(rroot, { recursive: true, force: true });
}

// --- Run again (18 Dec 2026): repeats of a finished deep-learning backtest on the same draws with the same values ---
{
  const groot = fs.mkdtempSync(path.join(os.tmpdir(), 'backtests-again-'));
  fs.writeFileSync(path.join(groot, 'bestParams_pick3.json'), JSON.stringify({ lstm_units: 64, dropout: 0.4 }));
  fs.writeFileSync(path.join(groot, 'bestParams_lotto.json'), JSON.stringify({ markovAlpha: 0.5 }));
  const ROW = 'LSTM Base Model';
  const gg = gpuWorker();
  const noCpuLane = gpuWorker('10.0.0.8', false);
  const GW = { lane: (k) => (k === 'gpu' ? gg : noCpuLane) };
  const sj = scheduler();
  const near = (a, b, eps = 1e-9) => typeof a === 'number' && Math.abs(a - b) < eps;
  const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
  const file = (id) => path.join(groot, bt.DIR, `${id}.json`);
  const datesTo = (n, last) => Array.from({ length: n }, (_, i) => `2026-12-${String(last - n + 1 + i).padStart(2, '0')}`);
  const dayLines = (profits, last = 14) => profits.map((p, i) => ({ date: datesTo(profits.length, last)[i], hits: 1, numbers: 3, profit: p, ticket: [1, 2, 3], result: [3, 4, 5],
    excess: -0.001, verdict: 'counts-only', sameTicket: 0.5 }));
  const refValues = { lstm_units: 64, dropout: 0.4, windowSize: 16 };
  const tryValues = { ...refValues, lstm_units: 16 };
  // a finished run as RunBacktest.py writes it; through: null = a record from before 18 Dec 2026, which holds no
  // fingerprint of its data either (sha: FP0 by default since 20 Dec 2026, null for none); unchecked: a repeat that had
  // no fingerprint to be checked against says so in its result (20 Dec 2026)
  const FP0 = '0'.repeat(64);
  const finishIn = (folder) => (id, { score, profits, matched, values, through = '2026-12-14', seconds = 3600, last = 14, extra = {}, sha = through ? FP0 : null, unchecked = false }) => bt.writeRecord(folder, { ...bt.readRecord(folder, id), status: 'done',
    startedAt: '2026-12-15T10:05:00+00:00', seconds, ...extra,
    result: { score, tuning: { kind: 'skill_vs_counts', distinct_tickets: 3, tickets: 3, draws_same_ticket: 0.33, same_ticket_mean: 0.5, input_blind: false, val_loss_mean: 2.3,
      hits: profits.reduce((x, y) => x + y, 0), hits_draws: profits.length, hits_pairing: 'same draw', matched, numbers: 9 },
    days: dayLines(profits, last), values, fromDefault: ['windowSize'], lockboxWithheld: 0, ...(through ? { through } : {}), ...(sha ? { dataSha256: sha } : {}), ...(unchecked ? { dataChecked: false } : {}) } });
  const finish = finishIn(groot);
  const triedLines = [{ key: 'lstm_units', value: 16, served: 64 }];

  // the first run: a try of 3 draws with its reference, both done on the draws up to 14 Dec
  const t0 = bt.start(groot, { game: 'pick3', row: ROW, days: 3, tried: { lstm_units: 16 }, note: 'smaller', guided: true }, 'dana', sj, new Date('2026-12-15T10:00:00Z'), GW);
  const try0 = t0.id;
  const ref0 = `${try0}-ref`;
  ok(t0.ok && same(gg.queued, [ref0, try0]), 'the first run: a try behind its reference');
  finish(ref0, { score: 0.010, profits: [-4, -4, -4], matched: 3, values: refValues });
  finish(try0, { score: 0.020, profits: [-4, 46, -4], matched: 6, values: tryValues, extra: { tried: triedLines, manual: [{ key: 'dropout', value: 0.4, tuned: 0.5 }, { key: 'other', value: 1, tuned: 2 }] } });
  gg.queued = [];

  // the pin: result.through, else told from the day lines only when they are every draw the run walked
  ok(bt.throughOf(bt.readRecord(groot, try0)) === '2026-12-14' && bt.throughOf({ days: 3, result: { through: '2026-12-01', days: dayLines([1, 2, 3]) } }) === '2026-12-01', 'the pin is the newest draw the run wrote');
  ok(bt.throughOf({ days: 3, result: { days: dayLines([1, 2, 3], 9) } }) === '2026-12-09', 'an older record: the newest date of its day lines, when there is a line for every draw');
  ok(bt.throughOf({ days: 4, result: { days: dayLines([1, 2, 3]), lockboxWithheld: 1 } }) === null && bt.throughOf({ days: 3, result: { days: [...dayLines([1, 2]), { date: null }] } }) === null
    && bt.throughOf({ days: 3, result: { through: '14 Dec', days: [] } }) === null && bt.throughOf({ days: 3 }) === null, 'fewer lines than draws (lockbox), or a line without its date: it cannot be told');

  // the refusals, each in a sentence; nothing is written or queued by one
  const again = (body, at, W = GW) => bt.start(groot, body, 'erin', sj, new Date(at), W);
  const count = () => fs.readdirSync(path.join(groot, bt.DIR)).length;
  const plain = bt.start(groot, { game: 'pick3', row: ROW, days: 3 }, 'dana', sj, new Date('2026-12-15T10:10:00Z'), GW);
  const seeded = bt.start(groot, { game: 'lotto', row: 'Markov Model', days: 3 }, 'dana', sj, new Date('2026-12-15T10:10:01Z'), GW);
  bt.writeRecord(groot, { ...bt.readRecord(groot, seeded.id), status: 'done', result: { score: 0.8, tuning: {}, days: dayLines([0, 0, 0]), values: { markovAlpha: 0.5 }, fromDefault: [] } });
  const lockboxed = bt.start(groot, { game: 'pick3', row: ROW, days: 4 }, 'dana', sj, new Date('2026-12-15T10:10:02Z'), GW);
  finish(lockboxed.id, { score: 0.01, profits: [-4, -4, -4], matched: 3, values: refValues, through: null });
  gg.queued = [plain.id];
  const before = count();
  ok(again({ rerunOf: 'nope' }, '2026-12-16T08:00:00Z').status === 404 && again({ rerunOf: '../x' }, '2026-12-16T08:00:00Z').status === 404, 'an unknown id: 404');
  refused(again({ rerunOf: plain.id }, '2026-12-16T08:00:00Z'), /is queued: only a finished one can be run again/, 'a run that is not done');
  refused(again({ rerunOf: seeded.id }, '2026-12-16T08:00:00Z'), /^a repeat of Markov gives the same result on the same draws: start a new backtest instead$/, 'a seeded row');
  refused(again({ rerunOf: lockboxed.id }, '2026-12-16T08:00:00Z'), /cannot be told exactly \(it is from before 18 Dec 2026 and lockbox draws were left out\): start a new backtest/, 'an old record with lockbox draws');
  [0, 6, 1.5, 'many'].forEach((n) => refused(again({ rerunOf: try0, repeats: n }, '2026-12-16T08:00:00Z'), /repeats is a whole number from 1 to 5/, `repeats ${n}`));
  refused(again({ rerunOf: try0, withReference: 'no' }, '2026-12-16T08:00:00Z'), /withReference is true or false/, 'withReference is a switch');
  ok(again({ rerunOf: try0 }, '2026-12-16T08:00:00Z', { lane: () => noCpuLane }).status === 503, 'no GPU worker: 503');
  ok(count() === before && same(gg.queued, [plain.id]), 'a refusal writes and queues nothing');
  gg.queued = [];

  // three repeats of the try: each behind a repeat of its reference, ids a second apart
  const r1 = again({ rerunOf: try0, repeats: 3, replay: { values: { lstm_units: 1 } }, through: '2020-01-01', tried: { dropout: 0.9 }, game: 'lotto', days: 99 }, '2026-12-16T09:00:00Z');
  const T = ['pick3-lstm-base-model-20261216090000', 'pick3-lstm-base-model-20261216090001', 'pick3-lstm-base-model-20261216090002'];
  const R = T.map((id) => `${id}-ref`);
  ok(r1.ok && r1.id === T[0] && same(r1.ids, T) && same(r1.references, R) && r1.rerunOf === try0 && r1.through === '2026-12-14' && r1.repeats === 3, `Run again: ${r1.message}`);
  ok(same(gg.queued, [R[0], T[0], R[1], T[1], R[2], T[2]]) && gg.days[R[2]] === 3, 'queued interleaved: reference, try, reference, try, reference, try');
  ok(r1.estimateSeconds === 6 * 3600 && r1.message === '3 runs of LSTM Base on pick3 queued, each behind a run of the served values (3 reference runs), on the 3 draws up to 2026-12-14. About 6 hours on the GPU worker, one after the other.',
    'the message: what was queued, on which draws, and the time (6 runs of an hour)');
  ok(new RegExp(`rerunOf ${try0} repeats 3 ids ${T.join(' ')} references ${R.join(' ')}`).test(r1.detail), `the audit line: ${r1.detail}`);
  const t1 = bt.readRecord(groot, T[0]);
  ok(t1.rerunOf === try0 && t1.through === '2026-12-14' && same(t1.replay, { values: tryValues, fromDefault: ['windowSize'], dataSha256: FP0 }) && t1.status === 'queued' && t1.worker === 'gpu'
    && t1.game === 'pick3' && t1.days === 3 && t1.values === 'served' && t1.by === 'erin', 'a repeat: the first run, the pin and the values, copied from the source and never from the request');
  ok(same(t1.tried, triedLines) && t1.note === 'smaller' && t1.guided === true && same(t1.manual, [{ key: 'dropout', value: 0.4, tuned: 0.5 }]) && t1.reference === R[0],
    'it keeps the source\'s tried lines (stored form), its note and its own manual values; its reference is the repeat queued in front of it');
  const f1 = bt.readRecord(groot, R[0]);
  ok(f1.rerunOf === ref0 && f1.referenceFor === T[0] && f1.through === '2026-12-14' && same(f1.replay, { values: refValues, fromDefault: ['windowSize'], dataSha256: FP0 }) && f1.tried === undefined
    && f1.reference === undefined && f1.values === 'served', 'the reference\'s repeat: in the reference\'s group, with the reference\'s values and the same pin');
  ok(bt.readRecord(groot, R[2]).requestedAt === '2026-12-16T09:00:02.000Z' && bt.readRecord(groot, T[2]).requestedAt === '2026-12-16T09:00:02.001Z' && bt.readRecord(groot, T[2]).reference === R[2],
    'the third: two seconds on, with its own reference, asked just before it');

  // findReference never takes a repeat or a pinned run: they did not walk today's newest draws
  ok(bt.findReference(groot, 'pick3', ROW, 3).id === plain.id, 'a waiting run of the served values is a reference for a new try');
  bt.writeRecord(groot, { ...bt.readRecord(groot, plain.id), status: 'cancelled' });
  ok(bt.findReference(groot, 'pick3', ROW, 3).id === ref0, 'and so is the finished reference, which still stands for today');
  bt.writeRecord(groot, { ...bt.readRecord(groot, ref0), status: 'failed' });
  bt.writeRecord(groot, { id: 'pick3-pinned', game: 'pick3', row: ROW, days: 3, values: 'served', status: 'queued', worker: 'gpu', requestedAt: '2026-12-16T09:30:00Z', through: '2026-12-14' });
  ok(bt.findReference(groot, 'pick3', ROW, 3) === null, 'three queued repeats of the reference and a pinned run: none is a reference for a new try');
  // the reference cannot be repeated: the repeat keeps the source's, and the message says why
  const r2 = again({ rerunOf: try0 }, '2026-12-16T09:40:00Z');
  ok(r2.ok && same(r2.references, []) && bt.readRecord(groot, r2.id).reference === ref0
    && /; the reference is not repeated \(waiting for a reference run\), and there is no finished reference run to read the runs against\. About 1 hour on/.test(r2.message)
    && r2.estimateSeconds === 3600 && gg.queued[gg.queued.length - 1] === r2.id, `no finished reference run in the reference group (the first failed, its repeats wait): none is repeated, and the message says what holds: ${r2.message}`);
  fs.unlinkSync(file('pick3-pinned'));
  finish(ref0, { score: 0.010, profits: [-4, -4, -4], matched: 3, values: refValues });
  const r3 = again({ rerunOf: try0, withReference: false }, '2026-12-16T09:41:00Z');
  ok(r3.ok && same(r3.references, []) && bt.readRecord(groot, r3.id).reference === ref0 && /; the reference is not repeated \(as asked\), so each run is read against the oldest finished reference run\. About/.test(r3.message)
    && !fs.existsSync(file(`${r3.id}-ref`)), `withReference false: no reference run is queued, the new run names the oldest finished reference run: ${r3.message}`);
  // a repeat of a reference, or of a plain served run: no reference
  const r4 = again({ rerunOf: ref0 }, '2026-12-16T09:42:00Z');
  const r4rec = bt.readRecord(groot, r4.id);
  ok(r4.ok && r4rec.rerunOf === ref0 && r4rec.reference === undefined && r4rec.referenceFor === undefined && r4rec.tried === undefined
    && r4.message === '1 run of LSTM Base on pick3 queued, on the 3 draws up to 2026-12-14. About 1 hour on the GPU worker, one after the other.', `a repeat of a reference: ${r4.message}`);
  // a repeat of a repeat names the same first run, never a chain - and so does its reference
  finish(T[0], { score: 0.026, profits: [-4, -4, 76], matched: 7, values: tryValues, seconds: 5400 });
  finish(R[0], { score: 0.012, profits: [-4, 46, -4], matched: 3, values: refValues, seconds: 1800 });
  const r5 = again({ rerunOf: T[0] }, '2026-12-16T09:43:00Z');
  ok(r5.ok && r5.rerunOf === try0 && bt.readRecord(groot, r5.id).rerunOf === try0 && bt.readRecord(groot, `${r5.id}-ref`).rerunOf === ref0 && /from pick3-lstm-base-model-20261216090000/.test(r5.detail)
    && same(bt.readRecord(groot, `${r5.id}-ref`).replay.values, refValues) && r5.estimateSeconds === 9000 && /About 2\.5 hours/.test(r5.message),
  'a repeat of a repeat: the group\'s first run, not a chain; the time from this run (5400 s) and the oldest finished reference run (3600 s)');
  // an older source without result.through: the pin is told from its day lines
  finish(T[1], { score: 0.014, profits: [-4, -4, -4], matched: 8, values: tryValues, through: null });
  const r6 = again({ rerunOf: T[1], withReference: false }, '2026-12-16T09:44:00Z');
  ok(r6.ok && r6.through === '2026-12-14' && bt.readRecord(groot, r6.id).through === '2026-12-14', 'the derived pin of an older record');
  // all or nothing: an id that exists, or a queue that refuses halfway
  [r2.id, r3.id, r4.id, r5.id, `${r5.id}-ref`, r6.id].forEach((id) => fs.unlinkSync(file(id)));
  gg.queued = [R[1], R[2], T[2]];
  const held = count();
  bt.writeRecord(groot, { id: 'pick3-lstm-base-model-20261216100001-ref', game: 'pick3', row: ROW, status: 'cancelled' });
  refused(again({ rerunOf: try0, repeats: 2 }, '2026-12-16T10:00:00Z'), /this very second/, 'one of the ids exists');
  ok(count() === held + 1 && gg.queued.length === 3, 'nothing written, nothing queued');
  fs.unlinkSync(file('pick3-lstm-base-model-20261216100001-ref'));
  const flaky = gpuWorker();
  let calls = 0;
  const queueOf = flaky.queue;
  flaky.queue = (id, by, days) => { calls += 1; return calls === 4 ? { ok: false, status: 409, message: 'the schedule is disabled' } : queueOf(id, by, days); };
  const bad = again({ rerunOf: try0, repeats: 3 }, '2026-12-16T10:05:00Z', { lane: (k) => (k === 'gpu' ? flaky : noCpuLane) });
  ok(!bad.ok && bad.status === 409 && /^Nothing was queued: the schedule is disabled$/.test(bad.message) && flaky.queued.length === 0 && flaky.cancelled.length === 3 && count() === held,
    `the queue refuses the fourth of six: the three before it are taken back, no record stays (${bad.message})`);
  // One that had started before the refusal cannot be taken back: it keeps its record. The worker's lane refuses to
  // stop a run that has not reported its PID yet (workers.js), which is every run started within the same call:
  // the message says that it is still running, never that it was stopped (18 Dec 2026).
  const eagerLane = (pid) => {
    const lane = gpuWorker();
    let asked = 0;
    lane.queue = (id) => { asked += 1; if (asked === 1) { lane.current = { id, runId: 'gpu-run-1', ...(pid ? { pid } : {}) }; return { ok: true, status: 200, message: 'Backtest started' }; } return { ok: false, status: 503, message: 'the worker is gone' }; };
    lane.cancel = () => ({ ok: false, status: 409, message: 'that run is not in the queue' });
    return lane;
  };
  const eager = eagerLane(null);
  const half = again({ rerunOf: try0, repeats: 2 }, '2026-12-16T10:06:00Z', { lane: (k) => (k === 'gpu' ? eager : noCpuLane) });
  ok(!half.ok && half.status === 503 && half.message === 'Nothing was queued: the worker is gone (pick3-lstm-base-model-20261216100600-ref had started already and is still running: stop it on the Backtests page)'
    && same(eager.stopped, []) && same(half.kept, ['pick3-lstm-base-model-20261216100600-ref']) && count() === held + 1 && fs.existsSync(file('pick3-lstm-base-model-20261216100600-ref')),
  `a run that had started and cannot be stopped yet: its record stays and the message says it is still running (${half.message})`);
  ok(/rerunOf pick3-lstm-base-model-20261215100000 not queued \(the worker is gone\); pick3-lstm-base-model-20261216100600-ref had started already and is still running/.test(half.detail), `the run that stays has an audit detail: ${half.detail}`);
  fs.unlinkSync(file('pick3-lstm-base-model-20261216100600-ref'));
  // with its PID known the stop is taken, and only then the message says so
  const prompt = eagerLane(4242);
  const halfStopped = again({ rerunOf: try0, repeats: 2 }, '2026-12-16T10:07:00Z', { lane: (k) => (k === 'gpu' ? prompt : noCpuLane) });
  ok(!halfStopped.ok && halfStopped.message === 'Nothing was queued: the worker is gone (pick3-lstm-base-model-20261216100700-ref had started already and was asked to stop)'
    && same(prompt.stopped, ['gpu-run-1']) && same(halfStopped.kept, ['pick3-lstm-base-model-20261216100700-ref']) && count() === held + 1, `a started run whose stop is taken: asked to stop, its record stays (${halfStopped.message})`);
  fs.unlinkSync(file('pick3-lstm-base-model-20261216100700-ref'));
  ok(bad.kept === undefined && bad.detail === undefined, 'a Run again that was taken back whole keeps nothing and has no audit detail');

  // --- the group: the first run and its repeats, the figures over the runs that count --------------------------------
  // now: try0, T[0], T[1] done; T[2] queued. ref0, R[0] done; R[1], R[2] queued.
  const groupNow = (id, full = false) => bt.viewOf(bt.readRecord(groot, id), gg.backtestState(), { root: groot, full }).group;
  ok(bt.groupKey(bt.readRecord(groot, T[1])) === try0 && bt.groupKey(bt.readRecord(groot, try0)) === try0 && same(bt.membersOf(bt.allRecords(groot), try0).map((m) => m.id), [try0, ...T]), 'the group: the first run and its repeats, in run order');
  let g = groupNow(try0);
  ok(g.first === try0 && g.head === try0 && g.draws === 3 && g.through === '2026-12-14' && same(g.counts, { runs: 4, done: 3, counted: 3, queued: 1, running: 0, leftOut: 0 }) && g.unit === 'eur' && g.runs === undefined,
    `the head carries the group: ${JSON.stringify(g.counts)}`);
  // by hand: scores 0.020, 0.026, 0.014 -> mean 0.020, sd 0.006, se 0.006 / sqrt(3) = 0.0034641
  ok(g.figures.score.n === 3 && near(g.figures.score.mean, 0.02) && near(g.figures.score.se, 0.006 / Math.sqrt(3)) && g.figures.score.lowest === 0.014 && g.figures.score.highest === 0.026, 'the score over three runs: mean, se between runs, lowest, highest');
  // profits 38, 68, -12 -> mean 31.3333, sd sqrt(4900 / 3) = 40.4145, se 23.3333; matched 6, 7, 8 -> mean 7, se 1 / sqrt(3)
  ok(near(g.figures.tickets.mean, 94 / 3) && near(g.figures.tickets.se, 70 / 3) && g.figures.tickets.lowest === -12 && g.figures.tickets.highest === 68
    && g.figures.matched.mean === 7 && near(g.figures.matched.se, 1 / Math.sqrt(3)), 'the tickets\' profit and the numbers matched over the runs');
  ok(bt.viewOf(bt.readRecord(groot, T[0]), gg.backtestState(), { root: groot }).group === null && bt.viewOf(bt.readRecord(groot, T[0]), gg.backtestState(), { root: groot }).groupHead === try0
    && bt.viewOf(bt.readRecord(groot, T[0]), null).rerunOf === try0 && bt.viewOf(bt.readRecord(groot, plain.id), null, { root: groot }).group === null
    && bt.viewOf(bt.readRecord(groot, plain.id), null, { root: groot }).groupHead === plain.id && bt.viewOf(bt.readRecord(groot, plain.id), null, { root: groot }).rerunOf === null,
  'a repeat names its head and carries no group; a run without repeats is its own head');

  // the try against the served values, pooled. 3 runs against 2: reference scores 0.010, 0.012 -> mean 0.011, se 0.001
  let c = g.comparison;
  ok(c.reference === ref0 && c.head === ref0 && c.why === null && same(c.runs, { try: 3, reference: 2 }) && c.unit === 'eur', 'the reference group: the group of the first run\'s reference');
  // difference 0.020 - 0.011 = 0.009; se sqrt(0.0034641^2 + 0.001^2) = 0.0036056. The degrees of freedom are
  // Welch-Satterthwaite's (18 Dec 2026): va = 0.000012, vb = 0.000001 -> (13e-6)^2 / ((12e-6)^2 / 2 + (1e-6)^2 / 1)
  // = 169 / 73 = 2.32, floored to 2: t 4.30, bar 4.30 * 0.0036056 = 0.015504 (3 + 2 - 2 = 3 gave 3.18 and 0.011466)
  ok(near(c.figures.score.difference, 0.009) && near(c.figures.score.se, Math.sqrt(0.000012 + 0.000001)) && c.figures.score.nTry === 3 && c.figures.score.nRef === 2 && c.figures.score.df === 2
    && c.figures.score.t === 4.30 && near(c.figures.score.bar, 4.30 * Math.sqrt(0.000013)) && near(c.figures.score.bar, 0.015504, 1e-6) && c.figures.score.clears === false && c.figures.score.kind === 'spread'
    && c.figures.score.note === null && c.figures.score.verdict === 'too few runs to tell',
  `3 runs against 2: the difference, its se, the bar and that it does not clear it (${JSON.stringify(c.figures.score)})`);
  // 3 + 1: with one reference run there is no se, and the field says which case holds
  bt.writeRecord(groot, { ...bt.readRecord(groot, R[0]), status: 'failed', error: 'CUDA out of memory' });
  c = groupNow(try0).comparison;
  ok(near(c.figures.score.difference, 0.01) && c.figures.score.se === null && c.figures.score.bar === null && c.figures.score.t === null && c.figures.score.clears === null && c.figures.score.nRef === 1
    && c.figures.score.kind === 'one reference run' && c.figures.score.note === 'one reference run: its own chance is not in this figure' && near(c.figures.score.try.se, 0.006 / Math.sqrt(3)) && c.figures.score.reference.se === null
    && c.figures.score.df === null && c.figures.score.verdict === null,
  '3 runs against 1: the difference without a bar - one reference run: its own chance is not in this figure');
  // 1 + 1: a group of one run a side (the reference's group seen from a try with no other counted run)
  const oneEach = bt.pooled(bt.spread([0.02]), bt.spread([0.01]));
  ok(near(oneEach.difference, 0.01) && oneEach.se === null && oneEach.clears === null && oneEach.kind === 'one run a side' && oneEach.note === 'one run a side: no spread' && oneEach.df === null && oneEach.verdict === null
    && bt.pooled(bt.spread([0.02]), bt.spread([0.01, 0.03])).kind === 'one try run' && bt.pooled(null, bt.spread([1])) === null && bt.spread([null, undefined, NaN]) === null, '1 run against 1: one run a side: no spread');
  // 3 + 3 with unequal spread: reference scores 0.010, 0.012, 0.008 -> mean 0.010, se 0.002 / sqrt(3); difference 0.010;
  // se sqrt(0.000012 + 0.0000013333) = 0.0036515. Welch: va = 12e-6, vb = 1.3333e-6 -> (13.3333e-6)^2 / ((12e-6)^2 / 2
  // + (1.3333e-6)^2 / 2) = 177.78 / 72.89 = 2.44, floored to 2: t 4.30, bar 0.015701 (4 degrees of freedom gave 0.010151)
  finish(R[0], { score: 0.012, profits: [-4, 46, -4], matched: 3, values: refValues });
  finish(R[1], { score: 0.008, profits: [-4, -4, -4], matched: 4, values: refValues });
  gg.queued = [R[2], T[2]];
  c = groupNow(try0).comparison;
  ok(near(c.figures.score.difference, 0.01) && near(c.figures.score.se, Math.sqrt(0.000012 + 0.000004 / 3)) && c.figures.score.df === 2 && c.figures.score.t === 4.30
    && near(c.figures.score.bar, 4.30 * Math.sqrt(0.000012 + 0.000004 / 3)) && near(c.figures.score.bar, 0.015701, 1e-6) && c.figures.score.clears === false && c.figures.score.kind === 'spread'
    && c.figures.score.verdict === 'below its bar: not shown',
  `3 runs against 3, the try's spread three times the reference's: difference 0.010 under a bar of 0.0157 (${JSON.stringify(c.figures.score)})`);
  // the numbers matched: 6, 7, 8 against 3, 3, 4 -> difference 3.6667, se sqrt(1/3 + 1/9) = 0.6667; Welch: (4/9)^2 /
  // ((1/3)^2 / 2 + (1/9)^2 / 2) = 0.19753 / 0.061728 = 3.2, floored to 3: t 3.18, bar 3.18 * 0.6667 = 2.12: cleared
  ok(near(c.figures.matched.difference, 11 / 3) && near(c.figures.matched.se, 2 / 3) && c.figures.matched.df === 3 && near(c.figures.matched.bar, 3.18 * 2 / 3) && c.figures.matched.clears === true
    && c.figures.matched.verdict === 'above its bar', 'the numbers matched clear their bar: above its bar');
  // the profit: 38, 68, -12 against -12, 38, -12 -> difference 31.3333 - 4.6667 = 26.6667, se sqrt(23.3333^2 + 16.6667^2) = 28.6744;
  // Welch: va = 544.44, vb = 277.78 -> 822.22^2 / (544.44^2 / 2 + 277.78^2 / 2) = 676049 / 186790 = 3.62, floored to 3: bar 3.18 * 28.6744 = 91.18
  ok(near(c.figures.tickets.difference, 80 / 3) && near(c.figures.tickets.se, Math.sqrt((70 / 3) ** 2 + (50 / 3) ** 2)) && c.figures.tickets.df === 3 && near(c.figures.tickets.bar, 91.18, 0.01)
    && c.figures.tickets.clears === false && c.figures.tickets.verdict === 'below its bar: not shown', 'the profit does not: below its bar, not shown - never "no difference"');
  ok(!/no difference/.test(JSON.stringify(groupNow(try0, true))), 'nothing in a group says "no difference"');
  // The bar by hand on the figures alone (bt.spread, bt.pooled), each case worked out here.
  {
    const P = (a, b) => bt.pooled(bt.spread(a), bt.spread(b));
    // 3 against 3 with the same spread: 1, 2, 3 against 4, 5, 6 -> each se 1 / sqrt(3), va = vb = 1/3; Welch
    // (2/3)^2 / ((1/3)^2 / 2 + (1/3)^2 / 2) = (4/9) / (1/9) = 4 exactly, as nTry + nRef - 2: t 2.78,
    // se sqrt(2/3) = 0.8165, bar 2.2698; difference -3: cleared (the sign says which side is higher)
    const even = P([1, 2, 3], [4, 5, 6]);
    ok(even.df === 4 && even.t === 2.78 && near(even.se, Math.sqrt(2 / 3)) && near(even.bar, 2.78 * Math.sqrt(2 / 3)) && near(even.bar, 2.2698, 1e-4) && even.difference === -3 && even.clears === true
      && even.verdict === 'above its bar' && even.kind === 'spread', `3 against 3 with the same spread: 4 degrees of freedom, as before (${JSON.stringify(even)})`);
    // 2 against 2 with the same spread: 1, 3 against 5, 7 -> each se 1, Welch (1 + 1)^2 / (1 + 1) = 2: t 4.30, bar
    // 4.30 * sqrt(2) = 6.081; difference -4 stays under it - and with two runs a side there is no verdict either way
    const two = P([1, 3], [5, 7]);
    ok(two.df === 2 && two.t === 4.30 && near(two.bar, 4.30 * Math.SQRT2) && two.clears === false && two.verdict === 'too few runs to tell', '2 against 2 with the same spread: 2 degrees of freedom; too few runs to tell');
    // 2 against 2 with unequal spread: 1, 3 against 5, 11 -> se 1 and 3, va = 1, vb = 9; Welch 100 / (1 + 81) = 1.22,
    // floored to 1: t 12.71, se sqrt(10) = 3.1623, bar 40.19
    const twoUneven = P([1, 3], [5, 11]);
    ok(twoUneven.df === 1 && twoUneven.t === 12.71 && near(twoUneven.bar, 12.71 * Math.sqrt(10)) && twoUneven.clears === false, '2 against 2 with unequal spread: floored to 1 degree of freedom');
    // unequal run counts AND unequal spread - the case the first bar got wrong. Try 0.020 x4 and 0.021: mean 0.0202,
    // squared deviations 4 * 4e-8 + 64e-8 = 80e-8, variance 20e-8, se sqrt(20e-8 / 5) = 0.0002, va = 4e-8.
    // Reference 0.010, 0.014: mean 0.012, variance 8e-6, se sqrt(8e-6 / 2) = 0.002, vb = 4e-6.
    // se of the difference sqrt(4.04e-6) = 0.00200998. Welch (4.04e-6)^2 / ((4e-8)^2 / 4 + (4e-6)^2 / 1)
    // = 1.63216e-11 / 1.60004e-11 = 1.02, floored to 1: t 12.71, bar 0.025547. The difference 0.0082 does not clear
    // it; with 5 + 2 - 2 = 5 degrees of freedom the bar was 2.57 * 0.00201 = 0.00517 and it "cleared".
    const uneven = P([0.020, 0.020, 0.020, 0.020, 0.021], [0.010, 0.014]);
    ok(uneven.nTry === 5 && uneven.nRef === 2 && near(uneven.difference, 0.0082) && near(uneven.try.se, 0.0002) && near(uneven.reference.se, 0.002) && near(uneven.se, Math.sqrt(4.04e-6))
      && uneven.df === 1 && uneven.t === 12.71 && near(uneven.bar, 0.025547, 1e-6) && uneven.clears === false && Math.abs(uneven.difference) > 2.57 * uneven.se && uneven.verdict === 'too few runs to tell',
    `5 runs against 2 with unequal spread: the reference's two runs set the degrees of freedom (${JSON.stringify({ df: uneven.df, bar: uneven.bar })})`);
    // unequal run counts, three or more a side: 0, 2, 4 (mean 2, variance 4, va = 4/3) against 10, 12, 14, 16, 18
    // (mean 14, variance 10, vb = 2). se sqrt(10/3) = 1.8257. Welch (10/3)^2 / ((4/3)^2 / 2 + 2^2 / 4) = 11.111 / 1.8889
    // = 5.88, floored to 5: t 2.57, bar 4.692 (3 + 5 - 2 = 6 gave 2.45). Difference -12: cleared.
    const wide = P([0, 2, 4], [10, 12, 14, 16, 18]);
    ok(wide.df === 5 && wide.t === 2.57 && near(wide.se, Math.sqrt(10 / 3)) && near(wide.bar, 2.57 * Math.sqrt(10 / 3)) && near(wide.bar, 4.692, 1e-3) && wide.difference === -12 && wide.clears === true
      && wide.verdict === 'above its bar', '3 runs against 5 with unequal spread: 5 degrees of freedom, floored from 5.88');
    // One side with more than twice the runs of the other (decision of 18 Dec 2026): the smaller side's own degrees of
    // freedom, min(nTry, nRef) - 1, not Welch-Satterthwaite's. 0, 2, 4 (mean 2, variance 4, va = 4/3) against the eleven
    // numbers 2 to 12 (mean 7, variance 11 * 12 / 12 = 11, vb = 11 / 11 = 1): se sqrt(7/3) = 1.5275. Welch gives
    // (7/3)^2 / ((4/3)^2 / 2 + 1^2 / 10) = 5.4444 / 0.98889 = 5.51, floored to 5: t 2.57, bar 3.926 - the difference
    // of -5 cleared it. With 3 - 1 = 2 degrees of freedom: t 4.30, bar 6.568, not cleared.
    const eleven = P([0, 2, 4], [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
    ok(eleven.nTry === 3 && eleven.nRef === 11 && eleven.difference === -5 && near(eleven.se, Math.sqrt(7 / 3)) && eleven.df === 2 && eleven.t === 4.30 && near(eleven.bar, 4.30 * Math.sqrt(7 / 3))
      && near(eleven.bar, 6.568, 1e-3) && Math.abs(eleven.difference) > 2.57 * eleven.se && eleven.clears === false && eleven.verdict === 'below its bar: not shown' && eleven.kind === 'spread',
    `3 runs against 11: the smaller side's 2 degrees of freedom, not Welch's 5 (${JSON.stringify({ df: eleven.df, bar: eleven.bar })})`);
    const elevenTry = P([2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], [0, 2, 4]);
    ok(elevenTry.df === 2 && elevenTry.difference === 5 && near(elevenTry.bar, eleven.bar) && elevenTry.clears === false, '11 runs against 3: the same from the other side');
    // exactly twice as many runs keeps Welch's: 0, 2, 4 against 1 to 6 (variance 6 * 7 / 12 = 3.5, vb = 3.5 / 6 = 0.58333):
    // (1.91667)^2 / ((4/3)^2 / 2 + 0.58333^2 / 5) = 3.67361 / 0.95694 = 3.84, floored to 3; one run more (1 to 7) is
    // more than twice: 2
    ok(P([0, 2, 4], [1, 2, 3, 4, 5, 6]).df === 3 && P([0, 2, 4], [1, 2, 3, 4, 5, 6, 7]).df === 2 && P([1, 3], [1, 2, 3, 4, 6]).df === 1 && P([1, 2, 3, 5], [1, 2, 3, 4, 5, 6, 7, 8, 10]).df === 3,
      '3 against 6 keeps the floored Welch value (3); 3 against 7, 2 against 5 and 4 against 9 take the smaller side\'s own');
    // one side without spread: 3, 3 against 1, 2 -> va = 0, vb = 0.25: Welch 0.0625 / 0.0625 = 1, the reference's own
    const oneFlat = P([3, 3], [1, 2]);
    ok(oneFlat.df === 1 && oneFlat.se === 0.5 && near(oneFlat.bar, 12.71 * 0.5) && oneFlat.clears === false && oneFlat.kind === 'spread', 'no spread on one side: the other side\'s degrees of freedom');
    // no spread on either side: no bar - any difference would clear a bar of 0 (whole-number figures on short runs)
    const flat = P([3, 3], [2, 2]);
    ok(flat.difference === 1 && flat.se === 0 && flat.bar === null && flat.clears === null && flat.t === null && flat.df === null && flat.verdict === null
      && flat.kind === 'no spread between the runs' && flat.note === 'no spread between the runs: no bar', `the same figure from every run of a side: no bar (${JSON.stringify(flat)})`);
    // the same holds where the mean of equal fractions is a hair off them: 0.1 three times is a spread of exactly 0
    const hair = P([0.1, 0.1, 0.1], [0.3, 0.3, 0.3]);
    ok(bt.spread([0.1, 0.1, 0.1]).se === 0 && bt.spread([0.1, 0.1, 0.1]).mean === 0.1 && hair.bar === null && hair.clears === null && hair.kind === 'no spread between the runs' && bt.spread([0.1]).se === null,
      'equal fractions have no spread either, whatever the rounding of their sum');
  }
  ok(bt.t95(1) === 12.71 && bt.t95(2) === 4.30 && bt.t95(5) === 2.57 && bt.t95(8) === 2.31 && bt.t95(30) === 2.04 && bt.t95(200) === 1.98 && bt.t95(0) === null, 'Student\'s two-sided 95% values');

  // members that do not count are listed with the reason and left out of every figure
  finish(T[2], { score: 0.5, profits: [600, 600, 600], matched: 9, values: { ...tryValues, dropout: 0.2 } });
  bt.writeRecord(groot, { id: 'pick3-other-draws', game: 'pick3', row: ROW, days: 3, values: 'served', status: 'queued', worker: 'gpu', requestedAt: '2026-12-16T11:00:00.000Z', rerunOf: try0, through: '2026-12-14', reference: ref0 });
  finish('pick3-other-draws', { score: 0.9, profits: [900, 900, 900], matched: 9, values: tryValues, last: 15 });
  const r7 = again({ rerunOf: try0, withReference: false }, '2026-12-16T11:01:00Z');
  const r8 = again({ rerunOf: try0, withReference: false }, '2026-12-16T11:02:00Z');
  const r9 = again({ rerunOf: try0, withReference: false }, '2026-12-16T11:03:00Z');
  bt.writeRecord(groot, { ...bt.readRecord(groot, r9.id), status: 'failed', error: 'ValueError: this run cannot be repeated' });
  gg.queued = [R[2], r8.id];
  gg.current = { id: r7.id, runId: 'gpu-run-7' };
  g = groupNow(try0, true);
  ok(same(g.counts, { runs: 8, done: 5, counted: 3, queued: 1, running: 1, leftOut: 3 }) && near(g.figures.score.mean, 0.02) && g.figures.score.n === 3 && g.figures.tickets.highest === 68,
    `eight runs, three count: ${JSON.stringify(g.counts)}`);
  const lineOf = (id) => g.runs.find((l) => l.id === id);
  ok(g.runs.length === 8 && same(g.runs.map((l) => l.id), [try0, T[0], T[1], T[2], 'pick3-other-draws', r7.id, r8.id, r9.id])
    && same(g.runs.map((l) => l.reason), [null, null, null, 'other values', 'other draws', 'running', 'queued', 'failed']) && same(g.runs.map((l) => l.counted), [true, true, true, false, false, false, false, false]),
  'one line a run in run order, with why it is left out');
  ok(lineOf(T[0]).score === 0.026 && lineOf(T[0]).tickets === 68 && lineOf(T[0]).matched === 7 && lineOf(T[0]).matchedOf === 9 && lineOf(T[0]).seconds === 5400 && lineOf(T[0]).status === 'done'
    && lineOf(T[0]).startedAt === '2026-12-15T10:05:00+00:00' && lineOf(T[0]).tuning.distinct_tickets === 3 && lineOf(T[0]).tuning.input_blind === false && lineOf(T[0]).tuning.val_loss_mean === undefined
    && lineOf(T[0]).error === null && lineOf(r9.id).error === 'ValueError: this run cannot be repeated' && lineOf(r9.id).score === null && lineOf(r8.id).tickets === null && lineOf(T[2]).score === 0.5,
  'a line: its status, time, score, tickets, numbers matched and variety keys; the error of a failed one');
  // a record that holds no figure is left out of that figure only: an older total, each ticket a draw late
  const lateOne = bt.readRecord(groot, T[1]);
  bt.writeRecord(groot, { ...lateOne, result: { ...lateOne.result, score: null, days: lateOne.result.days.map(({ profit, ...d }) => ({ ...d, hits: null })), tuning: { ...lateOne.result.tuning, hits_pairing: undefined, matched: undefined } } });
  g = groupNow(try0, true);
  ok(g.counts.counted === 3 && g.figures.score.n === 2 && g.figures.tickets.n === 2 && near(g.figures.tickets.mean, 53) && g.figures.matched.n === 2 && lineOf(T[1]).counted === true
    && g.runs.find((l) => l.id === T[1]).tickets === null, 'a run without a score, or with an older total a draw late, counts as a run and is left out of that figure');
  bt.writeRecord(groot, lateOne);

  // the list: a group counts once, its head first with the group, its runs under it in run order; no replayed values
  const listed = bt.list(groot, sj.backtestState(), gg.backtestState()).backtests;
  const at = listed.findIndex((b) => b.id === try0);
  ok(same(listed.slice(at, at + 8).map((b) => b.id), [try0, T[0], T[1], T[2], 'pick3-other-draws', r7.id, r8.id, r9.id]) && listed.slice(at, at + 8).every((b) => b.groupHead === try0)
    && listed[at].group.counts.runs === 8 && listed[at].group.runs === undefined && listed[at + 1].group === null && listed.every((b) => b.replay === undefined) && listed[at + 1].through === '2026-12-14'
    && listed[at + 5].status === 'running' && listed[at + 5].runId === 'gpu-run-7' && listed[at + 1].result.through === '2026-12-14', 'the list folds the runs under their head');
  ok(listed.find((b) => b.id === ref0).group.counts.runs === 4 && listed.find((b) => b.id === ref0).group.comparison === null && listed.find((b) => b.id === R[0]).groupHead === ref0
    && listed.findIndex((b) => b.id === ref0) > at, 'the reference\'s repeats are a group of their own, without a comparison, listed after the try\'s');
  ok(bt.viewOf(bt.readRecord(groot, T[0]), null, { root: groot, full: true }).replay.values.lstm_units === 16, 'the full view keeps the replayed values');
  // the per-record comparison of a repeat still stands: its own reference, the same draws by the pin
  const own1 = bt.viewOf(bt.readRecord(groot, T[0]), gg.backtestState(), { root: groot }).reference;
  ok(own1.id === R[0] && own1.comparable && own1.why === null && own1.book.mine === 68 && own1.book.theirs === 38, 'a repeat is read against its own reference run, draw by draw');

  // serve works from any member: the tried values are the first run's
  const sv = bt.serve(groot, T[0], 'erin', new Date('2026-12-16T12:00:00Z'));
  ok(sv.ok && JSON.parse(fs.readFileSync(path.join(groot, 'config', 'paramOverrides.json'), 'utf-8')).games.pick3.overrides.lstm_units.value === 16, `served from a repeat: ${sv.message}`);
  // cancel and delete as ever; the head deleted: the group stays, under its oldest remaining run
  ok(bt.cancel(groot, r8.id, 'erin', sj, GW).ok && bt.readRecord(groot, r8.id).status === 'cancelled', 'a queued repeat is cancelled as any backtest');
  refused(bt.remove(groot, r7.id, 'erin', sj, GW), /running: stop it first/, 'a running repeat is not deleted');
  ok(bt.remove(groot, try0, 'erin', sj, GW).ok && !bt.readRecord(groot, try0), 'the first run is deleted');
  g = groupNow(T[0], true);
  ok(g.first === try0 && g.head === T[0] && g.counts.runs === 7 && g.counts.counted === 2 && near(g.figures.score.mean, 0.02) && g.figures.score.n === 2 && g.comparison.reference === ref0
    && g.comparison.figures.score.nRef === 3 && bt.viewOf(bt.readRecord(groot, T[1]), null, { root: groot }).groupHead === T[0] && bt.groupOf(groot, try0).head === T[0] && bt.groupOf(groot, 'no-such-run') === null,
  'the head is gone: the group lives on under its oldest remaining run, with the same reference group');
  const relisted = bt.list(groot, sj.backtestState(), gg.backtestState()).backtests;
  ok(relisted.find((b) => b.id === T[0]).group.head === T[0] && relisted.filter((b) => b.groupHead === T[0]).length === 7, 'and the list folds it there');
  // a comparison says why when no reference run can be used
  [ref0, R[0], R[1]].forEach((id) => bt.writeRecord(groot, { ...bt.readRecord(groot, id), status: 'failed' }));
  ok(groupNow(T[0]).comparison.why === 'waiting for a reference run' && groupNow(T[0]).comparison.figures === null, 'no finished reference run yet: said, no figure');
  gg.queued = [];
  ok(groupNow(T[0]).comparison.why === 'no reference run gave a result', 'none gave a result');
  [ref0, R[0], R[1], R[2]].forEach((id) => fs.unlinkSync(file(id)));
  ok(groupNow(T[0]).comparison.why === 'the reference was deleted' && groupNow(T[0]).comparison.reference === null, 'the reference group is gone');
  // the routes: the start route answers a Run again with every new run and the time; the single view carries the run lines
  {
    const routes = {};
    const audits = [];
    const app = { get: (p, ...h) => { routes[`GET ${p}`] = h[h.length - 1]; }, post: (p, ...h) => { routes[`POST ${p}`] = h[h.length - 1]; } };
    const json = (res, body, status) => { res.body = body; res.status = status || 200; };
    bt.install(app, { root: groot, jobs: sj, workers: GW, guard: () => {}, jsonBody: () => {}, csrf: () => {}, safe: (fn) => fn, json,
      reply: (res, r, extra = {}) => (r.ok ? json(res, { ok: true, message: r.message, ...extra }) : json(res, { error: r.message }, r.status)),
      audit: { record: (...a) => audits.push(a) } });
    const res = {};
    routes['POST /api/admin/backtests/start']({ body: { rerunOf: T[0], repeats: 1 }, user: { name: 'erin' } }, res);
    ok(res.status === 200 && res.body.ok && res.body.ids.length === 1 && res.body.id === res.body.ids[0] && same(res.body.references, []) && res.body.rerunOf === try0 && res.body.through === '2026-12-14'
      && res.body.repeats === 1 && res.body.estimateSeconds === 5400 && /the reference is not repeated \(the reference was deleted\), and there is no finished reference run to read the runs against: start a new backtest to get a reference\./.test(res.body.message) && /About 1\.5 hours/.test(res.body.message),
    `the route's answer for Run again: ${JSON.stringify(res.body)}`);
    ok(audits.length === 1 && audits[0][0] === 'backtest.started' && new RegExp(`rerunOf ${try0} \\(from ${T[0]}\\) repeats 1 ids ${res.body.id}$`).test(audits[0][3]), `audited as a start: ${audits[0][3]}`);
    const bad = {};
    routes['POST /api/admin/backtests/start']({ body: { rerunOf: seeded.id }, user: { name: 'erin' } }, bad);
    ok(bad.status === 400 && /a repeat of Markov gives the same result/.test(bad.body.error) && audits.length === 1, 'a refusal: its status and sentence, no audit line');
    const one = {};
    routes['GET /api/admin/backtests/:id']({ params: { id: T[0] } }, one);
    ok(one.body.group.head === T[0] && one.body.group.runs.some((l) => l.id === res.body.id && l.reason === 'queued') && one.body.result.days.length === 3 && one.body.replay.values.lstm_units === 16,
      'GET /:id of a head: the group with a line a run');
    const plainStart = {};
    routes['POST /api/admin/backtests/start']({ body: { game: 'lotto', row: 'Markov Model', days: 5 }, user: { name: 'erin' } }, plainStart);
    ok(plainStart.body.ok && typeof plainStart.body.id === 'string' && plainStart.body.ids === undefined && plainStart.body.estimateSeconds === undefined, 'an ordinary start answers as before');
  }
  fs.rmSync(groot, { recursive: true, force: true });

  // --- the reference of a Run again is the group's, whichever run was clicked (18 Dec 2026) ------------------------
  {
    const sroot = fs.mkdtempSync(path.join(os.tmpdir(), 'backtests-again-ref-'));
    fs.writeFileSync(path.join(sroot, 'bestParams_pick3.json'), JSON.stringify({ lstm_units: 64, dropout: 0.4 }));
    const sg = gpuWorker();
    const SW = { lane: (k) => (k === 'gpu' ? sg : noCpuLane) };
    const done = finishIn(sroot);
    const rec = (id) => bt.readRecord(sroot, id);
    const run = (body, at, W = SW) => bt.start(sroot, body, 'erin', sj, new Date(at), W);
    const shaB = 'b'.repeat(64);
    // a try and its reference, then Run again x2: T1/R1 and T2/R2. R1 fails.
    const s0 = bt.start(sroot, { game: 'pick3', row: ROW, days: 3, tried: { lstm_units: 16 } }, 'dana', sj, new Date('2026-12-15T10:00:00Z'), SW);
    const sTry = s0.id;
    const sRef = `${sTry}-ref`;
    done(sRef, { score: 0.010, profits: [-4, -4, -4], matched: 3, values: refValues });
    done(sTry, { score: 0.020, profits: [-4, 46, -4], matched: 6, values: tryValues, extra: { tried: triedLines } });
    sg.queued = [];
    const s1 = run({ rerunOf: sTry, repeats: 2 }, '2026-12-16T09:00:00Z');
    const [T1, T2] = s1.ids;
    const [R1, R2] = s1.references;
    // 20 Dec 2026: the first runs hold a fingerprint (a group without one is repeated once at a time, and a run whose
    // own fingerprint differs from its group's is left out as 'other data')
    ok(s1.ok && rec(T1).replay.dataSha256 === FP0 && rec(R1).replay.dataSha256 === FP0, 'the repeats carry the first runs\' fingerprint of the data');
    done(T1, { score: 0.026, profits: [-4, -4, 76], matched: 7, values: tryValues });
    done(T2, { score: 0.014, profits: [-4, -4, -4], matched: 8, values: tryValues });
    done(R2, { score: 0.012, profits: [-4, 46, -4], matched: 3, values: { ...refValues }, seconds: 1800 });
    bt.writeRecord(sroot, { ...rec(R1), status: 'failed', error: 'CUDA out of memory' });
    sg.queued = [];
    // T1's own reference is the failed R1: the group's reference group still holds finished runs, so the reference
    // is repeated - from the oldest of them - whichever of the three runs is clicked
    const outcome = (from, at, body = {}) => {
      const r = run({ rerunOf: from, ...body }, at);
      const mine = rec(r.id);
      const theirs = r.references && r.references.length ? rec(r.references[0]) : null;
      const view = { ok: r.ok, message: r.message, references: (r.references || []).length, reference: theirs ? 'its own repeat' : mine.reference, rerunOf: mine.rerunOf, sha: mine.replay.dataSha256 || null,
        ref: theirs ? { rerunOf: theirs.rerunOf, values: theirs.replay.values, sha: theirs.replay.dataSha256 || null, referenceFor: theirs.referenceFor === r.id } : null, estimateSeconds: r.estimateSeconds };
      [r.id, ...(r.references || [])].forEach((id) => fs.unlinkSync(path.join(sroot, bt.DIR, `${id}.json`)));
      sg.queued = [];
      return view;
    };
    const fromFirst = outcome(sTry, '2026-12-16T12:00:00Z');
    const fromT1 = outcome(T1, '2026-12-16T12:00:00Z');
    const fromT2 = outcome(T2, '2026-12-16T12:00:00Z');
    ok(fromT1.ok && fromT1.references === 1 && fromT1.ref.rerunOf === sRef && same(fromT1.ref.values, refValues) && fromT1.ref.referenceFor && fromT1.rerunOf === sTry
      && /^1 run of LSTM Base on pick3 queued, each behind a run of the served values \(1 reference run\), on the 3 draws up to 2026-12-14\. About 2 hours/.test(fromT1.message) && fromT1.estimateSeconds === 7200,
    `Run again from a repeat whose own reference failed: the group's oldest finished reference run is repeated (${fromT1.message})`);
    ok(same(fromFirst, fromT1) && same(fromT2, fromT1), 'the same outcome from the first run, from the repeat whose reference failed and from the other repeat');
    ok(fromT1.sha === FP0 && fromT1.ref.sha === FP0, 'the fingerprint of the data is the group\'s: that of its oldest counted run that holds one, whichever run was clicked');
    // not repeated: the new run names the oldest finished reference run, not the clicked run's own (failed) one
    const asked = outcome(T1, '2026-12-16T12:01:00Z', { withReference: false });
    ok(asked.references === 0 && asked.reference === sRef && /not repeated \(as asked\), so each run is read against the oldest finished reference run/.test(asked.message)
      && same(outcome(sTry, '2026-12-16T12:01:00Z', { withReference: false }), asked) && same(outcome(T2, '2026-12-16T12:01:00Z', { withReference: false }), asked),
    `withReference false from any run: read against the oldest finished reference run (${asked.message})`);
    // the first reference deleted: the reference group still holds the finished R2 - repeated from it, from any run
    fs.unlinkSync(path.join(sroot, bt.DIR, `${sRef}.json`));
    const gone = outcome(sTry, '2026-12-16T12:02:00Z');
    ok(gone.references === 1 && gone.ref.rerunOf === sRef && same(gone.ref.values, refValues) && gone.estimateSeconds === 3600 + 1800 && same(outcome(T2, '2026-12-16T12:02:00Z'), gone)
      && same(outcome(T1, '2026-12-16T12:02:00Z'), gone), 'the first reference deleted: its group\'s finished repeat is repeated, from any run, in the same reference group');
    const goneAsked = outcome(sTry, '2026-12-16T12:03:00Z', { withReference: false });
    ok(goneAsked.reference === R2 && same(outcome(T1, '2026-12-16T12:03:00Z', { withReference: false }), goneAsked), 'and without a repeat the new run names that finished repeat');
    // no finished reference run left: none is repeated, the new run names the reference group's head, the message says so
    bt.writeRecord(sroot, { ...rec(R2), status: 'failed', error: 'CUDA out of memory' });
    const none = outcome(T2, '2026-12-16T12:04:00Z');
    ok(none.references === 0 && none.reference === R1 && /not repeated \(no reference run gave a result\), and there is no finished reference run to read the runs against: start a new backtest to get a reference\./.test(none.message)
      && same(outcome(sTry, '2026-12-16T12:04:00Z'), none) && same(outcome(T1, '2026-12-16T12:04:00Z'), none), `no finished reference run: said, from any run (${none.message})`);
    // a run that is itself left out of its group's figures keeps its own reference, and the message says why
    done(R2, { score: 0.012, profits: [-4, 46, -4], matched: 3, values: refValues });
    bt.writeRecord(sroot, { id: 'pick3-odd', game: 'pick3', row: ROW, days: 3, values: 'served', status: 'queued', worker: 'gpu', requestedAt: '2026-12-16T11:00:00.000Z', rerunOf: sTry, through: '2026-12-14', reference: R1, tried: triedLines });
    done('pick3-odd', { score: 0.9, profits: [900, 900, 900], matched: 9, values: { ...tryValues, dropout: 0.2 }, sha: shaB });
    const odd = outcome('pick3-odd', '2026-12-16T12:05:00Z');
    ok(odd.references === 0 && odd.reference === R1 && odd.sha === shaB
      && /not repeated \(this run is left out of its group's figures: other values\), so each run is read against the reference of the run it was started from\./.test(odd.message), `a left-out run: ${odd.message}`);
    fs.unlinkSync(path.join(sroot, bt.DIR, 'pick3-odd.json'));

    // the route audits a Run again that was taken back while one of its runs had started: that run stays
    {
      const routes = {};
      const audits = [];
      const app = { get: () => {}, post: (p, ...h) => { routes[p] = h[h.length - 1]; } };
      const json = (res, body, status) => { res.body = body; res.status = status || 200; };
      const lane = gpuWorker();
      let n = 0;
      lane.queue = (id) => { n += 1; if (n === 1) { lane.current = { id, runId: 'gpu-run-9' }; return { ok: true, status: 200, message: 'Backtest started' }; } return { ok: false, status: 409, message: 'the schedule is disabled' }; };
      lane.cancel = () => ({ ok: false, status: 409, message: 'that run is not in the queue' });
      bt.install(app, { root: sroot, jobs: sj, workers: { lane: (k) => (k === 'gpu' ? lane : noCpuLane) }, guard: () => {}, jsonBody: () => {}, csrf: () => {}, safe: (fn) => fn, json,
        reply: (res, r, extra = {}) => (r.ok ? json(res, { ok: true, message: r.message, ...extra }) : json(res, { error: r.message }, r.status)), audit: { record: (...a) => audits.push(a) } });
      const res = {};
      routes['/api/admin/backtests/start']({ body: { rerunOf: sTry }, user: { name: 'erin' } }, res);
      ok(res.status === 409 && /^Nothing was queued: the schedule is disabled \(pick3-lstm-base-model-\d{14}-ref had started already and is still running: stop it on the Backtests page\)$/.test(res.body.error)
        && audits.length === 1 && audits[0][0] === 'backtest.started' && /not queued \(the schedule is disabled\); pick3-lstm-base-model-\d{14}-ref had started already and is still running/.test(audits[0][3]),
      `a half-queued Run again: the refusal says the run is still running, and the run that stays is audited (${audits.length ? audits[0][3] : 'no audit line'})`);
      fs.readdirSync(path.join(sroot, bt.DIR)).filter((name) => rec(name.slice(0, -5)).status === 'queued').forEach((name) => fs.unlinkSync(path.join(sroot, bt.DIR, name)));
    }

    // --- no figure in common: the two sides have runs, but none of the three figures is held on both (18 Dec 2026) ---
    // a try without a score (validation share 0) whose repeat holds a profit per draw, beside an older reference
    // whose one total is a draw late and that holds no numbers matched
    const bare = datesTo(3, 14).map((date) => ({ date, hits: null, excess: null, verdict: 'unchecked', sameTicket: null }));
    const older = (id, values, hits, extra = {}) => bt.writeRecord(sroot, { id, game: 'pick3', row: ROW, days: 3, values: 'served', status: 'done', worker: 'gpu', ...extra,
      result: { score: null, tuning: { kind: 'skill_vs_counts', validation_share: 0, hits, hits_draws: 2 }, days: bare, values, fromDefault: [] } });
    older('pick3-late-ref', refValues, -8, { requestedAt: '2026-12-10T10:00:00.000Z' });
    older('pick3-late-try', tryValues, 72, { requestedAt: '2026-12-10T11:00:00.000Z', reference: 'pick3-late-ref', tried: triedLines });
    bt.writeRecord(sroot, { id: 'pick3-late-try-b', game: 'pick3', row: ROW, days: 3, values: 'served', status: 'queued', worker: 'gpu', requestedAt: '2026-12-16T13:00:00.000Z', rerunOf: 'pick3-late-try', through: '2026-12-14',
      reference: 'pick3-late-ref', tried: triedLines });
    done('pick3-late-try-b', { score: null, profits: [-4, 46, -4], matched: 5, values: tryValues });
    const lateGroup = () => bt.viewOf(rec('pick3-late-try'), sg.backtestState(), { root: sroot }).group;
    let late = lateGroup();
    ok(late.counts.counted === 2 && late.figures.score === null && late.figures.tickets.n === 1 && late.figures.matched.n === 1, 'the try\'s group: two runs count, one holds a profit and numbers matched, neither a score');
    ok(late.comparison.why === 'the runs of the two sides hold no figure in common' && late.comparison.figures === null && late.comparison.unit === null && same(late.comparison.runs, { try: 2, reference: 1 })
      && late.comparison.reference === 'pick3-late-ref', `runs on both sides and no figure that both hold: the comparison says why (${JSON.stringify(late.comparison)})`);
    // a reference run on the new footing ends it
    bt.writeRecord(sroot, { id: 'pick3-late-ref-b', game: 'pick3', row: ROW, days: 3, values: 'served', status: 'queued', worker: 'gpu', requestedAt: '2026-12-16T12:59:00.000Z', rerunOf: 'pick3-late-ref', through: '2026-12-14' });
    done('pick3-late-ref-b', { score: null, profits: [-4, -4, -4], matched: 3, values: refValues });
    late = lateGroup();
    ok(late.comparison.why === null && late.comparison.figures.score === null && late.comparison.figures.tickets.difference === 50 && late.comparison.figures.tickets.kind === 'one run a side'
      && late.comparison.figures.matched.difference === 2 && same(late.comparison.runs, { try: 2, reference: 2 }), 'with a reference run that holds them the figures are there, each on the runs that hold it');
    fs.rmSync(sroot, { recursive: true, force: true });
  }

  // --- the first reference deleted while the try's runs all name it (18 Dec 2026): its group's repeats still count ----
  {
    const droot = fs.mkdtempSync(path.join(os.tmpdir(), 'backtests-again-deleted-'));
    fs.writeFileSync(path.join(droot, 'bestParams_pick3.json'), JSON.stringify({ lstm_units: 64, dropout: 0.4 }));
    const dg = gpuWorker();
    const DW = { lane: (k) => (k === 'gpu' ? dg : noCpuLane) };
    const done = finishIn(droot);
    const rec = (id) => bt.readRecord(droot, id);
    const gone = (id) => fs.unlinkSync(path.join(droot, bt.DIR, `${id}.json`));
    const run = (body, at) => { const r = bt.start(droot, body, 'erin', sj, new Date(at), DW); dg.queued = []; return r; };
    const dTry = run({ game: 'pick3', row: ROW, days: 3, tried: { lstm_units: 16 } }, '2026-12-15T10:00:00Z').id;
    const dRef = `${dTry}-ref`;
    done(dRef, { score: 0.010, profits: [-4, -4, -4], matched: 3, values: refValues });
    done(dTry, { score: 0.020, profits: [-4, 46, -4], matched: 6, values: tryValues, extra: { tried: triedLines } });
    // the reference itself run again twice, then the try twice without a reference repeat: every run of the try names dRef
    const a = run({ rerunOf: dRef, repeats: 2 }, '2026-12-16T09:00:00Z');
    a.ids.forEach((id, i) => done(id, { score: 0.011 + i * 0.002, profits: [-4, -4, 46], matched: 4, values: refValues, seconds: 1800 }));
    const b = run({ rerunOf: dTry, repeats: 2, withReference: false }, '2026-12-16T10:00:00Z');
    b.ids.forEach((id, i) => done(id, { score: 0.021 + i * 0.002, profits: [-4, -4, 46], matched: 5, values: tryValues }));
    const cmp = () => bt.viewOf(rec(dTry), dg.backtestState(), { root: droot }).group.comparison;
    ok(b.ids.every((id) => rec(id).reference === dRef) && cmp().why === null && same(cmp().runs, { try: 3, reference: 3 }), 'three runs of the try, all naming the first reference, against its group of three');
    gone(dRef);
    // reference scores left: 0.011, 0.013 -> mean 0.012; the try's 0.020, 0.021, 0.023 -> mean 0.021333: difference 0.009333
    let c = cmp();
    ok(c.why === null && same(c.runs, { try: 3, reference: 2 }) && c.reference === dRef && c.head === a.ids[0] && c.figures.score.nRef === 2 && near(c.figures.score.reference.mean, 0.012)
      && near(c.figures.score.difference, 0.064 / 3 - 0.012), `the first reference deleted, no run names a surviving one: the group keyed by its id still gives the reference runs (${JSON.stringify({ why: c.why, runs: c.runs })})`);
    const again = run({ rerunOf: dTry }, '2026-12-16T11:00:00Z');
    ok(again.ok && again.references.length === 1 && rec(again.references[0]).rerunOf === dRef && same(rec(again.references[0]).replay.values, refValues) && rec(again.id).reference === again.references[0]
      && again.estimateSeconds === 3600 + 1800 && /^1 run of LSTM Base on pick3 queued, each behind a run of the served values \(1 reference run\), on the 3 draws up to 2026-12-14\. About 1\.5 hours/.test(again.message),
    `Run again then repeats the reference from its oldest finished repeat: ${again.message}`);
    [again.id, ...again.references].forEach(gone);
    const asked = run({ rerunOf: b.ids[1], withReference: false }, '2026-12-16T11:01:00Z');
    ok(asked.ok && same(asked.references, []) && rec(asked.id).reference === a.ids[0] && /not repeated \(as asked\), so each run is read against the oldest finished reference run\./.test(asked.message),
      `and without a repeat the new run names that finished repeat: ${asked.message}`);
    gone(asked.id);
    // the try alone (no repeats of its own): the same answer
    b.ids.forEach(gone);
    const alone = run({ rerunOf: dTry }, '2026-12-16T11:02:00Z');
    ok(alone.ok && alone.references.length === 1 && rec(alone.references[0]).rerunOf === dRef && !/not repeated/.test(alone.message), `a try without repeats whose reference was deleted: ${alone.message}`);
    [alone.id, ...alone.references].forEach(gone);
    // the whole reference group gone: deleted, said, and a reference needs a new backtest
    a.ids.forEach(gone);
    const none = run({ rerunOf: dTry }, '2026-12-16T11:03:00Z');
    ok(none.ok && same(none.references, []) && rec(none.id).reference === dRef
      && /not repeated \(the reference was deleted\), and there is no finished reference run to read the runs against: start a new backtest to get a reference\./.test(none.message)
      && cmp().why === 'the reference was deleted' && cmp().reference === null && same(cmp().runs, { try: 1, reference: 0 }), `no run left in the reference group: ${none.message}`);
    fs.rmSync(droot, { recursive: true, force: true });
  }

  // --- a try whose reference walked other draws (18 Dec 2026): Run again runs the reference's values on the try's draws ---
  {
    const oroot = fs.mkdtempSync(path.join(os.tmpdir(), 'backtests-again-draws-'));
    fs.writeFileSync(path.join(oroot, 'bestParams_pick3.json'), JSON.stringify({ lstm_units: 64, dropout: 0.4 }));
    const og = gpuWorker();
    const OW = { lane: (k) => (k === 'gpu' ? og : noCpuLane) };
    const done = finishIn(oroot);
    const rec = (id) => bt.readRecord(oroot, id);
    const gone = (id) => fs.unlinkSync(path.join(oroot, bt.DIR, `${id}.json`));
    const run = (body, at) => bt.start(oroot, body, 'erin', sj, new Date(at), OW);
    const view = (id, full = false) => bt.viewOf(rec(id), og.backtestState(), { root: oroot, full });
    const shaA = 'a'.repeat(64);
    const shaB = 'b'.repeat(64);
    const on15 = { last: 15, through: '2026-12-15', sha: shaB };
    // the reference walked the draws up to 14 Dec, the try those up to 15 Dec: a draw came in between the two
    const oTry = run({ game: 'pick3', row: ROW, days: 3, tried: { lstm_units: 16 } }, '2026-12-15T10:00:00Z').id;
    const oRef = `${oTry}-ref`;
    done(oRef, { score: 0.010, profits: [-4, -4, -4], matched: 3, values: refValues, seconds: 1800, sha: shaA });
    done(oTry, { score: 0.020, profits: [-4, 46, -4], matched: 6, values: tryValues, extra: { tried: triedLines }, ...on15 });
    og.queued = [];
    ok(view(oTry).reference.why === 'not the same draws: a draw came in between the two runs' && view(oTry).group === null, 'the try\'s own reference is on other draws');
    // a repeat of the reference on its own draws waits: it will not be on the try's draws, so it is not waited for
    const own14 = run({ rerunOf: oRef }, '2026-12-16T08:00:00Z');
    ok(own14.ok && own14.through === '2026-12-14' && rec(own14.id).through === '2026-12-14' && rec(own14.id).replay.dataSha256 === shaA, 'Run again on the reference: its own draws and its own fingerprint');
    // without the tick: nothing to read the runs against on these draws, said
    const unticked = run({ rerunOf: oTry, withReference: false }, '2026-12-16T08:30:00Z');
    ok(unticked.ok && same(unticked.references, []) && rec(unticked.id).reference === oRef
      && /; the reference is not repeated \(as asked\), and there is no finished reference run on the same draws to read the runs against\. About 1 hour/.test(unticked.message), `withReference false on such a try: ${unticked.message}`);
    gone(unticked.id);
    og.queued = [own14.id];
    // Run again x2: the reference's values are queued on the try's draws, in front of each run
    const r = run({ rerunOf: oTry, repeats: 2 }, '2026-12-16T09:00:00Z');
    const [N1, N2] = r.ids || [];
    const [F1, F2] = r.references || [];
    ok(r.ok && r.references.length === 2 && r.through === '2026-12-15' && same(og.queued, [own14.id, F1, N1, F2, N2]) && r.estimateSeconds === 2 * (3600 + 1800)
      && r.message === `2 runs of LSTM Base on pick3 queued, each behind a run of the served values (2 reference runs: no finished reference run can be used on these draws, so the values of ${oRef} are run on them), on the 3 draws up to 2026-12-15. About 3 hours on the GPU worker, one after the other.`,
    `Run again on a try whose reference walked other draws: ${r.message}`);
    ok(rec(F1).rerunOf === oRef && rec(F1).through === '2026-12-15' && same(rec(F1).replay, { values: refValues, fromDefault: ['windowSize'], dataSha256: shaB }) && rec(F1).referenceFor === N1 && rec(F1).tried === undefined
      && rec(F1).reference === undefined && rec(F1).days === 3 && rec(F2).rerunOf === oRef && rec(F2).through === '2026-12-15',
    'the reference runs: in the reference\'s group, on the try\'s pin, with the reference\'s values and the try group\'s fingerprint of the data');
    ok(rec(N1).rerunOf === oTry && rec(N1).reference === F1 && rec(N2).reference === F2 && rec(N1).through === '2026-12-15' && rec(N1).replay.dataSha256 === shaB && same(rec(N1).replay.values, tryValues),
      'the try\'s repeats: each reads against the reference run queued in front of it');
    let c = view(oTry).group.comparison;
    ok(c.why === 'waiting for a reference run' && same(c.runs, { try: 1, reference: 0 }) && c.reference === oRef && c.figures === null, 'while they wait the comparison says so');
    // meanwhile no second batch of reference runs is queued: one is on its way
    const early = run({ rerunOf: oTry }, '2026-12-16T09:30:00Z');
    ok(early.ok && same(early.references, []) && /not repeated \(waiting for a reference run\), and there is no finished reference run to read the runs against\. About/.test(early.message), `a Run again while those wait: ${early.message}`);
    gone(early.id);
    // they finish. The try: 0.020, 0.026, 0.014 -> mean 0.020, se 0.006 / sqrt(3). The reference on these draws: 0.011,
    // 0.013 -> mean 0.012, se 0.001 - the first reference run (0.010, on the draws up to 14 Dec) is not in it.
    // difference 0.008, se sqrt(12e-6 + 1e-6); 3 against 2 is not more than twice: Welch 169 / 73 = 2.32, floored to 2
    done(F1, { score: 0.011, profits: [-4, -4, -4], matched: 3, values: refValues, seconds: 1800, ...on15 });
    done(F2, { score: 0.013, profits: [-4, 46, -4], matched: 4, values: refValues, seconds: 1800, ...on15 });
    done(N1, { score: 0.026, profits: [-4, -4, 76], matched: 7, values: tryValues, ...on15 });
    done(N2, { score: 0.014, profits: [-4, -4, -4], matched: 8, values: tryValues, ...on15 });
    og.queued = [own14.id];
    c = view(oTry).group.comparison;
    ok(c.why === null && same(c.runs, { try: 3, reference: 2 }) && c.reference === oRef && c.head === oRef && c.unit === 'eur', `the new reference runs count for this try: ${JSON.stringify(c.runs)}`);
    ok(near(c.figures.score.difference, 0.008) && c.figures.score.reference.n === 2 && near(c.figures.score.reference.mean, 0.012) && near(c.figures.score.se, Math.sqrt(0.000013)) && c.figures.score.df === 2
      && c.figures.score.verdict === 'too few runs to tell' && near(c.figures.tickets.difference, 94 / 3 - 13) && c.figures.matched.difference === 7 - 3.5,
    `the comparison is on the try's draws alone: the first reference run is not in it (${JSON.stringify(c.figures.score)})`);
    ok(view(N1).reference.id === F1 && view(N1).reference.comparable && view(N1).reference.why === null, 'a repeat against its own reference run, draw by draw: the same draws');
    // the reference group's own figures: its first run and what walked the same draws; the runs on the try's draws are listed as other draws
    og.queued = [];
    done(own14.id, { score: 0.016, profits: [-4, 46, -4], matched: 5, values: refValues, sha: shaA });
    const rg = view(oRef, true).group;
    ok(rg.through === '2026-12-14' && same(rg.counts, { runs: 4, done: 4, counted: 2, queued: 0, running: 0, leftOut: 2 }) && rg.figures.score.n === 2 && near(rg.figures.score.mean, 0.013) && rg.comparison === null
      && same(rg.runs.map((l) => [l.id, l.reason]), [[oRef, null], [own14.id, null], [F1, 'other draws'], [F2, 'other draws']]),
    `the reference group's own figures keep to its first run's draws: ${JSON.stringify(rg.counts)}`);
    ok(same(view(oTry).group.comparison.runs, { try: 3, reference: 2 }) && near(view(oTry).group.comparison.figures.score.reference.mean, 0.012), 'and a reference run on the reference\'s own draws changes nothing for this try');
    // from here on it is the normal case: the oldest usable reference run is repeated, from any run of the group
    const next = run({ rerunOf: N2 }, '2026-12-16T12:00:00Z');
    ok(next.ok && next.references.length === 1 && rec(next.references[0]).rerunOf === oRef && rec(next.references[0]).through === '2026-12-15' && rec(next.references[0]).replay.dataSha256 === shaB
      && next.message === '1 run of LSTM Base on pick3 queued, each behind a run of the served values (1 reference run), on the 3 draws up to 2026-12-15. About 1.5 hours on the GPU worker, one after the other.',
    `once a reference run is on the try's draws, Run again repeats that one: ${next.message}`);
    [next.id, ...next.references].forEach(gone);
    og.queued = [];
    // Run again on a reference run of the try's draws stays on those draws; on the first reference run, on its own
    const more = run({ rerunOf: F1 }, '2026-12-16T12:01:00Z');
    ok(more.ok && more.through === '2026-12-15' && rec(more.id).rerunOf === oRef && rec(more.id).replay.dataSha256 === shaB && same(more.references, []) && run({ rerunOf: oRef }, '2026-12-16T12:02:00Z').through === '2026-12-14',
      'Run again on a reference run keeps that run\'s draws');
    fs.rmSync(oroot, { recursive: true, force: true });

    // no finished reference run whose values fit: none is queued, and the message says a reference needs a new backtest
    const nroot = fs.mkdtempSync(path.join(os.tmpdir(), 'backtests-again-nofit-'));
    fs.writeFileSync(path.join(nroot, 'bestParams_pick3.json'), JSON.stringify({ lstm_units: 64, dropout: 0.4 }));
    const ng = gpuWorker();
    const NW = { lane: (k) => (k === 'gpu' ? ng : noCpuLane) };
    const nTry = bt.start(nroot, { game: 'pick3', row: ROW, days: 3, tried: { lstm_units: 16 } }, 'erin', sj, new Date('2026-12-15T10:00:00Z'), NW).id;
    finishIn(nroot)(`${nTry}-ref`, { score: 0.010, profits: [-4, -4, -4], matched: 3, values: { ...refValues, dropout: 0.5 } });
    finishIn(nroot)(nTry, { score: 0.020, profits: [-4, 46, -4], matched: 6, values: tryValues, extra: { tried: triedLines }, ...on15 });
    ng.queued = [];
    const nofit = bt.start(nroot, { rerunOf: nTry, repeats: 2 }, 'erin', sj, new Date('2026-12-16T09:00:00Z'), NW);
    ok(nofit.ok && same(nofit.references, []) && nofit.ids.length === 2 && bt.readRecord(nroot, nofit.id).reference === `${nTry}-ref` && same(ng.queued, nofit.ids)
      && /; the reference is not repeated \(no reference run on the same draws\), and no finished reference run has values that can be repeated on these draws: start a new backtest to get a reference\. About 2 hours/.test(nofit.message),
    `the reference walked other draws with other served values: ${nofit.message}`);
    ok(bt.viewOf(bt.readRecord(nroot, nTry), ng.backtestState(), { root: nroot }).group.comparison.why === 'no reference run on the same draws', 'and the comparison says why');
    fs.rmSync(nroot, { recursive: true, force: true });
  }

  // --- a first run without a fingerprint of its data (20 Dec 2026) ----------------------------------------------------
  // Records from before 18 Dec 2026 hold no result.dataSha256. Their repeats run unchecked and say so; the first
  // unchecked repeat's own fingerprint is what the later repeats are checked against, marked as taken at that repeat.
  {
    const froot = fs.mkdtempSync(path.join(os.tmpdir(), 'backtests-again-nofp-'));
    fs.writeFileSync(path.join(froot, 'bestParams_pick3.json'), JSON.stringify({ lstm_units: 64, dropout: 0.4 }));
    fs.writeFileSync(path.join(froot, 'bestParams_lotto.json'), JSON.stringify({ markovAlpha: 0.5 }));
    const fg = gpuWorker();
    const FW = { lane: (k) => (k === 'gpu' ? fg : noCpuLane) };
    const done = finishIn(froot);
    const rec = (id) => bt.readRecord(froot, id);
    const gone = (id) => fs.unlinkSync(path.join(froot, bt.DIR, `${id}.json`));
    const run = (body, at) => bt.start(froot, body, 'erin', sj, new Date(at), FW);
    const view = (id, full = false) => bt.viewOf(rec(id), fg.backtestState(), { root: froot, full });
    const listed = (id) => bt.list(froot, sj.backtestState(), fg.backtestState()).backtests.find((b) => b.id === id);
    const shaA = 'a'.repeat(64);
    const shaB = 'b'.repeat(64);
    const WORDS = ['noFingerprint', 'dataSha256From', 'dataChecked'];
    const silent = (o) => !WORDS.some((w) => JSON.stringify(o).includes(w));

    // an old try and its reference: no fingerprint on either
    const oldTry = run({ game: 'pick3', row: ROW, days: 3, tried: { lstm_units: 16 } }, '2026-12-10T10:00:00Z').id;
    const oldRef = `${oldTry}-ref`;
    done(oldRef, { score: 0.010, profits: [-4, -4, -4], matched: 3, values: refValues, through: null });
    done(oldTry, { score: 0.020, profits: [-4, 46, -4], matched: 6, values: tryValues, extra: { tried: triedLines }, through: null });
    fg.queued = [];
    ok(view(oldTry).noFingerprint === true, 'a finished run without a fingerprint says so before any repeat');
    ok(view(oldRef).noFingerprint === true, 'and so does its reference');
    ok(listed(oldTry).noFingerprint === true, 'the list carries the word too');
    ok(view(oldTry, true).noFingerprint === true, 'and so does the single view');
    ok(view(oldTry).noFingerprintServedOnly === undefined && listed(oldTry).noFingerprintServedOnly === undefined, 'both sides without one: the word is not about the served values alone');
    ok(view(oldTry).group === null, 'a run without repeats has no group to say it on');

    // the first Run again: nothing to check against, so one run at a time (20 Dec 2026)
    const ONCE = 'The first run has no data fingerprint: it is repeated once first, and that repeat\'s data becomes the reference. Ask again for more once it has finished.';
    const WAIT = 'The first run has no data fingerprint and its unchecked repeat has not finished yet: ask again once it has, as that repeat\'s data becomes the reference.';
    const files = () => fs.readdirSync(path.join(froot, bt.DIR)).length;
    const before = files();
    const many = run({ rerunOf: oldTry, repeats: 3 }, '2026-12-20T08:00:00Z');
    ok(!many.ok && many.status === 409 && many.message === ONCE, `more than one run is refused: ${many.message}`);
    ok(files() === before && fg.queued.length === 0, 'and nothing is written or queued');
    const one = run({ rerunOf: oldTry }, '2026-12-20T09:00:00Z');
    const N1 = one.id;
    const F1 = one.references[0];
    ok(one.ok && one.references.length === 1, `Run again on such a run is not refused: ${one.message}`);
    const queuedNow = [...fg.queued];
    [oldTry, oldRef].forEach((id) => [{}, { withReference: false }].forEach((body) => {
      const waits = run({ rerunOf: id, ...body }, '2026-12-20T09:30:00Z');
      ok(!waits.ok && waits.status === 409 && waits.message === WAIT, `while that repeat waits, no other is queued (from ${id}, ${JSON.stringify(body)}): ${waits.message}`);
    }));
    ok(same(fg.queued, queuedNow), 'and the queue is as it was');
    // running, not only queued (20 Dec 2026): the reference's repeat has finished, the try's own repeat runs
    {
      const refWas = rec(F1);
      done(F1, { score: 0.012, profits: [-4, 46, -4], matched: 4, values: refValues, sha: shaA, unchecked: true });
      fg.queued = queuedNow.filter((id) => id !== N1 && id !== F1);
      fg.current = { id: N1, runId: 'gpu-run-n1' };
      ok(view(N1).status === 'running', 'the try\'s repeat is running');
      [{}, { withReference: false }].forEach((body) => {
        const waits = run({ rerunOf: oldTry, ...body }, '2026-12-20T09:40:00Z');
        ok(!waits.ok && waits.status === 409 && waits.message === WAIT, `while that repeat runs, no other is queued (${JSON.stringify(body)}): ${waits.message}`);
      });
      ok(fg.queued.length === queuedNow.length - 2, 'and nothing is queued');
      bt.writeRecord(froot, refWas);
      fg.current = null;
      fg.queued = [...queuedNow];
    }
    ok(rec(N1).replay.dataSha256 === undefined, 'the first repeat carries no fingerprint: it runs unchecked');
    ok(rec(N1).replay.dataSha256From === undefined, 'and so no word on where one was taken');
    ok(rec(F1).replay.dataSha256 === undefined && rec(F1).replay.dataSha256From === undefined, 'the same for the reference\'s repeat');
    ok(view(oldTry).group.noFingerprint === true, 'the group says it while its repeat waits');
    ok(view(N1).noFingerprint === undefined, 'a queued repeat cannot be run again: no word on it');

    // it finishes: RunBacktest.py wrote the fingerprint of its own cut copy and that it ran unchecked
    done(F1, { score: 0.012, profits: [-4, 46, -4], matched: 4, values: refValues, sha: shaA, unchecked: true, extra: { startedAt: '2026-12-20T09:05:00+00:00' } });
    done(N1, { score: 0.026, profits: [-4, -4, 76], matched: 7, values: tryValues, sha: shaA, unchecked: true, extra: { startedAt: '2026-12-20T10:05:00+00:00' } });
    fg.queued = [];
    ok(view(N1).noFingerprint === true, 'the finished unchecked repeat says it');
    ok(view(oldTry).noFingerprint === true, 'the first run still says it: it holds none itself');
    const g1 = view(oldTry, true).group;
    ok(g1.noFingerprint === true, 'the group\'s figures are labelled');
    ok(g1.counts.counted === 2, 'the unchecked repeat still counts in them');
    ok(g1.comparison.noFingerprint === true, 'the comparison with the served values is labelled: that side has no first-run fingerprint either');
    ok(g1.comparison.figures !== null && same(g1.comparison.runs, { try: 2, reference: 2 }), 'and it is still made');

    // the second Run again is checked against the fingerprint taken at the first repeat
    const two = run({ rerunOf: oldTry }, '2026-12-20T12:00:00Z');
    const N2 = two.id;
    const F2 = two.references[0];
    ok(rec(N2).replay.dataSha256 === shaA, 'a later repeat is checked: it carries the first repeat\'s fingerprint');
    ok(same(rec(N2).replay.dataSha256From, { run: N1, at: '2026-12-20T10:05:00+00:00' }), `marked as taken at that repeat, with its time: ${JSON.stringify(rec(N2).replay.dataSha256From)}`);
    ok(same(Object.keys(rec(N2).replay), ['values', 'fromDefault', 'dataSha256', 'dataSha256From']), 'the replay: the values, then the fingerprint and where it is from');
    ok(rec(F2).replay.dataSha256 === shaA && same(rec(F2).replay.dataSha256From, { run: F1, at: '2026-12-20T09:05:00+00:00' }), 'the reference\'s repeat likewise, from the reference\'s own unchecked repeat');
    [N2, F2].forEach(gone);
    fg.queued = [];
    const fromRepeat = run({ rerunOf: N1 }, '2026-12-20T12:00:00Z');
    ok(same(rec(fromRepeat.id).replay, { values: tryValues, fromDefault: ['windowSize'], dataSha256: shaA, dataSha256From: { run: N1, at: '2026-12-20T10:05:00+00:00' } }), 'the same from whichever run of the group was clicked');
    ok(two.message === '1 run of LSTM Base on pick3 queued, each behind a run of the served values (1 reference run), on the 3 draws up to 2026-12-14. About 2 hours on the GPU worker, one after the other.',
      `the answer of Run again is as it was: ${two.message}`);

    // the checked repeat finishes with the same fingerprint; then one fails on other data
    const N3 = fromRepeat.id;
    const F3 = fromRepeat.references[0];
    done(F3, { score: 0.011, profits: [-4, -4, -4], matched: 3, values: refValues, sha: shaA, extra: { startedAt: '2026-12-20T12:05:00+00:00' } });
    done(N3, { score: 0.014, profits: [-4, -4, -4], matched: 8, values: tryValues, sha: shaA, extra: { startedAt: '2026-12-20T13:05:00+00:00' } });
    fg.queued = [];
    ok(view(N3).noFingerprint === true, 'a repeat checked against a repeat\'s fingerprint is still not checked against the first run');
    ok(view(oldTry).group.noFingerprint === true && view(oldTry).group.counts.counted === 3, 'three runs count, and the label stays');
    const late = run({ rerunOf: oldTry, withReference: false }, '2026-12-21T09:00:00Z');
    const MISMATCH = 'ValueError: the training data up to 2026-12-14 is not what the repeat of 2026-12-20 read (the first run holds no fingerprint, so this one was taken at that repeat, and it differs: a row was changed, added or removed since) - the same draws cannot be walked again: start a new backtest';
    bt.writeRecord(froot, { ...rec(late.id), status: 'failed', error: MISMATCH });
    fg.queued = [];
    const g3 = view(oldTry, true).group;
    const lateLine = g3.runs.find((l) => l.id === late.id);
    ok(lateLine.counted === false && lateLine.reason === 'failed', 'a repeat that failed on other data is left out of the figures');
    ok(lateLine.error === MISMATCH, 'and its line carries the words of the mismatch');
    ok(g3.counts.counted === 3 && g3.counts.leftOut === 1, 'the figures are those of the runs before it');
    ok(view(late.id).noFingerprint === undefined, 'a failed run cannot be run again: no word on it');

    // the repeat the fingerprint was taken at is deleted: the next oldest hands the same mark on
    gone(N1);
    const after = run({ rerunOf: oldTry, withReference: false }, '2026-12-21T10:00:00Z');
    ok(rec(after.id).replay.dataSha256 === shaA, 'with the first repeat deleted the reference is the next run\'s fingerprint');
    ok(same(rec(after.id).replay.dataSha256From, { run: N1, at: '2026-12-20T10:05:00+00:00' }), 'still marked as taken at the deleted repeat: a checked repeat hands the mark on');
    gone(after.id);
    fg.queued = [];

    // a repeat written by the script of 18-19 Dec: a fingerprint without the word; its record tells that it ran unchecked
    const early = run({ game: 'pick3', row: 'GNN Model', days: 3 }, '2026-12-10T11:00:00Z').id;
    done(early, { score: 0.010, profits: [-4, -4, -4], matched: 3, values: refValues, through: null });
    fg.queued = [];
    const e1 = run({ rerunOf: early }, '2026-12-19T09:00:00Z').id;
    done(e1, { score: 0.012, profits: [-4, -4, -4], matched: 3, values: refValues, sha: shaB, extra: { startedAt: '2026-12-19T09:05:00+00:00' } });
    fg.queued = [];
    ok(rec(e1).result.dataChecked === undefined && view(e1).noFingerprint === true, 'no word in its result, and still told: its record handed it no fingerprint');
    const e2 = run({ rerunOf: early }, '2026-12-20T09:00:00Z').id;
    ok(same(rec(e2).replay.dataSha256From, { run: e1, at: '2026-12-19T09:05:00+00:00' }) && rec(e2).replay.dataSha256 === shaB, 'its fingerprint is handed on as taken at that repeat');
    // the result's own word is read first: unchecked, whatever its record was handed
    bt.writeRecord(froot, { ...rec(e2), startedAt: '2026-12-20T09:05:00+00:00', finishedAt: '2026-12-21T01:00:00+00:00', replay: { ...rec(e2).replay, dataSha256: shaB, dataSha256From: undefined } });
    done(e2, { score: 0.013, profits: [-4, -4, -4], matched: 3, values: refValues, sha: shaB, unchecked: true, extra: { startedAt: '2026-12-20T09:05:00+00:00' } });
    gone(e1);
    fg.queued = [];
    const e3 = run({ rerunOf: early }, '2026-12-20T15:00:00Z').id;
    ok(same(rec(e3).replay.dataSha256From, { run: e2, at: '2026-12-20T09:05:00+00:00' }), 'a result that says it ran unchecked is taken at its word, at the time it started (not when it ended)');
    // a time to name: when it ran, else when it ended, else when it was asked
    bt.writeRecord(froot, { ...rec(e2), startedAt: undefined, finishedAt: '2026-12-20T09:59:00+00:00' });
    gone(e3);
    fg.queued = [];
    const e4 = run({ rerunOf: early }, '2026-12-20T15:00:00Z').id;
    ok(rec(e4).replay.dataSha256From.at === '2026-12-20T09:59:00+00:00', 'without a start time the mark carries the time the repeat ended');
    bt.writeRecord(froot, { ...rec(e2), startedAt: undefined, finishedAt: undefined });
    gone(e4);
    fg.queued = [];
    ok(same(rec(run({ rerunOf: early }, '2026-12-20T15:00:00Z').id).replay.dataSha256From, { run: e2, at: null }), 'without either the mark names the repeat alone');
    // a group without a finished run has no figures to label
    const dead = run({ game: 'pick3', row: 'UnifiedLstmGruTcn Model', days: 3 }, '2026-12-10T11:30:00Z').id;
    done(dead, { score: 0.010, profits: [-4, -4, -4], matched: 3, values: refValues, through: null });
    fg.queued = [];
    run({ rerunOf: dead }, '2026-12-20T16:00:00Z');
    ok(view(dead).group.noFingerprint === true, 'a group of an old first run and a waiting repeat: labelled');
    bt.writeRecord(froot, { ...rec(dead), status: 'failed', error: 'CUDA out of memory', result: undefined });
    ok(view(dead).group !== null && view(dead).group.noFingerprint === undefined, 'no finished run left in it: no word');

    // --- nothing changes for a first run that holds a fingerprint ---
    const newRun = run({ game: 'pick3', row: 'Transformer Model', days: 3 }, '2026-12-19T10:00:00Z').id;
    done(newRun, { score: 0.010, profits: [-4, -4, -4], matched: 3, values: refValues, sha: shaA });
    fg.queued = [];
    ok(view(newRun).noFingerprint === undefined && !('noFingerprint' in view(newRun)), 'a run with a fingerprint carries no word');
    ok(silent(listed(newRun)), 'not in the list');
    ok(silent(view(newRun, true)), 'not in the single view');
    const n1 = run({ rerunOf: newRun, repeats: 2 }, '2026-12-20T10:00:00Z');
    ok(same(rec(n1.ids[0]).replay, { values: refValues, fromDefault: ['windowSize'], dataSha256: shaA }), 'its repeat carries the first run\'s fingerprint and nothing more, as before');
    done(n1.ids[0], { score: 0.012, profits: [-4, 46, -4], matched: 4, values: refValues, sha: shaA });
    fg.queued = [n1.ids[1]];
    ok(view(newRun, true).group.noFingerprint === undefined && silent(view(newRun, true).group), 'the group carries no word');
    ok(view(n1.ids[0]).noFingerprint === undefined, 'nor does the checked repeat');
    const n2 = run({ rerunOf: n1.ids[0] }, '2026-12-20T11:00:00Z');
    ok(same(rec(n2.id).replay, { values: refValues, fromDefault: ['windowSize'], dataSha256: shaA }), 'Run again from the checked repeat: the first run\'s fingerprint, not marked');
    // the first run's record deleted: its checked repeat stands for it, and its fingerprint is still a first run's
    gone(newRun);
    gone(n2.id);
    const n3 = run({ rerunOf: n1.ids[0] }, '2026-12-20T11:30:00Z');
    ok(same(rec(n3.id).replay, { values: refValues, fromDefault: ['windowSize'], dataSha256: shaA }), 'with the first run deleted, a checked repeat\'s fingerprint is still not marked as taken at a repeat');
    ok(view(n1.ids[0]).noFingerprint === undefined, 'and no word appears on what is left of the group');

    // a run that is left out of its group's figures is repeated with its own fingerprint: the word is about that one
    bt.writeRecord(froot, { id: 'pick3-odd', game: 'pick3', row: 'Transformer Model', days: 3, values: 'served', status: 'queued', worker: 'gpu', requestedAt: '2026-12-20T11:40:00.000Z', rerunOf: newRun, through: '2026-12-14' });
    done('pick3-odd', { score: 0.9, profits: [900, 900, 900], matched: 9, values: { ...refValues, dropout: 0.2 }, sha: shaB });
    ok(view(n1.ids[0], true).group.runs.find((l) => l.id === 'pick3-odd').reason === 'other values', 'a repeat with other values is left out of its group');
    ok(view('pick3-odd').noFingerprint === true, 'handed no fingerprint, it says so, in a group that holds one');
    ok(view(n1.ids[0]).noFingerprint === undefined, 'and the group\'s counted runs still carry no word');
    gone('pick3-odd');
    // a checked repeat whose own fingerprint could not be made: its repeats get the group's, so no word
    done(n1.ids[1], { score: 0.011, profits: [-4, -4, -4], matched: 3, values: refValues, sha: null });
    fg.queued = [];
    ok(rec(n1.ids[1]).result.dataSha256 === undefined && view(n1.ids[1]).noFingerprint === undefined, 'a counted run without a fingerprint of its own, in a group that holds a first run\'s: no word');
    // a try with a fingerprint against served values with one: no word on the group or its comparison
    // (4 draws: the served values of 3 draws have a finished run without a fingerprint in this folder)
    const fpValues = { ...refValues, dropout: 0.3 };
    const fpTry = run({ game: 'pick3', row: ROW, days: 4, tried: { dropout: 0.3 } }, '2026-12-19T12:00:00Z').id;
    done(`${fpTry}-ref`, { score: 0.010, profits: [-4, -4, -4, -4], matched: 3, values: refValues, sha: shaA });
    done(fpTry, { score: 0.020, profits: [-4, 46, -4, -4], matched: 6, values: fpValues, sha: shaA, extra: { tried: [{ key: 'dropout', value: 0.3, served: 0.4 }] } });
    fg.queued = [];
    const fp1 = run({ rerunOf: fpTry }, '2026-12-20T12:30:00Z');
    ok(fp1.ok && fp1.references.length === 1, `a try with a fingerprint is repeated with its reference: ${fp1.message}`);
    done(fp1.references[0], { score: 0.012, profits: [-4, 46, -4, -4], matched: 4, values: refValues, sha: shaA });
    done(fp1.id, { score: 0.026, profits: [-4, -4, 76, -4], matched: 7, values: fpValues, sha: shaA });
    fg.queued = [];
    ok(view(fpTry, true).group.comparison.figures !== null, 'the comparison of the two sides is made');
    ok(silent(view(fpTry, true)), 'and neither the run, its group nor the comparison carries a word');
    ok(silent(listed(fpTry)) && silent(listed(fp1.id)), 'nor do the list\'s lines');

    // --- nothing changes for a record that cannot be run again ---
    const seededRun = bt.start(froot, { game: 'lotto', row: 'Markov Model', days: 3 }, 'dana', sj, new Date('2026-12-10T12:00:00Z'), FW).id;
    bt.writeRecord(froot, { ...rec(seededRun), status: 'done', result: { score: 0.8, tuning: {}, days: dayLines([0, 0, 0]), values: { markovAlpha: 0.5 }, fromDefault: [] } });
    ok(silent(view(seededRun)) && silent(view(seededRun, true)), 'a seeded row: no word, though its result holds no fingerprint');
    const lockboxedRun = run({ game: 'pick3', row: 'TCN Base Model', days: 4 }, '2026-12-10T12:10:00Z').id;
    done(lockboxedRun, { score: 0.01, profits: [-4, -4, -4], matched: 3, values: refValues, through: null });
    ok(silent(view(lockboxedRun)), 'an old record whose draws cannot be told is refused by Run again: no word');
    const waiting = run({ game: 'pick3', row: 'Autoencoder Model', days: 3 }, '2026-12-10T12:20:00Z').id;
    ok(silent(view(waiting)), 'a queued run: no word');
    bt.writeRecord(froot, { ...rec(waiting), status: 'failed', error: 'CUDA out of memory' });
    ok(silent(view(waiting)), 'a failed run: no word');
    bt.writeRecord(froot, { ...rec(oldTry), status: 'stopped' });
    ok(view(oldTry).noFingerprint === undefined, 'a record that is not done says nothing, whatever it holds');
    fs.rmSync(froot, { recursive: true, force: true });
  }

  // --- other data, the two sides, and the reference of a first run without a fingerprint (20 Dec 2026) -------------
  {
    const xroot = fs.mkdtempSync(path.join(os.tmpdir(), 'backtests-again-data-'));
    fs.writeFileSync(path.join(xroot, 'bestParams_pick3.json'), JSON.stringify({ lstm_units: 64, dropout: 0.4 }));
    const xg = gpuWorker();
    const XW = { lane: (k) => (k === 'gpu' ? xg : noCpuLane) };
    const done = finishIn(xroot);
    const rec = (id) => bt.readRecord(xroot, id);
    const run = (body, at) => bt.start(xroot, body, 'erin', sj, new Date(at), XW);
    const view = (id, full = false) => bt.viewOf(rec(id), xg.backtestState(), { root: xroot, full });
    const shaA = 'a'.repeat(64);
    const shaB = 'b'.repeat(64);
    const SERVED_ONCE = 'The served values\' first run has no data fingerprint: it is repeated once first, and that repeat\'s data becomes the reference. Ask again for more once it has finished.';
    const SERVED_WAIT = 'The served values\' first run has no data fingerprint and its unchecked repeat has not finished yet: ask again once it has, as that repeat\'s data becomes the reference.';
    // a repeat as the server of 18-19 Dec queued it, by hand: three at once, all unchecked
    const repeatOf = (id, first, values, at, more = {}) => bt.writeRecord(xroot, { id, game: 'pick3', row: rec(first).row, days: rec(first).days, values: 'served', status: 'queued', worker: 'gpu',
      requestedAt: at, rerunOf: first, through: '2026-12-14', replay: { values, fromDefault: ['windowSize'] }, ...more });

    // other data: an old batch of repeats whose own fingerprints differ (A, B, B) - only those that read the group's
    // reference (the oldest one held, A) count; the others are left out, on the try's side and the served values' side
    const lt = run({ game: 'pick3', row: ROW, days: 3, tried: { lstm_units: 16 } }, '2026-12-10T10:00:00Z').id;
    const ltr = `${lt}-ref`;
    done(ltr, { score: 0.010, profits: [-4, -4, -4], matched: 3, values: refValues, through: null });
    done(lt, { score: 0.020, profits: [-4, 46, -4], matched: 6, values: tryValues, extra: { tried: triedLines }, through: null });
    [['a', shaA], ['b', shaB], ['c', shaB]].forEach(([k, sha], i) => {
      repeatOf(`${ltr}-${k}`, ltr, refValues, `2026-12-19T09:0${i}:00.000Z`, { referenceFor: `${lt}-${k}` });
      repeatOf(`${lt}-${k}`, lt, tryValues, `2026-12-19T09:0${i}:00.001Z`, { reference: `${ltr}-${k}`, tried: triedLines });
      done(`${ltr}-${k}`, { score: 0.011, profits: [-4, -4, -4], matched: 3, values: refValues, sha, unchecked: true });
      done(`${lt}-${k}`, { score: 0.020 + i / 100, profits: [-4, 46, -4], matched: 6, values: tryValues, sha, unchecked: true });
    });
    xg.queued = [];
    const lg = view(lt, true).group;
    const reasons = Object.fromEntries(lg.runs.map((l) => [l.id, l.reason]));
    ok(same(reasons, { [lt]: null, [`${lt}-a`]: null, [`${lt}-b`]: 'other data', [`${lt}-c`]: 'other data' }), `a run whose own fingerprint is not the group's is left out as other data: ${JSON.stringify(reasons)}`);
    ok(lg.counts.counted === 2 && lg.counts.leftOut === 2 && lg.figures.score.n === 2 && near(lg.figures.score.mean, 0.020), 'the figures are those of the first run and the repeat that read A');
    ok(view(ltr, true).group.runs.filter((l) => l.reason === 'other data').length === 2, 'the same in the served values\' group');
    ok(same(lg.comparison.runs, { try: 2, reference: 2 }), 'and on the served values\' side of the comparison');
    ok(lg.noFingerprint === true && lg.comparison.noFingerprint === true, 'both sides still say they are not checked against a first run');
    const next = run({ rerunOf: lt }, '2026-12-20T09:00:00Z');
    ok(next.ok && rec(next.id).replay.dataSha256 === shaA && rec(next.id).replay.dataSha256From.run === `${lt}-a`
      && rec(next.references[0]).replay.dataSha256 === shaA && rec(next.references[0]).replay.dataSha256From.run === `${ltr}-a`, 'the next repeats are checked against A, as taken at the oldest repeat that read it');
    [next.id, ...next.references].forEach((id) => fs.unlinkSync(path.join(xroot, bt.DIR, `${id}.json`)));
    xg.queued = [];

    // the two sides in different states: a try with a fingerprint against served values without one
    const ft = run({ game: 'pick3', row: ROW, days: 4, tried: { lstm_units: 16 } }, '2026-12-19T10:00:00Z').id;
    const ftr = `${ft}-ref`;
    done(ftr, { score: 0.010, profits: [-4, -4, -4, -4], matched: 3, values: refValues, sha: null });
    done(ft, { score: 0.020, profits: [-4, 46, -4, -4], matched: 6, values: tryValues, sha: shaA, extra: { tried: triedLines } });
    xg.queued = [];
    ok(view(ft).noFingerprint === true && view(ft).group === null, 'before any repeat the try says it: Run again would repeat the served values unchecked');
    // 20 Dec 2026: and says that the word is about the served values alone, so Run again's dialog shows it only while they are repeated too
    ok(view(ft).noFingerprintServedOnly === true && view(ft, true).noFingerprintServedOnly === true
      && bt.list(xroot, sj.backtestState(), xg.backtestState()).backtests.find((b) => b.id === ft).noFingerprintServedOnly === true, 'the served values\' side alone: said on the view, the single view and the list');
    const ftMany = run({ rerunOf: ft, repeats: 2 }, '2026-12-20T10:00:00Z');
    ok(!ftMany.ok && ftMany.status === 409 && ftMany.message === SERVED_ONCE, `more than one run with the served values is refused, in their words: ${ftMany.message}`);
    const alone = run({ rerunOf: ft, withReference: false }, '2026-12-20T10:01:00Z');
    ok(alone.ok && rec(alone.id).replay.dataSha256 === shaA, 'without them the try\'s own side is checked');
    done(alone.id, { score: 0.022, profits: [-4, 46, -4, -4], matched: 6, values: tryValues, sha: shaA });
    xg.queued = [];
    const fg1 = view(ft, true).group;
    ok(fg1.noFingerprint === undefined && fg1.comparison.noFingerprint === undefined && same(fg1.comparison.runs, { try: 2, reference: 1 }),
      'the served values\' side holds its first run alone: no word on the group or its comparison');
    ok(view(ft).noFingerprint === true, 'the try still says it: Run again would repeat the served values unchecked');
    const both = run({ rerunOf: ft }, '2026-12-20T11:00:00Z');
    const fr1 = both.references[0];
    ok(both.ok && rec(both.id).replay.dataSha256 === shaA && rec(fr1).replay.dataSha256 === undefined, 'once: the try\'s repeat checked, the served values\' unchecked');
    const ftWait = run({ rerunOf: ft }, '2026-12-20T11:30:00Z');
    ok(!ftWait.ok && ftWait.status === 409 && ftWait.message === SERVED_WAIT, `and no other while it waits: ${ftWait.message}`);
    done(fr1, { score: 0.012, profits: [-4, -4, -4, -4], matched: 3, values: refValues, sha: shaB, unchecked: true });
    done(both.id, { score: 0.024, profits: [-4, 46, -4, -4], matched: 7, values: tryValues, sha: shaA });
    xg.queued = [];
    const fg2 = view(ft, true).group;
    ok(fg2.noFingerprint === undefined && fg2.comparison.noFingerprint === true, 'then the comparison says it and the try\'s group does not');
    // and the reverse: a try without a fingerprint against served values with one
    const rt = run({ game: 'pick3', row: ROW, days: 5, tried: { lstm_units: 16 } }, '2026-12-19T12:00:00Z').id;
    done(`${rt}-ref`, { score: 0.010, profits: [-4, -4, -4, -4, -4], matched: 3, values: refValues, sha: shaA });
    done(rt, { score: 0.020, profits: [-4, 46, -4, -4, -4], matched: 6, values: tryValues, sha: null, extra: { tried: triedLines } });
    xg.queued = [];
    ok(view(rt).noFingerprint === true && view(rt).noFingerprintServedOnly === undefined, 'the try without one says it, and not as the served values\' alone');
    const rt1 = run({ rerunOf: rt }, '2026-12-20T12:00:00Z');
    ok(rt1.ok && rec(rt1.id).replay.dataSha256 === undefined && rec(rt1.references[0]).replay.dataSha256 === shaA, 'its repeat runs unchecked, the served values\' is checked');
    done(rt1.references[0], { score: 0.011, profits: [-4, -4, -4, -4, -4], matched: 3, values: refValues, sha: shaA });
    done(rt1.id, { score: 0.021, profits: [-4, 46, -4, -4, -4], matched: 6, values: tryValues, sha: shaA, unchecked: true });
    xg.queued = [];
    const rg = view(rt, true).group;
    ok(rg.noFingerprint === true && rg.comparison.noFingerprint === undefined, 'the try\'s group says it and the comparison does not');

    // both sides without one: the served values' own unchecked repeat, asked from their run, holds the try back too
    const u = run({ game: 'pick3', row: ROW, days: 6, tried: { lstm_units: 16 } }, '2026-12-10T12:30:00Z').id;
    done(`${u}-ref`, { score: 0.010, profits: [-4, -4, -4, -4, -4, -4], matched: 3, values: refValues, through: null });
    done(u, { score: 0.020, profits: [-4, 46, -4, -4, -4, -4], matched: 6, values: tryValues, through: null, extra: { tried: triedLines } });
    xg.queued = [];
    const uRef1 = run({ rerunOf: `${u}-ref` }, '2026-12-20T12:30:00Z');
    ok(uRef1.ok && rec(uRef1.id).replay.dataSha256 === undefined, 'Run again on the served values\' run: once, unchecked');
    const uWait = run({ rerunOf: u }, '2026-12-20T12:31:00Z');
    ok(!uWait.ok && uWait.status === 409 && uWait.message === SERVED_WAIT, `the try waits for it, though its own side has nothing queued: ${uWait.message}`);
    const uAlone = run({ rerunOf: u, withReference: false }, '2026-12-20T12:32:00Z');
    ok(uAlone.ok && uAlone.references.length === 0 && rec(uAlone.id).replay.dataSha256 === undefined, 'without the served values it is repeated once, unchecked');
    xg.queued = [];

    // a first run without a fingerprint whose only fingerprinted repeat looks checked (queued by the server of 18-19
    // Dec against an unchecked repeat that was deleted since): its fingerprint is still not a first run's
    const z = run({ game: 'pick3', row: 'Transformer Model', days: 3 }, '2026-12-10T13:00:00Z').id;
    done(z, { score: 0.010, profits: [-4, -4, -4], matched: 3, values: refValues, through: null });
    repeatOf(`${z}-2`, z, refValues, '2026-12-19T13:00:00.000Z', { replay: { values: refValues, fromDefault: ['windowSize'], dataSha256: shaA } });
    done(`${z}-2`, { score: 0.011, profits: [-4, -4, -4], matched: 3, values: refValues, sha: shaA, extra: { startedAt: '2026-12-19T13:05:00+00:00', finishedAt: '2026-12-19T14:05:00+00:00' } });
    xg.queued = [];
    ok(view(z).group.noFingerprint === true && view(z).noFingerprint === true && view(`${z}-2`).noFingerprint === true, 'the group, its first run and the repeat say it');
    const zNext = run({ rerunOf: z }, '2026-12-20T13:00:00Z');
    ok(same(rec(zNext.id).replay.dataSha256From, { run: `${z}-2`, at: '2026-12-19T13:05:00+00:00' }) && rec(zNext.id).replay.dataSha256 === shaA, 'the next repeat is marked as taken at that repeat');
    fs.unlinkSync(path.join(xroot, bt.DIR, `${zNext.id}.json`));
    xg.queued = [];

    // the only fingerprint on a run that is left out: the group still says it
    const w = run({ game: 'pick3', row: 'GNN Model', days: 3 }, '2026-12-10T14:00:00Z').id;
    repeatOf(`${w}-2`, w, refValues, '2026-12-19T14:00:00.000Z', { replay: { values: refValues, fromDefault: ['windowSize'], dataSha256: shaA } });
    repeatOf(`${w}-3`, w, refValues, '2026-12-19T14:01:00.000Z', { replay: { values: { ...refValues, dropout: 0.2 }, fromDefault: ['windowSize'], dataSha256: shaA } });
    done(`${w}-2`, { score: 0.011, profits: [-4, -4, -4], matched: 3, values: refValues, sha: null });
    done(`${w}-3`, { score: 0.012, profits: [-4, -4, -4], matched: 3, values: { ...refValues, dropout: 0.2 }, sha: shaA });
    fs.unlinkSync(path.join(xroot, bt.DIR, `${w}.json`));
    xg.queued = [];
    const wg = view(`${w}-2`, true).group;
    ok(wg.runs.find((l) => l.id === `${w}-3`).reason === 'other values' && wg.noFingerprint === true, 'the only fingerprint is on a run left out of the figures: the group still says it');

    // a fingerprint that is not one is none; a finished record without its values says nothing
    const xyz = run({ game: 'pick3', row: 'Autoencoder Model', days: 3 }, '2026-12-19T15:00:00Z').id;
    done(xyz, { score: 0.010, profits: [-4, -4, -4], matched: 3, values: refValues, sha: 'xyz' });
    xg.queued = [];
    ok(view(xyz).noFingerprint === true, 'a result.dataSha256 that is not one: no fingerprint');
    const xyz1 = run({ rerunOf: xyz }, '2026-12-20T15:00:00Z');
    ok(xyz1.ok && rec(xyz1.id).replay.dataSha256 === undefined, 'and its repeat is handed none');
    const bare = run({ game: 'pick3', row: 'TCN Base Model', days: 3 }, '2026-12-19T16:00:00Z').id;
    bt.writeRecord(xroot, { ...rec(bare), status: 'done', result: { score: 0.01, tuning: {}, days: dayLines([-4, -4, -4]), through: '2026-12-14' } });
    ok(bt.throughOf(rec(bare)) === '2026-12-14' && view(bare).noFingerprint === undefined, 'a finished record without the values it ran with cannot be run again: no word');
    fs.rmSync(xroot, { recursive: true, force: true });
  }

  // the list's limit counts groups, not records: a run with many repeats pushes no other backtest out
  const kroot = fs.mkdtempSync(path.join(os.tmpdir(), 'backtests-kept-'));
  const stamp = (i) => new Date(Date.parse('2026-12-01T00:00:00Z') + i * 60000).toISOString();
  const lone = (i) => bt.writeRecord(kroot, { id: `lotto-markov-model-${String(i).padStart(4, '0')}`, game: 'lotto', row: 'Markov Model', days: 3, values: 'served', status: 'done', worker: 'server', requestedAt: stamp(i) });
  for (let i = 0; i < 5; i += 1) lone(i);                                     // the oldest five
  bt.writeRecord(kroot, { id: 'pick3-first', game: 'pick3', row: ROW, days: 3, values: 'served', status: 'done', worker: 'gpu', requestedAt: stamp(5) });
  for (let i = 6; i < 6 + bt.KEPT - 1; i += 1) lone(i);                       // 99 newer backtests
  [1, 2, 3].forEach((k) => bt.writeRecord(kroot, { id: `pick3-again-${k}`, game: 'pick3', row: ROW, days: 3, values: 'served', status: 'cancelled', worker: 'gpu', requestedAt: stamp(200 + k), rerunOf: 'pick3-first', through: '2026-12-14' }));
  const kept = bt.list(kroot, null).backtests;
  ok(bt.KEPT === 100 && kept.length === bt.KEPT + 3 && same(kept.slice(0, 4).map((b) => b.id), ['pick3-first', 'pick3-again-1', 'pick3-again-2', 'pick3-again-3'])
    && kept[4].id === 'lotto-markov-model-0104' && kept[kept.length - 1].id === 'lotto-markov-model-0006' && !kept.some((b) => b.id === 'lotto-markov-model-0004'),
  `the newest 100 backtests, a group counted once and standing where its newest run stands (${kept.length} records)`);
  fs.rmSync(kroot, { recursive: true, force: true });

  // the Python side: the replayed values, the pin - the functions, never a real backtest
  if (py) {
    const code = `
import json, os, tempfile, warnings
warnings.simplefilter("ignore")
import RunBacktest as r
from src import BacktestPin as pin
from src.Helpers import Helpers
served = {"lstm_units": 64, "dropout": 0.25, "l2": 0.5, "lstm_validationShare": 0, "other": 1, "windowSize": 30}
replay = {"values": {"lstm_units": 16, "dropout": 0.3, "windowSize": 16, "l2": 0}, "fromDefault": ["windowSize"]}
out = {"replayed": r.with_replay(served, replay, "lstm_validationShare"), "served": served,
       "shareKept": r.with_replay(served, {"values": {"lstm_validationShare": 0.1}, "fromDefault": []}, "lstm_validationShare"),
       "noReplay": r.with_replay(served, None), "l2": type(r.with_replay(served, replay)["l2"]).__name__,
       "same": r.replay_mismatch({"lstm_units": 16, "dropout": 0.3, "windowSize": 16, "l2": 0.0}, replay),
       "differs": r.replay_mismatch({"lstm_units": 16, "dropout": 0.3, "windowSize": 20, "added": True}, replay),
       "lines": [r.tried_lines([{"key": "lstm_units", "value": 16, "served": 64}, None, {"key": 3}]), r.tried_lines({"b": 1, "a": 2}), r.tried_lines(None)],
       # a default that moved since the first run (18 Dec 2026): the recorded value is replayed, the run is not refused
       "moved": r.with_replay(served, replay, "lstm_validationShare", lambda values: {"windowSize": 20}.__getitem__),
       "unmoved": r.with_replay(served, replay, "lstm_validationShare", lambda values: {"windowSize": 16.0}.__getitem__),
       "unknown": r.with_replay(served, replay, "lstm_validationShare", lambda values: {}.__getitem__),
       "seen": [],
       "walked": [r.walked_through((0, 0, [], [], [], {"dates": ["2026-12-13", "2026-12-14"]}), [("2026-12-20", [1])]), r.walked_through((0, 0, [], [], [], {}), [("2026-12-10 00:00:00", [1])]), r.walked_through(None, [])]}
r.with_replay(served, replay, "lstm_validationShare", lambda values: out["seen"].append(sorted(values)) or {}.__getitem__)
# the real tables: a prefixed row's yearsOfHistory follows the served bare key, which moved from 10 to 15
from src import DeepLearningTuning as dlt
from src.TuningGate import make_defaults
real = lambda values: make_defaults(dlt.predictor_defaults("transformer", values), values)
then = {"values": {"transformer_yearsOfHistory": 10}, "fromDefault": ["transformer_yearsOfHistory"]}
out["years"] = [r.with_replay({"yearsOfHistory": 15}, then, None, real), r.with_replay({"yearsOfHistory": 10}, then, None, real), r.with_replay({"yearsOfHistory": 15}, then)]
trial = r.make_trial(out["years"][0], real(out["years"][0]))
trial.suggest_int("transformer_yearsOfHistory", 1, 30)
out["yearsMismatch"] = [r.replay_mismatch(trial.used, then), trial.from_default]
class Fake:
    data = {"game": "lotto", "row": "Markov Model", "days": 3, "values": "served", "through": "2026-12-14"}
try:
    r.run(Fake(), 60)
except ValueError as error:
    out["seeded"] = str(error)
bom = b"\\xef\\xbb\\xbf"
with tempfile.TemporaryDirectory() as root:
    data = os.path.join(root, "data", "trainingData", "pick3")
    os.makedirs(data)
    this, next_year = os.path.join(data, "pick3-gamedata-NL-2026.csv"), os.path.join(data, "pick3-gamedata-NL-2027.csv")
    whole = bom + b"Datum;N1;N2;N3\\r\\n2026-12-16;1;2;3\\r\\n2026-12-15;4;5;6\\r\\n2026-12-14;7;8;9\\r\\n2026-12-13;0;1;2\\r\\n"
    open(this, "wb").write(whole)
    open(next_year, "wb").write(bom + b"Datum;N1;N2;N3\\r\\n2027-01-01;1;2;3\\r\\n")
    h = Helpers()
    with r.pinned_data(root, "pick3", None) as plain:
        out["plain"] = plain == data and r.PINNED_ROOT is None
    with r.pinned_data(root, "pick3", "2026-12-14") as cut:
        history = h.getLatestPrediction(cut, dateRange=2)
        pin.check(history, 2, "2026-12-14")
        out["cut"] = {"where": cut == os.path.join(root, "data", "hyperOptCache", "pinned", "pick3"), "files": sorted(os.listdir(cut)), "held": r.PINNED_ROOT == root,
                      "bytes": open(os.path.join(cut, "pick3-gamedata-NL-2026.csv"), "rb").read() == bom + b"Datum;N1;N2;N3\\r\\n2026-12-14;7;8;9\\r\\n2026-12-13;0;1;2\\r\\n",
                      "dates": [str(d)[:10] for d, _ in history], "results": [n for _, n in history]}
        for days, through in ((3, "2026-12-14"), (2, "2026-12-13")):
            try:
                pin.check(h.getLatestPrediction(cut, dateRange=days), days, through)
            except ValueError as error:
                out["cut"].setdefault("refused", []).append(str(error))
    # the fingerprint of the data up to the pin (18 Dec 2026): the first run's, checked before a repeat trains
    mark = r.data_fingerprint(data, "2026-12-14")
    out["mark"] = {"hex": len(mark) == 64, "ofCut": mark == pin.fingerprint(data, "2026-12-14"), "later": r.data_fingerprint(data, "2026-12-16") != mark,
                   "none": [r.data_fingerprint(data, None), r.data_fingerprint(os.path.join(root, "nowhere"), "2026-12-14")]}
    with r.pinned_data(root, "pick3", "2026-12-14", mark) as cut:
        out["mark"]["same"] = r.data_fingerprint(cut, "2026-12-14") == mark
    open(this, "wb").write(whole.replace(b"2026-12-13;0;1;2", b"2026-12-13;0;1;3"))
    with r.pinned_data(root, "pick3", "2026-12-14", None) as cut:
        history = h.getLatestPrediction(cut, dateRange=2)
        pin.check(history, 2, "2026-12-14")
        out["mark"]["unchecked"] = [n for _, n in history]
    try:
        with r.pinned_data(root, "pick3", "2026-12-14", mark) as cut:
            out["mark"]["trained"] = True
    except ValueError as error:
        out["mark"]["refused"] = str(error)
    out["mark"]["goneAfterRefusal"] = not os.path.exists(os.path.join(root, "data", "hyperOptCache", "pinned")) and r.PINNED_ROOT is None
    open(this, "wb").write(whole)
    out["gone"] = not os.path.exists(os.path.join(root, "data", "hyperOptCache", "pinned")) and r.PINNED_ROOT is None
    try:
        with r.pinned_data(root, "pick3", "2026-12-14") as cut:
            raise RuntimeError("the training failed")
    except RuntimeError:
        out["goneOnFailure"] = not os.path.exists(cut) and r.PINNED_ROOT is None
    try:
        with r.pinned_data(root, "pick3", "14/12/2026") as cut:
            pass
    except ValueError as error:
        out["badPin"] = str(error)
    out["untouched"] = open(this, "rb").read() == whole and os.path.exists(next_year)
    # a reference taken at a repeat (20 Dec 2026): the same check, and the words name that repeat
    taken = {"run": "pick3-lstm-base-model-20261220090000", "at": "2026-12-20T10:05:00+00:00"}
    with r.pinned_data(root, "pick3", "2026-12-14", mark, taken) as cut:
        out["taken"] = {"same": r.data_fingerprint(cut, "2026-12-14") == mark}
    open(this, "wb").write(whole.replace(b"2026-12-13;0;1;2", b"2026-12-13;0;1;3"))
    try:
        with r.pinned_data(root, "pick3", "2026-12-14", mark, taken) as cut:
            out["taken"]["trained"] = True
    except ValueError as error:
        out["taken"]["refused"] = str(error)
    out["taken"]["gone"] = not os.path.exists(os.path.join(root, "data", "hyperOptCache", "pinned")) and r.PINNED_ROOT is None
    open(this, "wb").write(whole)
# what a result says about its data (20 Dec 2026): a pinned run without a fingerprint to check against ran unchecked
m = "f" * 64
out["marks"] = {"first": r.data_marks(m, None, None), "checked": r.data_marks(m, "2026-12-14", {"values": {}, "dataSha256": m}),
                "unchecked": r.data_marks(m, "2026-12-14", {"values": {}}), "noReplay": r.data_marks(m, "2026-12-14", None),
                "emptyOne": r.data_marks(m, "2026-12-14", {"dataSha256": ""}), "noMark": r.data_marks(None, "2026-12-14", {"values": {}}),
                "nothing": r.data_marks(None, None, None), "order": list(r.data_marks(m, "2026-12-14", None))}
# The whole pinned run with the training left out: a stand-in for HyperoptDeepLearning answers each draw without a
# retrain, in a temporary folder that holds the settings, the draws and the records. The record is the request
# backtests.js writes; what is read back is what RunBacktest.py wrote.
import sys, types
stand_in = types.ModuleType("HyperoptDeepLearning")
stand_in.MODEL_PARAM_PREFIX = {"lstm_model": "lstm"}
stand_in.SPECIAL_COLUMN_COUNTS = {}
stand_in.helpers = Helpers()
stand_in.clearFolder = lambda path: None
stand_in.tuned_keno_subset_sizes = lambda game: []
stand_in.suggest_model_params = lambda trial, model_type: {"yearsOfHistory": trial.suggest_int("lstm_yearsOfHistory", 1, 30)}
trained = []
def no_training(trial, progress_path, game, model_type, data_path, model_path, year_file, **kw):
    history = stand_in.helpers.getLatestPrediction(data_path, dateRange=kw["daysToRebuild"])
    trained.append(os.path.basename(os.path.dirname(data_path)))
    n = len(history)
    return (0, None, [0.001] * n, [2.3] * n, ["counts-only"] * n,
            {"dates": [str(d)[:10] for d, _ in history], "tickets": [[1, 2, 3]] * n, "sameTickets": [0.5] * n, "hitsPairing": "same draw"})
stand_in.runPredictInChild = no_training
real_module = sys.modules.get("HyperoptDeepLearning")
sys.modules["HyperoptDeepLearning"] = stand_in
here = os.getcwd()
try:
    with tempfile.TemporaryDirectory() as root:
        os.chdir(root)
        data = os.path.join(root, "data", "trainingData", "pick3")
        os.makedirs(data)
        os.makedirs(os.path.join(root, r.RECORD_DIR))
        json.dump({"lstm_yearsOfHistory": 5}, open(os.path.join(root, "bestParams_pick3.json"), "w"))
        year = os.path.join(data, "pick3-gamedata-NL-2026.csv")
        whole = bom + b"Datum;N1;N2;N3\\r\\n2026-12-16;1;2;3\\r\\n2026-12-15;4;5;6\\r\\n2026-12-14;7;8;9\\r\\n2026-12-13;0;1;2\\r\\n2026-12-12;3;4;5\\r\\n"
        open(year, "wb").write(whole)
        values = {"values": {"lstm_yearsOfHistory": 5}, "fromDefault": []}
        def repeat(name, replay, through="2026-12-14"):
            request = {"id": name, "game": "pick3", "row": "LSTM Base Model", "days": 2, "values": "served", "status": "queued", "worker": "gpu",
                       **({"rerunOf": "first", "through": through, "replay": replay} if through else {})}
            json.dump(request, open(os.path.join(root, r.RECORD_DIR, name + ".json"), "w"))
            try:
                code = r.run(r.Record(root, name), 600)
            except Exception as error:
                return {"error": str(error), "trained": len(trained)}
            back = json.load(open(os.path.join(root, r.RECORD_DIR, name + ".json")))
            return {"code": code, "status": back["status"], "through": back["result"].get("through"), "sha": back["result"].get("dataSha256"),
                    "word": back["result"].get("dataChecked", "absent"), "keys": list(back["result"]), "dates": [d["date"] for d in back["result"]["days"]],
                    "trained": len(trained)}
        first = repeat("first", None, through=None)
        unchecked = repeat("again1", values)
        from_repeat = {"run": "again1", "at": "2026-12-20T10:05:00+00:00"}
        checked = repeat("again2", {**values, "dataSha256": unchecked["sha"], "dataSha256From": from_repeat})
        cut_mark = unchecked["sha"] == pin.fingerprint(data, "2026-12-14")
        # a draw is added to the middle of the history, below the pin
        open(year, "wb").write(whole.replace(b"2026-12-12;3;4;5\\r\\n", b"2026-12-12;3;4;5\\r\\n2026-12-11;6;7;8\\r\\n"))
        out["whole"] = {"first": first, "unchecked": unchecked, "checked": checked, "cutMark": cut_mark,
                        "later": repeat("again3", {**values, "dataSha256": unchecked["sha"], "dataSha256From": from_repeat}),
                        "laterFirst": repeat("again4", {**values, "dataSha256": unchecked["sha"]}),
                        "laterUnchecked": repeat("again5", values), "trainedOn": sorted(set(trained)),
                        "gone": not os.path.exists(os.path.join(root, "data", "hyperOptCache", "pinned"))}
        os.chdir(here)
finally:
    os.chdir(here)
    if real_module is None:
        sys.modules.pop("HyperoptDeepLearning", None)
    else:
        sys.modules["HyperoptDeepLearning"] = real_module
print(json.dumps(out))`;
    const o = JSON.parse(execFileSync('python3', ['-c', code], { cwd: path.join(__dirname, '..'), encoding: 'utf-8', env: { ...process.env, CUDA_VISIBLE_DEVICES: '-1', PYTHONDONTWRITEBYTECODE: '1' } }).trim().split('\n').pop());
    ok(same(o.replayed, { lstm_units: 16, dropout: 0.3, l2: 0, other: 1 }) && o.l2 === 'float' && o.served.windowSize === 30 && o.served.lstm_units === 64,
      `the replay: every replayed value set, a value the first run took from the code default taken out, today's validation share too when the first run had none (${JSON.stringify(o.replayed)})`);
    ok(o.shareKept.lstm_validationShare === 0.1 && same(o.noReplay, o.served), 'a replayed validation share is kept; no replay, no change');
    ok(same(o.moved, { ...o.replayed, windowSize: 16 }) && same(o.unknown, o.moved) && same(o.unmoved, o.replayed) && same(o.seen, [['dropout', 'l2', 'lstm_units', 'other']]),
      `a default that moved since (or is no longer known) is replayed with the recorded value; one that still gives that value is left to the default, asked on the values without it (${JSON.stringify(o.moved)})`);
    ok(same(o.years, [{ yearsOfHistory: 15, transformer_yearsOfHistory: 10 }, { yearsOfHistory: 10 }, { yearsOfHistory: 15 }]) && same(o.yearsMismatch, [[], []]),
      'the real tables: a prefixed row\'s years of history followed a served value that moved from 10 to 15 - the repeat runs with the recorded 10 and is not refused');
    ok(same(o.same, []) && o.differs.length === 3 && /^added is read today and was not then/.test(o.differs[0]) && /^l2 is no longer read/.test(o.differs[1]) && /^windowSize is 20 now and was 16/.test(o.differs[2]),
      `a repeat that would not run with the first run's values says which, before it trains (${o.differs.join('; ')})`);
    ok(same(o.lines, [[{ key: 'lstm_units', value: 16, served: 64 }], [{ key: 'a', value: 2, served: null }, { key: 'b', value: 1, served: null }], []]), 'the tried lines of a repeat are the first run\'s, kept: the tried values are not laid over again');
    ok(same(o.walked, ['2026-12-14', '2026-12-10', null]), 'result.through: the newest draw the run walked, the training child\'s own word first');
    ok(/Markov Model repeats the same result on the same draws/.test(o.seeded), 'a pinned record of a seeded row fails in words');
    ok(o.plain && o.cut.where && same(o.cut.files, ['pick3-gamedata-NL-2026.csv']) && o.cut.bytes && o.cut.held && same(o.cut.dates, ['2026-12-13', '2026-12-14']) && same(o.cut.results, [[0, 1, 2], [7, 8, 9]]),
      'the pin: the run reads a copy cut at the date - header kept, later rows and a later year\'s file gone - and walks the draws up to it');
    ok(o.cut.refused.length === 2 && /holds 2 draws up to 2026-12-14, the run walks 3/.test(o.cut.refused[0]) && /pinned on the draw of 2026-12-13/.test(o.cut.refused[1]), 'too few draws, or another newest draw than the pin: the record fails rather than run on other draws');
    ok(o.mark.hex && o.mark.ofCut && o.mark.later && same(o.mark.none, [null, null]) && o.mark.same, 'the data\'s fingerprint: of the draws up to the pin, the same for the cut copy, none without a draw or a folder');
    ok(same(o.mark.unchecked, [[0, 1, 3], [7, 8, 9]]) && o.mark.trained === undefined && /the training data up to 2026-12-14 is not what the first run read \(its fingerprint differs/.test(o.mark.refused) && o.mark.goneAfterRefusal,
      `a draw's numbers corrected below the pin: the count and the newest date still fit, the fingerprint does not - the repeat fails before it trains, the copy removed (${o.mark.refused})`);
    ok(o.gone && o.goneOnFailure && o.untouched && /a pin is a date as YYYY-MM-DD/.test(o.badPin), 'the copy is removed after the run, also a failed one; the training data is never touched');
    // 20 Dec 2026: a reference taken at a repeat, and what a result says about its data
    const FIRST_WORDS = 'the training data up to 2026-12-14 is not what the first run read (its fingerprint differs: a row was changed, added or removed since) - the same draws cannot be walked again: start a new backtest';
    const REPEAT_WORDS = 'the training data up to 2026-12-14 is not what the repeat of 2026-12-20 read (the first run holds no fingerprint, so this one was taken at that repeat, and it differs: a row was changed, added or removed since) - the same draws cannot be walked again: start a new backtest';
    ok(o.mark.refused === FIRST_WORDS, `a mismatch against a first run's fingerprint: its words, to the letter (${o.mark.refused})`);
    ok(o.taken.same, 'the same data passes a check against a fingerprint taken at a repeat');
    ok(o.taken.refused === REPEAT_WORDS, `other data fails it, and the words name the repeat and its day (${o.taken.refused})`);
    ok(o.taken.trained === undefined && o.taken.gone, 'before it trains, the copy removed');
    const F = 'f'.repeat(64);
    ok(same(o.marks.first, { dataSha256: F }), 'a first run: its fingerprint, no word');
    ok(same(o.marks.checked, { dataSha256: F }), 'a checked repeat: its fingerprint, no word');
    ok(same(o.marks.unchecked, { dataSha256: F, dataChecked: false }), 'a repeat without a fingerprint to check against: its own fingerprint and the word that it ran unchecked');
    ok(same(o.marks.noReplay, o.marks.unchecked) && same(o.marks.emptyOne, o.marks.unchecked), 'no replay, or an empty fingerprint: unchecked as well');
    ok(same(o.marks.noMark, { dataChecked: false }), 'unchecked and no fingerprint could be made: the word alone');
    ok(same(o.marks.nothing, {}), 'a first run without a fingerprint: nothing');
    ok(same(o.marks.order, ['dataSha256', 'dataChecked']), 'the fingerprint first, as the result held it');
    // the whole pinned run, the training left out
    const w = o.whole;
    const KEYS = ['score', 'tuning', 'days', 'lockboxWithheld', 'through', 'dataSha256', 'values', 'fromDefault', 'gate', 'triedUnused', 'worker'];
    ok(w.first.status === 'done' && w.first.through === '2026-12-16' && w.first.word === 'absent', `a first run: done on the newest draws, no word about a check (${JSON.stringify(w.first)})`);
    ok(same(w.first.keys, KEYS), `its result holds the keys it held, in their order: ${w.first.keys}`);
    ok(w.unchecked.status === 'done' && same(w.unchecked.dates, ['2026-12-13', '2026-12-14']), 'a repeat without a fingerprint to check against still runs, on the pinned draws');
    ok(w.unchecked.word === false, 'its result says that it ran unchecked');
    ok(/^[0-9a-f]{64}$/.test(w.unchecked.sha) && w.cutMark && w.unchecked.sha !== w.first.sha, 'and carries the fingerprint of its own cut copy');
    ok(same(w.unchecked.keys, [...KEYS.slice(0, 6), 'dataChecked', ...KEYS.slice(6)]), `the word sits beside the fingerprint: ${w.unchecked.keys}`);
    ok(w.checked.status === 'done' && w.checked.word === 'absent' && w.checked.sha === w.unchecked.sha, 'a later repeat on the same data passes the check against it, without the word');
    ok(same(w.checked.keys, KEYS), 'a checked repeat\'s result holds the keys it held');
    ok(w.later.error === REPEAT_WORDS, `a draw added to the middle of the history: the later repeat fails in words that name the repeat (${w.later.error})`);
    ok(w.laterFirst.error === FIRST_WORDS, 'against a first run\'s fingerprint the same data fails in the first run\'s words');
    ok(w.later.trained === 3 && w.laterFirst.trained === 3, 'neither trained');
    ok(w.laterUnchecked.status === 'done' && w.laterUnchecked.word === false && w.laterUnchecked.sha !== w.unchecked.sha, 'an unchecked repeat on the changed history runs, says so, and its fingerprint is another one');
    ok(same(w.trainedOn, ['pinned', 'trainingData']) && w.gone, 'the repeats trained on the cut copy, which is gone afterwards');
  }
}

console.log(`backtests.test.js: ${checks} checks passed${py ? '' : ' (python3 not available: the row table was not compared)'}`);
