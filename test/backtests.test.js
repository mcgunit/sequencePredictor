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
  w.stopRun = (runId) => { w.stopped.push(runId); return { ok: true, status: 200, message: 'stopping' }; };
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
  ok(bt.readRecord(troot, t1.id).servedBy === 'erin' && bt.readRecord(troot, t1.id).servedAt === at.toISOString(), 'the record says who served it and when');
  if (py) {
    const out = JSON.parse(execFileSync('python3', ['-c', 'import json, RunBacktest as r; print(json.dumps([r.with_tried({"a": 1, "b": 2}, {"b": 3, "c": 4}), r.with_tried({"a": 1}, None)]))'],
      { cwd: path.join(__dirname, '..'), encoding: 'utf-8', env: { ...process.env, CUDA_VISIBLE_DEVICES: '-1' } }).trim().split('\n').pop());
    ok(JSON.stringify(out[0][0]) === JSON.stringify({ a: 1, b: 3, c: 4 }) && JSON.stringify(out[0][1]) === JSON.stringify([{ key: 'b', value: 3, served: 2 }, { key: 'c', value: 4, served: null }])
      && JSON.stringify(out[1]) === JSON.stringify([{ a: 1 }, []]), 'RunBacktest.with_tried: the tried values over the served ones, each with what was served');
  }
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
print(json.dumps(r.json_safe([a, b, c, d, e, f, g, k])))`;
    const [a, b, c, d, e, f, g, k] = JSON.parse(execFileSync('python3', ['-c', code], { cwd: path.join(__dirname, '..'), encoding: 'utf-8', env: { ...process.env, CUDA_VISIBLE_DEVICES: '-1', PYTHONDONTWRITEBYTECODE: '1' } }).trim().split('\n').pop());
    ok(a[2] === 0 && a[3] === 4 && a[1].length === 4 && a[1][0].profit === 676 && a[1][0].hits === 3 && a[1][0].numbers === 3 && JSON.stringify(a[1][0].ticket) === '[1,2,3]'
      && JSON.stringify(a[1][0].result) === '[1,2,3]' && a[1][1].profit === -4 && a[1][1].hits === 0 && a[1][2].hits === null && a[1][2].ticket === undefined && a[1][3].profit === 676,
    'the day lines: the ticket of a draw\'s retrain against that draw, no figure without a ticket');
    ok(a[0].hits === 1348 && a[0].hits_draws === 3 && a[0].matched === 6 && a[0].numbers === 9 && a[0].hits_pairing === 'same draw' && a[0].hits_tuner === undefined && a[0].score === null
      && a[0].matched_chance > 2 && a[0].matched_chance < 3 && a[0].matched_p > 0 && a[0].matched_p < 0.05, `the totals, and what fair draws give these tickets (${a[0].matched_chance}, p ${a[0].matched_p})`);
    ok(b[2] === 1 && b[1].length === 3 && b[1][0].date === '2026-12-11' && b[0].hits === 672 && b[0].hits_draws === 2, 'a lockbox draw: left out of the lines and of the totals');
    ok(/every draw is trained on/.test(a[0].lockbox) && !/20%/.test(a[0].lockbox), 'the lockbox note of a run without validation draws speaks of no validation loss');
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
}

console.log(`backtests.test.js: ${checks} checks passed${py ? '' : ' (python3 not available: the row table was not compared)'}`);
