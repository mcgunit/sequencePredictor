'use strict';
// Backtests started from the admin pages (roadmap step 4, 8 Nov 2026): one model on one game, walked forward
// over the newest draws with the weekend tuner's own score (RunBacktest.py), run by the scheduler as its "backtest"
// job (jobs.js: behind every scheduled job, and only when it can end before the next scheduled run).
//
// One record per backtest in config/backtests/<id>.json (gitignored; data/ is committed by the pipeline): the server
// writes the request (status "queued"), RunBacktest.py rewrites it with its progress and its result. Admins start
// them freely (researchers are admins).
//
// The deep-learning rows (GPU_ROWS, since 10 Nov 2026) run on the GPU worker instead (workers.js: its own queue, no
// process.lock, not tied to the schedule), 3 draws by default (30 at most until 12 Dec 2026): each draw is a retrain. With a
// CPU worker set up (the DL360, since 10 Nov 2026) the other rows run there, in its own queue; without one, in the
// scheduler's queue as before. A record keeps the lane it was queued in ("worker": gpu, cpu or server).
const fs = require('fs');
const path = require('path');

const DIR = path.join('config', 'backtests');
const KEPT = 100;                // the newest records the list shows
const DAYS_MAX = 1000;
const DAYS_DEFAULT = 90;         // the weekend tuners' window (HyperoptStatistics/HyperoptBoost DEFAULT_DAYS)
const VALUES = ['served', 'tuned'];
// Try settings (1 Dec 2026): a backtest may carry `tried`, {setting: value} laid over the values it starts from, for
// this backtest only - nothing that is served changes. A finished one can be served afterwards (serve below: each
// tried value becomes a manual value on Parameters). Only the row's own settings, checked as a manual value is.
const TRIED_MAX = 40;
const NOTE_MAX = 300;             // a try's note: the reason of a language model's proposal
const TEMPERATURE = 'sampleTemperatures/';   // a sampled row's temperature is not a setting the backtest reads

// What RunBacktest.py can backtest: {row: [games]} - the same table as its covered(), checked by test/backtests.test.js.
const LOTTERY = ['lotto', 'euromillions', 'eurodreams', 'vikinglotto', 'jokerplus', 'pick3', 'keno'];
// the month games since 1 Dec 2026, by hand only (HyperoptStatistics.BY_HAND_GAME_CONFIG)
const MONTH_GAMES = ['cryptomonth', 'sharesmonth'];
const MARKETS = ['crypto', 'shares', 'cryptoweek', 'sharesweek', ...MONTH_GAMES];
const POSITIONAL = ['pick3', 'jokerplus'];
const NOT_POSITIONAL = ['MarkovBayesian Model', 'MarkovBayesianEnhanched Model', 'PoissonMarkov Model', 'HybridStatisticalModel',
  'XGBoostMultiLabel Model', 'LightGBMMultiLabel Model', 'CatBoostMultiLabel Model'];
const MARKET_ONLY = ['GARCH Model', 'Regime HMM Model'];
const MARKET_ROWS = ['Markov Model', 'MarkovMonteCarlo Model', 'PoissonMonteCarlo Model', 'LaplaceMonteCarlo Model', ...MARKET_ONLY];
const STATISTICS = ['Markov Model', 'MarkovMonteCarlo Model', 'MarkovBayesian Model', 'MarkovBayesianEnhanched Model', 'PoissonMonteCarlo Model',
  'PoissonMarkov Model', 'LaplaceMonteCarlo Model', 'HybridStatisticalModel', 'GARCH Model', 'Regime HMM Model'];
// the deep-learning rows (RunBacktest.GPU_ROWS), lottery games only, on the GPU worker
const GPU_ROWS = ['LSTM Base Model', 'TCN Base Model', 'UnifiedLstmTcn Model', 'UnifiedLstmGruTcn Model', 'Transformer Model', 'GNN Model', 'Autoencoder Model'];
const GPU_DAYS_DEFAULT = 3;      // the deep-learning gate's window (src/DeepLearningTuning.DAYS)
const GPU_DAYS_MAX = DAYS_MAX;   // no limit of its own since 12 Dec 2026 (30 until then); about four minutes a draw
const BOOSTING = ['XGBoost Model', 'XGBoostMultiLabel Model', 'LightGBM Model', 'LightGBMMultiLabel Model', 'CatBoost Model', 'CatBoostMultiLabel Model'];
const gamesFor = (row) => (GPU_ROWS.includes(row) ? [...LOTTERY] : MARKET_ONLY.includes(row) ? [...MARKETS]
  : [...LOTTERY.filter((g) => !(POSITIONAL.includes(g) && NOT_POSITIONAL.includes(row))), ...(MARKET_ROWS.includes(row) ? MARKETS : [])]);
const ROWS = Object.fromEntries([...STATISTICS, ...BOOSTING, ...GPU_ROWS].map((row) => [row, gamesFor(row)]));
const canBacktest = (game, row) => Boolean(ROWS[row] && ROWS[row].includes(game));
const onGpu = (row) => GPU_ROWS.includes(row);
// how many draws a backtest of the row walks, and where it runs: {daysDefault, daysMax, gpu, where} (where: gpu, cpu
// when a CPU worker is set up, else server)
const limitsFor = (row, cpu = false) => (onGpu(row) ? { daysDefault: GPU_DAYS_DEFAULT, daysMax: GPU_DAYS_MAX, gpu: true, where: 'gpu' }
  : { daysDefault: DAYS_DEFAULT, daysMax: DAYS_MAX, gpu: false, where: cpu ? 'cpu' : 'server' });
const limitsAll = (cpu = false) => Object.fromEntries(Object.keys(ROWS).map((row) => [row, limitsFor(row, cpu)]));
const LIMITS = limitsAll(false);

const ID = /^[A-Za-z0-9_-]{1,80}$/;
const slug = (s) => String(s).toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');
const fileOf = (root, id) => path.join(root, DIR, `${id}.json`);

function readRecord(root, id) {
  if (!ID.test(String(id || ''))) return null;
  let text;
  try { text = fs.readFileSync(fileOf(root, id), 'utf-8'); } catch (e) { return null; }
  try { return JSON.parse(text); } catch (e) { /* below */ }
  // Until 16 Dec 2026 RunBacktest.py wrote a non-finite number as Python does (-Infinity, NaN), which is not JSON:
  // the record could not be read and the backtest was missing from the list. Such a value is read as null.
  try { return JSON.parse(text.replace(/(:\s*)(-?Infinity|NaN)(\s*[,}\]\n])/g, '$1null$3')); } catch (e) { return null; }
}
function writeRecord(root, rec) {
  fs.mkdirSync(path.join(root, DIR), { recursive: true });
  const file = fileOf(root, rec.id);
  fs.writeFileSync(`${file}.tmp`, `${JSON.stringify(rec, null, 1)}\n`);
  fs.renameSync(`${file}.tmp`, file);
}
function allRecords(root) {
  let names = [];
  try { names = fs.readdirSync(path.join(root, DIR)).filter((n) => n.endsWith('.json')); } catch (e) { return []; }
  return names.map((n) => readRecord(root, n.slice(0, -5))).filter((r) => r && r.id)
    .sort((a, b) => String(b.requestedAt || '').localeCompare(String(a.requestedAt || '')));
}

// The record as the pages read it, with what the scheduler knows: a queued record's place, and a record that says
// "running" or "queued" while the scheduler no longer has it (the server was restarted mid-run, the process was killed)
// shown as ended without a result rather than running forever.
// The lane a record runs in: its own word since 10 Nov 2026, else the row's (gpu for GPU_ROWS, else the server).
const laneOf = (rec) => (['gpu', 'cpu', 'server'].includes(rec.worker) ? rec.worker : onGpu(rec.row) ? 'gpu' : 'server');
const LOG_OF = { gpu: 'backtest-gpu.log', cpu: 'backtest-cpu.log', server: 'backtest.log' };
const WORD_OF = { gpu: "the GPU worker's", cpu: "the DL360's", server: 'the' };
// `js` is the state of the queue the record's lane runs in (the scheduler's, or a worker's).
// What a deep-learning backtest's "hits" count (the tuner's unit, src/BacktestBook.unit_total): euro of profit on the games
// with fixed prizes, matching numbers on the others. The pages label it with this word (8 Dec 2026).
const PROFIT_GAMES = ['keno', 'pick3', 'jokerplus'];
const hitsUnitOf = (game) => (PROFIT_GAMES.includes(game) ? 'eur' : 'hits');
// The manual values the row itself read (8 Dec 2026): RunBacktest.py writes only those since; an older record
// listed every manual value of the game, so a finished one is cut down to the values it ran with here.
const ownManual = (rec) => (Array.isArray(rec.manual) && rec.result && rec.result.values && typeof rec.result.values === 'object'
  ? rec.manual.filter((m) => m && Object.prototype.hasOwnProperty.call(rec.result.values, m.key)) : rec.manual);

// --- the reference of a try (12 Dec 2026) ------------------------------------------------------------------------------
// A deep-learning try (served values with other values laid over them) is read against a backtest of the served
// values on the same draws: the reference. start() names one on the try's record (`reference`) - a run of the same
// row, game and number of draws that is waiting, running, or done on the data and the served values of now - or
// queues one in front of the try (`referenceFor`). A draw's retrain starts from the weights of the draw before it
// in the same run, so a run of another length or another newest draw is not the same draws: nothing is reused in part.
const sameJson = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const own = (o, k) => Object.prototype.hasOwnProperty.call(o, k);
// when the game's history last changed (a new draw): the newest file of data/trainingData/<game>, ms (0: none)
function dataChangedAt(root, game) {
  const dir = path.join(root, 'data', 'trainingData', game);
  try { return Math.max(0, ...fs.readdirSync(dir).map((n) => { try { return fs.statSync(path.join(dir, n)).mtimeMs; } catch (e) { return 0; } })); } catch (e) { return 0; }
}
// a finished served run still stands for what is served now: the values it ran with are the served ones, and no draw
// came in since it started
function referenceCurrent(root, rec) {
  const r = rec.result;
  if (!r || !r.values || typeof r.values !== 'object') return false;
  if (!(Date.parse(rec.startedAt || '') >= dataChangedAt(root, rec.game))) return false;
  const params = require('./params');
  const now = params.served(params.readParams(root, rec.game).params, params.gameOverrides(root, rec.game).overrides);
  const fromDefault = Array.isArray(r.fromDefault) ? r.fromDefault : [];
  return Object.keys(r.values).every((k) => (fromDefault.includes(k) ? !own(now, k) : sameJson(now[k], r.values[k])));
}
function findReference(root, game, row, days) {
  return allRecords(root).find((r) => r.game === game && r.row === row && r.days === days && (r.values || 'served') === 'served'
    && !Object.keys(triedTable(r.tried)).length && laneOf(r) === 'gpu'
    && (r.status === 'queued' || r.status === 'running' || (r.status === 'done' && referenceCurrent(root, r)))) || null;
}
const VARIETY_KEYS = ['distinct_tickets', 'tickets', 'draws_same_ticket', 'same_ticket_mean', 'input_blind'];
const meanSe = (values) => {
  const mean = values.reduce((x, y) => x + y, 0) / values.length;
  const sd = values.length > 1 ? Math.sqrt(values.reduce((x, y) => x + (y - mean) ** 2, 0) / (values.length - 1)) : null;
  return { mean, se: sd === null ? null : sd / Math.sqrt(values.length), n: values.length };
};
const cents = (v) => Math.round(v * 100) / 100;
// The two runs' tickets on the same draws (17 Dec 2026): what a try without a loss score - a row that trains on every
// draw, validation share 0 - can be set beside its reference on, and a second reading beside the loss otherwise.
// {unit, mine, theirs, draws, diff: {mean, se, n} | null, matched}: the profit in euro on the games that pay, else the
// numbers matched (hitsUnitOf); mine and theirs are the totals of the try and of the served values over `draws`
// draws; diff is the try's minus the reference's per draw (above 0: the try is better), from the day lines'
// figures (src/BacktestBook.py). A record written before that day has one total and no figure per draw: the totals
// are set side by side when both cover the same number of draws on the same pairing of ticket and draw (the older
// total sets each ticket against the draw after its own), without a difference per draw. matched: the numbers
// matched of the numbers played, each side, where both records hold them. A paying game whose tickets held no bet
// (keno without a subset) is read on the numbers matched. null: nothing to set side by side.
function bookOf(rec, ref) {
  const mine = rec.result.days || [];
  const theirs = ref.result.days || [];
  const a = rec.result.tuning || {};
  const b = ref.result.tuning || {};
  const paid = [...mine, ...theirs].some((d) => Number.isFinite(d.profit)) || Number.isFinite(a.hits) || Number.isFinite(b.hits);
  const unit = paid ? hitsUnitOf(rec.game) : 'hits';
  const key = unit === 'eur' ? 'profit' : 'hits';
  const counted = (t) => Number.isFinite(t.matched) && Number.isFinite(t.numbers) && t.numbers > 0;
  const matched = counted(a) && counted(b) ? { mine: a.matched, mineOf: a.numbers, theirs: b.matched, theirsOf: b.numbers } : null;
  const pairs = mine.map((d, i) => (theirs[i] && Number.isFinite(d[key]) && Number.isFinite(theirs[i][key]) ? [d[key], theirs[i][key]] : null)).filter(Boolean);
  if (pairs.length) {
    return { unit, mine: cents(pairs.reduce((x, p) => x + p[0], 0)), theirs: cents(pairs.reduce((x, p) => x + p[1], 0)), draws: pairs.length,
      diff: meanSe(pairs.map((p) => p[0] - p[1])), matched };
  }
  if (Number.isFinite(a.hits) && Number.isFinite(b.hits) && a.hits_draws > 0 && a.hits_draws === b.hits_draws && a.hits_pairing === b.hits_pairing) {
    return { unit, mine: a.hits, theirs: b.hits, draws: a.hits_draws, diff: null, matched };
  }
  return null;
}
// The try against its reference, for the pages: {id, status, comparable, why, score, tuning, diff: {mean, se, n},
// book} and, in full, the reference's day lines. comparable and diff are the loss: diff is the try's score minus the
// reference's per draw (above 0: the try is better), over the draws both scored; se is a floor, as the score's
// (retrains on almost the same history). book is the tickets (bookOf). why: what keeps the two apart - not the same
// draws, other values than the tried ones, or neither a loss nor a ticket to compare.
function referenceOf(root, rec, js, full) {
  if (!rec.reference) return null;
  const ref = readRecord(root, rec.reference);
  if (!ref) return { id: rec.reference, status: 'missing', comparable: false, why: 'the reference was deleted' };
  const status = viewOf(ref, js).status;
  const out = { id: ref.id, status, comparable: false, why: null };
  if (status !== 'done' || !ref.result) {
    out.why = status === 'queued' || status === 'running' ? null : `the reference is ${status}: it gave no result`;
    return out;
  }
  const t = ref.result.tuning || {};
  out.score = ref.result.score ?? null;
  out.tuning = Object.fromEntries(VARIETY_KEYS.filter((k) => own(t, k)).map((k) => [k, t[k]]));
  if (full) out.days = ref.result.days || [];
  if (rec.status !== 'done' || !rec.result) return out;
  const mine = rec.result.days || [];
  const theirs = ref.result.days || [];
  const tried = triedTable(rec.tried);
  const a = rec.result.values || {};
  const b = ref.result.values || {};
  if (mine.length !== theirs.length || mine.some((d, i) => d.date !== theirs[i].date)) out.why = 'not the same draws: a draw came in between the two runs';
  else if ([...new Set([...Object.keys(a), ...Object.keys(b)])].some((k) => !own(tried, k) && !sameJson(a[k], b[k]))) out.why = 'the served values changed between the two runs';
  else {
    const diffs = mine.map((d, i) => (Number.isFinite(d.excess) && Number.isFinite(theirs[i].excess) ? theirs[i].excess - d.excess : null)).filter((v) => v !== null);
    if (diffs.length) {
      out.comparable = true;
      out.diff = meanSe(diffs);
    }
    const book = bookOf(rec, ref);
    if (book) out.book = book;
    const held = [rec, ref].some((x) => Number.isFinite((x.result.tuning || {}).hits) || Number.isFinite((x.result.tuning || {}).matched));
    if (!diffs.length && !book) {
      out.why = held ? 'no draw was scored in both runs, and the two records do not hold their tickets\' results in the same form' : 'no draw was scored or checked in both runs';
    }
  }
  return out;
}

function viewOf(rec, js, { full = false, root = null } = {}) {
  const lane = laneOf(rec);
  const out = { ...rec, worker: lane, manual: ownManual(rec) };
  if (root && rec.reference) out.reference = referenceOf(root, rec, js, full);
  else if (rec.reference) out.reference = { id: rec.reference, status: 'unknown', comparable: false, why: null };
  if (out.result) out.result = { ...out.result, hitsUnit: hitsUnitOf(rec.game) };
  if (!full && out.result) {
    const { days, values, ...summary } = out.result;
    out.result = { ...summary, dayCount: Array.isArray(days) ? days.length : 0 };
  }
  if (js) {
    const place = js.queued.indexOf(rec.id);
    const running = js.current && js.current.id === rec.id;
    if (rec.status === 'queued' && place >= 0) out.place = place + 1;
    if (running) {
      out.runId = js.current.runId;
      if (rec.status === 'queued') out.status = 'running';   // started, still importing: no progress written yet
    }
    if ((rec.status === 'queued' && place < 0 && !running) || (rec.status === 'running' && !running)) {
      out.status = 'ended';
      out.error = rec.status === 'running'
        ? `the backtest ended without writing a result (killed, or the connection was lost) - see log/${LOG_OF[lane]}`
        : lane === 'server' ? 'no longer in the queue (removed by hand on the Jobs page?)' : `no longer in ${WORD_OF[lane]} queue`;
    }
  }
  return out;
}

// ws: the GPU worker's state, cs: the CPU worker's (workers.lane(kind).backtestState), null without one
function list(root, js, ws = null, cs = null) {
  const states = { gpu: ws, cpu: cs, server: js };
  const recs = allRecords(root).slice(0, KEPT).map((r) => withGateAim(root, viewOf(r, states[laneOf(r)], { root })));
  return {
    backtests: recs, rows: ROWS, limits: limitsAll(Boolean(cs && cs.configured)), daysDefault: DAYS_DEFAULT, daysMax: DAYS_MAX,
    // when a backtest queued now could start: budget 0 = after the next scheduled run
    scheduler: js ? { budget: js.budget, nextSlotSeconds: js.nextSlotSeconds, running: js.current ? js.current.id : null, queued: js.queued.length } : null,
    gpu: ws ? { configured: Boolean(ws.configured), host: ws.host || null, running: ws.current ? ws.current.id : null, queued: ws.queued.length } : { configured: false, host: null, running: null, queued: 0 },
    cpu: cs ? { configured: Boolean(cs.configured), host: cs.host || null, running: cs.current ? cs.current.id : null, queued: cs.queued.length } : { configured: false, host: null, running: null, queued: 0 },
  };
}

// The request's tried values as the record keeps them: { tried } (null when none) or { error }.
function triedOf(root, game, row, tried) {
  if (tried === undefined || tried === null) return { tried: null };
  if (typeof tried !== 'object' || Array.isArray(tried)) return { error: 'tried is a table of settings and values' };
  const keys = Object.keys(tried);
  if (!keys.length) return { tried: null };
  if (keys.length > TRIED_MAX) return { error: `at most ${TRIED_MAX} settings can be tried in one backtest` };
  const params = require('./params');
  const file = params.readParams(root, game).params;
  const out = {};
  for (const key of keys.sort()) {
    if (key.startsWith(TEMPERATURE)) return { error: `${key}: a sampled row's temperature is not read by a backtest` };
    const t = params.targetOf(game, file, key);
    if (t.error) return { error: t.error };
    if (!t.rows.includes(row)) return { error: `${key} is not a setting of ${row}` };
    const v = params.checkValue(t, tried[key]);
    if (v.error) return { error: `${key}: ${v.error}` };
    out[key] = v.value;
  }
  return { tried: out };
}

// Starts one: validates, writes the record, queues the scheduler's job (or the GPU worker's). {ok, status, message, id}
function start(root, body, user, jobs, now = new Date(), workers = null) {
  const b = body || {};
  const game = String(b.game || '');
  const row = String(b.row || '');
  if (!ROWS[row]) return { ok: false, status: 400, message: `${row || 'that row'} cannot be backtested here yet: the statistical, market, boosting and deep-learning rows can; the quantum, ensemble, meta-learner and RL rows come later` };
  if (!canBacktest(game, row)) return { ok: false, status: 400, message: `${game || 'that game'} does not run ${row}${onGpu(row) ? ' (the deep-learning rows are backtested on the lottery games)' : ''}` };
  const lim = limitsFor(row);
  const days = b.days === undefined || b.days === null || b.days === '' ? lim.daysDefault : Number(b.days);
  if (!Number.isInteger(days) || days < 1 || days > lim.daysMax) return { ok: false, status: 400, message: `days is a whole number from 1 to ${lim.daysMax}${lim.gpu ? ' for a deep-learning row (each draw is a retrain)' : ''}` };
  const values = b.values === undefined ? 'served' : String(b.values);
  if (!VALUES.includes(values)) return { ok: false, status: 400, message: 'values is served (with the manual values) or tuned' };
  const tr = triedOf(root, game, row, b.tried);
  if (tr.error) return { ok: false, status: 400, message: tr.error };
  const triedCount = tr.tried ? Object.keys(tr.tried).length : 0;
  // the lane: the GPU worker for a deep-learning row; the CPU worker for the others when one is set up; else the scheduler
  const gpuLane = workers && typeof workers.lane === 'function' ? workers.lane('gpu') : null;
  const cpuLane = workers && typeof workers.lane === 'function' ? workers.lane('cpu') : null;
  const where = lim.gpu ? 'gpu' : cpuLane && cpuLane.config() ? 'cpu' : 'server';
  const lane = where === 'gpu' ? gpuLane : where === 'cpu' ? cpuLane : jobs;
  if (where === 'gpu' && (!gpuLane || !gpuLane.config())) return { ok: false, status: 503, message: 'no GPU worker is set up (config/workers.json): the deep-learning rows cannot be backtested on this server' };
  if (where === 'server' && (!jobs || typeof jobs.queueBacktest !== 'function')) return { ok: false, status: 503, message: 'the schedule is not available here' };
  const id = `${game}-${slug(row)}-${now.toISOString().replace(/[-:.TZ]/g, '').slice(0, 14)}`;
  if (readRecord(root, id)) return { ok: false, status: 409, message: 'a backtest of this row was started this very second - try again' };
  const by = String(user || 'admin').slice(0, 64);
  // a try proposed by a language model (backtestGuide.js, 13 Dec 2026) keeps the proposal's reason
  const note = typeof b.note === 'string' ? b.note.replace(/\s+/g, ' ').trim().slice(0, NOTE_MAX) : '';
  // a deep-learning try is read against the served values on the same draws (12 Dec 2026): a run that stands for
  // them now, or one queued here in front of the try
  let reference = null;
  let referenceNote = '';
  if (where === 'gpu' && values === 'served' && triedCount) {
    const found = findReference(root, game, row, days);
    if (found) {
      reference = found.id;
      referenceNote = ` It is read against the served values' backtest of the same draws (${found.status === 'done' ? 'done' : found.status}).`;
    } else {
      reference = `${id}-ref`;
      writeRecord(root, { id: reference, game, row, days, values: 'served', by, requestedAt: now.toISOString(), status: 'queued', worker: where, referenceFor: id });
      const first = lane.queue(reference, by, days);
      if (!first.ok) {
        try { fs.unlinkSync(fileOf(root, reference)); } catch (e) { /* gone */ }
        return first;
      }
      referenceNote = ` The served values are backtested first on the same ${days} draws, as its reference: about twice the time.`;
    }
  }
  const rec = { id, game, row, days, values, by, requestedAt: now.toISOString(), status: 'queued', worker: where, ...(tr.tried ? { tried: tr.tried } : {}), ...(reference ? { reference } : {}),
    ...(tr.tried && note ? { note } : {}), ...(tr.tried && b.guided === true ? { guided: true } : {}) };
  writeRecord(root, rec);
  const queued = where === 'server' ? lane.queueBacktest(id, rec.by) : lane.queue(id, rec.by, days);
  if (!queued.ok) {
    try { fs.unlinkSync(fileOf(root, id)); } catch (e) { /* gone */ }
    return queued;
  }
  return { ok: true, status: 200, id, ...(reference ? { reference } : {}), message: `${row.replace(/ Model$/, '')} on ${game}, ${days} draws (${values} values${triedCount ? `, trying ${triedCount} other ${triedCount === 1 ? 'value' : 'values'}` : ''}): ${queued.message}${referenceNote}`,
    detail: `${game} ${row} ${days} ${values}${where === 'server' ? '' : ` ${where}`}${triedCount ? ` tried ${Object.entries(tr.tried).map(([k, v]) => `${k}=${JSON.stringify(v)}`).join(' ')}` : ''}` };
}

// Cancels a queued backtest or stops the running one. {ok, status, message}
function cancel(root, id, user, jobs, workers = null) {
  const rec = readRecord(root, id);
  if (!rec) return { ok: false, status: 404, message: 'no such backtest' };
  const where = laneOf(rec);
  const lane = where === 'server' ? jobs : workers && typeof workers.lane === 'function' ? workers.lane(where) : null;
  if (!lane) return { ok: false, status: 503, message: where === 'server' ? 'the schedule is not available here' : 'no worker is available here' };
  const js = lane.backtestState();
  if (js.current && js.current.id === id) {
    const r = lane.stopRun(js.current.runId, user);
    return r.ok ? { ...r, message: 'Backtest stopping' } : r;
  }
  if (rec.status !== 'queued') return { ok: false, status: 409, message: `that backtest is ${rec.status}, not queued` };
  const r = where === 'server' ? lane.cancelBacktest(id, user) : lane.cancel(id, user);
  writeRecord(root, { ...rec, status: 'cancelled', finishedAt: new Date().toISOString(), error: `cancelled by ${String(user || 'admin').slice(0, 64)}` });
  return r.ok ? r : { ok: true, status: 200, message: 'Backtest cancelled' };
}

// Delete (14 Nov 2026): the backtest's record. Refused while it is queued or running (stop or cancel it first).
// The lane's log keeps its lines; nothing that is served is touched (a backtest writes none of it).
function remove(root, id, user, jobs, workers = null) {
  const rec = readRecord(root, id);
  if (!rec) return { ok: false, status: 404, message: 'no such backtest' };
  const where = laneOf(rec);
  const lane = where === 'server' ? jobs : workers && typeof workers.lane === 'function' ? workers.lane(where) : null;
  const js = lane && typeof lane.backtestState === 'function' ? lane.backtestState() : null;
  if (js && ((js.current && js.current.id === rec.id) || js.queued.includes(rec.id))) {
    return { ok: false, status: 409, message: `that backtest is ${js.current && js.current.id === rec.id ? 'running: stop' : 'queued: cancel'} it first` };
  }
  if (!js && (rec.status === 'queued' || rec.status === 'running')) return { ok: false, status: 409, message: `that backtest is ${rec.status}: stop or cancel it first` };
  try { fs.unlinkSync(fileOf(root, rec.id)); } catch (e) { return { ok: false, status: 500, message: `could not delete the record (${e.code || e.message})` }; }
  return { ok: true, status: 200, message: 'Backtest deleted', detail: `${rec.id} ${rec.game} ${rec.row} ${rec.status}` };
}

// The tried values as {setting: value}. The request stores them that way; RunBacktest.py rewrites them when it starts
// as [{key, value, served}] (with_tried), which is what a finished record holds. Until 3 Dec 2026 serve read only the
// first form, so every finished try was refused with "0 is not a setting of a model <game> runs".
function triedTable(tried) {
  if (Array.isArray(tried)) return Object.fromEntries(tried.filter((l) => l && typeof l === 'object' && typeof l.key === 'string').map((l) => [l.key, l.value]));
  return tried && typeof tried === 'object' ? tried : {};
}
// The gate record's aim beside a result's gate scores (3 Dec 2026): a deep-learning gate may have scored variety,
// which is another score than a backtest's. A record written before RunBacktest.gate_of kept the aim gets it from
// the gate record of the same date in the settings file.
function withGateAim(root, view) {
  const g = view && view.result && view.result.gate;
  if (!g || g.aim !== undefined) return view;
  const now = ((readJsonFile(path.join(root, `bestParams_${view.game}.json`)) || {}).tuningGate || {})[view.row];
  return { ...view, result: { ...view.result, gate: { ...g, aim: now && now.date === g.date ? (now.aim || null) : null } } };
}
function readJsonFile(file) {
  try { return JSON.parse(fs.readFileSync(file, 'utf-8')); } catch (e) { return null; }
}

// Serve (1 Dec 2026): the values a finished backtest tried become manual values on Parameters (params.setOverride:
// they win over the tuners until released). Every value is checked before the first is set, so it is all or nothing.
function serve(root, id, user, now = new Date()) {
  const rec = readRecord(root, id);
  if (!rec) return { ok: false, status: 404, message: 'no such backtest' };
  const tried = triedTable(rec.tried);
  const keys = Object.keys(tried).sort();
  if (!keys.length) return { ok: false, status: 409, message: 'that backtest tried no other values: there is nothing to serve' };
  if (rec.status !== 'done') return { ok: false, status: 409, message: `that backtest is ${rec.status}: only a finished one can be served` };
  const params = require('./params');
  const file = params.readParams(root, rec.game).params;
  for (const key of keys) {
    const t = params.targetOf(rec.game, file, key);
    if (t.error) return { ok: false, status: 409, message: t.error };
    const v = params.checkValue(t, tried[key]);
    if (v.error) return { ok: false, status: 409, message: `${key}: ${v.error}` };
  }
  let last = null;
  for (const key of keys) {
    last = params.setOverride(root, rec.game, key, tried[key], `tried in backtest ${rec.id}`, user, now);
    if (!last.ok) return last;
  }
  writeRecord(root, { ...rec, servedAt: now.toISOString(), servedBy: String(user || 'admin').slice(0, 64) });
  return { ok: true, status: 200, detail: `${rec.id} ${keys.map((k) => `${k}=${JSON.stringify(tried[k])}`).join(' ')}`,
    message: `${keys.length} ${keys.length === 1 ? 'value is' : 'values are'} now served for ${rec.game} as manual values (Parameters): ${keys.join(', ')}. They win over the tuners until removed there. ${last.message.slice(Math.max(0, last.message.indexOf('Used from')))}` };
}

// The routes (administrator only; system.js passes its guard, form token, JSON body and audit log).
function install(app, { root, jobs, workers = null, guard, jsonBody, csrf, safe, json, reply, audit }) {
  const state = () => (jobs && typeof jobs.backtestState === 'function' ? jobs.backtestState() : null);
  const laneState = (kind) => (workers && typeof workers.lane === 'function' ? workers.lane(kind).backtestState() : null);
  app.get('/api/admin/backtests', guard, safe((req, res) => json(res, list(root, state(), laneState('gpu'), laneState('cpu')))));
  // proposals from a language model for a deep-learning row (backtestGuide.js): before /:id, which would take "guide"
  const guide = require('./backtestGuide');
  app.get('/api/admin/backtests/guide', guard, safe((req, res) => {
    const r = guide.build(root, String(req.query.game || ''), String(req.query.row || ''), req.query.count);
    return r.ok ? json(res, r) : json(res, { error: r.message }, r.status);
  }));
  app.post('/api/admin/backtests/guide/check', guard, jsonBody, csrf, safe((req, res) => {
    const r = guide.check(root, req.body);
    return reply(res, r, r.ok ? { sets: r.sets } : {});
  }));
  app.post('/api/admin/backtests/guide/start', guard, jsonBody, csrf, safe((req, res) => {
    const r = guide.start(root, req.body, req.user.name, jobs, new Date(), workers);
    if (r.ids && r.ids.length) audit.record('backtest.guided', req, req.user.name, r.detail || r.ids.join(' '));
    return reply(res, r, r.ok ? { ids: r.ids } : {});
  }));
  // a local model as the one that answers (14 Dec 2026): asked in the background, read with GET
  const councilBusy = () => {
    try {
      const s = jobs.status();
      return Boolean((s.current && s.current.key === 'councilRows') || (s.queue || []).some((q) => q.key === 'councilRows'));
    } catch (e) { return false; }
  };
  app.get('/api/admin/backtests/guide/ask', guard, safe((req, res) => json(res, { ask: guide.askView(root), models: require('./llmManager').knownModels() })));
  app.post('/api/admin/backtests/guide/ask', guard, jsonBody, csrf, safe((req, res) => {
    const r = guide.askStart(root, req.body, req.user.name, { councilBusy });
    if (r.ok) audit.record('backtest.guide.asked', req, req.user.name, r.detail);
    return reply(res, r);
  }));
  app.post('/api/admin/backtests/guide/ask/stop', guard, jsonBody, csrf, safe((req, res) => reply(res, guide.askStop(req.user.name))));
  app.get('/api/admin/backtests/:id', guard, safe((req, res) => {
    const rec = readRecord(root, req.params.id);
    if (!rec) return json(res, { error: 'no such backtest' }, 404);
    const lane = laneOf(rec);
    return json(res, withGateAim(root, viewOf(rec, lane === 'server' ? state() : laneState(lane), { full: true, root })));
  }));
  app.post('/api/admin/backtests/start', guard, jsonBody, csrf, safe((req, res) => {
    const r = start(root, req.body, req.user.name, jobs, new Date(), workers);
    if (r.ok) audit.record('backtest.started', req, req.user.name, r.detail);
    reply(res, r, r.ok ? { id: r.id } : {});
  }));
  app.post('/api/admin/backtests/:id/cancel', guard, jsonBody, csrf, safe((req, res) => {
    const r = cancel(root, String(req.params.id || ''), req.user.name, jobs && typeof jobs.backtestState === 'function' ? jobs : null, workers);
    if (r.ok) audit.record('backtest.cancelled', req, req.user.name, String(req.params.id));
    return reply(res, r);
  }));
  app.post('/api/admin/backtests/:id/serve', guard, jsonBody, csrf, safe((req, res) => {
    const r = serve(root, String(req.params.id || ''), req.user.name);
    if (r.ok) audit.record('backtest.served', req, req.user.name, r.detail);
    return reply(res, r);
  }));
  app.post('/api/admin/backtests/:id/delete', guard, jsonBody, csrf, safe((req, res) => {
    const r = remove(root, String(req.params.id || ''), req.user.name, jobs && typeof jobs.backtestState === 'function' ? jobs : null, workers);
    if (r.ok) audit.record('backtest.deleted', req, req.user.name, r.detail);
    return reply(res, r);
  }));
}

module.exports = { DIR, ROWS, GPU_ROWS, LIMITS, DAYS_DEFAULT, DAYS_MAX, GPU_DAYS_DEFAULT, GPU_DAYS_MAX, canBacktest, onGpu, limitsFor, readRecord, writeRecord, allRecords, list, start, cancel, remove, serve, triedTable, withGateAim, triedOf, viewOf, findReference, referenceOf, hitsUnitOf, install };
