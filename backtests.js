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
//
// Run again (18 Dec 2026): a deep-learning backtest retrains from a random initialisation, so two runs of the same
// values on the same draws differ. A finished one can be repeated (start with {rerunOf}): the new records are pinned
// on the first run's draws and replay its values, they form a group with it, and the pages read the spread between
// the runs - see "Run again" below.
const fs = require('fs');
const path = require('path');

const DIR = path.join('config', 'backtests');
const KEPT = 100;                // the newest backtests the list shows: groups of repeats count once (18 Dec 2026)
const REPEATS_MAX = 5;           // runs one Run again queues (each with its reference run: twice as many)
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
// never a repeat (rerunOf) or a pinned run (through): it did not walk today's newest draws (18 Dec 2026)
function findReference(root, game, row, days) {
  return allRecords(root).find((r) => r.game === game && r.row === row && r.days === days && (r.values || 'served') === 'served'
    && !Object.keys(triedTable(r.tried)).length && laneOf(r) === 'gpu' && !r.rerunOf && !r.through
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

// --- Run again: the group of a run and its repeats (18 Dec 2026) --------------------------------------------------------
// A repeat's record carries rerunOf = the id of the group's first run (a repeat of a repeat names the same first run,
// never a chain), through = the newest draw it may see (RunBacktest.py runs it on the training data cut at that date:
// the same draws whatever came in since) and replay = the values the first run ran with. A group is the first run
// and every record whose rerunOf is its id; when the first run's record was deleted the group is still there, under
// its oldest remaining member.
//
// What the figures say: the spread between runs is the chance in a retrain on these draws - nothing about other
// draws. Everything below is pure: records in, figures out.
const isDay = (v) => typeof v === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(v);
const dayDates = (rec) => ((rec && rec.result && rec.result.days) || []).map((d) => (d ? d.date : null));
const hasValues = (rec) => Boolean(rec && rec.result && rec.result.values && typeof rec.result.values === 'object' && !Array.isArray(rec.result.values));
const groupKey = (rec) => (rec.rerunOf && ID.test(String(rec.rerunOf)) ? String(rec.rerunOf) : rec.id);
const sameValues = (a, b) => [...new Set([...Object.keys(a), ...Object.keys(b)])].every((k) => own(a, k) && own(b, k) && sameJson(a[k], b[k]));
const onlyTriedDiffer = (a, b, tried) => [...new Set([...Object.keys(a), ...Object.keys(b)])].every((k) => own(tried, k) || sameJson(a[k], b[k]));
// --- the data a repeat is checked against (decision of 20 Dec 2026) -----------------------------------------------------
// result.dataSha256 is the fingerprint of the training data up to a run's newest draw (18 Dec 2026); Run again hands
// the group's to every repeat (replay.dataSha256) and RunBacktest.py checks it before the repeat trains. A first run
// from before 18 Dec 2026 holds none, so its first repeat runs unchecked - on a history that may have changed since
// (draws were added to the middle of pick3's on 20 Dec 2026). Nothing is written to the first run's record for it:
// - an unchecked repeat says so in its own result (dataChecked false, RunBacktest.data_marks) beside the fingerprint
//   of its own cut copy; a repeat written by the script of 18-19 Dec has the fingerprint without the word, and is
//   told by its record, which handed it no fingerprint (replay.dataSha256);
// - the group's reference stays what it was, the fingerprint of its oldest counted run that holds one. When that
//   run is an unchecked repeat, every later repeat is checked against a fingerprint taken at that repeat and not at
//   the first run: its record says so (replay.dataSha256From = {run, at}), and so do the words of a mismatch;
// - a repeat that was checked against such a reference hands the same {run, at} on, so the mark outlives the record
//   of the repeat it was taken at;
// - such a side is repeated once, and again only once that repeat has finished (rerun): repeats queued beside it would
//   run unchecked too. A run whose own fingerprint is not the group's is left out as 'other data' (countedOf).
// The pages read one word, noFingerprint (true or absent): on a record that can be run again, on a group and on its
// comparison with the served values - the runs are then not known to have read the first run's data. A record that can
// be run again also says noFingerprintServedOnly (true or absent) when its word is about the served values' side
// alone (20 Dec 2026).
const shaOf = (v) => (typeof v === 'string' && /^[0-9a-f]{64}$/.test(v) ? v : null);
// {run, at} when the fingerprint a finished run holds was not checked against a first run's; null when it was, or
// when the run is a first run itself
function takenAt(rec) {
  if (!rec.rerunOf && !rec.through) return null;
  const replay = rec.replay && typeof rec.replay === 'object' ? rec.replay : {};
  if (rec.result.dataChecked === false || !shaOf(replay.dataSha256)) return { run: rec.id, at: rec.startedAt || rec.finishedAt || null };
  const from = replay.dataSha256From;
  return from && typeof from === 'object' && typeof from.run === 'string' ? { run: from.run, at: typeof from.at === 'string' ? from.at : null } : null;
}
// The fingerprint the repeats of these finished runs (oldest first) are checked against: {sha, from}. sha: that of
// the oldest run that holds one (null: none, a repeat runs unchecked); from: takenAt of that run. Decision of 20 Dec
// 2026: when the runs hold a first run (no rerunOf, no through) without a fingerprint, the one held is never a first
// run's, whatever the holder's record says (a repeat queued by the server of 18-19 Dec looks checked).
function dataReferenceOf(recs) {
  const held = recs.find((r) => shaOf(r.result.dataSha256));
  if (!held) return { sha: null, from: null };
  const firstWithout = recs.some((r) => !r.rerunOf && !r.through && !shaOf(r.result.dataSha256));
  const from = takenAt(held) || (firstWithout ? { run: held.id, at: held.startedAt || held.finishedAt || null } : null);
  return { sha: held.result.dataSha256, from };
}
const noFirstFingerprint = (recs) => { const ref = dataReferenceOf(recs); return !ref.sha || Boolean(ref.from); };
// The newest draw a finished run walked: what a repeat is pinned on. RunBacktest.py writes it (result.through) since
// 18 Dec 2026; an older record tells it only when its day lines are every draw it walked - as many lines as draws,
// each with its date - since the lockbox draws are left out of the lines. null: it cannot be told.
function throughOf(rec) {
  const r = rec && rec.result;
  if (!r) return null;
  if (isDay(r.through)) return r.through;
  const dates = dayDates(rec);
  if (!dates.length || dates.length !== rec.days || !dates.every(isDay)) return null;
  return dates.reduce((a, b) => (a > b ? a : b));
}
// the group's records in run order (oldest first), from the records given
function membersOf(all, key) {
  return all.filter((r) => groupKey(r) === key)
    .sort((a, b) => String(a.requestedAt || '').localeCompare(String(b.requestedAt || '')) || String(a.id).localeCompare(String(b.id)));
}
const headOf = (members, key) => members.find((r) => r.id === key) || members[0] || null;
// {n, mean, se, lowest, highest} of the numbers among `values` (se between runs: sd / sqrt(n), null below 2), or null.
// Runs that all gave the same figure have a spread of exactly 0 and that figure as their mean, whatever the rounding
// of a sum leaves (18 Dec 2026): pooled() tells "no spread" by it.
function spread(values) {
  const v = values.filter((x) => typeof x === 'number' && Number.isFinite(x));
  if (!v.length) return null;
  const m = meanSe(v);
  const lowest = Math.min(...v);
  const highest = Math.max(...v);
  const flat = lowest === highest;
  return { n: m.n, mean: flat ? lowest : m.mean, se: flat && m.n > 1 ? 0 : m.se, lowest, highest };
}
// The two-sided 95% value of Student's t by degrees of freedom: what a difference of two means has to clear, in
// standard errors. Past 30 the value of the range's lower end, so never too low.
const T95 = [null, 12.71, 4.30, 3.18, 2.78, 2.57, 2.45, 2.36, 2.31, 2.26, 2.23, 2.20, 2.18, 2.16, 2.14, 2.13, 2.12, 2.11, 2.10, 2.09, 2.09,
  2.08, 2.07, 2.07, 2.06, 2.06, 2.06, 2.05, 2.05, 2.05, 2.04];
const t95 = (df) => (!Number.isInteger(df) || df < 1 ? null : df <= 30 ? T95[df] : df <= 40 ? 2.04 : df <= 60 ? 2.02 : df <= 120 ? 2.00 : 1.98);
// The tickets of whole runs, in bookOf's unit: euro of profit where the game pays and a bet was booked, else the
// numbers matched. A run's figure is the total over its draws: the day lines' where they hold one, else the record's
// one total when that sets each ticket against its own draw (an older total, a draw late, is not on this footing).
function ticketsUnit(game, recs) {
  const paid = recs.some((r) => (r.result.days || []).some((d) => d && Number.isFinite(d.profit)) || Number.isFinite((r.result.tuning || {}).hits));
  return paid ? hitsUnitOf(game) : 'hits';
}
function ticketsTotal(rec, unit) {
  const key = unit === 'eur' ? 'profit' : 'hits';
  const v = (rec.result.days || []).map((d) => (d ? d[key] : null)).filter((x) => Number.isFinite(x));
  if (v.length) return cents(v.reduce((x, y) => x + y, 0));
  const t = rec.result.tuning || {};
  return Number.isFinite(t.hits) && t.hits_draws > 0 && t.hits_pairing === 'same draw' && unit === hitsUnitOf(rec.game) ? t.hits : null;
}
const matchedTotal = (rec) => { const t = rec.result.tuning || {}; return Number.isFinite(t.matched) && t.numbers > 0 ? t.matched : null; };
// the three figures over runs: the score (none at validation share 0), the tickets, the numbers matched. A record
// that does not hold a figure is left out of that figure only.
const figuresOf = (recs, unit) => ({
  score: spread(recs.map((r) => r.result.score)), tickets: spread(recs.map((r) => ticketsTotal(r, unit))), matched: spread(recs.map(matchedTotal)),
});
// The runs of one group that count: done, and comparable with the oldest done one (the base) - the same draw dates
// and the same values. {members, head, base, counted, views, reasonOf}: reasonOf(record) is null for a counted run,
// else why not - its status while it is not done, 'other draws', 'other values', 'other data'.
// 'other data' (20 Dec 2026): a run whose own fingerprint differs from the group's (dataReferenceOf of the runs that
// would count) read another history.
function countedOf(all, key, js) {
  const members = membersOf(all, key);
  const views = new Map(members.map((r) => [r.id, viewOf(r, js)]));
  const base = members.find((r) => views.get(r.id).status === 'done' && hasValues(r)) || null;
  const dates = base ? dayDates(base) : [];
  const comparable = (r) => views.get(r.id).status === 'done' && hasValues(r) && sameJson(dayDates(r), dates) && sameValues(r.result.values, base.result.values);
  const sha = base ? dataReferenceOf(members.filter(comparable)).sha : null;
  const reasonOf = (r) => {
    const status = views.get(r.id).status;
    if (status !== 'done') return status;
    if (!hasValues(r)) return 'no result';
    if (!sameJson(dayDates(r), dates)) return 'other draws';
    if (!sameValues(r.result.values, base.result.values)) return 'other values';
    const own = shaOf(r.result.dataSha256);
    return own && own !== sha ? 'other data' : null;
  };
  return { members, head: headOf(members, key), base, counted: members.filter((r) => reasonOf(r) === null), views, reasonOf };
}
const NOTE_OF = {
  spread: null, 'one run a side': 'one run a side: no spread', 'one reference run': 'one reference run: its own chance is not in this figure',
  'one try run': 'one run of the try: its own chance is not in this figure', 'no spread between the runs': 'no spread between the runs: no bar',
};
// What stands where a verdict would (18 Dec 2026). A "no effect" verdict needs as much proof as a signal, so a
// difference under its bar is never called "no difference": it is not shown, which is all the runs say. With fewer
// than VERDICT_RUNS counted runs on a side nothing is concluded either way.
const VERDICT_RUNS = 3;
const VERDICT = { above: 'above its bar', below: 'below its bar: not shown', few: 'too few runs to tell' };
// One figure of the try against the served values, pooled (not paired): the mean of the try's runs minus the mean of
// the reference's (the score, the profit and the numbers matched alike: above 0, the try is higher). se: of that
// difference, sqrt(se_try^2 + se_ref^2) - the two sides' spreads are not assumed equal - only when both sides have
// two runs or more. bar: what the difference has to clear, t * se with Student's two-sided 95% value at df degrees of
// freedom. df (18 Dec 2026): Welch-Satterthwaite's, (va + vb)^2 / (va^2 / (nTry - 1) + vb^2 / (nRef - 1)) with va and
// vb the two squared standard errors, floored to a whole number of at least 1 for the table (lower is the safe side:
// a higher bar). nTry + nRef - 2, as it was first built, belongs to a pooled variance and is a 95% bar only when both
// sides have as many runs and the same spread: with 5 runs against 2 it cleared in 9 to 19% of cases by chance.
// Without spread on either side (every run of a side gave the same figure) the se is 0 and there is no bar: any
// difference at all would clear it. kind says which case holds and note is its line for the page (null for the
// normal case, 'spread'); verdict is the word for a difference that has a bar (VERDICT; null without one).
// Decision of 18 Dec 2026: when one side has more than twice the runs of the other (DF_RATIO), df is the smaller
// side's own, min(nTry, nRef) - 1 - never above Welch-Satterthwaite's. The floored Welch value is a 95% bar for
// sides of about the same size only. Tries that share one reference group fill it together, so 3 runs against 11
// is reachable: simulated without a true difference and with the same spread on both sides, "above its bar" then
// showed in 6.2% of cases (7.0% with 3 against 30). With the smaller side's own it shows in 0.1 to 4.8% (3 against
// 11, bell-shaped figures, spreads equal or up to ten times apart); up to twice the runs the Welch value stays at
// 2.5 to 5.7% (3 against 3, 5, 6; 4 against 8; 5 against 5).
const DF_RATIO = 2;
function pooled(a, b) {
  if (!a || !b) return null;
  const difference = a.mean - b.mean;
  const both = a.n >= 2 && b.n >= 2;
  const se = both ? Math.sqrt(a.se ** 2 + b.se ** 2) : null;
  const barred = both && se > 0;
  const kind = barred ? 'spread' : both ? 'no spread between the runs' : a.n === 1 && b.n === 1 ? 'one run a side' : b.n === 1 ? 'one reference run' : 'one try run';
  let df = null;
  if (barred) {
    const va = a.se ** 2;
    const vb = b.se ** 2;
    // 1e-9: a whole number that the arithmetic leaves a hair under itself (4 as 3.9999999999) is that number
    df = Math.max(a.n, b.n) > DF_RATIO * Math.min(a.n, b.n) ? Math.min(a.n, b.n) - 1
      : Math.max(1, Math.floor((va + vb) ** 2 / (va ** 2 / (a.n - 1) + vb ** 2 / (b.n - 1)) + 1e-9));
  }
  const t = barred ? t95(df) : null;
  const bar = barred ? t * se : null;
  const clears = barred ? Math.abs(difference) > bar : null;
  const verdict = !barred ? null : Math.min(a.n, b.n) < VERDICT_RUNS ? VERDICT.few : clears ? VERDICT.above : VERDICT.below;
  return { difference, se, nTry: a.n, nRef: b.n, df, t, bar, clears, verdict, kind, note: NOTE_OF[kind], try: a, reference: b };
}
const NO_FIGURE_IN_COMMON = 'the runs of the two sides hold no figure in common';
// The reference runs of a try's group (18 Dec 2026: one answer for the group's comparison and for Run again, whichever
// member is looked at). The reference group is the group of the reference of the oldest member whose reference still
// has a record. When no named reference has a record, it is the group keyed by a named id while that group still
// holds a run (decision of 18 Dec 2026: the first reference run was deleted, its repeats remain and still count).
// `usable`: the reference group's finished runs on the try's draw dates whose values differ from the try's in the
// tried keys alone, oldest first - all with the values of the oldest of them, so one set of values stands on the
// reference side. They are taken from every finished run of the reference group, not only from those that count in
// its own figures (decision of 18 Dec 2026): a reference repeated on the draws of a try whose reference walked other
// draws is 'other draws' in the reference group and usable for that try. When the reference group's oldest finished
// run is on the try's draws - the normal case - these are the runs its own figures count.
// `fitting`: the oldest finished run of the reference group, on whatever draws, whose values differ from the try's in
// the tried keys alone: what Run again replays on the try's draws when no run is usable.
// {key, theirs, usable, fitting, why, named}: why says that there is no usable run (yet), named is the reference id
// the oldest member carries. null: the group is not a try's.
const WAITING = 'waiting for a reference run';
function referenceRunsOf(all, mine, js) {
  if (!mine.base) return null;
  const named = mine.members.filter((r) => r.reference);
  if (!named.length) return null;
  const refRec = named.map((m) => all.find((r) => r.id === m.reference)).find(Boolean);
  const key = refRec ? groupKey(refRec) : named.map((m) => String(m.reference)).find((id) => membersOf(all, id).length) || null;
  if (!key) return { key: null, theirs: null, usable: [], fitting: null, why: 'the reference was deleted', named: named[0].reference };
  const theirs = countedOf(all, key, js);
  const tried = triedTable(mine.base.tried);
  const dates = dayDates(mine.base);
  const pin = throughOf(mine.base);
  const fits = (r) => onlyTriedDiffer(r.result.values, mine.base.result.values, tried);
  const finished = theirs.members.filter((r) => theirs.views.get(r.id).status === 'done' && hasValues(r));
  const onDraws = finished.filter((r) => sameJson(dayDates(r), dates));
  const oldest = onDraws.find(fits) || null;
  const alike = oldest ? onDraws.filter((r) => sameValues(r.result.values, oldest.result.values)) : [];
  // 20 Dec 2026: as in countedOf, a run whose own fingerprint differs from theirs read another history
  const sha = dataReferenceOf(alike).sha;
  const usable = alike.filter((r) => !shaOf(r.result.dataSha256) || r.result.dataSha256 === sha);
  let why = null;
  if (!usable.length) {
    // a run that waits pinned on other draws than the try's will not be usable: it is not waited for
    const waiting = theirs.members.some((r) => ['queued', 'running'].includes(theirs.views.get(r.id).status) && (!isDay(r.through) || !pin || r.through === pin));
    why = waiting ? WAITING : !finished.length ? 'no reference run gave a result'
      : !onDraws.length ? 'no reference run on the same draws' : 'the reference runs differ in other values than the tried ones';
  }
  return { key, theirs, usable, fitting: finished.find(fits) || null, why, named: named[0].reference };
}
// The try's group against its reference's group (referenceRunsOf). null: the group is not a try's. why: no reference
// run can be used (yet), or the two sides have runs but no figure that both hold (a try without a score beside an
// older reference whose ticket total is a draw late); figures is then null.
function comparisonOf(all, mine, js) {
  const refs = referenceRunsOf(all, mine, js);
  if (!refs) return null;
  const out = { reference: refs.key, head: refs.theirs && refs.theirs.head ? refs.theirs.head.id : null, why: refs.why, unit: null,
    runs: { try: mine.counted.length, reference: refs.usable.length }, figures: null };
  if (!refs.usable.length) return out;
  const unit = ticketsUnit(mine.base.game, [...mine.counted, ...refs.usable]);
  const a = figuresOf(mine.counted, unit);
  const b = figuresOf(refs.usable, unit);
  const figures = { score: pooled(a.score, b.score), tickets: pooled(a.tickets, b.tickets), matched: pooled(a.matched, b.matched) };
  if (!figures.score && !figures.tickets && !figures.matched) return { ...out, why: NO_FIGURE_IN_COMMON };
  // the served values' side (20 Dec 2026): its runs are not known to have read their first run's data - said only
  // when that side holds a repeat, the one run that can have read another history than its first run
  const unchecked = refs.usable.some((r) => r.rerunOf) && noFirstFingerprint(refs.usable);
  return { ...out, unit, figures, ...(unchecked ? { noFingerprint: true } : {}) };
}
// A group for the pages: {first (the id every repeat names), head (the record the pages fold it under), draws,
// through, counts: {runs, done, counted, queued, running, leftOut}, unit, figures: {score, tickets, matched} (each
// {n, mean, se, lowest, highest} or null), comparison} and, in full, runs: one line a run. js: the state of the
// lane's queue (null: the statuses as recorded). null: no such record.
function groupOf(root, key, js = null, { all = null, full = false } = {}) {
  const recs = all || allRecords(root);
  const mine = countedOf(recs, key, js);
  if (!mine.head) return null;
  const { members, base, counted, views, reasonOf } = mine;
  const statusIs = (word) => members.filter((r) => views.get(r.id).status === word).length;
  const counts = { runs: members.length, done: statusIs('done'), counted: counted.length, queued: statusIs('queued'), running: statusIs('running') };
  counts.leftOut = counts.runs - counts.counted - counts.queued - counts.running;
  const unit = ticketsUnit(mine.head.game, counted);
  const out = { first: key, head: mine.head.id, draws: base ? dayDates(base).length : mine.head.days, through: (base && throughOf(base)) || mine.head.through || null,
    counts, unit, figures: figuresOf(counted, unit), comparison: comparisonOf(recs, mine, js) };
  // 20 Dec 2026: the group's first run holds no fingerprint of its data, so its repeats are not checked against it
  if (base && noFirstFingerprint(counted)) out.noFingerprint = true;
  if (full) {
    out.runs = members.map((r) => {
      const view = views.get(r.id);
      const done = view.status === 'done' && r.result;
      const t = (done && r.result.tuning) || {};
      const why = reasonOf(r);
      return { id: r.id, status: view.status, requestedAt: r.requestedAt || null, startedAt: r.startedAt || null, seconds: Number.isFinite(r.seconds) ? r.seconds : null,
        counted: why === null, reason: why, error: why !== null && view.error ? String(view.error) : null,
        score: done && Number.isFinite(r.result.score) ? r.result.score : null, tickets: done ? ticketsTotal(r, unit) : null,
        matched: done ? matchedTotal(r) : null, matchedOf: done && matchedTotal(r) !== null ? t.numbers : null,
        tuning: Object.fromEntries(VARIETY_KEYS.filter((k) => own(t, k)).map((k) => [k, t[k]])) };
    });
  }
  return out;
}

// all: every record, when the caller has read them (the list); with a root the view says where the record stands in
// its group - rerunOf (null: not a repeat), groupHead (the id the pages fold it under: its own without a group) - and
// the head carries the group (null without a repeat). The list leaves the replayed values out, as it does the result's.
function viewOf(rec, js, { full = false, root = null, all = null } = {}) {
  const lane = laneOf(rec);
  const out = { ...rec, worker: lane, manual: ownManual(rec), rerunOf: rec.rerunOf || null, groupHead: groupKey(rec) };
  if (root) {
    const recs = all || allRecords(root);
    const key = groupKey(rec);
    const members = membersOf(recs, key);
    out.groupHead = (headOf(members, key) || rec).id;
    out.group = out.groupHead === rec.id && members.some((r) => r.rerunOf) ? groupOf(root, key, js, { all: recs, full }) : null;
    // 20 Dec 2026: a run that can be run again says when its repeats have no first run's fingerprint to be checked
    // against - the reference rerun() would hand them (the group's, or the run's own when it is left out of it), or
    // the one it would hand the repeats of the served values (their usable runs')
    if (rec.status === 'done' && onGpu(rec.row) && lane === 'gpu' && hasValues(rec) && throughOf(rec)) {
      const mine = countedOf(recs, key, js);
      const counts = mine.reasonOf(rec) === null;
      const refs = counts ? referenceRunsOf(recs, mine, js) : null;
      const own = noFirstFingerprint(counts ? mine.counted : [rec]);
      const served = Boolean(refs && refs.usable.length && noFirstFingerprint(refs.usable));
      if (own || served) out.noFingerprint = true;
      // 20 Dec 2026: the word is about the served values' side alone - Run again's dialog says it only while that side
      // is to be repeated too
      if (!own && served) out.noFingerprintServedOnly = true;
    }
  }
  if (!full) delete out.replay;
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
  // The newest KEPT backtests, a run with its repeats counted once (18 Dec 2026): a group stands where its newest
  // run stands, its head first and the other runs under it in run order - repeats push no other backtest out.
  const all = allRecords(root);
  const keys = [...new Set(all.map(groupKey))].slice(0, KEPT);
  const shown = keys.flatMap((key) => { const members = membersOf(all, key); const head = headOf(members, key); return [head, ...members.filter((r) => r !== head)]; });
  const recs = shown.map((r) => withGateAim(root, viewOf(r, states[laneOf(r)], { root, all })));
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

// Run again (18 Dec 2026): start's second form of body, {rerunOf: <id>, repeats: 1..5 (1), withReference: true|false}.
// The source: a finished deep-learning backtest with the values it ran with. The statistical, market and boosting
// rows are seeded - a repeat on the same draws is the same number - so they are refused. Each repeat is a new record
// with rerunOf (the group's first run), through (the source's newest draw: the same draws) and replay (the source's
// result.values and fromDefault, copied here, never taken from the request: the same values); it keeps the source's
// tried lines, so the pages and Serve read it as the source.
// The reference: a try is read against the served values on the same draws, and that run is a random retrain too, so
// by default it is repeated as often - every repeat queues a repeat of the reference in front of it (ref 1, try 1,
// ref 2, try 2: a stop halfway leaves the reference at most one run ahead, and both sides run through the same hours).
// Which reference (18 Dec 2026): the group's, not the clicked record's - the oldest finished run of the reference
// group that the group's comparison counts (referenceRunsOf: the same draws, values that differ in the tried keys
// alone). So the outcome is the same from whichever run of the group Run again was clicked: a repeat whose own
// reference failed still gets the reference repeated, and a deleted first reference does not stop it while the
// reference group holds a finished run. When no reference is repeated (none can be used, or withReference false) the
// new records name that same run as their reference - the reference group's head when none is finished - and the
// message says which holds. Only a source that is itself left out of its group's figures keeps its own reference.
// A try whose reference walked other draws (decision of 18 Dec 2026): no reference run is usable, but the reference
// group holds a finished run whose values differ from the try's in the tried keys alone (referenceRunsOf: fitting).
// Its values are then replayed on the TRY's pin, with the try group's fingerprint of the data (the reference's own
// is for another cut). These runs join the reference group (rerunOf its first run), where they are 'other draws',
// and count for this try's comparison because they are on its dates; the message says so. Without such a run, and
// none on its way, the message says that a reference needs a new backtest.
// All or nothing: one id that exists or one refusal of the queue, and nothing stays written or queued - but for a
// run that had started meanwhile (kept: its id; it keeps its record and the message says whether it was stopped).
// {ok, status, message, id (the first new run), ids, references, rerunOf, through, repeats, estimateSeconds, detail}
const hoursText = (seconds) => { const h = Math.max(1, Math.round(seconds / 1800)) / 2; return h === 0.5 ? 'half an hour' : h === 1 ? '1 hour' : `${h} hours`; };
function rerun(root, b, user, now, workers) {
  const src = readRecord(root, b.rerunOf);
  if (!src) return { ok: false, status: 404, message: 'no such backtest' };
  const repeats = b.repeats === undefined || b.repeats === null || b.repeats === '' ? 1 : Number(b.repeats);
  if (!Number.isInteger(repeats) || repeats < 1 || repeats > REPEATS_MAX) return { ok: false, status: 400, message: `repeats is a whole number from 1 to ${REPEATS_MAX}` };
  if (b.withReference !== undefined && b.withReference !== null && typeof b.withReference !== 'boolean') return { ok: false, status: 400, message: 'withReference is true or false' };
  const { game, row, days } = src;
  const name = String(row || 'that row').replace(/ Model$/, '');
  if (!onGpu(row) || laneOf(src) !== 'gpu' || !canBacktest(game, row)) return { ok: false, status: 400, message: `a repeat of ${name} gives the same result on the same draws: start a new backtest instead` };
  const lane = workers && typeof workers.lane === 'function' ? workers.lane('gpu') : null;
  if (!lane || !lane.config()) return { ok: false, status: 503, message: 'no GPU worker is set up (config/workers.json): the deep-learning rows cannot be backtested on this server' };
  const js = typeof lane.backtestState === 'function' ? lane.backtestState() : null;
  const status = viewOf(src, js).status;
  if (status !== 'done') return { ok: false, status: 409, message: `that backtest is ${status}: only a finished one can be run again` };
  if (!hasValues(src)) return { ok: false, status: 409, message: 'that backtest does not hold the values it ran with: start a new backtest' };
  const through = throughOf(src);
  if (!through) return { ok: false, status: 409, message: 'the draws of this run cannot be told exactly (it is from before 18 Dec 2026 and lockbox draws were left out): start a new backtest' };
  // the reference: the group's (referenceRunsOf), repeated when it holds a finished run that can be used
  const first = groupKey(src);
  const all = allRecords(root);
  const mine = countedOf(all, first, js);
  const refs = referenceRunsOf(all, mine, js);
  const leftOut = mine.reasonOf(src);          // null: the source counts in its group
  let refSrc = null;         // the run whose values the reference repeats replay
  let refElsewhere = false;  // that run walked other draws than the try: its values are run on the try's pin
  let refWhy = null;         // why none is repeated
  let refNamed = null;       // the reference the new records name when none is repeated
  let refTail = '';          // what the runs are read against then
  if (refs && leftOut !== null) {
    refWhy = `this run is left out of its group's figures: ${leftOut}`;
    refNamed = src.reference || null;
    refTail = refNamed ? ', so each run is read against the reference of the run it was started from' : '';
  } else if (refs) {
    const oldest = refs.usable[0] || null;
    // no usable run and none on its way: a finished reference run with fitting values is repeated on these draws
    const elsewhere = !oldest && refs.why !== WAITING ? refs.fitting : null;
    refNamed = oldest ? oldest.id : refs.theirs && refs.theirs.head ? refs.theirs.head.id : refs.named;
    if (oldest) {
      if (b.withReference === false) refWhy = 'as asked';
      else refSrc = oldest;
      refTail = ', so each run is read against the oldest finished reference run';
    } else if (elsewhere && b.withReference !== false) {
      refSrc = elsewhere;
      refElsewhere = true;
    } else if (elsewhere) {
      refWhy = 'as asked';
      refTail = ', and there is no finished reference run on the same draws to read the runs against';
    } else {
      refWhy = refs.why;
      const finished = Boolean(refs.theirs && refs.theirs.base);
      refTail = refs.why === WAITING ? ', and there is no finished reference run to read the runs against'
        : finished ? ', and no finished reference run has values that can be repeated on these draws: start a new backtest to get a reference'
          : ', and there is no finished reference run to read the runs against: start a new backtest to get a reference';
    }
  }
  const by = String(user || 'admin').slice(0, 64);
  // dataSha256 (18 Dec 2026): the fingerprint of the training data up to the pin, which RunBacktest.py writes into every
  // deep-learning result and checks before a repeat trains. The group's: that of its oldest counted run that holds
  // one (the same from whichever run was clicked); a group without one is repeated unchecked.
  // 20 Dec 2026 (dataReferenceOf): when that run is an unchecked repeat of a first run without a fingerprint, the
  // new records say where theirs was taken (replay.dataSha256From), and the words of a mismatch name that repeat.
  const replayOf = (rec, data) => ({ values: rec.result.values, fromDefault: Array.isArray(rec.result.fromDefault) ? rec.result.fromDefault : [],
    ...(Array.isArray(rec.result.kenoSubsets) ? { kenoSubsets: rec.result.kenoSubsets } : {}),
    ...(data && data.sha ? { dataSha256: data.sha, ...(data.from ? { dataSha256From: data.from } : {}) } : {}) });
  const srcData = dataReferenceOf(leftOut === null ? mine.counted : [src]);
  const refData = !refSrc ? null : refElsewhere ? srcData : dataReferenceOf(refs.usable);
  // Decision of 20 Dec 2026: a side without a fingerprint to hand on is repeated once, and only when no unchecked repeat
  // of it waits or runs: that repeat's own fingerprint becomes the reference of the later ones. Repeats queued beside
  // it would all run unchecked, and nothing would compare what they read.
  const blind = [!srcData.sha ? { whose: 'The first run', group: mine } : null,
    refSrc && !refData.sha ? { whose: 'The served values\' first run', group: refs.theirs } : null].filter(Boolean);
  for (const side of blind) {
    const pending = side.group.members.some((r) => r.rerunOf && ['queued', 'running'].includes(side.group.views.get(r.id).status)
      && !shaOf((r.replay && typeof r.replay === 'object' ? r.replay : {}).dataSha256));
    if (pending) return { ok: false, status: 409, message: `${side.whose} has no data fingerprint and its unchecked repeat has not finished yet: ask again once it has, as that repeat's data becomes the reference.` };
  }
  if (blind.length && repeats > 1) {
    return { ok: false, status: 409, message: `${blind[0].whose} has no data fingerprint: it is repeated once first, and that repeat's data becomes the reference. Ask again for more once it has finished.` };
  }
  // what says how the replayed values came about, kept as the source's finished record holds it
  const kept = (rec) => {
    const table = triedTable(rec.tried);
    const tried = !Object.keys(table).length ? null : Array.isArray(rec.tried) ? rec.tried : Object.keys(table).sort().map((key) => ({ key, value: table[key], served: null }));
    const manual = ownManual(rec);
    return { ...(tried ? { tried } : {}), ...(Array.isArray(manual) && manual.length ? { manual } : {}) };
  };
  const plan = [];       // in queue order
  const ids = [];
  const references = [];
  for (let k = 0; k < repeats; k += 1) {
    // a second apart, as several guided tries are: a backtest's id holds the second it was asked
    const at = new Date(now.getTime() + k * 1000);
    const id = `${game}-${slug(row)}-${at.toISOString().replace(/[-:.TZ]/g, '').slice(0, 14)}`;
    // the try is asked a millisecond after its reference, as it is queued behind it: the list (newest first) then
    // gives the try's group before the reference's
    const common = { game, row, days, by, requestedAt: new Date(at.getTime() + 1).toISOString(), status: 'queued', worker: 'gpu' };
    if (refSrc) {
      plan.push({ id: `${id}-ref`, ...common, requestedAt: at.toISOString(), values: VALUES.includes(refSrc.values) ? refSrc.values : 'served', ...kept(refSrc), referenceFor: id,
        rerunOf: groupKey(refSrc), through, replay: replayOf(refSrc, refData) });
      references.push(`${id}-ref`);
    }
    const reference = refSrc ? `${id}-ref` : refNamed;
    plan.push({ id, ...common, values: VALUES.includes(src.values) ? src.values : 'served', ...kept(src), ...(reference ? { reference } : {}),
      ...(typeof src.note === 'string' && src.note ? { note: src.note } : {}), ...(src.guided === true ? { guided: true } : {}),
      rerunOf: first, through, replay: replayOf(src, srcData) });
    ids.push(id);
  }
  if (plan.some((rec) => readRecord(root, rec.id) || fs.existsSync(fileOf(root, rec.id)))) return { ok: false, status: 409, message: 'a backtest of this row was started this very second - try again' };
  const written = [];
  const queued = [];
  for (const rec of plan) {
    let q;
    try {
      writeRecord(root, rec);
      written.push(rec.id);
      q = lane.queue(rec.id, by, days);
    } catch (e) { q = { ok: false, status: 500, message: `could not queue ${rec.id} (${e.code || e.message})` }; }
    if (q.ok) { queued.push(rec.id); continue; }
    // undo: out of the queue, the records gone. One that started meanwhile keeps its record and is asked to stop.
    // The stop's answer is read (18 Dec 2026): the worker's lane refuses a run that has not reported its PID yet,
    // which is every run that started within this very call - the message says "asked to stop" only when it was,
    // else that the run runs on and is to be stopped on the page. The ids that stay are returned (kept) and audited.
    const stays = [];
    const words = [];
    queued.forEach((id) => {
      const c = typeof lane.cancel === 'function' ? lane.cancel(id, by) : { ok: false };
      if (c && c.ok) return;
      const state = typeof lane.backtestState === 'function' ? lane.backtestState() : null;
      if (!(state && state.current && state.current.id === id)) return;
      const stop = typeof lane.stopRun === 'function' ? lane.stopRun(state.current.runId, by) : null;
      stays.push(id);
      words.push(stop && stop.ok ? `${id} had started already and was asked to stop` : `${id} had started already and is still running: stop it on the Backtests page`);
    });
    written.filter((id) => !stays.includes(id)).forEach((id) => { try { fs.unlinkSync(fileOf(root, id)); } catch (e) { /* gone */ } });
    return { ...q, ok: false, message: `Nothing was queued: ${q.message}${words.length ? ` (${words.join('; ')})` : ''}`,
      ...(stays.length ? { kept: stays, detail: `${game} ${row} ${days} gpu rerunOf ${first} not queued (${q.message}); ${words.join('; ')}` } : {}) };
  }
  const seconds = (rec) => (Number.isFinite(rec.seconds) && rec.seconds > 0 ? rec.seconds : null);
  const one = seconds(src);
  const estimateSeconds = one === null ? null : Math.round(repeats * (one + (refSrc ? seconds(refSrc) || one : 0)));
  const runs = (n) => `${n} ${n === 1 ? 'run' : 'runs'}`;
  const withRuns = !refSrc ? '' : `, each behind a run of the served values (${repeats} reference ${repeats === 1 ? 'run' : 'runs'}${
    refElsewhere ? `: no finished reference run can be used on these draws, so the values of ${refSrc.id} are run on them` : ''})`;
  const keptNote = refWhy ? `; the reference is not repeated (${refWhy})${refTail}` : '';
  const time = estimateSeconds === null ? '' : ` About ${hoursText(estimateSeconds)} on the GPU worker, one after the other.`;
  const message = `${runs(repeats)} of ${name} on ${game} queued${withRuns}, on the ${days} draws up to ${through}${keptNote}.${time}`;
  const from = src.id === first ? '' : ` (from ${src.id})`;
  return { ok: true, status: 200, id: ids[0], ids, references, rerunOf: first, through, repeats, estimateSeconds, message,
    detail: `${game} ${row} ${days} gpu rerunOf ${first}${from} repeats ${repeats} ids ${ids.join(' ')}${references.length ? ` references ${references.join(' ')}` : ''}` };
}

// Starts one: validates, writes the record, queues the scheduler's job (or the GPU worker's). {ok, status, message, id}
// A body with rerunOf is Run again (rerun above): repeats of a finished deep-learning backtest.
function start(root, body, user, jobs, now = new Date(), workers = null) {
  const b = body || {};
  if (b.rerunOf !== undefined && b.rerunOf !== null) return rerun(root, b, user, now, workers);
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
// sameFit (28 Dec 2026): a boosting row's score also depends on how many draws share a fit and on how its ticket is
// read, so the gate's scores stand beside it only when both are the same. A record from before then holds neither: a
// backtest fitted every 7 draws whatever its window, the gate every fifth of its window (7 at least).
const gateBlock = (days) => Math.max(7, Math.ceil((Number(days) || 0) / 5));
function withGateAim(root, view) {
  const r = view && view.result;
  const g = r && r.gate;
  if (!g) return view;
  const now = g.aim === undefined ? ((readJsonFile(path.join(root, `bestParams_${view.game}.json`)) || {}).tuningGate || {})[view.row] : null;
  const aim = g.aim === undefined ? (now && now.date === g.date ? (now.aim || null) : null) : g.aim;
  const sameFit = !BOOSTING.includes(view.row)
    || ((r.refitEvery || 7) === (g.refitEvery || gateBlock(g.windowDays)) && (r.ticket || null) === (g.ticket || null));
  return { ...view, result: { ...r, gate: { ...g, aim, sameFit } } };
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
    // a Run again that was taken back while one of its runs had started: that run stays, so it is audited (18 Dec 2026)
    else if (Array.isArray(r.kept) && r.kept.length) audit.record('backtest.started', req, req.user.name, r.detail);
    // Run again answers with every new run as well, and the time the batch takes
    const again = r.ok && r.ids ? { ids: r.ids, references: r.references, rerunOf: r.rerunOf, through: r.through, repeats: r.repeats, estimateSeconds: r.estimateSeconds } : {};
    reply(res, r, r.ok ? { id: r.id, ...again } : {});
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

module.exports = { DIR, KEPT, REPEATS_MAX, ROWS, GPU_ROWS, LIMITS, DAYS_DEFAULT, DAYS_MAX, GPU_DAYS_DEFAULT, GPU_DAYS_MAX, canBacktest, onGpu, limitsFor, readRecord, writeRecord, allRecords, list, start, cancel, remove, serve, triedTable, withGateAim, triedOf, viewOf, findReference, referenceOf, hitsUnitOf,
  // Run again (18 Dec 2026): the group of a run and its repeats
  groupKey, membersOf, throughOf, spread, t95, pooled, countedOf, groupOf, install };
