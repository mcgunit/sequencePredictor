'use strict';
// A language model as the guide for the tries of a deep-learning row (13 Dec 2026). An Optuna search needs many
// trials before it steers and each trial is hours of retrains; a language model starts from what is known about small
// networks on little data and reads every figure of the runs so far. Step 1 is by hand, with no model called from
// this server: the page builds a prompt (the row's settings as served, the tuner's ranges, every finished backtest of
// the row on the game), the administrator pastes it into a language model of their choice and pastes the answer
// back; the answer's proposals are checked as a try is (backtests.triedOf) and the ticked ones are queued as tries,
// each read against the served values on the same draws (backtests.js: the reference of a try).
//
// The answer is data, never instructions: only {proposals: [{reason, values: {setting: value}}]} is read from it.
//
// Step 2 (14 Dec 2026): a local model can be asked instead of carrying the prompt by hand - one of the models the
// llama.cpp router on the DL360 serves (llmManager.js). The same prompt, the same check of the answer. One question
// at a time, in the background: the DL360 is switched on first (5 to 10 minutes), the model is loaded and thinks
// (slow on that machine: a quarter of an hour is normal), so the page asks, shows the wait and can be left. Nothing
// is queued by an answer: the administrator ticks the proposals as with a pasted one. Not while the Council rows
// run or wait: they use the same router.
const fs = require('fs');
const path = require('path');
const config = require('./config');
const backtests = require('./backtests');
const hyperopts = require('./hyperopts');
const params = require('./params');

const COUNT = { default: 4, min: 1, max: 8 };     // proposals asked for; an answer's further ones are not read
const ANSWER_MAX = 12000;                         // characters of a pasted answer (the JSON body limit is 16 KB)
const REASON_MAX = 300;
const RUNS_MAX = 30;                              // the newest finished runs the prompt lists
const DAYS_FALLBACK = 30;
const TEMPERATURE = 'sampleTemperatures/';
const own = (o, k) => Object.prototype.hasOwnProperty.call(o, k);
const sameJson = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const sig = (v, n = 3) => (typeof v === 'number' && Number.isFinite(v) ? Number(v.toPrecision(n)) : null);
const MODEL_OF = Object.fromEntries(Object.entries(hyperopts.MODELS).map(([key, row]) => [row, key]));

// what is drawn, in a line (the public rules of each game)
const GAME_TEXT = {
  lotto: '6 numbers out of 1-45 without replacement, two draws a week',
  euromillions: '5 numbers out of 1-50 and 2 stars out of 1-12, two draws a week',
  eurodreams: '6 numbers out of 1-40 and 1 dream number out of 1-5, two draws a week',
  vikinglotto: '6 numbers out of 1-48 and 1 viking number out of 1-5, one draw a week',
  jokerplus: '6 digits 0-9, each position drawn on its own, and a zodiac sign out of 12; one draw a day',
  pick3: '3 digits 0-9, each position drawn on its own (1000 outcomes); one draw a day',
  keno: '20 numbers out of 1-70 without replacement, one draw a day',
};

function checkRow(game, row) {
  if (!backtests.onGpu(row)) return `${row || 'that row'} is not a deep-learning row: proposals are for the rows backtested on the GPU worker`;
  if (!backtests.canBacktest(game, row)) return `${game || 'that game'} does not run ${row}`;
  return null;
}

// The row's settings a try can set, with the served value and the tuner's own range: [{key, type, served, range}]
// range: {choices} or {low, high, step, log} from hyperoptSpaces.json, null when the tuner does not search the setting
function settingsOf(root, game, row) {
  const file = params.readParams(root, game).params;
  if (!file) return { error: `bestParams_${game}.json does not exist: there is nothing to try yet` };
  const now = params.served(file, params.gameOverrides(root, game).overrides);
  const space = Object.fromEntries(hyperopts.spaceOf('deeplearning', MODEL_OF[row], game).map((k) => [k.key, k]));
  const out = [];
  Object.keys(file).sort().forEach((key) => {
    if (key.startsWith(TEMPERATURE)) return;
    const f = params.familyOf(key);
    if (f && (f.switches || []).includes(key)) return;      // switching the row off is not a value to try
    const t = params.targetOf(game, file, key);
    if (t.error || !t.rows.includes(row)) return;
    const k = space[key];
    const range = !k ? null : k.kind === 'choice' ? { choices: k.choices } : { low: k.low, high: k.high, ...(k.step !== undefined ? { step: k.step } : {}), ...(k.log ? { log: true } : {}) };
    out.push({ key, type: t.type, served: own(now, key) ? now[key] : null, range });
  });
  return { settings: out, served: now };
}
const rangeText = (r) => (!r ? 'not searched by the tuner' : r.choices ? `tuner searches ${r.choices.map((c) => JSON.stringify(c)).join(', ')}`
  : `tuner searches ${r.low} to ${r.high}${r.step !== undefined ? `, step ${r.step}` : ''}${r.log ? ', log scale' : ''}`);
const outside = (r, v) => (!r ? null : r.choices ? (r.choices.some((c) => sameJson(c, v)) ? null : `outside the tuner's list (${r.choices.map((c) => JSON.stringify(c)).join(', ')})`)
  : typeof v === 'number' && (v < r.low || v > r.high) ? `outside the tuner's range (${r.low} to ${r.high})` : null);

// The finished deep-learning backtests of the row on the game, oldest first: what each ran with, said as its
// differences from what is served now, so every run is in one frame whatever was served on its day.
// A run and its repeats (Run again, backtests.js, 18 Dec 2026) are ONE line: `runs` says how many, the figures are
// the means over the runs with the standard error between them, the differences with the served values are pooled
// over both sides' runs. So repeats do not fill the RUNS_MAX lines, and the reader sees the retrain chance.
// A figure that not every run holds (an older run without it) is the mean over the runs that do: the line names
// those figures with their count in figuresOnFewerRuns, so that a mean of 2 is not read as a mean of 3.
function runsOf(root, game, row, servedNow) {
  const euro = backtests.hitsUnitOf(game) === 'eur';
  const all = backtests.allRecords(root);
  const fits = (r) => r.game === game && r.row === row && r.status === 'done' && r.result && r.result.values && typeof r.result.values === 'object'
    && (r.result.tuning || {}).kind === 'skill_vs_counts';
  // a code default the file still does not hold is the same value now
  const differsOf = (r) => {
    const byDefault = Array.isArray(r.result.fromDefault) ? r.result.fromDefault : [];
    return Object.fromEntries(Object.keys(r.result.values).sort()
      .filter((k) => !(byDefault.includes(k) && !own(servedNow, k)) && !sameJson(r.result.values[k], servedNow[k])).map((k) => [k, r.result.values[k]]));
  };
  const dateOf = (r) => String(r.finishedAt || r.requestedAt || '').slice(0, 10);
  const one = (r) => {
    const t = r.result.tuning || {};
    const view = r.reference ? backtests.referenceOf(root, r, null, false) : null;
    return {
      id: r.id,
      date: dateOf(r),
      draws: (r.result.days || []).length || r.days,
      differsFromServedNow: differsOf(r),
      score: sig(r.result.score, 4), scoreSe: sig(t.score_se, 2),
      distinctTickets: typeof t.distinct_tickets === 'number' ? t.distinct_tickets : null, tickets: typeof t.tickets === 'number' ? t.tickets : null,
      topTicketShare: sig(t.draws_same_ticket, 2), inputBlind: t.input_blind === true,
      // nothing is checked when no draw is held back (validation share 0): not "learned on none"
      learnsOnDraws: t.validation_share === 0 ? null : typeof t.learns_days === 'number' ? t.learns_days : null,
      ...(view && view.comparable && view.diff ? { againstServedSameDraws: { difference: sig(view.diff.mean, 3), se: sig(view.diff.se, 2) } } : {}),
      // the tickets (17 Dec 2026): all there is to read of a run without a loss score
      ...(typeof t.validation_share === 'number' ? { validationShare: t.validation_share } : {}),
      ...(Number.isFinite(t.hits) && t.hits_draws > 0 ? { [euro ? 'ticketsProfitEur' : 'ticketsHits']: t.hits, ticketDraws: t.hits_draws, ...(t.hits_pairing !== 'same draw' ? { ticketsOneDrawLate: true } : {}) } : {}),
      ...(Number.isFinite(t.matched) && t.numbers > 0 ? { numbersMatched: t.matched, numbersPlayed: t.numbers, ...(Number.isFinite(t.matched_chance) ? { matchedByChance: t.matched_chance } : {}) } : {}),
      ...(view && view.book ? { ticketsAgainstServedSameDraws: view.book.diff ? { differenceADraw: sig(view.book.diff.mean, 3), se: sig(view.book.diff.se, 2), draws: view.book.diff.n }
        : { differenceInTotal: sig(view.book.mine - view.book.theirs, 4), draws: view.book.draws } } : {}),
    };
  };
  // the counted runs of a group (backtests.countedOf: done, the same draws, the same values, and not 'other data' - a
  // run whose own fingerprint is not the group's, 20 Dec 2026) as one line
  const many = (key, recs) => {
    const g = backtests.groupOf(root, key, null, { all });
    const base = recs[0];
    const tunings = recs.map((r) => r.result.tuning || {});
    const fewer = {};        // field: the runs its figure rests on, where that is fewer than recs.length
    const noted = (field, n) => { if (n > 0 && n < recs.length) fewer[field] = n; };
    const meanOf = (field, name, among = tunings) => {
      const v = among.map((t) => t[name]).filter((x) => Number.isFinite(x));
      if (field) noted(field, v.length);
      return v.length ? v.reduce((x, y) => x + y, 0) / v.length : null;
    };
    const share = (base.result.tuning || {}).validation_share;
    const cmp = (g.comparison && g.comparison.figures) || {};
    // reading: the words the Backtests page shows for the difference (backtests.pooled: verdict, else the note)
    const against = (c) => ({ se: sig(c.se, 2), bar: sig(c.bar, 3), runs: c.nTry, servedRuns: c.nRef, reading: c.verdict || c.note });
    const ticketsField = g.unit === 'eur' ? 'ticketsProfitEur' : 'ticketsHits';
    if (g.figures.score) noted('score', g.figures.score.n);
    if (g.figures.tickets) noted(ticketsField, g.figures.tickets.n);
    if (g.figures.matched) noted('numbersMatched', g.figures.matched.n);
    // the numbers played and what chance gives them, over the runs whose numbers matched are in the figure
    const matchedOf = tunings.filter((t) => Number.isFinite(t.matched) && t.numbers > 0);
    const chance = matchedOf.every((t) => Number.isFinite(t.matched_chance)) ? meanOf(null, 'matched_chance', matchedOf) : null;
    const line = {
      id: base.id,
      date: dateOf(recs[recs.length - 1]),
      draws: g.draws,
      differsFromServedNow: differsOf(base),
      runs: recs.length,
      // 20 Dec 2026: the runs, or the served settings' runs set against them, are not known to have read one history
      ...(g.noFingerprint || (g.comparison && g.comparison.noFingerprint) ? { dataNotChecked: true } : {}),
      score: g.figures.score ? sig(g.figures.score.mean, 4) : null, scoreSeBetweenRuns: g.figures.score ? sig(g.figures.score.se, 2) : null,
      distinctTickets: sig(meanOf('distinctTickets', 'distinct_tickets'), 3), tickets: sig(meanOf('tickets', 'tickets'), 3),
      topTicketShare: sig(meanOf('topTicketShare', 'draws_same_ticket'), 2), inputBlindRuns: tunings.filter((t) => t.input_blind === true).length,
      learnsOnDraws: share === 0 ? null : sig(meanOf('learnsOnDraws', 'learns_days'), 3),
      ...(cmp.score ? { againstServedSameDraws: { difference: sig(cmp.score.difference, 3), ...against(cmp.score) } } : {}),
      ...(typeof share === 'number' ? { validationShare: share } : {}),
      ...(g.figures.tickets ? { [ticketsField]: sig(g.figures.tickets.mean, 4), ticketsSeBetweenRuns: sig(g.figures.tickets.se, 2), ticketDraws: g.draws } : {}),
      ...(g.figures.matched ? { numbersMatched: sig(g.figures.matched.mean, 4), numbersMatchedSeBetweenRuns: sig(g.figures.matched.se, 2), numbersPlayed: sig(meanOf(null, 'numbers', matchedOf), 4),
        ...(chance !== null ? { matchedByChance: sig(chance, 3) } : {}) } : {}),
      ...(cmp.tickets ? { ticketsAgainstServedSameDraws: { differenceOfMeans: sig(cmp.tickets.difference, 4), ...against(cmp.tickets) } } : {}),
    };
    return Object.keys(fewer).length ? { ...line, figuresOnFewerRuns: fewer } : line;
  };
  const groups = new Map();
  const entries = [];      // newest first: a record on its own, or a group at its newest counted run
  all.filter(fits).forEach((r) => {
    const key = backtests.groupKey(r);
    if (!groups.has(key)) groups.set(key, { recs: backtests.countedOf(all, key, null).counted.filter(fits), listed: false });
    const g = groups.get(key);
    if (g.recs.length < 2 || !g.recs.includes(r)) entries.push(() => one(r));
    else if (!g.listed) { g.listed = true; entries.push(() => many(key, g.recs)); }
  });
  return entries.slice(0, RUNS_MAX).reverse().map((line) => line());
}

function countOf(raw) {
  const n = raw === undefined || raw === null || raw === '' ? COUNT.default : Number(raw);
  return Number.isInteger(n) && n >= COUNT.min && n <= COUNT.max ? n : null;
}

// The prompt: {ok, game, row, count, days, runs, settings, prompt} or {ok: false, status, message}
function build(root, game, row, rawCount) {
  const bad = checkRow(game, row);
  if (bad) return { ok: false, status: 400, message: bad };
  const count = countOf(rawCount);
  if (count === null) return { ok: false, status: 400, message: `count is a whole number from ${COUNT.min} to ${COUNT.max}` };
  const s = settingsOf(root, game, row);
  if (s.error) return { ok: false, status: 409, message: s.error };
  if (!s.settings.length) return { ok: false, status: 409, message: `bestParams_${game}.json holds no setting of ${row} that can be tried` };
  const runs = runsOf(root, game, row, s.served);
  const days = runs.length ? runs[runs.length - 1].draws : DAYS_FALLBACK;
  const tolerance = hyperopts.TOLERANCE.default;
  const euro = backtests.hitsUnitOf(game) === 'eur';
  const lines = [
    `You are helping to choose hyperparameters for one neural network. Propose the next ${count === 1 ? 'setting' : `${count} sets of settings`} to test.`,
    '',
    '## The task',
    `- Model: ${row.replace(/ Model$/, '')}, a Keras network trained on the history of the game "${game}" (${GAME_TEXT[game] || 'a lottery game'}).`,
    '- Each test is a walk-forward backtest: for each of the newest draws the network is retrained on the history before it. Training stops after 240 seconds on one GPU, so a larger network gets fewer epochs. Within one backtest each retrain starts from the weights of the draw before it.',
    '- A test costs about 4 minutes a draw, so only a few can be run. Choose the tests that teach the most.',
    '',
    '## How a test is scored',
    '- score: minus the mean excess validation loss over a baseline that predicts from the counts alone. 0 = as good as the counts, above 0 = better. scoreSe is its standard error over the draws and understates the noise (the retrains share almost all their history). null when validationShare is 0: the network then trains on every draw, no draw is held back and there is no validation loss.',
    '- distinctTickets of tickets: how many different predictions the retrains gave. topTicketShare: the share of draws that got the most common one.',
    '- inputBlind: true when the network gives the same prediction whatever input it is shown. This is the main defect to remove.',
    '- learnsOnDraws: the number of draws on which a learning check found the network using its input at all.',
    '- againstServedSameDraws: the score minus the score of the served settings on exactly the same draws. Above 0 = better than what is served. A difference below about twice its se is not a shown difference (which is not proof that there is none).',
    `- ${euro ? 'ticketsProfitEur: the profit in euro' : 'ticketsHits: the numbers matched'} of the retrains' tickets against the real draws, over ticketDraws draws. ticketsOneDrawLate: an older test, which set each ticket against the draw after its own; its figure is not on the footing of the others. numbersMatched of numbersPlayed: the numbers the network's own row matched, whatever their place, a repeated number counted once${game === 'keno' ? ' (keno: the 20-number row; the profit is that of its subsets of 5 to 10 numbers)' : ''}; matchedByChance is what fair draws give the same tickets.${euro ? ' One prize can decide the profit of a short test.' : ''}`,
    '- ticketsAgainstServedSameDraws: the same figure minus that of the served settings on exactly the same draws: differenceADraw with its se, or differenceInTotal for an older test that kept no figure per draw. Above 0 = higher than what is served. A differenceADraw below about twice its se is not a shown difference; a differenceInTotal has no se and shows nothing on its own. The only comparison of a test without a score.',
    // a run and its repeats are one line (18 Dec 2026): said only when the list holds one
    ...(runs.some((r) => r.runs) ? ['- runs: a line with runs is one test run that many times on the same draws, each run retrained from another random start. Its figures are the means over the runs; a field ending in SeBetweenRuns is the standard error between the runs (the chance in a retrain), and inputBlindRuns is how many of the runs were input-blind. figuresOnFewerRuns, when given, names the figures of that line that rest on fewer runs than runs (an older run does not hold them), each with the number of runs behind its mean and its SeBetweenRuns. On such a line againstServedSameDraws and ticketsAgainstServedSameDraws are the mean of these runs minus the mean of servedRuns runs of the served settings on the same draws (difference, differenceOfMeans), with the se of that difference and the bar it has to exceed. reading says where the difference stands: "above its bar"; "below its bar: not shown", which is not proof that the two are equal; "too few runs to tell" with fewer than 3 runs on a side, whatever the bar; or, when bar is null, why there is no bar (one run on a side, or no spread between the runs) - the difference then shows nothing on its own.'] : []),
    ...(runs.some((r) => r.dataNotChecked) ? ['- dataNotChecked: the runs of that line, or the runs of the served settings it is set against, are not known to have read the same history (a first run from before the training data was fingerprinted), so its spread and differences are not retrain chance alone.'] : []),
    '',
    '## What is known',
    '- The draws test as fair random draws. No setting of any model has shown predictive skill, and none is expected.',
    `- The aim is therefore variety, not skill: predictions that follow the input (not input-blind, more distinct tickets) while the score, where there is one, stays above -${tolerance}.`,
    '- The history is small for a neural network: thousands of draws, not millions.',
    '',
    '## The settings that are served now',
    ...s.settings.map((x) => `- ${x.key} (${x.type}) = ${JSON.stringify(x.served)} · ${rangeText(x.range)}`),
    'The tuner\'s range is a guide, not a limit: another value is accepted when it is the same kind and not below 0.',
    '',
    `## The tests so far (${runs.length}, oldest first)`,
    runs.length ? 'One JSON object a line. differsFromServedNow lists the settings that test ran with that differ from the served settings above; {} is a test of the served settings themselves.' : 'None yet.',
    ...runs.map(({ id, ...r }) => JSON.stringify(r)),
    '',
    '## Your answer',
    `- At most ${count} ${count === 1 ? 'proposal' : 'proposals'}, the one you would run first on top.`,
    '- Each proposal changes 1 to 3 settings from the served ones, so that its result can be read. Give the new values themselves, not differences.',
    '- Use only the settings listed above, with their exact names.',
    '- Do not repeat a test from the list, unless you say in the reason that it is a repeat to confirm a result.',
    '- One sentence of reason for each: what the test should show.',
    'Answer with JSON only, in exactly this shape:',
    '{"proposals": [{"reason": "one sentence", "values": {"setting_name": 0}}]}',
  ];
  return { ok: true, status: 200, game, row, count, days, runs: runs.length, settings: s.settings.length, prompt: lines.join('\n') };
}

// The JSON in a pasted answer: the whole text, a fenced block, or what stands between the first and the last brace
function extract(text) {
  const s = String(text || '').trim();
  const tries = [s];
  const fence = /```(?:json)?\s*([\s\S]*?)```/gi;
  let m = fence.exec(s);
  while (m) { tries.push(m[1].trim()); m = fence.exec(s); }
  [['{', '}'], ['[', ']']].forEach(([a, b]) => { if (s.indexOf(a) >= 0 && s.lastIndexOf(b) > s.indexOf(a)) tries.push(s.slice(s.indexOf(a), s.lastIndexOf(b) + 1)); });
  for (const t of tries) {
    try {
      const v = JSON.parse(t);
      if (v && typeof v === 'object') return v;
    } catch (e) { /* the next form */ }
  }
  return null;
}
function proposalsOf(answer) {
  if (typeof answer !== 'string' || !answer.trim()) return { error: 'paste the answer first' };
  if (answer.length > ANSWER_MAX) return { error: `the answer is longer than ${ANSWER_MAX} characters` };
  const v = extract(answer);
  if (!v) return { error: 'no JSON found in the answer: it should hold {"proposals": [{"reason": "...", "values": {...}}]}' };
  const list = Array.isArray(v) ? v : Array.isArray(v.proposals) ? v.proposals : v.values && typeof v.values === 'object' ? [v] : null;
  if (!list || !list.length) return { error: 'the answer holds no proposals: it should hold {"proposals": [{"reason": "...", "values": {...}}]}' };
  return { list: list.slice(0, COUNT.max), dropped: Math.max(0, list.length - COUNT.max) };
}

// One proposal, checked: {reason, values (as given), tried (what a try would send, null when it cannot be queued),
// problem (why not), notes (worth knowing, not a refusal)}
function checkOne(root, game, row, raw, ctx) {
  const p = raw && typeof raw === 'object' && !Array.isArray(raw) ? raw : {};
  const reason = typeof p.reason === 'string' ? p.reason.replace(/\s+/g, ' ').trim().slice(0, REASON_MAX) : '';
  const given = p.values && typeof p.values === 'object' && !Array.isArray(p.values) ? p.values : null;
  if (!given || !Object.keys(given).length) return { reason, values: {}, tried: null, problem: 'it names no values', notes: [] };
  const notes = [];
  const changed = {};
  Object.keys(given).sort().forEach((key) => {
    if (own(ctx.served, key) && sameJson(ctx.served[key], given[key])) notes.push(`${key} is already served: left out`);
    else changed[key] = given[key];
  });
  if (!Object.keys(changed).length) return { reason, values: given, tried: null, problem: 'every value is the one already served: it changes nothing', notes };
  const tr = backtests.triedOf(root, game, row, changed);
  if (tr.error) return { reason, values: given, tried: null, problem: tr.error, notes };
  Object.keys(tr.tried).forEach((key) => {
    const o = outside((ctx.ranges[key] || {}).range, tr.tried[key]);
    if (o) notes.push(`${key} ${JSON.stringify(tr.tried[key])}: ${o}`);
  });
  const twin = ctx.runs.find((r) => sameJson(Object.fromEntries(Object.keys(r.differsFromServedNow).sort().map((k) => [k, r.differsFromServedNow[k]])), tr.tried));
  if (twin) notes.push(`the same values as the backtest of ${twin.date} (${twin.score === null ? 'no score' : `score ${twin.score}`}${twin.runs ? `, ${twin.runs} runs` : ''}): a repeat`);
  return { reason, values: given, tried: tr.tried, problem: null, notes };
}
function contextOf(root, game, row) {
  const s = settingsOf(root, game, row);
  if (s.error) return s;
  return { served: s.served, ranges: Object.fromEntries(s.settings.map((x) => [x.key, x])), runs: runsOf(root, game, row, s.served) };
}

// Check a pasted answer, queueing nothing: {ok, sets, message}
function check(root, body) {
  const b = body || {};
  const game = String(b.game || '');
  const row = String(b.row || '');
  const bad = checkRow(game, row);
  if (bad) return { ok: false, status: 400, message: bad };
  const got = proposalsOf(b.answer);
  if (got.error) return { ok: false, status: 400, message: got.error };
  const ctx = contextOf(root, game, row);
  if (ctx.error) return { ok: false, status: 409, message: ctx.error };
  const sets = got.list.map((raw) => checkOne(root, game, row, raw, ctx));
  // the same values twice in one answer: the later one is not queued
  sets.forEach((s, i) => {
    if (s.tried && sets.slice(0, i).some((e) => e.tried && sameJson(e.tried, s.tried))) { s.problem = 'the same values as an earlier proposal in this answer'; s.tried = null; }
  });
  const good = sets.filter((s) => s.tried).length;
  return { ok: true, status: 200, sets,
    message: `${sets.length} ${sets.length === 1 ? 'proposal' : 'proposals'} read, ${good} can be queued${got.dropped ? ` (${got.dropped} more in the answer not read: at most ${COUNT.max})` : ''}` };
}

// Queue the picked proposals as tries, all checked before the first is queued: {ok, ids, message, detail}
function start(root, body, user, jobs, now = new Date(), workers = null) {
  const b = body || {};
  const game = String(b.game || '');
  const row = String(b.row || '');
  const bad = checkRow(game, row);
  if (bad) return { ok: false, status: 400, message: bad };
  if (!Array.isArray(b.sets) || !b.sets.length) return { ok: false, status: 400, message: 'tick at least one proposal' };
  if (b.sets.length > COUNT.max) return { ok: false, status: 400, message: `at most ${COUNT.max} proposals can be queued at once` };
  const ctx = contextOf(root, game, row);
  if (ctx.error) return { ok: false, status: 409, message: ctx.error };
  const sets = b.sets.map((raw) => checkOne(root, game, row, raw, ctx));
  const wrong = sets.findIndex((s, i) => !s.tried || sets.slice(0, i).some((e) => e.tried && sameJson(e.tried, s.tried)));
  if (wrong >= 0) return { ok: false, status: 400, message: `proposal ${wrong + 1}: ${sets[wrong].problem || 'the same values as an earlier one'}` };
  const ids = [];
  for (let i = 0; i < sets.length; i += 1) {
    // a second apart: a backtest's id holds the second it was asked
    const r = backtests.start(root, { game, row, days: b.days, values: 'served', tried: sets[i].tried, note: sets[i].reason, guided: true }, user, jobs, new Date(now.getTime() + i * 1000), workers);
    if (!r.ok) return ids.length ? { ok: false, status: r.status, ids, message: `${ids.length} of ${sets.length} queued, then: ${r.message}` } : r;
    ids.push(r.id);
  }
  const rec = backtests.readRecord(root, ids[0]);
  return { ok: true, status: 200, ids,
    message: `${ids.length} ${ids.length === 1 ? 'try' : 'tries'} of ${row.replace(/ Model$/, '')} on ${game} queued, ${rec.days} draws each, read against the served values on the same draws.`,
    detail: `${game} ${row} ${rec.days} guided ${sets.map((s) => Object.entries(s.tried).map(([k, v]) => `${k}=${JSON.stringify(v)}`).join(',')).join(' | ')}` };
}

// --- asking a local model (14 Dec 2026) ---------------------------------------------------------------------------------
const ASK_LIMIT_MS = 60 * 60 * 1000;   // the model's answer; the wake has its own 20 minutes (workers.js)
const KEEP_MS = 4 * 60 * 1000;         // how often the DL360 is told that work goes on (its idle-off cannot see a long answer)
let ASK_DIR = config.CONFIG_DIR;       // test/backtestGuide.test.js points it at a temporary folder
let asking = null;                     // the ask in memory: the one that runs, or the last one
let askAbort = null;
const askFile = () => path.join(ASK_DIR, 'guide-ask.json');
function saveAsk() {
  try {
    fs.mkdirSync(ASK_DIR, { recursive: true });
    fs.writeFileSync(`${askFile()}.tmp`, JSON.stringify(asking, null, 1));
    fs.renameSync(`${askFile()}.tmp`, askFile());
  } catch (e) { /* the ask goes on in memory */ }
}
const RUNNING = ['waking', 'asking'];
// The last ask, or null. One that was running when the server stopped has no answer coming.
function lastAsk() {
  if (!asking) {
    try { asking = JSON.parse(fs.readFileSync(askFile(), 'utf-8')); } catch (e) { asking = null; }
    if (asking && RUNNING.includes(asking.status)) {
      asking = { ...asking, status: 'failed', error: 'the server was restarted while the model was asked: ask again', finishedAt: Date.now() };
      saveAsk();
    }
  }
  return asking;
}
// What the page shows of it: {id, game, row, count, model, by, status, startedAt, finishedAt, thinking, answerChars,
// error, sets, message}. sets: the answer's proposals as check() reads them now.
function askView(root) {
  const a = lastAsk();
  if (!a) return null;
  const v = { id: a.id, game: a.game, row: a.row, count: a.count, model: a.model, by: a.by, status: a.status, startedAt: a.startedAt, askedAt: a.askedAt || null,
    finishedAt: a.finishedAt || null, thinking: a.thinking || 0, answerChars: a.answerChars || 0, error: a.error || null, sets: null, message: null };
  if (a.status === 'done') {
    const c = check(root, { game: a.game, row: a.row, answer: a.answer });
    if (c.ok) { v.sets = c.sets; v.message = c.message; } else v.error = `the model's answer could not be read: ${c.message}`;
  }
  return v;
}
// Ask a local model: {ok, message, detail}. body {game, row, count, model}. deps: llm (llmManager), workers,
// councilBusy () => true while the Council rows run or wait, now.
function askStart(root, body, user, deps = {}) {
  const b = body || {};
  const llm = deps.llm || require('./llmManager');
  const workers = deps.workers || require('./workers');
  const now = deps.now || Date.now;
  const built = build(root, String(b.game || ''), String(b.row || ''), b.count);
  if (!built.ok) return built;
  const model = String(b.model || '');
  if (!llm.knownModels().includes(model)) return { ok: false, status: 400, message: 'choose one of the local models (LLM manager lists them)' };
  const last = lastAsk();
  if (last && RUNNING.includes(last.status)) return { ok: false, status: 409, message: `${last.model} is being asked already (for ${last.row.replace(/ Model$/, '')} on ${last.game}, by ${last.by}): one question at a time` };
  if (deps.councilBusy && deps.councilBusy()) return { ok: false, status: 409, message: 'the Council rows run or wait: they use the same models - ask when they are done' };
  const mine = { id: `${built.game}-${new Date(now()).toISOString().replace(/[-:]/g, '').slice(0, 15)}`, game: built.game, row: built.row, count: built.count, model, by: user,
    status: 'waking', startedAt: now(), thinking: 0, answerChars: 0 };
  asking = mine;
  saveAsk();
  const abort = new AbortController();
  askAbort = abort;
  const finish = (fields) => {
    if (asking !== mine || !RUNNING.includes(mine.status)) return;   // stopped by hand meanwhile: that stands
    Object.assign(mine, fields, { finishedAt: now() });
    saveAsk();
    if (askAbort === abort) askAbort = null;
  };
  (async () => {
    const up = await workers.wake(`a question to ${model}`);
    if (abort.signal.aborted || mine.status !== 'waking') return null;
    if (!up.ok) return finish({ status: 'failed', error: `the DL360 did not come up: ${up.message}` });
    Object.assign(mine, { status: 'asking', askedAt: now() });
    saveAsk();
    const keep = setInterval(() => { Promise.resolve(workers.keepBusy()).catch(() => null); }, deps.keepMs || KEEP_MS);
    const limit = setTimeout(() => abort.abort(), deps.limitMs || ASK_LIMIT_MS);
    if (keep.unref) keep.unref();
    let r;
    try {
      r = await llm.ask(model, built.prompt, { signal: abort.signal, onProgress: (p) => { mine.thinking = p.thinking; mine.answerChars = p.answer; } });
    } catch (e) { r = { ok: false, error: e.message }; }
    clearInterval(keep);
    clearTimeout(limit);
    if (!r.ok) return finish(r.error === 'stopped' ? { status: 'stopped', error: 'no answer within an hour: stopped' } : { status: 'failed', error: r.error });
    // only the JSON is kept when there is one: what the check reads
    const v = extract(r.content);
    return finish({ status: 'done', answer: (v ? JSON.stringify(v) : r.content.trim()).slice(0, ANSWER_MAX), thinking: r.thinking || mine.thinking, answerChars: r.content.length });
  })().catch((e) => finish({ status: 'failed', error: e.message }));
  return { ok: true, status: 200, message: `Asking ${model} for ${built.count === 1 ? 'a proposal' : `${built.count} proposals`}: the DL360 is switched on first, then the model thinks. A quarter of an hour or more.`,
    detail: `${built.game} ${built.row} ${model}` };
}
function askStop(user) {
  const a = lastAsk();
  if (!a || !RUNNING.includes(a.status) || !askAbort) return { ok: false, status: 409, message: 'no model is being asked' };
  Object.assign(a, { status: 'stopped', error: `stopped by ${user}`, finishedAt: Date.now() });
  saveAsk();
  askAbort.abort();
  askAbort = null;
  return { ok: true, status: 200, message: 'Stopped: the model is not waited for any longer.' };
}

module.exports = { COUNT, ANSWER_MAX, build, check, start, extract, settingsOf, runsOf, askStart, askStop, askView,
  _internals: { useAskDir: (d) => { ASK_DIR = d; asking = null; askAbort = null; } } };
