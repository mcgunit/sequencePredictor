'use strict';
// Proposals from a language model for a deep-learning row (backtestGuide.js): the prompt holds the served settings,
// the tuner's ranges and the finished backtests; a pasted answer is read as data and checked as a try is; the picked
// proposals are queued as tries with one shared reference - on a temp root with a stand-in GPU worker.
//   node test/backtestGuide.test.js
const assert = require('assert');
const fs = require('fs');
const os = require('os');
const path = require('path');
const bt = require('../backtests');
const guide = require('../backtestGuide');

let checks = 0;
const ok = (cond, msg) => { assert.ok(cond, msg); checks += 1; };
const refused = (r, re, msg) => ok(!r.ok && re.test(r.message), `${msg}: ${r.message}`);

const root = fs.mkdtempSync(path.join(os.tmpdir(), 'backtest-guide-'));
const ROW = 'UnifiedLstmTcn Model';
fs.writeFileSync(path.join(root, 'bestParams_pick3.json'), JSON.stringify({
  unifiedLstmTcn_lstmUnits: 64, unifiedLstmTcn_tcnUnits: 64, unifiedLstmTcn_dropout: 0.5, unifiedLstmTcn_windowSize: 10, useUnifiedLstmTcn: true, markovAlpha: 0.5,
}));
fs.mkdirSync(path.join(root, 'config'), { recursive: true });
fs.writeFileSync(path.join(root, 'config', 'paramOverrides.json'), JSON.stringify({ version: 1, games: { pick3: { overrides: { unifiedLstmTcn_dropout: { value: 0.25 } } } } }));
const gpu = { queued: [], days: {} };
gpu.config = () => ({ host: 'root@10.0.0.9' });
gpu.queue = (id, by, days) => { gpu.queued.push(id); gpu.days[id] = days; return { ok: true, status: 200, message: `Backtest queued for the GPU worker (number ${gpu.queued.length})` }; };
gpu.backtestState = () => ({ current: null, queued: [...gpu.queued], configured: true, host: '10.0.0.9' });
const W = { lane: (k) => (k === 'gpu' ? gpu : { config: () => null, backtestState: () => null }) };
const now = new Date('2026-12-13T10:00:00Z');

// --- the prompt ---------------------------------------------------------------------------------------------------
refused(guide.build(root, 'pick3', 'Markov Model'), /not a deep-learning row/, 'a statistical row');
refused(guide.build(root, 'crypto', ROW), /does not run/, 'a market game');
refused(guide.build(root, 'pick3', ROW, 9), /1 to 8/, 'too many proposals');
refused(guide.build(root, 'lotto', ROW), /nothing to try yet/, 'a game without a settings file');
let g = guide.build(root, 'pick3', ROW);
ok(g.ok && g.count === 4 && g.runs === 0 && g.days === 30 && g.settings === 4, `the prompt: 4 settings, no run yet, 30 draws (${g.settings}, ${g.runs}, ${g.days})`);
ok(/unifiedLstmTcn_dropout \(float\) = 0\.25/.test(g.prompt) && /unifiedLstmTcn_lstmUnits \(int\) = 64 · tuner searches /.test(g.prompt), 'the served values (a manual one wins) with the tuner\'s range');
ok(!/useUnifiedLstmTcn|markovAlpha/.test(g.prompt), 'no switch and no other row\'s setting');
ok(/"proposals"/.test(g.prompt) && /At most 4 proposals/.test(g.prompt) && /3 digits 0-9/.test(g.prompt) && /None yet/.test(g.prompt), 'the game, the answer\'s shape, no tests yet');

// a finished try and its reference enter the prompt, said as differences from what is served now
const day = (e, i) => ({ date: `2026-12-${String(i + 1).padStart(2, '0')}`, hits: null, excess: e, verdict: 'counts-only', sameTicket: 1 });
const tuning = (extra = {}) => ({ kind: 'skill_vs_counts', score_se: 0.00006, distinct_tickets: 6, tickets: 3, draws_same_ticket: 0.6, input_blind: true, learns_days: 0, ...extra });
const servedValues = { unifiedLstmTcn_lstmUnits: 64, unifiedLstmTcn_tcnUnits: 64, unifiedLstmTcn_dropout: 0.25, unifiedLstmTcn_windowSize: 10, unifiedLstmTcn_numHeads: 2 };
bt.writeRecord(root, { id: 'pick3-ref', game: 'pick3', row: ROW, days: 3, values: 'served', status: 'done', worker: 'gpu', requestedAt: '2026-12-12T10:00:00Z', finishedAt: '2026-12-12T11:00:00Z',
  result: { score: 0.0003, tuning: tuning(), days: [0.001, 0.001, 0.001].map(day), values: servedValues, fromDefault: ['unifiedLstmTcn_numHeads'] } });
bt.writeRecord(root, { id: 'pick3-try', game: 'pick3', row: ROW, days: 3, values: 'served', status: 'done', worker: 'gpu', requestedAt: '2026-12-12T12:00:00Z', finishedAt: '2026-12-12T13:00:00Z', reference: 'pick3-ref',
  tried: [{ key: 'unifiedLstmTcn_lstmUnits', value: 32, served: 64 }],
  result: { score: 0.0015, tuning: tuning({ distinct_tickets: 9, input_blind: false }), days: [0.0005, 0.0004, 0.0003].map(day), values: { ...servedValues, unifiedLstmTcn_lstmUnits: 32 }, fromDefault: ['unifiedLstmTcn_numHeads'] } });
bt.writeRecord(root, { id: 'pick3-failed', game: 'pick3', row: ROW, days: 3, values: 'served', status: 'failed', worker: 'gpu', requestedAt: '2026-12-12T14:00:00Z' });
g = guide.build(root, 'pick3', ROW, 2);
const runLines = g.prompt.split('\n').filter((l) => l.startsWith('{"date"')).map((l) => JSON.parse(l));
ok(g.runs === 2 && g.days === 3 && runLines.length === 2, 'two finished runs listed (a failed one is not), the draws of the newest by default');
ok(JSON.stringify(runLines[0].differsFromServedNow) === '{}' && runLines[0].inputBlind === true && runLines[0].againstServedSameDraws === undefined, 'the served run: no difference (a code default is the same now)');
ok(JSON.stringify(runLines[1].differsFromServedNow) === '{"unifiedLstmTcn_lstmUnits":32}' && runLines[1].distinctTickets === 9 && runLines[1].score === 0.0015
  && Math.abs(runLines[1].againstServedSameDraws.difference - 0.0006) < 1e-9, `the try: what it changed, its tickets, its difference with the served values (${JSON.stringify(runLines[1].againstServedSameDraws)})`);
ok(!/pick3-try|pick3-ref/.test(g.prompt), 'no record id in the prompt');
// a run without a loss score (validation share 0, 17 Dec 2026): its tickets, and their difference with the served values
{
  const booked = (profits) => profits.map((p, i) => ({ date: `2026-12-${String(i + 1).padStart(2, '0')}`, hits: 1, numbers: 3, profit: p, ticket: [1, 2, 3], result: [3, 4, 5], excess: null, verdict: 'unchecked', sameTicket: null }));
  const noLoss = (extra) => tuning({ learns_days: 0, validation_share: 0, score_se: null, hits_draws: 3, hits_pairing: 'same draw', matched: 3, numbers: 9, matched_chance: 2.44, ...extra });
  bt.writeRecord(root, { id: 'pick3-ref0', game: 'pick3', row: ROW, days: 3, values: 'served', status: 'done', worker: 'gpu', requestedAt: '2026-12-13T10:00:00Z', finishedAt: '2026-12-13T11:00:00Z',
    result: { score: null, tuning: noLoss({ hits: -12 }), days: booked([-4, -4, -4]), values: servedValues, fromDefault: ['unifiedLstmTcn_numHeads'] } });
  bt.writeRecord(root, { id: 'pick3-try0', game: 'pick3', row: ROW, days: 3, values: 'served', status: 'done', worker: 'gpu', requestedAt: '2026-12-13T12:00:00Z', finishedAt: '2026-12-13T13:00:00Z', reference: 'pick3-ref0',
    tried: [{ key: 'unifiedLstmTcn_dropout', value: 0.3, served: 0.25 }],
    result: { score: null, tuning: noLoss({ hits: 68 }), days: booked([-4, 76, -4]), values: { ...servedValues, unifiedLstmTcn_dropout: 0.3 }, fromDefault: ['unifiedLstmTcn_numHeads'] } });
  const g0 = guide.build(root, 'pick3', ROW, 2);
  const last = g0.prompt.split('\n').filter((l) => l.startsWith('{"date"')).map((l) => JSON.parse(l)).pop();
  ok(last.score === null && last.learnsOnDraws === null && last.validationShare === 0 && last.ticketsProfitEur === 68 && last.ticketDraws === 3 && last.numbersMatched === 3
    && last.numbersPlayed === 9 && last.matchedByChance === 2.44 && last.againstServedSameDraws === undefined
    && Math.abs(last.ticketsAgainstServedSameDraws.differenceADraw - 26.7) < 0.05 && last.ticketsAgainstServedSameDraws.draws === 3, `a run without a score is read on its tickets (${JSON.stringify(last)})`);
  ok(/ticketsProfitEur: the profit in euro/.test(g0.prompt) && /null when validationShare is 0/.test(g0.prompt) && /ticketsAgainstServedSameDraws/.test(g0.prompt), 'the prompt says what those figures are');
  ok(last.ticketsOneDrawLate === undefined, 'a record with figures per draw is not marked as a draw late');
  // records from before the figures per draw: one total each, a draw late, and only a difference in total
  const oldDays = [0, 1, 2].map((i) => ({ date: `2026-12-${String(i + 1).padStart(2, '0')}`, hits: null, excess: null, verdict: 'unchecked', sameTicket: null }));
  const oldTuning = (hits) => tuning({ validation_share: 0, score_se: null, hits, hits_draws: 2 });
  const rewrite = (id, hits) => bt.writeRecord(root, { ...bt.readRecord(root, id), result: { ...bt.readRecord(root, id).result, tuning: oldTuning(hits), days: oldDays } });
  rewrite('pick3-ref0', -8);
  rewrite('pick3-try0', 72);
  const older = guide.build(root, 'pick3', ROW, 2).prompt.split('\n').filter((l) => l.startsWith('{"date"')).map((l) => JSON.parse(l)).pop();
  ok(older.ticketsProfitEur === 72 && older.ticketDraws === 2 && older.ticketsOneDrawLate === true && older.numbersMatched === undefined
    && JSON.stringify(older.ticketsAgainstServedSameDraws) === '{"differenceInTotal":80,"draws":2}', `an older record: its total, marked a draw late, the difference in total only (${JSON.stringify(older)})`);
  // 18 Dec 2026: a difference under its bar is "not a shown difference", never "no difference" - that would be a verdict of its own
  ok(/differenceInTotal has no se and shows nothing on its own/.test(g0.prompt) && /below about twice its se is not a shown difference; a differenceInTotal/.test(g0.prompt)
    && /A difference below about twice its se is not a shown difference \(which is not proof that there is none\)\./.test(g0.prompt) && !/no difference/.test(g0.prompt), 'the prompt says how little a difference shows, and never calls it no difference');
  const twin = guide.check(root, { game: 'pick3', row: ROW, answer: JSON.stringify({ proposals: [{ reason: 'again', values: { unifiedLstmTcn_dropout: 0.3 } }] }) });
  ok(twin.ok && twin.sets[0].notes.some((n) => /no score\): a repeat/.test(n)), 'a repeat of a run without a score is named without "score null"');
  fs.unlinkSync(path.join(root, 'config', 'backtests', 'pick3-ref0.json'));
  fs.unlinkSync(path.join(root, 'config', 'backtests', 'pick3-try0.json'));
}

// a run and its repeats (Run again, 18 Dec 2026) are one line: n runs, the means, the se between runs, the pooled difference
{
  const copy = (from, id, hour, score, extra = {}) => bt.writeRecord(root, { ...bt.readRecord(root, from), id, rerunOf: from, through: '2026-12-03', requestedAt: `2026-12-14T${hour}:00:00Z`, finishedAt: '2026-12-14T20:00:00Z',
    result: { ...bt.readRecord(root, from).result, score }, ...extra });
  copy('pick3-ref', 'pick3-ref-b', 10, 0.0005);
  copy('pick3-try', 'pick3-try-b', 11, 0.0021, { reference: 'pick3-ref-b' });
  copy('pick3-try', 'pick3-try-c', 12, 0.0009);
  bt.writeRecord(root, { ...bt.readRecord(root, 'pick3-try'), id: 'pick3-try-waits', rerunOf: 'pick3-try', status: 'queued', requestedAt: '2026-12-14T21:00:00Z', result: undefined });
  const gr = guide.build(root, 'pick3', ROW, 2);
  const grouped = gr.prompt.split('\n').filter((l) => l.startsWith('{"date"')).map((l) => JSON.parse(l));
  ok(gr.runs === 2 && grouped.length === 2 && grouped[0].runs === 2 && grouped[1].runs === 3 && grouped[1].date === '2026-12-14', 'five finished runs in two groups: two lines, each saying its runs (a waiting repeat is none)');
  // by hand: the served runs 0.0003, 0.0005 -> mean 0.0004, se 0.0001; the try 0.0015, 0.0021, 0.0009 -> mean 0.0015, se 0.0006 / sqrt(3) = 0.00035
  ok(grouped[0].score === 0.0004 && grouped[0].scoreSeBetweenRuns === 0.0001 && JSON.stringify(grouped[0].differsFromServedNow) === '{}' && grouped[0].inputBlindRuns === 2 && grouped[0].scoreSe === undefined
    && grouped[0].againstServedSameDraws === undefined, `the served values over two runs (${JSON.stringify(grouped[0])})`);
  // difference 0.0011, se sqrt(0.00034641^2 + 0.0001^2) = 0.00036. Welch-Satterthwaite (18 Dec 2026): va = 1.2e-7, vb = 1e-8 ->
  // (1.3e-7)^2 / ((1.2e-7)^2 / 2 + (1e-8)^2 / 1) = 169 / 73 = 2.32, floored to 2 degrees of freedom: bar 4.30 * 0.00036056 = 0.00155
  ok(grouped[1].score === 0.0015 && grouped[1].scoreSeBetweenRuns === 0.00035 && JSON.stringify(grouped[1].differsFromServedNow) === '{"unifiedLstmTcn_lstmUnits":32}' && grouped[1].inputBlindRuns === 0
    && grouped[1].distinctTickets === 9 && JSON.stringify(grouped[1].againstServedSameDraws) === '{"difference":0.0011,"se":0.00036,"bar":0.00155,"runs":3,"servedRuns":2,"reading":"too few runs to tell"}',
  `the try over three runs, against the served values pooled (${JSON.stringify(grouped[1].againstServedSameDraws)})`);
  ok(grouped[0].figuresOnFewerRuns === undefined && grouped[1].figuresOnFewerRuns === undefined, 'every run holds every figure: no count beside them');
  ok(/- runs: a line with runs is one test run that many times on the same draws/.test(gr.prompt) && !/- runs: a line with runs/.test(g.prompt) && !/pick3-try-b|rerunOf/.test(gr.prompt), 'the prompt says what such a line is, only when it holds one');
  ok(/reading says where the difference stands: "above its bar"; "below its bar: not shown", which is not proof that the two are equal; "too few runs to tell" with fewer than 3 runs on a side/.test(gr.prompt)
    && /figuresOnFewerRuns, when given, names the figures of that line that rest on fewer runs than runs/.test(gr.prompt) && !/no difference/.test(gr.prompt), 'the prompt reads a pooled difference as the page does, and says what figuresOnFewerRuns is');
  // a line without a bar is told by bar null alone (18 Dec 2026): runs without spread send se 0, not null
  ok(/or, when bar is null, why there is no bar \(one run on a side, or no spread between the runs\)/.test(gr.prompt) && !/se and bar are null/.test(gr.prompt), 'the prompt names the case without a bar by bar null, whatever se holds');
  const again = guide.check(root, { game: 'pick3', row: ROW, answer: JSON.stringify({ proposals: [{ reason: 'again', values: { unifiedLstmTcn_lstmUnits: 32 } }] }) });
  ok(again.ok && again.sets[0].tried && again.sets[0].notes.some((n) => /score 0\.0015, 3 runs\): a repeat/.test(n)), 'a proposal equal to a finished group is still a repeat, said with its runs');
  // 20 Dec 2026: these first runs hold no fingerprint of their data, so their repeats are not known to have read the same history
  const NOT_CHECKED = /- dataNotChecked: the runs of that line, or the runs of the served settings it is set against, are not known to have read the same history .*so its spread and differences are not retrain chance alone\./;
  ok(grouped[0].dataNotChecked === true && grouped[1].dataNotChecked === true && NOT_CHECKED.test(gr.prompt) && !/dataNotChecked/.test(g.prompt),
    'a group whose first run holds no fingerprint is marked, and the prompt says what that means');
  const kept = Object.fromEntries(['pick3-ref', 'pick3-ref-b', 'pick3-try', 'pick3-try-b', 'pick3-try-c'].map((id) => [id, bt.readRecord(root, id)]));
  Object.values(kept).forEach((r) => bt.writeRecord(root, { ...r, result: { ...r.result, dataSha256: 'c'.repeat(64) } }));
  const fp = guide.build(root, 'pick3', ROW, 2);
  const fpLines = fp.prompt.split('\n').filter((l) => l.startsWith('{"date"')).map((l) => JSON.parse(l));
  ok(fpLines.length === 2 && fpLines.every((l) => l.runs > 1 && l.dataNotChecked === undefined) && !/dataNotChecked/.test(fp.prompt), 'with a first-run fingerprint on both sides: no mark and no sentence');
  // 20 Dec 2026: a fingerprint on the try's own side only - the served values' runs set against it are not checked
  ['pick3-ref', 'pick3-ref-b'].forEach((id) => bt.writeRecord(root, kept[id]));
  const half = guide.build(root, 'pick3', ROW, 2);
  const halfLines = half.prompt.split('\n').filter((l) => l.startsWith('{"date"')).map((l) => JSON.parse(l));
  const halfGroup = bt.groupOf(root, 'pick3-try', null);
  ok(halfGroup.noFingerprint === undefined && halfGroup.comparison.noFingerprint === true && halfLines[1].runs === 3 && halfLines[1].dataNotChecked === true
    && halfLines[0].dataNotChecked === true && NOT_CHECKED.test(half.prompt), `the try's own runs checked, the served values' not: the line is still marked (${JSON.stringify(halfLines[1])})`);
  Object.values(kept).forEach((r) => bt.writeRecord(root, r));
  ['pick3-ref-b', 'pick3-try-b', 'pick3-try-c', 'pick3-try-waits'].forEach((id) => fs.unlinkSync(path.join(root, 'config', 'backtests', `${id}.json`)));
  ok(guide.build(root, 'pick3', ROW, 2).prompt === g.prompt, 'without the repeats the prompt is as it was');
}

// a figure that not every run of a group holds says on how many runs it rests (18 Dec 2026): a first run from before
// the figures per draw (its one total a draw late, no numbers matched) with two repeats that hold them
{
  const lines = (profits) => [0, 1, 2].map((i) => ({ date: `2026-12-${String(i + 1).padStart(2, '0')}`, ...(profits ? { hits: 1, numbers: 30, profit: profits[i], ticket: [1, 2, 3], result: [3, 4, 5] } : { hits: null }),
    excess: null, verdict: 'unchecked', sameTicket: null }));
  const held = (hits, matched) => tuning({ validation_share: 0, score_se: null, hits, hits_draws: 3, hits_pairing: 'same draw', matched, numbers: 90, matched_chance: 24.4 });
  const tried = [{ key: 'unifiedLstmTcn_dropout', value: 0.3, served: 0.25 }];
  const values = { ...servedValues, unifiedLstmTcn_dropout: 0.3 };
  const put = (id, hour, extra, result) => bt.writeRecord(root, { id, game: 'pick3', row: ROW, days: 3, values: 'served', status: 'done', worker: 'gpu', requestedAt: `2026-12-15T${hour}:00:00Z`, finishedAt: `2026-12-15T${hour}:30:00Z`, ...extra,
    result: { score: null, fromDefault: ['unifiedLstmTcn_numHeads'], ...result } });
  put('pick3-refN', 10, {}, { tuning: held(-12, 27), days: lines([-4, -4, -4]), values: servedValues });
  put('pick3-tryN', 11, { reference: 'pick3-refN', tried }, { tuning: tuning({ validation_share: 0, score_se: null, hits: 72, hits_draws: 2 }), days: lines(null), values });
  put('pick3-tryN-b', 12, { reference: 'pick3-refN', tried, rerunOf: 'pick3-tryN', through: '2026-12-03' }, { tuning: held(380, 30), days: lines([-4, 388, -4]), values });
  put('pick3-tryN-c', 13, { reference: 'pick3-refN', tried, rerunOf: 'pick3-tryN', through: '2026-12-03' }, { tuning: held(880, 31), days: lines([-4, 888, -4]), values });
  const built = guide.build(root, 'pick3', ROW, 2);
  const line = built.prompt.split('\n').filter((l) => l.startsWith('{"date"')).map((l) => JSON.parse(l)).find((l) => l.runs === 3);
  // by hand: the profit over the two runs that hold it, 380 and 880 -> mean 630, se 500 / sqrt(2) / sqrt(2) = 250; matched 30, 31 -> 30.5, se 0.5
  ok(line && line.ticketsProfitEur === 630 && line.ticketsSeBetweenRuns === 250 && line.numbersMatched === 30.5 && line.numbersMatchedSeBetweenRuns === 0.5 && line.numbersPlayed === 90 && line.matchedByChance === 24.4
    && line.score === null && line.ticketDraws === 3 && JSON.stringify(line.figuresOnFewerRuns) === '{"ticketsProfitEur":2,"numbersMatched":2}',
  `three runs, two hold the profit and the numbers matched: the line says so (${JSON.stringify(line)})`);
  // against the served values: 630 - (-12) = 642 on one reference run - no se, no bar, and the words of that case
  ok(JSON.stringify(line.ticketsAgainstServedSameDraws) === '{"differenceOfMeans":642,"se":null,"bar":null,"runs":2,"servedRuns":1,"reading":"one reference run: its own chance is not in this figure"}'
    && line.againstServedSameDraws === undefined, `the pooled profit says its own run counts and why it has no bar (${JSON.stringify(line.ticketsAgainstServedSameDraws)})`);
  ['pick3-refN', 'pick3-tryN', 'pick3-tryN-b', 'pick3-tryN-c'].forEach((id) => fs.unlinkSync(path.join(root, 'config', 'backtests', `${id}.json`)));
}

// --- the answer ---------------------------------------------------------------------------------------------------
const answer = (o) => `Here is my answer:\n\`\`\`json\n${JSON.stringify(o)}\n\`\`\`\nGood luck! {ignore}`;
ok(JSON.stringify(guide.extract('{"a": 1}')) === '{"a":1}' && JSON.stringify(guide.extract('text {"a": 2} more')) === '{"a":2}' && guide.extract('no json') === null, 'the JSON: bare, or inside text');
refused(guide.check(root, { game: 'pick3', row: ROW, answer: '' }), /paste the answer/, 'no answer');
refused(guide.check(root, { game: 'pick3', row: ROW, answer: 'I cannot help with that.' }), /no JSON found/, 'an answer without JSON');
refused(guide.check(root, { game: 'pick3', row: ROW, answer: '{"proposals": []}' }), /no proposals/, 'no proposals');
refused(guide.check(root, { game: 'pick3', row: ROW, answer: 'x'.repeat(guide.ANSWER_MAX + 1) }), /longer than/, 'too long');
const c = guide.check(root, { game: 'pick3', row: ROW, answer: answer({ proposals: [
  { reason: '  Smaller units\nfor little data. ', values: { unifiedLstmTcn_lstmUnits: 16, unifiedLstmTcn_tcnUnits: 16, unifiedLstmTcn_dropout: 0.25 } },
  { reason: 'repeat', values: { unifiedLstmTcn_lstmUnits: 32 } },
  { reason: 'bad kind', values: { unifiedLstmTcn_windowSize: 12.5 } },
  { reason: 'not ours', values: { markovAlpha: 0.2 } },
  { reason: 'nothing', values: { unifiedLstmTcn_dropout: 0.25 } },
  { reason: 'twice', values: { unifiedLstmTcn_tcnUnits: 16, unifiedLstmTcn_lstmUnits: 16 } },
  { reason: 'out of range', values: { unifiedLstmTcn_lstmUnits: 3 } },
  'not an object',
  { reason: 'the ninth', values: { unifiedLstmTcn_lstmUnits: 8 } },
] }) });
ok(c.ok && c.sets.length === 8 && /8 proposals read, 3 can be queued \(1 more/.test(c.message), `the check: ${c.message}`);
ok(JSON.stringify(c.sets[0].tried) === '{"unifiedLstmTcn_lstmUnits":16,"unifiedLstmTcn_tcnUnits":16}' && c.sets[0].reason === 'Smaller units for little data.'
  && /already served: left out/.test(c.sets[0].notes[0]), 'a served value is left out, the reason on one line');
ok(c.sets[1].tried && /a repeat/.test(c.sets[1].notes.join()), 'a repeat of a finished try is said, not refused');
ok(!c.sets[2].tried && /whole number/.test(c.sets[2].problem) && !c.sets[3].tried && /not a setting of/.test(c.sets[3].problem), 'a wrong kind and another row\'s setting cannot be queued');
ok(!c.sets[4].tried && /changes nothing/.test(c.sets[4].problem) && !c.sets[5].tried && /earlier proposal/.test(c.sets[5].problem), 'nothing changed, and the same values twice');
ok(c.sets[6].tried && /outside the tuner's/.test(c.sets[6].notes.join()) && !c.sets[7].tried && /names no values/.test(c.sets[7].problem), 'outside the tuner\'s range is a note; a proposal that is no object');
ok(gpu.queued.length === 0, 'a check queues nothing');

// --- queueing the picked ones -------------------------------------------------------------------------------------
refused(guide.start(root, { game: 'pick3', row: ROW, days: 3, sets: [] }, 'dana', null, now, W), /tick at least one/, 'nothing ticked');
refused(guide.start(root, { game: 'pick3', row: ROW, days: 3, sets: [{ values: { unifiedLstmTcn_lstmUnits: 16 } }, { values: { markovAlpha: 1 } }] }, 'dana', null, now, W), /proposal 2: .*not a setting of/, 'one bad proposal refuses all');
refused(guide.start(root, { game: 'pick3', row: ROW, days: 0, sets: [{ values: { unifiedLstmTcn_lstmUnits: 16 } }] }, 'dana', null, now, W), /days is a whole number/, 'bad draws');
ok(gpu.queued.length === 0, 'a refusal queues nothing');
const s = guide.start(root, { game: 'pick3', row: ROW, days: 3, sets: [c.sets[0], c.sets[6]].map((x) => ({ reason: x.reason, values: x.tried })) }, 'dana', null, now, W);
ok(s.ok && s.ids.length === 2 && /2 tries .* queued, 3 draws each/.test(s.message), `queued: ${s.message}`);
ok(gpu.queued.length === 3 && gpu.queued[0] === `${s.ids[0]}-ref` && gpu.queued[1] === s.ids[0] && gpu.queued[2] === s.ids[1], 'one reference in front, shared by both tries');
const first = bt.readRecord(root, s.ids[0]);
const second = bt.readRecord(root, s.ids[1]);
ok(first.guided === true && first.note === 'Smaller units for little data.' && first.by === 'dana' && first.reference === second.reference
  && JSON.stringify(second.tried) === '{"unifiedLstmTcn_lstmUnits":3}', 'the records: guided, the reason kept, the same reference');
ok(/guided unifiedLstmTcn_lstmUnits=16,unifiedLstmTcn_tcnUnits=16 \| unifiedLstmTcn_lstmUnits=3/.test(s.detail), `the audit line: ${s.detail}`);
// a note on a plain start is kept only with tried values, and never marks it guided
const plain = bt.start(root, { game: 'pick3', row: ROW, days: 5, note: 'x' }, 'dana', null, new Date('2026-12-13T11:00:00Z'), W);
ok(plain.ok && bt.readRecord(root, plain.id).note === undefined && bt.readRecord(root, plain.id).guided === undefined, 'no note without tried values');

// --- asking a local model (14 Dec 2026) -----------------------------------------------------------------------------
const tick = () => new Promise((r) => setImmediate(r));
const settle = async () => { for (let i = 0; i < 8; i += 1) await tick(); };
(async () => {
  guide._internals.useAskDir(path.join(root, 'config'));
  const world = { wake: { ok: true, message: 'up' }, woken: 0, kept: 0, answer: null, council: false, t: Date.parse('2026-12-14T08:00:00Z') };
  const deps = {
    now: () => world.t,
    councilBusy: () => world.council,
    workers: { wake: async () => { world.woken += 1; return world.wake; }, keepBusy: async () => { world.kept += 1; } },
    llm: {
      knownModels: () => ['qwen-local'],
      ask: (model, prompt, { signal, onProgress }) => new Promise((resolve) => {
        world.asked = { model, prompt };
        onProgress({ thinking: 900, answer: 40 });
        world.reply = resolve;
        signal.addEventListener('abort', () => resolve({ ok: false, error: 'stopped' }));
      }),
    },
  };
  ok(guide.askView(root) === null, 'no question asked yet');
  refused(guide.askStart(root, { game: 'pick3', row: ROW, model: 'gpt-somewhere' }, 'dana', deps), /one of the local models/, 'a model the router does not serve');
  refused(guide.askStart(root, { game: 'pick3', row: 'Markov Model', model: 'qwen-local' }, 'dana', deps), /not a deep-learning row/, 'a statistical row');
  world.council = true;
  refused(guide.askStart(root, { game: 'pick3', row: ROW, model: 'qwen-local' }, 'dana', deps), /Council rows/, 'while the Council rows run');
  world.council = false;
  let a = guide.askStart(root, { game: 'pick3', row: ROW, model: 'qwen-local', count: 2 }, 'dana', deps);
  ok(a.ok && /Asking qwen-local for 2 proposals/.test(a.message) && guide.askView(root).status === 'waking', `asked: the DL360 first (${a.message})`);
  refused(guide.askStart(root, { game: 'pick3', row: ROW, model: 'qwen-local' }, 'erin', deps), /being asked already.*by dana/, 'a second question meanwhile');
  await settle();
  let v = guide.askView(root);
  ok(world.woken === 1 && v.status === 'asking' && v.thinking === 900 && v.answerChars === 40 && world.asked.model === 'qwen-local' && /At most 2 proposals/.test(world.asked.prompt), 'up: the same prompt goes to the model, the wait is shown');
  world.t += 600000;
  world.reply({ ok: true, thinking: 1200, content: 'Here you go:\n```json\n{"proposals":[{"reason":"smaller","values":{"unifiedLstmTcn_lstmUnits":16}},{"reason":"nonsense","values":{"markovAlpha":1}}]}\n```' });
  await settle();
  v = guide.askView(root);
  ok(v.status === 'done' && v.finishedAt === world.t && v.sets.length === 2 && v.sets[0].tried && v.sets[0].tried.unifiedLstmTcn_lstmUnits === 16 && !v.sets[1].tried && /2 proposals read, 1 can be queued/.test(v.message),
    `the answer: checked as a pasted one (${v.message})`);
  ok(JSON.parse(fs.readFileSync(path.join(root, 'config', 'guide-ask.json'), 'utf-8')).status === 'done', 'kept in a file: a reload of the server still shows it');
  // an answer without proposals, a machine that does not come up, a stop
  a = guide.askStart(root, { game: 'pick3', row: ROW, model: 'qwen-local' }, 'dana', deps);
  await settle();
  world.reply({ ok: true, thinking: 0, content: 'I would rather not say.' });
  await settle();
  v = guide.askView(root);
  ok(v.status === 'done' && v.sets === null && /could not be read: no JSON found/.test(v.error), `an answer without JSON: ${v.error}`);
  world.wake = { ok: false, message: 'the iLO did not answer' };
  guide.askStart(root, { game: 'pick3', row: ROW, model: 'qwen-local' }, 'dana', deps);
  await settle();
  ok(guide.askView(root).status === 'failed' && /did not come up: the iLO did not answer/.test(guide.askView(root).error), 'the DL360 does not come up');
  world.wake = { ok: true, message: 'up' };
  refused(guide.askStop('dana'), /no model is being asked/, 'nothing to stop');
  guide.askStart(root, { game: 'pick3', row: ROW, model: 'qwen-local' }, 'dana', deps);
  await settle();
  ok(guide.askStop('erin').ok && guide.askView(root).status === 'stopped' && /stopped by erin/.test(guide.askView(root).error), 'stopped by hand, at once');
  await settle();
  ok(guide.askView(root).status === 'stopped', 'the model\'s end afterwards does not change that');
  // a server restart in the middle: no answer is coming
  fs.writeFileSync(path.join(root, 'config', 'guide-ask.json'), JSON.stringify({ id: 'x', game: 'pick3', row: ROW, count: 4, model: 'qwen-local', by: 'dana', status: 'asking', startedAt: 1 }));
  guide._internals.useAskDir(path.join(root, 'config'));
  ok(guide.askView(root).status === 'failed' && /restarted/.test(guide.askView(root).error), 'a question cut by a restart is said to have failed');

  fs.rmSync(root, { recursive: true, force: true });
  console.log(`backtestGuide.test.js: ${checks} checks passed`);
})().catch((e) => { console.error(e); process.exit(1); });
