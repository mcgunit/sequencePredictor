'use strict';
// The paper trader's rules from the market workbench (traderRules.js): the editable rules and the built-in values
// match src/MarketTrader.py (imported, not run), a change counts from the day after the card's day, a pending change
// for the same day is replaced, "built-in again" is a change of its own, and the replay's answer is passed on.
//   node test/traderRules.test.js
const assert = require('assert');
const fs = require('fs');
const os = require('os');
const path = require('path');
const { execFileSync } = require('child_process');
const tr = require('../traderRules');

let checks = 0;
const ok = (cond, msg) => { assert.ok(cond, msg); checks += 1; };
const root = path.join(__dirname, '..');

// --- the same rules as the Python file --------------------------------------------------------------------------
const py = JSON.parse(execFileSync('python3', ['-c',
  'import json; from src import MarketTrader as m; print(json.dumps({"editable": m.EDITABLE, "rules": m.RULES, "file": m.RULES_FILE}))'],
{ cwd: root, env: { ...process.env, PYTHONDONTWRITEBYTECODE: '1' } }).toString());
ok(JSON.stringify(Object.keys(py.editable)) === JSON.stringify(Object.keys(tr.EDITABLE)), 'the editable rules are MarketTrader.EDITABLE');
Object.entries(py.editable).forEach(([key, [kind, low, high]]) => {
  const spec = tr.EDITABLE[key];
  ok(spec.kind === kind && (kind === 'bool' || (spec.min === low && spec.max === high)), `${key}: the same kind and limits`);
});
['crypto', 'shares'].forEach((m) => ok(Object.keys(tr.EDITABLE).every((k) => tr.BUILTIN[m][k] === py.rules[m][k]), `${m}: the built-in values are MarketTrader.RULES`));
ok(py.file === tr.FILE, 'the same file');

// --- checking a set of rules ------------------------------------------------------------------------------------
const good = { persist: 3, stop: 0.05, trail: false, take: null, longest: 40 };
ok(JSON.stringify(tr.clean(good).rules) === JSON.stringify(good), 'a full set of rules passes');
[{ ...good, shorts: true }, { ...good, persist: 0 }, { ...good, persist: 2.5 }, { ...good, persist: null }, { ...good, stop: 0.9 }, { ...good, trail: 1 },
  { ...good, take: 'x' }, { persist: 3 }, null, []].forEach((bad, i) => ok(tr.clean(bad).error, `bad rules ${i} are refused`));

// --- serving: dated, never rewriting -----------------------------------------------------------------------------
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'trader-rules-'));
fs.mkdirSync(path.join(tmp, 'data', 'markets'), { recursive: true });
const writeRecord = (market, rec) => fs.writeFileSync(path.join(tmp, 'data', 'markets', `${market}-trader.json`), JSON.stringify(rec));
const evening = new Date('2026-12-01T21:40:00Z');     // 22:40 in Brussels
// no record: tomorrow
ok(tr.nextDay(tmp, 'crypto', evening) === '2026-12-02', 'without a record a change counts from tomorrow');
// the shares' evening run has made the card for 2 December: a change counts from the 3rd
writeRecord('shares', { from: '2026-11-19', running: '2026-12-02', last_day: '2026-12-01', days: 9 });
writeRecord('crypto', { from: '2026-11-19', running: '2026-12-01', last_day: '2026-11-30', days: 12 });
ok(tr.nextDay(tmp, 'shares', evening) === '2026-12-03' && tr.nextDay(tmp, 'crypto', evening) === '2026-12-02', 'the day after the card\'s day, never today');
let v = tr.view(tmp, 'shares', evening);
ok(JSON.stringify(v.served) === JSON.stringify(tr.BUILTIN.shares) && v.changes.length === 0 && v.nextDay === '2026-12-03' && v.record.days === 9, 'the view without a change: the built-in rules');
ok(tr.serve(tmp, 'shares', { rules: tr.BUILTIN.shares }, 'tester', evening).status === 409, 'the rules it already has are not a change');
ok(tr.serve(tmp, 'shares', { rules: { ...good, stop: 2 } }, 'tester', evening).status === 400 && tr.serve(tmp, 'lotto', { rules: good }, 'tester', evening).status === 404, 'bad rules and other markets are refused');
ok(tr.serve(tmp, 'shares', { rules: { ...good, take: 0.05 } }, 'tester', evening).status === 409, 'a sell limit is replayed, not served');
// a change that has not started is taken back without a trace
ok(tr.serve(tmp, 'crypto', { rules: good }, 'tester', evening).ok && tr.serve(tmp, 'crypto', { builtin: true }, 'tester', evening).ok
  && JSON.parse(fs.readFileSync(path.join(tmp, tr.FILE), 'utf-8')).markets.crypto.length === 0 && tr.view(tmp, 'crypto', evening).changes.length === 0, 'a pending change taken back leaves nothing');
let r = tr.serve(tmp, 'shares', { rules: good, note: 'a try' }, 'tester', evening);
ok(r.ok && /from the decision of 2026-12-03 on/.test(r.message) && r.detail.startsWith('shares from 2026-12-03 persist=3,stop=0.05,trail=false,take=none,longest=40'), 'served from the next day');
v = tr.view(tmp, 'shares', evening);
ok(JSON.stringify(v.served) === JSON.stringify(tr.BUILTIN.shares) && JSON.stringify(v.next) === JSON.stringify(good) && v.changes.length === 1 && v.changes[0].pending && v.changes[0].note === 'a try',
  'the card\'s day keeps its rules; the change waits for its day');
// a second change for the same day, before any export: replaced
r = tr.serve(tmp, 'shares', { rules: { ...good, persist: 4 } }, 'tester', new Date('2026-12-01T21:50:00Z'));
let file = JSON.parse(fs.readFileSync(path.join(tmp, tr.FILE), 'utf-8'));
ok(r.ok && file.markets.shares.length === 1 && file.markets.shares[0].rules.persist === 4, 'a pending change for the same day is replaced');
// the export took it up (rule_changes in the record) and the card moved on: the next change is a new entry
writeRecord('shares', { from: '2026-11-19', running: '2026-12-03', last_day: '2026-12-02', days: 10, rule_changes: file.markets.shares });
v = tr.view(tmp, 'shares', new Date('2026-12-02T21:40:00Z'));
ok(v.served.persist === 4 && v.changes.length === 1 && !v.changes[0].pending && v.nextDay === '2026-12-04', 'once in the record a change is no longer pending');
r = tr.serve(tmp, 'shares', { builtin: true }, 'tester', new Date('2026-12-02T21:40:00Z'));
file = JSON.parse(fs.readFileSync(path.join(tmp, tr.FILE), 'utf-8'));
ok(r.ok && file.markets.shares.length === 2 && JSON.stringify(file.markets.shares[1].rules) === '{}' && file.markets.shares[1].from === '2026-12-04', 'built-in again is a change of its own');
v = tr.view(tmp, 'shares', new Date('2026-12-02T21:40:00Z'));
ok(v.served.persist === 4 && JSON.stringify(v.next) === JSON.stringify(tr.BUILTIN.shares) && v.changes[1].builtin && v.changes[1].pending, 'the earlier change keeps its days');
// a lost config file: the record's own copy still counts
fs.unlinkSync(path.join(tmp, tr.FILE));
ok(tr.view(tmp, 'shares', new Date('2026-12-02T21:40:00Z')).served.persist === 4, 'the record carries the changes it was made with');
// Python reads the same file the same way
fs.mkdirSync(path.join(tmp, 'config'), { recursive: true });
fs.writeFileSync(path.join(tmp, tr.FILE), JSON.stringify({ version: 1, markets: { crypto: [{ from: '2026-12-02', rules: good, by: 't', at: '2026-12-01T21:40:00.000Z' }] } }));
const read = JSON.parse(execFileSync('python3', ['-c',
  `import json; from src import MarketTrader as m; c = m.load_changes(${JSON.stringify(tmp)}, "cryptoweek"); s = m.RuleSchedule("crypto", c); print(json.dumps([s.on("2026-12-01"), s.on("2026-12-02")]))`],
{ cwd: root, env: { ...process.env, PYTHONDONTWRITEBYTECODE: '1' } }).toString());
ok(read[0].persist === 2 && read[1].persist === 3 && read[1].stop === 0.05 && read[1].shorts === true, 'the trader reads the change from its day on');

// --- the replay: its arguments, its answer, one at a time ---------------------------------------------------------
(async () => {
  const calls = [];
  const fake = (out, err = null) => (cmd, args, opts, done) => { calls.push([cmd, args]); setImmediate(() => done(err, out)); };
  const answer = { market: 'crypto', days: 12, served: {}, tried: { rules: good } };
  const first = tr.tryRules(tmp, 'crypto', { rules: good }, { run: fake(`${JSON.stringify(answer)}\n`) });
  const second = await tr.tryRules(tmp, 'crypto', { rules: good }, { run: fake('{}') });
  ok(second.status === 409, 'one replay at a time');
  const done = await first;
  ok(done.ok && done.result.days === 12 && calls.length === 1 && calls[0][0] === 'python3'
    && calls[0][1].join(' ') === `-m src.MarketTrader --try crypto --rules persist=3,stop=0.05,trail=false,take=none,longest=40 --root ${tmp}`, 'the replay runs the trader\'s own --try');
  ok((await tr.tryRules(tmp, 'crypto', { rules: { persist: 99 } }, { run: fake('{}') })).status === 400 && (await tr.tryRules(tmp, 'keno', { rules: good })).status === 404, 'bad rules never reach the replay');
  ok((await tr.tryRules(tmp, 'crypto', { rules: good }, { run: fake('{"error": "no"}') })).status === 400
    && (await tr.tryRules(tmp, 'crypto', { rules: good }, { run: fake('Traceback', new Error('x')) })).status === 500, 'a failed replay is an error, not a result');
  fs.rmSync(tmp, { recursive: true, force: true });
  console.log(`traderRules.test.js: ${checks} checks passed`);
})().catch((e) => { console.error(e); process.exit(1); });
