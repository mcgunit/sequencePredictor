// traderRules.js - the paper trader's rules from the market workbench (1 Dec 2026; src/MarketTrader.py).
//
// The trader's rules are code (MarketTrader.RULES). Two things can be done with them by hand, and there is no tuner
// for them - the record is far too short to choose from:
//   try    replay the trader's record under other values, beside the record as it is served. Read-only: the server
//          runs `python3 -m src.MarketTrader --try <market> --rules ...` (seconds; the store is opened read-only, nothing
//          is written, process.lock is not taken) and answers with its JSON. One at a time.
//   serve  add a dated change to config/traderRules.json (gitignored, written here only). It counts from the first
//          day that has no decision on the card yet (nextDay): the positions and decisions already in the record
//          stay as they were booked. "Back to the built-in rules" is a change of its own (empty rules), never the
//          removal of an earlier one - removing one would replay its days under other rules. A sell limit (take) is
//          not served: the users' card words every other rule from the record, but has no instruction for a limit.
// The daily export copies the changes into the tracked record (rule_changes) and reads them back from there.
//
//   {"version": 1, "markets": {"crypto": [{"from": "2026-12-02", "rules": {"persist": 3, ...}, "by": "...", "at": "..."}]}}
'use strict';

const fs = require('fs');
const path = require('path');
const { execFile } = require('child_process');
const brussels = require('./brussels');

const FILE = path.join('config', 'traderRules.json');
const MARKETS = ['crypto', 'shares'];
// MarketTrader.EDITABLE and the editable part of MarketTrader.RULES (test/traderRules.test.js checks both against
// the Python file). A share is a fraction (0.08 = 8%); null = off.
const EDITABLE = {
  persist: { kind: 'int', min: 1, max: 10 },
  stop: { kind: 'share', min: 0.01, max: 0.5 },
  trail: { kind: 'bool' },
  take: { kind: 'share', min: 0.01, max: 1 },
  longest: { kind: 'int', min: 1, max: 365 },
};
const BUILTIN = {
  crypto: { persist: 2, stop: 0.10, trail: true, take: null, longest: 30 },
  shares: { persist: 2, stop: 0.08, trail: true, take: null, longest: 60 },
};
const KEYS = Object.keys(EDITABLE);
const TRY_TIMEOUT_MS = 120000;
const NOTE_MAX = 200;

function readJson(file) {
  try { return JSON.parse(fs.readFileSync(file, 'utf-8')); } catch (e) { return null; }
}
const recordOf = (root, market) => readJson(path.join(root, 'data', 'markets', `${market}-trader.json`)) || {};

// The rules as the form sends them, checked: {rules} with every editable key, or {error}
function clean(raw) {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return { error: 'rules are {persist, stop, trail, take, longest}' };
  const unknown = Object.keys(raw).find((k) => !EDITABLE[k]);
  if (unknown) return { error: `${unknown} is not a rule that can be set` };
  const out = {};
  for (const key of KEYS) {
    const spec = EDITABLE[key];
    const v = raw[key];
    if (v === undefined) return { error: `${key} is missing` };
    if (spec.kind === 'bool') {
      if (typeof v !== 'boolean') return { error: `${key} is true or false` };
    } else if (v === null) {
      if (spec.kind !== 'share') return { error: `${key} is a whole number from ${spec.min} to ${spec.max}` };
    } else if (typeof v !== 'number' || !Number.isFinite(v) || v < spec.min || v > spec.max || (spec.kind === 'int' && !Number.isInteger(v))) {
      return { error: spec.kind === 'int' ? `${key} is a whole number from ${spec.min} to ${spec.max}` : `${key} is from ${spec.min * 100}% to ${spec.max * 100}%, or off` };
    }
    out[key] = v;
  }
  return { rules: out };
}
const same = (a, b) => KEYS.every((k) => a[k] === b[k]);
const stamp = (c) => `${c.from}|${c.at || ''}`;
const valid = (c) => c && typeof c === 'object' && brussels.isDay(c.from) && c.rules && typeof c.rules === 'object';

// Every served change of the market, oldest first: the record's own copy and the file's, each once. `pending`: not in
// the record yet (the next export takes it up).
function changesOf(root, market) {
  const filed = (((readJson(path.join(root, FILE)) || {}).markets || {})[market] || []).filter(valid);
  const booked = (recordOf(root, market).rule_changes || []).filter(valid);
  const seen = new Set(booked.map(stamp));
  return [...booked.map((c) => ({ ...c, pending: false })), ...filed.filter((c) => !seen.has(stamp(c))).map((c) => ({ ...c, pending: true }))]
    .sort((a, b) => stamp(a).localeCompare(stamp(b)));
}
// The rules of a day: the built-in ones with the newest change from that day or before laid over them
function rulesOn(market, changes, day) {
  let rules = BUILTIN[market];
  changes.forEach((c) => { if (c.from <= day) rules = { ...BUILTIN[market], ...Object.fromEntries(KEYS.filter((k) => k in c.rules).map((k) => [k, c.rules[k]])) }; });
  return rules;
}
// The first day a change served now counts from: the day after the one the card is for (its decision is made, and
// may have been read), and never a day that has begun in Brussels.
function nextDay(root, market, now = new Date()) {
  const running = recordOf(root, market).running;
  const tomorrow = brussels.addDays(brussels.dayOf(now.getTime()), 1);
  const after = brussels.isDay(running) ? brussels.addDays(running, 1) : tomorrow;
  return after > tomorrow ? after : tomorrow;
}

function view(root, market, now = new Date()) {
  const record = recordOf(root, market);
  const changes = changesOf(root, market);
  const from = nextDay(root, market, now);
  const today = brussels.dayOf(now.getTime());
  return {
    market, editable: EDITABLE, builtin: BUILTIN[market],
    // what the trader decides by today, and from the next day a change could count from
    served: rulesOn(market, changes, brussels.isDay(record.running) ? record.running : today), next: rulesOn(market, changes, '9999-12-31'),
    nextDay: from,
    changes: changes.map((c) => ({ from: c.from, rules: rulesOn(market, [c], c.from), builtin: !KEYS.some((k) => k in c.rules), by: c.by || null, at: c.at || null, note: c.note || null, pending: c.pending })),
    record: record.from ? { from: record.from, lastDay: record.last_day || null, days: Number(record.days) || 0, running: record.running || null } : null,
  };
}

const argOf = (rules) => KEYS.map((k) => `${k}=${rules[k] === null ? 'none' : String(rules[k])}`).join(',');
let trying = false;
// The replay under other rules: resolves {ok, status, message, result}
function tryRules(root, market, body, { run = execFile } = {}) {
  if (!MARKETS.includes(market)) return Promise.resolve({ ok: false, status: 404, message: 'crypto or shares' });
  const c = clean((body || {}).rules);
  if (c.error) return Promise.resolve({ ok: false, status: 400, message: c.error });
  if (trying) return Promise.resolve({ ok: false, status: 409, message: 'another replay is running: try again in a moment' });
  trying = true;
  return new Promise((resolve) => {
    run('python3', ['-m', 'src.MarketTrader', '--try', market, '--rules', argOf(c.rules), '--root', root], {
      cwd: __dirname, timeout: TRY_TIMEOUT_MS, maxBuffer: 4 * 1024 * 1024, env: { ...process.env, PYTHONDONTWRITEBYTECODE: '1' },
    }, (err, stdout) => {
      trying = false;
      let out = null;
      try { out = JSON.parse(String(stdout || '').trim().split('\n').pop()); } catch (e) { out = null; }
      if (out && out.error) return resolve({ ok: false, status: 400, message: out.error });
      if (err || !out || !out.tried) return resolve({ ok: false, status: 500, message: `the replay failed${err && err.killed ? ' (over its two minutes)' : ''}: see the server log` });
      return resolve({ ok: true, status: 200, message: `replayed ${out.days} days`, result: out });
    });
  });
}

// Serve other rules ({rules}) or the built-in ones again ({builtin: true}), from nextDay on
function serve(root, market, body, user, now = new Date()) {
  if (!MARKETS.includes(market)) return { ok: false, status: 404, message: 'crypto or shares' };
  const b = body || {};
  const c = b.builtin === true ? { rules: BUILTIN[market] } : clean(b.rules);
  if (c.error) return { ok: false, status: 400, message: c.error };
  // a sell limit is a standing order the users' card gives no instruction for (api.js traderView): the record would
  // hold sales no reader was told to make. It can be replayed, not served.
  if (c.rules.take !== null) return { ok: false, status: 409, message: 'a sell limit can be replayed but not served yet: the users\' card has no instruction for it' };
  const from = nextDay(root, market, now);
  const changes = changesOf(root, market);
  if (same(rulesOn(market, changes, '9999-12-31'), c.rules)) return { ok: false, status: 409, message: 'these are the rules the trader already has' };
  const data = readJson(path.join(root, FILE)) || {};
  const file = { version: 1, markets: { ...(data.markets && typeof data.markets === 'object' ? data.markets : {}) } };
  const booked = new Set((recordOf(root, market).rule_changes || []).filter(valid).map(stamp));
  // a change for the same day that no export has taken up yet is replaced, not stacked
  const kept = (file.markets[market] || []).filter((x) => valid(x) && !(x.from === from && !booked.has(stamp(x))));
  if (b.builtin === true && !kept.length && !booked.size) {
    // the only change was still waiting for its day: taking it back leaves the built-in rules, with nothing to record
    file.markets[market] = [];
    fs.mkdirSync(path.dirname(path.join(root, FILE)), { recursive: true });
    fs.writeFileSync(path.join(root, FILE), `${JSON.stringify(file, null, 1)}\n`);
    return { ok: true, status: 200, message: `The change for ${market} that had not started yet is taken back: the built-in rules stay.`, detail: `${market} pending change taken back` };
  }
  const note = typeof b.note === 'string' && b.note.trim() ? b.note.trim().slice(0, NOTE_MAX) : null;
  const entry = { from, rules: b.builtin === true ? {} : c.rules, by: String(user || 'admin').slice(0, 64), at: now.toISOString(), ...(note ? { note } : {}) };
  file.markets[market] = [...kept, entry];
  const target = path.join(root, FILE);
  fs.mkdirSync(path.dirname(target), { recursive: true });
  fs.writeFileSync(`${target}.tmp`, `${JSON.stringify(file, null, 1)}\n`);
  fs.renameSync(`${target}.tmp`, target);
  return { ok: true, status: 200,
    message: `${b.builtin === true ? 'The built-in rules' : 'These rules'} count for ${market} from the decision of ${from} on; what is in the record stays as it was booked.`,
    detail: `${market} from ${from} ${b.builtin === true ? 'builtin' : argOf(c.rules)}` };
}

// GET /api/admin/trader-rules/:market, POST .../try and .../serve (admin only)
function install(app, { root, guard, jsonBody, csrf, safe, json, reply, audit }) {
  app.get('/api/admin/trader-rules/:market', guard, safe((req, res) => {
    const market = String(req.params.market || '');
    if (!MARKETS.includes(market)) return json(res, { error: 'crypto or shares' }, 404);
    return json(res, view(root, market));
  }));
  app.post('/api/admin/trader-rules/:market/try', guard, jsonBody, csrf, safe((req, res) => tryRules(root, String(req.params.market || ''), req.body)
    .then((r) => reply(res, r, r.ok ? { result: r.result } : {}))));
  app.post('/api/admin/trader-rules/:market/serve', guard, jsonBody, csrf, safe((req, res) => {
    const r = serve(root, String(req.params.market || ''), req.body, req.user.name);
    if (r.ok) audit.record('trader.rules', req, req.user.name, r.detail);
    return reply(res, r);
  }));
}

module.exports = { FILE, MARKETS, EDITABLE, BUILTIN, clean, changesOf, rulesOn, nextDay, view, tryRules, serve, install };
