'use strict';

// What is running right now, on every machine this app works with (27 Dec 2026; docs/operations.md, What is running):
// the administrator's line on Home, read before a machine is shut down or restarted. Until then Home showed only the
// job that holds process.lock here; the controls on the DL360, the backtests and hyperopts on the workers and anything
// started by hand without the lock were invisible, and Q2 was cut off by a restart on 27 Dec.
//
// Read, never kept:
//   - the schedule: this server's job, a stopped job that is not gone yet, the DL360's job, both queues (jobs.js status)
//   - process.lock, when another program than the schedule's holds it (a pipeline script started by hand)
//   - the two worker lanes: backtests and hyperopts started from the pages, and what waits there (workers.js)
//   - Python programs of this checkout, of the hyperopt's folder on this server and of a checkout beside it
//     (<this folder>_...) that none of the above started (/proc)
//   - the workers' own Python programs and the language-model downloads, asked over ssh at most every LOOK_FRESH_MS
//   - a Council question or a question to a local model that waits for its answer
// What it does not see: programs of other projects, on any machine (the help on the line says so).
//
// state: 'busy' (something runs), 'waiting' (nothing runs, something waits to start), 'unknown' (nothing seen, and a
// source did not answer: named in unsure), 'idle' (every source answered, nothing runs or waits). Only 'idle' is safe:
// a source that fails can never make it so.

const fs = require('fs');
const path = require('path');
const { execFile } = require('child_process');

const LOOK_FRESH_MS = 20 * 1000;
const LOOK_WAIT_MS = 9 * 1000;
const COUNCIL_MAX_MS = 3 * 3600 * 1000;   // council.js stops waiting for an answer after this
const DOWNLOAD_UNITS = ['sp-llm-download', 'llm-qwen4-download', 'llm-rows-download'];
const PLACE = { here: 'this server', cpu: 'the DL360', gpu: 'the GPU worker', models: 'the machines with the language models' };
const POWER_STALE_MS = 90 * 1000;

const list = (x) => (Array.isArray(x) ? x : []);
const iso = (ms) => (Number.isFinite(Number(ms)) && ms !== null ? new Date(Number(ms)).toISOString().replace(/\.\d{3}Z$/, 'Z') : null);
const within = (promise, ms) => new Promise((resolve, reject) => {
  const timer = setTimeout(() => reject(new Error('no answer in time')), ms);
  Promise.resolve(promise).then((v) => { clearTimeout(timer); resolve(v); }, (e) => { clearTimeout(timer); reject(e); });
});

// The program a Python command line runs, in a word: "PlantedControl", or null for none that can be named.
function programOf(args) {
  const rest = args.slice(1);
  for (let i = 0; i < rest.length; i += 1) {
    if (rest[i] === '-m') return rest[i + 1] ? rest[i + 1].split('.').pop() : null;
    if (rest[i] === '-c') return 'a Python command';
    if (!rest[i].startsWith('-')) return path.basename(rest[i]).replace(/\.py$/, '');
  }
  return null;
}
const under = (dir) => (p) => p === dir || String(p || '').startsWith(`${dir}/`);
const isPython = (arg) => /^python[\d.]*$/.test(path.basename(String(arg || '')));

// The outermost Python programs of a process list [{pid, ppid, args, ageMs}]: one whose ancestors are none of them and
// none of `known` (pids whose work is already named).
function outermost(procs, mine, known = new Set()) {
  const byPid = new Map(procs.map((p) => [p.pid, p]));
  const own = procs.filter(mine);
  const ownPids = new Set(own.map((p) => p.pid));
  return own.filter((p) => {
    if (known.has(p.pid)) return false;
    const seen = new Set();
    for (let at = byPid.get(p.ppid); at && !seen.has(at.pid); at = byPid.get(at.ppid)) {
      seen.add(at.pid);
      if (ownPids.has(at.pid) || known.has(at.pid)) return false;
    }
    return true;
  });
}

// This server's processes: {pid, ppid, args, cwd, startedAt}. One that ends while it is read is left out.
function localProcesses(proc = '/proc') {
  const out = [];
  // when a process started: clock ticks (100 a second) after the boot. The folder's own time is when it was first looked at
  const boot = Number((/^btime (\d+)$/m.exec(fs.readFileSync(`${proc}/stat`, 'utf-8')) || [])[1]) * 1000;
  fs.readdirSync(proc).filter((n) => /^\d+$/.test(n)).forEach((n) => {
    try {
      const args = fs.readFileSync(`${proc}/${n}/cmdline`, 'utf-8').split('\0').filter((x) => x !== '');
      if (!args.length) return;
      // "pid (name) state ppid ...": the name may hold spaces and brackets
      const stat = fs.readFileSync(`${proc}/${n}/stat`, 'utf-8');
      const fields = stat.slice(stat.lastIndexOf(')') + 2).split(' ');
      const ppid = Number(fields[1]);
      let cwd = null;
      if (isPython(args[0])) { try { cwd = fs.readlinkSync(`${proc}/${n}/cwd`); } catch (e) { cwd = null; } }
      out.push({ pid: Number(n), ppid, args, cwd, startedAt: boot + Number(fields[19]) * 10 });
    } catch (e) { /* gone */ }
  });
  return out;
}

// A worker's processes and downloads over one plain ssh call. Without a terminal it is no login the DL360's idle rule
// counts, so looking never keeps the machine on.
const looks = {};
function look(kind, c, deps = {}) {
  const now = (deps.now || Date.now)();
  const kept = looks[kind];
  if (kept && now - kept.at < LOOK_FRESH_MS) return kept.promise;
  // each part ends with a line of its own; printf, because ps lists this command too and the line must not stand in it
  const command = `ps -eo pid=,ppid=,etimes=,args= -ww; printf '=== %s\\n' cwd; ls -l /proc/[0-9]*/cwd 2>/dev/null; printf '=== %s\\n' units; `
    + `systemctl is-active ${DOWNLOAD_UNITS.join(' ')} 2>/dev/null; printf '=== %s\\n' end`;
  const run = deps.ssh || ((host, cmd) => new Promise((resolve, reject) => {
    execFile('ssh', ['-n', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5', host, cmd], { timeout: 15000, maxBuffer: 4 * 1024 * 1024, encoding: 'utf-8' },
      (e, stdout) => (e ? reject(new Error('no answer')) : resolve(stdout)));
  }));
  const promise = Promise.resolve().then(() => run(c.host, command)).then((text) => {
    const part = {};
    let name = 'ps';
    String(text).split('\n').forEach((l) => {
      const m = /^=== (cwd|units|end)$/.exec(l);
      if (m) { [, name] = m; part[name] = part[name] || []; } else (part[name] = part[name] || []).push(l);
    });
    const cwd = new Map((part.cwd || []).map((l) => /\/proc\/(\d+)\/cwd -> (.*)$/.exec(l)).filter(Boolean).map((m) => [Number(m[1]), m[2]]));
    const units = (part.units || []).map((l) => l.trim()).filter(Boolean);
    const out = {
      procs: (part.ps || []).map((l) => /^\s*(\d+)\s+(\d+)\s+(\d+)\s+(.*)$/.exec(l)).filter(Boolean)
        .map((m) => ({ pid: Number(m[1]), ppid: Number(m[2]), args: m[4].trim().split(/\s+/), cwd: cwd.get(Number(m[1])) || null, startedAt: now - Number(m[3]) * 1000 })),
      downloading: units.some((u) => u === 'active' || u === 'activating'),
    };
    // a part that failed is not "nothing runs"
    if (!part.end || !out.procs.length || !cwd.size || units.length !== DOWNLOAD_UNITS.length) throw new Error('an answer that is not whole');
    return out;
  });
  promise.catch(() => { if (looks[kind] && looks[kind].promise === promise) delete looks[kind]; });   // a failure is asked again
  looks[kind] = { at: now, promise };
  return promise;
}

const plainId = (id) => String(id || '').replace(/-\d{8,}\w*$/, '').replace(/-/g, ' ');
const laneName = (type, id) => `${type === 'hyperopt' ? 'Hyperopt' : 'Backtest'}: ${plainId(id)}`;

// deps: {root, jobs, workers, services, council (sessions), guide, procs, ssh, now, waitMs}; a module that is not there
// at all (null) is a source this server does not have, one that throws is a source that did not answer.
async function collect(deps) {
  const now = deps.now || Date.now;
  const running = []; const queued = []; const unsure = [];
  const known = new Set();
  const add = (what, where, since, byHand = false) => running.push({ what, where: PLACE[where], since: iso(since), byHand });
  let procs = null;                                             // this server's, read once
  const ask = async (name, fn) => { try { return await fn(); } catch (e) { unsure.push(name); return null; } };

  await ask('the programs on this server', () => { procs = (deps.procs || localProcesses)(); });
  // --- the schedule
  let next = null; let schedule = null;
  const scripts = { cpu: [], gpu: [] };   // what the known runs on a worker are called there
  const s = deps.jobs ? await ask('the schedule', () => deps.jobs.status()) : null;
  if (s) {
    schedule = s.mode;
    if (s.current) { add(s.current.name, 'here', s.current.startedAt); if (s.current.pid) known.add(s.current.pid); }
    if (s.stopping) { add(`${s.stopping.name} (being stopped)`, 'here', s.stopping.at); known.add(s.stopping.pid); }
    if (s.lock) {
      known.add(s.lock.pid);
      if (!s.current || (s.lock.key && s.lock.key !== s.current.key)) {
        // a script that is no job of the schedule has no name there: its own, from its command line
        const p = list(procs).find((x) => x.pid === s.lock.pid);
        add((s.lock.key ? null : p && programOf(p.args)) || String(s.lock.script || 'A pipeline job').replace(/^.*\//, '').replace(/\.py$/, ''), 'here', s.lock.since || null, true);
      }
    }
    // due since a moment ago: the schedule's next look, within ten seconds, queues it
    list(s.due).forEach((what) => queued.push({ what, where: PLACE.here }));
    list(s.queue).forEach((q) => queued.push({ what: q.name || q.key, where: PLACE.here }));
    if (s.remote) {
      const job = (key) => list(deps.jobs.JOBS).find((j) => j.key === key);
      if (s.remote.current) { add(s.remote.current.name, 'cpu', s.remote.current.startedAt); const j = job(s.remote.current.key); if (j) scripts.cpu.push(j.script.replace(/\.py$/, '')); }
      list(s.remote.queue).forEach((q) => queued.push({ what: q.name || q.key, where: PLACE.cpu }));
    }
    const starts = [...list(s.jobs).filter((j) => Number.isFinite(j.nextAt)).map((j) => ({ what: j.group === 'lottery' ? 'the lottery predictions' : j.name, at: j.nextAt })),
      ...list(s.retries).filter((r) => Number.isFinite(r.at)).map((r) => ({ what: `${r.name} (again)`, at: r.at }))].filter((x) => x.at > now()).sort((a, b) => a.at - b.at);
    if (schedule === 'on' && starts.length) next = { what: starts[0].what, at: iso(starts[0].at) };
  }

  // --- the worker lanes
  const kinds = [];
  if (deps.workers) {
    // a settings file that does not read is not "no workers"
    if (deps.workers.configProblem && deps.workers.configProblem()) unsure.push('the settings of the workers');
    for (const kind of ['cpu', 'gpu']) {
      // eslint-disable-next-line no-await-in-loop
      const l = await ask(`the queue of ${PLACE[kind]}`, () => deps.workers.lane(kind).backtestState());
      if (l && l.current) {
        add(laneName(l.current.type, l.current.id), l.current.local ? 'here' : kind, l.current.startedAt || null);
        if (l.current.local) { if (l.current.pid) known.add(l.current.pid); } else scripts[kind].push(l.current.type === 'hyperopt' ? /^Hyperopt/ : 'RunBacktest');
      }
      list(l && l.queued).forEach((id) => queued.push({ what: plainId(id), where: PLACE[kind] }));
      const c = await ask(`the settings of ${PLACE[kind]}`, () => deps.workers.configOf(kind));   // eslint-disable-line no-await-in-loop
      if (c) kinds.push([kind, c]);
    }
  }

  // --- the machines themselves, both at once
  const waitMs = deps.waitMs || LOOK_WAIT_MS;
  await Promise.all(kinds.map(async ([kind, c]) => {
    try {
      if (kind === 'cpu' && c.iloEnv) {
        // the kept reading while it is recent, else a new one: an old "off" says nothing about now
        let p = await within(deps.workers.powerStatus({ waitMs }), waitMs);
        if (!p || !p.readAt || now() - p.readAt > POWER_STALE_MS) p = await within(deps.workers.powerStatus({}, { fresh: true }), waitMs);
        if (p && p.power === 'off') return;                      // switched off: nothing can run there
      }
      const seen = await within(look(kind, c, deps), waitMs);
      const inDir = under(c.dir);
      const mine = (p) => isPython(p.args[0]) && (inDir(p.cwd) || p.args.some(inDir));
      outermost(seen.procs, mine).forEach((p) => {
        const name = programOf(p.args) || 'A Python program';
        if (!scripts[kind].some((x) => (x instanceof RegExp ? x.test(name) : x === name))) add(name, kind, p.startedAt, true);
      });
      if (seen.downloading) add('A language model download', kind, null);
    } catch (e) {
      unsure.push(PLACE[kind]);
    }
  }));

  // --- programs of this checkout on this server that nothing above started
  if (procs) await ask('the services', async () => {
    const svc = deps.services ? await within(deps.services.status(), waitMs) : [];
    list(svc).forEach((x) => { if (x.pid) known.add(x.pid); });
  });
  if (procs) {
    const root = path.resolve(deps.root);
    const local = deps.workers && deps.workers.localConfig ? deps.workers.localConfig().dir : null;
    const inRoot = under(root);
    const inLocal = local ? under(path.resolve(local)) : () => false;
    const beside = (p) => String(p || '').startsWith(`${root}_`);        // the development folder
    const where = (p, test) => test(p.cwd) || p.args.slice(1).some(test);
    // the supervised services' own programs: one adopted after a restart is known by no pid
    const service = (p) => list(deps.services && deps.services.SERVICES).some((x) => x.cwd && path.resolve(x.cwd) === p.cwd && list(x.args)[0] && p.args.includes(x.args[0]));
    const editor = (p) => p.args.some((x) => x.includes('/.vscode-server/'));   // an editor's language server, no run
    const mine = (p) => isPython(p.args[0]) && !service(p) && !editor(p) && (where(p, inRoot) || where(p, inLocal) || where(p, beside));
    // the schedule's job in its first seconds, before its pid is known
    const starting = s && s.current && !s.current.pid ? list(deps.jobs.JOBS).filter((j) => j.key === s.current.key).map((j) => j.script.replace(/\.py$/, '')) : [];
    outermost(procs, mine, known).forEach((p) => {
      const name = programOf(p.args) || 'A Python program';
      const other = !where(p, inRoot) && !where(p, inLocal);
      if (!starting.includes(name)) add(other ? `${name} (development folder)` : name, 'here', p.startedAt, true);
    });
  }

  // --- a language model that is being waited for
  if (deps.council) {
    const turns = await ask('the Council', () => deps.council.pendingTurns());
    const open = list(turns).filter((t) => { const at = Date.parse(t.asked); return !Number.isFinite(at) || now() - at < COUNCIL_MAX_MS; });
    if (open.length) add(open.length === 1 ? 'A Council question' : `${open.length} Council questions`, 'models', Math.min(...open.map((t) => Date.parse(t.asked)).filter(Number.isFinite)));
  }
  if (deps.guide) {
    const a = await ask('the question to a local model', () => deps.guide.askView(deps.root));
    if (a && ['waking', 'asking'].includes(a.status)) add('A question to a local model', 'cpu', a.startedAt);
  }

  return { state: running.length ? 'busy' : queued.length ? 'waiting' : unsure.length ? 'unknown' : 'idle',
    running, queued, unsure, schedule, next, checkedAt: iso(now()) };
}

module.exports = { collect, outermost, programOf, localProcesses, _internals: { reset: () => { Object.keys(looks).forEach((k) => delete looks[k]); }, DOWNLOAD_UNITS } };
