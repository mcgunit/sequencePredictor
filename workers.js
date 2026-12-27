'use strict';
// The worker machines (8-10 Nov 2026; docs/operations.md, The workers). This server stays the only writer of
// data/: for each backtest it runs worker/remote-backtest.sh, which copies the code and the training data to the
// worker, runs RunBacktest.py there over ssh and copies the backtest's record back (progress every 15 s, then the
// result). Two lanes, each its own queue beside the scheduler's (jobs.js): a worker run takes no process.lock and
// leaves this server's CPU and GPU alone, so it neither waits for the scheduled jobs nor has to end before the next one.
//
//   gpu  the RTX 2080 Ti machine, an LXC that is always on and shared with other services: the deep-learning rows.
//   cpu  the HP DL360 (24 threads, 148 GB; about half this server's speed, measured 10 Nov 2026): the statistical and
//        boosting rows. Power hungry, so off unless there is work: a run switches it on through its iLO when it does
//        not answer (worker/power.sh), and the machine switches itself off after its idle minutes without a backtest,
//        a council request or a login (worker/idle-shutdown.sh, on the machine; only a boot the worker marked). The
//        Jobs & services page shows it and switches it on or off by hand (install below).
//
// One run at a time per lane; a run survives a server restart (setsid, adopted on start, as the scheduler's jobs).
// Stop sends SIGTERM to the script alone, which stops the remote run so it writes "stopped".
//
// The addresses live in config/workers.json (gitignored; never in the repository), for example
//   {"gpu": {"host": "root@<address>", "gpuMemoryMb": 6144},
//    "cpu": {"host": "root@<address>", "iloEnv": "/root/.config/sequencePredictor/ilo.env", "idleMinutes": 10}}
// "dir" (/opt/sequencePredictor-worker) and "python" (<dir>/venv/bin/python) are optional; "enabled": false switches
// a lane off. "localDir" (cpu, /opt/sequencePredictor-worker-local) is where a hyperopt runs on this server when the
// DL360 does not come up (the fallback, 12 Nov 2026), with this server's python3, niced. Without a gpu entry the deep-learning rows cannot be backtested; without a cpu entry the other rows run
// in the scheduler's queue on this server, as before.
const fs = require('fs');
const path = require('path');
const { spawn, execFile } = require('child_process');
const config = require('./config');

const ROOT = __dirname;
// the folders, set once (test/workers.test.js points them at a temporary folder)
let CONFIG_DIR, CONFIG_FILE, DISABLE_FILE, RUN_DIR, LOG_DIR, SCRIPT, POWER_SCRIPT, HYPEROPT_SCRIPT;
function useDirs(configDir = config.CONFIG_DIR, logDir = path.join(ROOT, 'log'), script = path.join(ROOT, 'worker', 'remote-backtest.sh'),
  powerScript = path.join(ROOT, 'worker', 'power.sh'), hyperoptScript = path.join(ROOT, 'worker', 'remote-hyperopt.sh')) {
  CONFIG_DIR = configDir;
  CONFIG_FILE = path.join(configDir, 'workers.json');
  DISABLE_FILE = path.join(configDir, 'scheduler.disabled');   // the scheduler's kill switch stops the workers too
  RUN_DIR = path.join(configDir, 'runs');
  LOG_DIR = logDir;
  SCRIPT = script;
  POWER_SCRIPT = powerScript;
  HYPEROPT_SCRIPT = hyperoptScript;
  Object.values(LANES || {}).forEach((l) => { l.state = null; });
}
let LANES = null;
const TICK_MS = 10 * 1000;
const PID_WAIT_MS = 30 * 1000;
const GONE_GRACE_MS = 5 * 1000;
const HISTORY_KEPT = 40;
const LOG_MAX_BYTES = 10 * 1024 * 1024;
const POWER_FRESH_MS = 30 * 1000;
const DEFAULT_DIR = '/opt/sequencePredictor-worker';
const DEFAULT_LOCAL_DIR = '/opt/sequencePredictor-worker-local';
const DEFAULT_MODEL_DIR = '/mnt/SharedData/llm_models';
const DEFAULT_CPU_MODEL_DIR = '/mnt/shared/llm_models';
// worker/remote-hyperopt.sh's exit code when the DL360 did not come up (or could not be copied to) before the tuner
// ran there: the hyperopt then runs on this server (the fallback, 12 Nov 2026)
const NOT_STARTED = 75;
const safePath = (v) => typeof v === 'string' && /^\/[A-Za-z0-9_./-]{1,200}$/.test(v);

const KINDS = {
  gpu: {
    word: 'GPU worker', stateFile: 'workers-state.json', log: 'backtest-gpu.log',
    // a quarter of an hour to start (copy, TensorFlow, CUDA) and a quarter of an hour a draw (one retrain capped at
    // 240 s, its learning check, the fresh child) - 3 draws 1 h, 30 draws 7 h 45 min
    budget: (days) => 15 * 60 + Math.max(1, Number(days) || 1) * 15 * 60,
    // modelDir (14 Dec 2026): where the language models' files are kept, the share as this machine mounts it (llmManager.js)
    settings: (g) => ({ gpuMemoryMb: Number.isInteger(g.gpuMemoryMb) && g.gpuMemoryMb >= 512 && g.gpuMemoryMb <= 65536 ? g.gpuMemoryMb : 6144,
      modelDir: safePath(g.modelDir) ? g.modelDir : DEFAULT_MODEL_DIR }),
    remoteEnv: (c) => `CUDA_VISIBLE_DEVICES=0 TF_FORCE_GPU_ALLOW_GROWTH=false SP_GPU_MEMORY_MB=${c.gpuMemoryMb}`,
  },
  cpu: {
    word: 'CPU worker', stateFile: 'workers-cpu-state.json', log: 'backtest-cpu.log',
    // the statistical and boosting rows: no schedule to end before; 12 h at most (the DL360 is about half this
    // server's speed: a 90-draw boosting backtest takes about an hour here)
    budget: () => 12 * 3600,
    settings: (g) => ({
      iloEnv: safePath(g.iloEnv) ? g.iloEnv : null,
      idleMinutes: Number.isInteger(g.idleMinutes) && g.idleMinutes >= 5 && g.idleMinutes <= 240 ? g.idleMinutes : 10,
      localDir: safePath(g.localDir) ? g.localDir : DEFAULT_LOCAL_DIR,
      // llmUrl (14 Dec 2026): the llama.cpp router that answers for a language model (llmManager.js); without it,
      // port 8096 on this machine
      llmUrl: typeof g.llmUrl === 'string' && /^https?:\/\/[A-Za-z0-9.-]{1,100}(:\d{2,5})?$/.test(g.llmUrl) ? g.llmUrl : null,
      // guideUrl (14 Dec 2026): a second llama.cpp router on the same machine, of a newer build, for the models the
      // row council's build cannot load; without it, port 8097 on this host
      guideUrl: typeof g.guideUrl === 'string' && /^https?:\/\/[A-Za-z0-9.-]{1,100}(:\d{2,5})?$/.test(g.guideUrl) ? g.guideUrl : null,
      // modelDir (15 Dec 2026): the language models' folder on the share as this machine mounts it; the guide router's
      // list (llama-guide.ini in that folder) names its files by this path
      modelDir: safePath(g.modelDir) ? g.modelDir : DEFAULT_CPU_MODEL_DIR,
    }),
    remoteEnv: () => 'CUDA_VISIBLE_DEVICES=-1',
  },
};

// A lane's settings, or null when it is not set up (no file, unreadable, no host, "enabled": false).
function configOf(kind, file) {
  let raw;
  try { raw = JSON.parse(fs.readFileSync(file || CONFIG_FILE, 'utf-8')); } catch (e) { return null; }
  const g = raw && typeof raw[kind] === 'object' && raw[kind] ? raw[kind] : null;
  if (!g || !KINDS[kind] || g.enabled === false || typeof g.host !== 'string' || !/^[A-Za-z0-9_.@-]{1,120}$/.test(g.host)) return null;
  const dir = safePath(g.dir) ? g.dir : DEFAULT_DIR;
  return { kind, host: g.host, dir, python: safePath(g.python) ? g.python : `${dir}/venv/bin/python`, ...KINDS[kind].settings(g) };
}

// Whether the settings file is there but says nothing usable: it does not parse, or a machine that is not switched off
// in it ("enabled": false) is not accepted. configOf answers null then, which alone reads as "not set up".
function configProblem(file) {
  let text;
  try { text = fs.readFileSync(file || CONFIG_FILE, 'utf-8'); } catch (e) { return e.code !== 'ENOENT'; }
  let raw;
  try { raw = JSON.parse(text); } catch (e) { return true; }
  return Object.keys(KINDS).some((kind) => raw && raw[kind] && raw[kind].enabled !== false && !configOf(kind, file));
}

// This server as the CPU lane's fallback for a hyperopt (WORKER_HOST=local in worker/remote-hyperopt.sh): its own
// folder, this server's python3, no iLO. Also used when no cpu lane is set up at all.
function localConfig(file) {
  const c = configOf('cpu', file);
  return { kind: 'cpu', host: 'local', dir: c ? c.localDir : DEFAULT_LOCAL_DIR, python: 'python3', iloEnv: null, idleMinutes: 10, local: true };
}

function log(text) {
  const line = `${new Date().toISOString()} [workers] ${text}`;
  try { fs.mkdirSync(LOG_DIR, { recursive: true }); fs.appendFileSync(path.join(LOG_DIR, 'scheduler.log'), `${line}\n`); } catch (e) { /* a convenience */ }
  console.log(line);
}

// What the administrator is told in the app (notifications.js, 16 Nov 2026). Raised only when these lanes work in the
// server's own config folder: a test that points them at a temporary folder (useDirs) raises nothing unless it sets
// its own notifier. Never throws - a note is a convenience, the lane's record is what counts.
const WORKERS_LINK = { href: '/admin/backtests', label: 'Backtests' };
let notifier = null;
function notify(note) {
  try {
    if (notifier) return notifier(note);
    if (CONFIG_DIR !== config.CONFIG_DIR) return null;
    return require('./notifications').raise(note);
  } catch (e) {
    log(`could not raise a notification (${note && note.title}): ${e.message}`);
    return null;
  }
}
function alive(pid, runId) {
  if (!pid) return false;
  try { return fs.readFileSync(`/proc/${pid}/cmdline`, 'utf-8').includes(runId); } catch (e) { return false; }
}
const exitCodeFrom = (text) => (/^-?\d+$/.test(String(text).trim()) ? Number(String(text).trim()) : null);
const shellQuote = (v) => `'${String(v).replace(/'/g, "'\\''")}'`;
const EMPTY = { version: 1, queue: [], current: null, history: [] };
const baseEnv = () => ({
  PATH: process.env.PATH || '/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin',
  HOME: process.env.HOME || '/root', LANG: process.env.LANG || 'C.UTF-8', TZ: process.env.TZ || 'UTC',
});
const scriptEnv = (c) => ({
  ...baseEnv(), WORKER_HOST: c.host, WORKER_DIR: c.dir, WORKER_PYTHON: c.python, WORKER_REMOTE_ENV: KINDS[c.kind].remoteEnv(c),
  ...(c.iloEnv && !c.local ? { WORKER_ILO_ENV: c.iloEnv, WORKER_IDLE_MINUTES: String(c.idleMinutes) } : {}),
});

// --- one lane: its queue and its run ----------------------------------------------------------------------------------
function makeLane(kind) {
  const K = KINDS[kind];
  const lane = { kind, state: null };
  const file = () => path.join(CONFIG_DIR, K.stateFile);
  const ensure = () => {
    if (!lane.state) {
      try {
        const parsed = JSON.parse(fs.readFileSync(file(), 'utf-8'));
        lane.state = { ...EMPTY, ...(parsed && typeof parsed === 'object' ? parsed : {}) };
      } catch (e) { lane.state = JSON.parse(JSON.stringify(EMPTY)); }
    }
    return lane.state;
  };
  const save = () => {
    try {
      fs.mkdirSync(CONFIG_DIR, { recursive: true, mode: 0o700 });
      fs.writeFileSync(`${file()}.tmp`, JSON.stringify(lane.state, null, 2), { mode: 0o600 });
      fs.renameSync(`${file()}.tmp`, file());
    } catch (e) { log(`could not write ${K.stateFile}: ${e.message}`); }
  };
  const record = (entry) => {
    const s = ensure();
    s.history.unshift(entry);
    s.history = s.history.slice(0, HISTORY_KEPT);
    save();
  };
  lane.config = () => configOf(kind);

  lane.launch = (entry, c, { spawnFn = spawn } = {}) => {
    const s = ensure();
    fs.mkdirSync(LOG_DIR, { recursive: true });
    fs.mkdirSync(RUN_DIR, { recursive: true, mode: 0o700 });
    // a hyperopt (hyperopts.js, since 11 Nov 2026) has its own log per run and its own script; a backtest the lane's
    const hyper = entry.type === 'hyperopt';
    const what = hyper ? 'hyperopt' : 'backtest';
    const logFile = hyper ? path.join(LOG_DIR, 'hyperopts', `${entry.id}.log`) : path.join(LOG_DIR, K.log);
    if (hyper) fs.mkdirSync(path.dirname(logFile), { recursive: true });
    try { if (fs.statSync(logFile).size > LOG_MAX_BYTES) fs.renameSync(logFile, `${logFile}.1`); } catch (e) { /* none yet */ }
    const runId = `${kind}-${what}-${new Date().toISOString().replace(/[:.]/g, '-')}`;
    const pidFile = path.join(RUN_DIR, `${runId}.pid`);
    const exitFile = path.join(RUN_DIR, `${runId}.exit`);
    const budget = hyper ? entry.budget : K.budget(entry.days);
    const extra = hyper ? (entry.args || []).map(shellQuote).join(' ') : '';
    // the wrapper publishes the script's PID (not its own: Stop signals the script alone, see worker/remote-backtest.sh)
    const script = [
      `cd ${shellQuote(ROOT)} || exit 97`,
      `printf '=== ${kind} worker: ${what} %s started %s UTC ===\n' ${shellQuote(entry.id)} "$(date -u '+%F %T')" >> ${shellQuote(logFile)}`,
      `bash ${shellQuote(hyper ? HYPEROPT_SCRIPT : SCRIPT)} ${shellQuote(entry.id)} ${shellQuote(budget)} ${shellQuote(runId)} ${extra} >> ${shellQuote(logFile)} 2>&1 &`,
      `echo $! > ${shellQuote(pidFile)}`,
      'wait $!',
      'status=$?',
      `printf '=== ${kind} worker: ${what} %s finished status=%s ===\n' ${shellQuote(entry.id)} "$status" >> ${shellQuote(logFile)}`,
      `echo "$status" > ${shellQuote(exitFile)}`,
      `rm -f ${shellQuote(pidFile)}`,
    ].join('\n');
    try {
      const child = spawnFn('setsid', ['--fork', 'bash', '-c', script], { cwd: ROOT, env: scriptEnv(c), stdio: 'ignore', detached: true });
      if (child && child.unref) child.unref();
      if (child && child.on) child.on('error', (e) => log(`could not launch the ${what} ${entry.id}: ${e.message}`));
    } catch (e) {
      log(`could not launch the ${what} ${entry.id}: ${e.message}`);
      record({ id: entry.id, at: Date.now(), finishedAt: Date.now(), exit: null, note: `launch failed: ${e.message}` });
      return;
    }
    s.current = { id: entry.id, type: what, runId, by: entry.by, days: entry.days, budget, host: c.host, startedAt: Date.now(), pid: null, pidFile, exitFile, logFile,
      ...(hyper ? { args: entry.args, local: Boolean(c.local) } : {}) };
    save();
    log(`started the ${what} ${entry.id} on ${c.local ? 'this server (the CPU lane\'s fallback)' : `the ${K.word} ${c.host}`} (budget ${Math.round(budget / 60)} min)`);
  };

  const finish = (exit, note, endedAt) => {
    const s = ensure();
    const run = s.current;
    if (!run) return;
    const ended = endedAt || Date.now();
    s.current = null;
    // a hyperopt the DL360 never started (it did not come up): first in the queue again, to run on this server
    const moved = kind === 'cpu' && run.type === 'hyperopt' && exit === NOT_STARTED && !run.local;
    if (moved) s.queue.unshift({ id: run.id, by: run.by, days: run.days, queuedAt: Date.now(), type: 'hyperopt', budget: run.budget, args: run.args, local: true });
    record({ id: run.id, type: run.type || 'backtest', runId: run.runId, host: run.host, at: run.startedAt, finishedAt: ended, seconds: Math.round((ended - run.startedAt) / 1000), exit,
      note: moved ? 'the DL360 did not come up: moved to this server' : note || null });
    log(`the ${run.type || 'backtest'} ${run.id} on ${run.local ? 'this server' : `the ${K.word}`} finished${exit === null ? ` (${note || 'outcome unknown'})` : ` with exit code ${exit}`}${moved ? ' - the DL360 did not come up: it runs on this server next' : ''}`);
    [run.pidFile, run.exitFile].forEach((f) => { try { fs.unlinkSync(f); } catch (e) { /* gone */ } });
    // the administrator is told when the DL360 did not come up for the work (16 Nov 2026); the work's own outcome is
    // on its page. After any work there, a later look checks that it switched itself off.
    if (kind === 'cpu' && !run.local) {
      if (exit === NOT_STARTED) {
        notify({ kind: 'worker-fallback', level: 'warning',
          title: moved ? `The DL360 did not come up: the hyperopt ${run.id} runs on this server` : `The DL360 did not come up: the ${run.type || 'backtest'} ${run.id} did not run`,
          body: moved ? 'It is first in the queue again and runs on this server, which is slower.' : 'Nothing was started. Start it again once the DL360 answers.',
          link: run.type === 'hyperopt' ? { href: '/admin/hyperopts', label: 'Hyperopts' } : WORKERS_LINK, dedupe: `worker-fallback:${run.id}` });
      }
      watchOff(ended);
    }
  };

  lane.poll = () => {
    const s = ensure();
    const run = s.current;
    if (!run) return;
    let exit = null;
    let endedAt = null;
    try {
      exit = exitCodeFrom(fs.readFileSync(run.exitFile, 'utf-8'));
      if (exit !== null) endedAt = fs.statSync(run.exitFile).mtimeMs;
    } catch (e) { /* running */ }
    if (exit !== null) return finish(exit, null, endedAt);
    if (!run.pid) {
      try { run.pid = Number(String(fs.readFileSync(run.pidFile, 'utf-8')).trim()) || null; if (run.pid) save(); } catch (e) { /* not yet */ }
      if (!run.pid && Date.now() - run.startedAt > PID_WAIT_MS) return finish(null, 'the run never reported a PID - launch failed');
      return;
    }
    // the script's command line carries the run id as its third argument. The wrapper writes the exit code a moment
    // after the script ends, so a gone script gets a few seconds before it counts as killed.
    if (alive(run.pid, run.runId)) { run.goneAt = null; return; }
    if (!run.goneAt) { run.goneAt = Date.now(); return; }
    if (Date.now() - run.goneAt >= GONE_GRACE_MS) finish(null, 'the run disappeared without writing an exit code (killed?)');
  };

  lane.startNext = (deps = {}) => {
    const s = ensure();
    if (s.current || !s.queue.length || fs.existsSync(DISABLE_FILE)) return;
    // a hyperopt marked local (the DL360 did not come up, or no cpu lane is set up) runs on this server
    const c = s.queue[0].local ? (deps.localConfig || localConfig)() : (deps.config || lane.config)();
    if (!c) return;
    const entry = s.queue.shift();
    save();
    lane.launch(entry, c, deps);
  };

  // deps.hyperopt = {budget, args, local} queues a hyperopt (hyperopts.js) instead of a backtest: same queue, one at a
  // time; local (the cpu lane without a DL360 set up) runs it on this server
  lane.queue = (id, by, days, deps = {}) => {
    const s = ensure();
    const hyper = deps.hyperopt || null;
    const Word = hyper ? 'Hyperopt' : 'Backtest';
    if (!(hyper && hyper.local) && !(deps.config || lane.config)()) return { ok: false, status: 503, message: `no ${K.word} is set up (config/workers.json)` };
    if (fs.existsSync(DISABLE_FILE)) return { ok: false, status: 409, message: 'the schedule is disabled - remove config/scheduler.disabled first' };
    if (s.queue.some((q) => q.id === id) || (s.current && s.current.id === id)) return { ok: false, status: 409, message: `that ${Word.toLowerCase()} is already queued` };
    s.queue.push({ id, by: String(by || 'admin').slice(0, 64), days, queuedAt: Date.now(),
      ...(hyper ? { type: 'hyperopt', budget: hyper.budget, args: hyper.args, ...(hyper.local ? { local: true } : {}) } : {}) });
    save();
    log(`queued the ${Word.toLowerCase()} ${id} for the ${K.word} (started by hand (${by}))`);
    lane.startNext(deps);
    const started = Boolean(s.current && s.current.id === id);
    const place = s.queue.findIndex((q) => q.id === id) + 1;
    return { ok: true, status: 200, started, place,
      message: started ? `${Word} started on the ${K.word}` : `${Word} queued for the ${K.word}${place ? ` (number ${place})` : ''}: it starts when the one before it ends` };
  };

  lane.cancel = (id, by) => {
    const s = ensure();
    const before = s.queue.length;
    s.queue = s.queue.filter((q) => q.id !== id);
    if (before === s.queue.length) return { ok: false, status: 409, message: 'that run is not in the queue' };
    save();
    log(`${id} removed from the ${K.word}'s queue by ${by}`);
    return { ok: true, status: 200, message: 'Removed from the queue' };
  };

  lane.stopRun = (runId, by, { kill = (pid, signal) => process.kill(pid, signal), isAlive = alive } = {}) => {
    const run = ensure().current;
    const what = run && run.type === 'hyperopt' ? 'hyperopt' : 'backtest';
    if (!run || run.runId !== String(runId || '')) return { ok: false, status: 409, message: 'that run is no longer running' };
    if (!run.pid) return { ok: false, status: 409, message: `that ${what} has not reported its PID yet` };
    if (!isAlive(run.pid, run.runId)) return { ok: false, status: 409, message: `that ${what} is already gone - the page will catch up in a moment` };
    try {
      kill(run.pid, 'SIGTERM');   // the script alone: it stops the remote run itself (worker/remote-backtest.sh, remote-hyperopt.sh)
      log(`the ${what} ${run.id} stopped by ${by}`);
      return { ok: true, status: 200, message: `${what === 'hyperopt' ? 'Hyperopt' : 'Backtest'} stopping` };
    } catch (e) {
      return { ok: false, status: 500, message: `could not stop it: ${e.message}` };
    }
  };

  // What backtests.js reads, in the scheduler's shape (backtestState): the running one, the queued ids, the worker.
  lane.backtestState = () => {
    const s = ensure();
    const c = lane.config();
    return {
      current: s.current ? { id: s.current.id, runId: s.current.runId, type: s.current.type || 'backtest', ...(s.current.local ? { local: true } : {}),
        startedAt: s.current.startedAt || null, pid: s.current.pid || null } : null,
      queued: s.queue.map((q) => q.id),
      configured: Boolean(c), host: c ? c.host.replace(/^.*@/, '') : null,
      disabled: fs.existsSync(DISABLE_FILE),
      lastFinishedAt: s.history.length ? s.history[0].finishedAt || null : null,
    };
  };

  lane.adopt = () => {
    lane.state = null;
    const s = ensure();
    const run = s.current;
    if (!run) return;
    let pid = run.pid;
    if (!pid) { try { pid = Number(String(fs.readFileSync(run.pidFile, 'utf-8')).trim()) || null; } catch (e) { /* none */ } run.pid = pid; }
    if (alive(pid, run.runId)) { log(`adopted the ${run.type || 'backtest'} ${run.id} on the ${K.word} (pid ${pid}) - it survived the restart`); return; }
    run.goneAt = null;   // poll reads an exit code written while the server was down; else it was lost with it
    lane.poll();
    if (s.current) finish(null, 'the server was restarted and the run was gone when it came back');
  };
  return lane;
}
LANES = { gpu: makeLane('gpu'), cpu: makeLane('cpu') };
useDirs();
const lane = (kind) => LANES[kind] || null;

// --- the CPU worker's power (worker/power.sh) ------------------------------------------------------------------------
// The Sunday controls the schedule runs on the DL360 (jobs.js remoteBusy, since 11 Nov 2026), or null.
function controlsBusy(deps = {}) {
  try { return (deps.controlsBusy || require('./jobs').remoteBusy)(); } catch (e) { return null; }
}
let power = { at: 0, value: null, error: null, pending: null };
let powerAction = null;   // {action, by, at} while a switch-on waits for the machine
function runPower(args, c, timeoutMs, { execFn = execFile } = {}) {
  return new Promise((resolve) => {
    execFn('bash', [POWER_SCRIPT, ...args], { cwd: ROOT, env: scriptEnv(c), timeout: timeoutMs, encoding: 'utf-8' },
      (error, stdout, stderr) => resolve({ error, stdout: String(stdout || ''), stderr: String(stderr || '') }));
  });
}
// The DL360's state for the page, read at most every 30 s (an IPMI call and an ssh call): null when no cpu lane.
// fresh (8 Dec 2026): wait for a new reading instead of answering with the last one - the look at whether it switched
// itself off judged a reading the page had asked for five hours earlier, and reported a machine that was off as on.
async function powerStatus(deps = {}, { fresh = false } = {}) {
  const c = configOf('cpu');
  if (!c) return null;
  if (!c.iloEnv) return { configured: true, host: c.host.replace(/^.*@/, ''), power: 'unknown', reachable: null, note: 'no iLO settings (iloEnv): it is never switched on or off by this server' };
  if ((fresh || Date.now() - power.at > POWER_FRESH_MS) && !power.pending) {
    power.pending = runPower(['status'], c, 45 * 1000, deps).then((r) => {
      let value = null;
      try { value = JSON.parse(r.stdout.trim().split('\n').pop()); } catch (e) { value = null; }
      power = { at: Date.now(), value, error: value ? null : (r.stderr || (r.error && r.error.message) || 'no answer').slice(0, 200), pending: null };
    });
  }
  if (fresh && power.pending) await power.pending;   // the script answers or is ended after 45 s
  else if (!power.value && power.pending) await Promise.race([power.pending, new Promise((r) => setTimeout(r, deps.waitMs ?? 8000))]);
  const v = power.value || {};
  const cpu = LANES.cpu.backtestState();
  return {
    configured: true, host: c.host.replace(/^.*@/, ''), idleMinutes: c.idleMinutes,
    power: v.power || 'unknown', reachable: v.reachable ?? null, woken: Boolean(v.woken),
    wokenAt: v.wokenAt ? v.wokenAt * 1000 : null, lastBusy: v.lastBusy ? v.lastBusy * 1000 : null,
    readAt: power.at || null, error: power.error, switching: powerAction,
    running: cpu.current ? cpu.current.id : null, queued: cpu.queued.length,
    control: controlsBusy(deps),
  };
}

// Switch on by hand: the same wake as a backtest's (the boot is marked, so it switches itself off when idle).
function powerOn(by, deps = {}) {
  const c = configOf('cpu');
  if (!c || !c.iloEnv) return { ok: false, status: 503, message: 'no CPU worker with iLO settings is set up (config/workers.json)' };
  if (powerAction) return { ok: false, status: 409, message: `already ${powerAction.action === 'on' ? 'switching on' : 'switching off'} (since ${new Date(powerAction.at).toISOString().slice(11, 16)} UTC)` };
  powerAction = { action: 'on', by, at: Date.now() };
  log(`the CPU worker switched on by ${by}`);
  runPower(['wake'], c, 20 * 60 * 1000, deps).then((r) => {
    const failed = r.error ? (r.stderr.trim().split('\n').pop() || r.error.message) : null;
    log(failed ? `switching the CPU worker on failed: ${failed}` : 'the CPU worker is up');
    if (failed) {
      notify({ kind: 'worker-power', level: 'error', title: 'The DL360 did not come up', body: [`Switched on by ${by}; the wake ended with: ${failed}`],
        link: WORKERS_LINK, dedupe: 'worker-power:on', dedupeMs: 3600 * 1000 });
    } else watchOff();
    powerAction = null;
    power.at = 0;
  });
  return { ok: true, status: 200, message: `Switching the DL360 on: it takes 5 to 10 minutes, and it switches itself off after ${c.idleMinutes} idle minutes` };
}

// Switch it on for work this server does over the network (a language model's answer, backtestGuide.js, 14 Dec 2026)
// and wait until it answers: {ok, message}. The same marked wake, so it switches itself off when idle again.
async function wake(by, deps = {}) {
  const c = configOf('cpu');
  if (!c) return { ok: false, message: 'no CPU worker is set up (config/workers.json)' };
  if (!c.iloEnv) return { ok: true, message: 'no iLO settings: taken as on' };
  log(`the CPU worker woken for ${by}`);
  const r = await runPower(['wake'], c, 20 * 60 * 1000, deps);
  power.at = 0;
  if (r.error) return { ok: false, message: (r.stderr.trim().split('\n').pop() || r.error.message).slice(0, 300) };
  watchOff();
  return { ok: true, message: 'up' };
}
// Work is going on there that the machine's idle-off cannot see: postpone it (worker/power.sh busy).
function keepBusy(deps = {}) {
  const c = configOf('cpu');
  if (!c || !c.iloEnv) return Promise.resolve(null);
  return runPower(['busy'], c, 30 * 1000, deps).then(() => { watchOff(); return true; });
}

// Switch off by hand: refused while a backtest runs or waits for it (the council goes down with it).
function powerOff(by, deps = {}) {
  const c = configOf('cpu');
  if (!c || !c.iloEnv) return { ok: false, status: 503, message: 'no CPU worker with iLO settings is set up (config/workers.json)' };
  const s = LANES.cpu.backtestState();
  if ((s.current && !s.current.local) || s.queued.length) return { ok: false, status: 409, message: 'a backtest or hyperopt is running or queued on the DL360 - stop or cancel it first' };
  const ctl = controlsBusy(deps);
  if (ctl) return { ok: false, status: 409, message: `${ctl.running ? `${ctl.running} is running` : 'a control is waiting'} on the DL360 - stop or cancel it first (Jobs & services)` };
  if (powerAction) return { ok: false, status: 409, message: 'it is being switched on - wait until it is up' };
  powerAction = { action: 'off', by, at: Date.now() };
  log(`the CPU worker switched off by ${by}`);
  runPower(['off'], c, 60 * 1000, deps).then(() => { powerAction = null; power.at = 0; });
  return { ok: true, status: 200, message: 'Shutting the DL360 down: the council goes down with it' };
}

// --- does it switch itself off? ----------------------------------------------------------------------------------------
// A DL360 this server woke switches itself off after idleMinutes without work (worker/idle-off on the machine). It
// draws a lot of power, so a look some time after its last work checks that it did (16 Nov 2026): still on, booted by
// this server and idle for longer than OFF_GRACE_MIN past its idle time -> a note for the administrator. A machine
// somebody switched on outside this server (no boot mark) is theirs and is left alone. The look is postponed while
// work runs or waits there; the pending look is in memory only, so start() plans one after a restart.
const OFF_GRACE_MIN = 20;
let offCheckAt = null;
function watchOff(from = Date.now()) {
  const c = configOf('cpu');
  if (!c || !c.iloEnv || c.local) return null;
  offCheckAt = from + (c.idleMinutes + OFF_GRACE_MIN) * 60 * 1000;
  return offCheckAt;
}
async function checkOff(now = Date.now(), deps = {}) {
  if (!offCheckAt || now < offCheckAt) return null;
  const c = configOf('cpu');
  if (!c || !c.iloEnv) { offCheckAt = null; return null; }
  const s = LANES.cpu.backtestState();
  if ((s.current && !s.current.local) || s.queued.length || controlsBusy(deps) || powerAction) { watchOff(now); return 'busy'; }
  offCheckAt = null;
  const v = await powerStatus(deps, { fresh: true });   // a new reading, not the page's last one
  // no answer from the iLO is not "on": look again later rather than report it
  if (v && v.power === 'unknown') { watchOff(now); return 'unknown'; }
  if (!v || v.power !== 'on') return 'off';
  if (!v.woken) return 'not ours';
  const idleMs = v.lastBusy ? now - v.lastBusy : null;
  // work this server does not know of (somebody's shell) keeps the mark fresh: look again later
  if (idleMs !== null && idleMs < (c.idleMinutes + OFF_GRACE_MIN) * 60 * 1000) { watchOff(v.lastBusy); return 'busy'; }
  const idle = idleMs === null ? 'for an unknown time' : `for ${Math.round(idleMs / 60000)} minutes`;
  log(`the CPU worker is still on, idle ${idle}: it should have switched itself off after ${c.idleMinutes}`);
  notify({ kind: 'worker-power', level: 'warning', title: 'The DL360 is still on',
    body: [`It was switched on by this server and has been idle ${idle}; it should have switched itself off after ${c.idleMinutes} idle minutes.`,
      'Switch it off on the Backtests page, and check the idle-off timer on the machine.'],
    link: WORKERS_LINK, dedupe: 'worker-power:still-on', dedupeMs: 6 * 3600 * 1000 });
  return 'on';
}

// --- start-up ---------------------------------------------------------------------------------------------------------
let timer = null;
function tick() {
  Object.values(LANES).forEach((l) => {
    try { l.poll(); l.startNext(); } catch (e) { log(`${l.kind} tick failed: ${e.stack || e.message}`); }
  });
  if (offCheckAt && Date.now() >= offCheckAt) checkOff().catch((e) => log(`the look at the CPU worker's power failed: ${e.message}`));
}
function start() {
  Object.values(LANES).forEach((l) => { try { l.adopt(); } catch (e) { log(`${l.kind} adoption failed: ${e.message}`); } });
  tick();
  watchOff();   // a restart forgets a pending look: plan one
  timer = setInterval(tick, TICK_MS);
  if (timer.unref) timer.unref();
}
function stop() {
  if (timer) { clearInterval(timer); timer = null; }
}

// The routes (administrator only; system.js passes its guard, form token, JSON body and audit log).
function install(app, { guard, jsonBody, csrf, safe, json, reply, audit }) {
  app.get('/api/admin/workers', guard, safe(async (req, res) => {
    const gpu = LANES.gpu.backtestState();
    json(res, {
      gpu: { configured: gpu.configured, host: gpu.host, running: gpu.current ? gpu.current.id : null,
        runningType: gpu.current ? gpu.current.type || 'backtest' : null, queued: gpu.queued.length },
      cpu: await powerStatus(),
    });
  }));
  app.post('/api/admin/workers/cpu/on', guard, jsonBody, csrf, safe((req, res) => {
    const r = powerOn(req.user.name);
    if (r.ok && audit) audit.record('worker.on', req, req.user.name, 'cpu');
    reply(res, r);
  }));
  app.post('/api/admin/workers/cpu/off', guard, jsonBody, csrf, safe((req, res) => {
    const r = powerOff(req.user.name);
    if (r.ok && audit) audit.record('worker.off', req, req.user.name, 'cpu');
    reply(res, r);
  }));
}

module.exports = {
  start, stop, lane, configOf, configProblem, localConfig, install, powerStatus, powerOn, powerOff, wake, keepBusy, watchOff, KINDS, scriptEnv, NOT_STARTED,
  _internals: { useDirs, tick, lanes: () => LANES, checkOff, setNotifier: (fn) => { notifier = fn; }, offCheckAt: () => offCheckAt,
    resetPower: () => { power = { at: 0, value: null, error: null, pending: null }; powerAction = null; offCheckAt = null; } },
};
