'use strict';
// What is running (activity.js, 27 Dec 2026): every kind of work is seen on its own, and "idle" - the only state read as
// safe to shut down - is reached only when every source answered. All on stand-ins: no ssh, no /proc, no real schedule.

const assert = require('assert');
const { execFileSync } = require('child_process');
const fs = require('fs');
const os = require('os');
const path = require('path');
const activity = require('../activity');

let checks = 0;
const ok = (cond, text) => { checks += 1; assert.ok(cond, text); };

const ROOT = '/srv/app';
const NOW = Date.parse('2026-12-27T17:30:00Z');
const PY = '/opt/w/venv/bin/python';
const JOBS = [{ key: 'pick3Predictor', script: 'Predictor.py' }, { key: 'marketRows', script: 'MarketRows.py' }, { key: 'randomnessDiscrimination', script: 'RandomnessDiscrimination.py' }];
const schedule = (over = {}) => ({ mode: 'on', lock: null, current: null, stopping: null, queue: [], remote: { current: null, queue: [] }, retries: [],
  jobs: [{ key: 'pick3Predictor', name: 'Morning predictor: Pick3', group: 'lottery', nextAt: NOW + 12 * 3600e3 }, { key: 'cryptoPredictor', name: 'Crypto', nextAt: NOW + 6 * 3600e3 }], ...over });
// what a worker answers (activity.js look): its processes with the look's own shell among them - it names the parts in its
// command line, which once hid every download - then each process's folder, then the three download units
const SELF = "  900   899     0 bash -c ps -eo pid=,ppid=,etimes=,args= -ww; printf '=== %s\\n' cwd; ls -l /proc/[0-9]*/cwd; printf '=== %s\\n' units; echo '=== units'";
const answer = (lines, cwds = {}, units = ['inactive', 'inactive', 'inactive']) => ['    1     0  9999 /sbin/init', SELF, ...lines, '=== cwd',
  'lrwxrwxrwx 1 root root 0 Dec 27 18:00 /proc/1/cwd -> /', ...Object.entries(cwds).map(([p, d]) => `lrwxrwxrwx 1 root root 0 Dec 27 18:00 /proc/${p}/cwd -> ${d}`), '=== units', ...units, '=== end', ''].join('\n');
const ps = (...lines) => answer(lines);
const free = { current: null, queued: [] };
const setup = (over = {}) => ({ root: ROOT, now: () => NOW, waitMs: 60, jobs: { JOBS, status: () => schedule(over.schedule) },
  workers: { configOf: (k) => ({ host: `h-${k}`, dir: '/opt/w', python: PY, iloEnv: k === 'cpu' ? 'x' : null }), lane: (k) => ({ backtestState: () => (over.lanes && over.lanes[k]) || free }),
    configProblem: () => Boolean(over.badSettings), localConfig: () => ({ dir: '/opt/w-local' }),
    powerStatus: over.power || (async () => ({ power: 'on', readAt: NOW })) },
  services: { SERVICES: [{ cwd: `${ROOT}/src/llmCouncil`, args: ['api.py', '--port'] }], status: async () => [{ pid: 50 }] },
  council: { pendingTurns: () => over.turns || [] }, guide: { askView: () => over.asked || null },
  procs: () => over.procs || [{ pid: 1, ppid: 0, args: ['init'] }], ssh: over.ssh || (async () => ps()), ...(over.deps || {}) });
const collect = async (over) => { activity._internals.reset(); return activity.collect(setup(over)); };
const names = (a) => a.running.map((r) => `${r.what} @ ${r.where}${r.byHand ? ' *' : ''}`).join(' | ');

(async () => {
  // --- nothing runs -------------------------------------------------------------------------------------------------
  let a = await collect();
  ok(a.state === 'idle' && a.running.length === 0 && a.queued.length === 0 && a.unsure.length === 0 && a.next.what === 'Crypto' && a.checkedAt === '2026-12-27T17:30:00Z', `every source answered, nothing runs: ${JSON.stringify(a)}`);
  a = await collect({ schedule: { retries: [{ name: 'Keno', at: NOW + 600e3 }] } });
  ok(a.next.what === 'Keno (again)' && (await collect({ schedule: { jobs: [{ group: 'lottery', name: 'x', nextAt: NOW + 5 }] } })).next.what === 'the lottery predictions', 'the next start: a retry counts, a game reads as the morning');
  ok((await collect({ schedule: { retries: [{ name: 'Keno', at: NOW - 1 }] } })).next.what === 'Crypto', 'a start that has passed is not the next one');
  ok((await collect({ schedule: { mode: 'off' } })).next === null, 'no next start with the schedule off');

  // --- each kind of work alone makes it busy ----------------------------------------------------------------------------
  const at = NOW - 3600e3;
  const alone = [
    ['a job here', { schedule: { current: { key: 'pick3Predictor', name: 'Pick3', startedAt: at, pid: 7 } } }, 'Pick3 @ this server'],
    ['a control on the DL360', { schedule: { remote: { current: { key: 'randomnessDiscrimination', name: 'Q2', startedAt: at }, queue: [] } } }, 'Q2 @ the DL360'],
    ['a stopped job that is not gone', { schedule: { stopping: { pid: 9, name: 'Keno', at } } }, 'Keno (being stopped) @ this server'],
    ['a pipeline script by hand', { schedule: { lock: { pid: 8, script: 'HyperoptBoost.py', key: 'hyperoptBoost', since: at } } }, 'HyperoptBoost @ this server *'],
    ['a backtest on the GPU worker', { lanes: { gpu: { current: { id: 'pick3-tcn-model-20261220191747', type: 'backtest', startedAt: at }, queued: [] } } }, 'Backtest: pick3 tcn model @ the GPU worker'],
    ['a hyperopt on the DL360', { lanes: { cpu: { current: { id: 'lotto-statistics', type: 'hyperopt', startedAt: at }, queued: [] } } }, 'Hyperopt: lotto statistics @ the DL360'],
    ['its fallback here', { lanes: { cpu: { current: { id: 'lotto-statistics', type: 'hyperopt', local: true, startedAt: at, pid: 5 }, queued: [] } } }, 'Hyperopt: lotto statistics @ this server'],
    ['a program by hand here', { procs: [{ pid: 20, ppid: 1, args: ['python3', '-m', 'src.PlantedControl', '--game', 'pick3'], cwd: ROOT, startedAt: at }] }, 'PlantedControl @ this server *'],
    ['one started from elsewhere by its path', { procs: [{ pid: 20, ppid: 1, args: ['/usr/bin/python3', '-u', `${ROOT}/FetchMarkets.py`], cwd: '/root', startedAt: at }] }, 'FetchMarkets @ this server *'],
    ['a program by hand on the GPU worker', { ssh: async (h) => (h === 'h-gpu' ? ps(`   70     1   60 ${PY} -m src.PlantedControl`) : ps()) }, 'PlantedControl @ the GPU worker *'],
    ['one there with the folder\'s python', { ssh: async (h) => (h === 'h-cpu' ? answer(['   70     1   60 python -m src.PlantedControl', '   75     1   60 python3 other.py'], { 70: '/opt/w/app', 75: '/opt/web' }) : ps()) }, 'PlantedControl @ the DL360 *'],
    ['another python of the same folder', { ssh: async (h) => (h === 'h-cpu' ? ps('   70     1   60 /opt/w/venv/bin/python3.11 -u RunBacktest.py') : ps()) }, 'RunBacktest @ the DL360 *'],
    ['a program in the development folder', { procs: [{ pid: 20, ppid: 1, args: ['python3', '-m', 'src.PlantedControl'], cwd: `${ROOT}_dev`, startedAt: at }] }, 'PlantedControl (development folder) @ this server *'],
    ['a hyperopt here whose wrapper is gone', { procs: [{ pid: 20, ppid: 1, args: ['python3', 'HyperoptStatistics.py'], cwd: '/opt/w-local/hyperopt', startedAt: at }] }, 'HyperoptStatistics @ this server *'],
    ['the Council from the command line', { procs: [{ pid: 20, ppid: 1, args: ['python3', 'main.py', 'q'], cwd: `${ROOT}/src/llmCouncil`, startedAt: at }] }, 'main @ this server *'],
    ['a script by hand that is no job', { schedule: { lock: { pid: 8, script: '3', key: null, since: at } }, procs: [{ pid: 8, ppid: 1, args: ['python3', 'HyperoptDeepLearning.py', '-d', '3'], cwd: ROOT, startedAt: at }] }, 'HyperoptDeepLearning @ this server *'],
    ['a model that is being woken', { asked: { status: 'waking', startedAt: at } }, 'A question to a local model @ the DL360'],
    ['a run while the iLO says nothing', { power: async () => ({ power: 'unknown', readAt: NOW }), ssh: async (h) => (h === 'h-cpu' ? ps(`   70     1   60 ${PY} MarketRows.py`) : ps()) }, 'MarketRows @ the DL360 *'],
    ['a model download', { ssh: async (h) => (h === 'h-gpu' ? answer([], {}, ['active', 'inactive', 'inactive']) : ps()) }, 'A language model download @ the GPU worker'],
    ['a Council question', { turns: [{ asked: new Date(NOW - 60e3).toISOString() }] }, 'A Council question @ the machines with the language models'],
    ['a question to a local model', { asked: { status: 'asking', startedAt: at } }, 'A question to a local model @ the DL360'],
  ];
  for (const [text, over, want] of alone) {
    a = await collect(over);   // eslint-disable-line no-await-in-loop
    ok(a.state === 'busy' && names(a) === want, `${text}: ${a.state} ${names(a)}`);
  }

  // --- each run is named once ----------------------------------------------------------------------------------------------
  a = await collect({ schedule: { current: { key: 'pick3Predictor', name: 'Pick3', startedAt: at, pid: 7 }, lock: { pid: 7, script: 'Predictor.py', key: 'pick3Predictor' } },
    procs: [{ pid: 7, ppid: 1, args: ['python3', 'Predictor.py'], cwd: ROOT }, { pid: 71, ppid: 7, args: ['python3', '-c', 'from multiprocessing'], cwd: ROOT }, { pid: 72, ppid: 71, args: ['python3', 'src/foundation/x.py'], cwd: ROOT }] });
  ok(names(a) === 'Pick3 @ this server', `the schedule's job, its lock and its children are one: ${names(a)}`);
  a = await collect({ schedule: { current: { key: 'pick3Predictor', name: 'Pick3', startedAt: at, pid: null } }, procs: [{ pid: 7, ppid: 1, args: ['python3', 'Predictor.py'], cwd: ROOT }] });
  ok(names(a) === 'Pick3 @ this server', 'also in the seconds before its pid is known');
  a = await collect({ schedule: { remote: { current: { key: 'marketRows', name: 'Rows', startedAt: at }, queue: [] } }, ssh: async (h) => (h === 'h-cpu' ? ps(`   70     1   60 ${PY} MarketRows.py -d 250`, `   71    70   50 ${PY} /opt/w/src/foundation/chronos.py`, `   90     1   50 ${PY} -m src.PlantedControl`) : ps()) });
  ok(names(a) === 'Rows @ the DL360 | PlantedControl @ the DL360 *', `the control's own program there is not a second run, another one is: ${names(a)}`);
  a = await collect({ lanes: { gpu: { current: { id: 'x', type: 'hyperopt', startedAt: at }, queued: [] } }, ssh: async (h) => (h === 'h-gpu' ? ps(`   70     1   60 ${PY} HyperoptDeepLearning.py -g pick3`) : ps()) });
  ok(a.running.length === 1, 'a hyperopt on the GPU worker is one run');
  a = await collect({ procs: [{ pid: 50, ppid: 1, args: ['python3', 'api.py'], cwd: `${ROOT}/src/llmCouncil` }, { pid: 51, ppid: 1, args: ['python3', 'api.py'], cwd: `${ROOT}/src/llmCouncil` },
    { pid: 60, ppid: 1, args: ['python3', '/root/.vscode-server/extensions/lsp.py'], cwd: ROOT }, { pid: 62, ppid: 1, args: ['python3', 'x.py'], cwd: '/srv/apples' }, { pid: 61, ppid: 1, args: ['node', 'server.js'], cwd: ROOT }] });
  ok(a.state === 'idle', `the Council service, an editor's helper, another project and the server itself are no runs: ${names(a)}`);
  ok((await collect({ turns: [{ asked: new Date(NOW - 4 * 3600e3).toISOString() }], asked: { status: 'done' } })).state === 'idle', 'a question given up on, and one that was answered');

  a = await collect({ lanes: { gpu: { current: { id: 'x', type: 'backtest', startedAt: at }, queued: [] }, cpu: { current: { id: 'y', type: 'hyperopt', local: true, pid: 30, startedAt: at }, queued: [] } },
    ssh: async (h) => (h === 'h-gpu' ? ps(`   70     1   60 ${PY} RunBacktest.py --id x`) : ps()), procs: [{ pid: 30, ppid: 1, args: ['bash', 'remote-hyperopt.sh'] }, { pid: 31, ppid: 30, args: ['python3', 'HyperoptBoost.py'], cwd: '/opt/w-local/hyperopt' }] });
  ok(names(a) === 'Hyperopt: y @ this server | Backtest: x @ the GPU worker', `a backtest there and a hyperopt here, once each: ${names(a)}`);

  // --- waiting ------------------------------------------------------------------------------------------------------------------
  a = await collect({ schedule: { queue: [{ key: 'k', name: 'Keno' }], remote: { current: null, queue: [{ key: 'marketRows', name: 'Rows' }] } }, lanes: { gpu: { current: null, queued: ['pick3-gnn-model-20261220191747'] } } });
  ok(a.state === 'waiting' && a.queued.map((q) => `${q.what} @ ${q.where}`).join() === 'Keno @ this server,Rows @ the DL360,pick3 gnn model @ the GPU worker', `what waits is not nothing: ${JSON.stringify(a.queued)}`);

  a = await collect({ schedule: { due: ['Morning predictor: Pick3'] } });
  ok(a.state === 'waiting' && a.queued[0].what === 'Morning predictor: Pick3', 'a start that came due and is not queued yet: not nothing');

  // --- a source that does not answer is never "idle" ----------------------------------------------------------------------------
  const boom = () => { throw new Error('x'); };
  const silent = [
    ['the schedule', { deps: { jobs: { JOBS, status: boom } } }, 'the schedule'],
    ['a lane', { deps: { workers: { configOf: () => null, lane: boom } } }, 'the queue of the DL360'],
    ['the GPU worker', { ssh: async (h) => { if (h === 'h-gpu') throw new Error('x'); return ps(); } }, 'the GPU worker'],
    ['a worker that hangs', { ssh: (h) => (h === 'h-gpu' ? new Promise(() => {}) : Promise.resolve(ps())) }, 'the GPU worker'],
    ['worker settings that do not read', { badSettings: true }, 'the settings of the workers'],
    ['an iLO that says nothing and no answer', { power: async () => ({ power: 'unknown', readAt: NOW }), ssh: async (h) => { if (h === 'h-cpu') throw new Error('x'); return ps(); } }, 'the DL360'],
    ['the local model', { deps: { guide: { askView: boom } } }, 'the question to a local model'],
    ['the services', { deps: { services: { SERVICES: [], status: boom } } }, 'the services'],
    ['units that did not answer', { ssh: async () => answer([], {}, []) }, 'the GPU worker'],
    ['folders that could not be read', { ssh: async () => ps().replace(/^l.*cwd -> .*\n/gm, '') }, 'the DL360'],
    ['an answer cut off', { ssh: async () => ps().replace('=== end\n', '') }, 'the DL360'],
    ['an empty process list', { ssh: async () => answer([]).split('\n').slice(2).join('\n') }, 'the GPU worker'],
    ['the DL360\'s iLO', { power: async () => { throw new Error('x'); } }, 'the DL360'],
    ['this server\'s processes', { deps: { procs: boom } }, 'the programs on this server'],
    ['the Council', { deps: { council: { pendingTurns: boom } } }, 'the Council'],
  ];
  for (const [text, over, want] of silent) {
    a = await collect(over);   // eslint-disable-line no-await-in-loop
    ok(a.state === 'unknown' && a.unsure.includes(want), `${text}: ${a.state} ${a.unsure.join()}`);
  }
  a = await collect({ schedule: { remote: { current: { key: 'marketRows', name: 'Rows', startedAt: at }, queue: [] } }, ssh: async () => { throw new Error('x'); } });
  ok(a.state === 'busy' && a.unsure.length === 2, 'something runs and a machine is silent: busy, with what did not answer');

  // --- the DL360 off ----------------------------------------------------------------------------------------------------------------
  let asked = [];
  const ssh = async (h) => { asked.push(h); return ps(); };
  a = await collect({ power: async () => ({ power: 'off', readAt: NOW - 10e3 }), ssh });
  ok(a.state === 'idle' && asked.join() === 'h-gpu', 'switched off: nothing runs there, and it is not asked');
  const readings = [];
  asked = [];
  a = await collect({ power: async (d, o = {}) => { readings.push(Boolean(o.fresh)); return o.fresh ? { power: 'on', readAt: NOW } : { power: 'off', readAt: NOW - 3600e3 }; }, ssh });
  ok(readings.join() === 'false,true' && asked.includes('h-cpu'), 'an old "off" is read again before it is believed');

  // one look serves the pages that ask within seconds, a failed one is asked again
  activity._internals.reset();
  asked = [];
  await Promise.all([activity.collect(setup({ ssh })), activity.collect(setup({ ssh }))]);
  ok(asked.length === 2, `two pages, one look a machine: ${asked.join()}`);
  asked = [];
  await activity.collect(setup({ ssh, deps: { now: () => NOW + 21e3 } }));
  ok(asked.length === 2, 'half a minute later: looked at again');
  activity._internals.reset();
  let n = 0;
  const flaky = async () => { n += 1; if (n <= 2) throw new Error('x'); return ps(); };
  const first = await activity.collect(setup({ ssh: flaky }));
  ok(first.state === 'unknown' && (await activity.collect(setup({ ssh: flaky }))).state === 'idle', 'a failure is not kept');

  // the look's own command through a real shell, as sshd runs it, with a stand-in systemctl that says a download runs
  {
    const bin = fs.mkdtempSync(path.join(os.tmpdir(), 'activity-bin-'));
    fs.writeFileSync(path.join(bin, 'systemctl'), '#!/bin/sh\necho active; echo inactive; echo inactive; exit 3\n', { mode: 0o755 });
    const shell = async (h, cmd) => execFileSync('bash', ['-c', cmd], { encoding: 'utf-8', maxBuffer: 1 << 24, env: { ...process.env, PATH: `${bin}:${process.env.PATH}` } });
    try {
      a = await collect({ ssh: shell });
      ok(a.unsure.length === 0 && a.running.filter((r) => r.what === 'A language model download').length === 2, `the real command is read whole, its own line in the list included: ${a.state} ${names(a)} ${a.unsure}`);
    } finally { fs.rmSync(bin, { recursive: true, force: true }); }
  }

  // a server without workers has nothing to ask there
  a = await collect({ deps: { workers: null, council: null, guide: null } });
  ok(a.state === 'idle', 'no workers set up: this server alone');

  // --- reading the processes ------------------------------------------------------------------------------------------------------
  ok(activity.programOf(['python3', '-m', 'src.PlantedControl']) === 'PlantedControl' && activity.programOf(['python3', '-u', '/a/B.py', '-m']) === 'B' && activity.programOf(['python3', '-c', 'x']) === 'a Python command' && activity.programOf(['python3']) === null, 'a program by its name');
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'activity-'));
  try {
    fs.mkdirSync(path.join(tmp, '42')); fs.mkdirSync(path.join(tmp, '43')); fs.mkdirSync(path.join(tmp, 'net'));
    fs.writeFileSync(path.join(tmp, '42', 'cmdline'), 'python3\0Predictor.py\0-g\0pick3\0');
    fs.writeFileSync(path.join(tmp, 'stat'), 'cpu 1 2\nbtime 1798380000\nprocesses 9\n');
    fs.writeFileSync(path.join(tmp, '42', 'stat'), `42 (py (x) 3) S 7 ${Array.from({ length: 17 }, () => 0).join(' ')} 360000 0 0`);
    fs.symlinkSync(ROOT, path.join(tmp, '42', 'cwd'));
    const got = activity.localProcesses(tmp);
    ok(got.length === 1 && got[0].ppid === 7 && got[0].startedAt === (1798380000 + 3600) * 1000 && got[0].cwd === ROOT && got[0].args.join(' ') === 'python3 Predictor.py -g pick3', `/proc: a name with brackets, a process that went meanwhile: ${JSON.stringify(got)}`);
  } finally { fs.rmSync(tmp, { recursive: true, force: true }); }
  ok(activity.localProcesses().some((p) => p.pid === process.pid && p.args[0].includes('node')), 'and this machine\'s own');

  // --- nothing private leaves -----------------------------------------------------------------------------------------------------------
  a = await collect(alone[0][1]);
  ok(!/h-cpu|h-gpu|\/opt|\/srv|"pid"/.test(JSON.stringify(a)), 'no host, path or pid in the answer');
  console.log(`activity.test.js: ${checks} checks passed`);
})().catch((e) => { console.error(e); process.exit(1); });
