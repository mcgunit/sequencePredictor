'use strict';
// The language models (llmManager.js): the models the router serves (kept when the DL360 is off), the files on the
// share read over ssh, Hugging Face's list with a split file's parts joined, a download that is refused while
// another runs or the share is too full, and the delete of files - with stand-ins for ssh and the network.
//   node test/llmManager.test.js
const assert = require('assert');
const fs = require('fs');
const os = require('os');
const path = require('path');
const llm = require('../llmManager');

let checks = 0;
const ok = (cond, msg) => { assert.ok(cond, msg); checks += 1; };
const refused = (r, re, msg) => ok(!r.ok && re.test(r.message), `${msg}: ${r.message}`);

const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'llm-manager-'));
llm._internals.useDir(dir);
const workers = { configOf: (k) => (k === 'cpu' ? { host: 'root@10.0.0.8', llmUrl: null, modelDir: '/mnt/cpu/llm_models' } : { host: 'root@10.0.0.9', modelDir: '/mnt/share/llm_models', dir: '/opt/worker' }) };
const GB = 1e9;
const world = { router: true, units: '', free: 500 * GB, dirThere: true, sshCalls: [],
  disk: [[38 * GB, 'Old/old-Q8_0.gguf', false]] };
const deps = {
  workers,
  now: () => world.now,
  getJson: async (url) => {
    if (url.startsWith('http://10.0.0.8:8096/v1/models')) return world.router ? { ok: true, status: 200, value: { data: [{ id: 'qwen-b', status: { value: 'loaded' } }, { id: 'gemma-a' }, { id: 'bad id!' }] } } : { ok: false, status: 0, error: 'no answer in time' };
    if (url.startsWith('http://10.0.0.8:8097/v1/models')) return world.guide ? { ok: true, status: 200, value: { data: [{ id: 'new-c' }] } } : { ok: false, status: 0, error: 'connection refused' };
    if (url.includes('/api/models?')) return { ok: true, status: 200, value: [{ id: 'unsloth/Big-GGUF', likes: 5, downloads: 9, createdAt: '2026-12-03T04:11:31.000Z' }, { id: 'not a repo' }] };
    if (url.includes('/api/models/unsloth/Big-GGUF/tree/')) return { ok: true, status: 200, value: [
      { type: 'file', path: 'Q8_0/Big-Q8_0-00001-of-00002.gguf', size: 38 * GB }, { type: 'file', path: 'Q8_0/Big-Q8_0-00002-of-00002.gguf', size: 22 * GB },
      { type: 'file', path: 'MTP/mtp-Big-Q8_0.gguf', size: 2 * GB }, { type: 'file', path: 'README.md', size: 100 }, { type: 'directory', path: 'Q8_0' }] };
    return { ok: false, status: 404, error: 'it answered 404' };
  },
  ssh: async (host, command, input) => {
    world.sshCalls.push({ host, command, input });
    if (command.includes('llama-guide.ini.tmp')) { if (world.writeFails) return { code: 1, stdout: '', stderr: 'read-only\n' }; world.ini = input; return { code: 0, stdout: '', stderr: '' }; }
    if (command.includes('systemctl restart llama@guide')) return { code: world.cpuOn ? 0 : 255, stdout: '', stderr: '' };
    if (command.includes('rm -f')) return world.rmAnswer || { code: 0, stdout: 'DELETED\n', stderr: '' };
    if (command.includes('systemd-run') || command.includes('systemctl stop')) return world.sshAnswer || { code: 0, stdout: 'stopped\n', stderr: '' };
    const listing = world.dirThere ? ['DIR', `${1800 * GB} ${world.free}`, ...world.disk.flatMap(([size, p, done]) => [`${size}\t1797000000.5\t${p}`, ...(done ? [`0\t1797000001\t${p}.done`] : [])])].join('\n') : 'NODIR';
    return { code: 0, stdout: `${listing}\n---\nsp-llm-download ${world.units.includes('own') ? 'active' : 'inactive'}\nllm-qwen4-download ${world.units.includes('hand') ? 'active' : 'inactive'}\nllm-rows-download inactive\n---\n${world.ini || ''}`, stderr: '' };
  },
};
world.now = 1000000;

(async () => {
  // --- the models that answer -----------------------------------------------------------------------------------------
  ok(llm.knownModels().length === 0, 'no list kept yet');
  let m = await llm.served(deps);
  ok(m.live && m.models.map((x) => x.id).join() === 'gemma-a,qwen-b' && m.models[1].loaded && !m.models[0].loaded, 'the router\'s models, sorted, a bad id left out');
  world.router = false;
  m = await llm.served(deps);
  ok(!m.live && m.models.length === 2 && m.at === 1000000 && !m.error && llm.knownModels().join() === 'gemma-a,qwen-b', 'off: the list read before, with its time');

  // the guide's own router (a newer build, port 8097): its models join the list and are asked there
  world.router = true; world.guide = true; world.now = 1000500;
  m = await llm.served(deps);
  ok(m.live && m.models.map((x) => x.id).join() === 'gemma-a,new-c,qwen-b' && llm.urlOf('new-c', deps) === 'http://10.0.0.8:8097' && llm.urlOf('qwen-b', deps) === 'http://10.0.0.8:8096', 'two routers: one list, each model with its router');
  world.guide = false;
  m = await llm.served(deps);
  ok(m.live && m.models.length === 3 && !m.models[1].loaded && llm.urlOf('new-c', deps) === 'http://10.0.0.8:8097', 'one router down: its models stay in the list');
  world.router = false; world.now = 1000000;
  m = await llm.served(deps);
  ok(!m.live && llm.knownModels().join() === 'gemma-a,new-c,qwen-b' && llm.urlOf('unknown', deps) === 'http://10.0.0.8:8096', 'both off: the kept list; an unknown model goes to the first router');

  // --- the files ------------------------------------------------------------------------------------------------------
  let f = await llm.files(deps);
  ok(f.configured && f.host === '10.0.0.9' && f.free === 500 * GB && f.files.length === 1 && f.files[0].path === 'Old/old-Q8_0.gguf' && !f.files[0].marked && !f.units.length, 'the share: its room and its files');
  ok(world.sshCalls.length === 1 && world.sshCalls[0].host === 'root@10.0.0.9' && world.sshCalls[0].command.includes("'/mnt/share/llm_models'"), 'read on the GPU worker, the folder quoted');
  await llm.files(deps);
  ok(world.sshCalls.length === 1, 'read again within 20 s: the same answer, no second ssh');
  world.dirThere = false;
  f = await llm.files(deps, { fresh: true });
  ok(/is the share mounted/.test(f.error), 'the folder is not there: said so');
  world.dirThere = true;

  // --- Hugging Face ---------------------------------------------------------------------------------------------------
  refused(await llm.search('a"; rm', deps), /at most 80/, 'a search with other signs');
  const s = await llm.search('big', deps);
  ok(s.ok && s.models.length === 1 && s.models[0].repo === 'unsloth/Big-GGUF' && s.models[0].created === '2026-12-03', 'the search: repositories only');
  refused(await llm.repoFiles('nonsense', deps), /owner\/name/, 'not a repository');
  refused(await llm.repoFiles('who/none', deps), /no public repository/, 'an unknown repository');
  const r = await llm.repoFiles('unsloth/Big-GGUF', deps);
  ok(r.ok && r.sets.length === 2 && r.sets.find((x) => x.name === 'Q8_0/Big-Q8_0.gguf').paths.length === 2 && r.sets.find((x) => x.name === 'Q8_0/Big-Q8_0.gguf').size === 60 * GB, 'a split file is one set of two parts, no README');
  ok(llm.folderOf('unsloth/Big-GGUF') === 'Big' && llm._internals.wholeOf('a/X-00001-of-00003.gguf') === 'a/X.gguf', 'the folder on the share, the name without the part');

  // --- a download -----------------------------------------------------------------------------------------------------
  const both = ['Q8_0/Big-Q8_0-00001-of-00002.gguf', 'Q8_0/Big-Q8_0-00002-of-00002.gguf'];
  refused(await llm.download({ repo: 'unsloth/Big-GGUF', paths: [] }, 'ann', deps), /tick at least one/, 'no file');
  refused(await llm.download({ repo: 'unsloth/Big-GGUF', paths: ['../etc/passwd'] }, 'ann', deps), /only \.gguf/, 'not a model file');
  refused(await llm.download({ repo: 'unsloth/Big-GGUF', paths: ['Q8_0/other.gguf'] }, 'ann', deps), /has no file/, 'a file the repository does not hold');
  world.units = 'hand';
  refused(await llm.download({ repo: 'unsloth/Big-GGUF', paths: both }, 'ann', deps), /already \(llm-qwen4-download\)/, 'a download started by hand runs');
  world.units = '';
  world.free = 65 * GB;
  refused(await llm.download({ repo: 'unsloth/Big-GGUF', paths: both }, 'ann', deps), /not enough room.*60\.0 GB.*65\.0 GB/, 'the share is too full (10 GB stays free)');
  world.free = 500 * GB;
  world.sshCalls.length = 0;
  let d = await llm.download({ repo: 'unsloth/Big-GGUF', paths: both }, 'ann', deps);
  const run = world.sshCalls.find((c) => c.command.includes('systemd-run'));
  ok(d.ok && /60\.0 GB, about 17\.5 hours/.test(d.message) && run && run.host === 'root@10.0.0.9', `started on the GPU worker (${d.message})`);
  ok(run.command.includes("--unit=sp-llm-download") && run.command.includes("'unsloth/Big-GGUF' '/mnt/share/llm_models/Big' 'Q8_0/Big-Q8_0-00001-of-00002.gguf' 'Q8_0/Big-Q8_0-00002-of-00002.gguf'")
    && /--limit-rate 950k/.test(run.input) && /-C -/.test(run.input), 'the unit, its arguments quoted, the script with the speed limit and the resume');
  // half way: the view
  world.units = 'own';
  world.disk.push([38 * GB, 'Big/Big-Q8_0-00001-of-00002.gguf', true], [5 * GB, 'Big/Big-Q8_0-00002-of-00002.gguf', false]);
  world.now += 60000;
  const v = await llm.view(deps);
  ok(v.download && v.download.running && v.download.by === 'ann' && v.download.files[0].done && !v.download.files[1].done && v.download.files[1].have === 5 * GB && v.download.files[1].size === 22 * GB
    && v.otherDownload.length === 0, 'the page: one file whole, the other at 5 of 22 GB');
  refused(await llm.download({ repo: 'unsloth/Big-GGUF', paths: ['MTP/mtp-Big-Q8_0.gguf'] }, 'ann', deps), /already \(sp-llm-download\)/, 'a second download while one runs');
  // done: nothing left to fetch; a resumed one counts only what is missing
  world.units = '';
  d = await llm.download({ repo: 'unsloth/Big-GGUF', paths: both }, 'ann', deps);
  ok(d.ok && /1 file .*17\.0 GB/.test(d.message), `resumed: the whole file is skipped, 17 GB left (${d.message})`);
  world.disk[2][0] = 22 * GB; world.disk[2][2] = true;
  refused(await llm.download({ repo: 'unsloth/Big-GGUF', paths: both }, 'ann', deps), /already on the share/, 'both there');
  world.sshAnswer = { code: 0, stdout: 'idle\n', stderr: '' };
  refused(await llm.stopDownload(deps), /no download started from this page/, 'nothing to stop');
  world.sshAnswer = { code: 0, stdout: 'stopped\n', stderr: '' };
  ok((await llm.stopDownload(deps)).ok, 'stopped');

  // --- serving a file ---------------------------------------------------------------------------------------------------
  world.router = false; world.guide = false;
  refused(await llm.serve({ path: '../x.gguf' }, 'ann', deps), /only a \.gguf file/, 'a path out of the folder');
  refused(await llm.serve({ path: 'Old/none.gguf' }, 'ann', deps), /is not on the share/, 'a file that is not there');
  refused(await llm.serve({ path: 'Big/Big-Q8_0-00002-of-00002.gguf' }, 'ann', deps), /by its first part/, 'the second part of a split file');
  refused(await llm.serve({ path: 'Old/old-Q8_0.gguf', name: 'Has Space' }, 'ann', deps), /a name is/, 'a name with other signs');
  refused(await llm.serve({ path: 'Old/old-Q8_0.gguf', name: 'qwen-b' }, 'ann', deps), /named qwen-b is served already/, 'the name of a council model');
  refused(await llm.serve({ path: 'Old/old-Q8_0.gguf' }, 'ann', { ...deps, asking: () => true }), /a question is waiting/, 'not while a question waits');
  world.units = 'own';
  refused(await llm.serve({ path: 'Old/old-Q8_0.gguf' }, 'ann', deps), /not marked whole/, 'an unmarked file while a download runs');
  world.units = '';
  world.writeFails = true;
  refused(await llm.serve({ path: 'Old/old-Q8_0.gguf' }, 'ann', deps), /not written on the share \(read-only\)/, 'the share refuses the list');
  world.writeFails = false;
  ok(llm.nameOf('Big/Big-Q8_0-00001-of-00002.gguf') === 'big-q8_0', 'the proposed name: the file\'s, small letters, without the part');
  let sv = await llm.serve({ path: 'Big/Big-Q8_0-00001-of-00002.gguf' }, 'ann', deps);
  ok(sv.ok && /big-q8_0 is served.*DL360 is off/.test(sv.message) && /\[big-q8_0\]\nmodel = \/mnt\/cpu\/llm_models\/Big\/Big-Q8_0-00001-of-00002\.gguf/.test(world.ini) && /\[\*\]\nc = 16384/.test(world.ini),
    `served while the DL360 is off: the list on the share names the file as the DL360 mounts it (${sv.message})`);
  ok(llm.knownModels().includes('big-q8_0') && llm.urlOf('big-q8_0', deps) === 'http://10.0.0.8:8097', 'it can be asked at once, on the guide\'s router');
  world.cpuOn = true;
  sv = await llm.serve({ path: 'Old/old-Q8_0.gguf', name: 'old' }, 'ann', deps);
  ok(sv.ok && /was restarted/.test(sv.message) && /\[big-q8_0\][^]*\[old\]/.test(world.ini), 'a second model, the DL360 on: its router restarted, both in the list');
  refused(await llm.serve({ path: 'Old/old-Q8_0.gguf', name: 'again' }, 'ann', deps), /served already, as old/, 'a file is served once');
  let pv = await llm.view(deps);
  ok(pv.models.models.find((x) => x.id === 'big-q8_0').file === 'Big/Big-Q8_0-00001-of-00002.gguf' && pv.models.models.find((x) => x.id === 'big-q8_0').own && !pv.models.models.find((x) => x.id === 'qwen-b').own
    && !pv.models.models.some((x) => x.id === 'new-c') && pv.store.files.find((f) => f.path === 'Old/old-Q8_0.gguf').served === 'old' && pv.models.at === 1000500,
    'the page: each served model with its file, the council\'s without; a model the share\'s list does not name is gone; the time is the routers\' last answer');
  refused(await llm.remove({ paths: ['Old/old-Q8_0.gguf'] }, 'ann', deps), /is served as old: stop serving it first/, 'a served file is not deleted');
  refused(await llm.unserve({ name: 'qwen-b' }, 'ann', deps), /not one this page serves/, 'a council model is not stopped here');
  const un = await llm.unserve({ name: 'old' }, 'ann', deps);
  ok(un.ok && /file stays on the share/.test(un.message) && !/\[old\]/.test(world.ini) && /\[big-q8_0\]/.test(world.ini) && !llm.knownModels().includes('old'), 'stopped: out of the list, the other stays');
  ok((await llm.unserve({ name: 'big-q8_0' }, 'ann', deps)).ok && llm._internals.guideOf(world.ini, { modelDir: '/mnt/cpu/llm_models' }).length === 0, 'the last one stopped: an empty list');

  // --- deleting files -------------------------------------------------------------------------------------------------
  const parts = ['Big/Big-Q8_0-00001-of-00002.gguf', 'Big/Big-Q8_0-00002-of-00002.gguf'];
  refused(await llm.remove({ paths: [] }, 'ann', deps), /at least one/, 'no file named');
  refused(await llm.remove({ paths: ['../x.gguf'] }, 'ann', deps), /only \.gguf files of the models folder/, 'a path out of the folder');
  refused(await llm.remove({ paths: ['Old/notes.txt'] }, 'ann', deps), /only \.gguf/, 'not a model file');
  refused(await llm.remove({ paths: ['Old/none.gguf'] }, 'ann', deps), /is not on the share/, 'a file the listing does not show');
  refused(await llm.remove({ paths: [parts[0]] }, 'ann', deps), /one part of a split file/, 'one part of two');
  world.units = 'own';
  refused(await llm.remove({ paths: parts }, 'ann', deps), /a download is running/, 'never while a download runs');
  world.units = '';
  world.sshCalls.length = 0;
  world.rmAnswer = { code: 4, stdout: 'INUSE Old/old-Q8_0.gguf\n', stderr: '' };
  refused(await llm.remove({ paths: ['Old/old-Q8_0.gguf'] }, 'ann', deps), /is open in a program.*nothing deleted/, 'a file a program has open');
  world.rmAnswer = { code: 255, stdout: '', stderr: 'ssh: no route\n' };
  refused(await llm.remove({ paths: parts }, 'ann', deps), /not deleted on the GPU worker \(ssh: no route\)/, 'the machine does not answer');
  world.rmAnswer = null;
  world.sshCalls.length = 0;
  const gone = await llm.remove({ paths: parts }, 'ann', deps);
  const rm = world.sshCalls.find((c) => c.command.includes('rm -f'));
  ok(gone.ok && /Deleted 2 files .*60\.0 GB/.test(gone.message) && gone.detail === parts.join(' '), `both parts deleted (${gone.message})`);
  ok(rm.host === 'root@10.0.0.9' && rm.command.startsWith("cd '/mnt/share/llm_models' ||") && rm.command.includes("'Big/Big-Q8_0-00001-of-00002.gguf' 'Big/Big-Q8_0-00002-of-00002.gguf'")
    && rm.command.includes('"$f.done"') && rm.command.includes('/proc/[0-9]*/maps') && !/rm -r/.test(rm.command), 'in the models folder, names quoted, the marker too, open files checked, never a folder tree');

  fs.rmSync(dir, { recursive: true, force: true });
  console.log(`llmManager: ${checks} checks passed`);
})().catch((e) => { console.error(e); process.exit(1); });
