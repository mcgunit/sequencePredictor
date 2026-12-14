'use strict';
// The language models (LLM manager, 14 Dec 2026; docs/tuning.md, Proposals from a language model). Not the
// prediction models: these are the local models that can be asked for proposals (backtestGuide.js).
//
//   answering  the models the llama.cpp routers on the DL360 serve (GET <url>/v1/models): the row council's router
//              (llmUrl) and the guide's own (guideUrl, 14 Dec 2026: a newer llama.cpp build beside the council's, for
//              models the council's build cannot load). The DL360 is off unless there is work, so the last list read
//              is kept (config/llm-models.json, with the router each model is on) and shown with its date.
//   files      the model files on the share, read over ssh on the GPU worker (always on), which mounts the share.
//   download   files of one Hugging Face repository to the share, on the GPU worker as a systemd unit, one download
//              at a time at 950 kB/s: the line to the outside carries 1 MB/s in total for everything, so a second
//              download is refused while any runs there. A partial file is resumed.
//   search     Hugging Face's public model list (GGUF files for llama.cpp); nothing of this server is sent but the
//              words typed.
//
// The addresses come from config/workers.json (workers.js): cpu.llmUrl and cpu.guideUrl (default ports 8096 and 8097
// on the DL360) and
// gpu.modelDir (default /mnt/SharedData/llm_models).
//
//   delete     model files of the share, asked for by name (14 Dec 2026): only files the listing shows, a split file's
//              parts together, never while a download runs or a process on the GPU worker has the file open. The share
//              keeps no copy: a deleted file is gone.
const fs = require('fs');
const path = require('path');
const http = require('http');
const https = require('https');
const { spawn } = require('child_process');
const config = require('./config');

const UNIT = 'sp-llm-download';
// downloads started by hand on the GPU worker count too: the 1 MB/s is for all of them together
const OTHER_UNITS = ['llm-qwen4-download', 'llm-rows-download'];
const RATE = '950k';
const ROUTER_PORT = 8096;
const GUIDE_PORT = 8097;
const FILES_FRESH_MS = 20 * 1000;
const PATHS_MAX = 6;
const SPARE_BYTES = 10 * 1024 ** 3;   // what a download leaves free on the share
const HF = 'https://huggingface.co';
const REPO = /^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}\/[A-Za-z0-9_.-]{1,96}$/;
const GGUF_PATH = /^[A-Za-z0-9_.-]{1,120}(\/[A-Za-z0-9_.-]{1,120}){0,3}\.gguf$/;
const MODEL_ID = /^[A-Za-z0-9][A-Za-z0-9_.:@-]{0,119}$/;
const SSH = ['-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=2'];
const shellQuote = (v) => `'${String(v).replace(/'/g, "'\\''")}'`;

let DIR = config.CONFIG_DIR;   // test/llmManager.test.js points it at a temporary folder
const modelsFile = () => path.join(DIR, 'llm-models.json');
const downloadFile = () => path.join(DIR, 'llm-download.json');
const readJson = (file) => { try { return JSON.parse(fs.readFileSync(file, 'utf-8')); } catch (e) { return null; } };
function writeJson(file, value) {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  const tmp = `${file}.tmp`;
  fs.writeFileSync(tmp, JSON.stringify(value, null, 1));
  fs.renameSync(tmp, file);
}

// --- where ------------------------------------------------------------------------------------------------------------
function placesOf(workers) {
  const w = workers || require('./workers');
  const cpu = w.configOf('cpu');
  const gpu = w.configOf('gpu');
  const llmUrl = cpu ? cpu.llmUrl || `http://${cpu.host.replace(/^.*@/, '')}:${ROUTER_PORT}` : null;
  const guideUrl = cpu ? cpu.guideUrl || `http://${cpu.host.replace(/^.*@/, '')}:${GUIDE_PORT}` : null;
  return {
    llmUrl,
    llmUrls: cpu ? [...new Set([llmUrl, guideUrl])] : [],
    store: gpu ? { host: gpu.host, dir: gpu.modelDir, scriptDir: gpu.dir } : null,
  };
}

// --- small tools --------------------------------------------------------------------------------------------------------
// One GET of JSON with a time limit: {ok, status, value, error}
function getJson(url, timeoutMs, deps = {}) {
  if (deps.getJson) return deps.getJson(url, timeoutMs);
  return new Promise((resolve) => {
    let done = false;
    const end = (v) => { if (!done) { done = true; resolve(v); } };
    let req;
    try {
      req = (url.startsWith('https:') ? https : http).get(url, { headers: { 'User-Agent': 'llm-manager', Accept: 'application/json' }, timeout: timeoutMs }, (res) => {
        let text = '';
        res.setEncoding('utf-8');
        res.on('data', (c) => { text += c; if (text.length > 4 * 1024 * 1024) { req.destroy(); end({ ok: false, status: res.statusCode, error: 'the answer is too long' }); } });
        res.on('end', () => {
          if (res.statusCode !== 200) return end({ ok: false, status: res.statusCode, error: `it answered ${res.statusCode}` });
          try { return end({ ok: true, status: 200, value: JSON.parse(text) }); } catch (e) { return end({ ok: false, status: 200, error: 'the answer is not JSON' }); }
        });
      });
    } catch (e) { return end({ ok: false, status: 0, error: e.message }); }
    req.on('timeout', () => { req.destroy(); end({ ok: false, status: 0, error: 'no answer in time' }); });
    req.on('error', (e) => end({ ok: false, status: 0, error: e.message }));
    return null;
  });
}
// One command on a machine over ssh, with an optional text on its standard input: {code, stdout, stderr}
function ssh(host, command, { input = null, timeoutMs = 30 * 1000 } = {}, deps = {}) {
  if (deps.ssh) return deps.ssh(host, command, input);
  return new Promise((resolve) => {
    const child = spawn('ssh', [...SSH, host, command], { stdio: ['pipe', 'pipe', 'pipe'] });
    let stdout = '';
    let stderr = '';
    const timer = setTimeout(() => child.kill('SIGKILL'), timeoutMs);
    child.stdout.on('data', (c) => { if (stdout.length < 2 * 1024 * 1024) stdout += c; });
    child.stderr.on('data', (c) => { if (stderr.length < 8192) stderr += c; });
    child.on('error', (e) => { clearTimeout(timer); resolve({ code: 255, stdout, stderr: e.message }); });
    child.on('close', (code) => { clearTimeout(timer); resolve({ code: code === null ? 255 : code, stdout, stderr }); });
    child.stdin.on('error', () => { /* the command ended before reading */ });
    child.stdin.end(input || '');
  });
}

// --- the models that answer ---------------------------------------------------------------------------------------------
// {configured, models: [{id, loaded}], live, at, error}: read from the routers, or the last list read when they are off.
// A router that does not answer while another does (its service is down) keeps its last list too.
const keptModels = () => {
  const kept = readJson(modelsFile());
  const ids = kept && Array.isArray(kept.models) ? kept.models.filter((id) => typeof id === 'string' && MODEL_ID.test(id)) : [];
  const urls = kept && kept.urls && typeof kept.urls === 'object' ? kept.urls : {};
  return { ids, urls, at: kept && Number(kept.at) ? Number(kept.at) : null };
};
async function served(deps = {}) {
  const { llmUrl, llmUrls } = placesOf(deps.workers);
  if (!llmUrl) return { configured: false, models: [], live: false, at: null, error: 'no CPU worker is set up (config/workers.json)' };
  const answers = await Promise.all(llmUrls.map((url) => getJson(`${url}/v1/models`, deps.timeoutMs || 4000, deps)));
  const lists = answers.map((r) => (r.ok && r.value && Array.isArray(r.value.data) ? r.value.data : null));
  const kept = keptModels();
  if (lists.some(Boolean)) {
    const found = new Map();
    lists.forEach((list, i) => {
      if (list) list.filter((m) => m && typeof m.id === 'string' && MODEL_ID.test(m.id)).forEach((m) => { if (!found.has(m.id)) found.set(m.id, { id: m.id, loaded: Boolean(m.status && m.status.value === 'loaded'), url: llmUrls[i] }); });
      else kept.ids.filter((id) => (kept.urls[id] || llmUrl) === llmUrls[i]).forEach((id) => { if (!found.has(id)) found.set(id, { id, loaded: false, url: llmUrls[i] }); });
    });
    const all = [...found.values()].sort((a, b) => a.id.localeCompare(b.id));
    const at = (deps.now || Date.now)();
    try { writeJson(modelsFile(), { at, models: all.map((m) => m.id), urls: Object.fromEntries(all.map((m) => [m.id, m.url])) }); } catch (e) { /* the list is still shown */ }
    return { configured: true, models: all.map((m) => ({ id: m.id, loaded: m.loaded })), live: true, at, error: null };
  }
  return { configured: true, models: kept.ids.map((id) => ({ id, loaded: false })), live: false, at: kept.at,
    error: kept.ids.length ? null : 'the DL360 does not answer and no list was read before: switch it on once (Jobs & services)' };
}
// The ids that can be asked, without waiting for a machine that is off: the kept list
function knownModels() {
  return keptModels().ids;
}
// The router a model is on (the kept list says; a list kept before 14 Dec 2026 names none: the row council's)
function urlOf(model, deps = {}) {
  const { llmUrl, llmUrls } = placesOf(deps.workers);
  const url = keptModels().urls[model];
  return llmUrls.includes(url) ? url : llmUrl;
}

// --- the files on the share ---------------------------------------------------------------------------------------------
let filesCache = { at: 0, value: null, pending: null };
// {configured, host, dir, size, free, files: [{path, size, at, done}], units: [active unit names], error}
function files(deps = {}, { fresh = false } = {}) {
  const { store } = placesOf(deps.workers);
  if (!store) return Promise.resolve({ configured: false, host: null, dir: null, size: null, free: null, files: [], units: [], error: 'no GPU worker is set up (config/workers.json)' });
  const now = (deps.now || Date.now)();
  if (!fresh && filesCache.value && now - filesCache.at < FILES_FRESH_MS) return Promise.resolve(filesCache.value);
  if (filesCache.pending) return filesCache.pending;
  const d = shellQuote(store.dir);
  const units = [UNIT, ...OTHER_UNITS];
  const command = `if [ -d ${d} ]; then echo DIR; df -B1 --output=size,avail ${d} | tail -1; find ${d} -maxdepth 4 -type f \\( -name '*.gguf' -o -name '*.gguf.done' \\) -printf '%s\\t%T@\\t%P\\n'; else echo NODIR; fi; echo ---; `
    + units.map((u) => `echo "${u} $(systemctl is-active ${u} 2>/dev/null)"`).join('; ');
  filesCache.pending = ssh(store.host, command, {}, deps).then((r) => {
    const base = { configured: true, host: store.host.replace(/^.*@/, ''), dir: store.dir, size: null, free: null, files: [], units: [], error: null };
    const [head, tail = ''] = r.stdout.split('\n---\n');
    const lines = head.split('\n').filter(Boolean);
    if (r.code !== 0 || !lines.length) base.error = `the GPU worker did not answer (${(r.stderr.trim().split('\n').pop() || `ssh ended with ${r.code}`).slice(0, 200)})`;
    else if (lines[0] !== 'DIR') base.error = `${store.dir} is not there on the GPU worker: is the share mounted?`;
    else {
      const [size, free] = (lines[1] || '').trim().split(/\s+/).map(Number);
      base.size = Number.isFinite(size) ? size : null;
      base.free = Number.isFinite(free) ? free : null;
      const done = new Set();
      const found = [];
      lines.slice(2).forEach((l) => {
        const [bytes, at, ...rest] = l.split('\t');
        const p = rest.join('\t');
        if (p.endsWith('.gguf.done')) done.add(p.slice(0, -5));
        else if (p) found.push({ path: p, size: Number(bytes) || 0, at: Math.round(Number(at) * 1000) || null });
      });
      base.files = found.map((f) => ({ ...f, marked: done.has(f.path) })).sort((a, b) => a.path.localeCompare(b.path));
    }
    base.units = tail.split('\n').map((l) => l.trim().split(/\s+/)).filter((p) => p[1] === 'active' || p[1] === 'activating').map((p) => p[0]);
    filesCache = { at: (deps.now || Date.now)(), value: base, pending: null };
    return base;
  });
  return filesCache.pending;
}

// --- Hugging Face -------------------------------------------------------------------------------------------------------
// The public model list: GGUF files llama.cpp runs, the most popular now first. {ok, models: [{repo, likes, downloads, created}]}
async function search(q, deps = {}) {
  const words = String(q || '').trim();
  if (words.length > 80 || /[^\w .:/+-]/.test(words)) return { ok: false, status: 400, message: 'search with at most 80 letters, digits, spaces and . - _ / :' };
  const r = await getJson(`${HF}/api/models?filter=gguf&apps=llama.cpp&sort=trendingScore&direction=-1&limit=20${words ? `&search=${encodeURIComponent(words)}` : ''}`, 20 * 1000, deps);
  if (!r.ok || !Array.isArray(r.value)) return { ok: false, status: 502, message: `Hugging Face did not answer the search (${r.error || 'an unexpected answer'})` };
  return { ok: true, status: 200, models: r.value.filter((m) => m && typeof m.id === 'string' && REPO.test(m.id)).map((m) => ({
    repo: m.id, likes: Number(m.likes) || 0, downloads: Number(m.downloads) || 0, created: typeof m.createdAt === 'string' ? m.createdAt.slice(0, 10) : null })) };
}
// A split file's parts belong together: "X-00001-of-00002.gguf" -> "X.gguf"
const wholeOf = (p) => p.replace(/-\d{5}-of-\d{5}(?=\.gguf$)/, '');
// The GGUF files of one repository, parts joined: {ok, repo, sets: [{name, paths, size}]}
async function repoFiles(repo, deps = {}) {
  if (!REPO.test(String(repo || ''))) return { ok: false, status: 400, message: 'a repository is written owner/name' };
  const r = await getJson(`${HF}/api/models/${repo}/tree/main?recursive=true`, 20 * 1000, deps);
  if (!r.ok || !Array.isArray(r.value)) return { ok: false, status: r.status === 404 || r.status === 401 ? 404 : 502, message: r.status === 404 || r.status === 401 ? `Hugging Face has no public repository ${repo}` : `Hugging Face did not list ${repo} (${r.error || 'an unexpected answer'})` };
  const sets = new Map();
  r.value.filter((f) => f && f.type === 'file' && typeof f.path === 'string' && GGUF_PATH.test(f.path) && Number.isFinite(Number(f.size))).forEach((f) => {
    const name = wholeOf(f.path);
    const s = sets.get(name) || { name, paths: [], size: 0 };
    s.paths.push(f.path);
    s.size += Number(f.size);
    sets.set(name, s);
  });
  const list = [...sets.values()].map((s) => ({ ...s, paths: s.paths.sort() })).sort((a, b) => a.name.localeCompare(b.name));
  return { ok: true, status: 200, repo, sets: list, sizes: Object.fromEntries(r.value.filter((f) => f && typeof f.path === 'string').map((f) => [f.path, Number(f.size) || 0])) };
}

// --- a download ---------------------------------------------------------------------------------------------------------
// The script the GPU worker runs: one file after the other, resumed, "<file>.done" when a file is whole.
const SCRIPT = `#!/usr/bin/env bash
# Model files from Hugging Face to the share, one after the other, ${RATE}B/s at most (written by the server's
# llmManager.js at each download; a partial file is resumed).  usage: llm-download.sh <repo> <folder> <path>...
repo="$1"; dir="$2"; shift 2
mkdir -p "$dir" && cd "$dir" || { echo "$(date -u +%FT%T) cannot use $dir"; exit 1; }
for path in "$@"; do
  file=\${path##*/}
  [ -f "$file.done" ] && continue
  echo "$(date -u +%FT%T) start $file"
  tries=0
  until curl -fL --retry 20 --retry-delay 30 --limit-rate ${RATE} -C - -sS -o "$file" "${HF}/$repo/resolve/main/$path"; do
    code=$?; tries=$((tries + 1))
    [ "$tries" -ge 200 ] && { echo "$(date -u +%FT%T) gave up on $file after $tries tries"; exit 1; }
    echo "$(date -u +%FT%T) curl exit $code on $file, again in 60 s"; sleep 60
  done
  touch "$file.done"; echo "$(date -u +%FT%T) done $file $(stat -c %s "$file") bytes"
done
echo "$(date -u +%FT%T) all done"
`;
const folderOf = (repo) => repo.split('/')[1].replace(/[-_.]?gguf$/i, '') || repo.split('/')[1];

// Start one: {ok, message, detail}. body {repo, paths: [...]}
async function download(body, user, deps = {}) {
  const b = body || {};
  const repo = String(b.repo || '');
  if (!REPO.test(repo)) return { ok: false, status: 400, message: 'a repository is written owner/name' };
  const paths = Array.isArray(b.paths) ? [...new Set(b.paths.map(String))] : [];
  if (!paths.length) return { ok: false, status: 400, message: 'tick at least one file' };
  if (paths.length > PATHS_MAX) return { ok: false, status: 400, message: `at most ${PATHS_MAX} files in one download` };
  if (paths.some((p) => !GGUF_PATH.test(p))) return { ok: false, status: 400, message: 'only .gguf files of the repository can be downloaded' };
  const { store } = placesOf(deps.workers);
  if (!store) return { ok: false, status: 503, message: 'no GPU worker is set up (config/workers.json)' };
  const listed = await repoFiles(repo, deps);
  if (!listed.ok) return listed;
  const missing = paths.find((p) => !Object.prototype.hasOwnProperty.call(listed.sizes, p));
  if (missing) return { ok: false, status: 400, message: `${repo} has no file ${missing}` };
  const names = paths.map((p) => p.split('/').pop());
  if (new Set(names).size !== names.length) return { ok: false, status: 400, message: 'two of the files have the same name: download them one at a time' };
  const there = await files(deps, { fresh: true });
  if (there.error) return { ok: false, status: 503, message: there.error };
  if (there.units.length) return { ok: false, status: 409, message: `a download is running on the GPU worker already (${there.units.join(', ')}): the line carries one at a time` };
  const folder = folderOf(repo);
  const have = Object.fromEntries(there.files.map((f) => [f.path, f]));
  const todo = paths.map((p, i) => ({ path: p, name: names[i], size: listed.sizes[p] })).filter((f) => !(have[`${folder}/${f.name}`] && have[`${folder}/${f.name}`].marked));
  if (!todo.length) return { ok: false, status: 409, message: `already on the share, in ${folder}/` };
  const need = todo.reduce((sum, f) => sum + Math.max(0, f.size - ((have[`${folder}/${f.name}`] || {}).size || 0)), 0);
  if (there.free !== null && need + SPARE_BYTES > there.free) return { ok: false, status: 409, message: `not enough room on the share: ${(need / 1e9).toFixed(1)} GB to download, ${(there.free / 1e9).toFixed(1)} GB free (10 GB is left free)` };
  const target = `${store.dir}/${folder}`;
  const script = `${store.scriptDir}/llm-download.sh`;
  const log = `${store.dir}/.llm-download.log`;
  const command = `mkdir -p ${shellQuote(store.scriptDir)} && cat > ${shellQuote(script)} && chmod 755 ${shellQuote(script)} && { systemctl reset-failed ${UNIT} 2>/dev/null; `
    + `systemd-run --unit=${UNIT} --description='Language model download to the share' -p StandardOutput=append:${log} -p StandardError=append:${log} `
    + `${shellQuote(script)} ${[repo, target, ...todo.map((f) => f.path)].map(shellQuote).join(' ')}; }`;
  const r = await ssh(store.host, command, { input: SCRIPT }, deps);
  if (r.code !== 0) return { ok: false, status: 502, message: `the download did not start on the GPU worker (${(r.stderr.trim().split('\n').pop() || `ssh ended with ${r.code}`).slice(0, 200)})` };
  const at = (deps.now || Date.now)();
  writeJson(downloadFile(), { repo, folder, files: todo, by: user, at });
  filesCache.at = 0;
  const hours = need / 950e3 / 3600;
  return { ok: true, status: 200, message: `Downloading ${todo.length} ${todo.length === 1 ? 'file' : 'files'} of ${repo} to ${folder}/ on the share: ${(need / 1e9).toFixed(1)} GB, about ${hours < 1.5 ? `${Math.max(1, Math.round(hours * 60))} minutes` : `${hours.toFixed(1)} hours`}`,
    detail: `${repo} ${todo.map((f) => f.path).join(' ')}` };
}
async function stopDownload(deps = {}) {
  const { store } = placesOf(deps.workers);
  if (!store) return { ok: false, status: 503, message: 'no GPU worker is set up (config/workers.json)' };
  const r = await ssh(store.host, `systemctl is-active ${UNIT} >/dev/null 2>&1 && systemctl stop ${UNIT} && echo stopped || echo idle`, {}, deps);
  filesCache.at = 0;
  if (r.code !== 0) return { ok: false, status: 502, message: 'the GPU worker did not answer' };
  return /stopped/.test(r.stdout) ? { ok: true, status: 200, message: 'Download stopped. What it fetched stays on the share; the same download resumes it.' }
    : { ok: false, status: 409, message: 'no download started from this page is running' };
}
// --- deleting files -----------------------------------------------------------------------------------------------------
// Delete model files of the share: {ok, message, detail}. body {paths: [...]}, each as the listing gives it (relative to
// the models folder). With each file goes its ".done" marker, and its folder when that is left empty.
async function remove(body, user, deps = {}) {
  const paths = Array.isArray((body || {}).paths) ? [...new Set(body.paths.map(String))] : [];
  if (!paths.length) return { ok: false, status: 400, message: 'name at least one file' };
  if (paths.length > PATHS_MAX) return { ok: false, status: 400, message: `at most ${PATHS_MAX} files at a time` };
  if (paths.some((p) => !GGUF_PATH.test(p) || p.split('/').some((part) => part === '.' || part === '..'))) return { ok: false, status: 400, message: 'only .gguf files of the models folder can be deleted' };
  const { store } = placesOf(deps.workers);
  if (!store) return { ok: false, status: 503, message: 'no GPU worker is set up (config/workers.json)' };
  const there = await files(deps, { fresh: true });
  if (there.error) return { ok: false, status: 503, message: there.error };
  if (there.units.length) return { ok: false, status: 409, message: `a download is running on the GPU worker (${there.units.join(', ')}): delete when it is done or stopped` };
  const have = Object.fromEntries(there.files.map((f) => [f.path, f]));
  const missing = paths.find((p) => !have[p]);
  if (missing) return { ok: false, status: 404, message: `${missing} is not on the share` };
  // a split file is one model: its parts go together or not at all
  const alone = paths.find((p) => wholeOf(p) !== p && there.files.some((f) => wholeOf(f.path) === wholeOf(p) && !paths.includes(f.path)));
  if (alone) return { ok: false, status: 400, message: `${alone} is one part of a split file: delete its parts together` };
  const bytes = paths.reduce((sum, p) => sum + have[p].size, 0);
  const q = paths.map(shellQuote).join(' ');
  const command = `cd ${shellQuote(store.dir)} || exit 5; for f in ${q}; do [ -f "$f" ] && [ ! -L "$f" ] || { echo "MISSING $f"; exit 3; }; `
    + `grep -lsF -- "$PWD/$f" /proc/[0-9]*/maps 2>/dev/null | grep -q . && { echo "INUSE $f"; exit 4; }; done; `
    + `for f in ${q}; do rm -f -- "$f" "$f.done" || exit 6; case "$f" in */*) rmdir --ignore-fail-on-non-empty -- "\${f%/*}" 2>/dev/null;; esac; done; echo DELETED`;
  const r = await ssh(store.host, command, {}, deps);
  filesCache.at = 0;
  const said = (r.stdout.trim().split('\n').pop() || '');
  if (r.code === 3) return { ok: false, status: 404, message: `${said.replace(/^MISSING /, '')} is not on the share any more: nothing deleted` };
  if (r.code === 4) return { ok: false, status: 409, message: `${said.replace(/^INUSE /, '')} is open in a program on the GPU worker: nothing deleted` };
  if (r.code !== 0 || said !== 'DELETED') return { ok: false, status: 502, message: `not deleted on the GPU worker (${(r.stderr.trim().split('\n').pop() || `ssh ended with ${r.code}`).slice(0, 200)})` };
  return { ok: true, status: 200, message: `Deleted ${paths.length} ${paths.length === 1 ? 'file' : 'files'} from the share (${(bytes / 1e9).toFixed(1)} GB).`, detail: paths.join(' ') };
}

// The last download started here against the files that are there: {repo, folder, by, at, running, files: [{name, size, have, done}]}
function downloadView(there) {
  const d = readJson(downloadFile());
  if (!d || !Array.isArray(d.files)) return null;
  const have = Object.fromEntries((there.files || []).map((f) => [f.path, f]));
  const list = d.files.map((f) => {
    const h = have[`${d.folder}/${f.name}`];
    return { name: String(f.name), size: Number(f.size) || 0, have: h ? h.size : 0, done: Boolean(h && h.marked) };
  });
  return { repo: String(d.repo), folder: String(d.folder), by: String(d.by || ''), at: Number(d.at) || null, running: (there.units || []).includes(UNIT), files: list };
}

// The page: the models that answer, the files, the download
async function view(deps = {}) {
  const [models, there] = await Promise.all([served(deps), files(deps)]);
  return { models, store: there, download: there.configured ? downloadView(there) : null,
    otherDownload: (there.units || []).filter((u) => u !== UNIT), rate: RATE };
}

// --- asking a model -----------------------------------------------------------------------------------------------------
// One question to one model of the router, streamed so that the wait can be shown: resolves {ok, content, thinking
// (characters), error}. onProgress({thinking, answer}) with the characters so far. No time limit of its own on the
// first byte (a model is loaded and the prompt read first, minutes on the DL360): `signal` ends it.
function ask(model, prompt, { maxTokens = 8000, temperature = 0.2, signal = null, onProgress = null } = {}, deps = {}) {
  if (deps.ask) return deps.ask(model, prompt, { signal, onProgress });
  const llmUrl = urlOf(model, deps);
  if (!llmUrl) return Promise.resolve({ ok: false, error: 'no CPU worker is set up (config/workers.json)' });
  return new Promise((resolve) => {
    let done = false;
    let content = '';
    let thinking = 0;
    let buffer = '';
    const end = (v) => { if (!done) { done = true; resolve(v); } };
    const payload = JSON.stringify({ model, messages: [{ role: 'user', content: prompt }], temperature, max_tokens: maxTokens, stream: true });
    const u = new URL(`${llmUrl}/v1/chat/completions`);
    const req = (u.protocol === 'https:' ? https : http).request({ hostname: u.hostname, port: u.port, path: u.pathname, method: 'POST',
      headers: { 'Content-Type': 'application/json', 'Content-Length': Buffer.byteLength(payload), Accept: 'text/event-stream' } }, (res) => {
      res.setEncoding('utf-8');
      if (res.statusCode !== 200) {
        let text = '';
        res.on('data', (c) => { if (text.length < 2000) text += c; });
        res.on('end', () => end({ ok: false, error: `the model's server answered ${res.statusCode}: ${text.replace(/\s+/g, ' ').slice(0, 200)}` }));
        return;
      }
      res.on('data', (chunk) => {
        buffer += chunk;
        let cut = buffer.indexOf('\n');
        while (cut >= 0) {
          const line = buffer.slice(0, cut).trim();
          buffer = buffer.slice(cut + 1);
          cut = buffer.indexOf('\n');
          if (!line.startsWith('data:')) continue;
          const data = line.slice(5).trim();
          if (data === '[DONE]') continue;
          let delta = null;
          try { delta = (JSON.parse(data).choices || [])[0].delta || null; } catch (e) { delta = null; }
          if (!delta) continue;
          if (typeof delta.reasoning_content === 'string') thinking += delta.reasoning_content.length;
          if (typeof delta.content === 'string' && content.length < 200000) content += delta.content;
          if (onProgress) onProgress({ thinking, answer: content.length });
        }
      });
      res.on('end', () => end(content.trim() ? { ok: true, content, thinking } : { ok: false, error: `the model gave no answer${thinking ? ` (it used all its ${maxTokens} tokens thinking)` : ''}` }));
      res.on('error', (e) => end({ ok: false, error: `the answer broke off: ${e.message}` }));
    });
    req.on('error', (e) => end({ ok: false, error: signal && signal.aborted ? 'stopped' : `the model's server could not be reached: ${e.message}` }));
    if (signal) signal.addEventListener('abort', () => { req.destroy(new Error('stopped')); end({ ok: false, error: 'stopped' }); }, { once: true });
    req.end(payload);
  });
}

// The routes (administrator only; system.js passes its guard, form token, JSON body and audit log).
function install(app, { guard, jsonBody, csrf, safe, json, reply, audit }) {
  app.get('/api/admin/llm', guard, safe(async (req, res) => json(res, await view())));
  app.get('/api/admin/llm/search', guard, safe(async (req, res) => {
    const r = await search(req.query.q);
    return r.ok ? json(res, { models: r.models }) : json(res, { error: r.message }, r.status);
  }));
  app.get('/api/admin/llm/repo', guard, safe(async (req, res) => {
    const r = await repoFiles(String(req.query.repo || ''));
    return r.ok ? json(res, { repo: r.repo, sets: r.sets }) : json(res, { error: r.message }, r.status);
  }));
  app.post('/api/admin/llm/download', guard, jsonBody, csrf, safe(async (req, res) => {
    const r = await download(req.body, req.user.name);
    if (r.ok && audit) audit.record('llm.download', req, req.user.name, r.detail);
    return reply(res, r);
  }));
  app.post('/api/admin/llm/download/stop', guard, jsonBody, csrf, safe(async (req, res) => {
    const r = await stopDownload();
    if (r.ok && audit) audit.record('llm.download.stopped', req, req.user.name, '');
    return reply(res, r);
  }));
  app.post('/api/admin/llm/delete', guard, jsonBody, csrf, safe(async (req, res) => {
    const r = await remove(req.body, req.user.name);
    if (r.ok && audit) audit.record('llm.file.deleted', req, req.user.name, r.detail);
    return reply(res, r);
  }));
}

module.exports = {
  UNIT, RATE, served, knownModels, files, search, repoFiles, download, stopDownload, remove, view, ask, install, placesOf, folderOf, urlOf,
  _internals: { useDir: (d) => { DIR = d; filesCache = { at: 0, value: null, pending: null }; }, wholeOf, SCRIPT },
};
