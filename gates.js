// gates.js - the champion/challenger gate's decisions (src/TuningGate.py) for the admin section's Tuning gates and
// This week pages (21 Oct 2026, admin plan 3.3). This weekend's decisions are read from
// bestParams_<game>.json["tuningGate"] at the checkout's root; earlier weekends' from git: the tuners' own
// "Saving latest <tuner> hyperopt" commits (Helpers.git_push), read with `git show <sha>:bestParams_<game>.json`.
//
// Which tuner decided a row. A record written since 21 Oct 2026 names the script that wrote it ("tuner",
// TuningGate.challenge). An older one is attributed by its row's family - the rows each tuner gates, named exactly
// as the tuners write them - and only when an independent fact agrees: the tuner commit that first carries the
// record, or else the scheduler run whose window holds its date. When the two disagree, or nothing confirms the
// family, the record is "unattributed" - never a guess from times alone (admin plan decision 5: three prototypes
// disagreed per tuner, one of them by pulling records decided a minute after a run into it).
//
// git runs through execFile with fixed arguments (no shell): a sha must be 40 hex digits and a game a plain name,
// every call has a timeout, at most four run at once, and nothing waits on git when it is missing or slow - the
// pages then say the history is not available. What a commit holds never changes, so a file is read once per sha;
// the list of commits once per HEAD.
'use strict';

const fs = require('fs');
const path = require('path');
const { execFile } = require('child_process');
const brussels = require('./brussels');

const GIT_TIMEOUT_MS = 5000;
const GIT_PARALLEL = 4;
const HEAD_TTL_MS = 30 * 1000;      // how long a HEAD read is trusted before the commit list is checked again
const COMMITS_SCANNED = 200;        // tuner commits (six a weekend since 26 Oct 2026 - the keno step commits too): ~33 weekends
const WEEKENDS_SHOWN = 4;
const DECISIONS = ['replaced', 'kept', 'reverted'];

// The tuners in chain order: the label the pages use, the scheduler job, the script (a record's "tuner"), the
// commit subject's middle part, and the rows each one gates (HyperoptStatistics STRATEGY_DISPLAY_NAMES and
// KenoSubsetTuning, HyperoptBoost STRATEGY_DISPLAY_NAMES, HyperoptRLTicket TICKET_ROW / POSITION_ROW,
// HyperoptEnsemble ROW_NAME, HyperoptQuantum VARIANT_ROWS). A row not named here has no family.
// Two steps run HyperoptStatistics.py since 26 Oct 2026: the keno sub-selection step (-g keno -s KenoSubsetTuning,
// its own job after the retrain) took the KenoSubsetTuning row over from the statistical job. Its records still say
// "HyperoptStatistics" and its commits "statistical", so the row tells the two apart - the keno step's from `since` (a
// Brussels day, jobs.js's own for the job) on, the statistical job's before: each run's drawer counts its own decisions.
const TUNERS = [
  { tuner: 'statistical', job: 'hyperoptStatistics', script: 'HyperoptStatistics', commit: 'statistical',
    rows: ['Markov Model', 'MarkovMonteCarlo Model', 'MarkovBayesian Model', 'MarkovBayesianEnhanched Model', 'PoissonMonteCarlo Model',
      'PoissonMarkov Model', 'LaplaceMonteCarlo Model', 'HybridStatisticalModel', 'GARCH Model', 'Regime HMM Model', 'KenoSubsetTuning'] },
  { tuner: 'boosting', job: 'hyperoptBoost', script: 'HyperoptBoost', commit: 'boosting',
    rows: ['XGBoost Model', 'XGBoostMultiLabel Model', 'LightGBM Model', 'LightGBMMultiLabel Model', 'CatBoost Model', 'CatBoostMultiLabel Model'] },
  { tuner: 'RL ticket', job: 'hyperoptRLTicket', script: 'HyperoptRLTicket', commit: 'RL ticket', rows: ['RL Ticket Model', 'RL Position Model'] },
  { tuner: 'ensemble', job: 'hyperoptEnsemble', script: 'HyperoptEnsemble', commit: 'subset ensemble', rows: ['SubsetEnsemble Model'] },
  { tuner: 'quantum', job: 'hyperoptQuantum', script: 'HyperoptQuantum', commit: 'quantum', rows: ['QuantumMetaLearner Model', 'QuantumVQC Model', 'ClassicalSVM Model'] },
  { tuner: 'keno sub-selections', job: 'kenoSubsetTuning', script: 'HyperoptStatistics', commit: 'statistical', rows: ['KenoSubsetTuning'], since: '2026-10-26' },
];
const SAVE_SUBJECT = /^Saving latest (.+) hyperopt$/;
const SHA = /^[0-9a-f]{40}$/;
const GAME = /^[a-z0-9]+$/;

// The tuner gating a row at ms (a decision's time; null: now): the last one naming it that gated it by then.
const familyOf = (row, ms = null) => {
  const day = ms === null ? null : brussels.dayOf(ms);
  const named = TUNERS.filter((t) => t.rows.includes(row) && !(t.since && day !== null && day < t.since));
  return named.length ? named[named.length - 1].tuner : null;
};
// The tuner a script wrote a record as: of the tuners running that script, the row's at the record's time, else the
// first (HyperoptStatistics.py without -s is the statistical job).
const tunerOfScript = (script, row = null, ms = null) => {
  const name = path.basename(String(script || '')).replace(/\.py$/, '');
  const named = TUNERS.filter((t) => t.script === name);
  const family = row === null ? null : familyOf(row, ms);
  return (named.find((t) => t.tuner === family) || named[0] || {}).tuner || null;
};
const commitOf = (tuner) => (TUNERS.find((t) => t.tuner === tuner) || {}).commit || null;
const tunerOfSubject = (subject) => {
  const m = SAVE_SUBJECT.exec(String(subject || '').trim());
  return m ? (TUNERS.find((t) => t.commit === m[1]) || {}).tuner || null : null;
};
const tunerOfJob = (job) => (TUNERS.find((t) => t.job === job) || {}).tuner || null;
// The weekend a decision or a commit belongs to, named by its Saturday (Brussels): the chain starts on Saturday and
// can run into Monday; a hand run during the week counts with the weekend before it.
const weekendOf = (ms) => brussels.lastWeekday(ms, 6);
const dateOf = (record) => { const ms = Date.parse(record && record.date); return Number.isFinite(ms) ? ms : null; };

// --- this weekend: the working tree -------------------------------------------------
const gatesOf = (served) => (served && served.tuningGate && typeof served.tuningGate === 'object' && !Array.isArray(served.tuningGate) ? served.tuningGate : {});
// One game's tuningGate records, parsed once per change of its file; null when the file is missing. A tuner writes
// the file in place, so a read can catch it half written: a file that does not parse keeps the last good records (and
// is read again on its next change), as ranking.js does with modelPerformance.json.
const fileCache = new Map();   // file -> {stamp, gates}
function readGates(root, game) {
  const file = path.join(root, `bestParams_${game}.json`);
  let stamp;
  try { const s = fs.statSync(file); stamp = `${s.mtimeMs}:${s.size}`; } catch (e) { fileCache.delete(file); return null; }
  const hit = fileCache.get(file);
  if (hit && hit.stamp === stamp) return hit.gates;
  let gates;
  try { gates = gatesOf(JSON.parse(fs.readFileSync(file, 'utf-8'))); } catch (e) { gates = hit ? hit.gates : null; }
  fileCache.set(file, { stamp, gates });
  return gates;
}
// The mtime/size signature of the files readGates reads, for a caller's own cache.
const stampOf = (root, games) => games.map((g) => { try { const s = fs.statSync(path.join(root, `bestParams_${g}.json`)); return `${s.mtimeMs}:${s.size}`; } catch (e) { return 'none'; } }).join('|');

// --- the numbers of one decision ---------------------------------------------------------
const num = (x) => { const v = Number(x); return x === null || x === undefined || x === '' || typeof x === 'boolean' || !Number.isFinite(v) ? null : v; };
// What a margin's standard error was taken in (TuningGate.comparison_se, since 2026-12-22): of the paired day-by-day
// difference against the reference, of the two scores' own standard errors (no day series on one side), or the
// challenger's own (a reference without one)
const BASES = ['paired', 'unpaired', 'own'];
// Scored draws dated after the install before a served set's out-of-sample score is given (TuningGate.OOS_MIN_DAYS)
const OOS_MIN_DAYS = 20;
// The margin against one reference, from a record's "margins" (since 2026-12-22); null when the record has none for it
function referenceMargin(record, name) {
  const all = record && record.margins && typeof record.margins === 'object' && !Array.isArray(record.margins) ? record.margins : null;
  const m = all && all[name] && typeof all[name] === 'object' ? all[name] : null;
  // factor: the standard errors the margin is ("se_factor") - the record's margin_total_se, widened on a short paired
  // window to the Student-t value for the days both sides were scored (TuningGate.small_sample_se)
  return m ? { margin: num(m.margin), se: num(m.se), basis: BASES.includes(m.basis) ? m.basis : null, days: num(m.days), meanDiff: num(m.mean_diff), factor: num(m.se_factor) } : null;
}
// A record's out-of-sample side (since 2026-12-22): the incumbent's score on the draws dated after the record that
// installed it ("incumbent_oos"), and that install. null on an older record - its served parameters' install is not
// known, so nothing can be counted from it: the figure is read forward from the first record that carries one.
function outOfSample(record) {
  const o = record && record.incumbent_oos && typeof record.incumbent_oos === 'object' ? record.incumbent_oos : null;
  if (!o) return null;
  const since = Date.parse(o.since);
  return { score: num(o.score), mean: num(o.mean), se: num(o.se), days: num(o.days) === null ? 0 : num(o.days), needed: num(o.needed) === null ? OOS_MIN_DAYS : num(o.needed),
    since: Number.isFinite(since) ? new Date(since).toISOString().replace(/\.\d{3}Z$/, 'Z') : null,
    // 'installed': the gate wrote these parameters then; 'first seen': the first record that follows installs found them served
    kind: o.kind === 'installed' || o.kind === 'first seen' ? o.kind : null,
    basis: o.basis === 'dates' || o.basis === 'index' ? o.basis : null, reason: typeof o.reason === 'string' && o.reason ? o.reason : null };
}
function installOf(record) {
  const i = record && record.installed && typeof record.installed === 'object' ? record.installed : null;
  const at = i ? Date.parse(i.date) : NaN;
  if (!i || !Number.isFinite(at)) return null;
  return { date: new Date(at).toISOString().replace(/\.\d{3}Z$/, 'Z'), kind: i.kind === 'installed' ? 'installed' : 'first seen' };
}
// What a record says, as numbers: the three scores with their standard errors and the days each was scored on, the
// margin and the bar the challenger had to clear (decide(): the better scored reference plus the margin), and the
// challenger's gain in its own standard errors - over the incumbent, over the better reference, and over the bar
// (the one that decided). null wherever a side was not scored. A keno capped-profit score (TuningScore, since 7 Oct
// 2026) is the capped profit above a fair ticket of the same size, not money: such a side carries the fair ticket's
// own capped value (fairPerBet) and the raw, uncapped profit per bet in EUR (profitPerBet) next to its score.
function describe(row, record) {
  const r = record || {};
  const side = (score, tuning) => {
    const t = tuning || {};
    const out = { score: num(score), se: num(t.score_se), days: num(t.days) };
    if (num(t.fair_capped_per_bet) !== null) { out.fairPerBet = num(t.fair_capped_per_bet); out.profitPerBet = num(t.profit_per_bet); }
    return out;
  };
  const ch = side(r.challenger, r.challenger_tuning);
  const inc = side(r.incumbent, r.incumbent_tuning);
  const def = side(r.default, r.default_tuning);
  const margin = num(r.margin) === null ? 0 : num(r.margin);
  // an input-blind reference blocks nothing (TuningGate variety), so it sets no bar either (2026-12-23)
  const blind = r.variety && Array.isArray(r.variety.blind_references) ? r.variety.blind_references : [];
  const refs = [blind.includes('incumbent') ? null : inc.score, blind.includes('default') ? null : def.score].filter((x) => x !== null);
  const best = refs.length ? Math.max(...refs) : null;
  // Since 2026-12-22 a record says how much choosing its margin allows for (the best of nTrials scored trials:
  // selectionSe standard errors, on top of the k the tuner asks) and carries the margin against each reference, in
  // standard errors of the paired day-by-day difference where both sides have a day series. The bar is then the
  // highest of (reference + its own margin); on an older record the better reference + the one margin, as before.
  const selectionAware = num(r.margin_total_se) !== null;
  const margins = selectionAware ? { incumbent: referenceMargin(r, 'incumbent'), default: referenceMargin(r, 'default') } : null;
  const barOf = (side, m) => (side.score === null || blind.includes(side === inc ? 'incumbent' : 'default') ? null : side.score + (m && m.margin !== null ? m.margin : margin));
  const bars = margins ? [barOf(inc, margins.incumbent), barOf(def, margins.default)].filter((x) => x !== null) : [];
  const bar = best === null ? null : (bars.length ? Math.max(...bars) : best + margin);
  const used = margins ? [margins.incumbent, margins.default].filter(Boolean) : [];
  const bases = [...new Set(used.map((m) => m.basis).filter(Boolean))];
  const measured = used.some((m) => m.margin !== null) || (!used.length && Boolean(ch.se));
  const per = (gain) => (ch.score !== null && gain !== null && ch.se ? (ch.score - gain) / ch.se : null);
  const at = dateOf(r);
  const oos = outOfSample(r);
  const byHand = Boolean(r.applied && typeof r.applied === 'object' && r.applied.what === 'challenger');
  return {
    row, decision: DECISIONS.includes(r.decision) ? r.decision : null, date: at === null ? null : new Date(at).toISOString().replace(/\.\d{3}Z$/, 'Z'),
    weekend: at === null ? null : weekendOf(at), script: r.tuner ? String(r.tuner) : null,
    kind: ((r.challenger_tuning || {}).kind) || null, windowDays: num(r.window_days),
    // the lockbox days the scores left out (since 26 Oct 2026; null on an older record): counted out of the window
    // ('window', a row tuner's), or out of the quantum tuner's score table before its holdout was cut ('table')
    lockboxDays: num(r.lockbox_days_withheld),
    lockboxFrom: num(r.lockbox_days_withheld) === null ? null : (r.lockbox_withheld_from === 'table' ? 'table' : 'window'),
    runTrials: num(r.run_trials), studyTrials: num(r.study_trials),
    challenger: ch, incumbent: inc, default: def, margin,
    // the margin in the challenger's own standard errors: 1 for the tuners that ask for one SE (2.5 the quantum tuner
    // since 27 Oct 2026), 0 for "any gain"; null without a challenger SE. On a record since 2026-12-22 that asked for
    // k: the k itself - what sits on top of the selection term (the margin is no longer k x the challenger's own SE,
    // see marginTotalSe and margins) - or null when nothing could measure the margin (kept for want of one)
    marginSe: selectionAware && num(r.margin_se) > 0 ? (measured ? num(r.margin_se) : null) : (ch.se ? margin / ch.se : null),
    // what the tuner asked for (TuningGate "margin_se", since 27 Oct 2026; null before): k standard errors. A record
    // with k > 0 and no challenger SE was kept for that reason (the gate fails closed) - not a margin-0 decision
    marginK: num(r.margin_se),
    // the margin of the revert's default-over-incumbent comparison ("revert_margin", since 27 Oct 2026): 0 for the
    // statistical, RL and ensemble tuners (the default is not picked from trials), the challenger's margin for
    // boosting and quantum; null on an older record, whose revert took the challenger's margin
    revertMargin: num(r.revert_margin),
    // since 2026-12-22 (null / false on an older record): the trials the challenger is the best of, what being chosen
    // among them is worth in standard errors (the expected maximum of nTrials standard normals), that plus k, the
    // margin against each reference with its standard error and basis, and the one basis when both agree ('mixed' else)
    selectionAware, nTrials: selectionAware ? num(r.n_trials) : null, selectionSe: selectionAware ? num(r.selection_se) : null,
    marginTotalSe: num(r.margin_total_se), margins, marginBasis: bases.length === 1 ? bases[0] : (bases.length ? 'mixed' : null),
    // the two kinds of score. The challenger's, the incumbent's and the default's above are in-sample on every record,
    // old or new: scored on the window the decision is taken on, which is all but the newest draws of the window the
    // incumbent was picked on. servedScoreOos is the other kind: the served parameters' score on the draws dated after
    // the record that installed them, null until OOS_MIN_DAYS of them were scored (oos: how far that is, and why not)
    // A run's best applied by hand against the gate (hyperopts.js: applied.what 'challenger') serves other parameters
    // than the ones this record scored out of sample: no figure then, until the row's next decision.
    sample: 'in-sample', servedScoreOos: byHand ? null : num(r.servedScoreOos),
    oos: oos && byHand ? { ...oos, score: null, mean: null, se: null, reason: 'the run\'s best was applied by hand after this decision: counted again from the row\'s next decision' } : oos,
    installed: installOf(r),
    // the RL Position row: whether the served sizing sits out (HyperoptRLTicket.position_sit_out) and why; null on
    // every other row and on a record that has no sit-out
    sitOut: r.sit_out === true ? true : (r.sit_out === false ? false : null),
    sitOutReason: typeof r.sit_out_reason === 'string' && r.sit_out_reason ? r.sit_out_reason : null,
    bar, gainSe: per(inc.score), gainBestSe: per(best), gainBarSe: per(bar),
  };
}

// --- who decided it ---------------------------------------------------------------------
// carrier: the tuner commit that first carries this record ({sha, tuner}); run: the scheduler run whose window holds
// its date ({tuner, job}). Both optional.
function attribute(row, record, { carrier = null, run = null } = {}) {
  const at = dateOf(record);
  if (record && record.tuner) {
    const tuner = tunerOfScript(record.tuner, row, at);
    return tuner ? { tuner, by: 'record' } : { tuner: 'unattributed', by: 'record', why: `written by ${record.tuner}, not a known tuner` };
  }
  const family = familyOf(row, at);
  if (!family) return { tuner: 'unattributed', why: 'no tuner gates a row of this name' };
  const evidence = carrier ? { tuner: carrier.tuner, by: 'commit' } : (run ? { tuner: run.tuner, by: 'run' } : null);
  if (!evidence) return { tuner: 'unattributed', family, why: 'no tuner commit or scheduler run confirms the row\'s family' };
  // a commit names its subject's first tuner: the keno step commits as "statistical" too
  const agrees = evidence.by === 'commit' ? commitOf(evidence.tuner) === commitOf(family) : evidence.tuner === family;
  if (!agrees) return { tuner: 'unattributed', family, why: `the row is a ${family} row but the ${evidence.by} is the ${evidence.tuner} tuner's` };
  return { tuner: family, by: `family + ${evidence.by}` };
}
// The scheduler run whose own window holds a decision; a minute of slack only when no run's window does (the gate's
// date is taken before the tuner writes and commits). runs: [{key, at, finishedAt}] of config/scheduler.json.
function runOf(ms, runs) {
  const tuned = (runs || []).filter((h) => tunerOfJob(h.key) && Number.isFinite(h.at) && Number.isFinite(h.finishedAt));
  const within = (pad) => tuned.find((h) => h.at - pad <= ms && ms <= h.finishedAt + pad) || null;
  const hit = within(0) || within(60 * 1000);
  return hit ? { tuner: tunerOfJob(hit.key), job: hit.key } : null;
}

// --- git -------------------------------------------------------------------------------------
let active = 0;
const queued = [];
function pooled(task) {
  return new Promise((resolve, reject) => {
    const run = () => {
      active += 1;
      Promise.resolve().then(task).then(resolve, reject).finally(() => {
        active -= 1;
        const next = queued.shift();
        if (next) next();
      });
    };
    if (active < GIT_PARALLEL) run(); else queued.push(run);
  });
}
function git(root, args) {
  return pooled(() => new Promise((resolve, reject) => {
    execFile('git', args, {
      cwd: root, timeout: GIT_TIMEOUT_MS, maxBuffer: 32 * 1024 * 1024, encoding: 'utf8', windowsHide: true,
      env: { PATH: process.env.PATH || '/usr/local/bin:/usr/bin:/bin', HOME: process.env.HOME || '/root', LANG: 'C', GIT_TERMINAL_PROMPT: '0' },
    }, (error, stdout, stderr) => {
      if (error) { error.stderr = String(stderr || ''); reject(error); } else resolve(stdout);
    });
  }));
}
const heads = new Map();   // root -> {at, sha}
const forgetHeads = () => heads.clear();   // for the tests: read HEAD again on the next call
async function headOf(root) {
  const hit = heads.get(root);
  if (hit && Date.now() - hit.at < HEAD_TTL_MS) return hit.sha;
  const sha = String(await git(root, ['rev-parse', 'HEAD'])).trim();
  if (!SHA.test(sha)) throw new Error('git rev-parse HEAD did not name a commit');
  heads.set(root, { at: Date.now(), sha });
  return sha;
}
// The tuners' save commits reachable from HEAD, oldest first: {sha, at (committer time, ms), tuner, weekend}.
const commitLists = new Map();   // root -> {head, commits}
async function saveCommits(root) {
  const head = await headOf(root);
  const hit = commitLists.get(root);
  if (hit && hit.head === head) return hit.commits;
  const out = await git(root, ['log', `-n${COMMITS_SCANNED}`, '--format=%H%x09%ct%x09%s', '--grep=^Saving latest ', head]);
  const commits = String(out).split('\n').map((line) => line.split('\t')).filter((p) => p.length >= 3 && SHA.test(p[0]))
    .map(([sha, ct, ...subject]) => ({ sha, at: Number(ct) * 1000, tuner: tunerOfSubject(subject.join('\t')) }))
    .filter((c) => c.tuner && Number.isFinite(c.at))
    .map((c) => ({ ...c, weekend: weekendOf(c.at) }))
    .sort((a, b) => a.at - b.at);
  commitLists.set(root, { head, commits });
  return commits;
}
// One game's records at a commit, kept small ({row: {date, decision}}); null when the file is not in that commit, or
// is there but not JSON (Python's json.dump writes NaN): facts about the commit, kept - read once per sha and game, a
// commit never changes. Any other failure (a timeout, no git, a git that exits for another reason - a read racing a
// repack) is not cached, so the next request tries again.
const NOT_IN_COMMIT = /does not exist in|exists on disk, but not in/;
const blobs = new Map();   // root@sha:game -> Promise
function gatesAt(root, sha, game) {
  if (!SHA.test(String(sha)) || !GAME.test(String(game))) return Promise.resolve(null);
  const key = `${root}@${sha}:${game}`;
  if (!blobs.has(key)) {
    const read = git(root, ['show', `${sha}:bestParams_${game}.json`]).then((text) => {
      let parsed;
      try { parsed = JSON.parse(text); } catch (e) { return null; }
      const out = {};
      Object.entries(gatesOf(parsed)).forEach(([row, r]) => { out[row] = { date: dateOf(r), decision: r && DECISIONS.includes(r.decision) ? r.decision : null }; });
      return out;
    }, (error) => {
      if (typeof error.code === 'number' && !error.killed && NOT_IN_COMMIT.test(error.stderr || '')) return null;
      blobs.delete(key);
      throw error;
    });
    blobs.set(key, read);
  }
  return blobs.get(key);
}

// --- the weekends --------------------------------------------------------------------------
// current: {game: tuningGate records} of the working tree. Answers
//   weekends   the last WEEKENDS_SHOWN weekends with decisions, newest first (their Saturdays)
//   decisions  {game: {row: [decision or null per weekend]}} - null: that weekend did not decide the row (its record
//              there is from an earlier weekend, or it has none)
//   carriers   {game: {row: {sha, tuner}}}: the tuner commit that first carries each current record
//   commits    the tuner commits read; error: why git could not be read (then only the working tree's weekend)
// This weekend - the working tree's newest - is read from the working tree; each earlier one from its last tuner commit,
// which carries every tuner's records of that weekend (each commit adds everything the working tree changed).
async function history(root, games, current, { weekends: shown = WEEKENDS_SHOWN } = {}) {
  const safeGames = games.filter((g) => GAME.test(g));
  const ownWeekends = new Set();
  safeGames.forEach((g) => Object.values(current[g] || {}).forEach((r) => { const ms = dateOf(r); if (ms !== null) ownWeekends.add(weekendOf(ms)); }));
  const newest = [...ownWeekends].sort().pop() || null;
  let commits = [];
  let error = null;
  try { commits = await saveCommits(root); } catch (e) { error = gitError(e); }
  const weekends = [...new Set([...commits.map((c) => c.weekend), ...(newest ? [newest] : [])])]
    .filter((w) => !newest || w <= newest).sort().reverse().slice(0, shown);
  const lastOf = (w) => commits.filter((c) => c.weekend === w).pop() || null;
  const decisions = {};
  const carriers = {};
  await Promise.all(safeGames.map(async (game) => {
    const rows = {};
    const own = current[game] || {};
    // each earlier weekend's records, from its last tuner commit
    const earlier = await Promise.all(weekends.map(async (w) => {
      if (w === newest) return null;
      const c = lastOf(w);
      if (!c || error) return undefined;
      try { return await gatesAt(root, c.sha, game); } catch (e) { error = error || gitError(e); return undefined; }
    }));
    const names = new Set(Object.keys(own));
    earlier.forEach((g) => Object.keys(g || {}).forEach((row) => names.add(row)));
    names.forEach((row) => {
      rows[row] = weekends.map((w, i) => {
        if (w === newest) { const ms = dateOf(own[row]); return own[row] && ms !== null && weekendOf(ms) === w ? own[row].decision || null : null; }
        const at = earlier[i];
        if (at === undefined) return undefined;   // that weekend could not be read
        const r = at && at[row];
        return r && r.date !== null && weekendOf(r.date) === w ? r.decision : null;
      });
    });
    decisions[game] = rows;
    // the first tuner commit of a record's own weekend that carries it, date for date
    const found = {};
    const byWeekend = {};
    Object.entries(own).forEach(([row, r]) => { const ms = dateOf(r); if (ms !== null) (byWeekend[weekendOf(ms)] = byWeekend[weekendOf(ms)] || []).push([row, ms]); });
    await Promise.all(Object.entries(byWeekend).map(async ([w, recs]) => {
      const inWeekend = commits.filter((c) => c.weekend === w);
      let files;
      try { files = await Promise.all(inWeekend.map((c) => gatesAt(root, c.sha, game))); } catch (e) { error = error || gitError(e); return; }
      recs.forEach(([row, ms]) => {
        const k = files.findIndex((f) => f && f[row] && f[row].date === ms);
        if (k >= 0) found[row] = { sha: inWeekend[k].sha, tuner: inWeekend[k].tuner };
      });
    }));
    carriers[game] = found;
  }));
  return { weekends, newest, decisions, carriers, commits: commits.length, error };
}
// Why git could not be read, in a fixed phrase for the page (git's own words can name the checkout's path, a parse
// error quotes the file); the full message goes to the server log.
const gitError = (e, who = 'gates.js') => {
  console.error(`[${new Date().toISOString()}] ${who}: git:`, String((e && (e.stderr || e.message)) || e).trim());
  if (e && e.killed) return `git took over ${GIT_TIMEOUT_MS / 1000} s`;
  if (e && e.code === 'ENOENT') return 'git is not installed here';
  return typeof (e && e.code) === 'number' ? `git exited with code ${e.code}` : 'git failed';
};

module.exports = { TUNERS, DECISIONS, WEEKENDS_SHOWN, OOS_MIN_DAYS, familyOf, tunerOfScript, tunerOfSubject, tunerOfJob, weekendOf, readGates, stampOf,
  describe, attribute, runOf, saveCommits, gatesAt, history,
  // shared with rankhistory.js: the same pooled, fixed-argument git (at most four at once), HEAD and failure phrase
  git, headOf, forgetHeads, gitError, NOT_IN_COMMIT, SHA };
