'use strict';
// The backtest record on the lottery pages (roadmap item 13, decided 21 and 22 Nov 2026): beside the best model, the
// best combination and each of the top 5, in how many of ten past calendar months the row's ticket ended in profit,
// with the same count for random tickets. Reads data/backtestRecord/<game>.json, written by BacktestRecord.py (the
// months, a draw's money and the random players: src/BacktestMonths.py). Nothing is computed about a model here.
//
//   a row            tested: its months in profit, of the clean months it has a played draw in, and the random reference;
//                    `changed` when the settings it was backtested with are not the ones it is served with now (the
//                    weekend job backtests it anew). Without an entry: "not tested yet" - shown, never hidden. A row no
//                    run of the record will ever backtest (a deep-learning, meta-learner, quantum, vote, RL, Council or
//                    variant row) says that instead (`uncovered`, 23 Dec 2026).
//   the clean months only the months whose draws the row's settings were not chosen on count, against random tickets
//                    over the same months (decision 2026-12-22, built 2026-12-23). The marks are the record's
//                    (`tunedOn`, src/BacktestMonths.py); a month without one - a record written before them - does not
//                    count either. The months left out are sent too (`strip`), and the page greys them. A
//                    combination's month is clean when it is clean for every member.
//   a combination    every member played on every draw: the members' months added up. One member without a record
//                    and the combination is not tested yet; one member of a type the record does not cover, and it
//                    never will be (`uncovered`).
//   the refit block  a boosting row is fitted once for every N draws in the record and for every draw when it is served
//                    (`refitEvery`, BacktestRecord.REFIT_EVERY; 28 Dec 2026): the tooltip says so.
//   random tickets   the average number of months in profit over the file's random players; for a combination the
//                    sums of as many players as it has members (the same offsets as BacktestMonths.random_count).
const fs = require('fs');
const path = require('path');
const backtests = require('./backtests');
const params = require('./params');

const VERSION = 1;
const MONEY = { vikinglotto: 2 };   // BacktestRecord.MONEY: a record booked the old way is not shown
const MEMBER_STEP = 53;
const PLAY_STEP = 17;
const NOT_TESTED = 'not tested yet';
// the rows the record does not cover, on the pages as they stand here (web/src/components/lottery/Marks.tsx)
const NOT_COVERED = 'not backtested for this type of model';
const NOT_COVERED_COMBINATION = 'not backtested for every model in it';
// the rows BacktestRecord.py backtests: RunBacktest's statistical and boosting rows on the games they play. The
// deep-learning rows can be backtested by hand (the Backtests page), not for the record.
const covered = (game, name) => backtests.canBacktest(game, name) && !backtests.onGpu(name);
// a row whose backtest did not fit in the job's time on the settings it is served with (BacktestRecord.SLOW_SECONDS, 27 Nov 2026)
const TOO_SLOW = 'too slow to backtest';
const SLOW_SECONDS = 6600;   // BacktestRecord.SLOW_SECONDS: a mark given with less time than this is not honoured
const cache = new Map();   // file -> {mtimeMs, size, record}

const dirOf = (dirs) => path.join(path.dirname(dirs.databaseDir), 'backtestRecord');
// Two files, two writers (30 Nov 2026): <game>.json is the daily job's, worker/<game>.json is copied back from the
// weekly run on the DL360 (the rows the daily job cannot fit). Per row the entry with months that was backtested
// last is read (BacktestRecord.newer_months).
const filesOf = (dirs, game) => [path.join(dirOf(dirs), `${game}.json`), path.join(dirOf(dirs), 'worker', `${game}.json`)];
const statOf = (file) => { try { const s = fs.statSync(file); return `${s.mtimeMs}:${s.size}`; } catch (e) { return '-'; } };
const stampOf = (dirs, game) => filesOf(dirs, game).map(statOf).join('|');
function readFile(file, game) {
  try {
    const data = JSON.parse(fs.readFileSync(file, 'utf-8'));
    if (data && data.version === VERSION && (data.money || 1) === (MONEY[game] || 1) && data.rows && typeof data.rows === 'object' && Array.isArray(data.months)) return data;
  } catch (e) { /* no file, or not a record */ }
  return null;
}
const hasMonths = (entry) => Boolean(entry && entry.months && Object.keys(entry.months).length);
// a `slow` mark given after the worker's backtest stands: the settings changed since, and the daily job tried
const stampOfEntry = (e) => [hasMonths(e) ? String(e.testedAt || '') : '', String((e && e.slow && e.slow.at) || '')].sort().pop();
const newerMonths = (mine, other) => hasMonths(other) && String(other.testedAt || '') > stampOfEntry(mine);
function load(dirs, game) {
  const [file, farFile] = filesOf(dirs, game);
  const stamp = stampOf(dirs, game);
  const kept = cache.get(file);
  if (kept && kept.stamp === stamp) return kept.record;
  const own = readFile(file, game);
  const far = readFile(farFile, game);
  let record = own || far;
  if (own && far) {
    const rows = { ...own.rows };
    Object.entries(far.rows).forEach(([name, entry]) => { if (newerMonths(rows[name], entry)) rows[name] = entry; });
    record = { ...own, rows };
  }
  cache.set(file, { stamp, record });
  return record;
}

// the settings a row was backtested with are the ones it is served with now (BacktestRecord.served_now)
function servedNow(entry, served) {
  if (!served) return true;   // the served file could not be read: nothing is claimed
  const fromDefault = new Set(Array.isArray(entry.fromDefault) ? entry.fromDefault : []);
  return Object.entries(entry.values || {}).every(([key, value]) => (
    Object.prototype.hasOwnProperty.call(served, key) ? JSON.stringify(served[key]) === JSON.stringify(value) : fromDefault.has(key)));
}
// the average number of months in profit over the random players, for members = [[plays], ...]; null without a simulation
function randomCount(record, members, months) {
  const sims = record.random && record.random.months;
  if (!sims || !months.length || !members.length) return null;
  let total = 0;
  let n = null;
  for (const month of months) {
    const plays = sims[month];
    if (!plays) return null;
    const series = members.map((member) => member.map((play) => plays[play]));
    if (series.some((member) => !member.length || member.some((s) => !Array.isArray(s) || !s.length))) return null;
    n = Math.min(...series.flat().map((s) => s.length));
    for (let sim = 0; sim < n; sim += 1) {
      let value = 0;
      series.forEach((member, m) => member.forEach((s, p) => { value += s[(sim + m * MEMBER_STEP + p * PLAY_STEP) % n]; }));
      if (value > 0) total += 1;
    }
  }
  return n ? Math.round((total / n) * 10) / 10 : null;
}
const playedMonths = (record, entry) => record.months.filter((m) => entry.months && entry.months[m] && entry.months[m].draws > 0);
const round2 = (v) => Math.round(v * 100) / 100;
const monthWord = (n) => (n === 1 ? 'month' : 'months');
const CLEAN = 'clean';
const MARKS_MISSING = 'the daily run has not marked yet which months the settings were chosen on';
const marksOf = (entry) => (entry.tunedOn && entry.tunedOn.marks && typeof entry.tunedOn.marks === 'object' ? entry.tunedOn.marks : null);
const markOf = (entry, month) => (marksOf(entry) || {})[month] || 'unknown';
const longMonth = (m) => `${['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'][Number(m.slice(5, 7)) - 1]} ${m.slice(0, 4)}`;
// The months in the fewest letters, "2511+t,2603-": in profit or not, and t (tuned on) or u (not known) where a month
// does not count. Read by web/src/workbench.ts backtestOf.
const stripOf = (months, profit, mark) => months.map((m) => `${m.slice(2, 4)}${m.slice(5, 7)}${profit(m) > 0 ? '+' : '-'}${mark(m) === CLEAN ? '' : mark(m)[0]}`).join(',');
function textOf(b) {
  if (b.state !== 'tested') return b.why || NOT_TESTED;
  const changed = b.changed ? '; settings changed since' : '';
  if (!b.months) return `no month outside the tuning window yet${b.firstClean ? `: the first clean month is ${longMonth(b.firstClean)}` : ''}${changed}`;
  const random = b.random === null ? '' : `; random tickets: ${b.random.toFixed(1)} on average`;
  return `profit in ${b.inProfit} of ${b.months} backtested ${monthWord(b.months)}${b.leftOut ? ' outside the tuning window' : ''}${random}${changed}`;
}
function detailOf(b, what) {
  if (b.slow) return `${what} could not be backtested: replaying it over the ten months takes longer than the daily job has. It is tried again when its settings change.`;
  if (b.uncovered) return `The backtest record covers the statistical and the boosting rows only${b.others ? `; not covered here: ${b.others.join(', ')}` : ''}.`;
  if (b.state !== 'tested') return `${what} has no backtest record yet. The record covers the rows a backtest can replay: the statistical and the boosting rows.`;
  return [
    b.months ? `Backtest over ${b.months} calendar ${monthWord(b.months)} between ${b.from} and ${b.to}: ${what} played on every draw, each draw's ticket made from the history before it.` : null,
    b.months && b.refitEvery ? `Here ${what.startsWith('every member') ? 'a boosting row' : 'the row'} is fitted once for every ${b.refitEvery} draws; as served it is fitted again for every draw, so its tickets can differ.` : null,
    b.months ? `Staked ${b.stake.toFixed(2)} EUR, result ${b.profit.toFixed(2)} EUR.` : null,
    b.unscored ? `${b.unscored} ${b.unscored === 1 ? 'draw' : 'draws'} in those months could not be played (no prize table for the draw, or no playable ticket).` : null,
    b.months && b.random !== null ? `Random tickets played the same way end ${b.random.toFixed(1)} of those ${monthWord(b.months)} in profit on average.` : null,
    b.leftOut ? `${b.leftOut} backtested ${monthWord(b.leftOut)} left out (${b.whyLeftOut}): a profit there shows the fit, not the row.` : null,
    b.changed ? 'Its settings have changed since this backtest; it is backtested again.' : null,
    b.keptOn ? 'Later tunings kept these settings partly on these draws, which can still flatter the count.' : null,
    b.months ? 'A count, not proof.' : null,
  ].filter(Boolean).join(' ');
}
// brief: the few words beside a ticket on Home ("backtest 3 of 10"); text: the line; detail: the tooltip
const briefOf = (b) => (b.state !== 'tested' ? (b.uncovered ? b.why : NOT_TESTED) : b.months ? `backtest ${b.inProfit} of ${b.months}` : 'no clean backtest month yet');
const finish = (b, what) => { const { whyLeftOut, keptOn, others, refitEvery, ...kept } = b; return { ...kept, brief: briefOf(b), text: textOf(b), detail: detailOf(b, what) }; };
const none = (why, what) => finish({ state: 'none', why }, what);

// The count of `entries` played together (one entry: a row): the clean months of `played`, and what is left out
function tested(record, entries, played, served, what, testedAt) {
  const mark = (m) => entries.map((e) => markOf(e, m)).filter((x) => x !== CLEAN).sort()[0] || CLEAN;   // 'tuned' before 'unknown'
  const total = (m, key) => entries.reduce((a, e) => a + (Number(e.months[m][key]) || 0), 0);
  const months = played.filter((m) => mark(m) === CLEAN);
  const marked = entries.filter((e) => played.some((m) => markOf(e, m) !== CLEAN));
  // the first month clean for every member; not known when a member's is not
  const firsts = marked.map((e) => (e.tunedOn && e.tunedOn.firstClean) || null);
  return finish({
    state: 'tested', inProfit: months.filter((m) => total(m, 'profit') > 0).length, months: months.length, of: record.months.length,
    random: randomCount(record, entries.map((e) => (Array.isArray(e.plays) && e.plays.length ? e.plays : ['ticket'])), months),
    from: months[0] || null, to: months[months.length - 1] || null,
    stake: round2(months.reduce((a, m) => a + total(m, 'stake'), 0)), profit: round2(months.reduce((a, m) => a + total(m, 'profit'), 0)),
    unscored: Math.max(...entries.map((e) => months.reduce((a, m) => a + (Number(e.months[m].unscored) || 0), 0))),
    leftOut: played.length - months.length, firstClean: firsts.length && firsts.every(Boolean) ? firsts.sort().pop() : null,
    strip: stripOf(played, (m) => total(m, 'profit'), mark),
    whyLeftOut: marked.length ? (entries.length > 1 ? `the settings of ${marked.length} of the ${entries.length} members were or may have been chosen on their draws` : (marksOf(marked[0]) ? marked[0].tunedOn.why || 'the settings were or may have been chosen on their draws' : MARKS_MISSING)) : null,
    keptOn: entries.some((e) => e.tunedOn && e.tunedOn.through && months.some((m) => m > String(e.tunedOn.through).slice(0, 7))),
    refitEvery: Math.max(0, ...entries.map((e) => Number(e.refitEvery) || 0)) || null,
    changed: entries.some((e) => !servedNow(e, served)), testedAt,
  }, what);
}
function rowOf(record, name, served, game = record && record.game) {
  const entry = record && record.rows[name];
  if (entry && entry.slow && entry.slow.allowed >= SLOW_SECONDS && !(entry.months && Object.keys(entry.months).length) && servedNow(entry, served)) return finish({ state: 'none', why: TOO_SLOW, slow: true }, 'This row');
  if (!entry && !covered(game, name)) return finish({ state: 'none', why: NOT_COVERED, uncovered: true }, 'This row');
  if (!entry || !entry.months) return none(NOT_TESTED, 'This row');
  const played = playedMonths(record, entry);
  if (!played.length) return none(NOT_TESTED, 'This row');
  return tested(record, [entry], played, served, 'this row\'s ticket', entry.testedAt || null);
}
function combinationOf(record, members, served, game = record && record.game) {
  const names = (members || []).map(String);
  const others = names.filter((name) => !(record && record.rows[name]) && !covered(game, name));
  if (others.length) return finish({ state: 'none', why: NOT_COVERED_COMBINATION, uncovered: true, others }, 'This combination');
  if (!record || !names.length) return none(NOT_TESTED, 'This combination');
  const entries = names.map((name) => record.rows[name]);
  const missing = names.filter((name, i) => !entries[i] || !entries[i].months);
  if (missing.length) {
    return none(`${NOT_TESTED} (${missing.length} of ${names.length} ${names.length === 1 ? 'member has' : 'members have'} no backtest)`, 'This combination');
  }
  // the months every member has a played draw in
  const played = record.months.filter((m) => entries.every((e) => e.months[m] && e.months[m].draws > 0));
  if (!played.length) return none(NOT_TESTED, 'This combination');
  return tested(record, entries, played, served, 'every member\'s ticket', entries.map((e) => e.testedAt || '').sort()[0] || null);
}

// One game's reader: row(name), combination(members). The served settings are read once per call of this function.
function forGame(dirs, game) {
  const record = load(dirs, game);
  let served = null;
  if (record) {
    try {
      const file = params.readParams(dirs.root, game);
      served = params.served(file.params || {}, params.gameOverrides(dirs.root, game).overrides);
    } catch (e) { served = null; }
  }
  return {
    months: record ? record.months : [],
    row: (name) => rowOf(record, String(name), served, game),
    combination: (members) => combinationOf(record, members, served, game),
  };
}

module.exports = { VERSION, NOT_TESTED, NOT_COVERED, NOT_COVERED_COMBINATION, TOO_SLOW, covered, load, stampOf, forGame, rowOf, combinationOf, randomCount, servedNow, textOf };
