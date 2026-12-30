'use strict';

// Signals (27 Dec 2026; docs/research.md, Signals): per game whether anything was found that chance does not explain
// easily, in one place - the card at the top of Admin › Controls - and a notification when one is new. Until then a
// deep-learning row that learned something was shown by the absence of a tag, and nobody was told.
//
// Nothing is tested here. Every signal is read from a check that exists, by its own rule:
//   confirmed   a row whose hits above chance held on new live draws (Q0's follow-up, src/RowChance.py). The only
//               state that counts as found - until the row's method changes: the verdict was of the method before it.
//               Everything else is 'lead', to be confirmed:
//   learns      a deep-learning row whose loss on draws it was not trained on is below that of the frequencies by more
//               than an output that ignores its input can get there (src/LearningCheck.py)
//   reads       on a set game, a deep-learning row whose numbers follow the last draws though its loss does not show it
//               (the check's inputReading, 2026-12-28). Never confirmed by reading so again: two days in a row share
//               nearly all their draws, so tomorrow's reading is today's
//   readsSpecial the same of the special numbers alone (2026-12-29, the check's specialReading): the stars, the dream
//               number, the Viking number, Joker+'s sign. 15 rows on 4 games are 60 readings more; at z above 3 about
//               0.08 of them would pass by chance in one round if they were independent, so a lead now and then is
//               expected, and like the main reading it is never confirmed by itself
//   holds       a row still under 5% after the correction for the rows compared (Q0, this report); not one whose hits
//               were put to the test on new draws and did not hold: its record is the one that failed
//   uneven      a fair-count test of the Randomness watch that rings (src/WatchNulls.py)
//   discrim     Q2 reads 'above': real draws told from fair ones by their order (RandomnessDiscrimination.py). Told from
//               them but not clearly more than the same draws reordered is a note on the game, not a signal - and no
//               finding that the order carries nothing (2026-12-28)
//   unusual     the autoencoder's watch rings on the newest draw. On the card only: it rings on 1 in 100 draws of a
//               lottery game by chance (more on a market) and is gone with the next draw, so it raises no notification
// Not signals, because chance alone fills them every week: rows under 5% before the correction, rows being followed,
// market rows against GARCH. They stay on their own cards. Nor, since 2026-12-28, what is known of every market: that
// large and small moves come in clusters (Q2's direct test) is a note without a chip and without a notification. The
// market-rows report is not read here - its weeks share nearly all their days, so a row that beat uniform and the
// frequencies would by chance do so for months - and each market says so with where to look.
//
// "Nothing found" is worth what the checks can see, so each game says what was checked, what could not be, the weakest
// made-up pattern its rows were shown to see (src/PlantedControl.py) and the smallest unevenness the count test sees.
//
// admin.js gathers the parts and serves them (GET /api/admin/signals); jobs.js calls announce() after the runs that
// change them. config/signals.json (gitignored) holds when each signal was first seen and when it was told.

const fs = require('fs');
const path = require('path');

const SIGNAL_LINK = { href: '/admin/controls#signals', label: 'Controls' };
const QUIET_MS = 14 * 24 * 3600 * 1000;     // a signal that goes and comes back inside this is not told again
const FORGET_MS = 90 * 24 * 3600 * 1000;    // and its first day is forgotten after this long without it
const STALE_DAYS = 14;                      // a learning check this far behind the game's newest draw is of a row that no longer runs
const TOLD_LINES = 5;
const SILENT = ['unusual'];
const NAMES = { lotto: 'Lotto', euromillions: 'EuroMillions', eurodreams: 'EuroDreams', vikinglotto: 'Vikinglotto', jokerplus: 'Joker+', pick3: 'Pick3', keno: 'Keno',
  crypto: 'Crypto', shares: 'Stocks', cryptoweek: 'Crypto week', sharesweek: 'Stocks week' };
const RING_WORDS = { window: (t, unit) => `the newest ${many(t.draws, unit)} against fair draws`, history: (t, unit) => `all ${many(t.draws, unit)} against fair draws`,
  change: (t, unit) => `the newest ${many(t.draws, unit)} against the ones before` };

// The special numbers of a game as the pages name them (planted.tsx has the same names, test/signals.test.js holds
// the two together).
const SPECIALS = { euromillions: { name: 'stars', plural: true }, eurodreams: { name: 'dream number' }, vikinglotto: { name: 'Viking number' }, jokerplus: { name: 'zodiac sign' } };

const isNum = (x) => typeof x === 'number' && Number.isFinite(x);
const short = (row) => String(row).replace(/ Model$/, '');
const fixed = (x, digits = 3) => (isNum(x) ? x.toFixed(digits) : '-');
const pText = (p) => (!isNum(p) ? '-' : p < 0.001 ? '< 0.001' : p.toFixed(3));
const one = (unit) => ({ draws: 'draw', days: 'day', 'trading days': 'trading day', weeks: 'week', months: 'month' }[unit] || 'draw');
const many = (n, unit) => (isNum(n) ? `${n.toLocaleString('en-US')} ${n === 1 ? one(unit) : `${one(unit)}s`}` : `${one(unit)}s`);
const dayNumber = (day) => Date.parse(`${day}T00:00:00Z`) / 86400000;

const NO_DIRECTION = ' On a market, calm and wild stretches alone can do this: it says no direction.';

// The learning checks of the rows that still run: not those left behind by a row, or by all of them, that stopped.
// newest: the game's newest draw as admin.js knows it; the checks' own dates count too.
function runningChecks(learning, newest = null) {
  const all = (learning || []).filter((x) => x && x.learning);
  const last = Math.max(...[newest, ...all.map((x) => x.learning.date)].filter(Boolean).map(dayNumber).filter(isNum), -Infinity);
  return all.filter((x) => { const at = x.learning.date ? dayNumber(x.learning.date) : NaN; return !isNum(at) || last - at <= STALE_DAYS; });
}
// ... and of them those that can say something: read on validation draws, with a verdict.
const hasVerdict = (x) => x.learning.basis !== 'training' && ['learns', 'counts-only'].includes(x.learning.verdict);
const currentChecks = (learning, newest = null) => runningChecks(learning, newest).filter(hasVerdict);

function rowSignals(game, unit, q0, market) {
  if (!q0 || !q0.test) return [];
  const against = q0.test.method === 'permutation' ? 'its own tickets shuffled' : 'fair draws';
  const confirmed = new Set(q0.confirmed || []);
  const rows = q0.rows || [];
  const out = rows.filter((r) => confirmed.has(r.row)).map((r) => {
    const f = r.fresh || {};
    const held = `it held on ${many(f.verdictLength, unit).replace(/^(\S+) /, '$1 new ')}`;
    // RowChance keeps a confirmed verdict for good; since the row's method changed it speaks of the method before
    const before = Boolean(r.seriesBreak && f.verdictAt && r.seriesBreak > f.verdictAt);
    return { key: `${game}|confirmed|${r.row}`, kind: 'confirmed', state: before ? 'lead' : 'confirmed', row: r.row,
      words: before ? `${short(r.row)} hit above chance and ${held}, before its method changed` : `${short(r.row)} hits above chance, and ${held}`,
      why: `${fixed(f.mean)} hits per ${one(unit)} on the new ones, ${fixed(f.null)} for ${against}, p ${pText(f.p)}${f.verdictAt ? `, judged through ${f.verdictAt}` : ''}.${
        before ? ` The method is another one since ${r.seriesBreak}: it has to show it again.` : ''}${market ? NO_DIRECTION : ''}` };
  });
  const failed = (r) => Boolean(r.fresh && r.fresh.state === 'not confirmed');
  rows.filter((r) => r.inFamily && isNum(r.pHolm) && r.pHolm < (q0.test.alpha || 0.05) && !confirmed.has(r.row) && !failed(r)).forEach((r) => out.push({
    key: `${game}|holds|${r.row}`, kind: 'holds', state: 'lead', row: r.row,
    words: `${short(r.row)} hits above chance on its ${many(r.live, unit)} so far`,
    why: `${fixed(r.mean)} hits per ${one(unit)}, ${fixed(r.null)} for ${against}, p ${pText(r.p)}, ${pText(r.pHolm)} corrected for the ${q0.test.family} rows compared.${
      r.seriesBreak ? ` Its method changed on ${r.seriesBreak}: the ${one(unit)}s before are the earlier method's.` : ''}${market ? NO_DIRECTION : ''}`,
  }));
  return out;
}

// The reading of the special numbers of a check, when it says that the row follows the draws before (2026-12-29).
function specialOf(game, l) {
  const r = SPECIALS[game] && l.basis !== 'training' ? l.specialReading : null;
  return r && r.reads === true && isNum(r.z) ? r : null;
}
// Whether that is a finding of its own. Beside 'counts-only' always. The loss of a row that 'learns' is that of all its
// numbers together: when its main numbers are read as following the draws, they are behind the loss and the special ones
// are a second finding. When they are not (or cannot be read apart, on Joker+), the special numbers may be the very
// thing the loss shows: one finding, named once, and the line of the row that learns says so.
const specialApart = (l) => l.verdict !== 'learns' || Boolean(l.inputReading && l.inputReading.reads === true);

function learnSignals(game, unit, checks, planted, market) {
  return checks.filter((x) => x.learning.verdict === 'learns').map(({ row, learning: l }) => {
    const c = (planted || {})[row];
    const gain = isNum(l.valLoss) && isNum(l.baselineLoss) ? l.baselineLoss - l.valLoss : null;
    const special = specialApart(l) ? null : specialOf(game, l);
    return { key: `${game}|learns|${row}`, kind: 'learns', state: 'lead', row,
      words: `${short(row)} sees a pattern in the ${one(unit)}s before`,
      why: `On ${many(l.windows, unit)} it was not trained on, its loss is ${fixed(gain, 4)} below that of the plain frequencies. Without reading its input it could get at most ${fixed(l.margin, 4)} below.${
        special ? ` Its ${SPECIALS[game].name} ${SPECIALS[game].plural ? 'react' : 'reacts'} to the ${one(unit)}s before (z ${special.z.toFixed(1)}), which may be the pattern.` : ''}${
        c && c.current && c.fair === false ? ' In its planted control it also read so on fair made-up draws, so this is no proof.' : ''}${market ? NO_DIRECTION : ''}` };
  });
}

// A set game's second reading of a deep-learning row (src/LearningCheck.py inputReading). A row whose loss already says
// 'learns' is named once, by that.
function readSignals(game, unit, running) {
  const reading = (x) => x.learning.inputReading;
  return running.filter((x) => x.learning.basis !== 'training' && x.learning.verdict !== 'learns' && reading(x) && reading(x).reads === true && isNum(reading(x).z))
    .map((x) => {
      const r = reading(x);
      const share = (v) => (isNum(v) ? `${(v * 100).toFixed(1)}%` : '-');
      return { key: `${game}|reads|${x.row}`, kind: 'reads', state: 'lead', row: x.row,
        words: `${short(x.row)} reacts to the ${one(unit)}s before (z ${r.z.toFixed(1)})`,
        why: `On ${many(r.draws, unit)} it was not trained on, its own top numbers held ${share(r.rowHit)} of the drawn ones, the most frequent numbers ${share(r.countsHit)}. Its loss does not show it. The same reading after the next ${one(unit)} is no second proof: it is read on nearly the same ${one(unit)}s.` };
    });
}

// The same reading of the special numbers alone, under its own key (2026-12-29): a row whose main numbers and special
// numbers both follow the draws before is two findings, seen and told apart.
function readSpecialSignals(game, unit, running) {
  return running.filter((x) => specialOf(game, x.learning) && specialApart(x.learning)).map((x) => {
    const r = specialOf(game, x.learning);
    const { name, plural } = SPECIALS[game];
    const share = (v) => (isNum(v) ? `${(v * 100).toFixed(1)}%` : '-');
    const size = plural ? `its own top ${name} held ${share(r.rowHit)} of the drawn ones, the most frequent ${name} ${share(r.countsHit)}`
      : `its own ${name} was the drawn one ${share(r.rowHit)} of the time, the most frequent ${name} ${share(r.countsHit)}`;
    return { key: `${game}|readsSpecial|${x.row}`, kind: 'readsSpecial', state: 'lead', row: x.row,
      words: `${short(x.row)} reacts to the ${one(unit)}s before with its ${name} (z ${r.z.toFixed(1)})`,
      why: `On ${many(r.draws, unit)} it was not trained on, ${size}.${x.learning.verdict === 'learns' ? '' : ' Its loss does not show it.'} The same reading after the next ${one(unit)} is no second proof: it is read on nearly the same ${one(unit)}s.` };
  });
}

// What Q2's bar is made from, after its number: '' on a record from before rule 7
function q2Bar(q) {
  if (!q.histories) return '';
  if (q.rankAllowed === undefined) return `, made from ${q.histories} fair histories read the same way`;
  return `, the ${q.rankAllowed >= 1 ? `${nth(q.rankAllowed + 1)} ` : ''}highest of ${q.histories} fair histories read the same way`;
}
// "2nd", "3rd", "4th", "11th", "21st"
const nth = (n) => `${n}${n % 100 >= 11 && n % 100 <= 13 ? 'th' : ['th', 'st', 'nd', 'rd'][n % 10] || 'th'}`;
function drawSignals(game, unit, watch, market) {
  const out = [];
  const reasons = watch ? watch.reasons || [] : [];
  Object.keys(RING_WORDS).filter((k) => reasons.includes(k)).forEach((k) => {
    const t = watch.tests[k];
    out.push({ key: `${game}|uneven|${k}`, kind: 'uneven', state: 'lead', row: null, words: `The drawn numbers are uneven: ${RING_WORDS[k](t, unit)}`,
      why: `p ${pText(t.p)}; it rings under ${watch.falseAlarm}, on that share of fair looks. A rule change or a fault in the data rings too.` });
  });
  if (reasons.includes('q2')) {
    const q = watch.q2;
    out.push({ key: `${game}|discrim|q2`, kind: 'discrim', state: 'lead', row: null, words: `The real ${one(unit)}s can be told from fair ones by their order (Q2)`,
      // rule 7 (2026-12-30): the bar is the bound for one more fair history, made from q.histories of them read as the real one is
      // rule 8 (2026-12-31): the bar is a rank - the highest of the fair histories, the 2nd highest when one of them may read above
      why: `${fixed(q.real)} against a bar of ${fixed(q.threshold)}${q2Bar(q)}, and above the same ${one(unit)}s in another order.${market ? NO_DIRECTION : ''}` });
  }
  if (reasons.includes('ae')) {
    const a = watch.ae;
    out.push({ key: `${game}|unusual|${a.date || 'newest'}`, kind: 'unusual', state: 'lead', row: null,
      words: `The newest ${one(unit)} stands out (autoencoder)`,
      why: `The ${a.crossing === 'low' ? 'easiest' : 'hardest'} to reconstruct of ${many(a.pool, unit)}${a.falseAlarm ? `; 1 in ${Math.round(1 / a.falseAlarm)} does by chance${market ? ', more on a market' : ''}` : ''}. It raises no notification.` });
  }
  return out;
}

// The weakest made-up pattern a row of this game was shown to see at the settings it is served with (its planted
// control). A row that also "sees" one in fair draws is no instrument. seen / blind / unknown.
function rowsSee(planted, shapeOwn) {
  const current = Object.values(planted || {}).filter((c) => c && c.current && c.fair !== false);
  const seeing = current.filter((c) => c.passed && isNum(c.weakest) && c.words);
  if (!seeing.length) return current.some((c) => c.blind) ? { state: 'blind', words: null, rows: current.filter((c) => c.blind).map((c) => c.row) } : { state: 'unknown', words: null, rows: [] };
  const weakest = Math.min(...seeing.map((c) => c.weakest));
  const best = seeing.filter((c) => c.weakest === weakest);
  return { state: 'seen', words: best[0].words.replace(/^sees /, ''), rows: best.map((c) => c.row), ownShape: Boolean(shapeOwn) && best.every((c) => shapeOwn.includes(c.shape)) };
}

// the made-up draws of a game's own size, as a control names them: the set games have theirs since 28 Dec 2026, and the
// boosting rows' control on Joker+ names the game
const OWN_SHAPE = { pick3: ['pick3'], jokerplus: ['joker6', 'jokerplus'], lotto: ['lotto'], euromillions: ['euromillions'], eurodreams: ['eurodreams'], vikinglotto: ['vikinglotto'], keno: ['keno'] };

// One game. parts: {game, unit, market, q0 (admin.q0Of), learning [{row, learning (admin.learningOf)}], newest (the day
// of its newest draw), watch (admin.randomnessOf), planted {row: control view}, errors: the parts that could not be read}.
function gameSignals({ game, unit, market, q0, learning, newest = null, watch, planted, errors = [] }) {
  const running = runningChecks(learning, newest);
  const checks = running.filter(hasVerdict);
  const signals = [...rowSignals(game, unit, q0, market), ...learnSignals(game, unit, checks, planted, market), ...readSignals(game, unit, running), ...readSpecialSignals(game, unit, running),
    ...drawSignals(game, unit, watch, market)]
    .sort((a, b) => Number(b.state === 'confirmed') - Number(a.state === 'confirmed'));
  const checked = []; const not = [];
  const family = q0 && q0.test ? q0.test.family : 0;
  const can = watch ? watch.canRing || [] : [];
  const dl = (n) => `${n} deep-learning ${n === 1 ? 'row' : 'rows'}`;
  if (checks.length) checked.push(dl(checks.length));
  // a row that was not checked is said, also beside rows that were: too few validation draws, or none held back
  const few = running.filter((x) => !hasVerdict(x) && x.learning.basis !== 'training' && x.learning.windows > 0).length;
  const none = running.length - checks.length - few;
  if (few) not.push(`${dl(few)} (too few draws held back)`);
  if (none) not.push(`${dl(none)} (trained on every ${one(unit)})`);
  if (!running.length) not.push(`deep-learning rows (${(learning || []).length ? `none in the last ${STALE_DAYS} days` : 'no check yet'})`);
  // whether the special numbers were read apart: a day file of before 2026-12-29 has no such reading, and says so
  if (SPECIALS[game]) {
    const { name } = SPECIALS[game];
    const read = checks.filter((x) => x.learning.specialReading).length;
    if (read) checked.push(`the ${name} of ${dl(read)}`);
    if (read < checks.length || !read) not.push(`the ${name}${read ? ` of ${dl(checks.length - read)}` : ''} (no reading yet)`);
  }
  if (family) checked.push(`hits of ${family} rows`);
  else not.push(`the rows' hits (${q0 && q0.test ? 'too few live results' : 'no row test'})`);
  if (can.some((k) => k in RING_WORDS)) checked.push('number counts');
  else if (!market) not.push('number counts (no test yet)');
  if (can.includes('q2')) checked.push('Q2');
  else not.push(`Q2 (${watch && watch.q2 ? watch.q2.status : errors.includes('q2') ? 'could not be read' : 'no record yet'})`);
  if (can.includes('ae')) checked.push('autoencoder');
  else not.push('autoencoder (not judged yet)');
  const notes = [];
  const direct = watch && watch.q2 ? watch.q2.direct : null;
  if (watch && watch.q2 && watch.q2.status === 'above band, not shuffled') {
    notes.push(`Q2: the real ${one(unit)}s differ from fair ones, but not clearly more than the same ${one(unit)}s in another order. Whether their order adds to it, Q2 cannot tell.`);
  }
  // a bound out of reach: what it did show is said, and that the order was not tested by it (2026-12-28)
  if (watch && watch.q2 && watch.q2.status === 'cannot be decided') {
    notes.push(`Q2: ${watch.q2.real > watch.q2.threshold ? `the real ${one(unit)}s differ from fair ones. Whether their order adds to it` : `whether the real ${one(unit)}s differ from fair ones`} could not be decided: no score could have passed its bar.`);
  }
  if (market) {
    if (direct) checked.push('size of moves');
    else not.push('size of moves (no test yet)');
    not.push('market rows (see the Market rows card)');
    if (direct && direct.clusters) {
      notes.push(`Known volatility clustering: the size of moves clusters from one ${one(unit)} to the next (${fixed(direct.size, 2)}, p ${pText(direct.p)}). It says nothing about up or down.`);
    }
  }
  const history = watch && watch.tests ? watch.tests.history : null;
  return {
    game, unit, market: Boolean(market),
    // 'untested' when nothing could be checked at all: never "nothing found"
    state: signals.some((s) => s.state === 'confirmed') ? 'confirmed' : signals.length ? 'lead' : checked.length ? 'none' : 'untested',
    signals, notes, checked, notChecked: not, rowsSee: rowsSee(planted, OWN_SHAPE[game] || null),
    drawsSee: history && isNum(history.sees) ? { times: history.sees, draws: history.draws } : null,
  };
}

// Every game, with the day each signal was first seen (null: no run has looked since it appeared).
function view(parts, { reportAt = null, now = new Date(), store = null } = {}) {
  const seen = store ? store.signals : {};
  const games = parts.map((p) => {
    const g = { ...gameSignals(p), group: p.group };
    g.signals = g.signals.map((s) => ({ ...s, since: seen[s.key] && seen[s.key].open ? new Date(seen[s.key].since).toISOString() : null }));
    return g;
  });
  const all = games.flatMap((g) => g.signals);
  return { builtAt: now.toISOString(), reportAt, confirmed: all.filter((s) => s.state === 'confirmed').length, leads: all.filter((s) => s.state === 'lead').length, games };
}

// --- what was already told ------------------------------------------------------------------------------------
const fileOf = (root) => path.join(root, 'config', 'signals.json');
function load(root) {
  let text;
  try { text = fs.readFileSync(fileOf(root), 'utf-8'); } catch (e) { return { version: 1, signals: {} }; }
  try {
    const s = JSON.parse(text);
    const own = s && s.signals && typeof s.signals === 'object' && !Array.isArray(s.signals) ? s.signals : {};
    return { version: 1, signals: Object.fromEntries(Object.entries(own).filter(([, x]) => x && isNum(x.since) && isNum(x.last))) };
  } catch (e) {
    return { version: 1, signals: {} };
  }
}
function save(root, store) {
  const file = fileOf(root);
  fs.mkdirSync(path.dirname(file), { recursive: true, mode: 0o700 });
  fs.writeFileSync(`${file}.tmp`, JSON.stringify(store, null, 2), { mode: 0o600 });
  fs.renameSync(`${file}.tmp`, file);
}

// The note of one game's new signals: one note, whatever their number.
function noteOf(game, fresh) {
  const confirmed = fresh.filter((s) => s.state === 'confirmed');
  // beside a confirmed one, a lead's own line says what it is
  const lines = fresh.slice(0, TOLD_LINES).map((s) => `${confirmed.length && s.state !== 'confirmed' ? 'To be confirmed: ' : ''}${s.words}. ${s.why}`);
  if (fresh.length > TOLD_LINES) lines[TOLD_LINES - 1] = `And ${fresh.length - TOLD_LINES + 1} more, on the Signals card.`;
  if (!confirmed.length) lines.push('To be confirmed: with this many rows and tests, chance gives one now and then. It counts once a row\'s hits hold on new draws.');
  return { kind: 'signal', level: 'info', link: SIGNAL_LINK, body: lines,
    title: confirmed.length ? `${NAMES[game] || game}: a signal held on new ${one(fresh[0].unit)}s` : `${NAMES[game] || game}: ${fresh.length === 1 ? 'a possible signal' : `${fresh.length} possible signals`}` };
}

// Compares what is there now with what was told and raises one note per game for what is new. A signal that was gone
// and is back inside QUIET_MS keeps its first day and is not told again. A note that could not be kept leaves its
// signals untold, so the next run tries again. Answers the notes raised.
function announce(current, { root, notify, now = Date.now() }) {
  const store = load(root);
  const open = new Set();
  const notes = [];
  current.games.forEach((g) => {
    const fresh = [];
    g.signals.forEach((s) => {
      open.add(s.key);
      const known = store.signals[s.key];
      // still there since the last look, however long ago that was, or back within the quiet time
      const back = known && (known.open || now - known.last <= QUIET_MS);
      store.signals[s.key] = { since: back ? known.since : now, last: now, open: true, told: back ? known.told || null : null };
      if (!store.signals[s.key].told && !SILENT.includes(s.kind)) fresh.push({ ...s, unit: g.unit });
    });
    if (!fresh.length) return;
    const note = noteOf(g.game, fresh);
    if (!notify(note)) return;
    notes.push(note);
    fresh.forEach((s) => { store.signals[s.key].told = now; });
  });
  Object.entries(store.signals).forEach(([key, s]) => {
    if (open.has(key)) return;
    s.open = false;
    if (now - s.last > FORGET_MS) delete store.signals[key];
  });
  save(root, store);
  return notes;
}

module.exports = { SPECIALS, runningChecks, gameSignals, view, announce, load, noteOf, currentChecks, rowsSee, NAMES, QUIET_MS, FORGET_MS, STALE_DAYS, SIGNAL_LINK, fileOf };
