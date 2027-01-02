'use strict';
// One scoring fixture every scorer must answer (2027-01-02): test/fixtures/scoring.json holds hand-computed cases for
// the seven lottery games - a ticket, a drawn result, the draw's prize table where the game has one, and the figures
// the game rules give (hits, digits in place, shared digits, Joker+ runs, special hits, stake, profit). The Python
// scorers answer it in src/ScoringFixture.py; here the pages' scorers do, on a temp data folder:
//   draws.scoreTicket   the cells, hits, stake and profit of the draw pages (through draws.scoreRow, as workbench.js)
//   draws.recordScore   a row as the report books it (standing.js)
//   draws.dayFigures    the History day line over the one row (lottery.js, phasewhatif.js)
//   draws.scoreRow      Lotto's hits among all nine
// with the prize tables read as the server reads them (draws.prizesOf, draws.prizeOfDraw).
// A scorer gives the fixture's value for every field it states, or its answer stands in the fixture's
// KNOWN_DIVERGENCES exactly as recorded. That table is not accepted behaviour: its entries wait for a decision, and no
// scorer is changed here. The test fails on a difference that is not recorded, on a recorded one that changed, and on
// a recorded one the scorer no longer gives - the day a scorer is changed its entries must be taken out.
//   node test/scoring.test.js
//   node test/scoring.test.js --divergences     what the scorers give today, as table entries (prints only)
const assert = require('assert');
const fs = require('fs');
const os = require('os');
const path = require('path');
const draws = require('../draws');

const fixture = JSON.parse(fs.readFileSync(path.join(__dirname, 'fixtures', 'scoring.json'), 'utf8'));
const GAMES = ['pick3', 'jokerplus', 'keno', 'lotto', 'euromillions', 'eurodreams', 'vikinglotto'];
const FIGURES = ['hits', 'digitsInPlace', 'sharedDigits', 'runs', 'specialHits', 'multiPickHits', 'stake', 'profit'];
const TOLERANCE = 1e-6;
let checks = 0;
const ok = (cond, msg) => { assert.ok(cond, msg); checks += 1; };

// --- comparing an answer with the fixture (the rules of src/ScoringFixture.py) ---
const isNumber = (v) => typeof v === 'number' && Number.isFinite(v);
function same(a, b) {
  if (typeof a === 'boolean' || typeof b === 'boolean' || a === null || b === null || a === undefined || b === undefined) return a === b;
  if (isNumber(a) && isNumber(b)) return Math.abs(a - b) <= TOLERANCE;
  if (Array.isArray(a) && Array.isArray(b)) return a.length === b.length && a.every((x, i) => same(x, b[i]));
  return a === b;
}
function plain(v) {
  if (typeof v === 'boolean' || v === null || v === undefined || typeof v === 'string') return v === undefined ? null : v;
  if (Array.isArray(v)) return v.map(plain);
  return Math.abs(v - Math.round(v)) <= TOLERANCE ? Math.round(v) : Math.round(v * 10000) / 10000;
}
const present = (v) => v !== null && v !== undefined;
const statesAFigure = (answer) => answer.scored === true || answer.bet === true || FIGURES.some((key) => present(answer[key]));
// null when the answer agrees, else {gives, expects} over the fields that differ. A case the fixture does not score (no
// ticket, an illegal ticket) is agreed with by an answer without a figure; any figure there is recorded whole.
function divergence(expected, answer) {
  if (answer === null) return null;
  if (expected.scored === false) {
    if (!statesAFigure(answer)) return null;
    const gives = {};
    Object.entries(answer).forEach(([key, value]) => { if (key !== 'scored' && present(value) && value !== false) gives[key] = plain(value); });
    return { gives: Object.keys(gives).length ? gives : { scored: true }, expects: { scored: false } };
  }
  const gives = {}; const expects = {};
  Object.entries(answer).forEach(([key, value]) => {
    if (!present(value) && !(key in expected)) return;
    if (!(key in expected) || !same(value, expected[key])) { gives[key] = plain(value); expects[key] = plain(expected[key]); }
  });
  return Object.keys(gives).length ? { gives, expects } : null;
}

// --- the fixture itself ---
const ids = fixture.cases.map((c) => c.id);
ok(new Set(ids).size === ids.length, 'a case id twice');
ok(GAMES.every((g) => fixture.cases.some((c) => c.game === g)), 'a game without a case');
ok(Array.isArray(fixture.KNOWN_DIVERGENCES), 'the fixture carries its KNOWN_DIVERGENCES table');

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'scoring-'));
try {
  // the prize tables as the pipeline keeps them, read as the server reads them
  const databaseDir = path.join(tmp, 'data', 'database');
  fs.mkdirSync(databaseDir, { recursive: true });
  Object.entries(fixture.prizeTables).forEach(([game, table]) => {
    const dir = path.join(tmp, 'data', 'trainingData', game);
    fs.mkdirSync(dir, { recursive: true });
    fs.writeFileSync(path.join(dir, `${game}-prizes.json`), JSON.stringify(table));
  });
  const prizeOf = (c) => draws.prizeOfDraw(draws.prizesOf(databaseDir, c.game), c.date);
  const money = (game) => draws.MONEY_GAMES.includes(game);
  const rowOf = (c) => ({ name: c.id, predictions: c.ticket === null ? [] : [c.ticket.slice()], ...(c.multiPick ? { multiPick: c.multiPick.slice() } : {}) });

  // --- the scorers: each answers one case with the fields it states ---
  const scorers = {
    // the draw pages: one ticket's cells, hits, stake and profit
    'draws.scoreTicket': (c) => {
      const split = draws.splitRealResult(c.result, c.game);
      const t = draws.scoreRow(c.game, rowOf(c), c.result, split, split.mains, prizeOf(c)).tickets[0];
      if (!t) return { scored: false };            // a row without a ticket has no cells
      const answer = { scored: true };
      if (c.game === 'pick3') Object.assign(answer, { hits: t.hits.positional, digitsInPlace: t.hits.positional, sharedDigits: t.hits.membership });
      else if (c.game === 'jokerplus') Object.assign(answer, { hits: t.hits.left + t.hits.right, runs: [t.hits.left, t.hits.right], specialHits: t.hits.sign });
      else if (c.game === 'keno') answer.hits = t.hits.mains;
      else Object.assign(answer, { hits: t.hits.mains, specialHits: t.hits.specials });
      // a bet: a stake was booked (the money games book 0 for a ticket the payout table cannot read, the prize games null)
      answer.bet = isNumber(t.stake) && t.stake > 0;
      if (answer.bet) Object.assign(answer, { stake: t.stake, profit: t.profit });
      return answer;
    },
    // the report's booking of a row; standing.js asks it only for a row with a first ticket
    'draws.recordScore': (c) => {
      if (!c.ticket || !c.ticket.length) return null;
      const s = draws.recordScore(c.game, [c.ticket.slice()], c.result, draws.splitRealResult(c.result, c.game), prizeOf(c));
      const answer = { scored: true, hits: s.hits, bet: s.bets > 0 };
      if (answer.bet) answer.profit = s.profit;
      return answer;
    },
    // the History day line over the one row: the money, and for the games that show one the best ticket
    'draws.dayFigures': (c) => {
      const f = draws.dayFigures(c.game, { realResult: c.result, currentPrediction: [rowOf(c)] }, undefined, prizeOf(c));
      const answer = {};
      if (f.best) {
        if (c.game === 'jokerplus') Object.assign(answer, { hits: f.best.left + f.best.right, runs: [f.best.left, f.best.right], specialHits: f.best.sign });
        else Object.assign(answer, { hits: f.best.mains, specialHits: f.best.specials });
      } else if (c.ticket && c.ticket.length && (c.game === 'jokerplus' || !money(c.game))) {
        // a game whose day line shows a best ticket: one that is missing is a difference, not a skipped comparison
        answer.hits = null;
      }
      if ('multi' in f) answer.multiPickHits = f.multi;
      answer.bet = isNumber(f.stake) && f.stake > 0;
      if (answer.bet) Object.assign(answer, { stake: f.stake, profit: f.profit });
      return answer;
    },
    // Lotto's hits among all nine
    'draws.scoreRow': (c) => {
      if (!c.multiPick) return null;
      const split = draws.splitRealResult(c.result, c.game);
      const row = draws.scoreRow(c.game, rowOf(c), c.result, split, split.mains, prizeOf(c));
      return { multiPickHits: row.multiPick ? row.multiPick.nine : null };
    },
  };
  ok(Object.keys(scorers).sort().join() === Object.keys(fixture.scorers.node).sort().join(), 'the fixture lists the scorers of this test');

  const found = new Map();      // "scorer|case" -> {gives, expects}
  let stated = 0;
  Object.entries(scorers).forEach(([name, answerOf]) => fixture.cases.forEach((c) => {
    const answer = answerOf(c);
    if (answer !== null) stated += 1;
    const diff = divergence(c.expected, answer);
    if (diff) found.set(`${name}|${c.id}`, diff);
  }));

  // --- the property: Pick3's expected profit on a fair draw per ticket shape (finding SCO-01) ---
  const fair = fixture.properties['pick3-fair-value'];
  const means = {};
  Object.entries(fair.tickets).forEach(([shape, ticket]) => {
    let total = 0;
    for (let a = 0; a < 10; a++) for (let b = 0; b < 10; b++) for (let d = 0; d < 10; d++) { const bets = draws.pick3Bets(ticket, [a, b, d]); total += bets.payout - bets.stake; }
    means[shape] = total / 1000;
    ok(Math.abs(means[shape] - fair.expectedNet[shape]) < 1e-9, `pick3 fair value of a ${shape} ticket: ${means[shape]}, by hand ${fair.expectedNet[shape]}`);
  });
  // --- the property: Keno's whole payout table, every size that is a bet and every hit count (2027-01-02) ---
  const kenoTable = fixture.properties['keno-payout-table'];
  const kenoDrawn = Array.from({ length: 20 }, (_, i) => i + 1);
  const kenoOthers = Array.from({ length: 50 }, (_, i) => i + 21);
  let kenoCells = 0;
  for (let size = 5; size <= 10; size++) {
    for (let hits = 0; hits <= size; hits++) {
      const ticket = kenoDrawn.slice(0, hits).concat(kenoOthers.slice(0, size - hits));
      const gross = kenoTable.gross[String(size)][String(hits)];
      const wanted = (gross === undefined ? 0 : gross) - kenoTable.stake;
      assert.strictEqual(draws.kenoTicketProfit(ticket, kenoDrawn), wanted, `keno ${hits} of ${size}: kenoTicketProfit against the fixture's table`);
      kenoCells += 1;
    }
  }
  ok(kenoCells === 51, `Keno's payout table: ${kenoCells} cells asked`);
  const round6 = (x) => Math.round(x * 1e6) / 1e6;
  const fairDiff = divergence({ scored: true, doubleMinusDistinct: 0, tripleMinusDistinct: 0 },
    { doubleMinusDistinct: round6(means.double - means.distinct), tripleMinusDistinct: round6(means.triple - means.distinct) });
  if (fairDiff) found.set('draws.pick3Bets|pick3-fair-value', fairDiff);

  if (process.argv.includes('--divergences')) {
    [...found.keys()].sort().forEach((key) => { const [scorer, id] = key.split('|'); console.log(JSON.stringify({ scorer, case: id, ...found.get(key) })); });
  } else {
    // --- the table: exactly what the scorers give ---
    const mine = new Set([...Object.keys(scorers), 'draws.pick3Bets']);
    const known = new Set([...ids, ...Object.keys(fixture.properties)]);
    const tableProblems = (table, given) => {
      const problems = [];
      const recorded = new Map();
      table.forEach((entry) => {
        const missing = ['scorer', 'case', 'gives', 'expects', 'finding'].filter((key) => !(key in entry));
        if (missing.length) { problems.push(`a table entry lacks ${missing}: ${JSON.stringify(entry)}`); return; }
        if (!known.has(entry.case)) problems.push(`the table names a case the fixture does not have: ${entry.case}`);
        if (!mine.has(entry.scorer)) return;          // the Python runner's entries are judged there
        const key = `${entry.scorer}|${entry.case}`;
        if (recorded.has(key)) problems.push(`recorded twice: ${key}`);
        recorded.set(key, entry);
      });
      [...given.keys()].sort().forEach((key) => {
        const diff = given.get(key);
        if (!recorded.has(key)) problems.push(`NOT RECORDED: ${key} gives ${JSON.stringify(diff.gives)}, the fixture expects ${JSON.stringify(diff.expects)}`);
        else {
          const entry = recorded.get(key);
          try { assert.deepStrictEqual({ gives: entry.gives, expects: entry.expects }, diff); } catch (e) {
            problems.push(`CHANGED: ${key} gives ${JSON.stringify(diff.gives)} (expects ${JSON.stringify(diff.expects)}), recorded ${JSON.stringify(entry.gives)} (expects ${JSON.stringify(entry.expects)})`);
          }
        }
      });
      [...recorded.keys()].sort().forEach((key) => {
        if (!given.has(key)) problems.push(`NO LONGER GIVEN: ${key} now agrees with the fixture - take its entry out of KNOWN_DIVERGENCES`);
      });
      return problems;
    };
    const problems = tableProblems(fixture.KNOWN_DIVERGENCES, found);
    ok(problems.length === 0, `the scoring fixture and the pages' scorers:\n  ${problems.join('\n  ')}`);
    // the table pins each entry: one taken out fails, and so does one the scorer no longer gives
    if (found.size) {
      const first = [...found.keys()].sort()[0];
      const without = fixture.KNOWN_DIVERGENCES.filter((e) => `${e.scorer}|${e.case}` !== first);
      ok(tableProblems(without, found).some((p) => p.startsWith('NOT RECORDED')), 'an unrecorded divergence passes');
      const stale = new Map([...found].filter(([key]) => key !== first));
      ok(tableProblems(fixture.KNOWN_DIVERGENCES, stale).some((p) => p.startsWith('NO LONGER GIVEN')), 'a stale entry passes');
    }
    const recordedMine = fixture.KNOWN_DIVERGENCES.filter((e) => mine.has(e.scorer)).length;
    console.log(`scoring: ${fixture.cases.length} cases, ${Object.keys(scorers).length} scorers, ${stated} answers, ${found.size} differ exactly as the ${recordedMine} recorded entries of KNOWN_DIVERGENCES say; ${checks} checks passed`);
  }
} finally {
  fs.rmSync(tmp, { recursive: true, force: true });
}
