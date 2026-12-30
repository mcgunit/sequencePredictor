'use strict';
// The Signals card and its notifications (signals.js, 27 Dec 2026): what counts as a signal and what does not, that a
// game nothing could be checked on never reads "nothing found", and that a new signal is told once - all on hand-made
// parts and a temporary folder. The route on a report is in test/admin.test.js.

const assert = require('assert');
const fs = require('fs');
const os = require('os');
const path = require('path');
const signals = require('../signals');

let checks = 0;
const ok = (cond, text) => { checks += 1; assert.ok(cond, text); };

const check = (verdict, extra = {}) => ({ verdict, valLoss: 2.28, baselineLoss: 2.3, margin: 0.004, windows: 700, date: '2026-12-26', basis: 'validation', ...extra });
const dl = (row, verdict, extra) => ({ row, learning: check(verdict, extra) });
const q0 = (rows = [], over = {}) => ({ test: { method: 'exact', alpha: 0.05, family: 20, ...over }, confirmed: rows.filter((r) => r.fresh && r.fresh.state === 'confirmed').map((r) => r.row), rows });
const line = (row, p, pHolm, extra = {}) => ({ row, mean: 0.42, null: 0.3, live: 90, p, pHolm, inFamily: true, ...extra });
const watch = (reasons = [], extra = {}) => ({ reasons, canRing: ['window', 'history', 'change', 'q2', 'ae'], falseAlarm: 0.01,
  tests: { window: { p: 0.2, draws: 60, sees: 3.1 }, history: { p: 0.004, draws: 7963, sees: 1.15 }, change: { p: 0.5, draws: 60 } },
  ae: { date: '2026-12-26', crossing: 'low', pool: 200, falseAlarm: 0.01 }, q2: { status: 'within', real: 0.7, threshold: 0.65 }, ...extra });
const parts = (over = {}) => ({ game: 'pick3', group: 'Lottery', unit: 'days', market: false, q0: q0(), learning: [dl('GNN Model', 'counts-only')], watch: watch(), planted: {}, ...over });
const of = (over) => signals.gameSignals(parts(over));
const kinds = (g) => g.signals.map((s) => s.kind).join();

// --- nothing found, and nothing looked at -----------------------------------------------------------------------
{
  const g = of();
  ok(g.state === 'none' && g.signals.length === 0 && g.checked.join() === '1 deep-learning row,hits of 20 rows,number counts,Q2,autoencoder' && g.notChecked.length === 0 && g.notes.length === 0, 'all five checks made, nothing found');
  ok(g.drawsSee.times === 1.15 && g.drawsSee.draws === 7963 && g.rowsSee.state === 'unknown', 'with what the count test sees, and that the rows\' sight is not known');
  const blank = of({ q0: null, learning: [], watch: null });
  ok(blank.state === 'untested' && blank.checked.length === 0 && blank.notChecked.length === 5, 'nothing could be checked: untested, never "nothing found"');
  const few = of({ q0: q0([], { family: 0 }), watch: watch([], { canRing: ['window'], q2: { status: 'too few draws' } }) });
  ok(few.checked.length === 2 && few.notChecked.includes('autoencoder (not judged yet)') && few.notChecked.some((x) => /too few live results/.test(x)) && few.notChecked.some((x) => /Q2 \(too few draws\)/.test(x)), 'what could not be checked is named with why');
  ok(of({ watch: watch([], { canRing: [], q2: null }), errors: ['q2'] }).notChecked.some((x) => /Q2 \(could not be read\)/.test(x)), 'a record that did not load is said');
  const market = signals.gameSignals(parts({ game: 'crypto', market: true, watch: watch([], { canRing: ['q2'], tests: null }) }));
  // 2026-12-28: the market-rows report is not read here, and says where to look; a lottery game says nothing of either
  ok(market.notChecked.includes('size of moves (no test yet)') && market.notChecked.includes('market rows (see the Market rows card)')
    && !of().notChecked.some((x) => /market rows|size of moves/.test(x)), `a market names what this card does not read: ${market.notChecked.join()}`);
  ok(!market.notChecked.some((x) => /number counts/.test(x)) && market.drawsSee === null, 'a market has no fair draw to count against: that check is not missing there');
  const note = of({ watch: watch([], { q2: { status: 'above band, not shuffled', real: 0.9, threshold: 0.7 } }) });
  ok(note.state === 'none' && note.notes.length === 1 && /not clearly more than the same days in another order/.test(note.notes[0]), 'Q2 told by frequencies alone: no signal, and not kept quiet either');
  ok(/Whether their order adds to it, Q2 cannot tell\.$/.test(note.notes[0]) && !/not to their order/.test(note.notes[0]), 'and it draws no conclusion about the order, which this test did not show');
  // a bound no score can pass: no check, never "nothing found by Q2"
  const undecided = of({ watch: watch([], { canRing: ['window', 'ae'], q2: { status: 'cannot be decided', real: 0.92, threshold: 0.68 } }) });
  ok(undecided.state === 'none' && !undecided.checked.includes('Q2') && undecided.notChecked.includes('Q2 (cannot be decided)') && undecided.notes.join() === 'Q2: the real days differ from fair ones. Whether their order adds to it could not be decided: no score could have passed its bar.',
    `a bound out of reach is not a check, and what it did show is said: ${undecided.notes.join()}`);
  ok(/^Q2: whether the real days differ from fair ones could not be decided/.test(of({ watch: watch([], { canRing: [], q2: { status: 'cannot be decided', real: 0.7, threshold: 1 } }) }).notes[0]), 'nor is the null band read when that is what is out of reach');
  // the size of moves on a market (2026-12-28): a note, no signal, no pattern chip, no notification - and never on a lottery game
  const clusters = { clusters: true, size: 0.0913, p: 0.00025, sees: 0.064 };
  const moves = signals.gameSignals(parts({ game: 'crypto', market: true, watch: watch([], { canRing: ['q2'], tests: null, q2: { status: 'above band, not shuffled', direct: clusters } }) }));
  ok(moves.state === 'none' && moves.signals.length === 0 && moves.checked.includes('size of moves') && moves.notes.length === 2
    && /size of moves clusters from one day to the next \(0\.09, p < 0\.001\)\. It says nothing about up or down\.$/.test(moves.notes[1]), `known clustering is a note: ${moves.notes.join(' / ')}`);
  const calm = signals.gameSignals(parts({ game: 'shares', market: true, watch: watch([], { canRing: ['q2'], tests: null, q2: { status: 'within', direct: { ...clusters, clusters: false, p: 0.07 } } }) }));
  ok(calm.notes.length === 0 && calm.checked.includes('size of moves'), 'tested and not shown: checked, nothing claimed');
  ok(of({ watch: watch([], { q2: { status: 'within', direct: clusters } }) }).notes.length === 0, 'on a lottery game nothing is said of it');
}

// --- a deep-learning row that learns ---------------------------------------------------------------------------------
{
  const g = of({ learning: [dl('GNN Model', 'learns'), dl('LSTM Base Model', 'counts-only')] });
  ok(g.state === 'lead' && kinds(g) === 'learns' && g.signals[0].row === 'GNN Model' && /^GNN sees a pattern/.test(g.signals[0].words), 'a row that learns is a lead');
  ok(/0\.0200 below/.test(g.signals[0].why) && /at most 0\.0040 below/.test(g.signals[0].why) && /700 days/.test(g.signals[0].why), `with its figures: ${g.signals[0].why}`);
  ok(of({ learning: [dl('GNN Model', 'learns', { basis: 'training' })] }).state === 'none' && of({ learning: [dl('GNN Model', 'learns', { basis: 'training' })] }).notChecked[0] === '1 deep-learning row (trained on every day)',
    'read on its training draws it is no signal, and no check either');
  const part = of({ learning: [dl('GNN Model', 'counts-only'), dl('LSTM Base Model', 'unchecked', { windows: 12 }), dl('TCN Base Model', 'unchecked', { basis: 'training', windows: 0 })] });
  ok(part.checked[0] === '1 deep-learning row' && part.notChecked.join() === '1 deep-learning row (too few draws held back),1 deep-learning row (trained on every day)', 'rows that were not checked are said beside the ones that were');
  // a row that stopped running keeps its last check in the report
  const old = [dl('GNN Model', 'learns', { date: '2026-12-01' }), dl('LSTM Base Model', 'counts-only')];
  ok(of({ learning: old }).state === 'none' && signals.currentChecks(old).length === 1, 'a check left behind by a row that no longer runs is not today\'s signal');
  ok(of({ learning: [dl('GNN Model', 'learns', { date: '2026-12-12' }), dl('LSTM Base Model', 'counts-only')] }).state === 'lead', 'one exactly two weeks behind still counts');
  // every deep-learning row stopped: the game's newest draw shows it
  const gone = of({ learning: [dl('GNN Model', 'learns', { date: '2026-08-15' })], newest: '2026-12-26' });
  ok(gone.state === 'none' && gone.notChecked.includes('deep-learning rows (none in the last 14 days)') && of({ learning: [] }).notChecked.includes('deep-learning rows (no check yet)'), 'all of them stopped: no signal and no check');
  const alarm = { 'GNN Model': { current: true, passed: true, fair: false, weakest: 0.1, words: 'sees x', shape: 'pick3', row: 'GNN Model' } };
  const doubted = of({ learning: [dl('GNN Model', 'learns')], planted: alarm });
  ok(/no proof/.test(doubted.signals[0].why) && doubted.rowsSee.state === 'unknown', 'a row that also sees one in fair draws: said, and it is no instrument');
}

// --- a set game's row that reacts to the last draws though its loss does not show it (2026-12-28) ------------------------
{
  const reading = { z: 4.32, reads: true, rowHit: 0.301, countsHit: 0.284, draws: 700 };
  const g = of({ game: 'keno', unit: 'draws', learning: [dl('GNN Model', 'counts-only', { inputReading: reading }), dl('LSTM Base Model', 'counts-only', { inputReading: { ...reading, z: 2.9, reads: false } })] });
  ok(g.state === 'lead' && kinds(g) === 'reads' && g.signals[0].row === 'GNN Model' && /^GNN reacts to the draws before \(z 4\.3\)$/.test(g.signals[0].words), `to be confirmed, with its z: ${g.signals.map((s) => s.words).join()}`);
  ok(/30\.1% of the drawn ones, the most frequent numbers 28\.4%/.test(g.signals[0].why) && /no second proof/.test(g.signals[0].why), `and with what it is worth: ${g.signals[0].why}`);
  ok(kinds(of({ learning: [dl('GNN Model', 'learns', { inputReading: reading })] })) === 'learns', 'a row its loss already shows is named once');
  ok(of({ learning: [dl('GNN Model', 'learns', { basis: 'training', inputReading: reading })] }).state === 'none' && of({ learning: [dl('GNN Model', 'counts-only', { inputReading: { ...reading, z: null } })] }).state === 'none',
    'not on its training draws, and not without its z');
}

// --- the special numbers read apart: the stars, the dream and Viking number, Joker+'s sign (2026-12-29) -----------------
{
  const main = { z: 4.32, reads: true, rowHit: 0.301, countsHit: 0.284, draws: 700 };
  const special = { z: 5.08, reads: true, rowHit: 0.252, countsHit: 0.171, draws: 700 };
  const quiet = (r) => ({ ...r, z: 1.2, reads: false });
  const at = (game, ...learning) => of({ game, unit: 'draws', learning });
  const g = at('euromillions', dl('GNN Model', 'counts-only', { inputReading: quiet(main), specialReading: special }));
  ok(g.state === 'lead' && g.signals.length === 1 && g.signals[0].key === 'euromillions|readsSpecial|GNN Model' && g.signals[0].kind === 'readsSpecial' && g.signals[0].state === 'lead'
    && g.signals[0].words === 'GNN reacts to the draws before with its stars (z 5.1)', `a rule in the stars alone is a lead of its own: ${g.signals.map((s) => s.words).join()}`);
  ok(/its own top stars held 25\.2% of the drawn ones, the most frequent stars 17\.1%\. Its loss does not show it\. The same reading after the next draw is no second proof/.test(g.signals[0].why), `with what it is worth: ${g.signals[0].why}`);
  [['eurodreams', 'dream number'], ['vikinglotto', 'Viking number'], ['jokerplus', 'zodiac sign']].forEach(([game, name]) => {
    const s = at(game, dl('GNN Model', 'counts-only', { specialReading: special })).signals;
    ok(s.length === 1 && s[0].words === `GNN reacts to the draws before with its ${name} (z 5.1)` && s[0].why.includes(`its own ${name} was the drawn one 25.2% of the time, the most frequent ${name} 17.1%`), `${game}: ${s.map((x) => `${x.words}. ${x.why}`).join()}`);
  });
  ok(kinds(at('euromillions', dl('GNN Model', 'counts-only', { inputReading: main, specialReading: special }))) === 'reads,readsSpecial', 'main numbers and stars both: two findings');
  // a row that learns: its loss is that of all its numbers, so the stars are named apart only beside main numbers that follow too
  const learnt = at('euromillions', dl('GNN Model', 'learns', { inputReading: quiet(main), specialReading: special }));
  ok(kinds(learnt) === 'learns' && /Its stars react to the draws before \(z 5\.1\), which may be the pattern\./.test(learnt.signals[0].why), `named once, by its loss, and the line says which numbers: ${learnt.signals[0].why}`);
  ok(kinds(at('jokerplus', dl('GNN Model', 'learns', { specialReading: special }))) === 'learns' && /Its zodiac sign reacts to/.test(at('jokerplus', dl('GNN Model', 'learns', { specialReading: special })).signals[0].why), 'so on Joker+, whose digits have no reading of their own');
  const two = at('euromillions', dl('GNN Model', 'learns', { inputReading: main, specialReading: special }));
  ok(kinds(two) === 'learns,readsSpecial' && !/stars/.test(two.signals[0].why) && !/Its loss does not show it/.test(two.signals[1].why), 'its main numbers are behind the loss: the stars are a second finding');
  ok(!/stars/.test(at('euromillions', dl('GNN Model', 'learns', { specialReading: quiet(special) })).signals[0].why), 'stars that do not react are not named');
  ok([dl('GNN Model', 'counts-only', { specialReading: quiet(special) }), dl('GNN Model', 'counts-only', { specialReading: { ...special, z: null } }), dl('GNN Model', 'unchecked', { basis: 'training', windows: 0, specialReading: special })]
    .every((x) => at('euromillions', x).signals.length === 0) && at('lotto', dl('GNN Model', 'counts-only', { specialReading: special })).signals.length === 0,
  'not under its bar, without its z, on its training draws, nor on a game without special numbers');
  // whether they were read is said; a day file of before has no such reading
  ok(g.checked.includes('the stars of 1 deep-learning row') && !g.notChecked.some((x) => /stars/.test(x)), `read: ${g.checked.join()}`);
  const before = at('euromillions', dl('GNN Model', 'counts-only', { inputReading: quiet(main) }));
  ok(before.state === 'none' && before.signals.length === 0 && before.notChecked.includes('the stars (no reading yet)') && !before.checked.some((x) => /stars/.test(x)), `a check of before 2026-12-29: ${before.notChecked.join()}`);
  const some = at('vikinglotto', dl('GNN Model', 'counts-only', { specialReading: quiet(special) }), dl('LSTM Base Model', 'counts-only'));
  ok(some.checked.includes('the Viking number of 1 deep-learning row') && some.notChecked.includes('the Viking number of 1 deep-learning row (no reading yet)'), 'read on some rows only: both are said');
  ok(['lotto', 'keno', 'pick3'].every((game) => { const x = at(game, dl('GNN Model', 'counts-only')); return ![...x.checked, ...x.notChecked].some((y) => /no reading yet/.test(y)); }), 'a game without special numbers says nothing of them');
  // the pages use the same names
  const page = fs.readFileSync(path.join(__dirname, '..', 'web', 'src', 'pages', 'admin', 'planted.tsx'), 'utf-8');
  ok(Object.entries(signals.SPECIALS).every(([game, s]) => page.includes(`${game}: { name: '${s.name}'${s.plural ? ', plural: true' : ''} }`)), 'signals.js and the Models page name them alike');
}

// --- a row's hits -------------------------------------------------------------------------------------------------
{
  ok(of({ q0: q0([line('A Model', 0.03, 0.4)]) }).state === 'none', 'under 5% before the correction: no signal, chance fills that every week');
  ok(of({ q0: q0([line('A Model', 0.03, 0.4, { fresh: { state: 'running' } })]) }).state === 'none', 'followed: no signal yet');
  const holds = of({ q0: q0([line('A Model', 0.001, 0.02)]) });
  ok(holds.state === 'lead' && kinds(holds) === 'holds' && /0\.420 hits per day, 0\.300 for fair draws, p 0\.001, 0\.020 corrected for the 20 rows/.test(holds.signals[0].why), `under 5% after it: ${holds.signals[0].why}`);
  ok(of({ q0: q0([line('A Model', 0.001, 0.05)]) }).state === 'none', 'exactly 5% does not hold');
  ok(of({ q0: q0([line('A Model', 0.001, 0.02, { inFamily: false })]) }).state === 'none', 'a row outside the family is not compared');
  const fresh = { state: 'confirmed', verdictLength: 104, mean: 0.45, null: 0.3, p: 0.003 };
  const conf = of({ q0: q0([line('A Model', 0.001, 0.02, { fresh }), line('B Model', 0.001, 0.03)]), learning: [dl('GNN Model', 'learns')] });
  ok(conf.state === 'confirmed' && kinds(conf) === 'confirmed,holds,learns' && conf.signals.filter((s) => s.row === 'A Model').length === 1, 'a confirmed row comes first and is named once');
  ok(/held on 104 new days/.test(conf.signals[0].words) && /0\.450 hits per day on the new ones, 0\.300/.test(conf.signals[0].why), `confirmed on its new draws: ${conf.signals[0].words}`);
  // a test on new draws that failed, and a method that changed
  const failed = { state: 'not confirmed', verdictLength: 104, p: 0.2, attempt: 3 };
  ok(of({ q0: q0([line('A Model', 0.001, 0.02, { fresh: failed })]) }).state === 'none', 'hits that did not hold on new draws are no signal, whatever the whole record reads');
  ok(of({ q0: q0([line('A Model', 0.001, 0.02, { fresh: { state: 'running' } })]) }).state === 'lead', 'while it is being followed it is one');
  ok(/changed on 2026-12-24: the days before are the earlier method's/.test(of({ q0: q0([line('A Model', 0.001, 0.02, { seriesBreak: '2026-12-24' })]) }).signals[0].why), 'a record over two methods says so');
  const judged = { ...fresh, verdictAt: '2026-06-01' };
  const old = of({ q0: q0([line('A Model', 0.3, 1, { fresh: judged, seriesBreak: '2026-12-24' })]) });
  ok(old.state === 'lead' && old.signals.length === 1 && /before its method changed$/.test(old.signals[0].words) && /judged through 2026-06-01/.test(old.signals[0].why) && /another one since 2026-12-24/.test(old.signals[0].why),
    `confirmed with an earlier method: to be shown again: ${old.signals[0].words}`);
  ok(of({ q0: q0([line('A Model', 0.3, 1, { fresh: judged, seriesBreak: '2026-05-01' })]) }).state === 'confirmed', 'a method change before the verdict leaves it standing');
  const market = signals.gameSignals(parts({ game: 'crypto', market: true, q0: q0([line('A Model', 0.001, 0.02, { fresh })], { method: 'permutation' }) }));
  ok(/its own tickets shuffled/.test(market.signals[0].why) && /no direction/.test(market.signals[0].why), 'a market row is held against its shuffled tickets, and says no direction');
}

// --- the draws themselves -----------------------------------------------------------------------------------------
{
  const g = of({ watch: watch(['history', 'q2', 'ae']) });
  ok(kinds(g) === 'uneven,discrim,unusual' && g.state === 'lead', 'a count test, Q2 and the autoencoder');
  ok(/all 7,963 days against fair draws/.test(g.signals[0].words) && /p 0\.004/.test(g.signals[0].why) && /under 0\.01/.test(g.signals[0].why), `which test, with its p and its rate: ${g.signals[0].words}`);
  ok(/easiest to reconstruct of 200 days; 1 in 100 does by chance\./.test(g.signals[2].why) && /hardest/.test(of({ watch: watch(['ae'], { ae: { crossing: 'high', pool: 200, falseAlarm: 0.01 } }) }).signals[0].why), 'the autoencoder: which way, and its rate');
  // verdict rule 7 (2026-12-30): the bar is made from fair histories read as the real one is - the reason names them; an
  // older record's reason is as it was. Hand-made records (test/q2rule7.js) through the Randomness watch's own builder
  {
    const rule7 = require('./q2rule7');
    const admin = require('../admin');
    const watch7 = (record) => admin.randomnessSummary({ games: { [record.game]: { models: [], randomnessWatch: {} } } }, { [record.game]: record }).games[0];
    const m7 = signals.gameSignals(parts({ game: 'crypto', market: true, watch: watch7(rule7.market()) }));
    ok(kinds(m7) === 'discrim' && m7.state === 'lead' && /^0\.973 against a bar of 0\.841, made from 12 fair histories read the same way, and above the same days in another order\./.test(m7.signals[0].why)
      && /it says no direction/.test(m7.signals[0].why), `rule 7, a market above: a lead with its bar and what the bar is made from: ${m7.signals[0].why}`);
    const l7 = signals.gameSignals(parts({ game: 'lotto', unit: 'draws', watch: watch7(rule7.lottery()) }));
    ok(l7.state === 'none' && l7.signals.length === 0 && l7.checked.includes('Q2') && l7.notes.length === 0, 'rule 7, a lottery game within: checked, nothing found');
    const f7 = signals.gameSignals(parts({ game: 'lotto', unit: 'draws', watch: watch7(rule7.failed()) }));
    ok(f7.signals.length === 0 && !f7.checked.includes('Q2') && f7.notChecked.includes('Q2 (failed)'), 'rule 7, a failed run: not checked, and said');
    ok(g.signals[1].why === '0.700 against a bar of 0.650, and above the same days in another order.', `an older record's reason is unchanged: ${g.signals[1].why}`);
    // verdict rule 8 (2026-12-31): the bar is a rank - the highest of the fair histories read the same way, the 2nd
    // highest when one of them may read above (79 fair histories on); within and failed read as under rule 7
    const rule8 = rule7.rule8;
    const m8 = signals.gameSignals(parts({ game: 'crypto', market: true, watch: watch7(rule8.market()) }));
    ok(kinds(m8) === 'discrim' && m8.state === 'lead' && /^0\.975 against a bar of 0\.839, the highest of 39 fair histories read the same way, and above the same days in another order\./.test(m8.signals[0].why)
      && /it says no direction/.test(m8.signals[0].why) && !/made from|NaN|undefined|null/.test(m8.signals[0].why), `rule 8, a market above: a lead with its bar and what the bar is: ${m8.signals[0].why}`);
    const two8 = signals.gameSignals(parts({ game: 'lotto', unit: 'draws', watch: watch7(rule8.lottery({ status: 'above', histories_scored: { null: 79, shuffled: 20 }, real_max_of_suite_mean: 0.6262,
      null_threshold: 0.6207, rank_allowed: 1, null_histories_above: 1, null_rank_p: 0.025, above_null_band: true, survives_marginals_control: true })) }));
    ok(two8.signals[0].why === '0.626 against a bar of 0.621, the 2nd highest of 79 fair histories read the same way, and above the same draws in another order.',
      `rule 8 with one fair history allowed above: ${two8.signals[0].why}`);
    const l8 = signals.gameSignals(parts({ game: 'lotto', unit: 'draws', watch: watch7(rule8.lottery()) }));
    ok(l8.state === 'none' && l8.signals.length === 0 && l8.checked.includes('Q2') && l8.notes.length === 0, 'rule 8, a lottery game within (2 fair histories above): checked, nothing found');
    const f8 = signals.gameSignals(parts({ game: 'lotto', unit: 'draws', watch: watch7(rule8.failed()) }));
    ok(f8.signals.length === 0 && !f8.checked.includes('Q2') && f8.notChecked.includes('Q2 (failed)'), 'rule 8, a failed run (38 fair histories): not checked, and said');
    const u8 = signals.gameSignals(parts({ game: 'crypto', market: true, watch: watch7(rule8.market({ status: 'cannot be decided', undecidable: true, shuffled_threshold: 1.004 })) }));
    ok(u8.signals.length === 0 && u8.notes.some((n) => /^Q2: the real days differ from fair ones\. Whether their order adds to it could not be decided/.test(n)), `rule 8, a bound out of reach: a note, no signal: ${u8.notes.join(' / ')}`);
  }
  // the market caveat: on every kind there, on none of a lottery game
  const all = (market) => signals.gameSignals(parts({ market, q0: q0([line('A Model', 0.001, 0.02), line('B Model', 0.001, 0.02, { fresh: { state: 'confirmed', verdictLength: 60 } })]),
    learning: [dl('GNN Model', 'learns')], watch: watch(['q2', 'ae']) })).signals;
  const says = (s) => (s.kind === 'unusual' ? /more on a market/.test(s.why) : /no direction/.test(s.why));
  ok(all(true).length === 5 && all(true).every(says) && !all(false).some(says), 'on a market every signal says what calm and wild stretches do; on a lottery game none does');
}

// --- how weak a pattern the rows can see ---------------------------------------------------------------------------------
{
  const c = (row, weakest, extra = {}) => ({ row, current: true, passed: true, blind: false, fair: true, weakest, shape: 'pick3', words: `sees a digit at ${weakest}`, ...extra });
  const planted = { a: c('A Model', 0.5), b: c('B Model', 0.2), d: c('D Model', 0.2), e: c('E Model', 0.1, { current: false }) };
  const r = signals.rowsSee(planted, ['pick3']);
  ok(r.state === 'seen' && r.words === 'a digit at 0.2' && r.rows.join() === 'B Model,D Model' && r.ownShape === true, 'the weakest a current control passed at, and every row that did; an outdated one does not count');
  ok(signals.rowsSee(planted, null).ownShape === false, 'on another game\'s shape it says so');
  ok(signals.rowsSee({ a: { row: 'A Model', current: true, passed: false, blind: true, fair: true } }, null).state === 'blind', 'only blind rows: blind');
  ok(signals.rowsSee({ a: c('A Model', 0.1, { passed: false }) }, null).state === 'unknown', 'a control that did not pass shows no sight');
  ok(of({ planted }).rowsSee.ownShape === true && of({ game: 'keno', planted }).rowsSee.ownShape === false && of({ learning: [dl('GNN Model', 'learns')], planted: { 'GNN Model': { current: false, fair: false } } }).signals[0].why.includes('no proof') === false,
    'Pick3 has its own shape, Keno has not; an outdated control says nothing about a row');
  ok(of({ game: 'keno', planted: { a: c('XGBoost Model', 0.1, { shape: 'keno' }) } }).rowsSee.ownShape === true && of({ game: 'jokerplus', planted: { a: c('XGBoost Model', 0.1, { shape: 'jokerplus' }) } }).rowsSee.ownShape === true,
    'a control on a game\'s own size of draws says so on every number game, whichever family of rows made it');
  ok(signals.rowsSee({}, null).state === 'unknown' && signals.rowsSee({ e: c('E Model', 0.1, { current: false }) }, null).state === 'unknown', 'no current control: not known, never blind');
}

// --- told once ---------------------------------------------------------------------------------------------------------
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'signals-'));
try {
  const DAY = 86400000;
  const t = Date.parse('2026-12-27T08:00:00Z');
  const sent = [];
  const notify = (n) => { sent.push(n); return n; };
  const quiet = signals.view([parts()]);
  const learns = (...rows) => signals.view([parts({ learning: rows.map((r) => dl(r, 'learns')) }), parts({ game: 'keno' })]);
  ok(signals.announce(quiet, { root: tmp, notify, now: t }).length === 0 && sent.length === 0, 'nothing found: no note');
  signals.announce(learns('GNN Model'), { root: tmp, notify, now: t });
  ok(sent.length === 1 && sent[0].kind === 'signal' && sent[0].level === 'info' && sent[0].title === 'Pick3: a possible signal' && sent[0].link.href === '/admin/controls#signals', 'a new signal: one note, to the card');
  ok(/^GNN sees a pattern/.test(sent[0].body[0]) && /To be confirmed: .* chance gives one now and then/.test(sent[0].body[1]), 'it says what, and that chance does this too');
  ok((fs.statSync(signals.fileOf(tmp)).mode & 0o777) === 0o600, 'the store is the server\'s own');
  signals.announce(learns('GNN Model'), { root: tmp, notify, now: t + DAY });
  ok(sent.length === 1, 'still there the next day: not again');
  ok(signals.view([parts({ learning: [dl('GNN Model', 'learns')] })], { store: signals.load(tmp) }).games[0].signals[0].since === new Date(t).toISOString(), 'the card says when it was first seen');
  signals.announce(learns('GNN Model', 'LSTM Base Model'), { root: tmp, notify, now: t + 2 * DAY });
  ok(sent.length === 2 && sent[1].title === 'Pick3: a possible signal' && /^LSTM Base/.test(sent[1].body[0]), 'a second row: told on its own, without the first');

  // gone and back: not told again inside the quiet time, its first day kept; told again after it
  signals.announce(quiet, { root: tmp, notify, now: t + 3 * DAY });
  ok(signals.load(tmp).signals['pick3|learns|GNN Model'].open === false, 'gone');
  ok(signals.view([parts({ learning: [dl('GNN Model', 'learns')] })], { store: signals.load(tmp) }).games[0].signals[0].since === null, 'a day no run has seen it: no first day from an earlier spell');
  signals.announce(learns('GNN Model'), { root: tmp, notify, now: t + 10 * DAY });
  ok(sent.length === 2 && signals.load(tmp).signals['pick3|learns|GNN Model'].since === t, 'back within two weeks: quiet, and its first day stays');
  signals.announce(quiet, { root: tmp, notify, now: t + 11 * DAY });
  signals.announce(learns('GNN Model'), { root: tmp, notify, now: t + 30 * DAY });
  ok(sent.length === 3 && signals.load(tmp).signals['pick3|learns|GNN Model'].since === t + 30 * DAY, 'back after them: told as new');
  signals.announce(quiet, { root: tmp, notify, now: t + 200 * DAY });
  ok(Object.keys(signals.load(tmp).signals).length === 0, 'forgotten after ninety days without it');

  // told once however long it stays, looked at every day or not for weeks
  const root2 = path.join(tmp, 'long');
  sent.length = 0;
  for (let d = 0; d <= 40; d += 1) signals.announce(learns('GNN Model'), { root: root2, notify, now: t + d * DAY });
  signals.announce(learns('GNN Model'), { root: root2, notify, now: t + 70 * DAY });
  ok(sent.length === 1 && signals.load(root2).signals['pick3|learns|GNN Model'].since === t, 'forty days in a row and a month without a look: one note, the same first day');
  signals.announce(quiet, { root: root2, notify, now: t + 71 * DAY });
  signals.announce(learns('GNN Model'), { root: root2, notify, now: t + 70 * DAY + 13 * DAY });
  signals.announce(quiet, { root: root2, notify, now: t + 84 * DAY });
  ok(sent.length === 1, 'back after thirteen days: quiet');
  signals.announce(quiet, { root: root2, notify, now: t + 83 * DAY + 85 * DAY });
  ok(signals.load(root2).signals['pick3|learns|GNN Model'], 'kept for ninety days');
  signals.announce(learns('GNN Model'), { root: root2, notify, now: t + 83 * DAY + 86 * DAY });
  ok(sent.length === 2, 'and told as new after that long');
  const root3 = path.join(tmp, 'kinds');
  sent.length = 0;
  signals.announce(signals.view([parts({ watch: watch(['window']) }), parts({ game: 'lotto', watch: watch(['q2']) })]), { root: root3, notify, now: t });
  ok(sent.map((n) => n.title).join() === 'Pick3: a possible signal,Lotto: a possible signal', 'uneven counts and Q2 are told too, a note a game');

  // the autoencoder is on the card and never told; a note that could not be kept is tried again
  sent.length = 0;
  signals.announce(signals.view([parts({ watch: watch(['ae']) })]), { root: tmp, notify, now: t + 201 * DAY });
  ok(sent.length === 0, 'the autoencoder\'s ring raises no note');
  signals.announce(learns('GNN Model'), { root: tmp, notify: () => null, now: t + 202 * DAY });
  signals.announce(learns('GNN Model'), { root: tmp, notify, now: t + 203 * DAY });
  ok(sent.length === 1, 'a note that could not be kept is raised by the next run');

  // a row that reacts is told once and stays to be confirmed however many days in a row it reads so (2026-12-28)
  const root4 = path.join(tmp, 'reads');
  const reacts = () => signals.view([parts({ game: 'keno', learning: [dl('GNN Model', 'counts-only', { inputReading: { z: 4.3, reads: true, rowHit: 0.3, countsHit: 0.28, draws: 700 } })] })], { store: signals.load(root4) });
  sent.length = 0;
  for (let d = 0; d <= 20; d += 1) signals.announce(reacts(), { root: root4, notify, now: t + d * DAY });
  ok(sent.length === 1 && sent[0].title === 'Keno: a possible signal' && reacts().confirmed === 0 && reacts().leads === 1, 'twenty days in a row: one note, never confirmed');
  // the special numbers beside it are a new signal of their own (2026-12-29), on a store that knows the main one already
  const rule = (z) => ({ z, reads: z > 3, rowHit: 0.3, countsHit: 0.2, draws: 700 });
  const stars = (special) => signals.view([parts({ game: 'euromillions', unit: 'draws', learning: [dl('GNN Model', 'counts-only', { inputReading: rule(4.3), ...(special ? { specialReading: rule(special) } : {}) })] })], { store: signals.load(root4) });
  sent.length = 0;
  signals.announce(stars(null), { root: root4, notify, now: t });
  signals.announce(stars(1.1), { root: root4, notify, now: t + DAY });
  for (let d = 2; d <= 20; d += 1) signals.announce(stars(5.1), { root: root4, notify, now: t + d * DAY });
  ok(sent.length === 2 && /^GNN reacts to the draws before \(z 4\.3\)/.test(sent[0].body[0]) && /^GNN reacts to the draws before with its stars \(z 5\.1\)/.test(sent[1].body[0]) && sent[1].body.length === 2 && sent[1].title === 'EuroMillions: a possible signal',
    `the stars are told apart from the main numbers, once: ${JSON.stringify(sent.map((n) => n.body))}`);
  ok(stars(5.1).confirmed === 0 && stars(5.1).leads === 2 && stars(5.1).games[0].signals.map((s) => s.since).join() === [t, t + 2 * DAY].map((x) => new Date(x).toISOString()).join(), 'each with its own first day, never confirmed');
  // the known clustering of a market tells nobody anything
  sent.length = 0;
  signals.announce(signals.view([parts({ game: 'crypto', market: true, watch: watch([], { canRing: ['q2'], tests: null, q2: { status: 'cannot be decided', direct: { clusters: true, size: 0.09, p: 0.0003 } } }) })]), { root: root4, notify, now: t });
  ok(sent.length === 0, 'the size of moves raises no notification');

  // confirmed is a new signal of its own; many at once stay one note a game
  const fresh = { state: 'confirmed', verdictLength: 104, mean: 0.45, null: 0.3, p: 0.003 };
  sent.length = 0;
  signals.announce(signals.view([parts({ q0: q0([line('A Model', 0.001, 0.02)]) })]), { root: tmp, notify, now: t + 204 * DAY });
  signals.announce(signals.view([parts({ q0: q0([line('A Model', 0.001, 0.02, { fresh })]) })]), { root: tmp, notify, now: t + 205 * DAY });
  ok(sent.length === 2 && sent[1].title === 'Pick3: a signal held on new days' && !sent[1].body.some((b) => /chance gives/.test(b)), 'a lead that is confirmed is told again, without the caveat');
  sent.length = 0;
  signals.announce(signals.view([parts({ q0: q0([line('A Model', 0.001, 0.02, { fresh })]), learning: [dl('GNN Model', 'learns')] })]), { root: path.join(tmp, 'mixed'), notify, now: t });
  ok(/held on new days/.test(sent[0].title) && /^A hits above chance/.test(sent[0].body[0]) && /^To be confirmed: GNN sees a pattern/.test(sent[0].body[1]), 'beside a confirmed one, a lead is marked as one');
  sent.length = 0;
  signals.announce(learns(...['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H'].map((x) => `${x} Model`)), { root: tmp, notify, now: t + 206 * DAY });
  ok(sent.length === 1 && sent[0].title === 'Pick3: 8 possible signals' && sent[0].body.length === 6 && /^And 4 more/.test(sent[0].body[4]), 'eight at once: one note, four named and the rest counted');
  ok(require('../notifications').LEVELS.includes(sent[0].level) && sent[0].body.every((b) => b.length <= 600), 'within what a notification holds');

  fs.writeFileSync(signals.fileOf(tmp), '{ not json');
  ok(Object.keys(signals.load(tmp).signals).length === 0, 'a broken store reads as empty');
  fs.writeFileSync(signals.fileOf(tmp), JSON.stringify({ signals: { 'pick3|learns|A Model': 'x', 'pick3|learns|B Model': { since: t, last: t } } }));
  ok(Object.keys(signals.load(tmp).signals).join() === 'pick3|learns|B Model', 'and a broken entry is left out');

  // --- raised when a run ends (jobs.js), whatever happens in it ---------------------------------------------------
  const { scheduleSignals, isSignalRun } = require('../jobs')._internals;
  ok(['pick3Predictor', 'kenoPredictor', 'cryptoPredictor', 'sharesPredictor', 'randomnessDiscrimination'].every(isSignalRun) && !isSignalRun('hyperoptBoost') && !isSignalRun('backtest'),
    'after a prediction run and after Q2, not after a tuner or a backtest');
  const later = []; const lines = [];
  const deps = { defer: (fn) => later.push(fn), root: tmp, notify, log: (l) => lines.push(l), check: () => learns('Z Model') };
  sent.length = 0;
  ok(scheduleSignals({ key: 'hyperoptBoost' }, deps) === false && scheduleSignals(null, deps) === false && later.length === 0, 'another job: nothing');
  ok(scheduleSignals({ key: 'pick3Predictor' }, deps) === true && later.length === 1 && sent.length === 0, 'on a later turn, after the run is recorded');
  later[0]();
  ok(sent.length === 1 && /signals: Pick3: a possible signal/.test(lines[0]), 'told, and in the schedule\'s log');
  scheduleSignals({ key: 'pick3Predictor' }, { ...deps, check: () => { throw new Error('no report'); } });
  later[1]();
  ok(sent.length === 1 && /could not look for new signals: no report/.test(lines[1]), 'a failure is one log line');
} finally {
  fs.rmSync(tmp, { recursive: true, force: true });
}

console.log(`signals.test.js: ${checks} checks passed`);
