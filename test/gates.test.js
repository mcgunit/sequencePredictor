'use strict';
// The tuning gate's record as the admin pages read it (gates.js, admin.js tuningGame / tuningSummary), for what
// src/TuningGate.py writes since 2026-12-22 (second audit, findings controls-eval-3 and controls-eval-4):
//   - the margin: k standard errors on top of the selection term for the trials the challenger is the best of, against
//     each reference in standard errors of the paired day-by-day difference ("n_trials", "selection_se",
//     "margin_total_se", "margins");
//   - the two kinds of score: the challenger's, incumbent's and default's are in-sample, "servedScoreOos" is what is
//     served scored on the draws dated after its install ("incumbent_oos", "installed").
// The records are written by the gate itself (python3, a fake study - no tuner, no file of the checkout), so the two
// sides cannot drift apart on a field name; an older record reads as it did.
//   node test/gates.test.js
const assert = require('assert');
const path = require('path');
const { spawnSync } = require('child_process');
const gates = require('../gates');
const admin = require('../admin');

let checks = 0;
const ok = (cond, msg) => { assert.ok(cond, msg); checks += 1; };
const near = (a, b, eps = 1e-9) => a !== null && b !== null && Math.abs(a - b) < eps;
const root = path.join(__dirname, '..');

// --- the gate writes four records ---------------------------------------------------------------------------------------
// forty days, challenger and references sharing their luck: a steady gain replaces as the best of 8; a level challenger
// is kept; a kept incumbent with 25 scored draws after its install carries an out-of-sample score, one with 15 does not
const PY = String.raw`
import json, math, sys
import optuna
from src.TuningGate import challenge, make_defaults

class Trial:
    def __init__(self, number, value, tuning):
        self.number, self.value, self.params = number, value, {"knob": 10 + number}
        self.state, self.user_attrs = optuna.trial.TrialState.COMPLETE, {"tuning": tuning}

class Study:
    def __init__(self, trials):
        self._trials = trials
        self.best_value = max(t.value for t in trials)
    def get_trials(self, deepcopy=False, states=None):
        return list(self._trials)

def series(values, first_key=100, dates=None):
    n = len(values)
    mean = sum(values) / n
    se = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1) / n)
    out = {"score": mean - se, "kind": "hits", "days": n, "score_se": se, "day_keys": list(range(first_key, first_key + n)), "day_values": list(values)}
    if dates:
        out["day_dates"] = dates
    return out

def days_from(first, n):
    from datetime import date, timedelta
    start = date.fromisoformat(first)
    return [(start + timedelta(days=i)).isoformat() for i in range(n)]

luck = [1.0 if i % 2 else -1.0 for i in range(40)]
incumbent = series(luck)
default = series([v - 0.5 for v in luck])
better = series([v + 0.05 + (0.02 if i % 3 == 0 else -0.01) for i, v in enumerate(luck)])
level = series([v + (0.02 if i % 3 == 0 else -0.02) for i, v in enumerate(luck)])
served = {"knob": 3}
defaults = make_defaults({"knob": 1}, served)

def gate(challenger, file=served, inc=incumbent, dflt=default, **kwargs):
    refs = {"incumbent": (inc["score"], inc), "default": (dflt["score"], dflt)}
    return challenge(Study([Trial(0, challenger["score"], challenger)]), set(), None, file, make_defaults({"knob": 1}, file), 10, "lotto_Markov",
                     se_margin=1.0, revert_margin=0.0, window_days=40, tuner="HyperoptStatistics", evaluate=lambda params, role: refs[role], **kwargs)["record"]

out = {"replaced": gate(better, n_trials=8), "kept": gate(level, n_trials=8)}
# the first record follows the install ("first seen"); as if it was written on 10 Dec, the next runs count from there
first = dict(out["kept"], installed=dict(out["kept"]["installed"], date="2026-12-10T06:00:00+00:00", through_date=None, through_key=None))
def later(n_after):
    window = days_from("2026-11-21", 20) + days_from("2026-12-11", n_after)
    values = [1.0 if i % 2 else 0.0 for i in range(20)] + [0.5 + (0.25 if i % 2 else -0.25) for i in range(n_after)]
    inc = series(values, 120, window)
    cha = series([v - 0.3 for v in values], 120, window)
    return gate(cha, file=dict(served, tuningGate={"Markov Model": first}), inc=inc, dflt=series([v - 1.0 for v in values], 120, window), n_trials=8)
out["oos15"], out["oos25"] = later(15), later(25)
json.dump(out, sys.stdout)
`;
const run = spawnSync('python3', ['-c', PY], { cwd: root, encoding: 'utf8', env: { ...process.env, PYTHONDONTWRITEBYTECODE: '1' }, maxBuffer: 16 * 1024 * 1024 });
ok(run.status === 0, `the gate wrote its records: ${run.stderr}`);
const rec = JSON.parse(run.stdout);

// --- the record itself: what the gate writes ------------------------------------------------------------------------------
const E8 = 1.4236;   // the expected maximum of 8 standard normals
ok(rec.replaced.decision === 'replaced' && rec.replaced.n_trials === 8 && near(rec.replaced.selection_se, E8, 1e-4) && near(rec.replaced.margin_total_se, E8 + 1, 1e-4)
  && rec.replaced.margin_se === 1 && rec.replaced.margins.incumbent.basis === 'paired' && rec.replaced.margins.incumbent.days === 40
  // forty paired days: the 2.42 standard errors are widened to the Student-t value with the same tail, 2.53
  && near(rec.replaced.margins.incumbent.se_factor, 2.5348, 1e-3) && rec.replaced.margins.incumbent.se_factor > rec.replaced.margin_total_se
  && near(rec.replaced.margins.incumbent.margin, rec.replaced.margins.incumbent.se_factor * rec.replaced.margins.incumbent.se, 1e-6)
  && rec.replaced.margin === Math.max(rec.replaced.margins.incumbent.margin, rec.replaced.margins.default.margin),
  `the margin: (selection + k), widened for the paired days, x the paired difference's SE per reference: ${JSON.stringify(rec.replaced.margins)}`);
ok(rec.replaced.challenger - rec.replaced.incumbent < rec.replaced.challenger_tuning.score_se,
  'that replacement gained less than one SE of the challenger\'s own score: the paired difference is what measured it');
ok(['replaced', 'kept', 'oos15', 'oos25'].every((k) => rec[k].sample === 'in-sample' && 'servedScoreOos' in rec[k] && rec[k].label === 'lotto_Markov'
  && !('day_values' in rec[k].challenger_tuning) && !('day_keys' in (rec[k].incumbent_tuning || {}))),
  'every record says its scores are in-sample, names servedScoreOos and its label, and stores no per-day series');
ok(rec.kept.decision === 'kept' && rec.kept.installed.kind === 'first seen' && rec.kept.installed.date === rec.kept.date && rec.kept.servedScoreOos === null
  && rec.replaced.installed.kind === 'installed' && rec.replaced.servedScoreOos === null && JSON.stringify(rec.replaced.served_params) === '{"knob":10}'
  && JSON.stringify(rec.kept.served_params) === '{"knob":3}',
  'a first record starts the count (first seen); a replacement installs; neither has an out-of-sample score yet');
ok(rec.oos15.decision === 'kept' && rec.oos15.servedScoreOos === null && rec.oos15.incumbent_oos.days === 15 && rec.oos15.incumbent_oos.needed === 20
  && rec.oos25.decision === 'kept' && rec.oos25.incumbent_oos.days === 25 && near(rec.oos25.servedScoreOos, rec.oos25.incumbent_oos.mean - rec.oos25.incumbent_oos.se)
  && rec.oos25.servedScoreOos !== rec.oos25.incumbent && rec.oos25.incumbent_oos.basis === 'dates' && rec.oos25.installed.date === '2026-12-10T06:00:00+00:00',
  `servedScoreOos: null at 15 scored draws after the install, the incumbent's score on those draws at 25: ${JSON.stringify(rec.oos25.incumbent_oos)}`);

// --- gates.describe -----------------------------------------------------------------------------------------------------
const dr = gates.describe('Markov Model', rec.replaced);
ok(dr.selectionAware === true && dr.nTrials === 8 && near(dr.selectionSe, E8, 1e-4) && near(dr.marginTotalSe, E8 + 1, 1e-4) && dr.marginK === 1 && dr.marginSe === 1
  && dr.marginBasis === 'paired' && dr.margins.incumbent.basis === 'paired' && dr.margins.incumbent.days === 40 && near(dr.margins.default.margin, rec.replaced.margins.default.margin)
  && near(dr.margins.incumbent.factor, rec.replaced.margins.incumbent.se_factor),
  `describe: the selection term, k and the margin per reference: ${JSON.stringify([dr.nTrials, dr.selectionSe, dr.marginSe, dr.margins])}`);
// the bar is the highest of (reference + its own margin), not the better reference + one margin
const bars = [rec.replaced.incumbent + rec.replaced.margins.incumbent.margin, rec.replaced.default + rec.replaced.margins.default.margin];
ok(near(dr.bar, Math.max(...bars)) && dr.gainBarSe > 0 && near(dr.gainBarSe, (rec.replaced.challenger - dr.bar) / rec.replaced.challenger_tuning.score_se)
  && gates.describe('Markov Model', rec.kept).gainBarSe < 0, 'the bar: each reference with its own margin; over it when replaced, under it when kept');
// an input-blind reference blocks nothing in the gate: it is no part of the bar (23 Dec 2026)
const blindDefault = gates.describe('Markov Model', { ...rec.replaced, default: 99, margins: { incumbent: rec.replaced.margins.incumbent }, variety: { blind_references: ['default'] } });
const allBlind = gates.describe('Markov Model', { ...rec.replaced, margins: {}, variety: { blind_references: ['incumbent', 'default'] } });
ok(near(blindDefault.bar, bars[0]) && blindDefault.gainBarSe > 0 && blindDefault.default.score === 99 && allBlind.bar === null && allBlind.gainBarSe === null,
  `an input-blind reference sets no bar: ${JSON.stringify([blindDefault.bar, allBlind.bar])}`);
ok(dr.sample === 'in-sample' && dr.servedScoreOos === null && dr.installed.kind === 'installed' && dr.oos.days === 0 && dr.oos.needed === gates.OOS_MIN_DAYS && gates.OOS_MIN_DAYS === 20,
  'describe: in-sample scores, no out-of-sample score right after an install');
const d25 = gates.describe('Markov Model', rec.oos25);
const d15 = gates.describe('Markov Model', rec.oos15);
ok(near(d25.servedScoreOos, rec.oos25.servedScoreOos) && d25.oos.days === 25 && d25.oos.kind === 'first seen' && d25.oos.since === '2026-12-10T06:00:00Z' && d25.oos.basis === 'dates'
  && d25.oos.reason === null && d25.incumbent.score !== d25.servedScoreOos && d15.servedScoreOos === null && d15.oos.days === 15 && /15 of the 20/.test(d15.oos.reason),
  `describe: the out-of-sample score apart from the in-sample incumbent score: ${JSON.stringify(d25.oos)}`);
// a run's best applied by hand against the gate serves other parameters than the ones scored out of sample: no figure
const byHand = gates.describe('Markov Model', { ...rec.oos25, applied: { by: 'admin', at: '2026-12-30T10:00:00Z', what: 'challenger' } });
ok(byHand.servedScoreOos === null && byHand.oos.score === null && /applied by hand/.test(byHand.oos.reason)
  && near(gates.describe('Markov Model', { ...rec.oos25, applied: { by: 'admin', what: 'decision' } }).servedScoreOos, rec.oos25.servedScoreOos),
  'applied by hand against the gate: the out-of-sample score is not the served set\'s');
// a margin nothing could measure (asked for k, no standard error, no series): kept for want of one - marginSe null, k kept
const noSe = gates.describe('Markov Model', { ...rec.kept, margins: { incumbent: { margin: null, basis: null, se: null, days: null, mean_diff: null } }, margin: 0,
  challenger_tuning: { ...rec.kept.challenger_tuning, score_se: null } });
ok(noSe.marginSe === null && noSe.marginK === 1 && noSe.selectionAware === true, 'no measurable margin: marginSe null at its k');
// an older record (before 2026-12-22): everything as it was, the new fields empty - and its scores are in-sample all the same
const old = { date: '2026-10-17T10:30:00+00:00', decision: 'replaced', margin: 0.08, margin_se: 1, revert_margin: 0, run_trials: 15, challenger: 0.9, incumbent: 0.5, default: 0.85,
  challenger_tuning: { score: 0.9, kind: 'hits', days: 90, score_se: 0.08 }, incumbent_tuning: { score: 0.5, days: 90, score_se: 0.08 }, default_tuning: { score: 0.85, days: 87, score_se: 0.08 } };
const dOld = gates.describe('Mystery Model', old);
ok(near(dOld.bar, 0.93) && near(dOld.marginSe, 1) && dOld.marginK === 1 && dOld.selectionAware === false && dOld.nTrials === null && dOld.selectionSe === null && dOld.marginTotalSe === null
  && dOld.margins === null && dOld.marginBasis === null && dOld.servedScoreOos === null && dOld.oos === null && dOld.installed === null && dOld.sample === 'in-sample',
  `an older record: the better reference + its one margin, no selection term, no out-of-sample side: ${JSON.stringify([dOld.bar, dOld.marginSe, dOld.oos])}`);

// --- the pages' data: admin.tuningGame and tuningSummary ----------------------------------------------------------------
const hist = { weekends: [gates.weekendOf(Date.parse(rec.kept.date))], newest: gates.weekendOf(Date.parse(rec.kept.date)), decisions: {}, carriers: {}, commits: 0, error: null };
const records = admin.tuningRecords({ lotto: { 'Markov Model': rec.oos25, 'MarkovBayesian Model': rec.replaced, 'LaplaceMonteCarlo Model': { ...old, date: rec.kept.date, tuner: 'HyperoptStatistics' } } }, hist, []);
const game = admin.tuningGame(records, 'lotto', hist);
const rows = Object.fromEntries(game.rows.map((r) => [r.row, r]));
const kept = rows['Markov Model'];
const repl = rows['MarkovBayesian Model'];
ok(kept.sample === 'in-sample' && near(kept.servedScoreOos, rec.oos25.servedScoreOos, 1e-4) && kept.oos.days === 25 && kept.oos.needed === 20 && kept.oos.kind === 'first seen'
  && kept.installed.kind === 'first seen' && kept.nTrials === 8 && kept.selectionSe === 1.42 && kept.marginTotalSe === 2.42 && kept.marginSe === 1 && kept.marginBasis === 'paired'
  && kept.margins.incumbent.basis === 'paired' && kept.margins.incumbent.days === 45 && kept.margins.incumbent.factor === 2.52,
  `the drawer's row: the out-of-sample score next to the in-sample ones, the selection term and the paired margins: ${JSON.stringify([kept.servedScoreOos, kept.oos, kept.margins])}`);
ok(repl.decision === 'replaced' && repl.servedScoreOos === null && repl.installed.kind === 'installed' && repl.oos.days === 0
  && rows['LaplaceMonteCarlo Model'].oos === null && rows['LaplaceMonteCarlo Model'].nTrials === null && rows['LaplaceMonteCarlo Model'].margins === null
  && rows['LaplaceMonteCarlo Model'].sample === 'in-sample' && rows['LaplaceMonteCarlo Model'].marginSe === 1,
  'a replaced row has no out-of-sample score yet; an older record has no out-of-sample side at all and reads as before');
const statistical = admin.tuningSummary(records, hist).byTuner.find((t) => t.tuner === 'statistical');
ok(statistical.n === 3 && statistical.selectionAware === 2 && statistical.outOfSample === 1 && JSON.stringify(statistical.marginSeCounts) === '{"1":3}' && statistical.marginOneSe === 3,
  `the tuner's card: two of three records with the selection term, one with an out-of-sample score, all at k = 1: ${JSON.stringify([statistical.selectionAware, statistical.outOfSample, statistical.marginSeCounts])}`);
ok(/in-sample/.test(game.meta.sample) && /servedScoreOos/.test(game.meta.sample) && /20/.test(game.meta.sample) && /selectionSe/.test(game.meta.decide)
  && /paired/.test(game.meta.margin) && /Student-t/.test(game.meta.margin) && /nTrials/.test(game.meta.trials), 'the page\'s words name the two kinds of score, the selection term and the paired margin');

console.log(`gates.test.js: ${checks} checks passed`);
