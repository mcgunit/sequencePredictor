"""
A tuner's search ranges as data (1 Dec 2026; docs/tuning.md, "Search ranges").

The tuners write their ranges inline (trial.suggest_float('markovAlpha', 0.1, 1.0)). Two things are built on
those calls without moving them:

- RangedTrial: a trial that answers a suggest call with another minimum and maximum for the keys a run names
  (--ranges). Everything else - the kind, the step, the log scale, the choices of a categorical - is the tuner's
  own. A trial that already holds its values (the gate's FixedTrial for the served parameters and the defaults)
  is scored as it is, whatever the range: that is what the gate's references are for.
- probe(): the knobs a tuner's objective asks for, read by running it against a trial that records the calls and
  stops at the backtest. hyperoptSpaces.json is that list for every row and game (python3 -m src.SearchRanges
  --write); the Hyperopts page builds its form from it, and test/hyperopts.test.js checks the file against the
  tuners.

On the command line a range is three values: --ranges markovAlpha,0.2,0.8,markovOrder,1,2 (letters, digits and
, . _ - only: worker/remote-hyperopt.sh passes nothing else). A knob that is a list (lstm_units from 16, 32, 64, 128,
256) can be held to some of its values (6 Dec 2026): --choices lstm_units,2,16,32,optimizer_type,1,adam - the key,
how many values, the values. A value is named as the tuner writes it (a number, true, false, none, a word); the
trials then pick among the tuner's own choices that are named, in the tuner's order. --study-tag <tag> runs the study as
<game>_<strategy>-<tag>: the Hyperopts page gives changed ranges a study of their own (one per set of ranges), so
trials found in one box do not steer the search in another.
"""
import json
import math
import os
import re
import sys

TAG = re.compile(r"^[A-Za-z0-9]{1,24}$")
KEY = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,63}$")


class Choices(tuple):
    """The values a list knob is held to, as written on the command line."""

    def has(self, choice):
        return any(_same(token, choice) for token in self)


def _same(token, choice):
    """Whether the command line's `token` names the tuner's `choice`."""
    token = str(token).lower()
    if choice is None:
        return token == "none"
    if isinstance(choice, bool):
        return token == ("true" if choice else "false")
    if isinstance(choice, (int, float)):
        try:
            return float(token) == float(choice)
        except ValueError:
            return False
    return token == str(choice).lower()


def parse_choices(text):
    """'key,2,16,32,key,1,adam' -> {key: Choices(('16', '32'))}; ValueError says what is wrong."""
    parts = [p.strip() for p in str(text or "").split(",") if p.strip()]
    out, i = {}, 0
    while i < len(parts):
        key = parts[i]
        if not KEY.match(key):
            raise ValueError(f"{key} is not a parameter name")
        if i + 1 >= len(parts) or not parts[i + 1].isdigit() or int(parts[i + 1]) < 1:
            raise ValueError(f"--choices is key,how many,values for every key ({key})")
        count = int(parts[i + 1])
        values = parts[i + 2:i + 2 + count]
        if len(values) != count:
            raise ValueError(f"{key}: {count} values announced, {len(values)} given")
        out[key] = Choices(values)
        i += 2 + count
    return out


def parse(text, choices=None):
    """'key,low,high,key,low,high' -> {key: (low, high)}, with the list knobs of --choices as {key: Choices};
    ValueError says what is wrong."""
    held = parse_choices(choices)
    parts = [p.strip() for p in str(text or "").split(",") if p.strip()]
    if len(parts) % 3:
        raise ValueError("--ranges is key,minimum,maximum for every key")
    ranges = {}
    for i in range(0, len(parts), 3):
        key, low, high = parts[i], float(parts[i + 1]), float(parts[i + 2])
        if not KEY.match(key):
            raise ValueError(f"{key} is not a parameter name")
        if not (math.isfinite(low) and math.isfinite(high)) or low > high:
            raise ValueError(f"{key}: the minimum {low:g} is above the maximum {high:g}")
        if key in held:
            raise ValueError(f"{key} is named as a range and as a list")
        ranges[key] = (low, high)
    ranges.update(held)
    return ranges


def study_name(base, tag):
    """<base>, or <base>-<tag> for a run with a study of its own."""
    if not tag:
        return base
    if not TAG.match(str(tag)):
        raise ValueError("--study-tag is 1-24 letters and digits")
    return f"{base}-{tag}"


def describe(ranges):
    return ", ".join(f"{key} from {' / '.join(value)}" if isinstance(value, Choices) else f"{key} {value[0]:g} to {value[1]:g}"
                     for key, value in sorted(ranges.items()))


class RangedTrial:
    """`trial`, with the minimum and maximum of the keys in `ranges` replaced; everything else is the trial's own."""

    def __init__(self, trial, ranges):
        self._trial = trial
        self._ranges = ranges

    def __getattr__(self, name):
        return getattr(self._trial, name)

    def _range(self, name):
        value = self._ranges.get(name)
        return None if value is None or isinstance(value, Choices) else value

    def suggest_categorical(self, name, choices):
        held = self._ranges.get(name)
        if isinstance(held, Choices) and not _holds_values(self._trial):
            kept = [c for c in choices if held.has(c)]
            if not kept:
                raise ValueError(f"{name}: none of {', '.join(held)} is a value the tuner picks from ({', '.join(map(str, choices))})")
            choices = kept
        return self._trial.suggest_categorical(name, choices)

    def suggest_float(self, name, low, high, **kwargs):
        if self._range(name):
            low, high = self._ranges[name]
            if kwargs.get("log") and low <= 0:
                raise ValueError(f"{name} is searched on a log scale: its minimum must be above 0")
        return self._trial.suggest_float(name, low, high, **kwargs)

    def suggest_int(self, name, low, high, **kwargs):
        if self._range(name):
            low, high = (int(round(v)) for v in self._ranges[name])
        return self._trial.suggest_int(name, low, high, **kwargs)


def _holds_values(trial):
    """A gate reference (a FixedTrial: the served parameters, the defaults) is scored as it is, whatever the list."""
    import optuna
    return isinstance(trial, optuna.trial.FixedTrial)


def with_ranges(objective, ranges):
    """`objective(trial, ...)` with the run's ranges laid over its suggest calls (the objective itself without any)."""
    if not ranges:
        return objective

    def ranged(trial, *args, **kwargs):
        return objective(RangedTrial(trial, ranges), *args, **kwargs)
    return ranged


class _Stop(Exception):
    """Raised in place of the backtest: every knob has been asked for."""


class ProbeTrial:
    """Records the suggest calls of an objective and answers each with its minimum (or first choice)."""
    number = 0

    def __init__(self):
        self.knobs = []
        self.params = {}
        self.user_attrs = {}

    def _add(self, name, value, **knob):
        if name not in self.params:
            # `v not in (None, False)` dropped a bound of 0 as well (0 == False): markovBayesianMinOccurences, fixed
            # at 0, was listed without a minimum and a maximum (2026-12-23)
            self.knobs.append({"key": name, **{k: v for k, v in knob.items() if v is not None and v is not False}})
            self.params[name] = value
        return self.params[name]

    def suggest_float(self, name, low, high, step=None, log=False):
        return self._add(name, low, kind="float", low=low, high=high, step=step, log=bool(log))

    def suggest_int(self, name, low, high, step=1, log=False):
        return self._add(name, low, kind="int", low=low, high=high, step=step if step != 1 else None, log=bool(log))

    def suggest_categorical(self, name, choices):
        return self._add(name, choices[0], kind="choice", choices=list(choices))

    def set_user_attr(self, key, value):
        self.user_attrs[key] = value

    def report(self, value, step):
        pass

    def should_prune(self):
        return False


def stop(*args, **kwargs):
    raise _Stop()


def probe(call):
    """The knobs `call(trial)` asks for before it reaches the backtest (patched to `stop` by the caller) or returns."""
    trial = ProbeTrial()
    try:
        call(trial)
    except _Stop:
        pass
    return trial.knobs


# --- hyperoptSpaces.json ------------------------------------------------------------------------------------------

SPACES_FILE = "hyperoptSpaces.json"
TUNERS = {"statistics": "HyperoptStatistics", "boost": "HyperoptBoost", "deeplearning": "HyperoptDeepLearning",
          "quantum": "HyperoptQuantum", "rlticket": "HyperoptRLTicket"}


def spaces():
    """{tuner: {row: {game: [knob]}}} for every tuner that offers its ranges (its module's search_spaces())."""
    import importlib
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")   # the deep-learning tuner imports TensorFlow: no GPU for a listing
    return {tuner: importlib.import_module(module).search_spaces() for tuner, module in TUNERS.items()}


def dumps(value):
    """One line per row and game, so a changed range reads as one changed line."""
    lines = []
    for tuner in sorted(value):
        rows = []
        for row in sorted(value[tuner]):
            games = [f'   {json.dumps(game)}: {json.dumps(value[tuner][row][game], sort_keys=True)}' for game in sorted(value[tuner][row])]
            rows.append(f'  {json.dumps(row)}: {{\n' + ",\n".join(games) + "\n  }")
        lines.append(f' {json.dumps(tuner)}: {{\n' + ",\n".join(rows) + "\n }")
    return "{\n" + ",\n".join(lines) + "\n}\n"


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, root)
    text = dumps(spaces())
    if "--write" in sys.argv:
        with open(os.path.join(root, SPACES_FILE), "w") as f:
            f.write(text)
        print(f"{SPACES_FILE} written")
    else:
        sys.stdout.write(text)
