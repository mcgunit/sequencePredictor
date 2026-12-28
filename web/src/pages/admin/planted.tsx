import { createContext, useContext, type ReactNode } from 'react';
import { getAdminPlanted, type LearningCheck, type PlantedByGame, type PlantedControl } from '../../api';
import { day } from '../../format';
import { useLoad } from '../../hooks/useLoad';

// The planted positive controls of the deep-learning rows and, since 28 Dec 2026, the boosting rows (23 Dec 2026; src/PlantedControl.py, hyperopts.js
// plantedRows), fetched once for the Models page and read where a row's learning tag is shown. A control says whether
// the row, at the settings it is served with, can learn a dependency planted in a made-up history: when it cannot,
// 'no better than the frequencies' on the real draws is no evidence about the draws, and the tag reads 'blind at these
// settings' instead. A failed fetch or a row without a control leaves the tag as it was.
type Planted = { known: boolean; data: PlantedByGame };
const PlantedContext = createContext<Planted>({ known: false, data: {} });

export function PlantedProvider({ children }: { children: ReactNode }) {
  const load = useLoad(getAdminPlanted, []);
  return <PlantedContext.Provider value={load.kind === 'ok' ? { known: true, data: load.data } : { known: false, data: {} }}>{children}</PlantedContext.Provider>;
}

export function usePlanted(game?: string, row?: string): PlantedControl | null {
  const { data } = useContext(PlantedContext);
  return game && row ? (data[game]?.[row] ?? null) : null;
}

// Whether a row is said to be unchecked (25 Dec 2026): the controls were read and it has none that is current. Not
// while they load or when the fetch failed, and not for a variant ("<row> · Memorise"), which no control trains.
export function useUnchecked(game?: string, row?: string): boolean {
  const { known } = useContext(PlantedContext);
  const c = usePlanted(game, row);
  return Boolean(known && game && row && !row.includes(' · ') && !c?.current);
}

// the made-up draws a control trains on: Joker+ has its own shape, and since 2026-12-28 so has a set game for the rows that
// are another network there; every other row is checked on Pick3's
const SHAPE_GAME: Record<string, string> = { pick3: 'Pick3', joker6: 'Joker+', lotto6: 'Lotto', keno: 'Keno', jokerplus: 'Joker+', lotto: 'Lotto', euromillions: 'EuroMillions', eurodreams: 'EuroDreams', vikinglotto: 'Vikinglotto' };
const madeUp = (c: PlantedControl) => `made-up ${c.shape && SHAPE_GAME[c.shape] ? `${SHAPE_GAME[c.shape]} ` : ''}draws`;

// Under a row's name in the Models drawer (25 Dec 2026): what the row was shown to see at its served settings, or that
// this was not checked yet, and whether its probabilities move with its input. Facts beside the tag; none of them, nor
// the tag, says anything about the draws being random.
export function SeesLines({ l, game, row }: { l: LearningCheck | null; game: string; row: string }) {
  const c = usePlanted(game, row);
  const unchecked = useUnchecked(game, row);
  const moves = l ? movesText(l) : '';
  const seen = c?.current && c.words ? `Test on ${madeUp(c)}: ${c.words}${c.far ? `; five draws back: ${c.far.seen ? 'seen' : 'not seen'}` : ''}` : '';
  // a boosting row has no learning check: its line stands there once a control of it was recorded
  if (!l && !c) return null;
  return (
    <>
      {seen ? (
        <span className="sub" title={c ? plantedTitle(c, game) : undefined}>
          {seen}
        </span>
      ) : unchecked ? (
        <span className="sub" title={c ? plantedTitle(c, game) : UNCHECKED_TITLE}>
          {c?.outdated === 'network' ? 'What it can see: not known on this game' : 'What it can see: not checked yet at the served settings'}
        </span>
      ) : null}
      {moves ? <span className="sub">{moves}</span> : null}
    </>
  );
}
// A control of before 2026-12-28 on Pick3-shaped draws, for a row that is another network on the set games (hyperopts.js
// plantedView, outdated 'network'): it does not speak for the row there
const NETWORK_TITLE = 'Planted control: the made-up draws have the Pick3 shape, and on this game the row is a different network. How strong a pattern it would see here is not known.';
export const UNCHECKED_TITLE = 'Planted control: not checked yet at the served settings, so nothing says how strong a pattern this row would see.';

// The second reading of a set game (2026-12-28, src/LearningCheck.py inputReading): a row whose loss is no better than the
// frequencies' can still react to the draws it reads. A claim to be confirmed on new draws, like a row that learns
export const REACTS = 'reacts to the last draws, to be confirmed';
export const reacts = (l: LearningCheck | null | undefined): boolean => Boolean(l && l.verdict === 'counts-only' && l.basis !== 'training' && l.inputReading?.reads);
export function reactsTitle(l: LearningCheck): string {
  const r = l.inputReading;
  if (!r) return '';
  const pct = (x: number) => `${(100 * x).toFixed(1)}%`;
  return `Second reading: the numbers it leans towards after a draw came ${r.reads ? 'more often than by chance' : 'not clearly more often than by chance'} (z ${r.z.toFixed(1)} over ${r.draws} draws, from 3 it counts). Its own top numbers held ${pct(r.rowHit)} of the numbers drawn, the most frequent numbers ${pct(r.countsHit)}.${
    r.reads ? ' That says the row reads its input, not that its tickets win.' : ''}`;
}

// Whether the row's probabilities move between its validation windows; '' for a check without the numbers
export function movesText(l: LearningCheck): string {
  if (!l.spread) return '';
  if (l.spread.max === 0) return 'Its probabilities do not move with its input';
  if (l.spread.max < 0.0005) return 'Its probabilities barely move with its input (under 0.1 point)';
  return `Its probabilities move with its input: by up to ${(100 * l.spread.max).toFixed(1)} points`;
}

const cellText = (c: PlantedControl): string =>
  c.cells.map((x) => `${x.plant === 'null' ? 'fair history' : x.plant === 'tilt' ? 'numbers drawn more often' : `${x.plant === 'cross' ? 'cross-position' : 'lag-1'} rho ${x.rho}`}: ${x.learns} of ${x.seeds} seeds saw it`).join('; ');

// A learning tag's title: what the control of this row read, and for which settings
export function plantedTitle(c: PlantedControl, game?: string): string {
  const when = c.at ? ` (${day(c.at.slice(0, 10))}${c.shape ? `, ${c.shape} shape` : ''})` : '';
  if (c.outdated === 'network') return NETWORK_TITLE;
  if (!c.current) {
    if (c.status === 'error' || c.status === 'not run') return `Planted control: not checked at the served settings${c.note ? ` - ${c.note}` : ''}.`;
    const why = c.outdated === 'code' ? 'was made before the row\'s code changed' : 'ran at other settings';
    return `Planted control: not checked at the served settings - the last control${when} ${why} and read '${c.words ?? c.verdict ?? c.status}'.`;
  }
  const own = game && c.shape === 'pick3' && game !== 'pick3' ? ' The draws had the Pick3 shape, not this game\'s own.' : '';
  if (c.blind) {
    return `Planted control${when}: at the served settings this row did not see a strong dependency planted in a made-up history (${cellText(c)}), so its reading of the real draws says nothing about them.${own}`;
  }
  return `Planted control${when}: at the served settings this row ${c.words ?? c.verdict ?? 'sees a planted signal'} (${cellText(c)}).${
    c.far ? ` On its own: it ${c.far.words}.` : ''} A weaker pattern, or one of another kind, can be in the draws without this row showing it.${own}`;
}
