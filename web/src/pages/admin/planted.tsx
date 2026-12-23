import { createContext, useContext, type ReactNode } from 'react';
import { getAdminPlanted, type PlantedByGame, type PlantedControl } from '../../api';
import { day } from '../../format';
import { useLoad } from '../../hooks/useLoad';

// The planted positive controls of the deep-learning rows (23 Dec 2026; src/PlantedControl.py, hyperopts.js
// plantedRows), fetched once for the Models page and read where a row's learning tag is shown. A control says whether
// the row, at the settings it is served with, can learn a dependency planted in a made-up history: when it cannot,
// 'no better than the frequencies' on the real draws is no evidence about the draws, and the tag reads 'blind at these
// settings' instead. A failed fetch or a row without a control leaves the tag as it was.
const PlantedContext = createContext<PlantedByGame>({});

export function PlantedProvider({ children }: { children: ReactNode }) {
  const load = useLoad(getAdminPlanted, []);
  return <PlantedContext.Provider value={load.kind === 'ok' ? load.data : {}}>{children}</PlantedContext.Provider>;
}

export function usePlanted(game?: string, row?: string): PlantedControl | null {
  const all = useContext(PlantedContext);
  return game && row ? (all[game]?.[row] ?? null) : null;
}

const cellText = (c: PlantedControl): string =>
  c.cells.map((x) => `${x.plant === 'null' ? 'fair history' : `${x.plant === 'cross' ? 'cross-position' : 'lag-1'} rho ${x.rho}`}: ${x.learns} of ${x.seeds} seeds learned`).join('; ');

// One sentence for a learning tag's title: what the control of this row read, and for which settings
export function plantedTitle(c: PlantedControl): string {
  const when = c.at ? ` (${day(c.at.slice(0, 10))}${c.shape ? `, ${c.shape} shape` : ''})` : '';
  if (!c.current) {
    return `Planted control: not checked at the served settings - the last control${when} ran at other settings and read '${c.verdict ?? c.status}'.`;
  }
  if (c.blind) {
    return `Planted control${when}: at the served settings this row did not learn a strong dependency planted in a made-up history (${cellText(c)}), so its reading of the real draws says nothing about them.`;
  }
  return `Planted control${when}: at the served settings this row ${c.verdict ?? 'sees a planted signal'} (${cellText(c)}).`;
}
