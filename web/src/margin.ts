// When a hit rate is marked above its level (decision 2026-12-22, second audit, finding js-numbers-6): only beyond a
// one-sided binomial margin - MARGIN_Z standard errors of the level over the n observations, the 5% level - and with
// at least MARGIN_MIN observations. A bare rate > level marks about half of all rows that have no skill at all, and
// more when the level itself is too low. The same rule as markets.js aboveLine (the market rows' rates against their
// own line); test/markets.test.js holds the two to the same answers. No imports: the Node tests load this file as it is.
export const MARGIN_Z = 1.6449;
export const MARGIN_MIN = 10;

export function aboveLevel(rate: number | null | undefined, level: number | null | undefined, n: number | null | undefined, min = MARGIN_MIN, z = MARGIN_Z): boolean {
  if (typeof rate !== 'number' || typeof level !== 'number' || typeof n !== 'number') return false;
  if (!Number.isFinite(rate) || !Number.isFinite(level) || !(n >= min) || level < 0 || level > 1) return false;
  return rate > level + z * Math.sqrt((level * (1 - level)) / n);
}
