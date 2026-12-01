import type { ParamKind, ParamValue } from '../../api';

// The typed value from the field, or why it is not one.
export function parseValue(t: ParamKind, raw: string): { value: ParamValue } | { error: string } {
  const s = raw.trim();
  if (t === 'bool') return s === 'true' || s === 'false' ? { value: s === 'true' } : { error: 'choose true or false' };
  if (t === 'string') return s ? { value: s } : { error: 'type a value' };
  if (!s) return { error: 'type a number' };
  const n = Number(s.replace(',', '.'));
  if (!Number.isFinite(n)) return { error: 'not a number' };
  if (t === 'int' && !Number.isInteger(n)) return { error: 'a whole number' };
  if (n < 0) return { error: 'not below 0' };
  return { value: n };
}
