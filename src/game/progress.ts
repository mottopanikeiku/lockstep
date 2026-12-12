import { INTRO_LEVELS, LEVELS } from '../levels';
import type { Par } from '../levels/types';

const KEY = 'lockstep:v1';

export interface LevelProgress {
  code?: string;
  /** Best score on each metric, kept separately like a Zachtronics histogram. */
  best?: Par;
}

export interface Progress {
  levels: Record<string, LevelProgress>;
  current?: string;
  theme?: 'light' | 'dark';
}

/** Salvage valid drafts independently of damaged scores or preferences. */
function parseProgress(raw: string | null): Progress {
  const p: Progress = { levels: {} };
  if (!raw) return p;
  let data: Partial<Progress> | null;
  try {
    data = JSON.parse(raw);
  } catch {
    return p;
  }
  if (!data || typeof data !== 'object' || Array.isArray(data)) return p;
  const { theme, current, levels } = data;
  if (theme === 'dark' || theme === 'light') p.theme = theme;
  if (LEVELS.some((l) => l.id === current)) p.current = current;
  if (!levels || typeof levels !== 'object' || Array.isArray(levels)) return p;
  for (const { id } of LEVELS) {
    const entry = levels[id];
    if (!entry || typeof entry !== 'object' || Array.isArray(entry)) continue;
    const { code, best } = entry;
    const valid: LevelProgress = {};
    if (typeof code === 'string') valid.code = code;
    if (best && [best.cycles, best.sectors, best.lines].every((n) => Number.isSafeInteger(n) && n >= 0)) valid.best = best;
    if (valid.code !== undefined || valid.best) p.levels[id] = valid;
  }
  return p;
}

export function loadProgress(storage?: Pick<Storage, 'getItem'>): Progress {
  try {
    return parseProgress((storage ?? localStorage).getItem(KEY));
  } catch {
    return { levels: {} };
  }
}

/** Only an explicit code change (including reset to undefined) replaces a draft. */
export function applyProgress(p: Progress, change: Partial<Progress>): void {
  if (change.current !== undefined) p.current = change.current;
  if (change.theme !== undefined) p.theme = change.theme;
  if (!change.levels) return;
  for (const [id, entry] of Object.entries(change.levels)) {
    if ('code' in entry) (p.levels[id] ??= {}).code = entry.code;
    if (entry.best) recordSolve(p, id, entry.best);
  }
}

/** Apply just this action to the latest save, not the snapshot this tab opened. */
export function saveProgress(change: Partial<Progress>, storage?: Pick<Storage, 'getItem' | 'setItem'>): Progress | undefined {
  try {
    const store = storage ?? localStorage;
    const p = parseProgress(store.getItem(KEY));
    applyProgress(p, change);
    store.setItem(KEY, JSON.stringify(p));
    return p;
  } catch {
    // A blocked read must not turn into a write of an empty save.
    return undefined;
  }
}

export const isSolved = (p: Progress, id: string) => Boolean(p.levels[id]?.best);

/** The first few levels open one at a time; after that everything is open. */
export function isUnlocked(p: Progress, index: number): boolean {
  for (let i = 0; i < Math.min(index, INTRO_LEVELS); i++) if (!isSolved(p, LEVELS[i].id)) return false;
  return true;
}

/** Record a solve; returns which metrics improved on the previous best. */
export function recordSolve(p: Progress, id: string, score: Par): Record<keyof Par, boolean> {
  const entry = (p.levels[id] ??= {});
  const prev = entry.best;
  const better = {
    cycles: !prev || score.cycles < prev.cycles,
    sectors: !prev || score.sectors < prev.sectors,
    lines: !prev || score.lines < prev.lines,
  };
  entry.best = {
    cycles: better.cycles ? score.cycles : prev!.cycles,
    sectors: better.sectors ? score.sectors : prev!.sectors,
    lines: better.lines ? score.lines : prev!.lines,
  };
  return better;
}
