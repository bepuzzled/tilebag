import { Difficulty } from '../game/types';

export interface SavedPreferences {
  humanName: string;
  aiCount: number;
  difficulty: Difficulty;
  muted: boolean;
  aiSpeed: 'slow' | 'normal' | 'fast';
  lang?: 'en' | 'fr';
}

export interface MatchRecord {
  roomSlug: string;
  date: string;
  finalCash: number;
  rank: number;
  won: boolean;
  players: number;
  difficulty: Difficulty;
}

const PREFS_KEY = 'acquire_prefs_v1';
const HISTORY_KEY = 'acquire_history_v1';

const DEFAULT_PREFS: SavedPreferences = {
  humanName: 'You',
  aiCount: 3,
  difficulty: 'balanced',
  muted: false,
  aiSpeed: 'normal',
  lang: 'en',
};

export function loadPreferences(): SavedPreferences {
  try {
    const raw = localStorage.getItem(PREFS_KEY);
    if (!raw) return DEFAULT_PREFS;
    const parsed = JSON.parse(raw) as Partial<SavedPreferences>;
    return {
      humanName: typeof parsed.humanName === 'string' && parsed.humanName.trim() ? parsed.humanName.slice(0, 24) : 'You',
      aiCount: typeof parsed.aiCount === 'number' ? Math.min(5, Math.max(2, parsed.aiCount)) : 3,
      difficulty:
        parsed.difficulty === 'casual' ||
        parsed.difficulty === 'balanced' ||
        parsed.difficulty === 'sharp' ||
        parsed.difficulty === 'neural'
          ? parsed.difficulty
          : 'balanced',
      muted: Boolean(parsed.muted),
      aiSpeed:
        parsed.aiSpeed === 'slow' || parsed.aiSpeed === 'fast' ? parsed.aiSpeed : 'normal',
      lang: parsed.lang === 'fr' ? 'fr' : 'en',
    };
  } catch {
    return DEFAULT_PREFS;
  }
}

export function savePreferences(prefs: SavedPreferences): void {
  try {
    localStorage.setItem(PREFS_KEY, JSON.stringify(prefs));
  } catch {
    // Ignore storage quota errors
  }
}

export function loadMatchHistory(): MatchRecord[] {
  try {
    const raw = localStorage.getItem(HISTORY_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed.slice(0, 20) : [];
  } catch {
    return [];
  }
}

export function recordMatchResult(record: MatchRecord): MatchRecord[] {
  const existing = loadMatchHistory();
  const next = [record, ...existing].slice(0, 20);
  try {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(next));
  } catch {
    // Ignore storage errors
  }
  return next;
}
