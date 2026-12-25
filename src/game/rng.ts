export function hashSeed(input: string): number {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < input.length; i++) {
    h ^= input.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

export function nextRandom(state: number): { value: number; nextState: number } {
  let t = (state + 0x6d2b79f5) | 0;
  const nextState = t >>> 0;
  t = Math.imul(t ^ (t >>> 15), t | 1);
  t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
  const value = ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  return { value, nextState };
}

export function shuffleWithState<T>(items: T[], rngState: number): { items: T[]; rngState: number } {
  const arr = [...items];
  let state = rngState >>> 0;
  for (let i = arr.length - 1; i > 0; i--) {
    const r = nextRandom(state);
    state = r.nextState;
    const j = Math.floor(r.value * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return { items: arr, rngState: state };
}

const SLUG_WORDS = [
  'tower',
  'luxor',
  'atlas',
  'mercer',
  'plaza',
  'civic',
  'grand',
  'summit',
  'harbor',
  'arcade',
  'crown',
  'forum',
  'brent',
  'spire',
  'lodge',
  'folio',
];

export function generateRoomSlug(): string {
  const word = SLUG_WORDS[Math.floor(Math.random() * SLUG_WORDS.length)];
  const code = Math.floor(10 + Math.random() * 89);
  const suffix = SLUG_WORDS[Math.floor(Math.random() * SLUG_WORDS.length)];
  return `${word}-${code}-${suffix}`;
}

export function sanitizeRoomSlug(raw: string): string {
  return raw
    .toLowerCase()
    .trim()
    .replace(/[^a-z0-9-]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 32);
}
