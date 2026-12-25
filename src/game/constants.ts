import { ChainDefinition, ChainId, ChainTier, TileId } from './types';

export const BOARD_COLS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12] as const;
export const BOARD_ROWS = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I'] as const;

export const INITIAL_CASH = 6000;
export const HAND_SIZE = 6;
export const TOTAL_SHARES_PER_CHAIN = 25;
export const MAX_SHARES_PER_TURN = 3;
export const SAFE_CHAIN_SIZE = 11;
export const END_GAME_CHAIN_SIZE = 41;

export const CHAIN_IDS: ChainId[] = [
  'tower',
  'luxor',
  'american',
  'worldwide',
  'festival',
  'imperial',
  'continental',
];

export const CHAINS: Record<ChainId, ChainDefinition> = {
  tower: {
    id: 'tower',
    name: 'Tower',
    code: 'T',
    tier: 1,
    color: '#c98a12',
    colorDark: '#99670a',
    colorSoft: '#f8ebd0',
    textColor: '#ffffff',
  },
  luxor: {
    id: 'luxor',
    name: 'Luxor',
    code: 'L',
    tier: 1,
    color: '#bd3d37',
    colorDark: '#912924',
    colorSoft: '#f8dbd9',
    textColor: '#ffffff',
  },
  american: {
    id: 'american',
    name: 'American',
    code: 'A',
    tier: 2,
    color: '#255da3',
    colorDark: '#1b457a',
    colorSoft: '#dae6f5',
    textColor: '#ffffff',
  },
  worldwide: {
    id: 'worldwide',
    name: 'Worldwide',
    code: 'W',
    tier: 2,
    color: '#86522d',
    colorDark: '#633b1e',
    colorSoft: '#efe1d5',
    textColor: '#ffffff',
  },
  festival: {
    id: 'festival',
    name: 'Festival',
    code: 'F',
    tier: 2,
    color: '#1e764e',
    colorDark: '#155638',
    colorSoft: '#d5ece0',
    textColor: '#ffffff',
  },
  imperial: {
    id: 'imperial',
    name: 'Imperial',
    code: 'I',
    tier: 3,
    color: '#7a2f6c',
    colorDark: '#59204f',
    colorSoft: '#efdbed',
    textColor: '#ffffff',
  },
  continental: {
    id: 'continental',
    name: 'Continental',
    code: 'C',
    tier: 3,
    color: '#156d78',
    colorDark: '#0e4e56',
    colorSoft: '#d4ecef',
    textColor: '#ffffff',
  },
};

export const PRICE_TIERS: { label: string; min: number; max: number; prices: Record<ChainTier, number> }[] = [
  { label: '2', min: 2, max: 2, prices: { 1: 200, 2: 300, 3: 400 } },
  { label: '3', min: 3, max: 3, prices: { 1: 300, 2: 400, 3: 500 } },
  { label: '4', min: 4, max: 4, prices: { 1: 400, 2: 500, 3: 600 } },
  { label: '5', min: 5, max: 5, prices: { 1: 500, 2: 600, 3: 700 } },
  { label: '6–10', min: 6, max: 10, prices: { 1: 600, 2: 700, 3: 800 } },
  { label: '11–20', min: 11, max: 20, prices: { 1: 700, 2: 800, 3: 900 } },
  { label: '21–30', min: 21, max: 30, prices: { 1: 800, 2: 900, 3: 1000 } },
  { label: '31–40', min: 31, max: 40, prices: { 1: 900, 2: 1000, 3: 1100 } },
  { label: '41+', min: 41, max: 999, prices: { 1: 1000, 2: 1100, 3: 1200 } },
];

export const ALL_TILES: TileId[] = [];
for (const row of BOARD_ROWS) {
  for (const col of BOARD_COLS) {
    ALL_TILES.push(`${col}${row}`);
  }
}

export const AI_NAMES = [
  'Clara Vance',
  'Arthur Sterling',
  'Nadia Chen',
  'Marcus Hale',
  'Evelyn Brooks',
];

export function createEmptyShares(): Record<ChainId, number> {
  return {
    tower: 0,
    luxor: 0,
    american: 0,
    worldwide: 0,
    festival: 0,
    imperial: 0,
    continental: 0,
  };
}

export function createFullBank(): Record<ChainId, number> {
  return {
    tower: TOTAL_SHARES_PER_CHAIN,
    luxor: TOTAL_SHARES_PER_CHAIN,
    american: TOTAL_SHARES_PER_CHAIN,
    worldwide: TOTAL_SHARES_PER_CHAIN,
    festival: TOTAL_SHARES_PER_CHAIN,
    imperial: TOTAL_SHARES_PER_CHAIN,
    continental: TOTAL_SHARES_PER_CHAIN,
  };
}
