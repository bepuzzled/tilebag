export type ChainId =
  | 'tower'
  | 'luxor'
  | 'american'
  | 'worldwide'
  | 'festival'
  | 'imperial'
  | 'continental';

export type ChainTier = 1 | 2 | 3;

export type TileId = string; // e.g. "1A", "12I"

export type Difficulty = 'casual' | 'balanced' | 'sharp' | 'neural';

export type BoardCellState =
  | { kind: 'empty' }
  | { kind: 'unincorporated' }
  | { kind: 'chain'; chainId: ChainId };

export type TilePlayability =
  | { status: 'normal' }
  | { status: 'found'; availableChains: ChainId[] }
  | { status: 'grow'; chainId: ChainId; absorbingCount: number }
  | { status: 'merge'; adjacentChains: ChainId[]; survivorCandidates: ChainId[]; isTie: boolean }
  | { status: 'dead'; reason: string } // Permanently unplayable (merges 2+ safe chains)
  | { status: 'blocked'; reason: string }; // Temporarily unplayable (would create 8th chain)

export interface ChainDefinition {
  id: ChainId;
  name: string;
  code: string;
  tier: ChainTier;
  color: string;
  colorDark: string;
  colorSoft: string;
  textColor: string;
}

export interface PlayerState {
  id: string;
  name: string;
  isHuman: boolean;
  isHost?: boolean;
  connected?: boolean;
  difficulty?: Difficulty;
  cash: number;
  tiles: TileId[];
  tileCount?: number;
  shares: Record<ChainId, number>;
  seatIndex: number;
}

export interface PayoutLine {
  playerId: string;
  playerName: string;
  rank: 'majority' | 'minority' | 'majority-minority' | 'majority-tie' | 'minority-tie';
  shares: number;
  amount: number;
}

export interface MergerPayoutRecord {
  chainId: ChainId;
  chainSize: number;
  sharePrice: number;
  payouts: PayoutLine[];
}

export interface MergerState {
  placedTile: TileId;
  adjacentChains: ChainId[];
  survivorId: ChainId | null;
  survivorCandidates: ChainId[];
  defunctQueue: ChainId[]; // Chains still awaiting selection/resolution
  defunctTieCandidates: ChainId[]; // Non-empty when active player must pick next defunct chain
  currentDefunctId: ChainId | null;
  currentDefunctSize: number;
  currentDefunctPrice: number;
  decisionOrder: string[]; // Player IDs who hold shares in current defunct chain
  decisionIndex: number; // Index into decisionOrder currently deciding
  lastPayout: MergerPayoutRecord | null;
}

export type GamePhase =
  | 'PLACE_TILE'
  | 'FOUND_CHAIN'
  | 'CHOOSE_SURVIVOR'
  | 'CHOOSE_NEXT_DEFUNCT'
  | 'RESOLVE_MERGER'
  | 'BUY_SHARES'
  | 'GAME_OVER';

export interface LogEntry {
  id: number;
  turn: number;
  actorName: string;
  kind: 'setup' | 'place' | 'found' | 'grow' | 'merge' | 'payout' | 'buy' | 'swap' | 'end' | 'system';
  message: string;
  chainId?: ChainId;
  tileId?: TileId;
}

export interface FinalStanding {
  playerId: string;
  playerName: string;
  isHuman: boolean;
  difficulty?: Difficulty;
  startingCash: number;
  bonusesEarned: number;
  stockLiquidation: number;
  finalCash: number;
  rank: number;
}

export interface EndGameSummary {
  reason: 'chain-41' | 'all-safe' | 'exhausted';
  declaredByName: string;
  chainPayouts: MergerPayoutRecord[];
  standings: FinalStanding[];
  winners: string[];
}

export interface GameConfig {
  roomSlug: string;
  humanName: string;
  aiCount: number; // 2 to 5 (total players 3 to 6)
  difficulty: Difficulty;
  mode?: 'solo' | 'online';
  allAi?: boolean;
  seatDifficulties?: Difficulty[];
}

export interface GameState {
  version: number;
  roomSlug: string;
  seed: number;
  rngState: number;
  turnNumber: number;
  phase: GamePhase;
  players: PlayerState[];
  currentPlayerIndex: number;
  board: Record<TileId, BoardCellState>;
  bag: TileId[];
  bagCount?: number;
  bankShares: Record<ChainId, number>;
  lastPlacedTile: TileId | null;
  pendingFoundTile: TileId | null;
  merger: MergerState | null;
  swappedDeadTilesThisTurn: boolean;
  sharesBoughtThisTurn: Record<ChainId, number>;
  canDeclareEndGame: boolean;
  endGameReason: 'chain-41' | 'all-safe' | null;
  endGameSummary: EndGameSummary | null;
  log: LogEntry[];
  nextLogId: number;
}

export interface MergerDecision {
  sell: number;
  trade: number; // Number of defunct shares traded (must be even; gives trade / 2 survivor shares)
}

export type GameAction =
  | { type: 'PLACE_TILE'; playerId: string; tileId: TileId }
  | { type: 'SWAP_DEAD_TILES'; playerId: string }
  | { type: 'SKIP_PLACEMENT'; playerId: string }
  | { type: 'FOUND_CHAIN'; playerId: string; chainId: ChainId }
  | { type: 'CHOOSE_SURVIVOR'; playerId: string; chainId: ChainId }
  | { type: 'CHOOSE_NEXT_DEFUNCT'; playerId: string; chainId: ChainId }
  | { type: 'RESOLVE_MERGER_SHARES'; playerId: string; decision: MergerDecision }
  | { type: 'FINISH_BUY'; playerId: string; purchases: Partial<Record<ChainId, number>>; declareEndGame?: boolean }
  | { type: 'DECLARE_END_GAME'; playerId: string };
