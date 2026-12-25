import {
  BOARD_COLS,
  BOARD_ROWS,
  CHAIN_IDS,
  CHAINS,
  END_GAME_CHAIN_SIZE,
  PRICE_TIERS,
  SAFE_CHAIN_SIZE,
} from './constants';
import {
  BoardCellState,
  ChainId,
  GameState,
  MergerPayoutRecord,
  PayoutLine,
  PlayerState,
  TileId,
  TilePlayability,
} from './types';

export function parseTile(tileId: TileId): { col: number; row: string; colIndex: number; rowIndex: number } {
  const row = tileId.slice(-1);
  const col = parseInt(tileId.slice(0, -1), 10);
  const colIndex = col - 1;
  const rowIndex = BOARD_ROWS.indexOf(row as (typeof BOARD_ROWS)[number]);
  return { col, row, colIndex, rowIndex };
}

export function compareTilesForOrder(a: TileId, b: TileId): number {
  const pa = parseTile(a);
  const pb = parseTile(b);
  if (pa.colIndex !== pb.colIndex) return pa.colIndex - pb.colIndex;
  return pa.rowIndex - pb.rowIndex;
}

export function sortHand(tiles: TileId[]): TileId[] {
  return [...tiles].sort(compareTilesForOrder);
}

export function getNeighbors(tileId: TileId): TileId[] {
  const { colIndex, rowIndex } = parseTile(tileId);
  const neighbors: TileId[] = [];
  const deltas = [
    [0, -1],
    [0, 1],
    [-1, 0],
    [1, 0],
  ];
  for (const [dc, dr] of deltas) {
    const nc = colIndex + dc;
    const nr = rowIndex + dr;
    if (nc >= 0 && nc < BOARD_COLS.length && nr >= 0 && nr < BOARD_ROWS.length) {
      neighbors.push(`${BOARD_COLS[nc]}${BOARD_ROWS[nr]}`);
    }
  }
  return neighbors;
}

export function getChainSizes(board: Record<TileId, BoardCellState>): Record<ChainId, number> {
  const sizes: Record<ChainId, number> = {
    tower: 0,
    luxor: 0,
    american: 0,
    worldwide: 0,
    festival: 0,
    imperial: 0,
    continental: 0,
  };
  for (const cell of Object.values(board)) {
    if (cell.kind === 'chain') {
      sizes[cell.chainId] += 1;
    }
  }
  return sizes;
}

export function getActiveChains(board: Record<TileId, BoardCellState>): ChainId[] {
  const sizes = getChainSizes(board);
  return CHAIN_IDS.filter((id) => sizes[id] > 0);
}

export function getAvailableChains(board: Record<TileId, BoardCellState>): ChainId[] {
  const sizes = getChainSizes(board);
  return CHAIN_IDS.filter((id) => sizes[id] === 0);
}

export function isChainSafe(size: number): boolean {
  return size >= SAFE_CHAIN_SIZE;
}

export function getSharePrice(chainId: ChainId, size: number): number {
  if (size < 2) return 0;
  const tier = CHAINS[chainId].tier;
  const row = PRICE_TIERS.find((p) => size >= p.min && size <= p.max) ?? PRICE_TIERS[PRICE_TIERS.length - 1];
  return row.prices[tier];
}

export function getBonuses(chainId: ChainId, size: number): { majority: number; minority: number } {
  const price = getSharePrice(chainId, size);
  return {
    majority: price * 10,
    minority: price * 5,
  };
}

export function collectConnectedUnincorporated(
  board: Record<TileId, BoardCellState>,
  startTile: TileId
): TileId[] {
  const visited = new Set<TileId>();
  const stack: TileId[] = [startTile];
  const result: TileId[] = [];
  while (stack.length > 0) {
    const curr = stack.pop()!;
    if (visited.has(curr)) continue;
    visited.add(curr);
    for (const n of getNeighbors(curr)) {
      if (visited.has(n)) continue;
      const cell = board[n];
      if (cell && cell.kind === 'unincorporated') {
        result.push(n);
        stack.push(n);
      }
    }
  }
  return result;
}

export function classifyTile(board: Record<TileId, BoardCellState>, tileId: TileId): TilePlayability {
  const neighbors = getNeighbors(tileId);
  const adjacentChainSet = new Set<ChainId>();
  let hasUnincorporated = false;

  for (const n of neighbors) {
    const cell = board[n];
    if (!cell || cell.kind === 'empty') continue;
    if (cell.kind === 'unincorporated') {
      hasUnincorporated = true;
    } else {
      adjacentChainSet.add(cell.chainId);
    }
  }

  const adjacentChains = Array.from(adjacentChainSet);
  const sizes = getChainSizes(board);

  if (adjacentChains.length >= 2) {
    const safeAdjacent = adjacentChains.filter((id) => isChainSafe(sizes[id]));
    if (safeAdjacent.length >= 2) {
      return {
        status: 'dead',
        reason: `Would merge two safe chains (${safeAdjacent.map((id) => CHAINS[id].name).join(' & ')})`,
      };
    }
    const maxSize = Math.max(...adjacentChains.map((id) => sizes[id]));
    const survivorCandidates = adjacentChains.filter((id) => sizes[id] === maxSize);
    return {
      status: 'merge',
      adjacentChains,
      survivorCandidates,
      isTie: survivorCandidates.length > 1,
    };
  }

  if (adjacentChains.length === 1) {
    const chainId = adjacentChains[0];
    const absorbingCount = collectConnectedUnincorporated(board, tileId).length;
    return { status: 'grow', chainId, absorbingCount };
  }

  if (hasUnincorporated) {
    const availableChains = getAvailableChains(board);
    if (availableChains.length === 0) {
      return {
        status: 'blocked',
        reason: 'All 7 hotel chains are currently on the board',
      };
    }
    return { status: 'found', availableChains };
  }

  return { status: 'normal' };
}

export function hasAnyPlayableTile(state: GameState, player: PlayerState): boolean {
  return player.tiles.some((tileId) => {
    const status = classifyTile(state.board, tileId).status;
    return status !== 'dead' && status !== 'blocked';
  });
}

export function getDeadTiles(board: Record<TileId, BoardCellState>, tiles: TileId[]): TileId[] {
  return tiles.filter((tileId) => classifyTile(board, tileId).status === 'dead');
}

export function roundUpToHundred(amount: number): number {
  return Math.ceil(amount / 100) * 100;
}

export function calculateChainPayouts(
  players: PlayerState[],
  chainId: ChainId,
  chainSize: number
): MergerPayoutRecord {
  const sharePrice = getSharePrice(chainId, chainSize);
  const { majority, minority } = getBonuses(chainId, chainSize);

  const holders = players
    .map((p) => ({ player: p, shares: p.shares[chainId] }))
    .filter((h) => h.shares > 0)
    .sort((a, b) => b.shares - a.shares);

  const payouts: PayoutLine[] = [];

  if (holders.length === 0) {
    return { chainId, chainSize, sharePrice, payouts };
  }

  const maxShares = holders[0].shares;
  const majorityHolders = holders.filter((h) => h.shares === maxShares);

  if (majorityHolders.length > 1) {
    const split = roundUpToHundred((majority + minority) / majorityHolders.length);
    for (const h of majorityHolders) {
      payouts.push({
        playerId: h.player.id,
        playerName: h.player.name,
        rank: 'majority-tie',
        shares: h.shares,
        amount: split,
      });
    }
    return { chainId, chainSize, sharePrice, payouts };
  }

  const soleMajority = majorityHolders[0];
  const remaining = holders.filter((h) => h.shares < maxShares);

  if (remaining.length === 0) {
    payouts.push({
      playerId: soleMajority.player.id,
      playerName: soleMajority.player.name,
      rank: 'majority-minority',
      shares: soleMajority.shares,
      amount: majority + minority,
    });
    return { chainId, chainSize, sharePrice, payouts };
  }

  payouts.push({
    playerId: soleMajority.player.id,
    playerName: soleMajority.player.name,
    rank: 'majority',
    shares: soleMajority.shares,
    amount: majority,
  });

  const secondMax = remaining[0].shares;
  const minorityHolders = remaining.filter((h) => h.shares === secondMax);

  if (minorityHolders.length === 1) {
    payouts.push({
      playerId: minorityHolders[0].player.id,
      playerName: minorityHolders[0].player.name,
      rank: 'minority',
      shares: minorityHolders[0].shares,
      amount: minority,
    });
  } else {
    const split = roundUpToHundred(minority / minorityHolders.length);
    for (const h of minorityHolders) {
      payouts.push({
        playerId: h.player.id,
        playerName: h.player.name,
        rank: 'minority-tie',
        shares: h.shares,
        amount: split,
      });
    }
  }

  return { chainId, chainSize, sharePrice, payouts };
}

export function checkEndGameCondition(
  board: Record<TileId, BoardCellState>
): 'chain-41' | 'all-safe' | null {
  const sizes = getChainSizes(board);
  const active = CHAIN_IDS.filter((id) => sizes[id] > 0);
  if (active.length === 0) return null;
  if (active.some((id) => sizes[id] >= END_GAME_CHAIN_SIZE)) {
    return 'chain-41';
  }
  if (active.every((id) => isChainSafe(sizes[id]))) {
    return 'all-safe';
  }
  return null;
}

export function estimatePlayerNetWorth(state: GameState, player: PlayerState): number {
  const sizes = getChainSizes(state.board);
  let total = player.cash;
  const active = getActiveChains(state.board);
  for (const chainId of active) {
    const shares = player.shares[chainId];
    if (shares > 0) {
      total += shares * getSharePrice(chainId, sizes[chainId]);
    }
    const payout = calculateChainPayouts(state.players, chainId, sizes[chainId]);
    const myLine = payout.payouts.find((p) => p.playerId === player.id);
    if (myLine) total += myLine.amount;
  }
  return total;
}

export function getShareholderRanks(
  players: PlayerState[],
  chainId: ChainId
): Record<string, '1st' | '2nd' | 'T1' | 'T2' | null> {
  const result: Record<string, '1st' | '2nd' | 'T1' | 'T2' | null> = {};
  for (const p of players) result[p.id] = null;

  const holders = players
    .map((p) => ({ id: p.id, shares: p.shares[chainId] }))
    .filter((h) => h.shares > 0)
    .sort((a, b) => b.shares - a.shares);

  if (holders.length === 0) return result;
  const max = holders[0].shares;
  const first = holders.filter((h) => h.shares === max);
  for (const h of first) result[h.id] = first.length > 1 ? 'T1' : '1st';

  if (first.length > 1) return result;
  const rest = holders.filter((h) => h.shares < max);
  if (rest.length === 0) return result;
  const secondMax = rest[0].shares;
  const second = rest.filter((h) => h.shares === secondMax);
  for (const h of second) result[h.id] = second.length > 1 ? 'T2' : '2nd';
  return result;
}
