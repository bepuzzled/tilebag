import {
  AI_NAMES,
  ALL_TILES,
  CHAIN_IDS,
  CHAINS,
  createEmptyShares,
  createFullBank,
  HAND_SIZE,
  INITIAL_CASH,
  MAX_SHARES_PER_TURN,
} from './constants';
import { hashSeed, shuffleWithState } from './rng';
import {
  calculateChainPayouts,
  checkEndGameCondition,
  classifyTile,
  collectConnectedUnincorporated,
  compareTilesForOrder,
  getActiveChains,
  getChainSizes,
  getDeadTiles,
  getSharePrice,
  hasAnyPlayableTile,
  sortHand,
} from './rules';
import {
  BoardCellState,
  ChainId,
  EndGameSummary,
  FinalStanding,
  GameAction,
  GameConfig,
  GameState,
  LogEntry,
  MergerPayoutRecord,
  MergerState,
  PlayerState,
  TileId,
} from './types';

function createEmptyBoard(): Record<TileId, BoardCellState> {
  const board: Record<TileId, BoardCellState> = {};
  for (const tileId of ALL_TILES) {
    board[tileId] = { kind: 'empty' };
  }
  return board;
}

function appendLog(
  state: GameState,
  entry: Omit<LogEntry, 'id' | 'turn'>
): GameState {
  const logEntry: LogEntry = {
    id: state.nextLogId,
    turn: state.turnNumber,
    ...entry,
  };
  return {
    ...state,
    nextLogId: state.nextLogId + 1,
    log: [logEntry, ...state.log].slice(0, 80),
  };
}

function cloneState(state: GameState): GameState {
  return {
    ...state,
    players: state.players.map((p) => ({
      ...p,
      tiles: [...p.tiles],
      shares: { ...p.shares },
    })),
    board: { ...state.board },
    bag: [...state.bag],
    bankShares: { ...state.bankShares },
    sharesBoughtThisTurn: { ...state.sharesBoughtThisTurn },
    merger: state.merger
      ? {
          ...state.merger,
          adjacentChains: [...state.merger.adjacentChains],
          survivorCandidates: [...state.merger.survivorCandidates],
          defunctQueue: [...state.merger.defunctQueue],
          defunctTieCandidates: [...state.merger.defunctTieCandidates],
          decisionOrder: [...state.merger.decisionOrder],
          lastPayout: state.merger.lastPayout
            ? {
                ...state.merger.lastPayout,
                payouts: state.merger.lastPayout.payouts.map((l) => ({ ...l })),
              }
            : null,
        }
      : null,
    log: state.log,
  };
}

export function createInitialState(config: GameConfig): GameState {
  const seed = hashSeed(config.roomSlug || 'acquire-default');
  const shuffled = shuffleWithState(ALL_TILES, seed);
  const bag = [...shuffled.items];
  const board = createEmptyBoard();

  const totalPlayers = Math.min(6, Math.max(3, config.aiCount + 1));
  const allAi = Boolean(config.allAi);
  const rawPlayers: { name: string; isHuman: boolean; starterTile: TileId; requestedDiff?: typeof config.difficulty }[] = [];

  for (let i = 0; i < totalPlayers; i++) {
    const starterTile = bag.pop()!;
    const isHuman = !allAi && i === 0;
    const requestedDiff = isHuman
      ? undefined
      : config.seatDifficulties && config.seatDifficulties.length > 0
        ? config.seatDifficulties[i % config.seatDifficulties.length]
        : config.difficulty;
    rawPlayers.push({
      name: isHuman
        ? config.humanName.trim() || 'You'
        : AI_NAMES[(allAi ? i : i - 1) % AI_NAMES.length],
      isHuman,
      starterTile,
      requestedDiff,
    });
  }

  // Determine turn order: closest to 1A (lowest column, then row) goes first.
  rawPlayers.sort((a, b) => compareTilesForOrder(a.starterTile, b.starterTile));

  const players: PlayerState[] = rawPlayers.map((rp, idx) => {
    board[rp.starterTile] = { kind: 'unincorporated' };
    const hand: TileId[] = [];
    for (let t = 0; t < HAND_SIZE; t++) {
      const drawn = bag.pop();
      if (drawn) hand.push(drawn);
    }
    return {
      id: rp.isHuman ? 'player-human' : `player-ai-${idx}`,
      name: rp.name,
      isHuman: rp.isHuman,
      difficulty: rp.requestedDiff,
      cash: INITIAL_CASH,
      tiles: sortHand(hand),
      shares: createEmptyShares(),
      seatIndex: idx,
    };
  });

  const endReason = checkEndGameCondition(board);

  let state: GameState = {
    version: 1,
    roomSlug: config.roomSlug,
    seed,
    rngState: shuffled.rngState,
    turnNumber: 1,
    phase: 'PLACE_TILE',
    players,
    currentPlayerIndex: 0,
    board,
    bag,
    bankShares: createFullBank(),
    lastPlacedTile: null,
    pendingFoundTile: null,
    merger: null,
    swappedDeadTilesThisTurn: false,
    sharesBoughtThisTurn: createEmptyShares(),
    canDeclareEndGame: endReason !== null,
    endGameReason: endReason,
    endGameSummary: null,
    log: [],
    nextLogId: 1,
  };

  const starterDesc = players
    .map((p, i) => `${p.name} (${rawPlayers[i].starterTile})`)
    .join(', ');

  state = appendLog(state, {
    actorName: 'Table',
    kind: 'setup',
    message: `Turn order drawn: ${starterDesc}. ${players[0].name} opens.`,
  });

  return state;
}

function getDecisionOrderFromActive(
  players: PlayerState[],
  activeIndex: number,
  chainId: ChainId
): string[] {
  const order: string[] = [];
  for (let offset = 0; offset < players.length; offset++) {
    const idx = (activeIndex + offset) % players.length;
    if (players[idx].shares[chainId] > 0) {
      order.push(players[idx].id);
    }
  }
  return order;
}

function formatPayoutMessage(record: MergerPayoutRecord): string {
  const chainName = CHAINS[record.chainId].name;
  if (record.payouts.length === 0) {
    return `${chainName} had no shareholders.`;
  }
  const parts = record.payouts.map((p) => {
    const label =
      p.rank === 'majority-minority'
        ? '1st+2nd'
        : p.rank === 'majority-tie'
          ? 'T-1st'
          : p.rank === 'minority-tie'
            ? 'T-2nd'
            : p.rank === 'majority'
              ? '1st'
              : '2nd';
    return `${p.playerName} +$${p.amount.toLocaleString()} (${label})`;
  });
  return `${chainName} bonuses: ${parts.join(' · ')}`;
}

function startDefunctResolution(state: GameState, defunctId: ChainId): GameState {
  const sizes = getChainSizes(state.board);
  const size = sizes[defunctId];
  const price = getSharePrice(defunctId, size);
  const payoutRecord = calculateChainPayouts(state.players, defunctId, size);

  for (const line of payoutRecord.payouts) {
    const player = state.players.find((p) => p.id === line.playerId);
    if (player) {
      player.cash += line.amount;
    }
  }

  state = appendLog(state, {
    actorName: 'Bank',
    kind: 'payout',
    chainId: defunctId,
    message: formatPayoutMessage(payoutRecord),
  });

  const decisionOrder = getDecisionOrderFromActive(
    state.players,
    state.currentPlayerIndex,
    defunctId
  );

  const merger = state.merger!;
  merger.currentDefunctId = defunctId;
  merger.currentDefunctSize = size;
  merger.currentDefunctPrice = price;
  merger.defunctTieCandidates = [];
  merger.defunctQueue = merger.defunctQueue.filter((id) => id !== defunctId);
  merger.decisionOrder = decisionOrder;
  merger.decisionIndex = 0;
  merger.lastPayout = payoutRecord;

  if (decisionOrder.length === 0) {
    return finishCurrentDefunctChain(state);
  }

  state.phase = 'RESOLVE_MERGER';
  return state;
}

function advanceDefunctQueue(state: GameState): GameState {
  const merger = state.merger!;
  if (merger.defunctQueue.length === 0) {
    // Convert placed tile and all adjacent unincorporated tiles into survivor chain
    const survivorId = merger.survivorId!;
    const absorbing = collectConnectedUnincorporated(state.board, merger.placedTile);
    state.board[merger.placedTile] = { kind: 'chain', chainId: survivorId };
    for (const tileId of absorbing) {
      state.board[tileId] = { kind: 'chain', chainId: survivorId };
    }

    const endReason = checkEndGameCondition(state.board);
    state.canDeclareEndGame = endReason !== null;
    state.endGameReason = endReason;
    state.merger = null;
    state.phase = 'BUY_SHARES';
    return state;
  }

  const sizes = getChainSizes(state.board);
  const maxDefunctSize = Math.max(...merger.defunctQueue.map((id) => sizes[id]));
  const largestDefunct = merger.defunctQueue.filter((id) => sizes[id] === maxDefunctSize);

  if (largestDefunct.length === 1) {
    return startDefunctResolution(state, largestDefunct[0]);
  }

  merger.defunctTieCandidates = largestDefunct;
  merger.currentDefunctId = null;
  state.phase = 'CHOOSE_NEXT_DEFUNCT';
  return state;
}

function finishCurrentDefunctChain(state: GameState): GameState {
  const merger = state.merger!;
  const defunctId = merger.currentDefunctId!;
  const survivorId = merger.survivorId!;

  for (const tileId of ALL_TILES) {
    const cell = state.board[tileId];
    if (cell.kind === 'chain' && cell.chainId === defunctId) {
      state.board[tileId] = { kind: 'chain', chainId: survivorId };
    }
  }

  state = appendLog(state, {
    actorName: state.players[state.currentPlayerIndex].name,
    kind: 'merge',
    chainId: survivorId,
    tileId: merger.placedTile,
    message: `${CHAINS[defunctId].name} merged into ${CHAINS[survivorId].name}.`,
  });

  merger.currentDefunctId = null;
  merger.decisionOrder = [];
  merger.decisionIndex = 0;

  return advanceDefunctQueue(state);
}

function beginMergerWithSurvivor(state: GameState, survivorId: ChainId): GameState {
  const merger = state.merger!;
  merger.survivorId = survivorId;
  merger.survivorCandidates = [];
  merger.defunctQueue = merger.adjacentChains.filter((id) => id !== survivorId);

  const actor = state.players[state.currentPlayerIndex];
  const defunctNames = merger.defunctQueue.map((id) => CHAINS[id].name).join(' & ');
  state = appendLog(state, {
    actorName: actor.name,
    kind: 'merge',
    chainId: survivorId,
    tileId: merger.placedTile,
    message: `${actor.name} merged ${defunctNames} into ${CHAINS[survivorId].name} at ${merger.placedTile}.`,
  });

  return advanceDefunctQueue(state);
}

function finalizeGameOver(
  state: GameState,
  reason: 'chain-41' | 'all-safe' | 'exhausted',
  declaredByName: string
): GameState {
  const sizes = getChainSizes(state.board);
  const active = getActiveChains(state.board);
  const startingCashById: Record<string, number> = {};
  const bonusesById: Record<string, number> = {};
  const liquidationById: Record<string, number> = {};

  for (const p of state.players) {
    startingCashById[p.id] = p.cash;
    bonusesById[p.id] = 0;
    liquidationById[p.id] = 0;
  }

  const chainPayouts: MergerPayoutRecord[] = [];
  for (const chainId of active) {
    const size = sizes[chainId];
    const payout = calculateChainPayouts(state.players, chainId, size);
    chainPayouts.push(payout);
    for (const line of payout.payouts) {
      bonusesById[line.playerId] += line.amount;
      const p = state.players.find((pl) => pl.id === line.playerId);
      if (p) p.cash += line.amount;
    }
    const price = getSharePrice(chainId, size);
    for (const p of state.players) {
      const owned = p.shares[chainId];
      if (owned > 0) {
        const value = owned * price;
        liquidationById[p.id] += value;
        p.cash += value;
      }
    }
  }

  const sortedStandings: FinalStanding[] = state.players
    .map((p) => ({
      playerId: p.id,
      playerName: p.name,
      isHuman: p.isHuman,
      difficulty: p.difficulty,
      startingCash: startingCashById[p.id],
      bonusesEarned: bonusesById[p.id],
      stockLiquidation: liquidationById[p.id],
      finalCash: p.cash,
      rank: 1,
    }))
    .sort((a, b) => b.finalCash - a.finalCash);

  for (let i = 0; i < sortedStandings.length; i++) {
    if (i > 0 && sortedStandings[i].finalCash === sortedStandings[i - 1].finalCash) {
      sortedStandings[i].rank = sortedStandings[i - 1].rank;
    } else {
      sortedStandings[i].rank = i + 1;
    }
  }

  const topCash = sortedStandings[0]?.finalCash ?? 0;
  const winners = sortedStandings
    .filter((s) => s.finalCash === topCash)
    .map((s) => s.playerId);

  const summary: EndGameSummary = {
    reason,
    declaredByName,
    chainPayouts,
    standings: sortedStandings,
    winners,
  };

  state.phase = 'GAME_OVER';
  state.merger = null;
  state.pendingFoundTile = null;
  state.endGameSummary = summary;

  const winnerNames = sortedStandings
    .filter((s) => winners.includes(s.playerId))
    .map((s) => s.playerName)
    .join(' & ');

  state = appendLog(state, {
    actorName: declaredByName,
    kind: 'end',
    message: `Game ended. ${winnerNames} wins with $${topCash.toLocaleString()}!`,
  });

  return state;
}

function drawReplacementTiles(state: GameState, player: PlayerState): void {
  // Replace permanently unplayable (dead) tiles drawn? Classic Acquire lets player trade dead tiles
  // during their turn; we keep automatic draw up to HAND_SIZE and leave dead tile swaps interactive.
  while (player.tiles.length < HAND_SIZE && state.bag.length > 0) {
    const next = state.bag.pop();
    if (next) {
      player.tiles.push(next);
    }
  }
  player.tiles = sortHand(player.tiles);
}

function advanceTurn(state: GameState): GameState {
  const currentPlayer = state.players[state.currentPlayerIndex];
  drawReplacementTiles(state, currentPlayer);

  state.sharesBoughtThisTurn = createEmptyShares();
  state.swappedDeadTilesThisTurn = false;
  state.pendingFoundTile = null;

  const endReason = checkEndGameCondition(state.board);
  state.canDeclareEndGame = endReason !== null;
  state.endGameReason = endReason;

  state.currentPlayerIndex = (state.currentPlayerIndex + 1) % state.players.length;
  state.turnNumber += 1;
  state.phase = 'PLACE_TILE';

  // If next player has no tiles left at all (bag exhausted) and cannot place, conclude cleanly
  const nextPlayer = state.players[state.currentPlayerIndex];
  if (nextPlayer.tiles.length === 0 && state.bag.length === 0) {
    return finalizeGameOver(state, endReason ?? 'exhausted', 'Table');
  }

  return state;
}

export function getActiveDecisionPlayerId(state: GameState): string | null {
  if (state.phase === 'RESOLVE_MERGER' && state.merger) {
    return state.merger.decisionOrder[state.merger.decisionIndex] ?? null;
  }
  if (state.phase === 'GAME_OVER') return null;
  return state.players[state.currentPlayerIndex]?.id ?? null;
}

export function applyAction(prevState: GameState, action: GameAction): GameState {
  if (prevState.phase === 'GAME_OVER') return prevState;

  const expectedPlayerId = getActiveDecisionPlayerId(prevState);
  if (expectedPlayerId !== action.playerId) {
    return prevState;
  }

  let state = cloneState(prevState);
  const currentPlayer = state.players[state.currentPlayerIndex];

  switch (action.type) {
    case 'DECLARE_END_GAME': {
      if (!state.canDeclareEndGame || !state.endGameReason) return prevState;
      return finalizeGameOver(state, state.endGameReason, currentPlayer.name);
    }

    case 'SWAP_DEAD_TILES': {
      if (state.phase !== 'PLACE_TILE' || state.swappedDeadTilesThisTurn) return prevState;
      const deadTiles = getDeadTiles(state.board, currentPlayer.tiles);
      if (deadTiles.length === 0) return prevState;

      currentPlayer.tiles = currentPlayer.tiles.filter((t) => !deadTiles.includes(t));
      const drawnCount = Math.min(deadTiles.length, state.bag.length);
      for (let i = 0; i < drawnCount; i++) {
        const next = state.bag.pop();
        if (next) currentPlayer.tiles.push(next);
      }
      currentPlayer.tiles = sortHand(currentPlayer.tiles);
      state.swappedDeadTilesThisTurn = true;

      return appendLog(state, {
        actorName: currentPlayer.name,
        kind: 'swap',
        message: `${currentPlayer.name} discarded ${deadTiles.length} dead tile${deadTiles.length > 1 ? 's' : ''} (${deadTiles.join(', ')}).`,
      });
    }

    case 'SKIP_PLACEMENT': {
      if (state.phase !== 'PLACE_TILE') return prevState;
      if (hasAnyPlayableTile(state, currentPlayer)) return prevState;
      state.phase = 'BUY_SHARES';
      return appendLog(state, {
        actorName: currentPlayer.name,
        kind: 'place',
        message: `${currentPlayer.name} had no playable tiles and skipped placement.`,
      });
    }

    case 'PLACE_TILE': {
      if (state.phase !== 'PLACE_TILE') return prevState;
      if (!currentPlayer.tiles.includes(action.tileId)) return prevState;

      const playability = classifyTile(state.board, action.tileId);
      if (playability.status === 'dead' || playability.status === 'blocked') {
        return prevState;
      }

      currentPlayer.tiles = currentPlayer.tiles.filter((t) => t !== action.tileId);
      state.lastPlacedTile = action.tileId;

      if (playability.status === 'normal') {
        state.board[action.tileId] = { kind: 'unincorporated' };
        state.phase = 'BUY_SHARES';
        return appendLog(state, {
          actorName: currentPlayer.name,
          kind: 'place',
          tileId: action.tileId,
          message: `${currentPlayer.name} placed ${action.tileId}.`,
        });
      }

      if (playability.status === 'found') {
        state.board[action.tileId] = { kind: 'unincorporated' };
        state.pendingFoundTile = action.tileId;
        state.phase = 'FOUND_CHAIN';
        return appendLog(state, {
          actorName: currentPlayer.name,
          kind: 'place',
          tileId: action.tileId,
          message: `${currentPlayer.name} placed ${action.tileId} to found a new chain.`,
        });
      }

      if (playability.status === 'grow') {
        const absorbing = collectConnectedUnincorporated(state.board, action.tileId);
        state.board[action.tileId] = { kind: 'chain', chainId: playability.chainId };
        for (const tileId of absorbing) {
          state.board[tileId] = { kind: 'chain', chainId: playability.chainId };
        }
        const endReason = checkEndGameCondition(state.board);
        state.canDeclareEndGame = endReason !== null;
        state.endGameReason = endReason;
        state.phase = 'BUY_SHARES';

        const sizes = getChainSizes(state.board);
        return appendLog(state, {
          actorName: currentPlayer.name,
          kind: 'grow',
          chainId: playability.chainId,
          tileId: action.tileId,
          message: `${currentPlayer.name} expanded ${CHAINS[playability.chainId].name} to ${sizes[playability.chainId]} tiles (${action.tileId}).`,
        });
      }

      // Merger!
      const merger: MergerState = {
        placedTile: action.tileId,
        adjacentChains: playability.adjacentChains,
        survivorId: null,
        survivorCandidates: playability.survivorCandidates,
        defunctQueue: [],
        defunctTieCandidates: [],
        currentDefunctId: null,
        currentDefunctSize: 0,
        currentDefunctPrice: 0,
        decisionOrder: [],
        decisionIndex: 0,
        lastPayout: null,
      };
      state.board[action.tileId] = { kind: 'unincorporated' };
      state.merger = merger;

      if (playability.isTie) {
        state.phase = 'CHOOSE_SURVIVOR';
        return appendLog(state, {
          actorName: currentPlayer.name,
          kind: 'merge',
          tileId: action.tileId,
          message: `${currentPlayer.name} triggered a tied merger at ${action.tileId}. Choosing survivor…`,
        });
      }

      return beginMergerWithSurvivor(state, playability.survivorCandidates[0]);
    }

    case 'FOUND_CHAIN': {
      if (state.phase !== 'FOUND_CHAIN' || !state.pendingFoundTile) return prevState;
      const playability = classifyTile(state.board, state.pendingFoundTile);
      const sizes = getChainSizes(state.board);
      if (sizes[action.chainId] > 0) return prevState;
      if (playability.status === 'blocked') return prevState;

      const anchor = state.pendingFoundTile;
      const connected = collectConnectedUnincorporated(state.board, anchor);
      state.board[anchor] = { kind: 'chain', chainId: action.chainId };
      for (const tileId of connected) {
        state.board[tileId] = { kind: 'chain', chainId: action.chainId };
      }

      let bonusNote = '';
      if (state.bankShares[action.chainId] > 0) {
        state.bankShares[action.chainId] -= 1;
        currentPlayer.shares[action.chainId] += 1;
        bonusNote = ' (+1 founder share)';
      }

      const endReason = checkEndGameCondition(state.board);
      state.canDeclareEndGame = endReason !== null;
      state.endGameReason = endReason;
      state.pendingFoundTile = null;
      state.phase = 'BUY_SHARES';

      return appendLog(state, {
        actorName: currentPlayer.name,
        kind: 'found',
        chainId: action.chainId,
        tileId: anchor,
        message: `${currentPlayer.name} founded ${CHAINS[action.chainId].name}${bonusNote}.`,
      });
    }

    case 'CHOOSE_SURVIVOR': {
      if (state.phase !== 'CHOOSE_SURVIVOR' || !state.merger) return prevState;
      if (!state.merger.survivorCandidates.includes(action.chainId)) return prevState;
      return beginMergerWithSurvivor(state, action.chainId);
    }

    case 'CHOOSE_NEXT_DEFUNCT': {
      if (state.phase !== 'CHOOSE_NEXT_DEFUNCT' || !state.merger) return prevState;
      if (!state.merger.defunctTieCandidates.includes(action.chainId)) return prevState;
      return startDefunctResolution(state, action.chainId);
    }

    case 'RESOLVE_MERGER_SHARES': {
      if (state.phase !== 'RESOLVE_MERGER' || !state.merger) return prevState;
      const merger = state.merger;
      const defunctId = merger.currentDefunctId;
      const survivorId = merger.survivorId;
      if (!defunctId || !survivorId) return prevState;

      const decider = state.players.find((p) => p.id === action.playerId);
      if (!decider) return prevState;

      const owned = decider.shares[defunctId];
      const requestedSell = Math.max(0, Math.floor(action.decision.sell));
      const requestedTradeRaw = Math.max(0, Math.floor(action.decision.trade));
      const maxTradesByBank = state.bankShares[survivorId] * 2;
      const trade = Math.min(
        requestedTradeRaw - (requestedTradeRaw % 2),
        maxTradesByBank,
        owned - (owned % 2)
      );
      const sell = Math.min(requestedSell, owned - trade);
      const receivedSurvivor = trade / 2;
      const held = owned - sell - trade;

      decider.shares[defunctId] = held;
      state.bankShares[defunctId] += sell + trade;
      decider.cash += sell * merger.currentDefunctPrice;
      if (receivedSurvivor > 0) {
        state.bankShares[survivorId] -= receivedSurvivor;
        decider.shares[survivorId] += receivedSurvivor;
      }

      const actions: string[] = [];
      if (trade > 0) actions.push(`traded ${trade}→${receivedSurvivor} ${CHAINS[survivorId].name}`);
      if (sell > 0) actions.push(`sold ${sell} (+$${(sell * merger.currentDefunctPrice).toLocaleString()})`);
      if (held > 0) actions.push(`held ${held}`);

      state = appendLog(state, {
        actorName: decider.name,
        kind: 'merge',
        chainId: defunctId,
        message: `${decider.name} ${actions.join(', ')} of ${CHAINS[defunctId].name}.`,
      });

      merger.decisionIndex += 1;
      if (merger.decisionIndex >= merger.decisionOrder.length) {
        return finishCurrentDefunctChain(state);
      }

      return state;
    }

    case 'FINISH_BUY': {
      if (state.phase !== 'BUY_SHARES') return prevState;
      const sizes = getChainSizes(state.board);
      let totalBought = 0;
      let totalCost = 0;
      const parts: string[] = [];

      for (const chainId of CHAIN_IDS) {
        const qty = Math.max(0, Math.floor(action.purchases[chainId] ?? 0));
        if (qty === 0) continue;
        if (sizes[chainId] === 0) return prevState; // Cannot buy inactive chain
        if (qty > state.bankShares[chainId]) return prevState; // Not enough in bank
        totalBought += qty;
        totalCost += qty * getSharePrice(chainId, sizes[chainId]);
      }

      if (totalBought > MAX_SHARES_PER_TURN) return prevState;
      if (totalCost > currentPlayer.cash) return prevState;

      for (const chainId of CHAIN_IDS) {
        const qty = Math.max(0, Math.floor(action.purchases[chainId] ?? 0));
        if (qty === 0) continue;
        state.bankShares[chainId] -= qty;
        currentPlayer.shares[chainId] += qty;
        state.sharesBoughtThisTurn[chainId] += qty;
        parts.push(`${qty} ${CHAINS[chainId].name}`);
      }
      currentPlayer.cash -= totalCost;

      if (parts.length > 0) {
        state = appendLog(state, {
          actorName: currentPlayer.name,
          kind: 'buy',
          message: `${currentPlayer.name} bought ${parts.join(', ')} ($${totalCost.toLocaleString()}).`,
        });
      }

      if (action.declareEndGame && state.canDeclareEndGame && state.endGameReason) {
        return finalizeGameOver(state, state.endGameReason, currentPlayer.name);
      }

      return advanceTurn(state);
    }

    default:
      return prevState;
  }
}
