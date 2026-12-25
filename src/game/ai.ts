import { CHAIN_IDS, CHAINS, MAX_SHARES_PER_TURN } from './constants';
import { getActiveDecisionPlayerId } from './engine';
import {
  classifyTile,
  estimatePlayerNetWorth,
  getActiveChains,
  getChainSizes,
  getDeadTiles,
  getSharePrice,
  getShareholderRanks,
  hasAnyPlayableTile,
} from './rules';
import { chooseNeuralAction, NeuralModelWeights } from './neuralPolicy';
import { chooseNeuralActionWithSearch, NeuralSearchOptions } from './neuralSearch';
import { ChainId, Difficulty, GameAction, GameState, PlayerState, TileId } from './types';

export const DIFFICULTY_LABELS: Record<Difficulty, string> = {
  casual: 'Landlord',
  balanced: 'Developer',
  sharp: 'Mogul',
  neural: 'Tycoon',
};

export const DIFFICULTY_TOOLTIPS: Record<Difficulty, string> = {
  casual: 'Relaxed rule-based bot that makes occasional suboptimal plays',
  balanced: 'Strong rule-based bot focused on equity, cash reserves, and mergers',
  sharp: 'Self-taught v1 neural AI · Fast raw policy without lookahead search',
  neural: 'Self-taught neural AI · Trained on millions of games',
};

export function getDifficultyTooltip(
  difficulty: Difficulty,
  modelGames?: number,
  locale: 'en' | 'fr' = 'en'
): string {
  if (locale === 'fr') {
    if (difficulty === 'casual') return 'Bot à règles souples qui commet parfois des coups imparfaits';
    if (difficulty === 'balanced') return 'Bot à règles avancé axé sur les parts, les réserves et les fusions';
    if (difficulty === 'sharp') return 'IA neuronale v1 autodidacte · Politique rapide sans recherche';
    if (typeof modelGames === 'number' && Number.isFinite(modelGames) && modelGames >= 1_000_000) {
      const millions = (modelGames / 1_000_000).toFixed(1).replace(/\.0$/, '').replace('.', ',');
      return `IA neuronale autodidacte · Entraînée sur ${millions} M de parties`;
    }
    if (typeof modelGames === 'number' && Number.isFinite(modelGames) && modelGames >= 1_000) {
      return `IA neuronale autodidacte · Entraînée sur ${Math.round(modelGames / 1_000)} k parties`;
    }
    return 'IA neuronale autodidacte · Entraînée sur des millions de parties';
  }
  if (difficulty !== 'neural') return DIFFICULTY_TOOLTIPS[difficulty];
  if (typeof modelGames === 'number' && Number.isFinite(modelGames) && modelGames >= 1_000_000) {
    const millions = (modelGames / 1_000_000).toFixed(1).replace(/\.0$/, '');
    return `Self-taught neural AI · Trained on ${millions}M games`;
  }
  if (typeof modelGames === 'number' && Number.isFinite(modelGames) && modelGames >= 1_000) {
    return `Self-taught neural AI · Trained on ${Math.round(modelGames / 1_000)}K games`;
  }
  return DIFFICULTY_TOOLTIPS.neural;
}

function getHeuristicDifficulty(diff?: Difficulty): 'casual' | 'balanced' | 'sharp' {
  if (diff === 'casual') return 'casual';
  // Developer (balanced) and any neural fallback use the strongest rule-based heuristic
  return 'sharp';
}

function scoreTileForAI(
  state: GameState,
  player: PlayerState,
  tileId: TileId,
  difficulty: Difficulty
): number {
  const playability = classifyTile(state.board, tileId);
  if (playability.status === 'dead' || playability.status === 'blocked') {
    return -9999;
  }

  const sizes = getChainSizes(state.board);
  let score = 0;

  if (playability.status === 'normal') {
    score = 10;
  } else if (playability.status === 'found') {
    score = difficulty === 'casual' ? 35 : 58;
  } else if (playability.status === 'grow') {
    const owned = player.shares[playability.chainId];
    const size = sizes[playability.chainId];
    const ranks = getShareholderRanks(state.players, playability.chainId);
    const myRank = ranks[player.id];

    score = 15 + owned * (difficulty === 'sharp' ? 9 : 6);
    if (myRank === '1st' || myRank === 'T1') score += 20;
    else if (myRank === '2nd' || myRank === 'T2') score += 10;
    else if (owned === 0 && size >= 5) score -= difficulty === 'sharp' ? 12 : 4;

    if (playability.absorbingCount > 0) score += 6 * playability.absorbingCount;
  } else if (playability.status === 'merge') {
    let mergerValue = 0;
    for (const cId of playability.adjacentChains) {
      const ranks = getShareholderRanks(state.players, cId);
      const myRank = ranks[player.id];
      const price = getSharePrice(cId, sizes[cId]);
      if (myRank === '1st') mergerValue += price * 0.14;
      else if (myRank === 'T1') mergerValue += price * 0.08;
      else if (myRank === '2nd') mergerValue += price * 0.06;
      else if (player.shares[cId] === 0 && difficulty === 'sharp') mergerValue -= 25;
    }
    score = 22 + mergerValue;
  }

  if (difficulty === 'casual') {
    score += ((tileId.charCodeAt(0) + state.turnNumber * 17) % 25) - 10;
  }

  return score;
}

function chooseChainToFound(state: GameState, player: PlayerState, available: ChainId[]): ChainId {
  const difficulty = getHeuristicDifficulty(player.difficulty);
  if (difficulty === 'casual') {
    return available[state.turnNumber % available.length];
  }
  // Prefer affordable mid/high-tier chains: if player has plenty of cash, favor Tier 3; else Tier 2/1.
  const sorted = [...available].sort((a, b) => {
    const tierA = CHAINS[a].tier;
    const tierB = CHAINS[b].tier;
    if (player.cash >= 4500) {
      return tierB - tierA;
    }
    if (player.cash >= 2200) {
      const prefA = tierA === 2 ? 3 : tierA === 1 ? 2 : 1;
      const prefB = tierB === 2 ? 3 : tierB === 1 ? 2 : 1;
      return prefB - prefA;
    }
    return tierA - tierB;
  });
  return sorted[0];
}

function chooseMergerChain(
  state: GameState,
  player: PlayerState,
  candidates: ChainId[],
  wantStrongest: boolean
): ChainId {
  const scored = candidates.map((chainId) => {
    const shares = player.shares[chainId];
    const tier = CHAINS[chainId].tier;
    const value = shares * 10 + tier * 2;
    return { chainId, value };
  });
  scored.sort((a, b) => (wantStrongest ? b.value - a.value : a.value - b.value));
  return scored[0].chainId;
}

function choosePurchases(
  state: GameState,
  player: PlayerState
): Partial<Record<ChainId, number>> {
  const difficulty = getHeuristicDifficulty(player.difficulty);
  const sizes = getChainSizes(state.board);
  const active = getActiveChains(state.board).filter((id) => state.bankShares[id] > 0);
  if (active.length === 0) return {};

  const purchases: Partial<Record<ChainId, number>> = {};
  let budget = player.cash;
  let remainingBuys = MAX_SHARES_PER_TURN;

  // Keep a small reserve in sharp/balanced play unless late game
  const reserve = difficulty === 'sharp' && state.bag.length > 35 ? 400 : 0;

  while (remainingBuys > 0) {
    let bestChain: ChainId | null = null;
    let bestScore = -Infinity;

    for (const chainId of active) {
      const alreadyBought = purchases[chainId] ?? 0;
      if (alreadyBought >= state.bankShares[chainId]) continue;
      const size = sizes[chainId];
      const price = getSharePrice(chainId, size);
      if (price <= 0 || price > budget) continue;
      if (budget - price < reserve && (purchases[chainId] ?? 0) > 0) continue;

      const myShares = player.shares[chainId] + alreadyBought;
      const maxOther = Math.max(
        0,
        ...state.players.filter((p) => p.id !== player.id).map((p) => p.shares[chainId])
      );
      const bankLeft = state.bankShares[chainId] - alreadyBought;

      let score = 0;
      if (difficulty === 'casual') {
        score = 50 - price / 40 + ((chainId.charCodeAt(0) * 13 + state.turnNumber + remainingBuys) % 30);
      } else {
        // Value securing majority or minority control
        if (myShares === maxOther && bankLeft > 0) score += 65; // Break tie for 1st
        else if (myShares + 1 === maxOther) score += 45; // Approach tie
        else if (myShares > maxOther && myShares - maxOther <= 2) score += 40; // Defend 1st
        else if (myShares === 0) score += 30; // Diversify into active chains
        else if (myShares > maxOther + 3 && bankLeft < 10) score -= 20; // Already locked

        // Prefer affordable early-stage chains (high ROI)
        if (size <= 5) score += 32;
        else if (size <= 10) score += 22;
        else score += 10;

        // Slight preference for lower price per potential bonus dollar
        score += (1200 - price) / 45;

        if (difficulty === 'sharp' && size >= 11 && myShares >= maxOther) {
          score += 12;
        }
      }

      if (score > bestScore) {
        bestScore = score;
        bestChain = chainId;
      }
    }

    if (!bestChain || bestScore < (difficulty === 'casual' ? 0 : 10)) break;
    const price = getSharePrice(bestChain, sizes[bestChain]);
    purchases[bestChain] = (purchases[bestChain] ?? 0) + 1;
    budget -= price;
    remainingBuys -= 1;
  }

  return purchases;
}

function shouldDeclareEndGame(state: GameState, player: PlayerState): boolean {
  if (!state.canDeclareEndGame) return false;
  const difficulty = getHeuristicDifficulty(player.difficulty);
  if (difficulty === 'casual') return state.turnNumber > 18;
  const myWorth = estimatePlayerNetWorth(state, player);
  const maxOther = Math.max(
    0,
    ...state.players.filter((p) => p.id !== player.id).map((p) => estimatePlayerNetWorth(state, p))
  );
  if (myWorth >= maxOther) return true;
  if (state.bag.length < 16) return true;
  return state.endGameReason === 'chain-41' && myWorth >= maxOther * 0.96;
}

function chooseHeuristicActionInternal(
  state: GameState,
  player: PlayerState
): GameAction | null {
  switch (state.phase) {
    case 'PLACE_TILE': {
      const deadTiles = getDeadTiles(state.board, player.tiles);
      if (deadTiles.length > 0 && !state.swappedDeadTilesThisTurn && state.bag.length > 0) {
        return { type: 'SWAP_DEAD_TILES', playerId: player.id };
      }
      if (!hasAnyPlayableTile(state, player)) {
        return { type: 'SKIP_PLACEMENT', playerId: player.id };
      }
      const difficulty = getHeuristicDifficulty(player.difficulty);
      const sorted = [...player.tiles].sort(
        (a, b) => scoreTileForAI(state, player, b, difficulty) - scoreTileForAI(state, player, a, difficulty)
      );
      return { type: 'PLACE_TILE', playerId: player.id, tileId: sorted[0] };
    }

    case 'FOUND_CHAIN': {
      if (!state.pendingFoundTile) return null;
      const playability = classifyTile(state.board, state.pendingFoundTile);
      if (playability.status !== 'found') return null;
      const chosen = chooseChainToFound(state, player, playability.availableChains);
      return { type: 'FOUND_CHAIN', playerId: player.id, chainId: chosen };
    }

    case 'CHOOSE_SURVIVOR': {
      if (!state.merger) return null;
      const chosen = chooseMergerChain(state, player, state.merger.survivorCandidates, true);
      return { type: 'CHOOSE_SURVIVOR', playerId: player.id, chainId: chosen };
    }

    case 'CHOOSE_NEXT_DEFUNCT': {
      if (!state.merger) return null;
      const chosen = chooseMergerChain(state, player, state.merger.defunctTieCandidates, false);
      return { type: 'CHOOSE_NEXT_DEFUNCT', playerId: player.id, chainId: chosen };
    }

    case 'RESOLVE_MERGER': {
      const merger = state.merger;
      if (!merger || !merger.currentDefunctId || !merger.survivorId) return null;
      const owned = player.shares[merger.currentDefunctId];
      const survivorBank = state.bankShares[merger.survivorId];
      const sizes = getChainSizes(state.board);
      const survivorPrice = getSharePrice(merger.survivorId, sizes[merger.survivorId]);
      const defunctPrice = merger.currentDefunctPrice;

      // Trade 2:1 when survivor share is worth more than ~1.5x defunct share (or if safe & high tier)
      let trade = 0;
      let sell = 0;
      const maxTrade = Math.min(owned - (owned % 2), survivorBank * 2);

      if (survivorPrice * 0.55 >= defunctPrice && maxTrade >= 2) {
        trade = maxTrade;
      } else if (getHeuristicDifficulty(player.difficulty) === 'sharp' && survivorBank > 6 && survivorPrice >= 700 && maxTrade >= 2) {
        trade = Math.min(maxTrade, 4);
      }

      const remaining = owned - trade;
      if (remaining > 0) {
        // Sell if defunct price is decent or cash is tight; hold a bit if defunct is tiny and early game
        if (defunctPrice >= 500 || player.cash < 1500 || state.bag.length < 30) {
          sell = remaining;
        } else {
          sell = Math.ceil(remaining / 2);
        }
      }

      return {
        type: 'RESOLVE_MERGER_SHARES',
        playerId: player.id,
        decision: { sell, trade },
      };
    }

    case 'BUY_SHARES': {
      const purchases = choosePurchases(state, player);
      const declareEnd = shouldDeclareEndGame(state, player);
      return {
        type: 'FINISH_BUY',
        playerId: player.id,
        purchases,
        declareEndGame: declareEnd,
      };
    }

    default:
      return null;
  }
}

export function chooseSharpRolloutAction(state: GameState): GameAction | null {
  const activeId = getActiveDecisionPlayerId(state);
  if (!activeId) return null;
  const player = state.players.find((p) => p.id === activeId);
  if (!player) return null;
  return chooseHeuristicActionInternal(state, { ...player, difficulty: 'sharp' });
}

export function chooseAIAction(
  state: GameState,
  options?: {
    neuralModel?: NeuralModelWeights | null;
    mogulModel?: NeuralModelWeights | null;
    search?: boolean | NeuralSearchOptions;
  }
): GameAction | null {
  const activeId = getActiveDecisionPlayerId(state);
  if (!activeId) return null;
  const player = state.players.find((p) => p.id === activeId);
  if (!player || player.isHuman) return null;

  if (player.difficulty === 'neural' && options?.neuralModel) {
    if (options.search) {
      const searchOpts: NeuralSearchOptions =
        typeof options.search === 'object' ? { ...options.search } : {};
      if (!searchOpts.opponentPolicy) {
        searchOpts.opponentPolicy = chooseSharpRolloutAction;
      }
      const searched = chooseNeuralActionWithSearch(state, options.neuralModel, searchOpts);
      if (searched.action) return searched.action;
    }
    const neuralAction = chooseNeuralAction(state, options.neuralModel);
    if (neuralAction) return neuralAction;
  }

  if (player.difficulty === 'sharp' && options?.mogulModel) {
    const mogulAction = chooseNeuralAction(state, options.mogulModel);
    if (mogulAction) return mogulAction;
  }

  return chooseHeuristicActionInternal(state, player);
}

export function getSuggestedHumanActionLabel(state: GameState): string {
  const activeId = getActiveDecisionPlayerId(state);
  const player = state.players.find((p) => p.id === activeId);
  if (!player) return '';
  if (!player.isHuman) return `${player.name} is thinking…`;

  switch (state.phase) {
    case 'PLACE_TILE':
      return hasAnyPlayableTile(state, player)
        ? 'Select a tile to place'
        : 'No playable tiles — skip to buying';
    case 'FOUND_CHAIN':
      return 'Choose a hotel chain to found';
    case 'CHOOSE_SURVIVOR':
      return 'Choose which tied chain survives';
    case 'CHOOSE_NEXT_DEFUNCT':
      return 'Choose which defunct chain resolves first';
    case 'RESOLVE_MERGER':
      return 'Trade, sell, or hold merged shares';
    case 'BUY_SHARES':
      return 'Buy up to 3 shares & end turn';
    case 'GAME_OVER':
      return 'Match complete';
  }
}
