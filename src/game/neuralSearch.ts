import { ALL_TILES, CHAIN_IDS, MAX_SHARES_PER_TURN } from './constants';
import { applyAction, getActiveDecisionPlayerId } from './engine';
import {
  chooseNeuralAction,
  encodeObservationForModel,
  evaluateNeuralValue,
  forwardPolicyLogits,
  getActionMaskForNeural,
  hasNeuralValueHead,
  NEURAL_ACTION_DIM,
  NeuralModelWeights,
} from './neuralPolicy';
import { getSharePrice } from './rules';
import { ChainId, GameAction, GameState, TileId } from './types';

const ACT_PLACE_OFFSET = 0;
const ACT_SWAP_DEAD = 108;
const ACT_SKIP_PLACE = 109;
const ACT_CHAIN_OFFSET = 110;
const ACT_BUY_OFFSET = 117;
const ACT_FINISH_BUY = 124;
const ACT_FINISH_BUY_END = 125;

export interface NeuralSearchOptions {
  /** Soft wall-clock budget in milliseconds. Round-robin keeps samples balanced across candidates. */
  timeBudgetMs?: number;
  /** Maximum number of information-set determinizations per candidate. */
  determinizations?: number;
  /** Maximum candidate actions evaluated per turn. */
  maxCandidates?: number;
  /** Number of opponent turns simulated past the actor's turn before reading the value head. */
  rolloutTurns?: number;
  /** Small policy prior weight for stabilizing close rollout ties. */
  priorWeight?: number;
  /** Optional RNG seed for deterministic unit tests and reproducible benchmarks. */
  seed?: number;
  /** Optional fast opponent action policy used during lookahead rollouts (injected to avoid cycles). */
  opponentPolicy?: (state: GameState) => GameAction | null;
}

export interface SearchCandidate {
  action: GameAction;
  priorLogProb: number;
  key: string;
}

export interface NeuralSearchResult {
  action: GameAction | null;
  directAction: GameAction | null;
  usedSearch: boolean;
  candidatesEvaluated: number;
  determinizations: number;
  elapsedMs: number;
  bestScore: number;
}

export type RngFn = () => number;

export function createMulberry32(seed: number): RngFn {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffleInPlace<T>(arr: T[], rng: RngFn): void {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = arr[i];
    arr[i] = arr[j];
    arr[j] = tmp;
  }
}

/**
 * Computes the exact terminal reward scale used to train Tycoon's value head
 * in rl/acquire_cuda.cu: centered_win * 1.4 + rank_norm * 0.35.
 * Adds a tiny net-cash tie-breaker strictly inside [-0.01, +0.01].
 */
export function computeTerminalRewardForPlayer(state: GameState, playerId: string): number {
  const summary = state.endGameSummary;
  if (state.phase !== 'GAME_OVER' || !summary) return 0;
  const numPlayers = state.players.length;
  if (numPlayers <= 1) return 0;

  const standing = summary.standings.find((s) => s.playerId === playerId);
  if (!standing) return 0;

  const winnersCount = Math.max(1, summary.winners.length);
  const won = summary.winners.includes(standing.playerId);
  const winTerm = won ? 1 / winnersCount : 0;
  const centeredWin = winTerm - 1 / numPlayers;
  const rankNorm = 1 - 2 * ((standing.rank - 1) / (numPlayers - 1));

  let maxOtherCash = -Infinity;
  for (const s of summary.standings) {
    if (s.playerId !== playerId && s.finalCash > maxOtherCash) {
      maxOtherCash = s.finalCash;
    }
  }
  const marginTieBreak =
    Number.isFinite(maxOtherCash) ? 0.01 * Math.tanh((standing.finalCash - maxOtherCash) / 10000) : 0;

  return centeredWin * 1.4 + rankNorm * 0.35 + marginTieBreak;
}

/**
 * Strictly fair information-set determinization:
 * Preserves viewer's own tiles and all public board/cash/share/bank state,
 * while shuffling ONLY the union of unseen opponent tiles and the draw bag.
 */
export function determinizeState(state: GameState, viewerIdx: number, rng: RngFn): GameState {
  const pool: TileId[] = [...state.bag];
  for (let i = 0; i < state.players.length; i++) {
    if (i === viewerIdx) continue;
    pool.push(...state.players[i].tiles);
  }
  shuffleInPlace(pool, rng);

  let cursor = 0;
  const players = state.players.map((pl, idx) => {
    if (idx === viewerIdx) return pl;
    const count = pl.tiles.length;
    const tiles = pool.slice(cursor, cursor + count);
    cursor += count;
    return { ...pl, tiles };
  });
  const bag = pool.slice(cursor);

  return {
    ...state,
    players,
    bag,
  };
}

function maskedLogSoftmax(logits: Float32Array, mask: Uint8Array): Float32Array {
  const logProbs = new Float32Array(NEURAL_ACTION_DIM);
  let maxLogit = -Infinity;
  for (let a = 0; a < NEURAL_ACTION_DIM; a++) {
    if (mask[a] && logits[a] > maxLogit) maxLogit = logits[a];
  }
  if (!Number.isFinite(maxLogit)) {
    logProbs.fill(-10);
    return logProbs;
  }
  let sumExp = 0;
  for (let a = 0; a < NEURAL_ACTION_DIM; a++) {
    if (mask[a]) {
      sumExp += Math.exp(logits[a] - maxLogit);
    }
  }
  const logZ = maxLogit + Math.log(Math.max(1e-12, sumExp));
  for (let a = 0; a < NEURAL_ACTION_DIM; a++) {
    logProbs[a] = mask[a] ? logits[a] - logZ : -Infinity;
  }
  return logProbs;
}

function actionKey(action: GameAction): string {
  switch (action.type) {
    case 'PLACE_TILE':
      return `PLACE:${action.tileId}`;
    case 'SWAP_DEAD_TILES':
      return 'SWAP_DEAD';
    case 'SKIP_PLACEMENT':
      return 'SKIP_PLACE';
    case 'FOUND_CHAIN':
    case 'CHOOSE_SURVIVOR':
    case 'CHOOSE_NEXT_DEFUNCT':
      return `${action.type}:${action.chainId}`;
    case 'RESOLVE_MERGER_SHARES':
      return `MERGE:${action.decision.sell}:${action.decision.trade}`;
    case 'FINISH_BUY': {
      const parts = CHAIN_IDS.filter((c) => (action.purchases[c] ?? 0) > 0).map(
        (c) => `${c}=${action.purchases[c]}`
      );
      return `BUY:${parts.join(',')}:end=${action.declareEndGame ? 1 : 0}`;
    }
    default:
      return 'UNKNOWN';
  }
}

function pushCandidate(
  list: SearchCandidate[],
  seen: Set<string>,
  action: GameAction,
  priorLogProb: number
): void {
  const key = actionKey(action);
  if (seen.has(key)) return;
  seen.add(key);
  list.push({ action, priorLogProb, key });
}

interface BuyBeamNode {
  tempBought: number[];
  tempBoughtTotal: number;
  tempBoughtCost: number;
  logProb: number;
}

function generateBuyCandidates(
  state: GameState,
  model: NeuralModelWeights,
  actorIdx: number,
  directAction: GameAction | null,
  maxCandidates: number
): SearchCandidate[] {
  const actor = state.players[actorIdx];
  const candidates: SearchCandidate[] = [];
  const seen = new Set<string>();

  if (directAction && directAction.type === 'FINISH_BUY') {
    pushCandidate(candidates, seen, directAction, 0);
  }

  // Beam search over the policy's sequential BUY_SHARES micro-decisions
  const beamWidth = 4;
  let beam: BuyBeamNode[] = [
    {
      tempBought: [0, 0, 0, 0, 0, 0, 0],
      tempBoughtTotal: 0,
      tempBoughtCost: 0,
      logProb: 0,
    },
  ];
  const finished: SearchCandidate[] = [];
  const sizesRec: Record<ChainId, number> = {
    tower: 0,
    luxor: 0,
    american: 0,
    worldwide: 0,
    festival: 0,
    imperial: 0,
    continental: 0,
  };
  for (const tileId of ALL_TILES) {
    const cell = state.board[tileId];
    if (cell.kind === 'chain') sizesRec[cell.chainId] += 1;
  }

  for (let depth = 0; depth < 4 && beam.length > 0; depth++) {
    const nextMap = new Map<string, BuyBeamNode>();
    for (const node of beam) {
      const pending = {
        tempBought: node.tempBought,
        tempBoughtTotal: node.tempBoughtTotal,
        tempBoughtCost: node.tempBoughtCost,
        mergerPendingSell: 0,
        mergerPendingTrade: 0,
        mergerPendingRemaining: 0,
      };
      const obs = encodeObservationForModel(model, state, actorIdx, pending);
      const mask = getActionMaskForNeural(state, actorIdx, pending);
      const logProbs = maskedLogSoftmax(forwardPolicyLogits(model, obs), mask);

      if (mask[ACT_FINISH_BUY]) {
        const purchases: Partial<Record<ChainId, number>> = {};
        for (let c = 0; c < 7; c++) {
          if (node.tempBought[c] > 0) purchases[CHAIN_IDS[c]] = node.tempBought[c];
        }
        finished.push({
          action: {
            type: 'FINISH_BUY',
            playerId: actor.id,
            purchases,
            declareEndGame: false,
          },
          priorLogProb: node.logProb + logProbs[ACT_FINISH_BUY],
          key: '',
        });
      }
      if (mask[ACT_FINISH_BUY_END]) {
        const purchases: Partial<Record<ChainId, number>> = {};
        for (let c = 0; c < 7; c++) {
          if (node.tempBought[c] > 0) purchases[CHAIN_IDS[c]] = node.tempBought[c];
        }
        finished.push({
          action: {
            type: 'FINISH_BUY',
            playerId: actor.id,
            purchases,
            declareEndGame: true,
          },
          priorLogProb: node.logProb + logProbs[ACT_FINISH_BUY_END],
          key: '',
        });
      }

      if (node.tempBoughtTotal >= MAX_SHARES_PER_TURN) continue;

      for (let c = 0; c < 7; c++) {
        const act = ACT_BUY_OFFSET + c;
        if (!mask[act]) continue;
        const cid = CHAIN_IDS[c];
        const nextBought = node.tempBought.slice();
        nextBought[c] += 1;
        const sig = nextBought.join(',');
        const lp = node.logProb + logProbs[act];
        const prev = nextMap.get(sig);
        if (!prev || lp > prev.logProb) {
          nextMap.set(sig, {
            tempBought: nextBought,
            tempBoughtTotal: node.tempBoughtTotal + 1,
            tempBoughtCost: node.tempBoughtCost + getSharePrice(cid, sizesRec[cid]),
            logProb: lp,
          });
        }
      }
    }

    beam = Array.from(nextMap.values())
      .sort((a, b) => b.logProb - a.logProb)
      .slice(0, beamWidth);
  }

  finished.sort((a, b) => b.priorLogProb - a.priorLogProb);
  // Keep top policy prior baseline relative to best finished bundle
  const topFinishedLp = finished.length > 0 ? finished[0].priorLogProb : 0;

  // Ensure both declareEndGame: true and false variants of the direct choice are considered
  if (state.canDeclareEndGame && state.endGameReason && directAction?.type === 'FINISH_BUY') {
    const flipped: GameAction = {
      ...directAction,
      declareEndGame: !directAction.declareEndGame,
    };
    const match = finished.find((f) => actionKey(f.action) === actionKey(flipped));
    pushCandidate(
      candidates,
      seen,
      flipped,
      match ? match.priorLogProb - topFinishedLp : -2.5
    );
  }

  for (const item of finished) {
    if (candidates.length >= maxCandidates) break;
    pushCandidate(candidates, seen, item.action, item.priorLogProb - topFinishedLp);
  }

  return candidates;
}

export function generateCandidateActions(
  state: GameState,
  model: NeuralModelWeights,
  actorIdx: number,
  options: {
    maxCandidates: number;
    directAction: GameAction | null;
    opponentPolicy?: (state: GameState) => GameAction | null;
  }
): SearchCandidate[] {
  const actor = state.players[actorIdx];
  const { maxCandidates, directAction, opponentPolicy } = options;
  const candidates: SearchCandidate[] = [];
  const seen = new Set<string>();

  if (state.phase === 'BUY_SHARES') {
    return generateBuyCandidates(state, model, actorIdx, directAction, maxCandidates);
  }

  if (state.phase === 'RESOLVE_MERGER' && state.merger?.currentDefunctId && state.merger?.survivorId) {
    const defunctId = state.merger.currentDefunctId;
    const survivorId = state.merger.survivorId;
    const rem = actor.shares[defunctId];
    const maxPairs = Math.min(Math.floor(rem / 2), state.bankShares[survivorId]);

    if (directAction?.type === 'RESOLVE_MERGER_SHARES') {
      pushCandidate(candidates, seen, directAction, 0);
    }

    const presets: Array<[number, number, number]> = [
      [0, 0, -0.4], // Hold all
      [rem, 0, -0.4], // Sell all
    ];
    if (maxPairs > 0) {
      presets.push([0, maxPairs * 2, -0.4]); // Trade max
      presets.push([rem - maxPairs * 2, maxPairs * 2, -0.45]); // Trade max, sell rest
      presets.push([0, 2, -0.5]); // Trade 1 pair
      if (rem >= 3) {
        presets.push([rem - 2, 2, -0.55]); // Trade 1 pair, sell rest
      }
    }
    if (rem >= 2) {
      const half = Math.ceil(rem / 2);
      presets.push([half, 0, -0.5]); // Sell half
    }

    for (const [sell, trade, lp] of presets) {
      if (candidates.length >= maxCandidates) break;
      if (sell < 0 || trade < 0 || trade % 2 !== 0 || sell + trade > rem) continue;
      if (trade / 2 > state.bankShares[survivorId]) continue;
      pushCandidate(
        candidates,
        seen,
        { type: 'RESOLVE_MERGER_SHARES', playerId: actor.id, decision: { sell, trade } },
        lp
      );
    }
    return candidates;
  }

  const obs = encodeObservationForModel(model, state, actorIdx);
  const mask = getActionMaskForNeural(state, actorIdx);
  const logProbs = maskedLogSoftmax(forwardPolicyLogits(model, obs), mask);

  const ranked: Array<{ act: number; lp: number }> = [];
  for (let a = 0; a < NEURAL_ACTION_DIM; a++) {
    if (mask[a]) ranked.push({ act: a, lp: logProbs[a] });
  }
  ranked.sort((a, b) => b.lp - a.lp);
  const topLp = ranked.length > 0 ? ranked[0].lp : 0;

  for (const item of ranked) {
    if (candidates.length >= maxCandidates) break;
    const { act, lp } = item;
    let action: GameAction | null = null;
    if (state.phase === 'PLACE_TILE') {
      if (act === ACT_SWAP_DEAD) action = { type: 'SWAP_DEAD_TILES', playerId: actor.id };
      else if (act === ACT_SKIP_PLACE) action = { type: 'SKIP_PLACEMENT', playerId: actor.id };
      else if (act >= ACT_PLACE_OFFSET && act < ACT_PLACE_OFFSET + ALL_TILES.length) {
        action = { type: 'PLACE_TILE', playerId: actor.id, tileId: ALL_TILES[act - ACT_PLACE_OFFSET] };
      }
    } else if (act >= ACT_CHAIN_OFFSET && act < ACT_CHAIN_OFFSET + 7) {
      const chainId = CHAIN_IDS[act - ACT_CHAIN_OFFSET];
      if (state.phase === 'FOUND_CHAIN') action = { type: 'FOUND_CHAIN', playerId: actor.id, chainId };
      else if (state.phase === 'CHOOSE_SURVIVOR') action = { type: 'CHOOSE_SURVIVOR', playerId: actor.id, chainId };
      else if (state.phase === 'CHOOSE_NEXT_DEFUNCT') action = { type: 'CHOOSE_NEXT_DEFUNCT', playerId: actor.id, chainId };
    }
    if (action) {
      pushCandidate(candidates, seen, action, lp - topLp);
    }
  }

  // Always include Sharp's top heuristic suggestion if distinct and room permits
  if (opponentPolicy && candidates.length < maxCandidates) {
    const sharpPick = opponentPolicy(state);
    if (sharpPick && !seen.has(actionKey(sharpPick))) {
      pushCandidate(candidates, seen, sharpPick, -1.5);
    }
  }

  return candidates;
}

function stepRolloutAction(
  sim: GameState,
  actorId: string,
  model: NeuralModelWeights,
  opponentPolicy?: (state: GameState) => GameAction | null
): GameAction | null {
  const activeId = getActiveDecisionPlayerId(sim);
  if (!activeId) return null;
  if (activeId === actorId) {
    // Use Tycoon's fast neural policy for the actor's own follow-up phases
    return chooseNeuralAction(sim, model);
  }
  if (opponentPolicy) {
    return opponentPolicy(sim);
  }
  return chooseNeuralAction(sim, model);
}

function evaluateCandidateOnDeterminization(
  detState: GameState,
  candidateAction: GameAction,
  actorId: string,
  actorIdx: number,
  model: NeuralModelWeights,
  rolloutTurns: number,
  opponentPolicy?: (state: GameState) => GameAction | null
): number {
  let sim = applyAction(detState, candidateAction);
  if (sim === detState) return -Infinity;
  if (sim.phase === 'GAME_OVER') {
    return computeTerminalRewardForPlayer(sim, actorId);
  }

  const startTurn = detState.turnNumber;
  const maxTurnReached = startTurn + Math.max(0, rolloutTurns);
  // Generous cap to handle multi-player merger chains without looping forever
  const maxMicroSteps = 16 + rolloutTurns * Math.max(3, sim.players.length * 3);

  for (let step = 0; step < maxMicroSteps; step++) {
    if (sim.phase === 'GAME_OVER') {
      return computeTerminalRewardForPlayer(sim, actorId);
    }
    const activeId = getActiveDecisionPlayerId(sim);
    if (!activeId) break;

    // Stop cleanly right after opponent turns complete (once a new turn starts past our horizon)
    if (sim.turnNumber > maxTurnReached && activeId !== actorId && !sim.merger) {
      break;
    }

    const nextAct = stepRolloutAction(sim, actorId, model, opponentPolicy);
    if (!nextAct) break;
    const nextState = applyAction(sim, nextAct);
    if (nextState === sim) break;
    sim = nextState;
  }

  if (sim.phase === 'GAME_OVER') {
    return computeTerminalRewardForPlayer(sim, actorId);
  }
  return evaluateNeuralValue(model, sim, actorIdx);
}

/**
 * Selects Tycoon's move using fair information-set determinized lookahead search
 * scored with Tycoon's trained value head (and exact terminal outcomes).
 * Falls back cleanly to direct neural policy when no value head is present.
 */
export function chooseNeuralActionWithSearch(
  state: GameState,
  model: NeuralModelWeights,
  options: NeuralSearchOptions = {}
): NeuralSearchResult {
  const startedAt = performance.now();
  const activeId = getActiveDecisionPlayerId(state);
  const directAction = chooseNeuralAction(state, model);

  if (!activeId || !directAction || !hasNeuralValueHead(model)) {
    return {
      action: directAction,
      directAction,
      usedSearch: false,
      candidatesEvaluated: directAction ? 1 : 0,
      determinizations: 0,
      elapsedMs: performance.now() - startedAt,
      bestScore: 0,
    };
  }

  const actorIdx = state.players.findIndex((p) => p.id === activeId);
  if (actorIdx < 0) {
    return {
      action: directAction,
      directAction,
      usedSearch: false,
      candidatesEvaluated: 0,
      determinizations: 0,
      elapsedMs: performance.now() - startedAt,
      bestScore: 0,
    };
  }

  const timeBudgetMs = options.timeBudgetMs ?? 160;
  const maxDeterminizations = Math.max(1, options.determinizations ?? 4);
  const maxCandidates = Math.max(2, options.maxCandidates ?? 10);
  const rolloutTurns = Math.max(0, options.rolloutTurns ?? 2);
  const priorWeight = options.priorWeight ?? 0.025;
  const seed = options.seed ?? ((state.turnNumber * 2654435761 + actorIdx * 97 + state.version * 31) >>> 0);
  const rng = createMulberry32(seed);

  const candidates = generateCandidateActions(state, model, actorIdx, {
    maxCandidates,
    directAction,
    opponentPolicy: options.opponentPolicy,
  });

  if (candidates.length <= 1) {
    return {
      action: candidates[0]?.action ?? directAction,
      directAction,
      usedSearch: false,
      candidatesEvaluated: candidates.length,
      determinizations: 0,
      elapsedMs: performance.now() - startedAt,
      bestScore: 0,
    };
  }

  const totals = new Float64Array(candidates.length);
  const counts = new Int32Array(candidates.length);
  const deadline = startedAt + timeBudgetMs;
  let completedDets = 0;

  // Evaluate determinizations round-robin so every candidate gets the exact same sample count
  for (let d = 0; d < maxDeterminizations; d++) {
    if (d > 0 && performance.now() >= deadline) break;

    const detState = determinizeState(state, actorIdx, rng);
    const roundScores = new Float64Array(candidates.length);
    let abortedMidRound = false;

    for (let c = 0; c < candidates.length; c++) {
      if (d > 0 && performance.now() >= deadline) {
        abortedMidRound = true;
        break;
      }
      const score = evaluateCandidateOnDeterminization(
        detState,
        candidates[c].action,
        activeId,
        actorIdx,
        model,
        rolloutTurns,
        options.opponentPolicy
      );
      roundScores[c] = score;
    }

    if (abortedMidRound) break;

    for (let c = 0; c < candidates.length; c++) {
      totals[c] += roundScores[c];
      counts[c] += 1;
    }
    completedDets += 1;
  }

  let bestIdx = 0;
  let bestScore = -Infinity;
  for (let c = 0; c < candidates.length; c++) {
    if (counts[c] === 0) continue;
    const meanVal = totals[c] / counts[c];
    if (!Number.isFinite(meanVal)) continue;
    const combined = meanVal + priorWeight * candidates[c].priorLogProb;
    if (combined > bestScore) {
      bestScore = combined;
      bestIdx = c;
    }
  }

  const chosenAction = Number.isFinite(bestScore) ? candidates[bestIdx].action : directAction;

  return {
    action: chosenAction,
    directAction,
    usedSearch: completedDets > 0,
    candidatesEvaluated: candidates.length,
    determinizations: completedDets,
    elapsedMs: performance.now() - startedAt,
    bestScore: Number.isFinite(bestScore) ? bestScore : 0,
  };
}
