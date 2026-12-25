import assert from 'node:assert/strict';
import test from 'node:test';
import { chooseAIAction, chooseSharpRolloutAction } from './ai';
import { applyAction, createInitialState, getActiveDecisionPlayerId } from './engine';
import {
  encodeObservationForNeural,
  forwardPolicyAndValue,
  forwardPolicyLogits,
  hasNeuralValueHead,
  NEURAL_ACTION_DIM,
  NEURAL_OBS_DIM,
  NeuralModelWeights,
  validateNeuralModel,
} from './neuralPolicy';
import {
  chooseNeuralActionWithSearch,
  computeTerminalRewardForPlayer,
  createMulberry32,
  determinizeState,
  generateCandidateActions,
} from './neuralSearch';
import { Difficulty, GameState } from './types';

function makeTestModel(hidden = 16, includeValueHead = true): NeuralModelWeights {
  const zeroRow = (n: number) => Array.from({ length: n }, () => 0);
  const ones = (n: number) => Array.from({ length: n }, () => 1);
  return {
    format: 'acquire_ppo_mlp_v1',
    obsDim: NEURAL_OBS_DIM,
    actionDim: NEURAL_ACTION_DIM,
    hidden,
    activation: 'silu',
    weights: {
      fc1_w: Array.from({ length: hidden }, (_, j) =>
        Array.from({ length: NEURAL_OBS_DIM }, (_, i) => ((i * 11 + j * 3) % 7 === 0 ? 0.015 : -0.008))
      ),
      fc1_b: zeroRow(hidden),
      ln1_w: ones(hidden),
      ln1_b: zeroRow(hidden),
      fc2_w: Array.from({ length: hidden }, (_, j) =>
        Array.from({ length: hidden }, (_, i) => (i === j ? 0.25 : 0.02))
      ),
      fc2_b: zeroRow(hidden),
      ln2_w: ones(hidden),
      ln2_b: zeroRow(hidden),
      pi_w: Array.from({ length: NEURAL_ACTION_DIM }, (_, a) =>
        Array.from({ length: hidden }, (_, i) => ((a * 5 + i * 2) % 9 === 0 ? 0.04 : -0.015))
      ),
      pi_b: zeroRow(NEURAL_ACTION_DIM),
      ...(includeValueHead
        ? {
            v_w: [Array.from({ length: hidden }, (_, i) => (i % 2 === 0 ? 0.05 : -0.03))],
            v_b: [0.02],
          }
        : {}),
    },
  };
}

function referenceForward(
  model: NeuralModelWeights,
  obs: Float32Array
): { logits: Float32Array; value: number } {
  const H = model.hidden;
  const w = model.weights;
  const normSilu = (x: Float32Array, lw: number[], lb: number[]) => {
    let mean = 0;
    for (let i = 0; i < H; i++) mean += x[i];
    mean /= H;
    let varSum = 0;
    for (let i = 0; i < H; i++) {
      const d = x[i] - mean;
      varSum += d * d;
    }
    const invStd = 1 / Math.sqrt(varSum / H + 1e-5);
    const out = new Float32Array(H);
    for (let i = 0; i < H; i++) {
      const n = (x[i] - mean) * invStd * lw[i] + lb[i];
      out[i] = n / (1 + Math.exp(-n));
    }
    return out;
  };
  const h1p = new Float32Array(H);
  for (let j = 0; j < H; j++) {
    let s = w.fc1_b[j];
    for (let i = 0; i < NEURAL_OBS_DIM; i++) s += w.fc1_w[j][i] * obs[i];
    h1p[j] = s;
  }
  const h1 = normSilu(h1p, w.ln1_w, w.ln1_b);
  const h2p = new Float32Array(H);
  for (let j = 0; j < H; j++) {
    let s = w.fc2_b[j];
    for (let i = 0; i < H; i++) s += w.fc2_w[j][i] * h1[i];
    h2p[j] = s;
  }
  const h2 = normSilu(h2p, w.ln2_w, w.ln2_b);
  const logits = new Float32Array(NEURAL_ACTION_DIM);
  for (let a = 0; a < NEURAL_ACTION_DIM; a++) {
    let s = w.pi_b[a];
    for (let i = 0; i < H; i++) s += w.pi_w[a][i] * h2[i];
    logits[a] = s;
  }
  let value = 0;
  if (w.v_w && w.v_b) {
    value = w.v_b[0];
    for (let i = 0; i < H; i++) value += w.v_w[0][i] * h2[i];
  }
  return { logits, value };
}

test('packed Float32Array policy+value pass matches reference math closely', () => {
  const model = makeTestModel(24, true);
  assert.ok(validateNeuralModel(model) !== null);
  assert.equal(hasNeuralValueHead(model), true);

  const state = createInitialState({
    roomSlug: 'packed-parity-test',
    humanName: 'Host',
    aiCount: 3,
    difficulty: 'neural',
    allAi: true,
  });
  const obs = encodeObservationForNeural(state, 0);
  const fast = forwardPolicyAndValue(model, obs);
  const ref = referenceForward(model, obs);
  const logitsOnly = forwardPolicyLogits(model, obs);

  for (let a = 0; a < NEURAL_ACTION_DIM; a++) {
    assert.ok(
      Math.abs(fast.logits[a] - ref.logits[a]) < 1e-4,
      `logit[${a}] mismatch: ${fast.logits[a]} vs ${ref.logits[a]}`
    );
    assert.ok(Math.abs(logitsOnly[a] - fast.logits[a]) < 1e-6);
  }
  assert.ok(Math.abs(fast.value - ref.value) < 1e-4);
});

test('determinizeState never leaks or alters viewer hand and preserves total unseen tiles', () => {
  const state = createInitialState({
    roomSlug: 'det-fairness-test',
    humanName: 'Host',
    aiCount: 3,
    difficulty: 'neural',
    allAi: true,
  });
  const viewerIdx = 1;
  const origViewerTiles = [...state.players[viewerIdx].tiles];
  const origUnseen = [...state.bag, ...state.players.filter((_, i) => i !== viewerIdx).flatMap((p) => p.tiles)].sort();

  const det = determinizeState(state, viewerIdx, createMulberry32(12345));

  assert.deepEqual(det.players[viewerIdx].tiles, origViewerTiles);
  const detUnseen = [...det.bag, ...det.players.filter((_, i) => i !== viewerIdx).flatMap((p) => p.tiles)].sort();
  assert.deepEqual(detUnseen, origUnseen);
  assert.equal(det.bag.length, state.bag.length);
  for (let i = 0; i < state.players.length; i++) {
    assert.equal(det.players[i].tiles.length, state.players[i].tiles.length);
    assert.equal(det.players[i].cash, state.players[i].cash);
    assert.deepEqual(det.players[i].shares, state.players[i].shares);
  }
  assert.notDeepEqual(det.bag, state.bag);
});

test('computeTerminalRewardForPlayer matches rl/acquire_cuda.cu scale', () => {
  const base = createInitialState({
    roomSlug: 'term-reward-scale',
    humanName: 'Host',
    aiCount: 3,
    difficulty: 'neural',
    allAi: true,
  });
  const [p0, p1, p2, p3] = base.players;
  const finished: GameState = {
    ...base,
    phase: 'GAME_OVER',
    endGameSummary: {
      reason: 'chain-41',
      declaredByName: p0.name,
      chainPayouts: [],
      winners: [p0.id],
      standings: [
        { playerId: p0.id, playerName: p0.name, isHuman: false, startingCash: 6000, bonusesEarned: 0, stockLiquidation: 0, finalCash: 30000, rank: 1 },
        { playerId: p1.id, playerName: p1.name, isHuman: false, startingCash: 6000, bonusesEarned: 0, stockLiquidation: 0, finalCash: 25000, rank: 2 },
        { playerId: p2.id, playerName: p2.name, isHuman: false, startingCash: 6000, bonusesEarned: 0, stockLiquidation: 0, finalCash: 20000, rank: 3 },
        { playerId: p3.id, playerName: p3.name, isHuman: false, startingCash: 6000, bonusesEarned: 0, stockLiquidation: 0, finalCash: 15000, rank: 4 },
      ],
    },
  };

  const rWin = computeTerminalRewardForPlayer(finished, p0.id);
  const rLast = computeTerminalRewardForPlayer(finished, p3.id);
  // 4-player sole win: (1 - 0.25) * 1.4 + 1 * 0.35 = +1.40 (+ tiny margin tiebreak <= 0.01)
  assert.ok(rWin > 1.39 && rWin < 1.42, `unexpected win reward ${rWin}`);
  // 4-player dead last: (0 - 0.25) * 1.4 - 1 * 0.35 = -0.70 (- tiny margin tiebreak)
  assert.ok(rLast < -0.69 && rLast > -0.72, `unexpected last reward ${rLast}`);
});

test('search prefers declaring immediate winning game end over continuing when biased against ending', () => {
  const model = makeTestModel(16, true);
  // Force policy logits to slightly prefer NOT ending so search must override it!
  model.weights.pi_b[124] = 3.0; // ACT_FINISH_BUY
  model.weights.pi_b[125] = -3.0; // ACT_FINISH_BUY_END

  const base = createInitialState({
    roomSlug: 'search-endgame-win',
    humanName: 'Host',
    aiCount: 2,
    difficulty: 'neural',
    allAi: true,
  });
  const endState: GameState = {
    ...base,
    phase: 'BUY_SHARES',
    canDeclareEndGame: true,
    endGameReason: 'chain-41',
    turnNumber: 40,
    players: base.players.map((p, idx) =>
      idx === 0
        ? { ...p, cash: 50000 }
        : { ...p, cash: 1000 }
    ),
  };

  const result = chooseNeuralActionWithSearch(endState, model, {
    determinizations: 2,
    maxCandidates: 6,
    rolloutTurns: 1,
    timeBudgetMs: 500,
    priorWeight: 0.02,
    seed: 7,
    opponentPolicy: chooseSharpRolloutAction,
  });

  assert.equal(result.usedSearch, true);
  assert.equal(result.directAction?.type, 'FINISH_BUY');
  assert.equal(result.directAction?.declareEndGame, false);
  assert.equal(result.action?.type, 'FINISH_BUY');
  assert.equal(result.action?.declareEndGame, true);
});

test('search falls back cleanly when model has no value head', () => {
  const noValModel = makeTestModel(16, false);
  assert.equal(hasNeuralValueHead(noValModel), false);

  const state = createInitialState({
    roomSlug: 'no-value-head-fallback',
    humanName: 'Host',
    aiCount: 2,
    difficulty: 'neural',
    allAi: true,
  });
  const res = chooseNeuralActionWithSearch(state, noValModel, {
    determinizations: 3,
    timeBudgetMs: 100,
  });
  assert.equal(res.usedSearch, false);
  assert.ok(res.action !== null);
  assert.notEqual(applyAction(state, res.action!), state);
});

test('full 4-player match with Tycoon search finishes cleanly with only legal actions', () => {
  const model = makeTestModel(16, true);
  const lineup: Difficulty[] = ['neural', 'sharp', 'balanced', 'casual'];
  let state = createInitialState({
    roomSlug: 'search-arena-full',
    humanName: 'Host',
    aiCount: 3,
    difficulty: 'neural',
    allAi: true,
    seatDifficulties: lineup,
  });

  let steps = 0;
  while (state.phase !== 'GAME_OVER' && steps < 1400) {
    const activeId = getActiveDecisionPlayerId(state);
    assert.ok(activeId);
    const actorIdx = state.players.findIndex((p) => p.id === activeId);
    const actor = state.players[actorIdx];

    if (actor.difficulty === 'neural') {
      const cands = generateCandidateActions(state, model, actorIdx, {
        maxCandidates: 6,
        directAction: chooseAIAction(state, { neuralModel: model }),
        opponentPolicy: chooseSharpRolloutAction,
      });
      assert.ok(cands.length >= 1);
      for (const c of cands) {
        assert.notEqual(applyAction(state, c.action), state, `Illegal candidate ${c.key} in ${state.phase}`);
      }
    }

    const action = chooseAIAction(state, {
      neuralModel: model,
      search: { determinizations: 2, maxCandidates: 6, rolloutTurns: 1, timeBudgetMs: 80, seed: 100 + steps },
    });
    assert.ok(action, `AI returned null at step ${steps} phase ${state.phase}`);
    const next = applyAction(state, action);
    assert.notEqual(next, state, `Illegal action ${action.type} at phase ${state.phase}`);
    state = next;
    steps += 1;
  }

  assert.equal(state.phase, 'GAME_OVER');
  assert.ok(state.endGameSummary !== null);
});
