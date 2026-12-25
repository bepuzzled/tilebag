import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { chooseAIAction, DIFFICULTY_LABELS, getDifficultyTooltip } from './ai';
import { applyAction, createInitialState } from './engine';
import {
  encodeObservationForNeural,
  encodeObservationV2ForNeural,
  forwardPolicyAndValue,
  getActionMaskForNeural,
  NEURAL_ACTION_DIM,
  NEURAL_OBS_DIM,
  NEURAL_OBS_V2_DIM,
  NeuralModelV2Weights,
  NeuralModelWeights,
  validateNeuralModel,
} from './neuralPolicy';
import { chooseNeuralActionWithSearch } from './neuralSearch';
import { Difficulty } from './types';

function makeTinyModel(hidden = 16): NeuralModelWeights {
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
        Array.from({ length: NEURAL_OBS_DIM }, (_, i) => ((i + j) % 7 === 0 ? 0.01 : -0.005))
      ),
      fc1_b: zeroRow(hidden),
      ln1_w: ones(hidden),
      ln1_b: zeroRow(hidden),
      fc2_w: Array.from({ length: hidden }, (_, j) =>
        Array.from({ length: hidden }, (_, i) => (i === j ? 0.2 : 0.02))
      ),
      fc2_b: zeroRow(hidden),
      ln2_w: ones(hidden),
      ln2_b: zeroRow(hidden),
      pi_w: Array.from({ length: NEURAL_ACTION_DIM }, (_, a) =>
        Array.from({ length: hidden }, (_, i) => ((a * 3 + i) % 5 === 0 ? 0.05 : -0.02))
      ),
      pi_b: zeroRow(NEURAL_ACTION_DIM),
    },
  };
}

test('neural encoder produces exact finite 1248-dim observations and valid masks', () => {
  const state = createInitialState({
    roomSlug: 'neural-parity-test',
    humanName: 'Host',
    aiCount: 3,
    difficulty: 'neural',
    allAi: true,
  });

  const obs = encodeObservationForNeural(state, 0);
  assert.equal(obs.length, NEURAL_OBS_DIM);
  for (let i = 0; i < obs.length; i++) {
    assert.ok(Number.isFinite(obs[i]), `obs[${i}] is not finite`);
  }
  // 4-player normalized feature (4 - 3) / 3
  assert.ok(Math.abs(obs[1221 + 8] - 1 / 3) < 1e-5);
  // Phase 0 (PLACE_TILE) one-hot
  assert.equal(obs[1221], 1);

  const mask = getActionMaskForNeural(state, 0);
  assert.equal(mask.length, NEURAL_ACTION_DIM);
  const legalCount = mask.reduce((sum, v) => sum + (v ? 1 : 0), 0);
  assert.ok(legalCount >= 1);
  assert.equal(mask[131], 0); // reserved always masked
});

test('validateNeuralModel rejects malformed payloads and accepts valid exports', () => {
  assert.equal(validateNeuralModel(null), null);
  assert.equal(validateNeuralModel({ format: 'wrong' }), null);
  assert.ok(validateNeuralModel(makeTinyModel(16)) !== null);
});

test('all-AI mixed arena (RL vs Sharp vs Balanced vs Casual) finishes cleanly', () => {
  const model = makeTinyModel(16);
  const lineup: Difficulty[] = ['neural', 'sharp', 'balanced', 'casual'];
  let state = createInitialState({
    roomSlug: 'mixed-arena-verify',
    humanName: 'Host',
    aiCount: 3,
    difficulty: 'balanced',
    allAi: true,
    seatDifficulties: lineup,
  });

  assert.equal(state.players.filter((p) => !p.isHuman).length, 4);
  const diffs = new Set(state.players.map((p) => p.difficulty));
  assert.ok(diffs.has('neural') && diffs.has('sharp') && diffs.has('balanced') && diffs.has('casual'));

  let steps = 0;
  while (state.phase !== 'GAME_OVER' && steps < 1400) {
    const action = chooseAIAction(state, { neuralModel: model });
    assert.ok(action, `AI returned null at step ${steps} phase ${state.phase}`);
    const next = applyAction(state, action);
    assert.notEqual(next, state, `Illegal action ${action.type} at phase ${state.phase}`);
    state = next;
    steps += 1;
  }

  assert.equal(state.phase, 'GAME_OVER');
  assert.ok(state.endGameSummary !== null);
});

test('neural difficulty falls back cleanly to Sharp when no model is loaded', () => {
  const state = createInitialState({
    roomSlug: 'fallback-check',
    humanName: 'Host',
    aiCount: 2,
    difficulty: 'neural',
    allAi: true,
  });
  const action = chooseAIAction(state, { neuralModel: null });
  assert.ok(action);
  assert.notEqual(applyAction(state, action), state);
});

function makeTinyV2Model(hidden = 16, cnnCh = 4, projCh = 2): NeuralModelV2Weights {
  const zeroRow = (n: number) => Array.from({ length: n }, () => 0);
  const ones = (n: number) => Array.from({ length: n }, () => 1);
  const conv4d = (outC: number, inC: number, k: number, seed: number) =>
    Array.from({ length: outC }, (_, oc) =>
      Array.from({ length: inC }, (_, ic) =>
        Array.from({ length: k }, (_, ky) =>
          Array.from({ length: k }, (_, kx) => {
            const v = Math.sin(seed + oc * 1.3 + ic * 0.7 + ky * 2.1 + kx * 0.9);
            return Number((v * 0.08).toFixed(5));
          })
        )
      )
    );
  const fc1In = projCh * 108 + 234;
  return {
    format: 'acquire_ppo_cnn_v2',
    obsDim: NEURAL_OBS_V2_DIM,
    actionDim: NEURAL_ACTION_DIM,
    hidden,
    cnnChannels: cnnCh,
    projChannels: projCh,
    activation: 'silu',
    weights: {
      conv0_w: conv4d(cnnCh, 16, 3, 1.0),
      conv0_b: Array.from({ length: cnnCh }, (_, i) => (i - 1) * 0.02),
      res1_w: conv4d(cnnCh, cnnCh, 3, 2.0),
      res1_b: zeroRow(cnnCh),
      res2_w: conv4d(cnnCh, cnnCh, 3, 3.0),
      res2_b: zeroRow(cnnCh),
      proj_w: conv4d(projCh, cnnCh, 1, 4.0),
      proj_b: zeroRow(projCh),
      spi_w: conv4d(1, cnnCh, 1, 5.0),
      spi_b: [0.05],
      fc1_w: Array.from({ length: hidden }, (_, j) =>
        Array.from({ length: fc1In }, (_, i) => ((i + j) % 11 === 0 ? 0.015 : -0.004))
      ),
      fc1_b: zeroRow(hidden),
      ln1_w: ones(hidden),
      ln1_b: zeroRow(hidden),
      fc2_w: Array.from({ length: hidden }, (_, j) =>
        Array.from({ length: hidden }, (_, i) => (i === j ? 0.15 : 0.01))
      ),
      fc2_b: zeroRow(hidden),
      ln2_w: ones(hidden),
      ln2_b: zeroRow(hidden),
      pi_w: Array.from({ length: NEURAL_ACTION_DIM }, (_, a) =>
        Array.from({ length: hidden }, (_, i) => ((a * 3 + i) % 5 === 0 ? 0.04 : -0.01))
      ),
      pi_b: zeroRow(NEURAL_ACTION_DIM),
      v_w: [Array.from({ length: hidden }, (_, i) => (i % 2 === 0 ? 0.03 : -0.02))],
      v_b: [0.1],
    },
  };
}

function refSilu(x: number): number {
  return x / (1 + Math.exp(-x));
}

function refForwardV2(model: NeuralModelV2Weights, obs: Float32Array): { logits: number[]; value: number } {
  const C = model.cnnChannels;
  const P = model.projChannels;
  const H = model.hidden;
  const w = model.weights;
  const R = 9;
  const W = 12;
  const HW = R * W;

  const conv = (inp: number[], inC: number, outC: number, wt: number[][][][], b: number[], k: number) => {
    const pad = (k - 1) / 2;
    const out = new Array<number>(outC * HW).fill(0);
    for (let oc = 0; oc < outC; oc++) {
      for (let y = 0; y < R; y++) {
        for (let x = 0; x < W; x++) {
          let sum = b[oc];
          for (let ic = 0; ic < inC; ic++) {
            for (let ky = 0; ky < k; ky++) {
              const iy = y + ky - pad;
              if (iy < 0 || iy >= R) continue;
              for (let kx = 0; kx < k; kx++) {
                const ix = x + kx - pad;
                if (ix < 0 || ix >= W) continue;
                sum += wt[oc][ic][ky][kx] * inp[ic * HW + iy * W + ix];
              }
            }
          }
          out[oc * HW + y * W + x] = sum;
        }
      }
    }
    return out;
  };
  const lnSilu = (x: number[], lw: number[], lb: number[]) => {
    const mean = x.reduce((a, b) => a + b, 0) / x.length;
    const variance = x.reduce((a, b) => a + (b - mean) * (b - mean), 0) / x.length;
    const invStd = 1 / Math.sqrt(variance + 1e-5);
    return x.map((v, i) => refSilu((v - mean) * invStd * lw[i] + lb[i]));
  };

  const sp = Array.from(obs.slice(0, 16 * HW));
  const x0 = conv(sp, 16, C, w.conv0_w, w.conv0_b, 3).map(refSilu);
  const r1 = conv(x0, C, C, w.res1_w, w.res1_b, 3).map(refSilu);
  const r2 = conv(r1, C, C, w.res2_w, w.res2_b, 3);
  const xr = r2.map((v, i) => refSilu(v + x0[i]));
  const proj = conv(xr, C, P, w.proj_w, w.proj_b, 1);
  const spi = conv(xr, C, 1, w.spi_w, w.spi_b, 1);
  const fc1In = proj.concat(Array.from(obs.slice(16 * HW)));

  const h1Pre = w.fc1_w.map((row, j) => row.reduce((s, val, i) => s + val * fc1In[i], w.fc1_b[j]));
  const h1 = lnSilu(h1Pre, w.ln1_w, w.ln1_b);
  const h2Pre = w.fc2_w.map((row, j) => row.reduce((s, val, i) => s + val * h1[i], w.fc2_b[j]));
  const h2Res = lnSilu(h2Pre, w.ln2_w, w.ln2_b);
  const h2 = h2Res.map((v, i) => v + h1[i]);

  const logits = w.pi_w.map((row, a) => {
    const l = row.reduce((s, val, i) => s + val * h2[i], w.pi_b[a]);
    return a < HW ? l + spi[a] : l;
  });
  const value = w.v_w![0].reduce((s, val, i) => s + val * h2[i], w.v_b![0]);
  return { logits, value };
}

test('difficulty tiers display as Landlord -> Developer -> Mogul -> Tycoon with accurate tooltip copy', () => {
  assert.equal(DIFFICULTY_LABELS.casual, 'Landlord');
  assert.equal(DIFFICULTY_LABELS.balanced, 'Developer');
  assert.equal(DIFFICULTY_LABELS.sharp, 'Mogul');
  assert.equal(DIFFICULTY_LABELS.neural, 'Tycoon');
  assert.equal(getDifficultyTooltip('neural'), 'Self-taught neural AI · Trained on millions of games');
  assert.equal(getDifficultyTooltip('neural', 7_555_479), 'Self-taught neural AI · Trained on 7.6M games');
  assert.equal(getDifficultyTooltip('neural', 120_000), 'Self-taught neural AI · Trained on 120K games');
  assert.equal(
    getDifficultyTooltip('balanced', 7_555_479),
    'Strong rule-based bot focused on equity, cash reserves, and mergers'
  );
  assert.equal(
    getDifficultyTooltip('sharp', 7_555_479),
    'Self-taught v1 neural AI · Fast raw policy without lookahead search'
  );
});

test('validateNeuralModel validates v2 payloads and rejects malformed v2 shapes', () => {
  const validV2 = makeTinyV2Model();
  assert.ok(validateNeuralModel(validV2) !== null);

  const badObs = { ...validV2, obsDim: NEURAL_OBS_DIM };
  assert.equal(validateNeuralModel(badObs), null);

  const badConv = {
    ...validV2,
    weights: { ...validV2.weights, conv0_w: validV2.weights.conv0_w.slice(1) },
  };
  assert.equal(validateNeuralModel(badConv), null);
});

test('v2 CNN/ResNet encoder & forward pass match reference math including spatial policy skip', () => {
  const model = makeTinyV2Model(16, 4, 2);
  const state = createInitialState({
    roomSlug: 'v2-forward-parity',
    humanName: 'Host',
    aiCount: 3,
    difficulty: 'neural',
    allAi: true,
  });

  const obs = encodeObservationV2ForNeural(state, 0);
  assert.equal(obs.length, NEURAL_OBS_V2_DIM);
  for (let i = 0; i < obs.length; i++) {
    assert.ok(Number.isFinite(obs[i]), `obsV2[${i}] is not finite`);
  }
  // Global phase 0 (PLACE_TILE) one-hot at offset 1930
  assert.equal(obs[1930], 1);
  // 4-player normalized feature (4 - 3) / 3 at 1930 + 8
  assert.ok(Math.abs(obs[1930 + 8] - 1 / 3) < 1e-5);
  // Exactly 108 cells set across cell-type planes 0..8
  let boardSum = 0;
  for (let ch = 0; ch < 9; ch++) {
    for (let i = 0; i < 108; i++) boardSum += obs[ch * 108 + i];
  }
  assert.equal(boardSum, 108);

  const got = forwardPolicyAndValue(model, obs);
  const ref = refForwardV2(model, obs);
  assert.equal(got.logits.length, NEURAL_ACTION_DIM);
  let maxLogitDiff = 0;
  for (let a = 0; a < NEURAL_ACTION_DIM; a++) {
    maxLogitDiff = Math.max(maxLogitDiff, Math.abs(got.logits[a] - ref.logits[a]));
  }
  assert.ok(maxLogitDiff < 1e-4, `v2 logit diff too large: ${maxLogitDiff}`);
  assert.ok(Math.abs(got.value - ref.value) < 1e-4, `v2 value diff too large: ${Math.abs(got.value - ref.value)}`);
});

test('v2 CNN/ResNet plays full games and runs lookahead search cleanly', () => {
  const model = makeTinyV2Model(16, 4, 2);
  let state = createInitialState({
    roomSlug: 'v2-full-game',
    humanName: 'Host',
    aiCount: 3,
    difficulty: 'neural',
    allAi: true,
    seatDifficulties: ['neural', 'sharp', 'balanced', 'casual'],
  });

  const searchRes = chooseNeuralActionWithSearch(state, model, {
    timeBudgetMs: 80,
    determinizations: 2,
    maxCandidates: 4,
    rolloutTurns: 1,
    seed: 123,
  });
  assert.ok(searchRes.action);
  assert.ok(searchRes.usedSearch);

  let steps = 0;
  while (state.phase !== 'GAME_OVER' && steps < 1400) {
    const action = chooseAIAction(state, { neuralModel: model });
    assert.ok(action, `AI returned null at step ${steps} phase ${state.phase}`);
    const next = applyAction(state, action);
    assert.notEqual(next, state, `Illegal action ${action.type} at phase ${state.phase}`);
    state = next;
    steps += 1;
  }
  assert.equal(state.phase, 'GAME_OVER');
});

test('shipped public/models/acquire-rl.json (Tycoon v2) and acquire-rl-v1.json (Mogul v1) work together', () => {
  const v2Path = path.resolve(process.cwd(), 'public', 'models', 'acquire-rl.json');
  const v1Path = path.resolve(process.cwd(), 'public', 'models', 'acquire-rl-v1.json');
  assert.ok(fs.existsSync(v2Path), 'missing public/models/acquire-rl.json');
  assert.ok(fs.existsSync(v1Path), 'missing public/models/acquire-rl-v1.json');

  const tycoonModel = validateNeuralModel(JSON.parse(fs.readFileSync(v2Path, 'utf-8')));
  const mogulModel = validateNeuralModel(JSON.parse(fs.readFileSync(v1Path, 'utf-8')));
  assert.ok(tycoonModel !== null);
  assert.ok(mogulModel !== null);
  assert.equal(tycoonModel.format, 'acquire_ppo_cnn_v2');
  assert.equal(mogulModel.format, 'acquire_ppo_mlp_v1');

  const tycoonState = createInitialState({
    roomSlug: 'v2-compat-check',
    humanName: 'Host',
    aiCount: 2,
    difficulty: 'neural',
    allAi: true,
  });
  const tycoonAction = chooseAIAction(tycoonState, {
    neuralModel: tycoonModel,
    mogulModel,
  });
  assert.ok(tycoonAction);
  assert.notEqual(applyAction(tycoonState, tycoonAction), tycoonState);

  const mogulState = createInitialState({
    roomSlug: 'v1-mogul-check',
    humanName: 'Host',
    aiCount: 2,
    difficulty: 'sharp',
    allAi: true,
  });
  const mogulAction = chooseAIAction(mogulState, {
    neuralModel: tycoonModel,
    mogulModel,
  });
  assert.ok(mogulAction);
  assert.notEqual(applyAction(mogulState, mogulAction), mogulState);
});

