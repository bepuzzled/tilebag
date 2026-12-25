import { ALL_TILES, CHAIN_IDS, MAX_SHARES_PER_TURN, SAFE_CHAIN_SIZE } from './constants';
import { getActiveDecisionPlayerId } from './engine';
import {
  calculateChainPayouts,
  classifyTile,
  estimatePlayerNetWorth,
  getChainSizes,
  getSharePrice,
} from './rules';
import { ChainId, GameAction, GameState } from './types';

// Must remain 100% identical to rl/acquire_core.h
export const NEURAL_OBS_DIM = 1248;
export const NEURAL_OBS_V2_DIM = 1962;
export const NEURAL_ACTION_DIM = 132;

const BOARD_ROWS = 9;
const BOARD_COLS = 12;
const NUM_TILES = BOARD_ROWS * BOARD_COLS; // 108

// V1 offsets
const OBS_BOARD_OFFSET = 0;     // 108 * 9 = 972
const OBS_HAND_OFFSET = 972;    // 108
const OBS_CHAIN_OFFSET = 1080;  // 7 * 9 = 63
const OBS_PLAYER_OFFSET = 1143; // 6 * 13 = 78
const OBS_GLOBAL_OFFSET = 1221; // 27

// V2 offsets (16x9x12 spatial + 234 tactical tabular)
const OBS_V2_SPATIAL_CH = 16;
const OBS_V2_SPATIAL_DIM = OBS_V2_SPATIAL_CH * NUM_TILES; // 1728
const OBS_V2_CHAIN_OFFSET = OBS_V2_SPATIAL_DIM;           // 1728 (7 * 16 = 112)
const OBS_V2_CHAIN_STRIDE = 16;
const OBS_V2_PLAYER_OFFSET = 1840;                        // 6 * 15 = 90
const OBS_V2_PLAYER_STRIDE = 15;
const OBS_V2_GLOBAL_OFFSET = 1930;                        // 32
const OBS_V2_TAB_DIM = 234;

const ACT_PLACE_OFFSET = 0;
const ACT_SWAP_DEAD = 108;
const ACT_SKIP_PLACE = 109;
const ACT_CHAIN_OFFSET = 110;
const ACT_BUY_OFFSET = 117;
const ACT_FINISH_BUY = 124;
const ACT_FINISH_BUY_END = 125;
const ACT_MERGER_HOLD_ALL = 126;
const ACT_MERGER_SELL_ONE = 127;
const ACT_MERGER_TRADE_PAIR = 128;
const ACT_MERGER_SELL_ALL = 129;
const ACT_MERGER_TRADE_MAX = 130;

const TILE_INDEX_MAP = new Map<string, number>();
ALL_TILES.forEach((tileId, idx) => TILE_INDEX_MAP.set(tileId, idx));

const CHAIN_INDEX_MAP: Record<ChainId, number> = {
  tower: 0,
  luxor: 1,
  american: 2,
  worldwide: 3,
  festival: 4,
  imperial: 5,
  continental: 6,
};

const CHAIN_TIER_NUM: readonly number[] = [1, 1, 2, 2, 2, 3, 3];

export interface NeuralModelMeta {
  update?: number;
  games?: number;
  arch?: string;
  vsSharpAvg?: number;
  vsBalancedAvg?: number;
  vsCasualAvg?: number;
  vsChampAvg?: number;
  vsTycoonV1Avg?: number;
  vsSharpByPlayers?: Record<string, number>;
  vsChampByPlayers?: Record<string, number>;
  vsTycoonV1ByPlayers?: Record<string, number>;
  elapsedSec?: number;
}

export interface NeuralModelV1Weights {
  format: 'acquire_ppo_mlp_v1';
  obsDim: number;
  actionDim: number;
  hidden: number;
  activation: 'silu';
  meta?: NeuralModelMeta;
  weights: {
    fc1_w: number[][];
    fc1_b: number[];
    ln1_w: number[];
    ln1_b: number[];
    fc2_w: number[][];
    fc2_b: number[];
    ln2_w: number[];
    ln2_b: number[];
    pi_w: number[][];
    pi_b: number[];
    v_w?: number[][];
    v_b?: number[];
  };
}

export interface NeuralModelV2Weights {
  format: 'acquire_ppo_cnn_v2';
  obsDim: number;
  actionDim: number;
  hidden: number;
  cnnChannels: number;
  projChannels: number;
  activation: 'silu';
  meta?: NeuralModelMeta;
  weights: {
    conv0_w: number[][][][];
    conv0_b: number[];
    res1_w: number[][][][];
    res1_b: number[];
    res2_w: number[][][][];
    res2_b: number[];
    proj_w: number[][][][];
    proj_b: number[];
    spi_w: number[][][][];
    spi_b: number[];
    fc1_w: number[][];
    fc1_b: number[];
    ln1_w: number[];
    ln1_b: number[];
    fc2_w: number[][];
    fc2_b: number[];
    ln2_w: number[];
    ln2_b: number[];
    pi_w: number[][];
    pi_b: number[];
    v_w?: number[][];
    v_b?: number[];
  };
}

export type NeuralModelWeights = NeuralModelV1Weights | NeuralModelV2Weights;

export interface PendingMicroState {
  tempBought: number[]; // length 7
  tempBoughtTotal: number;
  tempBoughtCost: number;
  mergerPendingSell: number;
  mergerPendingTrade: number;
  mergerPendingRemaining: number;
}

function createEmptyPending(): PendingMicroState {
  return {
    tempBought: [0, 0, 0, 0, 0, 0, 0],
    tempBoughtTotal: 0,
    tempBoughtCost: 0,
    mergerPendingSell: 0,
    mergerPendingTrade: 0,
    mergerPendingRemaining: 0,
  };
}

function isValidConv4D(
  arr: unknown,
  outCh: number,
  inCh: number,
  k: number
): arr is number[][][][] {
  if (!Array.isArray(arr) || arr.length !== outCh) return false;
  for (let oc = 0; oc < outCh; oc++) {
    const t3 = arr[oc];
    if (!Array.isArray(t3) || t3.length !== inCh) return false;
    for (let ic = 0; ic < inCh; ic++) {
      const t2 = t3[ic];
      if (!Array.isArray(t2) || t2.length !== k) return false;
      for (let ky = 0; ky < k; ky++) {
        const t1 = t2[ky];
        if (!Array.isArray(t1) || t1.length !== k) return false;
      }
    }
  }
  return true;
}

export function validateNeuralModel(raw: unknown): NeuralModelWeights | null {
  if (!raw || typeof raw !== 'object') return null;
  const obj = raw as Record<string, unknown>;
  const format = obj.format;
  const actionDim = obj.actionDim;
  const hidden = obj.hidden;

  if (actionDim !== NEURAL_ACTION_DIM) return null;
  if (typeof hidden !== 'number' || !Number.isInteger(hidden) || hidden < 16 || hidden > 2048) {
    return null;
  }

  const w = obj.weights as Record<string, unknown> | undefined;
  if (!w || typeof w !== 'object') return null;

  if (
    !Array.isArray(w.fc1_w) ||
    !Array.isArray(w.fc2_w) ||
    !Array.isArray(w.pi_w) ||
    w.fc1_w.length !== hidden ||
    w.fc2_w.length !== hidden ||
    w.pi_w.length !== NEURAL_ACTION_DIM
  ) {
    return null;
  }
  if (
    !Array.isArray(w.ln1_w) ||
    !Array.isArray(w.ln1_b) ||
    !Array.isArray(w.ln2_w) ||
    !Array.isArray(w.ln2_b)
  ) {
    return null;
  }
  if (
    w.v_w !== undefined &&
    (!Array.isArray(w.v_w) ||
      w.v_w.length !== 1 ||
      !Array.isArray(w.v_w[0]) ||
      w.v_w[0].length !== hidden)
  ) {
    return null;
  }
  if (w.v_b !== undefined && (!Array.isArray(w.v_b) || w.v_b.length !== 1)) {
    return null;
  }

  if (format === 'acquire_ppo_mlp_v1') {
    if (obj.obsDim !== NEURAL_OBS_DIM) return null;
    return obj as unknown as NeuralModelV1Weights;
  }

  if (format === 'acquire_ppo_cnn_v2') {
    if (obj.obsDim !== NEURAL_OBS_V2_DIM) return null;
    const cnnCh = obj.cnnChannels;
    const projCh = obj.projChannels;
    if (
      typeof cnnCh !== 'number' ||
      !Number.isInteger(cnnCh) ||
      cnnCh < 4 ||
      cnnCh > 128 ||
      typeof projCh !== 'number' ||
      !Number.isInteger(projCh) ||
      projCh < 1 ||
      projCh > 64
    ) {
      return null;
    }
    const fc1In = projCh * NUM_TILES + OBS_V2_TAB_DIM;
    if (!Array.isArray(w.fc1_w[0]) || (w.fc1_w[0] as unknown[]).length !== fc1In) return null;
    if (!isValidConv4D(w.conv0_w, cnnCh, OBS_V2_SPATIAL_CH, 3)) return null;
    if (!isValidConv4D(w.res1_w, cnnCh, cnnCh, 3)) return null;
    if (!isValidConv4D(w.res2_w, cnnCh, cnnCh, 3)) return null;
    if (!isValidConv4D(w.proj_w, projCh, cnnCh, 1)) return null;
    if (!isValidConv4D(w.spi_w, 1, cnnCh, 1)) return null;
    if (
      !Array.isArray(w.conv0_b) ||
      w.conv0_b.length !== cnnCh ||
      !Array.isArray(w.res1_b) ||
      w.res1_b.length !== cnnCh ||
      !Array.isArray(w.res2_b) ||
      w.res2_b.length !== cnnCh ||
      !Array.isArray(w.proj_b) ||
      w.proj_b.length !== projCh ||
      !Array.isArray(w.spi_b) ||
      w.spi_b.length !== 1
    ) {
      return null;
    }
    return obj as unknown as NeuralModelV2Weights;
  }

  return null;
}

export function hasNeuralValueHead(model: NeuralModelWeights | null | undefined): boolean {
  if (!model) return false;
  const { v_w, v_b } = model.weights;
  return Boolean(
    Array.isArray(v_w) &&
      v_w.length === 1 &&
      Array.isArray(v_w[0]) &&
      v_w[0].length === model.hidden &&
      Array.isArray(v_b) &&
      v_b.length === 1
  );
}

interface PackedV1Model {
  kind: 'v1';
  hidden: number;
  fc1W: Float32Array;
  fc1B: Float32Array;
  ln1W: Float32Array;
  ln1B: Float32Array;
  fc2W: Float32Array;
  fc2B: Float32Array;
  ln2W: Float32Array;
  ln2B: Float32Array;
  piW: Float32Array;
  piB: Float32Array;
  vW: Float32Array | null;
  vB: number;
  h1Pre: Float32Array;
  h1: Float32Array;
  h2Pre: Float32Array;
  h2: Float32Array;
  nzIdx: Int32Array;
  nzVal: Float32Array;
}

const PAD_ROWS = BOARD_ROWS + 2; // 11
const PAD_COLS = BOARD_COLS + 2; // 14
const PAD_PLANE = PAD_ROWS * PAD_COLS; // 154

interface PackedV2Model {
  kind: 'v2';
  hidden: number;
  cnnChannels: number;
  projChannels: number;
  fc1In: number;
  conv0W: Float64Array; // transposed [16 * 9 * C] for contiguous sparse scatter
  conv0B: Float64Array;
  res1W: Float64Array;
  res1B: Float64Array;
  res2W: Float64Array;
  res2B: Float64Array;
  projW: Float64Array;
  projB: Float64Array;
  spiW: Float64Array;
  spiB: number;
  fc1W: Float64Array;
  fc1B: Float64Array;
  ln1W: Float64Array;
  ln1B: Float64Array;
  fc2W: Float64Array;
  fc2B: Float64Array;
  ln2W: Float64Array;
  ln2B: Float64Array;
  piW: Float64Array;
  piB: Float64Array;
  vW: Float64Array | null;
  vB: number;
  // Reusable scratch buffers
  conv0T: Float64Array; // [108 * C]
  padBuf: Float64Array; // [C * 154] (border stays zero)
  x0: Float64Array;
  r1: Float64Array;
  r2: Float64Array;
  spiOut: Float64Array;
  fc1InBuf: Float64Array;
  h1Pre: Float64Array;
  h1: Float64Array;
  h2Pre: Float64Array;
  h2: Float64Array;
}

type PackedNeuralModel = PackedV1Model | PackedV2Model;

const PACKED_CACHE = new WeakMap<NeuralModelWeights, PackedNeuralModel>();

function flattenMatrix(mat: number[][], rows: number, cols: number): Float32Array {
  const out = new Float32Array(rows * cols);
  for (let r = 0; r < rows; r++) {
    const src = mat[r];
    const base = r * cols;
    for (let c = 0; c < cols; c++) {
      out[base + c] = src[c];
    }
  }
  return out;
}

function flattenMatrixF64(mat: number[][], rows: number, cols: number): Float64Array {
  const out = new Float64Array(rows * cols);
  for (let r = 0; r < rows; r++) {
    const src = mat[r];
    const base = r * cols;
    for (let c = 0; c < cols; c++) {
      out[base + c] = src[c];
    }
  }
  return out;
}

function flattenConv4DF64(
  arr: number[][][][],
  outCh: number,
  inCh: number,
  k: number
): Float64Array {
  const out = new Float64Array(outCh * inCh * k * k);
  let idx = 0;
  for (let oc = 0; oc < outCh; oc++) {
    for (let ic = 0; ic < inCh; ic++) {
      for (let ky = 0; ky < k; ky++) {
        const row = arr[oc][ic][ky];
        for (let kx = 0; kx < k; kx++) {
          out[idx++] = row[kx];
        }
      }
    }
  }
  return out;
}

/** Packs [outCh, inCh, 3, 3] into [inCh, 9, outCh] for contiguous sparse scatter in conv0. */
function flattenConv0ScatterF64(arr: number[][][][], outCh: number, inCh: number): Float64Array {
  const out = new Float64Array(inCh * 9 * outCh);
  for (let oc = 0; oc < outCh; oc++) {
    for (let ic = 0; ic < inCh; ic++) {
      for (let ky = 0; ky < 3; ky++) {
        const row = arr[oc][ic][ky];
        for (let kx = 0; kx < 3; kx++) {
          out[(ic * 9 + ky * 3 + kx) * outCh + oc] = row[kx];
        }
      }
    }
  }
  return out;
}

function getPackedModel(model: NeuralModelWeights): PackedNeuralModel {
  const existing = PACKED_CACHE.get(model);
  if (existing) return existing;

  const H = model.hidden;
  const w = model.weights;
  const hasVal = hasNeuralValueHead(model);

  let packed: PackedNeuralModel;
  if (model.format === 'acquire_ppo_cnn_v2') {
    const C = model.cnnChannels;
    const P = model.projChannels;
    const fc1In = P * NUM_TILES + OBS_V2_TAB_DIM;
    const mw = model.weights;
    packed = {
      kind: 'v2',
      hidden: H,
      cnnChannels: C,
      projChannels: P,
      fc1In,
      conv0W: flattenConv0ScatterF64(mw.conv0_w, C, OBS_V2_SPATIAL_CH),
      conv0B: Float64Array.from(mw.conv0_b),
      res1W: flattenConv4DF64(mw.res1_w, C, C, 3),
      res1B: Float64Array.from(mw.res1_b),
      res2W: flattenConv4DF64(mw.res2_w, C, C, 3),
      res2B: Float64Array.from(mw.res2_b),
      projW: flattenConv4DF64(mw.proj_w, P, C, 1),
      projB: Float64Array.from(mw.proj_b),
      spiW: flattenConv4DF64(mw.spi_w, 1, C, 1),
      spiB: mw.spi_b[0],
      fc1W: flattenMatrixF64(mw.fc1_w, H, fc1In),
      fc1B: Float64Array.from(mw.fc1_b),
      ln1W: Float64Array.from(mw.ln1_w),
      ln1B: Float64Array.from(mw.ln1_b),
      fc2W: flattenMatrixF64(mw.fc2_w, H, H),
      fc2B: Float64Array.from(mw.fc2_b),
      ln2W: Float64Array.from(mw.ln2_w),
      ln2B: Float64Array.from(mw.ln2_b),
      piW: flattenMatrixF64(mw.pi_w, NEURAL_ACTION_DIM, H),
      piB: Float64Array.from(mw.pi_b),
      vW: hasVal ? Float64Array.from(mw.v_w![0]) : null,
      vB: hasVal ? mw.v_b![0] : 0,
      conv0T: new Float64Array(NUM_TILES * C),
      padBuf: new Float64Array(C * PAD_PLANE),
      x0: new Float64Array(C * NUM_TILES),
      r1: new Float64Array(C * NUM_TILES),
      r2: new Float64Array(C * NUM_TILES),
      spiOut: new Float64Array(NUM_TILES),
      fc1InBuf: new Float64Array(fc1In),
      h1Pre: new Float64Array(H),
      h1: new Float64Array(H),
      h2Pre: new Float64Array(H),
      h2: new Float64Array(H),
    };
  } else {
    packed = {
      kind: 'v1',
      hidden: H,
      fc1W: flattenMatrix(w.fc1_w, H, NEURAL_OBS_DIM),
      fc1B: Float32Array.from(w.fc1_b),
      ln1W: Float32Array.from(w.ln1_w),
      ln1B: Float32Array.from(w.ln1_b),
      fc2W: flattenMatrix(w.fc2_w, H, H),
      fc2B: Float32Array.from(w.fc2_b),
      ln2W: Float32Array.from(w.ln2_w),
      ln2B: Float32Array.from(w.ln2_b),
      piW: flattenMatrix(w.pi_w, NEURAL_ACTION_DIM, H),
      piB: Float32Array.from(w.pi_b),
      vW: hasVal ? Float32Array.from(w.v_w![0]) : null,
      vB: hasVal ? w.v_b![0] : 0,
      h1Pre: new Float32Array(H),
      h1: new Float32Array(H),
      h2Pre: new Float32Array(H),
      h2: new Float32Array(H),
      nzIdx: new Int32Array(NEURAL_OBS_DIM),
      nzVal: new Float32Array(NEURAL_OBS_DIM),
    };
  }

  PACKED_CACHE.set(model, packed);
  return packed;
}

function silu(x: number): number {
  return x / (1 + Math.exp(-x));
}

function layerNormSiluPacked(
  x: Float32Array | Float64Array,
  lnW: Float32Array | Float64Array,
  lnB: Float32Array | Float64Array,
  out: Float32Array | Float64Array
): void {
  const n = x.length;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += x[i];
  mean /= n;

  let variance = 0;
  for (let i = 0; i < n; i++) {
    const d = x[i] - mean;
    variance += d * d;
  }
  variance /= n;
  const invStd = 1 / Math.sqrt(variance + 1e-5);

  for (let i = 0; i < n; i++) {
    const norm = (x[i] - mean) * invStd * lnW[i] + lnB[i];
    out[i] = silu(norm);
  }
}

/** Sparse input-driven conv0: skips ~92% zero board/hand inputs and writes contiguously into [108, outCh], then transposes+SiLU into [outCh, 108]. */
function conv0SparseSilu(
  obs: Float32Array,
  inCh: number,
  outCh: number,
  weightScatter: Float64Array,
  bias: Float64Array,
  tmpT: Float64Array,
  out: Float64Array
): void {
  for (let i = 0; i < NUM_TILES; i++) {
    const base = i * outCh;
    for (let oc = 0; oc < outCh; oc++) {
      tmpT[base + oc] = bias[oc];
    }
  }

  for (let ic = 0; ic < inCh; ic++) {
    const inBase = ic * NUM_TILES;
    const wIcBase = ic * 9 * outCh;
    for (let iy = 0; iy < BOARD_ROWS; iy++) {
      const inRow = inBase + iy * BOARD_COLS;
      for (let ix = 0; ix < BOARD_COLS; ix++) {
        const v = obs[inRow + ix];
        if (v === 0) continue;
        const isOne = v === 1;
        for (let ky = 0; ky < 3; ky++) {
          const oy = iy + 1 - ky;
          if (oy < 0 || oy >= BOARD_ROWS) continue;
          const oyBase = oy * BOARD_COLS;
          const wKyBase = wIcBase + ky * 3 * outCh;
          for (let kx = 0; kx < 3; kx++) {
            const ox = ix + 1 - kx;
            if (ox < 0 || ox >= BOARD_COLS) continue;
            const tBase = (oyBase + ox) * outCh;
            const wBase = wKyBase + kx * outCh;
            if (isOne) {
              for (let oc = 0; oc < outCh; oc++) {
                tmpT[tBase + oc] += weightScatter[wBase + oc];
              }
            } else {
              for (let oc = 0; oc < outCh; oc++) {
                tmpT[tBase + oc] += v * weightScatter[wBase + oc];
              }
            }
          }
        }
      }
    }
  }

  for (let oc = 0; oc < outCh; oc++) {
    const outBase = oc * NUM_TILES;
    for (let i = 0; i < NUM_TILES; i++) {
      out[outBase + i] = silu(tmpT[i * outCh + oc]);
    }
  }
}

/** Zero-branch 3x3 pad=1 convolution using pre-zeroed 11x14 padded planes and 12-column register accumulation. */
function conv3x3Pad1Fast(
  input: Float64Array,
  pad: Float64Array,
  inCh: number,
  outCh: number,
  weight: Float64Array,
  bias: Float64Array,
  out: Float64Array
): void {
  // Pack interior [inCh, 9, 12] -> pad[inCh, 11, 14] (border remains 0)
  for (let c = 0; c < inCh; c++) {
    const sb = c * NUM_TILES;
    const pb = c * PAD_PLANE;
    for (let y = 0; y < BOARD_ROWS; y++) {
      const sy = sb + y * BOARD_COLS;
      const py = pb + (y + 1) * PAD_COLS + 1;
      pad[py] = input[sy];
      pad[py + 1] = input[sy + 1];
      pad[py + 2] = input[sy + 2];
      pad[py + 3] = input[sy + 3];
      pad[py + 4] = input[sy + 4];
      pad[py + 5] = input[sy + 5];
      pad[py + 6] = input[sy + 6];
      pad[py + 7] = input[sy + 7];
      pad[py + 8] = input[sy + 8];
      pad[py + 9] = input[sy + 9];
      pad[py + 10] = input[sy + 10];
      pad[py + 11] = input[sy + 11];
    }
  }

  const ocStride = inCh * 9;
  for (let oc = 0; oc < outCh; oc++) {
    const outBase = oc * NUM_TILES;
    const bv = bias[oc];
    const wOcBase = oc * ocStride;
    for (let y = 0; y < BOARD_ROWS; y++) {
      let o0 = bv;
      let o1 = bv;
      let o2 = bv;
      let o3 = bv;
      let o4 = bv;
      let o5 = bv;
      let o6 = bv;
      let o7 = bv;
      let o8 = bv;
      let o9 = bv;
      let o10 = bv;
      let o11 = bv;
      const pyOff = y * PAD_COLS;
      for (let ic = 0; ic < inCh; ic++) {
        const wIcBase = wOcBase + ic * 9;
        let p = ic * PAD_PLANE + pyOff;
        for (let ky = 0; ky < 3; ky++) {
          const wRow = wIcBase + ky * 3;
          const w0 = weight[wRow];
          const w1 = weight[wRow + 1];
          const w2 = weight[wRow + 2];
          const a0 = pad[p];
          const a1 = pad[p + 1];
          const a2 = pad[p + 2];
          const a3 = pad[p + 3];
          const a4 = pad[p + 4];
          const a5 = pad[p + 5];
          const a6 = pad[p + 6];
          const a7 = pad[p + 7];
          const a8 = pad[p + 8];
          const a9 = pad[p + 9];
          const a10 = pad[p + 10];
          const a11 = pad[p + 11];
          const a12 = pad[p + 12];
          const a13 = pad[p + 13];
          o0 += w0 * a0 + w1 * a1 + w2 * a2;
          o1 += w0 * a1 + w1 * a2 + w2 * a3;
          o2 += w0 * a2 + w1 * a3 + w2 * a4;
          o3 += w0 * a3 + w1 * a4 + w2 * a5;
          o4 += w0 * a4 + w1 * a5 + w2 * a6;
          o5 += w0 * a5 + w1 * a6 + w2 * a7;
          o6 += w0 * a6 + w1 * a7 + w2 * a8;
          o7 += w0 * a7 + w1 * a8 + w2 * a9;
          o8 += w0 * a8 + w1 * a9 + w2 * a10;
          o9 += w0 * a9 + w1 * a10 + w2 * a11;
          o10 += w0 * a10 + w1 * a11 + w2 * a12;
          o11 += w0 * a11 + w1 * a12 + w2 * a13;
          p += PAD_COLS;
        }
      }
      const yo = outBase + y * BOARD_COLS;
      out[yo] = o0;
      out[yo + 1] = o1;
      out[yo + 2] = o2;
      out[yo + 3] = o3;
      out[yo + 4] = o4;
      out[yo + 5] = o5;
      out[yo + 6] = o6;
      out[yo + 7] = o7;
      out[yo + 8] = o8;
      out[yo + 9] = o9;
      out[yo + 10] = o10;
      out[yo + 11] = o11;
    }
  }
}

function conv1x1F64(
  input: Float64Array,
  inCh: number,
  outCh: number,
  weight: Float64Array,
  bias: Float64Array | number,
  out: Float64Array,
  outOffset = 0
): void {
  for (let oc = 0; oc < outCh; oc++) {
    const outBase = outOffset + oc * NUM_TILES;
    const bVal = typeof bias === 'number' ? bias : bias[oc];
    for (let i = 0; i < NUM_TILES; i++) out[outBase + i] = bVal;

    const wOcBase = oc * inCh;
    for (let ic = 0; ic < inCh; ic++) {
      const wVal = weight[wOcBase + ic];
      const inBase = ic * NUM_TILES;
      for (let i = 0; i < NUM_TILES; i++) {
        out[outBase + i] += wVal * input[inBase + i];
      }
    }
  }
}

function runTrunkV1(p: PackedV1Model, obs: Float32Array): Float32Array {
  const H = p.hidden;
  const nzIdx = p.nzIdx;
  const nzVal = p.nzVal;
  let nzCount = 0;
  for (let i = 0; i < NEURAL_OBS_DIM; i++) {
    const v = obs[i];
    if (v !== 0) {
      nzIdx[nzCount] = i;
      nzVal[nzCount] = v;
      nzCount += 1;
    }
  }

  const { fc1W, fc1B, h1Pre, h1, fc2W, fc2B, h2Pre, h2 } = p;
  for (let j = 0; j < H; j++) {
    const rowOff = j * NEURAL_OBS_DIM;
    let sum = fc1B[j];
    for (let k = 0; k < nzCount; k++) {
      sum += fc1W[rowOff + nzIdx[k]] * nzVal[k];
    }
    h1Pre[j] = sum;
  }
  layerNormSiluPacked(h1Pre, p.ln1W, p.ln1B, h1);

  for (let j = 0; j < H; j++) {
    const rowOff = j * H;
    let sum = fc2B[j];
    for (let i = 0; i < H; i++) sum += fc2W[rowOff + i] * h1[i];
    h2Pre[j] = sum;
  }
  layerNormSiluPacked(h2Pre, p.ln2W, p.ln2B, h2);
  return h2;
}

function runTrunkV2(p: PackedV2Model, obs: Float32Array, needSpi: boolean): Float64Array {
  const C = p.cnnChannels;
  const P = p.projChannels;
  const H = p.hidden;
  const { conv0T, padBuf, x0, r1, r2, fc1InBuf, h1Pre, h1, h2Pre, h2 } = p;
  const spLen = C * NUM_TILES;

  // conv0 -> silu (sparse scatter)
  conv0SparseSilu(obs, OBS_V2_SPATIAL_CH, C, p.conv0W, p.conv0B, conv0T, x0);

  // Residual block: silu(res2(silu(res1(x0))) + x0)
  conv3x3Pad1Fast(x0, padBuf, C, C, p.res1W, p.res1B, r1);
  for (let i = 0; i < spLen; i++) r1[i] = silu(r1[i]);
  conv3x3Pad1Fast(r1, padBuf, C, C, p.res2W, p.res2B, r2);
  for (let i = 0; i < spLen; i++) x0[i] = silu(r2[i] + x0[i]);

  // 1x1 projection directly into fc1InBuf[0 .. P*108-1]
  conv1x1F64(x0, C, P, p.projW, p.projB, fc1InBuf, 0);
  if (needSpi) {
    conv1x1F64(x0, C, 1, p.spiW, p.spiB, p.spiOut, 0);
  }

  // Copy 234 tabular features right after spatial projection
  const projDim = P * NUM_TILES;
  for (let i = 0; i < OBS_V2_TAB_DIM; i++) {
    fc1InBuf[projDim + i] = obs[OBS_V2_SPATIAL_DIM + i];
  }

  // fc1 -> ln1 -> silu (4-way unrolled)
  const fc1In = p.fc1In;
  const { fc1W, fc1B, fc2W, fc2B } = p;
  for (let j = 0; j < H; j++) {
    const rowOff = j * fc1In;
    let s0 = fc1B[j];
    let s1 = 0;
    let s2 = 0;
    let s3 = 0;
    let i = 0;
    for (; i + 3 < fc1In; i += 4) {
      s0 += fc1W[rowOff + i] * fc1InBuf[i];
      s1 += fc1W[rowOff + i + 1] * fc1InBuf[i + 1];
      s2 += fc1W[rowOff + i + 2] * fc1InBuf[i + 2];
      s3 += fc1W[rowOff + i + 3] * fc1InBuf[i + 3];
    }
    for (; i < fc1In; i++) s0 += fc1W[rowOff + i] * fc1InBuf[i];
    h1Pre[j] = s0 + s1 + s2 + s3;
  }
  layerNormSiluPacked(h1Pre, p.ln1W, p.ln1B, h1);

  // Residual MLP block: h1 + silu(ln2(fc2(h1))) (4-way unrolled)
  for (let j = 0; j < H; j++) {
    const rowOff = j * H;
    let s0 = fc2B[j];
    let s1 = 0;
    let s2 = 0;
    let s3 = 0;
    let i = 0;
    for (; i + 3 < H; i += 4) {
      s0 += fc2W[rowOff + i] * h1[i];
      s1 += fc2W[rowOff + i + 1] * h1[i + 1];
      s2 += fc2W[rowOff + i + 2] * h1[i + 2];
      s3 += fc2W[rowOff + i + 3] * h1[i + 3];
    }
    for (; i < H; i++) s0 += fc2W[rowOff + i] * h1[i];
    h2Pre[j] = s0 + s1 + s2 + s3;
  }
  layerNormSiluPacked(h2Pre, p.ln2W, p.ln2B, h2);
  for (let i = 0; i < H; i++) h2[i] += h1[i];

  return h2;
}

export function forwardPolicyAndValue(
  model: NeuralModelWeights,
  obs: Float32Array
): { logits: Float32Array; value: number } {
  const p = getPackedModel(model);
  const H = p.hidden;
  const h2 = p.kind === 'v2' ? runTrunkV2(p, obs, true) : runTrunkV1(p, obs);

  const logits = new Float32Array(NEURAL_ACTION_DIM);
  const { piW, piB } = p;
  for (let a = 0; a < NEURAL_ACTION_DIM; a++) {
    const rowOff = a * H;
    let sum = piB[a];
    for (let i = 0; i < H; i++) sum += piW[rowOff + i] * h2[i];
    logits[a] = sum;
  }
  if (p.kind === 'v2') {
    const spiOut = p.spiOut;
    for (let i = 0; i < NUM_TILES; i++) {
      logits[i] += spiOut[i];
    }
  }

  let value = 0;
  if (p.vW) {
    let sum = p.vB;
    const vW = p.vW;
    for (let i = 0; i < H; i++) sum += vW[i] * h2[i];
    value = sum;
  }
  return { logits, value };
}

export function forwardPolicyLogits(model: NeuralModelWeights, obs: Float32Array): Float32Array {
  return forwardPolicyAndValue(model, obs).logits;
}

export function forwardValueOnly(model: NeuralModelWeights, obs: Float32Array): number {
  const p = getPackedModel(model);
  if (!p.vW) return 0;
  const H = p.hidden;
  const h2 = p.kind === 'v2' ? runTrunkV2(p, obs, false) : runTrunkV1(p, obs);
  const vW = p.vW;
  let sum = p.vB;
  for (let i = 0; i < H; i++) sum += vW[i] * h2[i];
  return sum;
}

export function evaluateNeuralValue(
  model: NeuralModelWeights,
  state: GameState,
  viewerIdx: number
): number {
  if (!hasNeuralValueHead(model)) return 0;
  const obs = encodeObservationForModel(model, state, viewerIdx);
  return forwardValueOnly(model, obs);
}

function clampFloat(x: number, lo: number, hi: number): number {
  if (x < lo) return lo;
  if (x > hi) return hi;
  return x;
}

/**
 * Mirrors get_eff_shareholder_rank_code in rl/acquire_core.h:
 *   0 = none, 1 = sole majority, 2 = sole minority, 3 = tied majority, 4 = tied minority
 */
function getEffShareholderRankCode(effShares: number[], numPlayers: number, targetP: number): number {
  const mySh = effShares[targetP];
  if (mySh <= 0) return 0;
  let maxSh = 0;
  for (let p = 0; p < numPlayers; p++) {
    if (effShares[p] > maxSh) maxSh = effShares[p];
  }
  if (mySh === maxSh) {
    let cnt = 0;
    for (let p = 0; p < numPlayers; p++) {
      if (effShares[p] === maxSh) cnt += 1;
    }
    return cnt > 1 ? 3 : 1;
  }
  let firstCnt = 0;
  let secondMax = 0;
  for (let p = 0; p < numPlayers; p++) {
    const sh = effShares[p];
    if (sh === maxSh) firstCnt += 1;
    else if (sh > secondMax) secondMax = sh;
  }
  if (firstCnt > 1 || mySh !== secondMax) return 0;
  let secCnt = 0;
  for (let p = 0; p < numPlayers; p++) {
    if (effShares[p] === secondMax) secCnt += 1;
  }
  return secCnt > 1 ? 4 : 2;
}

const PHASE_INDEX: Record<GameState['phase'], number> = {
  PLACE_TILE: 0,
  FOUND_CHAIN: 1,
  CHOOSE_SURVIVOR: 2,
  CHOOSE_NEXT_DEFUNCT: 3,
  RESOLVE_MERGER: 4,
  BUY_SHARES: 5,
  GAME_OVER: -1,
};

function writeGlobalContext(
  out: Float32Array,
  offset: number,
  state: GameState,
  sizesRec: Record<ChainId, number>,
  pending: PendingMicroState
): void {
  const numPlayers = state.players.length;
  const pi = PHASE_INDEX[state.phase];
  if (pi >= 0) out[offset + pi] = 1;

  out[offset + 6] = Math.min(1.5, state.turnNumber / 80);
  out[offset + 7] = (state.bagCount ?? state.bag.length) / 108;
  out[offset + 8] = (numPlayers - 3) / 3;
  out[offset + 9] = state.canDeclareEndGame ? 1 : 0;
  out[offset + 10] = state.swappedDeadTilesThisTurn ? 1 : 0;
  out[offset + 11] =
    state.phase === 'BUY_SHARES' ? (MAX_SHARES_PER_TURN - pending.tempBoughtTotal) / 3 : 0;

  if (state.merger && state.merger.survivorId) {
    const survIdx = CHAIN_INDEX_MAP[state.merger.survivorId];
    out[offset + 12] = (survIdx + 1) / 7;
    out[offset + 13 + survIdx] = 1;
  }
  if (state.merger && state.merger.currentDefunctId) {
    const defIdx = CHAIN_INDEX_MAP[state.merger.currentDefunctId];
    out[offset + 20] = (defIdx + 1) / 7;
    out[offset + 21] = state.merger.currentDefunctPrice / 1200;
    if (state.merger.survivorId) {
      const survId = state.merger.survivorId;
      out[offset + 22] = getSharePrice(survId, sizesRec[survId]) / 1200;
      const survBankLeft = state.bankShares[survId] - pending.mergerPendingTrade / 2;
      const maxPairs = Math.min(Math.floor(pending.mergerPendingRemaining / 2), survBankLeft);
      out[offset + 24] = Math.max(0, maxPairs) / 12;
    }
    out[offset + 23] = pending.mergerPendingRemaining / 25;
  }
  out[offset + 25] = (state.merger?.defunctQueue.length ?? 0) / 3;
  out[offset + 26] =
    state.endGameReason === 'chain-41' ? 1 : state.endGameReason === 'all-safe' ? 0.5 : 0;
}

/** Fast neighbor-based classifier matching rl/acquire_core.h classify_tile without re-scanning the board. */
function classifyCellFast(
  cells: Uint8Array,
  sizes: number[],
  tid: number
): { status: number; chainId: number; adjMask: number } {
  // status: 0=normal, 1=found, 2=grow, 3=merge, 4=dead, 5=blocked
  const row = (tid / BOARD_COLS) | 0;
  const col = tid - row * BOARD_COLS;
  let hasUninc = false;
  let adjMask = 0;

  const inspect = (nTid: number) => {
    const v = cells[nTid];
    if (v === 1) hasUninc = true;
    else if (v >= 2) adjMask |= 1 << (v - 2);
  };
  if (row > 0) inspect(tid - BOARD_COLS);
  if (row + 1 < BOARD_ROWS) inspect(tid + BOARD_COLS);
  if (col > 0) inspect(tid - 1);
  if (col + 1 < BOARD_COLS) inspect(tid + 1);

  let adjCount = 0;
  let safeCount = 0;
  let singleChain = -1;
  for (let c = 0; c < 7; c++) {
    if (adjMask & (1 << c)) {
      adjCount += 1;
      singleChain = c;
      if (sizes[c] >= SAFE_CHAIN_SIZE) safeCount += 1;
    }
  }

  if (adjCount >= 2) {
    if (safeCount >= 2) return { status: 4, chainId: -1, adjMask };
    return { status: 3, chainId: -1, adjMask };
  }
  if (adjCount === 1) {
    return { status: 2, chainId: singleChain, adjMask };
  }
  if (hasUninc) {
    for (let c = 0; c < 7; c++) {
      if (sizes[c] === 0) return { status: 1, chainId: -1, adjMask };
    }
    return { status: 5, chainId: -1, adjMask };
  }
  return { status: 0, chainId: -1, adjMask };
}

export function encodeObservationForNeural(
  state: GameState,
  viewerIdx: number,
  pending: PendingMicroState = createEmptyPending()
): Float32Array {
  const out = new Float32Array(NEURAL_OBS_DIM);
  const numPlayers = state.players.length;
  const viewer = state.players[viewerIdx];
  if (!viewer) return out;

  const sizesRec = getChainSizes(state.board);
  const sizes = CHAIN_IDS.map((id) => sizesRec[id]);

  // 1. Board one-hot [0..971]
  for (let i = 0; i < ALL_TILES.length; i++) {
    const cell = state.board[ALL_TILES[i]];
    let ch = 0;
    if (cell.kind === 'unincorporated') ch = 1;
    else if (cell.kind === 'chain') ch = 2 + CHAIN_INDEX_MAP[cell.chainId];
    out[OBS_BOARD_OFFSET + i * 9 + ch] = 1;
  }

  // 2. Viewer hand [972..1079]
  for (const tileId of viewer.tiles) {
    const tid = TILE_INDEX_MAP.get(tileId);
    if (tid !== undefined) out[OBS_HAND_OFFSET + tid] = 1;
  }

  // 3. Chain summaries [1080..1142]
  const isBuy = state.phase === 'BUY_SHARES';
  for (let c = 0; c < 7; c++) {
    const cid = CHAIN_IDS[c];
    const off = OBS_CHAIN_OFFSET + c * 9;
    const sz = sizes[c];
    const price = getSharePrice(cid, sz);
    let maxOpp = 0;
    for (let p = 0; p < numPlayers; p++) {
      if (p !== viewerIdx && state.players[p].shares[cid] > maxOpp) {
        maxOpp = state.players[p].shares[cid];
      }
    }
    const bankLeft = state.bankShares[cid] - (isBuy ? pending.tempBought[c] : 0);
    const mySh = viewer.shares[cid] + (isBuy ? pending.tempBought[c] : 0);

    out[off + 0] = sz > 0 ? 1 : 0;
    out[off + 1] = sz / 41;
    out[off + 2] = price / 1200;
    out[off + 3] = bankLeft / 25;
    out[off + 4] = sz >= SAFE_CHAIN_SIZE ? 1 : 0;
    out[off + 5] = CHAIN_TIER_NUM[c] / 3;
    out[off + 6] = mySh / 25;
    out[off + 7] = maxOpp / 25;
    out[off + 8] = (isBuy ? pending.tempBought[c] : 0) / 3;
  }

  // 4. Egocentric players [1143..1220]
  for (let rel = 0; rel < numPlayers; rel++) {
    const pIdx = (viewerIdx + rel) % numPlayers;
    const pl = state.players[pIdx];
    const off = OBS_PLAYER_OFFSET + rel * 13;
    const effCash = pl.cash - (rel === 0 && isBuy ? pending.tempBoughtCost : 0);
    const nw = estimatePlayerNetWorth(state, pl);
    let totalSh = 0;
    for (const cid of CHAIN_IDS) totalSh += pl.shares[cid];
    const tileCount = pl.tileCount ?? pl.tiles.length;

    out[off + 0] = 1;
    out[off + 1] = pIdx === state.currentPlayerIndex ? 1 : 0;
    out[off + 2] = effCash / 20000;
    out[off + 3] = nw / 30000;
    out[off + 4] = tileCount / 6;
    out[off + 5] = totalSh / 50;
    for (let c = 0; c < 7; c++) {
      const cid = CHAIN_IDS[c];
      const sh = pl.shares[cid] + (rel === 0 && isBuy ? pending.tempBought[c] : 0);
      out[off + 6 + c] = sh / 25;
    }
  }

  // 5. Global & phase context [1221..1247]
  writeGlobalContext(out, OBS_GLOBAL_OFFSET, state, sizesRec, pending);
  return out;
}

/**
 * V2 spatial + tactical encoder (1962 floats).
 * Must remain float-for-float identical to encode_observation_v2 in rl/acquire_core.h.
 */
export function encodeObservationV2ForNeural(
  state: GameState,
  viewerIdx: number,
  pending: PendingMicroState = createEmptyPending()
): Float32Array {
  const out = new Float32Array(NEURAL_OBS_V2_DIM);
  const numPlayers = state.players.length;
  const viewer = state.players[viewerIdx];
  if (!viewer) return out;

  const sizesRec = getChainSizes(state.board);
  const sizes = CHAIN_IDS.map((id) => sizesRec[id]);
  const cells = new Uint8Array(NUM_TILES);

  for (let i = 0; i < NUM_TILES; i++) {
    const cell = state.board[ALL_TILES[i]];
    let v = 0;
    if (cell.kind === 'unincorporated') v = 1;
    else if (cell.kind === 'chain') v = 2 + CHAIN_INDEX_MAP[cell.chainId];
    cells[i] = v;
  }

  // 1. Spatial planes [16, 9, 12] channel-major
  for (let i = 0; i < NUM_TILES; i++) {
    const cell = cells[i];
    if (cell < 9) {
      out[cell * NUM_TILES + i] = 1;
    }
    if (cell >= 2 && cell < 9) {
      if (sizes[cell - 2] >= SAFE_CHAIN_SIZE) {
        out[14 * NUM_TILES + i] = 1;
      }
    } else if (cell === 0) {
      if (classifyCellFast(cells, sizes, i).status === 3) {
        out[15 * NUM_TILES + i] = 1;
      }
    }
  }

  // Hand planes (ch 9..13) and tactical chain touch mask
  let handChainMask = 0;
  for (const tileId of viewer.tiles) {
    const tid = TILE_INDEX_MAP.get(tileId);
    if (tid === undefined) continue;
    out[9 * NUM_TILES + tid] = 1;
    const info = classifyCellFast(cells, sizes, tid);
    if (info.status === 1) {
      out[10 * NUM_TILES + tid] = 1;
    } else if (info.status === 2) {
      out[11 * NUM_TILES + tid] = 1;
      handChainMask |= 1 << info.chainId;
    } else if (info.status === 3) {
      out[12 * NUM_TILES + tid] = 1;
      handChainMask |= info.adjMask;
    } else if (info.status === 4 || info.status === 5) {
      out[13 * NUM_TILES + tid] = 1;
    }
  }

  // 2. Chain tactical summaries [1728..1839] (7 * 16)
  const isBuy = state.phase === 'BUY_SHARES';
  let activeChains = 0;
  let safeChains = 0;
  const effShares = new Array<number>(numPlayers);

  for (let c = 0; c < 7; c++) {
    const cid = CHAIN_IDS[c];
    const off = OBS_V2_CHAIN_OFFSET + c * OBS_V2_CHAIN_STRIDE;
    const sz = sizes[c];
    if (sz > 0) activeChains += 1;
    if (sz >= SAFE_CHAIN_SIZE) safeChains += 1;
    const price = getSharePrice(cid, sz);
    let maxOpp = 0;
    for (let p = 0; p < numPlayers; p++) {
      const sh = state.players[p].shares[cid] + (p === viewerIdx && isBuy ? pending.tempBought[c] : 0);
      effShares[p] = sh;
      if (p !== viewerIdx && sh > maxOpp) maxOpp = sh;
    }
    const mySh = effShares[viewerIdx];
    const bankLeft = state.bankShares[cid] - (isBuy ? pending.tempBought[c] : 0);
    const rankCode = getEffShareholderRankCode(effShares, numPlayers, viewerIdx);

    out[off + 0] = sz > 0 ? 1 : 0;
    out[off + 1] = sz / 41;
    out[off + 2] = price / 1200;
    out[off + 3] = bankLeft / 25;
    out[off + 4] = sz >= SAFE_CHAIN_SIZE ? 1 : 0;
    out[off + 5] = CHAIN_TIER_NUM[c] / 3;
    out[off + 6] = mySh / 25;
    out[off + 7] = maxOpp / 25;
    out[off + 8] = (isBuy ? pending.tempBought[c] : 0) / 3;
    out[off + 9] = rankCode === 1 ? 1 : 0;
    out[off + 10] = rankCode === 3 ? 1 : 0;
    out[off + 11] = rankCode === 2 ? 1 : 0;
    out[off + 12] = rankCode === 4 ? 1 : 0;
    out[off + 13] = clampFloat((maxOpp - mySh) / 10, -1, 1);
    out[off + 14] = handChainMask & (1 << c) ? 1 : 0;
    out[off + 15] = sz > 0 ? clampFloat((price * 10) / 12000, 0, 1) : 0;
  }

  // Precompute player net worth (single pass per active chain) & effective cash
  const nwArr = new Array<number>(numPlayers);
  const effCashArr = new Array<number>(numPlayers);
  let maxTableCash = 0;
  for (let p = 0; p < numPlayers; p++) {
    const pl = state.players[p];
    nwArr[p] = pl.cash;
    const ec = pl.cash - (p === viewerIdx && isBuy ? pending.tempBoughtCost : 0);
    effCashArr[p] = ec;
    if (p === 0 || ec > maxTableCash) maxTableCash = ec;
  }
  for (let c = 0; c < 7; c++) {
    const sz = sizes[c];
    if (sz <= 0) continue;
    const cid = CHAIN_IDS[c];
    const price = getSharePrice(cid, sz);
    for (let p = 0; p < numPlayers; p++) {
      const sh = state.players[p].shares[cid];
      if (sh > 0) nwArr[p] += sh * price;
    }
    const payout = calculateChainPayouts(state.players, cid, sz);
    for (const line of payout.payouts) {
      for (let p = 0; p < numPlayers; p++) {
        if (state.players[p].id === line.playerId) {
          nwArr[p] += line.amount;
          break;
        }
      }
    }
  }
  const viewerNw = nwArr[viewerIdx];
  let bestOppNw = viewerNw;
  let hasOpp = false;
  let viewerNwRank = 0;
  for (let p = 0; p < numPlayers; p++) {
    if (p === viewerIdx) continue;
    if (!hasOpp || nwArr[p] > bestOppNw) {
      bestOppNw = nwArr[p];
      hasOpp = true;
    }
    if (nwArr[p] > viewerNw) viewerNwRank += 1;
  }

  // 3. Egocentric players [1840..1929] (6 * 15)
  for (let rel = 0; rel < numPlayers; rel++) {
    const pIdx = (viewerIdx + rel) % numPlayers;
    const pl = state.players[pIdx];
    const off = OBS_V2_PLAYER_OFFSET + rel * OBS_V2_PLAYER_STRIDE;
    const effCash = effCashArr[pIdx];
    const nw = nwArr[pIdx];
    let totalSh = 0;
    for (const cid of CHAIN_IDS) totalSh += pl.shares[cid];
    const tileCount = pl.tileCount ?? pl.tiles.length;

    out[off + 0] = 1;
    out[off + 1] = pIdx === state.currentPlayerIndex ? 1 : 0;
    out[off + 2] = effCash / 20000;
    out[off + 3] = nw / 30000;
    out[off + 4] = clampFloat((nw - viewerNw) / 20000, -1.5, 1.5);
    out[off + 5] = clampFloat((effCash - maxTableCash) / 15000, -1.5, 0);
    out[off + 6] = tileCount / 6;
    out[off + 7] = totalSh / 50;
    for (let c = 0; c < 7; c++) {
      const cid = CHAIN_IDS[c];
      const sh = pl.shares[cid] + (rel === 0 && isBuy ? pending.tempBought[c] : 0);
      out[off + 8 + c] = sh / 25;
    }
  }

  // 4. Global & phase context [1930..1961] (32)
  writeGlobalContext(out, OBS_V2_GLOBAL_OFFSET, state, sizesRec, pending);
  out[OBS_V2_GLOBAL_OFFSET + 27] = activeChains / 7;
  out[OBS_V2_GLOBAL_OFFSET + 28] = safeChains / 7;
  out[OBS_V2_GLOBAL_OFFSET + 29] = viewerNwRank / Math.max(1, numPlayers - 1);
  out[OBS_V2_GLOBAL_OFFSET + 30] = clampFloat((viewerNw - bestOppNw) / 20000, -1.5, 1.5);
  out[OBS_V2_GLOBAL_OFFSET + 31] = state.canDeclareEndGame && viewerNw > bestOppNw ? 1 : 0;

  return out;
}

export function encodeObservationForModel(
  model: NeuralModelWeights,
  state: GameState,
  viewerIdx: number,
  pending: PendingMicroState = createEmptyPending()
): Float32Array {
  return model.format === 'acquire_ppo_cnn_v2'
    ? encodeObservationV2ForNeural(state, viewerIdx, pending)
    : encodeObservationForNeural(state, viewerIdx, pending);
}

export function getActionMaskForNeural(
  state: GameState,
  actorIdx: number,
  pending: PendingMicroState = createEmptyPending()
): Uint8Array {
  const mask = new Uint8Array(NEURAL_ACTION_DIM);
  const actor = state.players[actorIdx];
  if (!actor || state.phase === 'GAME_OVER') return mask;

  const sizesRec = getChainSizes(state.board);
  const bagRemaining = state.bagCount ?? state.bag.length;

  switch (state.phase) {
    case 'PLACE_TILE': {
      let playable = 0;
      let deadCount = 0;
      for (const tileId of actor.tiles) {
        const cls = classifyTile(state.board, tileId);
        if (cls.status === 'dead') {
          deadCount += 1;
        } else if (cls.status !== 'blocked') {
          const tid = TILE_INDEX_MAP.get(tileId);
          if (tid !== undefined) {
            mask[ACT_PLACE_OFFSET + tid] = 1;
            playable += 1;
          }
        }
      }
      if (deadCount > 0 && !state.swappedDeadTilesThisTurn && bagRemaining > 0) {
        mask[ACT_SWAP_DEAD] = 1;
      }
      if (playable === 0) {
        mask[ACT_SKIP_PLACE] = 1;
      }
      break;
    }
    case 'FOUND_CHAIN': {
      for (let c = 0; c < 7; c++) {
        if (sizesRec[CHAIN_IDS[c]] === 0) mask[ACT_CHAIN_OFFSET + c] = 1;
      }
      break;
    }
    case 'CHOOSE_SURVIVOR': {
      for (const cid of state.merger?.survivorCandidates ?? []) {
        mask[ACT_CHAIN_OFFSET + CHAIN_INDEX_MAP[cid]] = 1;
      }
      break;
    }
    case 'CHOOSE_NEXT_DEFUNCT': {
      for (const cid of state.merger?.defunctTieCandidates ?? []) {
        mask[ACT_CHAIN_OFFSET + CHAIN_INDEX_MAP[cid]] = 1;
      }
      break;
    }
    case 'RESOLVE_MERGER': {
      const survId = state.merger?.survivorId;
      if (!survId) break;
      const survBankLeft = state.bankShares[survId] - pending.mergerPendingTrade / 2;
      mask[ACT_MERGER_HOLD_ALL] = 1;
      if (pending.mergerPendingRemaining >= 1) {
        mask[ACT_MERGER_SELL_ONE] = 1;
        mask[ACT_MERGER_SELL_ALL] = 1;
      }
      if (pending.mergerPendingRemaining >= 2 && survBankLeft >= 1) {
        mask[ACT_MERGER_TRADE_PAIR] = 1;
        mask[ACT_MERGER_TRADE_MAX] = 1;
      }
      break;
    }
    case 'BUY_SHARES': {
      const effCash = actor.cash - pending.tempBoughtCost;
      if (pending.tempBoughtTotal < MAX_SHARES_PER_TURN) {
        for (let c = 0; c < 7; c++) {
          const cid = CHAIN_IDS[c];
          if (sizesRec[cid] > 0 && state.bankShares[cid] > pending.tempBought[c]) {
            const price = getSharePrice(cid, sizesRec[cid]);
            if (price > 0 && price <= effCash) {
              mask[ACT_BUY_OFFSET + c] = 1;
            }
          }
        }
      }
      mask[ACT_FINISH_BUY] = 1;
      if (state.canDeclareEndGame && state.endGameReason) {
        mask[ACT_FINISH_BUY_END] = 1;
      }
      break;
    }
  }
  return mask;
}

function pickBestMaskedAction(logits: Float32Array, mask: Uint8Array): number {
  let bestAct = -1;
  let bestScore = -Infinity;
  for (let a = 0; a < NEURAL_ACTION_DIM; a++) {
    if (!mask[a]) continue;
    if (logits[a] > bestScore) {
      bestScore = logits[a];
      bestAct = a;
    }
  }
  return bestAct;
}

export function chooseNeuralAction(
  state: GameState,
  model: NeuralModelWeights
): GameAction | null {
  const activeId = getActiveDecisionPlayerId(state);
  if (!activeId) return null;
  const actorIdx = state.players.findIndex((p) => p.id === activeId);
  if (actorIdx < 0) return null;
  const actor = state.players[actorIdx];

  const pending = createEmptyPending();

  if (state.phase === 'BUY_SHARES') {
    const sizesRec = getChainSizes(state.board);
    let declareEnd = false;
    for (let step = 0; step < 5; step++) {
      const obs = encodeObservationForModel(model, state, actorIdx, pending);
      const mask = getActionMaskForNeural(state, actorIdx, pending);
      const act = pickBestMaskedAction(forwardPolicyLogits(model, obs), mask);
      if (act === ACT_FINISH_BUY_END) {
        declareEnd = true;
        break;
      }
      if (act === ACT_FINISH_BUY || act < ACT_BUY_OFFSET || act >= ACT_BUY_OFFSET + 7) {
        break;
      }
      const c = act - ACT_BUY_OFFSET;
      const cid = CHAIN_IDS[c];
      const price = getSharePrice(cid, sizesRec[cid]);
      pending.tempBought[c] += 1;
      pending.tempBoughtTotal += 1;
      pending.tempBoughtCost += price;
      if (pending.tempBoughtTotal >= MAX_SHARES_PER_TURN && !state.canDeclareEndGame) {
        break;
      }
    }
    const purchases: Partial<Record<ChainId, number>> = {};
    for (let c = 0; c < 7; c++) {
      if (pending.tempBought[c] > 0) purchases[CHAIN_IDS[c]] = pending.tempBought[c];
    }
    return {
      type: 'FINISH_BUY',
      playerId: actor.id,
      purchases,
      declareEndGame: declareEnd,
    };
  }

  if (state.phase === 'RESOLVE_MERGER' && state.merger?.currentDefunctId && state.merger?.survivorId) {
    const defunctId = state.merger.currentDefunctId;
    const survivorId = state.merger.survivorId;
    pending.mergerPendingRemaining = actor.shares[defunctId];
    for (let step = 0; step < 30 && pending.mergerPendingRemaining > 0; step++) {
      const obs = encodeObservationForModel(model, state, actorIdx, pending);
      const mask = getActionMaskForNeural(state, actorIdx, pending);
      const act = pickBestMaskedAction(forwardPolicyLogits(model, obs), mask);
      if (act === ACT_MERGER_HOLD_ALL || act < 0) break;
      if (act === ACT_MERGER_SELL_ONE) {
        pending.mergerPendingSell += 1;
        pending.mergerPendingRemaining -= 1;
      } else if (act === ACT_MERGER_SELL_ALL) {
        pending.mergerPendingSell += pending.mergerPendingRemaining;
        pending.mergerPendingRemaining = 0;
      } else if (act === ACT_MERGER_TRADE_PAIR) {
        pending.mergerPendingTrade += 2;
        pending.mergerPendingRemaining -= 2;
      } else if (act === ACT_MERGER_TRADE_MAX) {
        const survBankLeft = state.bankShares[survivorId] - pending.mergerPendingTrade / 2;
        const maxPairs = Math.min(Math.floor(pending.mergerPendingRemaining / 2), survBankLeft);
        if (maxPairs <= 0) break;
        pending.mergerPendingTrade += maxPairs * 2;
        pending.mergerPendingRemaining -= maxPairs * 2;
      } else {
        break;
      }
    }
    return {
      type: 'RESOLVE_MERGER_SHARES',
      playerId: actor.id,
      decision: { sell: pending.mergerPendingSell, trade: pending.mergerPendingTrade },
    };
  }

  const obs = encodeObservationForModel(model, state, actorIdx, pending);
  const mask = getActionMaskForNeural(state, actorIdx, pending);
  const act = pickBestMaskedAction(forwardPolicyLogits(model, obs), mask);
  if (act < 0) return null;

  if (state.phase === 'PLACE_TILE') {
    if (act === ACT_SWAP_DEAD) return { type: 'SWAP_DEAD_TILES', playerId: actor.id };
    if (act === ACT_SKIP_PLACE) return { type: 'SKIP_PLACEMENT', playerId: actor.id };
    if (act >= ACT_PLACE_OFFSET && act < ACT_PLACE_OFFSET + ALL_TILES.length) {
      return { type: 'PLACE_TILE', playerId: actor.id, tileId: ALL_TILES[act - ACT_PLACE_OFFSET] };
    }
    return null;
  }

  if (act >= ACT_CHAIN_OFFSET && act < ACT_CHAIN_OFFSET + 7) {
    const chainId = CHAIN_IDS[act - ACT_CHAIN_OFFSET];
    if (state.phase === 'FOUND_CHAIN') return { type: 'FOUND_CHAIN', playerId: actor.id, chainId };
    if (state.phase === 'CHOOSE_SURVIVOR') return { type: 'CHOOSE_SURVIVOR', playerId: actor.id, chainId };
    if (state.phase === 'CHOOSE_NEXT_DEFUNCT') return { type: 'CHOOSE_NEXT_DEFUNCT', playerId: actor.id, chainId };
  }

  return null;
}
