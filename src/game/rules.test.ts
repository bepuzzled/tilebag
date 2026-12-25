import assert from 'node:assert/strict';
import test from 'node:test';
import { chooseAIAction } from './ai';
import { createEmptyShares } from './constants';
import { applyAction, createInitialState } from './engine';
import {
  calculateChainPayouts,
  checkEndGameCondition,
  classifyTile,
  getChainSizes,
  getSharePrice,
} from './rules';
import { BoardCellState, PlayerState } from './types';

function emptyBoard(): Record<string, BoardCellState> {
  const b: Record<string, BoardCellState> = {};
  for (const r of ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I']) {
    for (let c = 1; c <= 12; c++) {
      b[`${c}${r}`] = { kind: 'empty' };
    }
  }
  return b;
}

function makePlayer(id: string, name: string, shares: Partial<Record<string, number>> = {}): PlayerState {
  return {
    id,
    name,
    isHuman: false,
    cash: 6000,
    tiles: [],
    shares: { ...createEmptyShares(), ...shares },
    seatIndex: 0,
  };
}

test('share price matrix matches classic Acquire tiers', () => {
  assert.equal(getSharePrice('tower', 2), 200);
  assert.equal(getSharePrice('luxor', 6), 600);
  assert.equal(getSharePrice('american', 11), 800);
  assert.equal(getSharePrice('festival', 25), 900);
  assert.equal(getSharePrice('imperial', 4), 600);
  assert.equal(getSharePrice('continental', 41), 1200);
});

test('tile classification detects found, grow, merge, and dead tiles', () => {
  const board = emptyBoard();
  board['2B'] = { kind: 'unincorporated' };
  assert.equal(classifyTile(board, '2C').status, 'found');

  // Build two safe chains (size 11 each) separated by 5A
  for (let c = 1; c <= 4; c++) {
    board[`${c}A`] = { kind: 'chain', chainId: 'tower' };
    board[`${c}B`] = { kind: 'chain', chainId: 'tower' };
  }
  board['1C'] = { kind: 'chain', chainId: 'tower' };
  board['2C'] = { kind: 'chain', chainId: 'tower' };
  board['3C'] = { kind: 'chain', chainId: 'tower' };

  for (let c = 6; c <= 9; c++) {
    board[`${c}A`] = { kind: 'chain', chainId: 'luxor' };
    board[`${c}B`] = { kind: 'chain', chainId: 'luxor' };
  }
  board['6C'] = { kind: 'chain', chainId: 'luxor' };
  board['7C'] = { kind: 'chain', chainId: 'luxor' };
  board['8C'] = { kind: 'chain', chainId: 'luxor' };

  const mergeAttempt = classifyTile(board, '5A');
  assert.equal(mergeAttempt.status, 'dead');
  assert.equal(checkEndGameCondition(board), 'all-safe');

  // Make Luxor unsafe (10 tiles) -> now 5A is a legal merge with Tower surviving
  board['8C'] = { kind: 'empty' };
  const legalMerge = classifyTile(board, '5A');
  assert.equal(legalMerge.status, 'merge');
  if (legalMerge.status === 'merge') {
    assert.deepEqual(legalMerge.survivorCandidates, ['tower']);
    assert.equal(legalMerge.isTie, false);
  }
});

test('majority and minority payout rules handle sole, normal, and tied splits', () => {
  // Sole shareholder gets majority + minority (15x price)
  const p1 = makePlayer('p1', 'Alice', { tower: 3 });
  const sole = calculateChainPayouts([p1], 'tower', 2); // price 200 -> 2000 + 1000
  assert.equal(sole.payouts.length, 1);
  assert.equal(sole.payouts[0].amount, 3000);
  assert.equal(sole.payouts[0].rank, 'majority-minority');

  // Three-way majority tie splits combined bonus rounded up to nearest $100
  const t1 = makePlayer('p1', 'A', { american: 2 });
  const t2 = makePlayer('p2', 'B', { american: 2 });
  const t3 = makePlayer('p3', 'C', { american: 2 });
  // American size 2 -> price 300 -> combined = 4500 -> /3 = 1500
  const tied = calculateChainPayouts([t1, t2, t3], 'american', 2);
  assert.equal(tied.payouts.length, 3);
  assert.ok(tied.payouts.every((l) => l.amount === 1500));

  // Two-way minority tie splits minority bonus rounded up to nearest $100
  const m1 = makePlayer('p1', 'Maj', { continental: 5 });
  const m2 = makePlayer('p2', 'Min1', { continental: 2 });
  const m3 = makePlayer('p3', 'Min2', { continental: 2 });
  // Continental size 3 -> price 500 -> maj = 5000, min = 2500 -> /2 = 1250 -> rounded up = 1300
  const minTie = calculateChainPayouts([m1, m2, m3], 'continental', 3);
  assert.equal(minTie.payouts.find((p) => p.playerId === 'p1')?.amount, 5000);
  assert.equal(minTie.payouts.find((p) => p.playerId === 'p2')?.amount, 1300);
  assert.equal(minTie.payouts.find((p) => p.playerId === 'p3')?.amount, 1300);
});

test('deterministic setup creates valid hands, cash, and initial board', () => {
  const s1 = createInitialState({
    roomSlug: 'atlas-42-grand',
    humanName: 'Sam',
    aiCount: 3,
    difficulty: 'balanced',
  });
  const s2 = createInitialState({
    roomSlug: 'atlas-42-grand',
    humanName: 'Sam',
    aiCount: 3,
    difficulty: 'balanced',
  });

  assert.equal(s1.players.length, 4);
  assert.equal(s1.bag.length, 108 - 4 - 24);
  assert.deepEqual(
    s1.players.map((p) => p.tiles),
    s2.players.map((p) => p.tiles)
  );
  const sizes = getChainSizes(s1.board);
  assert.ok(Object.values(sizes).every((n) => n === 0));
});

test('full simulated AI matches complete cleanly without deadlocks', () => {
  const seeds = ['tower-11-plaza', 'luxor-88-civic', 'forum-23-spire'];
  for (const slug of seeds) {
    let state = createInitialState({
      roomSlug: slug,
      humanName: 'BotZero',
      aiCount: 3,
      difficulty: 'sharp',
    });
    // Convert player 0 to AI for automated simulation
    state = {
      ...state,
      players: state.players.map((p) => ({ ...p, isHuman: false, difficulty: 'balanced' })),
    };

    let steps = 0;
    while (state.phase !== 'GAME_OVER' && steps < 1200) {
      const action = chooseAIAction(state);
      assert.ok(action, `AI returned null action at step ${steps} phase ${state.phase}`);
      const next = applyAction(state, action);
      assert.notEqual(next, state, `Action ${action.type} did not advance state in ${slug}`);
      state = next;
      steps++;
    }

    assert.equal(state.phase, 'GAME_OVER', `Game ${slug} did not finish within 1200 steps`);
    assert.ok(state.endGameSummary !== null);
    assert.ok(state.endGameSummary!.standings[0].finalCash >= 6000);
  }
});
