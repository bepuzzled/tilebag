import assert from 'node:assert/strict';
import test from 'node:test';
import { chooseAIAction } from './ai';
import { createInitialState } from './engine';
import {
  buildRoomSummary,
  claimAiSeat,
  projectStateForViewer,
  reattachHumansOnRestart,
  releaseSeatToAi,
  setAiDifficulty,
} from './rooms';

test('claiming an AI seat preserves cash, shares, tiles, and turn order', () => {
  const base = createInitialState({
    roomSlug: 'tower-77-civic',
    humanName: 'Host',
    aiCount: 3,
    difficulty: 'balanced',
  });

  const beforeAi = base.players.find((p) => !p.isHuman)!;
  const beforeAiTiles = [...beforeAi.tiles];
  const beforeCash = beforeAi.cash;

  const claimed = claimAiSeat(base, 'Maya');
  assert.ok(claimed !== null);
  assert.equal(claimed.playerId, beforeAi.id);

  const afterPlayer = claimed.state.players.find((p) => p.id === beforeAi.id)!;
  assert.equal(afterPlayer.name, 'Maya');
  assert.equal(afterPlayer.isHuman, true);
  assert.deepEqual(afterPlayer.tiles, beforeAiTiles);
  assert.equal(afterPlayer.cash, beforeCash);
  assert.equal(afterPlayer.seatIndex, beforeAi.seatIndex);
});

test('claiming fails gracefully when all seats are already human-controlled', () => {
  let state = createInitialState({
    roomSlug: 'luxor-19-grid',
    humanName: 'Host',
    aiCount: 2,
    difficulty: 'balanced',
  });

  const join1 = claimAiSeat(state, 'Player Two');
  assert.ok(join1 !== null);
  state = join1.state;

  const join2 = claimAiSeat(state, 'Player Three');
  assert.ok(join2 !== null);
  state = join2.state;

  // All 3 seats are now human
  const join3 = claimAiSeat(state, 'Spectator');
  assert.equal(join3, null);
  assert.equal(buildRoomSummary(state, 'balanced').aiSeatsAvailable, 0);
});

test('projectStateForViewer hides opponents tiles and masks bag contents', () => {
  const state = createInitialState({
    roomSlug: 'atlas-31-grand',
    humanName: 'Host',
    aiCount: 3,
    difficulty: 'sharp',
  });
  const host = state.players.find((p) => p.isHuman)!;

  const viewerView = projectStateForViewer(state, host.id);
  assert.equal(viewerView.bag.length, 0);
  assert.equal(viewerView.bagCount, state.bag.length);
  assert.equal(viewerView.rngState, 0);

  for (const p of viewerView.players) {
    if (p.id === host.id) {
      assert.equal(p.tiles.length, 6);
    } else {
      assert.equal(p.tiles.length, 0);
      assert.equal(p.tileCount, 6);
    }
  }

  // Spectator view sees zero private hands
  const spectatorView = projectStateForViewer(state, null);
  assert.ok(spectatorView.players.every((p) => p.tiles.length === 0));
});

test('releasing a human seat back to AI allows bots to immediately take over', () => {
  let state = createInitialState({
    roomSlug: 'summit-54-forum',
    humanName: 'Host',
    aiCount: 2,
    difficulty: 'balanced',
  });
  const activePlayer = state.players[state.currentPlayerIndex];
  const humanJoin = !activePlayer.isHuman ? claimAiSeat(state, 'TempGuest') : null;
  if (humanJoin) state = humanJoin.state;

  const targetId = state.players[state.currentPlayerIndex].id;
  state = releaseSeatToAi(state, targetId, 'balanced');
  assert.equal(state.players[state.currentPlayerIndex].isHuman, false);

  const aiAction = chooseAIAction(state);
  assert.ok(aiAction !== null);
  assert.equal(aiAction.playerId, targetId);
});

test('reattachHumansOnRestart preserves joined human friends on rematch', () => {
  let oldState = createInitialState({
    roomSlug: 'plaza-22-crown',
    humanName: 'Host',
    aiCount: 3,
    difficulty: 'balanced',
  });
  oldState = {
    ...oldState,
    players: oldState.players.map((p) => (p.isHuman ? { ...p, isHost: true } : p)),
  };
  const joined = claimAiSeat(oldState, 'Alex')!;
  oldState = joined.state;

  const fresh = createInitialState({
    roomSlug: 'plaza-22-crown-2',
    humanName: 'Host',
    aiCount: 3,
    difficulty: 'balanced',
  });
  const rematch = reattachHumansOnRestart(fresh, oldState.players, 'balanced');
  const humans = rematch.state.players.filter((p) => p.isHuman);
  assert.equal(humans.length, 2);
  assert.equal(rematch.seatIdMap.size, 2);
  assert.ok(humans.some((h) => h.name === 'Host' && h.isHost));
  assert.ok(humans.some((h) => h.name === 'Alex'));
});

test('setAiDifficulty updates all or single AI seats mid-match without affecting humans', () => {
  const base = createInitialState({
    roomSlug: 'metro-44-apex',
    humanName: 'Host',
    aiCount: 3,
    difficulty: 'balanced',
  });
  const human = base.players.find((p) => p.isHuman)!;
  const ais = base.players.filter((p) => !p.isHuman);
  assert.equal(ais.length, 3);

  // Changing one seat only affects that seat
  const single = setAiDifficulty(base, 'neural', ais[0].id, 'Tycoon');
  assert.equal(single.players.find((p) => p.id === ais[0].id)?.difficulty, 'neural');
  assert.equal(single.players.find((p) => p.id === ais[1].id)?.difficulty, 'balanced');
  assert.equal(single.players.find((p) => p.id === human.id)?.difficulty, undefined);
  assert.match(single.log[0].message, /Tycoon/);

  // No-op returns exact same state reference
  assert.equal(setAiDifficulty(single, 'neural', ais[0].id, 'Tycoon'), single);

  // Targeting a human seat is a no-op
  assert.equal(setAiDifficulty(single, 'casual', human.id, 'Landlord'), single);

  // Global change updates all AI seats while preserving hands/cash/shares
  const allMogul = setAiDifficulty(single, 'sharp', undefined, 'Mogul');
  for (const ai of ais) {
    const updated = allMogul.players.find((p) => p.id === ai.id)!;
    assert.equal(updated.difficulty, 'sharp');
    assert.equal(updated.cash, ai.cash);
    assert.deepEqual(updated.tiles, ai.tiles);
  }
  assert.equal(allMogul.log[0].message, 'AI strength changed to Mogul.');
});

