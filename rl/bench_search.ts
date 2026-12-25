/**
 * Benchmarks Tycoon raw neural policy vs Tycoon + live determinized lookahead search
 * against Sharp opponents using your exported model JSON.
 *
 * Usage:
 *   npx tsx rl/bench_search.ts public/models/acquire-rl.json 40 4
 */
import fs from 'node:fs';
import path from 'node:path';
import { chooseAIAction } from '../src/game/ai';
import { applyAction, createInitialState, getActiveDecisionPlayerId } from '../src/game/engine';
import { hasNeuralValueHead, NeuralModelWeights, validateNeuralModel } from '../src/game/neuralPolicy';
import { Difficulty } from '../src/game/types';

function playBatch(
  model: NeuralModelWeights,
  numPlayers: number,
  games: number,
  useSearch: boolean
): { wins: number; avgMsPerMove: number } {
  let wins = 0;
  let totalMs = 0;
  let neuralMoves = 0;
  const searchProfile = useSearch
    ? { timeBudgetMs: 120, determinizations: 4, maxCandidates: 10, rolloutTurns: 2 }
    : false;

  for (let g = 0; g < games; g++) {
    const tycoonSeat = g % numPlayers;
    const lineup: Difficulty[] = Array.from({ length: numPlayers }, (_, i) =>
      i === tycoonSeat ? 'neural' : 'sharp'
    );
    let state = createInitialState({
      roomSlug: `bench-${numPlayers}p-${useSearch ? 's' : 'r'}-${g}`,
      humanName: 'Host',
      aiCount: numPlayers - 1,
      difficulty: 'sharp',
      allAi: true,
      seatDifficulties: lineup,
    });
    const tycoonPlayer = state.players.find((p) => p.difficulty === 'neural');
    if (!tycoonPlayer) continue;
    const tycoonId = tycoonPlayer.id;

    let steps = 0;
    while (state.phase !== 'GAME_OVER' && steps < 1400) {
      const activeId = getActiveDecisionPlayerId(state);
      const actor = state.players.find((p) => p.id === activeId);
      const t0 = performance.now();
      const action = chooseAIAction(state, {
        neuralModel: model,
        search: actor?.difficulty === 'neural' ? searchProfile : false,
      });
      if (actor?.difficulty === 'neural') {
        totalMs += performance.now() - t0;
        neuralMoves += 1;
      }
      if (!action) break;
      const next = applyAction(state, action);
      if (next === state) break;
      state = next;
      steps += 1;
    }

    const winners = state.endGameSummary?.winners ?? [];
    if (winners.includes(tycoonId)) {
      wins += 1 / Math.max(1, winners.length);
    }
  }

  return {
    wins,
    avgMsPerMove: neuralMoves > 0 ? totalMs / neuralMoves : 0,
  };
}

function main(): void {
  const modelArg = process.argv[2] ?? 'public/models/acquire-rl.json';
  const games = Math.max(4, Number(process.argv[3] ?? 40));
  const numPlayers = Math.min(6, Math.max(3, Number(process.argv[4] ?? 4)));
  const modelPath = path.resolve(process.cwd(), modelArg);

  if (!fs.existsSync(modelPath)) {
    console.error(`Model file not found: ${modelPath}`);
    process.exit(1);
  }
  const raw = JSON.parse(fs.readFileSync(modelPath, 'utf8'));
  const model = validateNeuralModel(raw);
  if (!model) {
    console.error(`Invalid model JSON: ${modelPath}`);
    process.exit(1);
  }
  if (!hasNeuralValueHead(model)) {
    console.error('Model does not include v_w/v_b value head required for search.');
    process.exit(1);
  }

  console.log(
    `Benchmarking ${numPlayers}p (1 Tycoon vs ${numPlayers - 1} Sharp), ${games} games each, hidden=${model.hidden}`
  );
  const rawRes = playBatch(model, numPlayers, games, false);
  const searchRes = playBatch(model, numPlayers, games, true);

  console.log(
    `  Raw policy:   ${((rawRes.wins / games) * 100).toFixed(1)}% (${rawRes.wins.toFixed(1)}/${games}) | ${rawRes.avgMsPerMove.toFixed(2)} ms/move`
  );
  console.log(
    `  With search:  ${((searchRes.wins / games) * 100).toFixed(1)}% (${searchRes.wins.toFixed(1)}/${games}) | ${searchRes.avgMsPerMove.toFixed(2)} ms/move`
  );
  console.log(
    `  Delta:        ${(((searchRes.wins - rawRes.wins) / games) * 100 >= 0 ? '+' : '')}${(((searchRes.wins - rawRes.wins) / games) * 100).toFixed(1)} pts`
  );
}

main();
