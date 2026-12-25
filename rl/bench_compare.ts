import fs from 'node:fs';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import { chooseSharpRolloutAction } from '../src/game/ai';
import { applyAction, createInitialState, getActiveDecisionPlayerId } from '../src/game/engine';
import {
  chooseNeuralAction,
  hasNeuralValueHead,
  NeuralModelWeights,
  validateNeuralModel,
} from '../src/game/neuralPolicy';
import { chooseNeuralActionWithSearch } from '../src/game/neuralSearch';

function loadModel(filePath: string): NeuralModelWeights {
  const abs = path.resolve(process.cwd(), filePath);
  const raw = JSON.parse(fs.readFileSync(abs, 'utf-8'));
  const model = validateNeuralModel(raw);
  if (!model) {
    throw new Error(`Invalid or unsupported model JSON at ${abs}`);
  }
  return model;
}

function fmtModelLabel(filePath: string, model: NeuralModelWeights): string {
  const name = path.basename(filePath);
  const arch =
    model.format === 'acquire_ppo_cnn_v2'
      ? `cnn_v2(c=${model.cnnChannels},p=${model.projChannels},h=${model.hidden})`
      : `mlp_v1(h=${model.hidden})`;
  return `${name} [${arch}]`;
}

function runHeadToHead(
  modelA: NeuralModelWeights,
  modelB: NeuralModelWeights,
  playerCounts: number[],
  gamesPerCount: number,
  useSearch: boolean,
  budgetMs: number,
  useSharpRollout: boolean
): void {
  const searchOpts = {
    timeBudgetMs: budgetMs,
    determinizations: 4,
    maxCandidates: 12,
    rolloutTurns: 2,
    ...(useSharpRollout ? { opponentPolicy: chooseSharpRolloutAction } : {}),
  };

  let totalWinsA = 0;
  let totalGames = 0;
  let totalMsA = 0;
  let totalMovesA = 0;
  let totalDetsA = 0;
  let totalCandsA = 0;
  let totalSearchesA = 0;
  let totalMsB = 0;
  let totalMovesB = 0;
  let totalDetsB = 0;
  let totalCandsB = 0;
  let totalSearchesB = 0;

  for (const np of playerCounts) {
    let winsA = 0;
    let sumCashA = 0;
    let sumCashB = 0;

    for (let g = 0; g < gamesPerCount; g++) {
      const seatA = g % np;
      let state = createInitialState({
        roomSlug: `bench-${np}-${g}`,
        humanName: 'Bench',
        aiCount: np - 1,
        difficulty: 'neural',
        allAi: true,
      });

      let steps = 0;
      while (state.phase !== 'GAME_OVER' && steps < 1600) {
        const activeId = getActiveDecisionPlayerId(state);
        if (!activeId) break;
        const actorIdx = state.players.findIndex((p) => p.id === activeId);
        const isA = actorIdx === seatA;
        const model = isA ? modelA : modelB;

        const t0 = performance.now();
        let action;
        if (useSearch && hasNeuralValueHead(model)) {
          const res = chooseNeuralActionWithSearch(state, model, {
            ...searchOpts,
            seed: (g * 7919 + np * 97 + steps * 31) >>> 0,
          });
          action = res.action;
          if (res.usedSearch) {
            if (isA) {
              totalDetsA += res.determinizations;
              totalCandsA += res.candidatesEvaluated;
              totalSearchesA += 1;
            } else {
              totalDetsB += res.determinizations;
              totalCandsB += res.candidatesEvaluated;
              totalSearchesB += 1;
            }
          }
        } else {
          action = chooseNeuralAction(state, model);
        }
        const dt = performance.now() - t0;

        if (isA) {
          totalMsA += dt;
          totalMovesA += 1;
        } else {
          totalMsB += dt;
          totalMovesB += 1;
        }

        if (!action) break;
        const next = applyAction(state, action);
        if (next === state) break;
        state = next;
        steps += 1;
      }

      const summary = state.endGameSummary;
      if (summary) {
        const idA = state.players[seatA].id;
        if (summary.winners.includes(idA)) winsA += 1;
        for (const s of summary.standings) {
          if (s.playerId === idA) sumCashA += s.finalCash;
          else sumCashB += s.finalCash;
        }
      }
    }

    const wr = (100 * winsA) / gamesPerCount;
    const base = 100 / np;
    const avgA = sumCashA / gamesPerCount;
    const avgB = sumCashB / (gamesPerCount * (np - 1));
    console.log(
      `${np}p | A win rate: ${wr.toFixed(1)}% (${winsA}/${gamesPerCount}, baseline ${base.toFixed(1)}%) | ` +
        `avg cash A $${Math.round(avgA).toLocaleString()} vs B $${Math.round(avgB).toLocaleString()}`
    );
    totalWinsA += winsA;
    totalGames += gamesPerCount;
  }

  console.log('---');
  let statsLine =
    `Overall A win rate: ${((100 * totalWinsA) / totalGames).toFixed(1)}% (${totalWinsA}/${totalGames}) | ` +
    `avg move time: A ${(totalMsA / Math.max(1, totalMovesA)).toFixed(2)}ms, ` +
    `B ${(totalMsB / Math.max(1, totalMovesB)).toFixed(2)}ms`;
  if (useSearch) {
    statsLine +=
      ` | avg dets: A ${(totalDetsA / Math.max(1, totalSearchesA)).toFixed(2)}, ` +
      `B ${(totalDetsB / Math.max(1, totalSearchesB)).toFixed(2)}` +
      ` | avg cands: A ${(totalCandsA / Math.max(1, totalSearchesA)).toFixed(1)}, ` +
      `B ${(totalCandsB / Math.max(1, totalSearchesB)).toFixed(1)}`;
  }
  console.log(statsLine);
}

function main(): void {
  const rawArgs = process.argv.slice(2);
  const useSearch = rawArgs.includes('--search');
  const selfRollout = rawArgs.includes('--self-rollout');
  const budgetArg = rawArgs.find((a) => a.startsWith('--budget='));
  const budgetMs = budgetArg ? Math.max(20, Number.parseInt(budgetArg.slice(9), 10)) : 180;
  const args = rawArgs.filter(
    (a) => a !== '--search' && a !== '--self-rollout' && !a.startsWith('--budget=')
  );

  if (args.length < 2) {
    console.error(
      'Usage: npx tsx rl/bench_compare.ts <modelA.json> <modelB.json> [gamesPerCount=20] [players=0] [--search] [--budget=180] [--self-rollout]'
    );
    process.exit(1);
  }

  const [pathA, pathB, gamesArg, playersArg] = args;
  const gamesPerCount = gamesArg ? Math.max(1, Number.parseInt(gamesArg, 10)) : 20;
  const pinnedPlayers = playersArg ? Number.parseInt(playersArg, 10) : 0;
  const playerCounts = pinnedPlayers >= 3 && pinnedPlayers <= 6 ? [pinnedPlayers] : [3, 4, 5, 6];

  const modelA = loadModel(pathA);
  const modelB = loadModel(pathB);

  console.log(`Model A (1 seat):  ${fmtModelLabel(pathA, modelA)}`);
  console.log(`Model B (N-1):     ${fmtModelLabel(pathB, modelB)}`);
  console.log(
    `Mode:              ${
      useSearch
        ? `value-head lookahead search (budget=${budgetMs}ms, opp=${selfRollout ? 'self' : 'sharp'})`
        : 'raw policy (greedy)'
    }`
  );
  console.log(`Games/count:       ${gamesPerCount} across [${playerCounts.join(', ')}] players`);
  console.log('---');

  runHeadToHead(modelA, modelB, playerCounts, gamesPerCount, useSearch, budgetMs, !selfRollout);
}

main();
