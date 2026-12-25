# 04 — Course Outline: Data Science & RL Through *Acquire*

A proposed **8-module applied course** built entirely around this repository. Every lecture pairs core theory with real code from this repo and a runnable lab exercise.

---

### Module 1 — Software Architecture for Game AI
- **Goal:** Understand how to separate game rules from UI and networking so both humans and AI agents share a single source of truth.
- **Core Concepts:** Immutable state machines, pure transition functions (`applyAction`), deterministic PRNGs (Mulberry32), hidden information vs public state (`projectStateForViewer`).
- **Read:** [`docs/01-architecture.md`](01-architecture.md), `src/game/engine.ts`, `src/game/rules.ts`, `src/game/rng.ts`, `src/game/rooms.ts`.
- **Lab:** Add a custom rule assertion or inspect a full AI game trace deterministically using `npx tsx --test src/game/rules.test.ts`.

### Module 2 — Heuristic Agents & Baseline Design
- **Goal:** Build and evaluate strong hand-coded bots before touching machine learning.
- **Core Concepts:** Feature scoring, expected-value heuristics, shareholder majority/minority bonuses, exploration noise (`Landlord` vs `Developer`), designing fair multi-player evaluation protocols.
- **Read:** [`docs/02-ai-agents-and-search.md`](02-ai-agents-and-search.md), `src/game/ai.ts`.
- **Lab:** Run a tournament between `Landlord` and `Developer`, measure win rates and confidence intervals across 100+ games, and hypothesize one improvement to `scoreTileForAI`.

### Module 3 — Framing a Board Game as an MDP / POMDP
- **Goal:** Translate messy tabletop rules into tensors, action vectors, and masks a neural network can consume.
- **Core Concepts:** Partial observability (POMDPs), egocentric player encoding, discrete action spaces (`132` actions), decomposing combo actions into sequential decisions, invalid-action masking.
- **Read:** `rl/acquire_core.h` (lines 1–120, 1224–1396), `src/game/neuralPolicy.ts`.
- **Lab:** Write a script that prints the active spatial planes and masked legal actions for a mid-game merger state, and explain why masking outperforms penalty-only training.

### Module 4 — Neural Network Inductive Bias: MLP vs CNN/ResNet
- **Goal:** Understand why **Tycoon v2** (`646K` params) crushes **Mogul v1** (`972K` params).
- **Core Concepts:** Spatial invariance, 3×3 convolutions, residual blocks without BatchNorm, 1×1 spatial policy skip heads, hybrid spatial + tabular networks, explicit tactical features (`1st`/`T1`/`2nd`/`T2`, deficits).
- **Read:** `rl/train_ppo.py` (`AcquireActorCritic`, `AcquireCnnV2`), `src/game/neuralPolicy.test.ts`.
- **Lab:** Compare parameter counts per layer in `acquire-rl.json` vs `acquire-rl-v1.json`, and run `src/game/neuralPolicy.test.ts` to verify PyTorch-to-TypeScript forward-pass parity.

### Module 5 — High-Throughput Simulation (TypeScript → C++ → CUDA)
- **Goal:** Learn why RL systems engineering is often 80% simulator speed and 20% loss functions.
- **Core Concepts:** Vectorized environments, single-header dual-target C++/CUDA (`ACQ_HD`), zero-copy GPU pointers (`ctypes` + `data_ptr()`), bfloat16 autocast, throughput metrics (`sps` and `g/s`).
- **Read:** [`docs/03-rl-training-reproduction.md`](03-rl-training-reproduction.md), `rl/Makefile`, `rl/acquire_cuda.cu`.
- **Lab:** Compile `libacquire_env.so` (and `libacquire_cuda.so` if you have a GPU), benchmark steps/sec vs Node.js, and calculate how long 5M games would take in pure TypeScript.

### Module 6 — Proximal Policy Optimization (PPO) & Reward Design
- **Goal:** Deep-dive into the math and practical tricks that make policy gradients converge stably.
- **Core Concepts:** Actor-Critic, Generalized Advantage Estimation (GAE), clipped surrogate objective, entropy annealing, value loss, zero-sum multi-player rewards, and reward-shaping annealing (`shaping → 0.0`).
- **Read:** `rl/train_ppo.py` (PPO update loop), `rl/acquire_cuda.cu` (`cuda_terminal_reward_for_player`).
- **Lab:** Plot `pi`, `vf`, `ent`, and win rate curves from a training log (`train_v2*.log`). Discuss what flat entropy (`~0.20`) and flat value loss (`~0.029`) tell you about convergence.

### Module 7 — Self-Play Leagues, Distillation & Evaluation Statistics
- **Goal:** Prevent strategy cycling and measure true skill without fooling yourself with small samples.
- **Core Concepts:** Prioritized Fictitious Self-Play (PFSP), bot mixing, champion anchoring, cross-architecture distillation (`v1 → v2`), binomial variance, fair win-rate baselines (`1/(N)` vs `1 vs N−1`), paired seeds.
- **Read:** `rl/train_ppo.py` (`_sample_pfsp_index`, `evaluate_head_to_head_cuda`, `run_distillation_cuda`).
- **Lab:** Compute the exact probability of the stronger agent losing 2, 3, or 5 games in a row at a 50% win rate. Use `rl/bench_compare.ts` to compare `acquire-rl.json` vs `acquire-rl-v1.json` across 3–6 players.

### Module 8 — Test-Time Compute: Determinized Lookahead Search & Deployment
- **Goal:** Combine neural intuition with real-time search under strict wall-clock budgets, then deploy cleanly to production.
- **Core Concepts:** Information-set determinization (avoiding cheating!), candidate pruning, rollout policies, leaf evaluation with a value head, latency budgets, compact JSON weight quantization/export, and zero-dependency browser/Node inference.
- **Read:** `src/game/neuralSearch.ts`, `rl/bench_search.ts`, `server.ts`.
- **Lab:** Run `npx tsx rl/bench_search.ts public/models/acquire-rl.json 40 4`, measure the raw-vs-search delta and milliseconds per move, and experiment with `timeBudgetMs` and `determinizations`.
