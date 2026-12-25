# 02 — AI Agents, Neural Architectures & Lookahead Search

This note explains how all four AI opponents make decisions — from simple hand-coded heuristics up to the shipped self-play neural networks and live determinized lookahead search.

---

## 1. The Four AI Tiers (`src/game/ai.ts`)

| Display Name | Internal ID | Strategy | Fallback |
| :--- | :--- | :--- | :--- |
| **Landlord** | `casual` | Heuristic rules with intentional turn-based noise, weaker founding/buying discipline | — |
| **Developer** | `balanced` | Strong deterministic heuristic scoring equity, shareholder ranks (`1st`/`T1`/`2nd`/`T2`), cash reserves, mergers, and end-game timing | — |
| **Mogul** | `sharp` | **v1 MLP** neural policy (`acquire-rl-v1.json`), greedy `argmax` with zero lookahead | Heuristic `sharp` |
| **Tycoon** | `neural` | **v2 CNN/ResNet** neural policy (`acquire-rl.json`) + **determinized lookahead search** | Raw v2 → heuristic `sharp` |

### How the Heuristic Bots Score Decisions
- **Tile placement (`scoreTileForAI`)**:
  - Avoids `dead` / `blocked` tiles (`-9999`).
  - `found` scores `+58` (`+35` for Landlord) to capture the founder's free share.
  - `grow` adds bonus points for owned shares and holding `1st`/`T1` (`+20`) or `2nd`/`T2` (`+10`), and penalizes growing a size ≥ 5 chain where you own zero shares.
  - `merge` estimates expected majority/minority bonus value weighted by share price (`0.14×` for solo 1st, `0.08×` for T1, `0.06×` for 2nd).
  - Landlord adds deterministic pseudo-random noise `((charCode + turn * 17) % 25) - 10`.
- **Share buying / end-game declaration**: Prioritizes competing for majority/minority bonuses while keeping cash reserves, and declares game end when ahead.
- **Note on the rollout policy**: During Tycoon's live lookahead search, opponent replies are simulated quickly using `chooseSharpRolloutAction` (the strong rule-based heuristic).

---

## 2. Shared Discrete Action Space (`132` Actions)

Both neural models share the exact same **132-action discrete interface** (`rl/acquire_core.h` and `src/game/neuralPolicy.ts`). Illegal actions are **hard-masked** before softmax/argmax (setting invalid logits to `-1e9`).

| Index Range | Count | Meaning |
| :---: | :---: | :--- |
| `0..107` | 108 | Place tile at board index `row * 12 + col` (`A1..I12`) |
| `108` | 1 | Swap a permanently dead tile from hand |
| `109` | 1 | Skip tile placement (when no playable tile exists) |
| `110..116` | 7 | Select chain `0..6` (used for `FOUND_CHAIN`, `CHOOSE_SURVIVOR`, and `CHOOSE_NEXT_DEFUNCT`) |
| `117..123` | 7 | Buy 1 share of chain `0..6` (up to 3 total per turn, decided sequentially) |
| `124` | 1 | Finish buying shares (do **not** end game) |
| `125` | 1 | Finish buying shares **and declare game end** |
| `126` | 1 | Merger resolution: hold all remaining defunct shares |
| `127` | 1 | Merger resolution: sell 1 share |
| `128` | 1 | Merger resolution: trade 1 pair (2 defunct → 1 survivor) |
| `129` | 1 | Merger resolution: sell all remaining defunct shares |
| `130` | 1 | Merger resolution: trade maximum legal pairs |
| `131` | 1 | Reserved |

> **Why sequential actions?** Instead of enumerating all combinations of 0–3 share purchases across 7 chains (120+ combos) or all `(sell, trade, hold)` merger splits, the engine breaks them into small atomic decisions (`BUY_SHARES` loop and `RESOLVE_MERGER` macro-actions). That keeps the action space compact, clean, and fast to sample.

---

## 3. Mogul (`mlp_v1`) vs Tycoon (`cnn_v2`)

Both models are **Actor-Critic networks**: they take the current player's legal observation (never seeing hidden opponent hands or bag order!) and output:
- **`logits` (`132`)** — preference score for each action.
- **`value` (`1`)** — predicted expected terminal return for the acting player.

### Model 1: Mogul — Flat MLP (`acquire_ppo_mlp_v1`)
Defined in `rl/train_ppo.py` (`AcquireActorCritic`) and exported to `public/models/acquire-rl-v1.json`:
- **Input (`1,248` floats):**
  - `972` board cells (`108 × 9` one-hot: empty, unincorporated, or chains `0..6`)
  - `108` viewer hand bitmask
  - `63` chain summaries (`7 × 9`)
  - `78` egocentric player summaries (`6 × 13`)
  - `27` global & phase context features
- **Layers (`hidden=512`, `972,421` parameters, 7.8 MB JSON):**
  ```text
  Input(1248) -> Linear(512) -> LayerNorm -> SiLU
              -> Linear(512) -> LayerNorm -> SiLU
              ├──► Policy Head: Linear(132)
              └──► Value Head:  Linear(1)
  ```
- **Limitation:** Flattening the 9×12 board into a 1D vector forces the network to relearn adjacency (left/right/up/down neighbors) independently for every single tile coordinate on the board.

### Model 2: Tycoon — Spatial CNN/ResNet + Tactical MLP (`acquire_ppo_cnn_v2`)
Defined in `rl/train_ppo.py` (`AcquireCnnV2`) and exported to `public/models/acquire-rl.json`:

- **Input (`1,962` floats) = Spatial tensor (`16 × 9 × 12 = 1,728`) + Tactical tabular (`234`):**

  **16 Spatial Board Planes (`[16, 9, 12]`):**
  | Channels | Content |
  | :---: | :--- |
  | `0..8` | One-hot board occupancy (empty, unincorporated, chains `0..6`) |
  | `9` | Tiles currently in the viewer's hand |
  | `10` | Hand tiles that would **found** a chain |
  | `11` | Hand tiles that would **grow** a chain |
  | `12` | Hand tiles that would trigger a **merger** |
  | `13` | Hand tiles that are **dead or blocked** |
  | `14` | Cells belonging to **safe** chains (size ≥ 11) |
  | `15` | Empty **merger hotspots** anywhere on the board |

  **234 Tactical Tabular Features:**
  - **7 chains × 16 (`112`):** active flag, normalized size, price, bank shares left, safe flag, tier, my shares, max opponent shares, shares bought this turn, explicit shareholder rank one-hots (`1st`, `T1`, `2nd`, `T2`), clamped share deficit vs leader (`max_opp - my_sh`), hand-touches-chain flag, and 10-share bonus proxy.
  - **6 egocentric players × 15 (`90`):** active slot, is current turn, effective cash, net worth, **net-worth gap vs viewer**, **cash gap vs table leader**, hand length, total shares, and per-chain share counts.
  - **Global & phase context (`32`):** phase one-hot, turn number, bag remaining, player count, `can_declare_end`, swapped dead flag, buys left, merger survivor/defunct prices & max tradable pairs, queue length, end reason, active/safe chain counts, viewer NW rank, NW margin vs best opponent, and **`can_declare_end && viewer_nw > best_opp_nw`**.

- **Architecture (`hidden=384`, `cnnChannels=32`, `projChannels=8`, `646,030` parameters, 5.2 MB JSON):**
  ```text
  Spatial [16, 9, 12]
     └─► Conv2d(3×3, 32) -> SiLU
           └─► Residual Block: [Conv2d(3×3, 32) -> SiLU -> Conv2d(3×3, 32) + skip] -> SiLU
                 ├──► Spatial Policy Skip: Conv2d(1×1, 1) ────────────────────┐
                 └──► Projection: Conv2d(1×1, 8) -> flatten (864)             │
                                 │                                            │
                                 ▼                                            │
                        concat with Tabular(234)  [1,098]                     │
                                 │                                            │
                                 ▼                                            │
                      Linear(384) -> LayerNorm -> SiLU  (h1)                  │
                                 │                                            │
                                 ▼                                            │
                 h1 + SiLU(LayerNorm(Linear(384)(h1)))  (h2)                  │
                                 ├──► Policy Head: Linear(132) ──► add skip to [0..107]
                                 └──► Value Head:  Linear(1)
  ```

### Why Tycoon v2 Beats Mogul v1 with 34% Fewer Parameters
1. **No BatchNorm:** RL rollouts have correlated/non-stationary state distributions; pure `Conv2d` + `LayerNorm` guarantees exact train/eval parity in both PyTorch and TypeScript.
2. **Spatial inductive bias:** 3×3 convolutions see mergers, growth corridors, and safe walls uniformly across the entire 9×12 grid — sharing weights across all 108 tiles.
3. **1×1 spatial policy skip head:** Gives every board tile `i` a direct local logit path tied to its exact neighborhood features, while the MLP trunk adds global equity and cash reasoning.
4. **Explicit tactical features:** Features like `1st`/`T1`/`2nd`/`T2` rank, share deficit vs leader, and the winning end-game flag spare the network from having to approximate discontinuous step functions (`argmax` rankings) out of raw share counts.

---

## 4. Fast TypeScript Inference (`src/game/neuralPolicy.ts`)

Both model formats are loaded from JSON and executed natively on CPU in Node.js with **zero external ML runtime dependencies** (no ONNX, no TF.js, no Python microservice):
- Weights are unpacked once at startup into contiguous `Float32Array` buffers for cache-friendly matrix-vector products and 3×3 convolutions.
- Model files are validated structurally (`validateNeuralModel`) before use.
- Unit tests (`src/game/neuralPolicy.test.ts`) verify that the TypeScript forward pass matches the reference PyTorch math (including the CNN residual block and 1×1 spatial skip head).

---

## 5. Live Determinized Lookahead Search (`src/game/neuralSearch.ts`)

During live games, **Tycoon** layers a fast, strictly fair **information-set lookahead search** on top of its raw neural policy:

1. **Candidate pruning:** Reads Tycoon's raw policy logits and keeps the top `maxCandidates` legal actions (ordered by prior log-probability).
2. **Strictly fair determinization (`determinizeState`):** Because Tycoon must not peek at hidden tiles, each rollout sample keeps:
   - Tycoon's own hand, **unchanged**
   - All public board, cash, share, and bank state, **unchanged**
   - Only the **union** of unseen opponent tiles + the draw bag, shuffled with Mulberry32 and redealt back into opponent hands and the bag.
3. **Round-robin simulation:** Within the soft wall-clock `timeBudgetMs` budget, each candidate action is applied and rolled forward for `rolloutTurns` turns using `chooseSharpRolloutAction` for opponents.
4. **Leaf evaluation:**
   - If the simulated future reaches `GAME_OVER`, it computes the **exact terminal reward** used during CUDA training:
     `centered_win * 1.4 + rank_norm * 0.35 + margin_tiebreak` (where the cash tie-breaker stays inside `[-0.01, +0.01]`).
   - Otherwise, it queries Tycoon's **value head** (`evaluateNeuralValue`) at the leaf state.
5. **Decision rule:** Selects the candidate with the highest average simulated value (plus a tiny `priorWeight` tie-breaker).

> **Note:** On **Mogul**, lookahead search is intentionally disabled so Mogul stays fast and distinctly weaker than Tycoon.

---

## 6. Why Weaker Bots Still Win Occasionally

Even when Tycoon averages **~50% wins against 3 Moguls** (double the 25% fair baseline in 4p!), *Acquire* has genuine tile-draw luck:
- Losing **2 games in a row** in a 1v3 match happens **~25%** of the time purely by chance.
- In a **40-game** live TS check (`1 Tycoon v2-s2 vs 3 Moguls`), Tycoon won **48.8%** and finished **top-2 in 80.0%** of games — right in line with its **49.8%** CUDA eval.
- To compare two Acquire agents reliably, prefer **100–200+ paired-seed games** (`rl/bench_compare.ts` or CUDA eval) rather than small 2–5 game samples.
