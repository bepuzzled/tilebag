# Acquire — Full-Stack Board Game & Self-Play RL Lab

A clean, modern web implementation of **Sid Sackson's classic board game *Acquire*** (3–6 players, EN/FR localization) paired with an end-to-end **C++/CUDA + PyTorch Proximal Policy Optimization (PPO)** training lab.

Beyond being a playable multiplayer-ready game, this repository is designed as a **case study and hands-on course** covering full-stack game engineering, rule-based heuristics, neural network design for imperfect-information board games, GPU-accelerated reinforcement learning, self-play leagues, and live lookahead search.

---

## Live AI Ladder

| Tier | Internal ID | How It Plays | Model / Size |
| :--- | :--- | :--- | :--- |
| **Landlord** | `casual` | Relaxed rule-based heuristic with deterministic turn-based noise | Code only (`src/game/ai.ts`) |
| **Developer** | `balanced` | Strong rule-based heuristic focused on equity, shareholder ranks, mergers, and cash reserves | Code only (`src/game/ai.ts`) |
| **Mogul** | `sharp` | Self-taught **v1 MLP** neural policy (`acquire_ppo_mlp_v1`, `hidden=512`, 972,421 params) — fast raw greedy inference | `public/models/acquire-rl-v1.json` (7.8 MB) |
| **Tycoon** | `neural` | Self-taught **v2 CNN/ResNet + Tactical MLP** (`acquire_ppo_cnn_v2`, `hidden=384`, 646,030 params) + live determinized lookahead search | `public/models/acquire-rl.json` (5.2 MB) |

> Notice that **Tycoon (v2)** has **~34% fewer parameters** than **Mogul (v1)** (`646K` vs `972K`), yet wins more than **2× its fair share** against tables full of Moguls thanks to its spatial inductive bias, explicit tactical features, and PFSP self-play league training.

---

## Shipped Model Benchmarks

In `rl/train_ppo.py`, every evaluation seats **1 challenger (seat 0) vs (N−1) opponents** across 3, 4, 5, and 6 players using fixed paired seeds (`--eval-games 200` per player count).

For reference, the **equal-skill (fair) baseline** win rate for 1 vs (N−1) is:
- **3p:** 33.3% · **4p:** 25.0% · **5p:** 20.0% · **6p:** 16.7% · **Average:** **23.75%**

| Model | Training Progress | vs Landlord (`casual`) | vs Developer (`balanced`) | vs Heuristic `sharp` | vs Mogul (`TYCOON-V1`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Mogul (`v1`)** (`acquire-rl-v1.json`) | upd 7,500 · 7.09M games | 69.8% | 53.3% | 51.0% | — *(baseline)* |
| **Tycoon (`v2-s2`)** *(previous peak)* | upd 9,700 · 4.84M games | 84.1% | 70.2% | 69.8% | 50.0% *(3p 69.0 / 4p 49.8 / 5p 44.2 / 6p 37.2)* |
| **Tycoon (`v2-s3`, shipped)** (`acquire-rl.json`) | upd 13,800 · 6.61M games | 83.8% | **72.0%** | 69.2% | **50.4%** *(3p 71.8 / 4p 49.8 / 5p 41.2 / 6p 38.8)* |

*Head-to-head parity check in the live TypeScript runtime (4-player, 1 Tycoon `v2-s2` vs 3 Moguls `v1`, raw greedy policy): **48.8% win rate** (19.5/40) and **80.0% top-2**, matching the **49.8%** CUDA eval.*

---

## High-Level Architecture

```text
  ┌─────────────────────────────┐        HTTP + SSE         ┌──────────────────────────────┐
  │   React 19 + Tailwind UI    │ ◄───────────────────────► │   Express Server (server.ts) │
  │  Board · TileRack · Modals  │   /api/rooms/:slug/...    │  Authoritative rooms & SSE   │
  │  PlayerStandings · EN / FR  │   hidden-info projection  │  AI turn scheduler & models  │
  └─────────────────────────────┘                           └──────────────┬───────────────┘
                                                                           │
                                                                           ▼
                                                   ┌────────────────────────────────────────┐
                                                   │       Pure TypeScript Game Core        │
                                                   │  engine.ts · rules.ts · constants.ts   │
                                                   │  rng.ts (Mulberry32) · rooms.ts        │
                                                   │  ai.ts · neuralPolicy.ts · Search      │
                                                   └───────────────────────▲────────────────┘
                                                                           │ JSON weights
                                                                           │ (rounded 5dp)
  ┌────────────────────────────────────────────────────────────────────────┴───────────────┐
  │                         Offline RL Training Lab (rl/, standalone)                      │
  │  acquire_core.h (single-header C++17 + CUDA rules engine & v1/v2 obs encoders)         │
  │     ├── libacquire_env.so   (multi-threaded CPU simulator)                             │
  │     └── libacquire_cuda.so  (zero-copy GPU batch simulator, 2,048+ parallel games)     │
  │                                        ▲                                               │
  │                                        │ ctypes zero-copy pointers                     │
  │                            train_ppo.py (PyTorch PPO + PFSP league + distillation)     │
  └────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## Detailed Notes & Course Documentation

| Document | What It Covers |
| :--- | :--- |
| [`docs/01-architecture.md`](docs/01-architecture.md) | Pure functional rules engine, turn state machine, seeded determinism, Express + SSE rooms, hidden-information projection, API endpoints, and EN/FR localization |
| [`docs/02-ai-agents-and-search.md`](docs/02-ai-agents-and-search.md) | Heuristic bots (`Landlord`/`Developer`), the 132-action masked space, `Mogul` (MLP v1) vs `Tycoon` (CNN/ResNet v2) architectures & feature tensors, and live determinized lookahead search |
| [`docs/03-rl-training-reproduction.md`](docs/03-rl-training-reproduction.md) | End-to-end reproduction guide: compiling C++/CUDA kernels, PPO algorithm & hyperparameters, reward shaping, PFSP self-play league, training curves, distillation, evaluation, and JSON export |
| [`docs/04-course-syllabus.md`](docs/04-course-syllabus.md) | Proposed 8-module Data Science & RL course outline built around this codebase, with concepts, readings, and hands-on labs |
| [`rl/README.md`](rl/README.md) | Quick-reference CLI cheat sheet for WSL2 / NVIDIA GPU training and benchmarking |

---

## Quick Start (Web App)

**Prerequisites:** Node.js 20+ and npm.

```bash
npm install
npm run dev
```

The Express + Vite dev server runs on **http://localhost:3000** (`server.ts`).

### Production Build

```bash
npm run build   # Builds Vite client + bundles server.ts -> dist/server.mjs
npm start       # Serves production bundle on port 3000
```

### Verification & Unit Tests

```bash
npm run lint                                               # TypeScript type-check (tsc --noEmit)
npx tsx --test src/game/*.test.ts src/i18n/*.test.ts       # Rules, rooms, neural parity, search & i18n (28 tests)
```

### Headless AI Benchmarks

```bash
# Compare any two exported model JSONs across 3–6 players (raw greedy policy)
npx tsx rl/bench_compare.ts public/models/acquire-rl.json public/models/acquire-rl-v1.json 30 0

# Compare raw Tycoon vs Tycoon + live determinized lookahead search (4-player, 40 games)
npx tsx rl/bench_search.ts public/models/acquire-rl.json 40 4
```

### Checking Loaded Models

When the server is running:

```bash
curl http://localhost:3000/api/model/status
```

Returns `loaded`, `searchEnabled`, `meta` (Tycoon), `mogulLoaded`, and `mogulMeta` (Mogul).

---

## Quick Start (Reproducing RL Training)

Training lives entirely in `rl/` (not bundled into the web app) and runs on Linux / WSL2 with an NVIDIA GPU (built and tested on an RTX 4060 Laptop GPU, `sm_89`). See [`docs/03-rl-training-reproduction.md`](docs/03-rl-training-reproduction.md) for the complete walkthrough and exact commands.

```bash
cd rl
pip install -r requirements.txt
make cpu
make cuda CUDA_ARCH=sm_89   # Adjust sm_XX for your GPU (e.g., sm_86 for RTX 30xx)
```

---

## Repository Layout

```text
.
├── server.ts                       # Express server, SSE rooms, model loading, AI turn scheduler
├── public/models/
│   ├── acquire-rl.json             # Active Tycoon model (cnn_v2, 5.2 MB)
│   └── acquire-rl-v1.json          # Active Mogul model (mlp_v1, 7.8 MB)
├── src/
│   ├── App.tsx                     # Root client orchestration & SSE sync
│   ├── components/                 # Board, TileRack, ActionConsole, ChainPanel, PlayerStandings, Modals
│   ├── i18n/                       # English & French UI + activity-log translation
│   └── game/
│       ├── constants.ts            # Board dimensions, chains, share price matrix, rules constants
│       ├── types.ts                # Core state, action, and difficulty TypeScript types
│       ├── rng.ts                  # Deterministic Mulberry32 PRNG & shuffle helpers
│       ├── rules.ts                # Pure tile classification, chain sizes, bonuses, net worth
│       ├── engine.ts               # Pure state transitions (createInitialState, applyAction)
│       ├── rooms.ts                # Seat claim/release, viewer hidden-info projection, rematch logic
│       ├── ai.ts                   # Difficulty ladder, heuristics, and neural/search dispatch
│       ├── neuralPolicy.ts         # TS inference & obs encoders (v1 1248-dim, v2 1962-dim)
│       ├── neuralSearch.ts         # Live determinized lookahead search using the value head
│       └── *.test.ts               # 28 unit & integration tests (rules, rooms, neural parity, search)
├── rl/
│   ├── acquire_core.h              # Single-header C++17 + CUDA Acquire rules & v1/v2 encoders
│   ├── acquire_env.cpp             # Multi-threaded CPU vectorized env (libacquire_env.so)
│   ├── acquire_cuda.cu             # Zero-copy CUDA vectorized env (libacquire_cuda.so)
│   ├── train_ppo.py                # PyTorch PPO trainer, PFSP league, distillation, JSON exporter
│   ├── bench_compare.ts            # Head-to-head TS benchmark between two model JSONs
│   ├── bench_search.ts             # Raw policy vs live lookahead search TS benchmark
│   ├── Makefile                    # Builds CPU & CUDA shared libraries
│   └── requirements.txt            # numpy, torch
└── docs/
    ├── 01-architecture.md
    ├── 02-ai-agents-and-search.md
    ├── 03-rl-training-reproduction.md
    └── 04-course-syllabus.md
```

---

## License & Attribution

*Acquire* is a classic board game designed by Sid Sackson. This project is an independent educational and engineering implementation.
