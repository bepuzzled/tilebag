# Acquire RL Training Lab (RTX 4060 Laptop / WSL2)

This folder is completely standalone and is **not** bundled into the web app. It lets you train strong reinforcement learning agents across 3–6 player Acquire games on your NVIDIA GPU and export weights directly back into the web app as **Tycoon**.

## Architectures

- **`cnn_v2` (Tycoon v2, default, format `acquire_ppo_cnn_v2`)**
  - Compact 2D CNN + residual block over a **16×9×12** spatial board tensor (board cells, hand tiles, hand action types, safe chains, merger hotspots — no BatchNorm).
  - Equivariant **1×1 spatial policy skip head** added directly to placement logits `[0..107]`.
  - **234 explicit tactical features** (shareholder ranks 1st/T1/2nd/T2, share deficit vs leader, hand-chain overlap, relative cash/NW deficits, end-game winning flag).
  - **Residual LayerNorm + SiLU MLP** trunk (`hidden=384`, ~644K params, ~5 MB JSON).
  - Exports to `../public/models/acquire-rl-v2.json` by default so your live Tycoon v1 model (`public/models/acquire-rl.json`) stays untouched for comparison.
- **`mlp_v1` (Tycoon v1, legacy, format `acquire_ppo_mlp_v1`)**
  - Two-layer LayerNorm + SiLU MLP over the 1248-dim flat vector (fully supported for backward compatibility and head-to-head benchmarking).

## Files

- `acquire_core.h` — Exact single-header Acquire rules engine compatible with both **C++17** (`g++`) and **CUDA** (`nvcc`, `__host__ __device__`), containing both v1 (`encode_observation`, `1248`) and v2 (`encode_observation_v2`, `1962`).
- `acquire_env.cpp` — Multi-threaded vectorized C++ environment (`libacquire_env.so`) with v1 & v2 exports plus mid-game parity test helpers.
- `acquire_cuda.cu` — Zero-copy CUDA batch simulator (`libacquire_cuda.so`) with v1, v2, and `acq_cuda_encode_obs_v1` so a v2 learner can play directly against a frozen v1 Tycoon JSON on the exact same GPU game slots.
- `train_ppo.py` — PyTorch CUDA PPO trainer with:
  - Wider **PFSP rolling league pool** (default `10` snapshots weighted by `(1 - wr)^2`)
  - **Zero-shaping annealing** (`--shaping-end 0.0` so late training optimizes pure win/rank)
  - Direct **`--champion-json`** head-to-head eval & league play against `../public/models/acquire-rl.json`
  - Cross-architecture **`--distill-from-json`** (warm-start `cnn_v2` directly from Tycoon v1!)
- `bench_compare.ts` — CLI TypeScript benchmark comparing any two exported model JSONs (raw policy or live lookahead search).

## Quick Start (WSL2 Ubuntu + NVIDIA RTX 4060 Laptop)

### 1. Rebuild CPU & CUDA libraries (required after pulling v2)
```bash
cd rl
make cpu
make cuda CUDA_ARCH=sm_89
```

### 2. Optional: Fast GPU warm-start & train Tycoon v2 while comparing vs current Tycoon v1
This leaves `public/models/acquire-rl.json` untouched and writes the best v2 challenger to `public/models/acquire-rl-v2.json`, printing head-to-head win rate vs **TYCOON-V1** every eval:

```bash
python3 train_ppo.py \
  --arch cnn_v2 \
  --backend cuda \
  --envs 2048 \
  --minibatch 4096 \
  --updates 4000 \
  --lr 3e-4 \
  --ent-coef 0.004 \
  --ent-coef-end 0.0003 \
  --shaping 0.15 --shaping-end 0.0 \
  --opp-frac 0.25 --opp-refresh 60 --pool-size 10 --champ-prob 0.30 \
  --bot-prob 30 \
  --distill-from-json ../public/models/acquire-rl.json \
  --champion-json ../public/models/acquire-rl.json \
  --eval-every 50 \
  --eval-games 200 \
  --out-dir checkpoints_v2 \
  --export ../public/models/acquire-rl-v2.json | tee train_v2.log
```

To train `cnn_v2` completely from scratch (no v1 distillation), simply omit `--distill-from-json`.

### 3. Resume a v2 run
```bash
python3 train_ppo.py \
  --arch cnn_v2 \
  --backend cuda \
  --envs 2048 \
  --minibatch 4096 \
  --resume checkpoints_v2/latest.pt \
  --updates 4000 \
  --lr 1.5e-4 \
  --ent-coef 0.002 \
  --ent-coef-end 0.0001 \
  --shaping 0.05 --shaping-end 0.0 \
  --opp-frac 0.25 --opp-refresh 60 --pool-size 10 --champ-prob 0.30 \
  --champion-json ../public/models/acquire-rl.json \
  --out-dir checkpoints_v2 \
  --export ../public/models/acquire-rl-v2.json | tee -a train_v2.log
```

### 4. Compare Tycoon v2 vs current Tycoon v1 in the real TypeScript engine
From the project root:
```bash
# Fast greedy policy benchmark (3, 4, 5, and 6 players, 30 games each):
npx tsx rl/bench_compare.ts public/models/acquire-rl-v2.json public/models/acquire-rl.json 30 0

# Compare with the live server's lookahead search (slower, e.g. 4-player games):
npx tsx rl/bench_compare.ts public/models/acquire-rl-v2.json public/models/acquire-rl.json 10 4 --search
```

### 5. Promote v2 to live Tycoon (once it beats v1!)
```bash
cp public/models/acquire-rl.json public/models/acquire-rl-v1-backup.json
cp public/models/acquire-rl-v2.json public/models/acquire-rl.json
```
Restart the web app (`npm run dev`). Both `acquire_ppo_mlp_v1` and `acquire_ppo_cnn_v2` are supported automatically by `src/game/neuralPolicy.ts` and `src/game/neuralSearch.ts`.
