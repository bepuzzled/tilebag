# 03 — RL Training & Full Reproduction Guide

This guide walks through the entire reinforcement learning pipeline in `rl/` so anyone with a Linux/WSL2 machine and an NVIDIA GPU can rebuild the simulators, train **Mogul (`mlp_v1`)** and **Tycoon (`cnn_v2`)** from scratch, evaluate them, and deploy new weights into the web app.

---

## 1. Why a Custom C++/CUDA Simulator?

Training a strong policy for a 3–6 player board game takes **millions of complete games** (~5–7M games per agent here).

| Simulator | Where | Approx. Throughput | Role |
| :--- | :--- | :--- | :--- |
| TypeScript (`src/game/engine.ts`) | Browser / Node.js | ~1–2 games/sec | Live server, tests, final parity checks |
| C++17 CPU (`rl/libacquire_env.so`) | Multi-threaded CPU | Thousands of steps/sec | Portable CPU fallback, behavior cloning data |
| **CUDA GPU (`rl/libacquire_cuda.so`)** | RTX 4060 Laptop (`sm_89`) | **~150,000–300,000 steps/sec** (~165–245 games/sec) | Main PPO training & paired evals |

The clever engineering trick is **`rl/acquire_core.h`**: a **single header file** written with `ACQ_HD` (`__host__ __device__` under `nvcc`, `inline` under `g++`). It guarantees the CPU library, CUDA simulator, and PyTorch observations all share the **exact same rules and feature math** — and the same constants as `src/game/neuralPolicy.ts`.

### Zero-Copy GPU Loop
During training, `CudaAcquireVecEnv` allocates PyTorch CUDA tensors (`obs`, `masks`, `actors`, `rewards`, `dones`, `term_rewards`) and passes their raw GPU device pointers (`tensor.data_ptr()`) directly into `libacquire_cuda.so` via `ctypes`. Neither observations nor actions ever round-trip through CPU RAM or Python loops during rollouts.

---

## 2. Algorithm: Masked PPO with GAE

Implemented cleanly in `rl/train_ppo.py` (~2,000 lines, readable top-to-bottom):

1. **Rollout collection:** Step `N = 2048` parallel games for `T = 64` steps (`131,072` transitions per update; ~90K–95K valid learner transitions after excluding scripted-bot / league-opponent turns).
2. **Invalid-action masking:** Before computing `log_softmax` or sampling actions, set logits of illegal actions to `-1e9`.
3. **Generalized Advantage Estimation (GAE):** Computes multi-player-aware advantages with discount `γ = 0.995` and `λ = 0.95`, tracking rewards per seat (`actor`) across intervening opponent turns.
4. **PPO update (`epochs = 4`, `minibatch = 4096`):**
   - Normalize valid advantages to mean 0, std 1.
   - Clipped policy loss (`ε = 0.2`): `−min(r_t · A_t, clip(r_t, 1−ε, 1+ε) · A_t)`.
   - Value loss: MSE against discounted returns (`vf_coef = 0.5`).
   - Entropy bonus: encourages early exploration, linearly annealed (`ent_coef` → `ent_coef_end`).
   - Optimizer: fused **AdamW** (`eps=1e-5`) with cosine LR decay to `0.1 × lr`, gradient clipping (`0.5`), and **bfloat16 autocast** on supported GPUs.

---

## 3. Reward Design & Annealing

In `rl/acquire_cuda.cu` (`cuda_terminal_reward_for_player`):

```cpp
float win_term = won ? (1.0f / winners) : 0.0f;
float centered_win = win_term - (1.0f / num_players);
float rank_norm = 1.0f - 2.0f * ((final_rank - 1) / (num_players - 1));
return centered_win * 1.4f + rank_norm * 0.35f;
```

- **`centered_win * 1.4`:** Zero-sum win incentive normalized for player count (3p through 6p) and split cleanly on ties.
- **`rank_norm * 0.35`:** Smooth tie-breaker from `+1.0` (1st place) to `−1.0` (last place) so learning stays informative even when far behind or ahead.
- **Intermediate shaping (annealed to zero):** Early in training, players receive a small delta proportional to changes in relative net worth (`curr_rel - prev_nw`) / `10000`, scaled by `shaping`. Linearly annealing `--shaping-end 0.0` guarantees late-stage updates optimize **pure win/rank** without net-worth exploits.

---

## 4. Self-Play League (PFSP) & Cross-Architecture Distillation

Playing purely against yourself risks **cycling** (rock-paper-scissors strategies) or forgetting how to beat weaker humans/bots. `train_ppo.py` prevents this with three mechanisms:

1. **PFSP Rolling Pool (`--opp-frac 0.25 --pool-size 10 --opp-refresh 60`):**
   A slice of parallel environments plays against past snapshots of the learner. Opponents are sampled using **Prioritized Fictitious Self-Play**:
   ```python
   weights = [(1.0 - wr) ** 2 + 0.05 for wr in win_rates]
   ```
   Past versions that still beat the learner get sampled more often.
2. **Scripted Bot Mixing (`--bot-prob 30`):**
   A percentage of main episodes mix in heuristic bots so the agent stays grounded against diverse non-neural playstyles.
3. **Champion Anchoring (`--champion-json ../public/models/acquire-rl.json --champ-prob 0.30`):**
   For **Tycoon v2**, `libacquire_cuda.so` exposes `acq_cuda_encode_obs_v1`, allowing the **v2 CNN** learner to play directly against the frozen **v1 MLP (Mogul)** JSON on the *exact same GPU game slots* — both during league play and during paired head-to-head evaluation (`TYCOON-V1`).
4. **Optional Cross-Architecture Distillation (`--distill-from-json`):**
   Before PPO starts, `cnn_v2` can run a fast GPU supervised warm-start (KL policy distillation + value regression on 524K states) to inherit v1's competence in minutes before surpassing it via RL. (Omit `--distill-from-json` to train completely from scratch.)

---

## 5. Step-by-Step Reproduction

### Prerequisites
- Linux or **WSL2 Ubuntu**
- **NVIDIA GPU** with CUDA Toolkit (`nvcc`) — tested on RTX 4060 Laptop (`sm_89`)
- `g++` with C++17 support
- Python 3.10+ with PyTorch CUDA (`pip install -r rl/requirements.txt`)

### Step 1: Compile C++ and CUDA Simulators

```bash
cd rl
pip install -r requirements.txt
make cpu
make cuda CUDA_ARCH=sm_89   # RTX 30xx: sm_86 | RTX 40xx: sm_89 | A100: sm_80
make bench                  # Optional: verify raw CUDA games/sec throughput
```

### Step 2: Train Mogul (`mlp_v1`, `hidden=512`)

```bash
python3 train_ppo.py \
  --arch mlp_v1 \
  --backend cuda \
  --hidden 512 \
  --envs 2048 \
  --minibatch 4096 \
  --updates 7500 \
  --lr 3e-4 \
  --ent-coef 0.006 --ent-coef-end 0.0005 \
  --shaping 0.25 --shaping-end 0.0 \
  --opp-frac 0.25 --opp-refresh 60 --pool-size 10 \
  --bot-prob 30 \
  --eval-every 50 --eval-games 200 \
  --out-dir checkpoints_v1 \
  --export ../public/models/acquire-rl-v1.json | tee train_v1.log
```

*(Exports compact JSON rounded to 5 decimal places whenever validation score hits a new peak.)*

### Step 3: Train Tycoon (`cnn_v2`, `hidden=384`)

**Stage 1 — Warm-start from Mogul v1 + PPO (leaving `acquire-rl-v1.json` untouched):**

```bash
python3 train_ppo.py \
  --arch cnn_v2 \
  --backend cuda \
  --envs 2048 \
  --minibatch 4096 \
  --updates 4000 \
  --lr 3e-4 \
  --ent-coef 0.004 --ent-coef-end 0.0003 \
  --shaping 0.15 --shaping-end 0.0 \
  --opp-frac 0.25 --opp-refresh 60 --pool-size 10 --champ-prob 0.30 \
  --bot-prob 30 \
  --distill-from-json ../public/models/acquire-rl-v1.json \
  --champion-json ../public/models/acquire-rl-v1.json \
  --eval-every 50 --eval-games 200 \
  --out-dir checkpoints_v2 \
  --export ../public/models/acquire-rl-v2.json | tee train_v2.log
```

**Stage 2 — Continuation (lower LR & entropy, light shaping):**

```bash
python3 train_ppo.py \
  --arch cnn_v2 \
  --backend cuda \
  --envs 2048 \
  --minibatch 4096 \
  --resume checkpoints_v2/latest.pt \
  --updates 6000 \
  --lr 1.5e-4 \
  --ent-coef 0.002 --ent-coef-end 0.0001 \
  --shaping 0.05 --shaping-end 0.0 \
  --opp-frac 0.25 --opp-refresh 60 --pool-size 10 --champ-prob 0.30 \
  --champion-json ../public/models/acquire-rl-v1.json \
  --eval-every 50 --eval-games 200 \
  --out-dir checkpoints_v2 \
  --export ../public/models/acquire-rl-v2-s2.json | tee train_v2_s2.log
```

**Stage 3 — Pure win/rank polish (`shaping = 0.0`):**

```bash
python3 train_ppo.py \
  --arch cnn_v2 \
  --backend cuda \
  --envs 2048 \
  --minibatch 4096 \
  --resume checkpoints_v2/best.pt \
  --updates 5000 \
  --lr 1e-4 \
  --ent-coef 0.001 --ent-coef-end 0.0001 \
  --shaping 0.0 --shaping-end 0.0 \
  --opp-frac 0.25 --opp-refresh 60 --pool-size 12 --champ-prob 0.30 \
  --champion-json ../public/models/acquire-rl-v1.json \
  --eval-every 50 --eval-games 200 \
  --out-dir checkpoints_v2 \
  --export ../public/models/acquire-rl-v2-s3.json | tee train_v2_s3.log
```

> **Note:** Exact wall-clock times depend on GPU clocks and cooling. On an RTX 4060 Laptop, ~5,000 updates (~2.2M+ games) ran in roughly ~3.5 hours (~165–245 games/sec). Checkpoints are saved after every eval to `best.pt`, `best_vs_sharp.pt`, and `latest.pt`.

---

## 6. Observed Progression & Convergence

Actual evaluation checkpoints from the shipped models (**1 challenger vs N−1 opponents**, fair baseline avg = **23.75%**):

| Stage | Update | Total Games | vs Casual | vs Balanced | vs Sharp | vs `TYCOON-V1` (Mogul) | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Mogul (`v1`)** | 7,500 | 7.09M | 69.8% | 53.3% | 51.0% | — | Shipped as `acquire-rl-v1.json` |
| **Tycoon `v2` (mid)** | 4,400 | 2.38M | 81.2% | 68.1% | 66.2% | 40.9% | Already ~1.7× fair vs Mogul |
| **Tycoon `v2` (late s1)** | 7,800 | 3.96M | 81.7% | 66.4% | 67.1% | 46.4% | Steady climb past 45% |
| **Tycoon `v2-s2` peak** | 9,700 | 4.84M | 84.1% | 70.2% | 69.8% | 50.0% | Crossed 50% (2.1× fair) |
| **Tycoon `v2-s3` peak** | 13,800 | 6.61M | 83.8% | **72.0%** | 69.2% | **50.4%** | **Shipped as `acquire-rl.json`** |
| **Tycoon `v2-s3` final** | 14,700 | 7.00M | 82.5% | **72.8%** | **70.9%** | 49.9% | Plateaued (`ent ~0.200`, `vf ~0.029`) |

### Reading the Training Signs
- **When to stop:** In late Stage 3, policy entropy settled flat at `~0.199–0.201`, value loss settled at `~0.028–0.030`, and `TYCOON-V1` fluctuated in a tight `48.8%–50.4%` band — classic signs of convergence for this model capacity and training setup.
- **What actually improved in Stage 3:** Even though head-to-head vs Mogul barely moved (`50.0% → 50.4%`), performance vs `balanced` rose `+1.8` pts (peak `+2.6` pts at upd 14,700) and `3p`/`6p` vs Mogul ticked up (`69.0 → 71.8%` in 3p, `37.2 → 38.8%` in 6p).

---

## 7. Promoting & Verifying Models in the Web App

From the repository root:

```bash
# 1. Verify in the real TypeScript engine (raw greedy policy)
npx tsx rl/bench_compare.ts public/models/acquire-rl-v2-s3.json public/models/acquire-rl-v1.json 30 0

# 2. Verify lookahead search vs raw policy (4-player)
npx tsx rl/bench_search.ts public/models/acquire-rl-v2-s3.json 40 4

# 3. Promote to active Tycoon slot (avoid duplicating 5 MB files in public/models/)
mv public/models/acquire-rl-v2-s3.json public/models/acquire-rl.json

# 4. Run full unit & parity test suite
npx tsx --test src/game/*.test.ts src/i18n/*.test.ts

# 5. Restart the app and confirm /api/model/status
curl http://localhost:3000/api/model/status
```

### Troubleshooting Tips
- **`make cuda` fails with unsupported architecture:** Override `CUDA_ARCH` to match your GPU compute capability (`nvidia-smi --query-gpu=compute_cap --format=csv`).
- **Out of GPU memory during training:** Reduce `--envs` (e.g., `1024`) and `--minibatch` (e.g., `2048`).
- **CPU-only exploration:** Omit `--backend cuda` or pass `--backend cpu` after `make cpu` — slower, great for debugging algorithm changes or small classroom experiments.
