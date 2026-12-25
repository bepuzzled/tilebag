// CUDA batch Acquire simulator for NVIDIA GPUs (e.g. RTX 4060 Laptop, sm_89).
// Compile on WSL2 with:
//   make cuda CUDA_ARCH=sm_89
// Or directly:
//   nvcc -O3 -arch=sm_89 -Xcompiler -fPIC -shared acquire_cuda.cu -o libacquire_cuda.so
//   nvcc -O3 -arch=sm_89 -DACQ_CUDA_MAIN acquire_cuda.cu -o acquire_cuda_bench

#include "acquire_core.h"

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

using namespace acquire;

struct CudaSlot {
    GameState state;
    uint32_t next_seed;
    int32_t fixed_players; // 0 = sample uniformly from [3, 6]
    uint8_t opp_diff;      // 0 casual, 1 balanced, 2 sharp
    uint8_t rl_seat_mask;  // bitmask of seats controlled by RL policy
    int32_t prev_nw[MAX_PLAYERS];
};

struct CudaVecEnvState {
    int num_envs;
    CudaSlot* d_slots;
};

struct CudaEnvState {
    int num_envs;
    GameState* d_states;
    float* d_obs;
    uint8_t* d_masks;
    int32_t* d_actors;
    float* d_rewards;
    uint8_t* d_dones;
    int32_t* d_actions;
};

ACQ_HD uint32_t mix_cuda_seed(uint32_t& s) {
    return rng_next(s) ^ 0xA5A5A5A5u;
}

ACQ_HD int32_t cuda_relative_net_worth(const GameState& st, int p, const int sizes[NUM_CHAINS]) {
    int my_nw = estimate_net_worth(st, p, sizes);
    int opp_sum = 0;
    int opp_cnt = 0;
    for (int q = 0; q < st.num_players; ++q) {
        if (q != p) {
            opp_sum += estimate_net_worth(st, q, sizes);
            opp_cnt += 1;
        }
    }
    int opp_avg = opp_cnt > 0 ? (opp_sum / opp_cnt) : my_nw;
    return my_nw - opp_avg;
}

ACQ_HD float cuda_terminal_reward_for_player(const GameState& st, int p) {
    if (st.phase != PHASE_GAME_OVER) return 0.0f;
    int winners = 0;
    for (int q = 0; q < st.num_players; ++q) {
        if (st.winners_mask & (1u << q)) winners += 1;
    }
    bool won = (st.winners_mask & (1u << p)) != 0;
    float win_term = won ? (1.0f / static_cast<float>(winners > 0 ? winners : 1)) : 0.0f;
    float centered_win = win_term - (1.0f / static_cast<float>(st.num_players));
    float denom = static_cast<float>(st.num_players - 1);
    float rank_norm = 1.0f - 2.0f * (static_cast<float>(st.final_rank[p] - 1) / denom);
    return centered_win * 1.4f + rank_norm * 0.35f;
}

ACQ_HD void cuda_reset_slot(CudaSlot& slot, int fixed_players, uint8_t opp_diff, bool single_rl_seat) {
    slot.fixed_players = fixed_players;
    slot.opp_diff = opp_diff;
    int np = (fixed_players >= 3 && fixed_players <= 6)
                 ? fixed_players
                 : (3 + rng_int(slot.next_seed, 4));
    reset_game(slot.state, np, mix_cuda_seed(slot.next_seed));

    if (single_rl_seat) {
        int rl_seat = rng_int(slot.next_seed, np);
        slot.rl_seat_mask = static_cast<uint8_t>(1u << rl_seat);
    } else {
        slot.rl_seat_mask = static_cast<uint8_t>((1u << np) - 1);
    }

    int sizes[NUM_CHAINS];
    compute_chain_sizes(slot.state.board, sizes);
    for (int p = 0; p < np; ++p) {
        slot.prev_nw[p] = cuda_relative_net_worth(slot.state, p, sizes);
    }
}

ACQ_HD void cuda_advance_bots(CudaSlot& slot) {
    int guard = 0;
    while (slot.state.phase != PHASE_GAME_OVER && guard < MAX_STEPS_PER_GAME) {
        int actor = get_active_decision_player(slot.state);
        if (actor < 0) break;
        if (slot.rl_seat_mask & (1u << actor)) break;
        int bot_act = choose_bot_action(slot.state, slot.opp_diff);
        if (bot_act < 0) break;
        if (!apply_rl_action(slot.state, bot_act)) break;
        guard += 1;
    }
}

// ---------------------------------------------------------------------------
// Zero-copy PyTorch CUDA vectorized kernels
// ---------------------------------------------------------------------------

__global__ void k_reset_vec(
    CudaSlot* slots,
    int num_envs,
    int fixed_players,
    int opp_diff,
    int single_rl_seat,
    uint32_t base_seed,
    float* obs,
    uint8_t* masks,
    int32_t* actors
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_envs) return;

    CudaSlot& slot = slots[idx];
    slot.next_seed = base_seed ^ static_cast<uint32_t>(idx * 2654435761u + 0x9E3779B9u);
    mix_cuda_seed(slot.next_seed);

    cuda_reset_slot(slot, fixed_players, static_cast<uint8_t>(opp_diff), single_rl_seat != 0);
    cuda_advance_bots(slot);
    for (int retry = 0; retry < 4 && slot.state.phase == PHASE_GAME_OVER; ++retry) {
        cuda_reset_slot(slot, fixed_players, static_cast<uint8_t>(opp_diff), single_rl_seat != 0);
        cuda_advance_bots(slot);
    }

    encode_observation(slot.state, obs + static_cast<size_t>(idx) * OBS_DIM);
    get_action_mask(slot.state, masks + static_cast<size_t>(idx) * ACTION_DIM);
    actors[idx] = get_active_decision_player(slot.state);
}

// d_rewards receives ONLY immediate shaping delta (and invalid-action penalty).
// Terminal rewards for ALL seats are written to d_term_rewards [num_envs * MAX_PLAYERS]
// when d_dones[idx] == 1 so the GPU backwards GAE scan never double-counts.
__global__ void k_step_vec(
    CudaSlot* slots,
    const int32_t* actions,
    int num_envs,
    float shaping_scale,
    int bot_prob_pct,
    float* obs,
    uint8_t* masks,
    int32_t* actors,
    float* rewards,
    uint8_t* dones,
    float* term_rewards,
    int32_t* num_players,
    int32_t* winners_mask
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_envs) return;

    CudaSlot& slot = slots[idx];
    int acting = get_active_decision_player(slot.state);
    float reward = 0.0f;
    uint8_t done = 0;

    if (acting >= 0 && slot.state.phase != PHASE_GAME_OVER) {
        int act = actions[idx];
        if (!apply_rl_action(slot.state, act)) {
            uint8_t m[ACTION_DIM];
            get_action_mask(slot.state, m);
            for (int a = 0; a < ACTION_DIM; ++a) {
                if (m[a]) {
                    apply_rl_action(slot.state, a);
                    break;
                }
            }
            reward -= 0.05f;
        }

        cuda_advance_bots(slot);

        if (slot.state.phase != PHASE_GAME_OVER && shaping_scale > 0.0f) {
            int sizes[NUM_CHAINS];
            compute_chain_sizes(slot.state.board, sizes);
            int curr_rel = cuda_relative_net_worth(slot.state, acting, sizes);
            reward += shaping_scale * static_cast<float>(curr_rel - slot.prev_nw[acting]) / 10000.0f;
            slot.prev_nw[acting] = curr_rel;
        }
    }

    if (slot.state.phase == PHASE_GAME_OVER) {
        done = 1;
        if (term_rewards) {
            float* out_tr = term_rewards + static_cast<size_t>(idx) * MAX_PLAYERS;
            for (int p = 0; p < MAX_PLAYERS; ++p) {
                out_tr[p] = (p < slot.state.num_players)
                                ? cuda_terminal_reward_for_player(slot.state, p)
                                : 0.0f;
            }
        }
        if (num_players) num_players[idx] = slot.state.num_players;
        if (winners_mask) winners_mask[idx] = slot.state.winners_mask;

        bool use_bots = (bot_prob_pct > 0) && (rng_int(slot.next_seed, 100) < bot_prob_pct);
        uint8_t diff = slot.opp_diff;
        if (use_bots && bot_prob_pct < 100) {
            int r = rng_int(slot.next_seed, 10);
            diff = (r < 5) ? DIFF_SHARP : ((r < 8) ? DIFF_BALANCED : DIFF_CASUAL);
        }
        cuda_reset_slot(slot, slot.fixed_players, diff, use_bots);
        cuda_advance_bots(slot);
        for (int retry = 0; retry < 4 && slot.state.phase == PHASE_GAME_OVER; ++retry) {
            cuda_reset_slot(slot, slot.fixed_players, diff, use_bots);
            cuda_advance_bots(slot);
        }
    }

    rewards[idx] = reward;
    dones[idx] = done;
    encode_observation(slot.state, obs + static_cast<size_t>(idx) * OBS_DIM);
    get_action_mask(slot.state, masks + static_cast<size_t>(idx) * ACTION_DIM);
    actors[idx] = get_active_decision_player(slot.state);
}

__global__ void k_reset_vec_v2(
    CudaSlot* slots,
    int num_envs,
    int fixed_players,
    int opp_diff,
    int single_rl_seat,
    uint32_t base_seed,
    float* obs_v2,
    uint8_t* masks,
    int32_t* actors
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_envs) return;

    CudaSlot& slot = slots[idx];
    slot.next_seed = base_seed ^ static_cast<uint32_t>(idx * 2654435761u + 0x9E3779B9u);
    mix_cuda_seed(slot.next_seed);

    cuda_reset_slot(slot, fixed_players, static_cast<uint8_t>(opp_diff), single_rl_seat != 0);
    cuda_advance_bots(slot);
    for (int retry = 0; retry < 4 && slot.state.phase == PHASE_GAME_OVER; ++retry) {
        cuda_reset_slot(slot, fixed_players, static_cast<uint8_t>(opp_diff), single_rl_seat != 0);
        cuda_advance_bots(slot);
    }

    encode_observation_v2(slot.state, obs_v2 + static_cast<size_t>(idx) * OBS_V2_DIM);
    get_action_mask(slot.state, masks + static_cast<size_t>(idx) * ACTION_DIM);
    actors[idx] = get_active_decision_player(slot.state);
}

__global__ void k_step_vec_v2(
    CudaSlot* slots,
    const int32_t* actions,
    int num_envs,
    float shaping_scale,
    int bot_prob_pct,
    float* obs_v2,
    uint8_t* masks,
    int32_t* actors,
    float* rewards,
    uint8_t* dones,
    float* term_rewards,
    int32_t* num_players,
    int32_t* winners_mask
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_envs) return;

    CudaSlot& slot = slots[idx];
    int acting = get_active_decision_player(slot.state);
    float reward = 0.0f;
    uint8_t done = 0;

    if (acting >= 0 && slot.state.phase != PHASE_GAME_OVER) {
        int act = actions[idx];
        if (!apply_rl_action(slot.state, act)) {
            uint8_t m[ACTION_DIM];
            get_action_mask(slot.state, m);
            for (int a = 0; a < ACTION_DIM; ++a) {
                if (m[a]) {
                    apply_rl_action(slot.state, a);
                    break;
                }
            }
            reward -= 0.05f;
        }

        cuda_advance_bots(slot);

        if (slot.state.phase != PHASE_GAME_OVER && shaping_scale > 0.0f) {
            int sizes[NUM_CHAINS];
            compute_chain_sizes(slot.state.board, sizes);
            int curr_rel = cuda_relative_net_worth(slot.state, acting, sizes);
            reward += shaping_scale * static_cast<float>(curr_rel - slot.prev_nw[acting]) / 10000.0f;
            slot.prev_nw[acting] = curr_rel;
        }
    }

    if (slot.state.phase == PHASE_GAME_OVER) {
        done = 1;
        if (term_rewards) {
            float* out_tr = term_rewards + static_cast<size_t>(idx) * MAX_PLAYERS;
            for (int p = 0; p < MAX_PLAYERS; ++p) {
                out_tr[p] = (p < slot.state.num_players)
                                ? cuda_terminal_reward_for_player(slot.state, p)
                                : 0.0f;
            }
        }
        if (num_players) num_players[idx] = slot.state.num_players;
        if (winners_mask) winners_mask[idx] = slot.state.winners_mask;

        bool use_bots = (bot_prob_pct > 0) && (rng_int(slot.next_seed, 100) < bot_prob_pct);
        uint8_t diff = slot.opp_diff;
        if (use_bots && bot_prob_pct < 100) {
            int r = rng_int(slot.next_seed, 10);
            diff = (r < 5) ? DIFF_SHARP : ((r < 8) ? DIFF_BALANCED : DIFF_CASUAL);
        }
        cuda_reset_slot(slot, slot.fixed_players, diff, use_bots);
        cuda_advance_bots(slot);
        for (int retry = 0; retry < 4 && slot.state.phase == PHASE_GAME_OVER; ++retry) {
            cuda_reset_slot(slot, slot.fixed_players, diff, use_bots);
            cuda_advance_bots(slot);
        }
    }

    rewards[idx] = reward;
    dones[idx] = done;
    encode_observation_v2(slot.state, obs_v2 + static_cast<size_t>(idx) * OBS_V2_DIM);
    get_action_mask(slot.state, masks + static_cast<size_t>(idx) * ACTION_DIM);
    actors[idx] = get_active_decision_player(slot.state);
}

// Encodes legacy v1 observations on-demand so a v2 learner can play head-to-head
// against a frozen v1 Tycoon champion JSON on the exact same GPU game slots.
__global__ void k_encode_obs_v1(
    const CudaSlot* slots,
    int num_envs,
    float* obs_v1
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_envs) return;
    encode_observation(slots[idx].state, obs_v1 + static_cast<size_t>(idx) * OBS_DIM);
}

// ---------------------------------------------------------------------------
// Legacy host-copy simulator & benchmark kernels (kept for acquire_cuda_bench)
// ---------------------------------------------------------------------------

__global__ void k_reset_all(
    GameState* states,
    float* obs,
    uint8_t* masks,
    int32_t* actors,
    int num_envs,
    int fixed_players,
    uint32_t base_seed
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_envs) return;

    uint32_t s = base_seed ^ static_cast<uint32_t>(idx * 2654435761u + 0x9E3779B9u);
    int np = (fixed_players >= 3 && fixed_players <= 6) ? fixed_players : (3 + rng_int(s, 4));
    reset_game(states[idx], np, s);
    encode_observation(states[idx], obs + static_cast<size_t>(idx) * OBS_DIM);
    get_action_mask(states[idx], masks + static_cast<size_t>(idx) * ACTION_DIM);
    actors[idx] = get_active_decision_player(states[idx]);
}

__global__ void k_step_all(
    GameState* states,
    const int32_t* actions,
    float* obs,
    uint8_t* masks,
    int32_t* actors,
    float* rewards,
    uint8_t* dones,
    int num_envs,
    int fixed_players
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_envs) return;

    GameState& st = states[idx];
    int acting = get_active_decision_player(st);
    float reward = 0.0f;
    uint8_t done = 0;

    if (acting >= 0 && st.phase != PHASE_GAME_OVER) {
        if (!apply_rl_action(st, actions[idx])) {
            uint8_t m[ACTION_DIM];
            get_action_mask(st, m);
            for (int a = 0; a < ACTION_DIM; ++a) {
                if (m[a]) {
                    apply_rl_action(st, a);
                    break;
                }
            }
            reward -= 0.05f;
        }
    }

    if (st.phase == PHASE_GAME_OVER) {
        done = 1;
        if (acting >= 0) {
            reward = cuda_terminal_reward_for_player(st, acting);
        }
        uint32_t s = rng_next(st.rng_state) ^ static_cast<uint32_t>(idx * 1664525u + 1013904223u);
        int np = (fixed_players >= 3 && fixed_players <= 6) ? fixed_players : (3 + rng_int(s, 4));
        reset_game(st, np, s);
    }

    rewards[idx] = reward;
    dones[idx] = done;
    encode_observation(st, obs + static_cast<size_t>(idx) * OBS_DIM);
    get_action_mask(st, masks + static_cast<size_t>(idx) * ACTION_DIM);
    actors[idx] = get_active_decision_player(st);
}

__global__ void k_bench_bots(
    int num_games,
    int num_players,
    uint32_t base_seed,
    int* out_wins,
    unsigned long long* out_steps
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_games) return;

    uint32_t s = base_seed ^ static_cast<uint32_t>(idx * 2654435761u + 17u);
    int np = (num_players >= 3 && num_players <= 6) ? num_players : (3 + rng_int(s, 4));
    GameState st;
    reset_game(st, np, s);
    int seat0 = idx % np;

    while (st.phase != PHASE_GAME_OVER && st.step_count < MAX_STEPS_PER_GAME) {
        int actor = get_active_decision_player(st);
        if (actor < 0) break;
        uint8_t diff = (actor == seat0) ? DIFF_SHARP : DIFF_BALANCED;
        int act = choose_bot_action(st, diff);
        if (act < 0 || !apply_rl_action(st, act)) break;
    }

    atomicAdd(out_steps, static_cast<unsigned long long>(st.step_count));
    if (st.winners_mask & (1u << seat0)) {
        atomicAdd(out_wins, 1);
    }
}

extern "C" {

int acq_cuda_obs_dim() { return OBS_DIM; }
int acq_cuda_action_dim() { return ACTION_DIM; }

void* acq_cuda_create_vec(int num_envs) {
    if (num_envs <= 0) return nullptr;
    auto* c = new CudaVecEnvState();
    c->num_envs = num_envs;
    c->d_slots = nullptr;
    cudaError_t err = cudaMalloc(&c->d_slots, sizeof(CudaSlot) * static_cast<size_t>(num_envs));
    if (err != cudaSuccess) {
        fprintf(stderr, "acq_cuda_create_vec cudaMalloc failed: %s\n", cudaGetErrorString(err));
        delete c;
        return nullptr;
    }
    return c;
}

void acq_cuda_destroy_vec(void* handle) {
    auto* c = static_cast<CudaVecEnvState*>(handle);
    if (!c) return;
    if (c->d_slots) cudaFree(c->d_slots);
    delete c;
}

int acq_cuda_reset_ptrs(
    void* handle,
    int fixed_players,
    int opp_diff,
    int single_rl_seat,
    uint32_t seed,
    float* d_obs,
    uint8_t* d_masks,
    int32_t* d_actors,
    uintptr_t stream_ptr
) {
    auto* c = static_cast<CudaVecEnvState*>(handle);
    if (!c || !c->d_slots || !d_obs || !d_masks || !d_actors) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int block = 128;
    int grid = (c->num_envs + block - 1) / block;
    k_reset_vec<<<grid, block, 0, stream>>>(
        c->d_slots,
        c->num_envs,
        fixed_players,
        opp_diff,
        single_rl_seat,
        seed ? seed : 1337u,
        d_obs,
        d_masks,
        d_actors
    );
    return static_cast<int>(cudaGetLastError());
}

int acq_cuda_step_ptrs(
    void* handle,
    const int32_t* d_actions,
    float shaping_scale,
    int bot_prob_pct,
    float* d_obs,
    uint8_t* d_masks,
    int32_t* d_actors,
    float* d_rewards,
    uint8_t* d_dones,
    float* d_term_rewards,
    int32_t* d_num_players,
    int32_t* d_winners_mask,
    uintptr_t stream_ptr
) {
    auto* c = static_cast<CudaVecEnvState*>(handle);
    if (!c || !c->d_slots || !d_actions || !d_obs || !d_masks || !d_actors || !d_rewards || !d_dones) {
        return -1;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int block = 128;
    int grid = (c->num_envs + block - 1) / block;
    k_step_vec<<<grid, block, 0, stream>>>(
        c->d_slots,
        d_actions,
        c->num_envs,
        shaping_scale,
        bot_prob_pct,
        d_obs,
        d_masks,
        d_actors,
        d_rewards,
        d_dones,
        d_term_rewards,
        d_num_players,
        d_winners_mask
    );
    return static_cast<int>(cudaGetLastError());
}

int acq_cuda_obs_v2_dim() { return OBS_V2_DIM; }

int acq_cuda_reset_ptrs_v2(
    void* handle,
    int fixed_players,
    int opp_diff,
    int single_rl_seat,
    uint32_t seed,
    float* d_obs_v2,
    uint8_t* d_masks,
    int32_t* d_actors,
    uintptr_t stream_ptr
) {
    auto* c = static_cast<CudaVecEnvState*>(handle);
    if (!c || !c->d_slots || !d_obs_v2 || !d_masks || !d_actors) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int block = 128;
    int grid = (c->num_envs + block - 1) / block;
    k_reset_vec_v2<<<grid, block, 0, stream>>>(
        c->d_slots,
        c->num_envs,
        fixed_players,
        opp_diff,
        single_rl_seat,
        seed ? seed : 1337u,
        d_obs_v2,
        d_masks,
        d_actors
    );
    return static_cast<int>(cudaGetLastError());
}

int acq_cuda_step_ptrs_v2(
    void* handle,
    const int32_t* d_actions,
    float shaping_scale,
    int bot_prob_pct,
    float* d_obs_v2,
    uint8_t* d_masks,
    int32_t* d_actors,
    float* d_rewards,
    uint8_t* d_dones,
    float* d_term_rewards,
    int32_t* d_num_players,
    int32_t* d_winners_mask,
    uintptr_t stream_ptr
) {
    auto* c = static_cast<CudaVecEnvState*>(handle);
    if (!c || !c->d_slots || !d_actions || !d_obs_v2 || !d_masks || !d_actors || !d_rewards || !d_dones) {
        return -1;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int block = 128;
    int grid = (c->num_envs + block - 1) / block;
    k_step_vec_v2<<<grid, block, 0, stream>>>(
        c->d_slots,
        d_actions,
        c->num_envs,
        shaping_scale,
        bot_prob_pct,
        d_obs_v2,
        d_masks,
        d_actors,
        d_rewards,
        d_dones,
        d_term_rewards,
        d_num_players,
        d_winners_mask
    );
    return static_cast<int>(cudaGetLastError());
}

int acq_cuda_encode_obs_v1(
    void* handle,
    float* d_obs_v1,
    uintptr_t stream_ptr
) {
    auto* c = static_cast<CudaVecEnvState*>(handle);
    if (!c || !c->d_slots || !d_obs_v1) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int block = 128;
    int grid = (c->num_envs + block - 1) / block;
    k_encode_obs_v1<<<grid, block, 0, stream>>>(c->d_slots, c->num_envs, d_obs_v1);
    return static_cast<int>(cudaGetLastError());
}

void* acq_cuda_create(int num_envs, int fixed_players, uint32_t seed) {
    auto* c = new CudaEnvState();
    c->num_envs = num_envs;
    cudaMalloc(&c->d_states, sizeof(GameState) * num_envs);
    cudaMalloc(&c->d_obs, sizeof(float) * static_cast<size_t>(num_envs) * OBS_DIM);
    cudaMalloc(&c->d_masks, sizeof(uint8_t) * static_cast<size_t>(num_envs) * ACTION_DIM);
    cudaMalloc(&c->d_actors, sizeof(int32_t) * num_envs);
    cudaMalloc(&c->d_rewards, sizeof(float) * num_envs);
    cudaMalloc(&c->d_dones, sizeof(uint8_t) * num_envs);
    cudaMalloc(&c->d_actions, sizeof(int32_t) * num_envs);

    int block = 128;
    int grid = (num_envs + block - 1) / block;
    k_reset_all<<<grid, block>>>(c->d_states, c->d_obs, c->d_masks, c->d_actors, num_envs, fixed_players, seed);
    cudaDeviceSynchronize();
    return c;
}

void acq_cuda_destroy(void* handle) {
    auto* c = static_cast<CudaEnvState*>(handle);
    if (!c) return;
    cudaFree(c->d_states);
    cudaFree(c->d_obs);
    cudaFree(c->d_masks);
    cudaFree(c->d_actors);
    cudaFree(c->d_rewards);
    cudaFree(c->d_dones);
    cudaFree(c->d_actions);
    delete c;
}

void acq_cuda_step(
    void* handle,
    const int32_t* host_actions,
    int fixed_players,
    float* host_obs,
    uint8_t* host_masks,
    int32_t* host_actors,
    float* host_rewards,
    uint8_t* host_dones
) {
    auto* c = static_cast<CudaEnvState*>(handle);
    cudaMemcpy(c->d_actions, host_actions, sizeof(int32_t) * c->num_envs, cudaMemcpyHostToDevice);
    int block = 128;
    int grid = (c->num_envs + block - 1) / block;
    k_step_all<<<grid, block>>>(
        c->d_states, c->d_actions, c->d_obs, c->d_masks, c->d_actors,
        c->d_rewards, c->d_dones, c->num_envs, fixed_players
    );
    cudaMemcpy(host_obs, c->d_obs, sizeof(float) * static_cast<size_t>(c->num_envs) * OBS_DIM, cudaMemcpyDeviceToHost);
    cudaMemcpy(host_masks, c->d_masks, sizeof(uint8_t) * static_cast<size_t>(c->num_envs) * ACTION_DIM, cudaMemcpyDeviceToHost);
    cudaMemcpy(host_actors, c->d_actors, sizeof(int32_t) * c->num_envs, cudaMemcpyDeviceToHost);
    cudaMemcpy(host_rewards, c->d_rewards, sizeof(float) * c->num_envs, cudaMemcpyDeviceToHost);
    cudaMemcpy(host_dones, c->d_dones, sizeof(uint8_t) * c->num_envs, cudaMemcpyDeviceToHost);
}

float* acq_cuda_obs_ptr(void* handle) { return static_cast<CudaEnvState*>(handle)->d_obs; }
uint8_t* acq_cuda_masks_ptr(void* handle) { return static_cast<CudaEnvState*>(handle)->d_masks; }

} // extern "C"

#ifdef ACQ_CUDA_MAIN
int main(int argc, char** argv) {
    int num_games = argc > 1 ? atoi(argv[1]) : 16384;
    int num_players = argc > 2 ? atoi(argv[2]) : 4;
    int* d_wins = nullptr;
    unsigned long long* d_steps = nullptr;
    cudaMalloc(&d_wins, sizeof(int));
    cudaMalloc(&d_steps, sizeof(unsigned long long));
    cudaMemset(d_wins, 0, sizeof(int));
    cudaMemset(d_steps, 0, sizeof(unsigned long long));

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    int block = 128;
    int grid = (num_games + block - 1) / block;

    cudaEventRecord(start);
    k_bench_bots<<<grid, block>>>(num_games, num_players, 2026u, d_wins, d_steps);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);

    int h_wins = 0;
    unsigned long long h_steps = 0;
    cudaMemcpy(&h_wins, d_wins, sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(&h_steps, d_steps, sizeof(unsigned long long), cudaMemcpyDeviceToHost);

    double sec = ms / 1000.0;
    printf("CUDA benchmark: %d games (%dp) in %.3fs => %.0f games/sec, %.0f steps/sec\n",
           num_games, num_players, sec, num_games / sec, h_steps / sec);
    printf("Sharp vs Balanced win rate: %.2f%% (%d/%d)\n",
           100.0 * h_wins / num_games, h_wins, num_games);

    cudaFree(d_wins);
    cudaFree(d_steps);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return 0;
}
#endif
