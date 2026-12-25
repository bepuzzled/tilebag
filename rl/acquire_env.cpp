#include "acquire_core.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <thread>
#include <vector>

using namespace acquire;

struct EnvSlot {
    GameState state;
    uint32_t next_seed;
    int32_t fixed_players; // 0 = sample uniformly from [3, 6]
    uint8_t opp_diff;      // 0 casual, 1 balanced, 2 sharp, 3 RL (self-play)
    uint8_t rl_seat_mask;  // bitmask of seats controlled by RL policy
    int32_t prev_nw[MAX_PLAYERS];
    uint8_t prev_nw_valid[MAX_PLAYERS];
};

struct AcquireVecEnv {
    int num_envs;
    int num_threads;
    std::vector<EnvSlot> slots;
    // Per-env scratch buffers for latest active RL decision
    std::vector<float> obs_buf;    // num_envs * OBS_DIM
    std::vector<float> obs_v2_buf; // num_envs * OBS_V2_DIM
    std::vector<uint8_t> mask_buf; // num_envs * ACTION_DIM
    std::vector<int32_t> actor_buf;
};

static uint32_t mix_seed(uint32_t& s) {
    return rng_next(s) ^ 0xA5A5A5A5u;
}

static int32_t relative_net_worth(const GameState& st, int p, const int sizes[NUM_CHAINS]) {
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

static void reset_slot(EnvSlot& slot, int fixed_players, uint8_t opp_diff, bool single_rl_seat) {
    slot.fixed_players = fixed_players;
    slot.opp_diff = opp_diff;
    int np = fixed_players >= 3 && fixed_players <= 6
                 ? fixed_players
                 : (3 + rng_int(slot.next_seed, 4));
    reset_game(slot.state, np, mix_seed(slot.next_seed));

    if (single_rl_seat) {
        int rl_seat = rng_int(slot.next_seed, np);
        slot.rl_seat_mask = static_cast<uint8_t>(1u << rl_seat);
    } else {
        slot.rl_seat_mask = static_cast<uint8_t>((1u << np) - 1);
    }

    int sizes[NUM_CHAINS];
    compute_chain_sizes(slot.state.board, sizes);
    for (int p = 0; p < np; ++p) {
        slot.prev_nw[p] = relative_net_worth(slot.state, p, sizes);
        slot.prev_nw_valid[p] = 1;
    }
}

static void advance_bots_until_rl_or_done(EnvSlot& slot) {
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

static void write_slot_outputs(AcquireVecEnv* env, int idx) {
    EnvSlot& slot = env->slots[idx];
    float* obs = env->obs_buf.data() + static_cast<size_t>(idx) * OBS_DIM;
    float* obs_v2 = env->obs_v2_buf.data() + static_cast<size_t>(idx) * OBS_V2_DIM;
    uint8_t* mask = env->mask_buf.data() + static_cast<size_t>(idx) * ACTION_DIM;
    encode_observation(slot.state, obs);
    encode_observation_v2(slot.state, obs_v2);
    get_action_mask(slot.state, mask);
    env->actor_buf[idx] = get_active_decision_player(slot.state);
}

static float terminal_reward_for_player(const GameState& st, int p) {
    if (st.phase != PHASE_GAME_OVER) return 0.0f;
    // Count how many players tied for 1st
    int winners = 0;
    for (int q = 0; q < st.num_players; ++q) {
        if (st.winners_mask & (1u << q)) winners += 1;
    }
    bool won = (st.winners_mask & (1u << p)) != 0;
    float win_term = won ? (1.0f / static_cast<float>(winners)) : 0.0f;
    // Subtract 1 / num_players so expected win reward is 0 across 3, 4, 5, and 6 player tables
    float centered_win = win_term - (1.0f / static_cast<float>(st.num_players));

    // Graduated placement term in [-0.35, +0.35] so 2nd cleanly beats last
    float denom = static_cast<float>(st.num_players - 1);
    float rank_norm = 1.0f - 2.0f * (static_cast<float>(st.final_rank[p] - 1) / denom);
    return centered_win * 1.4f + rank_norm * 0.35f;
}

extern "C" {

int acq_obs_dim() { return OBS_DIM; }
int acq_obs_v2_dim() { return OBS_V2_DIM; }
int acq_action_dim() { return ACTION_DIM; }

void* acq_env_create(int num_envs, uint32_t seed, int num_threads) {
    auto* env = new AcquireVecEnv();
    env->num_envs = num_envs;
    env->num_threads = num_threads > 0 ? num_threads : 1;
    env->slots.resize(num_envs);
    env->obs_buf.resize(static_cast<size_t>(num_envs) * OBS_DIM, 0.0f);
    env->obs_v2_buf.resize(static_cast<size_t>(num_envs) * OBS_V2_DIM, 0.0f);
    env->mask_buf.resize(static_cast<size_t>(num_envs) * ACTION_DIM, 0);
    env->actor_buf.resize(num_envs, 0);

    uint32_t s = seed ? seed : 1337u;
    for (int i = 0; i < num_envs; ++i) {
        env->slots[i].next_seed = mix_seed(s) ^ static_cast<uint32_t>(i * 2654435761u + 17);
        reset_slot(env->slots[i], 0, DIFF_SHARP, false);
        advance_bots_until_rl_or_done(env->slots[i]);
        write_slot_outputs(env, i);
    }
    return env;
}

void acq_env_destroy(void* handle) {
    delete static_cast<AcquireVecEnv*>(handle);
}

void acq_env_reset_all(
    void* handle,
    int fixed_players,
    int opp_diff,
    int single_rl_seat
) {
    auto* env = static_cast<AcquireVecEnv*>(handle);
    for (int i = 0; i < env->num_envs; ++i) {
        reset_slot(env->slots[i], fixed_players, static_cast<uint8_t>(opp_diff), single_rl_seat != 0);
        advance_bots_until_rl_or_done(env->slots[i]);
        write_slot_outputs(env, i);
    }
}

void acq_env_get_obs(void* handle, float* out_obs) {
    auto* env = static_cast<AcquireVecEnv*>(handle);
    memcpy(out_obs, env->obs_buf.data(), sizeof(float) * env->obs_buf.size());
}

void acq_env_get_obs_v2(void* handle, float* out_obs_v2) {
    auto* env = static_cast<AcquireVecEnv*>(handle);
    memcpy(out_obs_v2, env->obs_v2_buf.data(), sizeof(float) * env->obs_v2_buf.size());
}

void acq_env_get_masks(void* handle, uint8_t* out_masks) {
    auto* env = static_cast<AcquireVecEnv*>(handle);
    memcpy(out_masks, env->mask_buf.data(), sizeof(uint8_t) * env->mask_buf.size());
}

void acq_env_get_actors(void* handle, int32_t* out_actors) {
    auto* env = static_cast<AcquireVecEnv*>(handle);
    memcpy(out_actors, env->actor_buf.data(), sizeof(int32_t) * env->actor_buf.size());
}

// Steps all envs in parallel (multi-threaded when num_threads > 1).
// Writes immediate shaping reward, done flag, and per-env final outcomes when episode ends.
void acq_env_step(
    void* handle,
    const int32_t* actions,
    float shaping_scale,
    int bot_prob_pct,
    float* out_rewards,
    uint8_t* out_dones,
    float* out_terminal_rewards, // size num_envs * MAX_PLAYERS (valid when done == 1)
    int32_t* out_num_players,    // size num_envs
    int32_t* out_winners_mask,   // size num_envs
    int32_t* out_turns           // size num_envs
) {
    auto* env = static_cast<AcquireVecEnv*>(handle);

    auto worker = [&](int start_i, int end_i) {
        for (int i = start_i; i < end_i; ++i) {
            EnvSlot& slot = env->slots[i];
            int acting = get_active_decision_player(slot.state);
            float reward = 0.0f;
            uint8_t done = 0;

            if (acting >= 0 && slot.state.phase != PHASE_GAME_OVER) {
                int act = actions[i];
                if (!apply_rl_action(slot.state, act)) {
                    // Fallback to first legal action to guarantee forward progress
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

                // Advance any non-RL seats immediately
                advance_bots_until_rl_or_done(slot);

                // Compute dense RELATIVE net-worth lead delta for acting player
                if (slot.state.phase != PHASE_GAME_OVER && shaping_scale > 0.0f) {
                    int sizes[NUM_CHAINS];
                    compute_chain_sizes(slot.state.board, sizes);
                    int curr_rel = relative_net_worth(slot.state, acting, sizes);
                    reward += shaping_scale * static_cast<float>(curr_rel - slot.prev_nw[acting]) / 10000.0f;
                    slot.prev_nw[acting] = curr_rel;
                }
            }

            if (slot.state.phase == PHASE_GAME_OVER) {
                done = 1;
                if (acting >= 0) {
                    reward += terminal_reward_for_player(slot.state, acting);
                }
                if (out_terminal_rewards) {
                    for (int p = 0; p < MAX_PLAYERS; ++p) {
                        out_terminal_rewards[i * MAX_PLAYERS + p] =
                            (p < slot.state.num_players) ? terminal_reward_for_player(slot.state, p) : 0.0f;
                    }
                }
                if (out_num_players) out_num_players[i] = slot.state.num_players;
                if (out_winners_mask) out_winners_mask[i] = slot.state.winners_mask;
                if (out_turns) out_turns[i] = slot.state.turn_number;

                // Sample whether next episode is self-play or RL-vs-bots
                bool use_bots = (bot_prob_pct > 0) && (rng_int(slot.next_seed, 100) < bot_prob_pct);
                uint8_t diff = slot.opp_diff;
                if (use_bots && bot_prob_pct < 100) {
                    // Mix casual/balanced/sharp heavily weighted toward sharp
                    int r = rng_int(slot.next_seed, 10);
                    diff = (r < 5) ? DIFF_SHARP : ((r < 8) ? DIFF_BALANCED : DIFF_CASUAL);
                }
                reset_slot(slot, slot.fixed_players, diff, use_bots);
                advance_bots_until_rl_or_done(slot);
            }

            out_rewards[i] = reward;
            out_dones[i] = done;
            write_slot_outputs(env, i);
        }
    };

    if (env->num_threads <= 1 || env->num_envs < 32) {
        worker(0, env->num_envs);
    } else {
        int chunk = (env->num_envs + env->num_threads - 1) / env->num_threads;
        std::vector<std::thread> threads;
        threads.reserve(env->num_threads);
        for (int t = 0; t < env->num_threads; ++t) {
            int s = t * chunk;
            int e = s + chunk;
            if (s >= env->num_envs) break;
            if (e > env->num_envs) e = env->num_envs;
            threads.emplace_back(worker, s, e);
        }
        for (auto& th : threads) th.join();
    }
}

// Fast headless bot-vs-bot benchmark & throughput check (zero Python overhead)
void acq_benchmark_bots(
    int num_games,
    int num_players,
    uint32_t seed,
    int seat0_diff,
    int others_diff,
    int* out_seat0_wins,
    int* out_total_steps,
    double* out_avg_turns,
    double* out_avg_seat0_cash
) {
    uint32_t rng = seed ? seed : 42u;
    int wins = 0;
    int total_steps = 0;
    double sum_turns = 0.0;
    double sum_cash = 0.0;

    GameState st;
    for (int g = 0; g < num_games; ++g) {
        int np = (num_players >= 3 && num_players <= 6) ? num_players : (3 + rng_int(rng, 4));
        reset_game(st, np, mix_seed(rng));
        int seat0 = g % np;
        while (st.phase != PHASE_GAME_OVER && st.step_count < MAX_STEPS_PER_GAME) {
            int actor = get_active_decision_player(st);
            if (actor < 0) break;
            uint8_t diff = static_cast<uint8_t>(actor == seat0 ? seat0_diff : others_diff);
            int act = choose_bot_action(st, diff);
            if (act < 0 || !apply_rl_action(st, act)) break;
        }
        if (st.winners_mask & (1u << seat0)) wins += 1;
        total_steps += st.step_count;
        sum_turns += st.turn_number;
        sum_cash += st.final_cash[seat0];
    }

    *out_seat0_wins = wins;
    *out_total_steps = total_steps;
    *out_avg_turns = num_games > 0 ? sum_turns / num_games : 0.0;
    *out_avg_seat0_cash = num_games > 0 ? sum_cash / num_games : 0.0;
}

// Generates a batch of (obs, mask, action) demonstrations from a scripted bot
// (used for optional fast Behavioral Cloning warm-start before PPO self-play).
void acq_collect_bc_batch(
    int num_samples,
    int fixed_players,
    uint32_t seed,
    int bot_diff,
    float* out_obs,
    uint8_t* out_masks,
    int32_t* out_actions
) {
    uint32_t rng = seed ? seed : 2026u;
    GameState st;
    int collected = 0;
    while (collected < num_samples) {
        int np = (fixed_players >= 3 && fixed_players <= 6)
                     ? fixed_players
                     : (3 + rng_int(rng, 4));
        reset_game(st, np, mix_seed(rng));
        while (st.phase != PHASE_GAME_OVER && st.step_count < MAX_STEPS_PER_GAME && collected < num_samples) {
            int actor = get_active_decision_player(st);
            if (actor < 0) break;
            int act = choose_bot_action(st, static_cast<uint8_t>(bot_diff));
            if (act < 0) break;
            // Record state before stepping
            encode_observation(st, out_obs + static_cast<size_t>(collected) * OBS_DIM);
            get_action_mask(st, out_masks + static_cast<size_t>(collected) * ACTION_DIM);
            out_actions[collected] = act;
            collected += 1;
            if (!apply_rl_action(st, act)) break;
        }
    }
}

// Single-state helper for cross-language parity tests against TypeScript
void acq_test_encode_reset(
    int num_players,
    uint32_t seed,
    float* out_obs,
    uint8_t* out_mask,
    uint8_t* out_board,
    uint8_t* out_hand0,
    int32_t* out_hand0_len
) {
    GameState st;
    reset_game(st, num_players, seed);
    encode_observation(st, out_obs);
    get_action_mask(st, out_mask);
    memcpy(out_board, st.board, NUM_TILES);
    memcpy(out_hand0, st.hand[0], HAND_SIZE);
    *out_hand0_len = st.hand_len[0];
}

// V2 BC batch generator (uses OBS_V2_DIM)
void acq_collect_bc_batch_v2(
    int num_samples,
    int fixed_players,
    uint32_t seed,
    int bot_diff,
    float* out_obs,
    uint8_t* out_masks,
    int32_t* out_actions
) {
    uint32_t rng = seed ? seed : 2026u;
    GameState st;
    int collected = 0;
    while (collected < num_samples) {
        int np = (fixed_players >= 3 && fixed_players <= 6)
                     ? fixed_players
                     : (3 + rng_int(rng, 4));
        reset_game(st, np, mix_seed(rng));
        while (st.phase != PHASE_GAME_OVER && st.step_count < MAX_STEPS_PER_GAME && collected < num_samples) {
            int actor = get_active_decision_player(st);
            if (actor < 0) break;
            int act = choose_bot_action(st, static_cast<uint8_t>(bot_diff));
            if (act < 0) break;
            encode_observation_v2(st, out_obs + static_cast<size_t>(collected) * OBS_V2_DIM);
            get_action_mask(st, out_masks + static_cast<size_t>(collected) * ACTION_DIM);
            out_actions[collected] = act;
            collected += 1;
            if (!apply_rl_action(st, act)) break;
        }
    }
}

// Multi-step mid-game V2 parity helper (steps forward with Sharp bot so mergers/chains/buys are covered)
void acq_test_encode_step_v2(
    int num_players,
    uint32_t seed,
    int steps,
    float* out_obs_v1,
    float* out_obs_v2,
    uint8_t* out_mask,
    int32_t* out_turn,
    int32_t* out_phase,
    int32_t* out_current_player,
    int32_t* out_actor,
    int32_t* out_bag_len,
    uint8_t* out_board,
    int32_t* out_cash,
    uint8_t* out_bank,
    uint8_t* out_shares,
    uint8_t* out_hand_lens,
    uint8_t* out_hands,
    int32_t* out_temp_bought,
    int32_t* out_temp_bought_total,
    int32_t* out_temp_bought_cost
) {
    GameState st;
    reset_game(st, num_players, seed);
    for (int i = 0; i < steps && st.phase != PHASE_GAME_OVER; ++i) {
        int act = choose_bot_action(st, DIFF_SHARP);
        if (act < 0 || !apply_rl_action(st, act)) break;
    }
    encode_observation(st, out_obs_v1);
    encode_observation_v2(st, out_obs_v2);
    get_action_mask(st, out_mask);
    *out_turn = st.turn_number;
    *out_phase = st.phase;
    *out_current_player = st.current_player;
    *out_actor = get_active_decision_player(st);
    *out_bag_len = st.bag_len;
    memcpy(out_board, st.board, NUM_TILES);
    for (int p = 0; p < MAX_PLAYERS; ++p) out_cash[p] = st.cash[p];
    memcpy(out_bank, st.bank_shares, NUM_CHAINS);
    memcpy(out_shares, st.shares, MAX_PLAYERS * NUM_CHAINS);
    memcpy(out_hand_lens, st.hand_len, MAX_PLAYERS);
    memcpy(out_hands, st.hand, MAX_PLAYERS * HAND_SIZE);
    for (int c = 0; c < NUM_CHAINS; ++c) out_temp_bought[c] = st.temp_bought[c];
    *out_temp_bought_total = st.temp_bought_total;
    *out_temp_bought_cost = st.temp_bought_cost;
}

} // extern "C"
