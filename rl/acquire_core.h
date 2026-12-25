#pragma once

#include <stdint.h>
#include <string.h>

#ifdef __CUDACC__
#define ACQ_HD __host__ __device__
#else
#define ACQ_HD inline
#endif

namespace acquire {

static constexpr int BOARD_COLS = 12;
static constexpr int BOARD_ROWS = 9;
static constexpr int NUM_TILES = BOARD_COLS * BOARD_ROWS; // 108
static constexpr int NUM_CHAINS = 7;
static constexpr int MAX_PLAYERS = 6;
static constexpr int HAND_SIZE = 6;
static constexpr int INITIAL_CASH = 6000;
static constexpr int TOTAL_SHARES_PER_CHAIN = 25;
static constexpr int MAX_SHARES_PER_TURN = 3;
static constexpr int SAFE_CHAIN_SIZE = 11;
static constexpr int END_GAME_CHAIN_SIZE = 41;
static constexpr int MAX_STEPS_PER_GAME = 1600;

// Shared specification constants (must stay identical to src/game/neuralPolicy.ts)
static constexpr int OBS_BOARD_OFFSET = 0;       // 108 * 9 = 972
static constexpr int OBS_HAND_OFFSET = 972;      // 108
static constexpr int OBS_CHAIN_OFFSET = 1080;    // 7 * 9 = 63
static constexpr int OBS_PLAYER_OFFSET = 1143;   // 6 * 13 = 78
static constexpr int OBS_GLOBAL_OFFSET = 1221;   // 27
static constexpr int OBS_DIM = 1248;

// V2 spatial (16x9x12) + tactical tabular (234) specification
// Must stay identical to src/game/neuralPolicy.ts
static constexpr int OBS_V2_SPATIAL_CH = 16;
static constexpr int OBS_V2_SPATIAL_DIM = OBS_V2_SPATIAL_CH * NUM_TILES; // 1728
static constexpr int OBS_V2_CHAIN_OFFSET = OBS_V2_SPATIAL_DIM;           // 1728 (7 * 16 = 112)
static constexpr int OBS_V2_CHAIN_STRIDE = 16;
static constexpr int OBS_V2_PLAYER_OFFSET = 1840;                        // 6 * 15 = 90
static constexpr int OBS_V2_PLAYER_STRIDE = 15;
static constexpr int OBS_V2_GLOBAL_OFFSET = 1930;                        // 32
static constexpr int OBS_V2_GLOBAL_DIM = 32;
static constexpr int OBS_V2_TAB_DIM =
    NUM_CHAINS * OBS_V2_CHAIN_STRIDE + MAX_PLAYERS * OBS_V2_PLAYER_STRIDE + OBS_V2_GLOBAL_DIM; // 234
static constexpr int OBS_V2_DIM = OBS_V2_SPATIAL_DIM + OBS_V2_TAB_DIM;                         // 1962

static constexpr int ACT_PLACE_OFFSET = 0;       // 0..107
static constexpr int ACT_SWAP_DEAD = 108;
static constexpr int ACT_SKIP_PLACE = 109;
static constexpr int ACT_CHAIN_OFFSET = 110;     // 110..116
static constexpr int ACT_BUY_OFFSET = 117;       // 117..123
static constexpr int ACT_FINISH_BUY = 124;
static constexpr int ACT_FINISH_BUY_END = 125;
static constexpr int ACT_MERGER_HOLD_ALL = 126;
static constexpr int ACT_MERGER_SELL_ONE = 127;
static constexpr int ACT_MERGER_TRADE_PAIR = 128;
static constexpr int ACT_MERGER_SELL_ALL = 129;
static constexpr int ACT_MERGER_TRADE_MAX = 130;
static constexpr int ACT_RESERVED = 131;
static constexpr int ACTION_DIM = 132;

// Board cell values
static constexpr uint8_t CELL_EMPTY = 0;
static constexpr uint8_t CELL_UNINC = 1;
// 2..8 => chain 0..6

// Chain IDs: 0 tower(T1), 1 luxor(T1), 2 american(T2), 3 worldwide(T2),
//            4 festival(T2), 5 imperial(T3), 6 continental(T3)
enum Phase : uint8_t {
    PHASE_PLACE_TILE = 0,
    PHASE_FOUND_CHAIN = 1,
    PHASE_CHOOSE_SURVIVOR = 2,
    PHASE_CHOOSE_NEXT_DEFUNCT = 3,
    PHASE_RESOLVE_MERGER = 4,
    PHASE_BUY_SHARES = 5,
    PHASE_GAME_OVER = 6
};

enum EndReason : uint8_t {
    END_NONE = 0,
    END_CHAIN_41 = 1,
    END_ALL_SAFE = 2,
    END_EXHAUSTED = 3
};

enum PlayStatus : uint8_t {
    STATUS_NORMAL = 0,
    STATUS_FOUND = 1,
    STATUS_GROW = 2,
    STATUS_MERGE = 3,
    STATUS_DEAD = 4,
    STATUS_BLOCKED = 5
};

enum Difficulty : uint8_t {
    DIFF_CASUAL = 0,
    DIFF_BALANCED = 1,
    DIFF_SHARP = 2,
    DIFF_RL = 3
};

ACQ_HD uint32_t rng_next(uint32_t& state) {
    // Mulberry32-compatible fast PRNG
    state += 0x6D2B79F5u;
    uint32_t t = state;
    t = (t ^ (t >> 15)) * (t | 1u);
    t ^= t + (t ^ (t >> 7)) * (t | 61u);
    return t ^ (t >> 14);
}

ACQ_HD int rng_int(uint32_t& state, int max_exclusive) {
    if (max_exclusive <= 1) return 0;
    return static_cast<int>(rng_next(state) % static_cast<uint32_t>(max_exclusive));
}

ACQ_HD int chain_tier(int chain_id) {
    if (chain_id <= 1) return 1;
    if (chain_id <= 4) return 2;
    return 3;
}

ACQ_HD int get_share_price(int chain_id, int size) {
    if (size < 2) return 0;
    int tier = chain_tier(chain_id); // 1, 2, 3
    int row = 0;
    if (size == 2) row = 0;
    else if (size == 3) row = 1;
    else if (size == 4) row = 2;
    else if (size == 5) row = 3;
    else if (size <= 10) row = 4;
    else if (size <= 20) row = 5;
    else if (size <= 30) row = 6;
    else if (size <= 40) row = 7;
    else row = 8;
    return (row + tier + 1) * 100;
}

ACQ_HD int round_up_100(int amount) {
    if (amount <= 0) return 0;
    return ((amount + 99) / 100) * 100;
}

struct PayoutResult {
    int amount[MAX_PLAYERS];
    uint8_t rank[MAX_PLAYERS]; // 0 none, 1=1st, 2=2nd, 3=T1, 4=T2, 5=1st+2nd
};

struct GameState {
    uint32_t rng_state;
    uint16_t turn_number;
    uint16_t step_count;
    uint8_t num_players;
    uint8_t current_player;
    uint8_t phase;
    uint8_t end_reason;
    uint8_t can_declare_end;
    uint8_t swapped_dead_this_turn;
    uint8_t board[NUM_TILES];
    uint8_t bag[NUM_TILES];
    uint8_t bag_len;
    int8_t bank_shares[NUM_CHAINS];

    int32_t cash[MAX_PLAYERS];
    int8_t shares[MAX_PLAYERS][NUM_CHAINS];
    uint8_t hand[MAX_PLAYERS][HAND_SIZE];
    uint8_t hand_len[MAX_PLAYERS];

    // Pending founding
    int8_t pending_found_tile;

    // Merger state
    int8_t merger_active;
    int8_t merger_placed_tile;
    uint8_t merger_adjacent_mask;
    int8_t merger_survivor;
    uint8_t merger_survivor_cand_mask;
    uint8_t merger_defunct_queue_mask;
    uint8_t merger_defunct_tie_mask;
    int8_t merger_current_defunct;
    int16_t merger_defunct_size;
    int16_t merger_defunct_price;
    int8_t merger_decision_order[MAX_PLAYERS];
    uint8_t merger_decision_len;
    uint8_t merger_decision_idx;

    // Micro-step state for sequential RESOLVE_MERGER & BUY_SHARES
    int8_t merger_pending_sell;
    int8_t merger_pending_trade;
    int8_t merger_pending_remaining;

    uint8_t temp_bought[NUM_CHAINS];
    uint8_t temp_bought_total;
    int32_t temp_bought_cost;

    // Final results
    int32_t final_cash[MAX_PLAYERS];
    uint8_t final_rank[MAX_PLAYERS];
    uint8_t winners_mask;
};

ACQ_HD void compute_chain_sizes(const uint8_t board[NUM_TILES], int sizes[NUM_CHAINS]) {
    for (int c = 0; c < NUM_CHAINS; ++c) sizes[c] = 0;
    for (int i = 0; i < NUM_TILES; ++i) {
        uint8_t v = board[i];
        if (v >= 2 && v < 2 + NUM_CHAINS) {
            sizes[v - 2] += 1;
        }
    }
}

ACQ_HD int get_neighbors(int tile_idx, int out[4]) {
    int col = tile_idx % BOARD_COLS;
    int row = tile_idx / BOARD_COLS;
    int n = 0;
    if (row > 0) out[n++] = (row - 1) * BOARD_COLS + col;
    if (row + 1 < BOARD_ROWS) out[n++] = (row + 1) * BOARD_COLS + col;
    if (col > 0) out[n++] = row * BOARD_COLS + (col - 1);
    if (col + 1 < BOARD_COLS) out[n++] = row * BOARD_COLS + (col + 1);
    return n;
}

ACQ_HD void sort_hand(uint8_t hand[HAND_SIZE], uint8_t len) {
    // Matches compareTilesForOrder: col ascending, then row ascending
    for (int i = 1; i < len; ++i) {
        uint8_t key = hand[i];
        int key_col = key % BOARD_COLS;
        int key_row = key / BOARD_COLS;
        int j = i - 1;
        while (j >= 0) {
            int jc = hand[j] % BOARD_COLS;
            int jr = hand[j] / BOARD_COLS;
            if (jc > key_col || (jc == key_col && jr > key_row)) {
                hand[j + 1] = hand[j];
                --j;
            } else {
                break;
            }
        }
        hand[j + 1] = key;
    }
}

ACQ_HD int collect_connected_uninc(const uint8_t board[NUM_TILES], int start_tile, uint8_t out_tiles[NUM_TILES]) {
    uint8_t visited[NUM_TILES];
    memset(visited, 0, sizeof(visited));
    uint8_t stack[NUM_TILES];
    int sp = 0;
    int count = 0;
    visited[start_tile] = 1;
    stack[sp++] = static_cast<uint8_t>(start_tile);
    while (sp > 0) {
        int curr = stack[--sp];
        int nb[4];
        int nb_n = get_neighbors(curr, nb);
        for (int i = 0; i < nb_n; ++i) {
            int n = nb[i];
            if (visited[n]) continue;
            if (board[n] == CELL_UNINC) {
                visited[n] = 1;
                out_tiles[count++] = static_cast<uint8_t>(n);
                stack[sp++] = static_cast<uint8_t>(n);
            }
        }
    }
    return count;
}

struct TileInfo {
    PlayStatus status;
    uint8_t adjacent_mask;
    uint8_t survivor_mask;
    uint8_t chain_id; // for grow
    uint8_t is_tie;
};

ACQ_HD TileInfo classify_tile(const uint8_t board[NUM_TILES], int tile_idx, const int sizes[NUM_CHAINS]) {
    TileInfo info;
    info.status = STATUS_NORMAL;
    info.adjacent_mask = 0;
    info.survivor_mask = 0;
    info.chain_id = 0;
    info.is_tie = 0;

    int nb[4];
    int nb_n = get_neighbors(tile_idx, nb);
    int adj_count = 0;
    int has_uninc = 0;
    for (int i = 0; i < nb_n; ++i) {
        uint8_t cell = board[nb[i]];
        if (cell == CELL_EMPTY) continue;
        if (cell == CELL_UNINC) {
            has_uninc = 1;
        } else if (cell >= 2 && cell < 2 + NUM_CHAINS) {
            uint8_t bit = static_cast<uint8_t>(1u << (cell - 2));
            if (!(info.adjacent_mask & bit)) {
                info.adjacent_mask |= bit;
                adj_count += 1;
            }
        }
    }

    if (adj_count >= 2) {
        int safe_count = 0;
        int max_size = 0;
        for (int c = 0; c < NUM_CHAINS; ++c) {
            if (info.adjacent_mask & (1u << c)) {
                if (sizes[c] >= SAFE_CHAIN_SIZE) safe_count += 1;
                if (sizes[c] > max_size) max_size = sizes[c];
            }
        }
        if (safe_count >= 2) {
            info.status = STATUS_DEAD;
            return info;
        }
        int cand_count = 0;
        for (int c = 0; c < NUM_CHAINS; ++c) {
            if ((info.adjacent_mask & (1u << c)) && sizes[c] == max_size) {
                info.survivor_mask |= static_cast<uint8_t>(1u << c);
                cand_count += 1;
            }
        }
        info.status = STATUS_MERGE;
        info.is_tie = cand_count > 1 ? 1 : 0;
        return info;
    }

    if (adj_count == 1) {
        for (int c = 0; c < NUM_CHAINS; ++c) {
            if (info.adjacent_mask & (1u << c)) {
                info.status = STATUS_GROW;
                info.chain_id = static_cast<uint8_t>(c);
                return info;
            }
        }
    }

    if (has_uninc) {
        int avail = 0;
        for (int c = 0; c < NUM_CHAINS; ++c) {
            if (sizes[c] == 0) avail += 1;
        }
        if (avail == 0) {
            info.status = STATUS_BLOCKED;
        } else {
            info.status = STATUS_FOUND;
        }
        return info;
    }

    info.status = STATUS_NORMAL;
    return info;
}

ACQ_HD uint8_t check_end_game(const int sizes[NUM_CHAINS]) {
    int active = 0;
    int all_safe = 1;
    for (int c = 0; c < NUM_CHAINS; ++c) {
        if (sizes[c] > 0) {
            active += 1;
            if (sizes[c] >= END_GAME_CHAIN_SIZE) return END_CHAIN_41;
            if (sizes[c] < SAFE_CHAIN_SIZE) all_safe = 0;
        }
    }
    if (active == 0) return END_NONE;
    if (all_safe) return END_ALL_SAFE;
    return END_NONE;
}

ACQ_HD PayoutResult calculate_chain_payouts(const GameState& st, int chain_id, int chain_size) {
    PayoutResult res;
    for (int p = 0; p < MAX_PLAYERS; ++p) {
        res.amount[p] = 0;
        res.rank[p] = 0;
    }
    int price = get_share_price(chain_id, chain_size);
    int majority = price * 10;
    int minority = price * 5;

    int max_shares = 0;
    for (int p = 0; p < st.num_players; ++p) {
        if (st.shares[p][chain_id] > max_shares) {
            max_shares = st.shares[p][chain_id];
        }
    }
    if (max_shares == 0) return res;

    int maj_count = 0;
    for (int p = 0; p < st.num_players; ++p) {
        if (st.shares[p][chain_id] == max_shares) maj_count += 1;
    }

    if (maj_count > 1) {
        int split = round_up_100((majority + minority) / maj_count);
        for (int p = 0; p < st.num_players; ++p) {
            if (st.shares[p][chain_id] == max_shares) {
                res.amount[p] = split;
                res.rank[p] = 3; // T1
            }
        }
        return res;
    }

    int sole_maj = -1;
    int second_max = 0;
    for (int p = 0; p < st.num_players; ++p) {
        int sh = st.shares[p][chain_id];
        if (sh == max_shares) sole_maj = p;
        else if (sh > second_max) second_max = sh;
    }

    if (sole_maj < 0) return res;

    if (second_max == 0) {
        res.amount[sole_maj] = majority + minority;
        res.rank[sole_maj] = 5; // 1st+2nd
        return res;
    }

    res.amount[sole_maj] = majority;
    res.rank[sole_maj] = 1; // 1st

    int min_count = 0;
    for (int p = 0; p < st.num_players; ++p) {
        if (st.shares[p][chain_id] == second_max) min_count += 1;
    }

    if (min_count == 1) {
        for (int p = 0; p < st.num_players; ++p) {
            if (st.shares[p][chain_id] == second_max) {
                res.amount[p] = minority;
                res.rank[p] = 2; // 2nd
            }
        }
    } else {
        int split = round_up_100(minority / min_count);
        for (int p = 0; p < st.num_players; ++p) {
            if (st.shares[p][chain_id] == second_max) {
                res.amount[p] = split;
                res.rank[p] = 4; // T2
            }
        }
    }
    return res;
}

ACQ_HD int estimate_net_worth(const GameState& st, int player_idx, const int sizes[NUM_CHAINS]) {
    int total = st.cash[player_idx];
    for (int c = 0; c < NUM_CHAINS; ++c) {
        if (sizes[c] > 0) {
            int sh = st.shares[player_idx][c];
            if (sh > 0) total += sh * get_share_price(c, sizes[c]);
            PayoutResult pr = calculate_chain_payouts(st, c, sizes[c]);
            total += pr.amount[player_idx];
        }
    }
    return total;
}

ACQ_HD int get_active_decision_player(const GameState& st) {
    if (st.phase == PHASE_GAME_OVER) return -1;
    if (st.phase == PHASE_RESOLVE_MERGER && st.merger_active) {
        if (st.merger_decision_idx < st.merger_decision_len) {
            return st.merger_decision_order[st.merger_decision_idx];
        }
        return -1;
    }
    return st.current_player;
}

ACQ_HD void reset_game(GameState& st, int num_players, uint32_t seed) {
    memset(&st, 0, sizeof(GameState));
    if (num_players < 3) num_players = 3;
    if (num_players > MAX_PLAYERS) num_players = MAX_PLAYERS;
    st.num_players = static_cast<uint8_t>(num_players);
    st.rng_state = seed ? seed : 0x9E3779B9u;
    st.turn_number = 1;
    st.step_count = 0;
    st.phase = PHASE_PLACE_TILE;
    st.end_reason = END_NONE;
    st.pending_found_tile = -1;
    st.merger_survivor = -1;
    st.merger_placed_tile = -1;
    st.merger_current_defunct = -1;

    for (int c = 0; c < NUM_CHAINS; ++c) {
        st.bank_shares[c] = TOTAL_SHARES_PER_CHAIN;
    }

    // Build and Fisher-Yates shuffle bag
    for (int i = 0; i < NUM_TILES; ++i) st.bag[i] = static_cast<uint8_t>(i);
    for (int i = NUM_TILES - 1; i > 0; --i) {
        int j = rng_int(st.rng_state, i + 1);
        uint8_t tmp = st.bag[i];
        st.bag[i] = st.bag[j];
        st.bag[j] = tmp;
    }
    st.bag_len = NUM_TILES;

    // Draw starter tiles & place on board
    uint8_t starters[MAX_PLAYERS];
    for (int p = 0; p < num_players; ++p) {
        starters[p] = st.bag[--st.bag_len];
    }
    // Sort starter tiles closest to 1A (col asc, row asc)
    for (int i = 1; i < num_players; ++i) {
        uint8_t key = starters[i];
        int kc = key % BOARD_COLS;
        int kr = key / BOARD_COLS;
        int j = i - 1;
        while (j >= 0) {
            int jc = starters[j] % BOARD_COLS;
            int jr = starters[j] / BOARD_COLS;
            if (jc > kc || (jc == kc && jr > kr)) {
                starters[j + 1] = starters[j];
                --j;
            } else {
                break;
            }
        }
        starters[j + 1] = key;
    }

    for (int p = 0; p < num_players; ++p) {
        st.board[starters[p]] = CELL_UNINC;
        st.cash[p] = INITIAL_CASH;
        st.hand_len[p] = 0;
        for (int t = 0; t < HAND_SIZE; ++t) {
            if (st.bag_len > 0) {
                st.hand[p][st.hand_len[p]++] = st.bag[--st.bag_len];
            }
        }
        sort_hand(st.hand[p], st.hand_len[p]);
    }

    int sizes[NUM_CHAINS];
    compute_chain_sizes(st.board, sizes);
    st.end_reason = check_end_game(sizes);
    st.can_declare_end = st.end_reason != END_NONE ? 1 : 0;
}

ACQ_HD void finalize_game_over(GameState& st, uint8_t reason) {
    int sizes[NUM_CHAINS];
    compute_chain_sizes(st.board, sizes);
    for (int c = 0; c < NUM_CHAINS; ++c) {
        if (sizes[c] > 0) {
            PayoutResult pr = calculate_chain_payouts(st, c, sizes[c]);
            int price = get_share_price(c, sizes[c]);
            for (int p = 0; p < st.num_players; ++p) {
                st.cash[p] += pr.amount[p];
                st.cash[p] += st.shares[p][c] * price;
            }
        }
    }

    int max_cash = -1000000000;
    for (int p = 0; p < st.num_players; ++p) {
        st.final_cash[p] = st.cash[p];
        if (st.final_cash[p] > max_cash) max_cash = st.final_cash[p];
    }

    st.winners_mask = 0;
    for (int p = 0; p < st.num_players; ++p) {
        int rank = 1;
        for (int q = 0; q < st.num_players; ++q) {
            if (st.final_cash[q] > st.final_cash[p]) rank += 1;
        }
        st.final_rank[p] = static_cast<uint8_t>(rank);
        if (st.final_cash[p] == max_cash) {
            st.winners_mask |= static_cast<uint8_t>(1u << p);
        }
    }

    st.phase = PHASE_GAME_OVER;
    st.end_reason = reason;
    st.merger_active = 0;
    st.pending_found_tile = -1;
}

ACQ_HD void advance_turn(GameState& st) {
    int cp = st.current_player;
    while (st.hand_len[cp] < HAND_SIZE && st.bag_len > 0) {
        st.hand[cp][st.hand_len[cp]++] = st.bag[--st.bag_len];
    }
    sort_hand(st.hand[cp], st.hand_len[cp]);

    for (int c = 0; c < NUM_CHAINS; ++c) st.temp_bought[c] = 0;
    st.temp_bought_total = 0;
    st.temp_bought_cost = 0;
    st.swapped_dead_this_turn = 0;
    st.pending_found_tile = -1;

    int sizes[NUM_CHAINS];
    compute_chain_sizes(st.board, sizes);
    st.end_reason = check_end_game(sizes);
    st.can_declare_end = st.end_reason != END_NONE ? 1 : 0;

    st.current_player = static_cast<uint8_t>((st.current_player + 1) % st.num_players);
    st.turn_number += 1;
    st.phase = PHASE_PLACE_TILE;

    if (st.hand_len[st.current_player] == 0 && st.bag_len == 0) {
        finalize_game_over(st, st.end_reason != END_NONE ? st.end_reason : static_cast<uint8_t>(END_EXHAUSTED));
    }
}

ACQ_HD void prepare_merger_decider(GameState& st) {
    int decider = st.merger_decision_order[st.merger_decision_idx];
    int defunct = st.merger_current_defunct;
    st.merger_pending_sell = 0;
    st.merger_pending_trade = 0;
    st.merger_pending_remaining = st.shares[decider][defunct];
}

ACQ_HD void finish_current_defunct_chain(GameState& st) {
    int defunct = st.merger_current_defunct;
    int survivor = st.merger_survivor;
    for (int i = 0; i < NUM_TILES; ++i) {
        if (st.board[i] == static_cast<uint8_t>(2 + defunct)) {
            st.board[i] = static_cast<uint8_t>(2 + survivor);
        }
    }
    st.merger_current_defunct = -1;
    st.merger_decision_len = 0;
    st.merger_decision_idx = 0;
    st.merger_pending_sell = 0;
    st.merger_pending_trade = 0;
    st.merger_pending_remaining = 0;
}

// Returns true if a shareholder decision is now pending (PHASE_RESOLVE_MERGER),
// or false if the defunct chain had no shareholders and was absorbed immediately.
ACQ_HD bool start_defunct_resolution(GameState& st, int defunct_id) {
    int sizes[NUM_CHAINS];
    compute_chain_sizes(st.board, sizes);
    int size = sizes[defunct_id];
    int price = get_share_price(defunct_id, size);
    PayoutResult pr = calculate_chain_payouts(st, defunct_id, size);
    for (int p = 0; p < st.num_players; ++p) {
        st.cash[p] += pr.amount[p];
    }

    st.merger_current_defunct = static_cast<int8_t>(defunct_id);
    st.merger_defunct_size = static_cast<int16_t>(size);
    st.merger_defunct_price = static_cast<int16_t>(price);
    st.merger_defunct_tie_mask = 0;
    st.merger_defunct_queue_mask &= static_cast<uint8_t>(~(1u << defunct_id));

    st.merger_decision_len = 0;
    for (int off = 0; off < st.num_players; ++off) {
        int p = (st.current_player + off) % st.num_players;
        if (st.shares[p][defunct_id] > 0) {
            st.merger_decision_order[st.merger_decision_len++] = static_cast<int8_t>(p);
        }
    }
    st.merger_decision_idx = 0;

    if (st.merger_decision_len == 0) {
        finish_current_defunct_chain(st);
        return false;
    }
    st.phase = PHASE_RESOLVE_MERGER;
    prepare_merger_decider(st);
    return true;
}

ACQ_HD void advance_defunct_queue(GameState& st) {
    // Iterative loop (no recursion) so CUDA/ptxas can compute static stack size
    for (int iter = 0; iter < NUM_CHAINS + 1; ++iter) {
        if (st.merger_defunct_queue_mask == 0) {
            int survivor = st.merger_survivor;
            uint8_t absorbing[NUM_TILES];
            int n = collect_connected_uninc(st.board, st.merger_placed_tile, absorbing);
            st.board[st.merger_placed_tile] = static_cast<uint8_t>(2 + survivor);
            for (int i = 0; i < n; ++i) {
                st.board[absorbing[i]] = static_cast<uint8_t>(2 + survivor);
            }
            int sizes[NUM_CHAINS];
            compute_chain_sizes(st.board, sizes);
            st.end_reason = check_end_game(sizes);
            st.can_declare_end = st.end_reason != END_NONE ? 1 : 0;
            st.merger_active = 0;
            st.merger_survivor = -1;
            st.merger_placed_tile = -1;
            for (int c = 0; c < NUM_CHAINS; ++c) st.temp_bought[c] = 0;
            st.temp_bought_total = 0;
            st.temp_bought_cost = 0;
            st.phase = PHASE_BUY_SHARES;
            return;
        }

        int sizes[NUM_CHAINS];
        compute_chain_sizes(st.board, sizes);
        int max_defunct = 0;
        for (int c = 0; c < NUM_CHAINS; ++c) {
            if ((st.merger_defunct_queue_mask & (1u << c)) && sizes[c] > max_defunct) {
                max_defunct = sizes[c];
            }
        }
        uint8_t tie_mask = 0;
        int tie_count = 0;
        int single = -1;
        for (int c = 0; c < NUM_CHAINS; ++c) {
            if ((st.merger_defunct_queue_mask & (1u << c)) && sizes[c] == max_defunct) {
                tie_mask |= static_cast<uint8_t>(1u << c);
                tie_count += 1;
                single = c;
            }
        }
        if (tie_count == 1) {
            if (start_defunct_resolution(st, single)) {
                return;
            }
            continue;
        }
        st.merger_defunct_tie_mask = tie_mask;
        st.merger_current_defunct = -1;
        st.phase = PHASE_CHOOSE_NEXT_DEFUNCT;
        return;
    }
}

ACQ_HD void begin_merger_with_survivor(GameState& st, int survivor_id) {
    st.merger_survivor = static_cast<int8_t>(survivor_id);
    st.merger_survivor_cand_mask = 0;
    st.merger_defunct_queue_mask = static_cast<uint8_t>(st.merger_adjacent_mask & ~(1u << survivor_id));
    advance_defunct_queue(st);
}

ACQ_HD void commit_merger_decision(GameState& st) {
    int decider = st.merger_decision_order[st.merger_decision_idx];
    int defunct = st.merger_current_defunct;
    int survivor = st.merger_survivor;
    int owned = st.shares[decider][defunct];
    int trade = st.merger_pending_trade;
    int sell = st.merger_pending_sell;
    int received = trade / 2;
    int held = owned - sell - trade;

    st.shares[decider][defunct] = static_cast<int8_t>(held);
    st.bank_shares[defunct] = static_cast<int8_t>(st.bank_shares[defunct] + sell + trade);
    st.cash[decider] += sell * st.merger_defunct_price;
    if (received > 0) {
        st.bank_shares[survivor] = static_cast<int8_t>(st.bank_shares[survivor] - received);
        st.shares[decider][survivor] = static_cast<int8_t>(st.shares[decider][survivor] + received);
    }

    st.merger_decision_idx += 1;
    if (st.merger_decision_idx >= st.merger_decision_len) {
        finish_current_defunct_chain(st);
        advance_defunct_queue(st);
    } else {
        prepare_merger_decider(st);
    }
}

ACQ_HD void commit_buy_shares(GameState& st, bool declare_end) {
    int cp = st.current_player;
    for (int c = 0; c < NUM_CHAINS; ++c) {
        if (st.temp_bought[c] > 0) {
            st.bank_shares[c] = static_cast<int8_t>(st.bank_shares[c] - st.temp_bought[c]);
            st.shares[cp][c] = static_cast<int8_t>(st.shares[cp][c] + st.temp_bought[c]);
        }
    }
    st.cash[cp] -= st.temp_bought_cost;
    for (int c = 0; c < NUM_CHAINS; ++c) st.temp_bought[c] = 0;
    st.temp_bought_total = 0;
    st.temp_bought_cost = 0;

    if (declare_end && st.can_declare_end && st.end_reason != END_NONE) {
        finalize_game_over(st, st.end_reason);
        return;
    }
    advance_turn(st);
}

ACQ_HD int get_action_mask(const GameState& st, uint8_t mask[ACTION_DIM]) {
    memset(mask, 0, ACTION_DIM);
    if (st.phase == PHASE_GAME_OVER) return 0;

    int actor = get_active_decision_player(st);
    if (actor < 0) return 0;

    int sizes[NUM_CHAINS];
    compute_chain_sizes(st.board, sizes);
    int legal_count = 0;

    switch (st.phase) {
        case PHASE_PLACE_TILE: {
            int playable = 0;
            int dead_count = 0;
            for (int i = 0; i < st.hand_len[actor]; ++i) {
                int tid = st.hand[actor][i];
                TileInfo info = classify_tile(st.board, tid, sizes);
                if (info.status == STATUS_DEAD) {
                    dead_count += 1;
                } else if (info.status == STATUS_BLOCKED) {
                    // blocked
                } else {
                    mask[ACT_PLACE_OFFSET + tid] = 1;
                    playable += 1;
                    legal_count += 1;
                }
            }
            if (dead_count > 0 && !st.swapped_dead_this_turn && st.bag_len > 0) {
                mask[ACT_SWAP_DEAD] = 1;
                legal_count += 1;
            }
            if (playable == 0) {
                mask[ACT_SKIP_PLACE] = 1;
                legal_count += 1;
            }
            break;
        }
        case PHASE_FOUND_CHAIN: {
            for (int c = 0; c < NUM_CHAINS; ++c) {
                if (sizes[c] == 0) {
                    mask[ACT_CHAIN_OFFSET + c] = 1;
                    legal_count += 1;
                }
            }
            break;
        }
        case PHASE_CHOOSE_SURVIVOR: {
            for (int c = 0; c < NUM_CHAINS; ++c) {
                if (st.merger_survivor_cand_mask & (1u << c)) {
                    mask[ACT_CHAIN_OFFSET + c] = 1;
                    legal_count += 1;
                }
            }
            break;
        }
        case PHASE_CHOOSE_NEXT_DEFUNCT: {
            for (int c = 0; c < NUM_CHAINS; ++c) {
                if (st.merger_defunct_tie_mask & (1u << c)) {
                    mask[ACT_CHAIN_OFFSET + c] = 1;
                    legal_count += 1;
                }
            }
            break;
        }
        case PHASE_RESOLVE_MERGER: {
            int rem = st.merger_pending_remaining;
            int surv = st.merger_survivor;
            int surv_bank_left = st.bank_shares[surv] - (st.merger_pending_trade / 2);
            mask[ACT_MERGER_HOLD_ALL] = 1;
            legal_count += 1;
            if (rem >= 1) {
                mask[ACT_MERGER_SELL_ONE] = 1;
                mask[ACT_MERGER_SELL_ALL] = 1;
                legal_count += 2;
            }
            if (rem >= 2 && surv_bank_left >= 1) {
                mask[ACT_MERGER_TRADE_PAIR] = 1;
                mask[ACT_MERGER_TRADE_MAX] = 1;
                legal_count += 2;
            }
            break;
        }
        case PHASE_BUY_SHARES: {
            int eff_cash = st.cash[actor] - st.temp_bought_cost;
            if (st.temp_bought_total < MAX_SHARES_PER_TURN) {
                for (int c = 0; c < NUM_CHAINS; ++c) {
                    if (sizes[c] > 0 && st.bank_shares[c] > st.temp_bought[c]) {
                        int price = get_share_price(c, sizes[c]);
                        if (price > 0 && price <= eff_cash) {
                            mask[ACT_BUY_OFFSET + c] = 1;
                            legal_count += 1;
                        }
                    }
                }
            }
            mask[ACT_FINISH_BUY] = 1;
            legal_count += 1;
            if (st.can_declare_end && st.end_reason != END_NONE) {
                mask[ACT_FINISH_BUY_END] = 1;
                legal_count += 1;
            }
            break;
        }
        default:
            break;
    }
    return legal_count;
}

ACQ_HD bool apply_rl_action(GameState& st, int action) {
    if (st.phase == PHASE_GAME_OVER || action < 0 || action >= ACTION_DIM) return false;
    uint8_t mask[ACTION_DIM];
    if (get_action_mask(st, mask) == 0 || !mask[action]) return false;

    st.step_count += 1;
    if (st.step_count >= MAX_STEPS_PER_GAME) {
        finalize_game_over(st, END_EXHAUSTED);
        return true;
    }

    int actor = get_active_decision_player(st);
    int sizes[NUM_CHAINS];
    compute_chain_sizes(st.board, sizes);

    switch (st.phase) {
        case PHASE_PLACE_TILE: {
            if (action == ACT_SWAP_DEAD) {
                uint8_t new_hand[HAND_SIZE];
                int new_len = 0;
                int dead_removed = 0;
                for (int i = 0; i < st.hand_len[actor]; ++i) {
                    uint8_t t = st.hand[actor][i];
                    if (classify_tile(st.board, t, sizes).status == STATUS_DEAD) {
                        dead_removed += 1;
                    } else {
                        new_hand[new_len++] = t;
                    }
                }
                for (int i = 0; i < dead_removed && st.bag_len > 0 && new_len < HAND_SIZE; ++i) {
                    new_hand[new_len++] = st.bag[--st.bag_len];
                }
                st.hand_len[actor] = static_cast<uint8_t>(new_len);
                for (int i = 0; i < new_len; ++i) st.hand[actor][i] = new_hand[i];
                sort_hand(st.hand[actor], st.hand_len[actor]);
                st.swapped_dead_this_turn = 1;
                return true;
            }
            if (action == ACT_SKIP_PLACE) {
                for (int c = 0; c < NUM_CHAINS; ++c) st.temp_bought[c] = 0;
                st.temp_bought_total = 0;
                st.temp_bought_cost = 0;
                st.phase = PHASE_BUY_SHARES;
                return true;
            }
            int tid = action - ACT_PLACE_OFFSET;
            // Remove from hand
            int found_idx = -1;
            for (int i = 0; i < st.hand_len[actor]; ++i) {
                if (st.hand[actor][i] == tid) { found_idx = i; break; }
            }
            if (found_idx < 0) return false;
            for (int i = found_idx; i + 1 < st.hand_len[actor]; ++i) {
                st.hand[actor][i] = st.hand[actor][i + 1];
            }
            st.hand_len[actor] -= 1;

            TileInfo info = classify_tile(st.board, tid, sizes);
            if (info.status == STATUS_NORMAL) {
                st.board[tid] = CELL_UNINC;
                for (int c = 0; c < NUM_CHAINS; ++c) st.temp_bought[c] = 0;
                st.temp_bought_total = 0;
                st.temp_bought_cost = 0;
                st.phase = PHASE_BUY_SHARES;
                return true;
            }
            if (info.status == STATUS_FOUND) {
                st.board[tid] = CELL_UNINC;
                st.pending_found_tile = static_cast<int8_t>(tid);
                st.phase = PHASE_FOUND_CHAIN;
                return true;
            }
            if (info.status == STATUS_GROW) {
                uint8_t absorbing[NUM_TILES];
                int n = collect_connected_uninc(st.board, tid, absorbing);
                st.board[tid] = static_cast<uint8_t>(2 + info.chain_id);
                for (int i = 0; i < n; ++i) {
                    st.board[absorbing[i]] = static_cast<uint8_t>(2 + info.chain_id);
                }
                int new_sizes[NUM_CHAINS];
                compute_chain_sizes(st.board, new_sizes);
                st.end_reason = check_end_game(new_sizes);
                st.can_declare_end = st.end_reason != END_NONE ? 1 : 0;
                for (int c = 0; c < NUM_CHAINS; ++c) st.temp_bought[c] = 0;
                st.temp_bought_total = 0;
                st.temp_bought_cost = 0;
                st.phase = PHASE_BUY_SHARES;
                return true;
            }
            // Merger
            st.board[tid] = CELL_UNINC;
            st.merger_active = 1;
            st.merger_placed_tile = static_cast<int8_t>(tid);
            st.merger_adjacent_mask = info.adjacent_mask;
            st.merger_survivor = -1;
            st.merger_survivor_cand_mask = info.survivor_mask;
            st.merger_defunct_queue_mask = 0;
            st.merger_defunct_tie_mask = 0;
            st.merger_current_defunct = -1;
            if (info.is_tie) {
                st.phase = PHASE_CHOOSE_SURVIVOR;
                return true;
            }
            for (int c = 0; c < NUM_CHAINS; ++c) {
                if (info.survivor_mask & (1u << c)) {
                    begin_merger_with_survivor(st, c);
                    return true;
                }
            }
            return false;
        }
        case PHASE_FOUND_CHAIN: {
            int cid = action - ACT_CHAIN_OFFSET;
            int anchor = st.pending_found_tile;
            uint8_t conn[NUM_TILES];
            int n = collect_connected_uninc(st.board, anchor, conn);
            st.board[anchor] = static_cast<uint8_t>(2 + cid);
            for (int i = 0; i < n; ++i) st.board[conn[i]] = static_cast<uint8_t>(2 + cid);
            if (st.bank_shares[cid] > 0) {
                st.bank_shares[cid] -= 1;
                st.shares[actor][cid] += 1;
            }
            int new_sizes[NUM_CHAINS];
            compute_chain_sizes(st.board, new_sizes);
            st.end_reason = check_end_game(new_sizes);
            st.can_declare_end = st.end_reason != END_NONE ? 1 : 0;
            st.pending_found_tile = -1;
            for (int c = 0; c < NUM_CHAINS; ++c) st.temp_bought[c] = 0;
            st.temp_bought_total = 0;
            st.temp_bought_cost = 0;
            st.phase = PHASE_BUY_SHARES;
            return true;
        }
        case PHASE_CHOOSE_SURVIVOR: {
            int cid = action - ACT_CHAIN_OFFSET;
            begin_merger_with_survivor(st, cid);
            return true;
        }
        case PHASE_CHOOSE_NEXT_DEFUNCT: {
            int cid = action - ACT_CHAIN_OFFSET;
            if (!start_defunct_resolution(st, cid)) {
                advance_defunct_queue(st);
            }
            return true;
        }
        case PHASE_RESOLVE_MERGER: {
            if (action == ACT_MERGER_HOLD_ALL) {
                commit_merger_decision(st);
                return true;
            }
            if (action == ACT_MERGER_SELL_ONE) {
                st.merger_pending_sell += 1;
                st.merger_pending_remaining -= 1;
            } else if (action == ACT_MERGER_TRADE_PAIR) {
                st.merger_pending_trade += 2;
                st.merger_pending_remaining -= 2;
            } else if (action == ACT_MERGER_SELL_ALL) {
                st.merger_pending_sell += st.merger_pending_remaining;
                st.merger_pending_remaining = 0;
            } else if (action == ACT_MERGER_TRADE_MAX) {
                int surv_bank_left = st.bank_shares[st.merger_survivor] - (st.merger_pending_trade / 2);
                int max_pairs = st.merger_pending_remaining / 2;
                if (surv_bank_left < max_pairs) max_pairs = surv_bank_left;
                st.merger_pending_trade += static_cast<int8_t>(max_pairs * 2);
                st.merger_pending_remaining -= static_cast<int8_t>(max_pairs * 2);
            }
            if (st.merger_pending_remaining <= 0) {
                commit_merger_decision(st);
            }
            return true;
        }
        case PHASE_BUY_SHARES: {
            if (action == ACT_FINISH_BUY) {
                commit_buy_shares(st, false);
                return true;
            }
            if (action == ACT_FINISH_BUY_END) {
                commit_buy_shares(st, true);
                return true;
            }
            int cid = action - ACT_BUY_OFFSET;
            int price = get_share_price(cid, sizes[cid]);
            st.temp_bought[cid] += 1;
            st.temp_bought_total += 1;
            st.temp_bought_cost += price;

            // Auto-commit when 3 shares picked and player cannot declare end game
            if (st.temp_bought_total >= MAX_SHARES_PER_TURN && !(st.can_declare_end && st.end_reason != END_NONE)) {
                commit_buy_shares(st, false);
            }
            return true;
        }
        default:
            return false;
    }
}

ACQ_HD void encode_observation(const GameState& st, float out[OBS_DIM]) {
    memset(out, 0, sizeof(float) * OBS_DIM);
    int viewer = get_active_decision_player(st);
    if (viewer < 0) viewer = st.current_player;

    int sizes[NUM_CHAINS];
    compute_chain_sizes(st.board, sizes);

    // 1. Board one-hot [0..971]
    for (int i = 0; i < NUM_TILES; ++i) {
        uint8_t cell = st.board[i];
        if (cell < 9) {
            out[OBS_BOARD_OFFSET + i * 9 + cell] = 1.0f;
        }
    }

    // 2. Viewer hand [972..1079]
    for (int i = 0; i < st.hand_len[viewer]; ++i) {
        int tid = st.hand[viewer][i];
        if (tid >= 0 && tid < NUM_TILES) {
            out[OBS_HAND_OFFSET + tid] = 1.0f;
        }
    }

    // 3. Chain summaries [1080..1142]
    for (int c = 0; c < NUM_CHAINS; ++c) {
        int off = OBS_CHAIN_OFFSET + c * 9;
        int sz = sizes[c];
        int price = get_share_price(c, sz);
        int max_opp = 0;
        for (int p = 0; p < st.num_players; ++p) {
            if (p != viewer && st.shares[p][c] > max_opp) max_opp = st.shares[p][c];
        }
        int bank_left = st.bank_shares[c] - (st.phase == PHASE_BUY_SHARES ? st.temp_bought[c] : 0);
        int my_sh = st.shares[viewer][c] + (st.phase == PHASE_BUY_SHARES ? st.temp_bought[c] : 0);

        out[off + 0] = sz > 0 ? 1.0f : 0.0f;
        out[off + 1] = sz / 41.0f;
        out[off + 2] = price / 1200.0f;
        out[off + 3] = bank_left / 25.0f;
        out[off + 4] = sz >= SAFE_CHAIN_SIZE ? 1.0f : 0.0f;
        out[off + 5] = chain_tier(c) / 3.0f;
        out[off + 6] = my_sh / 25.0f;
        out[off + 7] = max_opp / 25.0f;
        out[off + 8] = (st.phase == PHASE_BUY_SHARES ? st.temp_bought[c] : 0) / 3.0f;
    }

    // 4. Egocentric players [1143..1220]
    for (int rel = 0; rel < st.num_players; ++rel) {
        int p = (viewer + rel) % st.num_players;
        int off = OBS_PLAYER_OFFSET + rel * 13;
        int eff_cash = st.cash[p] - ((rel == 0 && st.phase == PHASE_BUY_SHARES) ? st.temp_bought_cost : 0);
        int nw = estimate_net_worth(st, p, sizes);
        int total_sh = 0;
        for (int c = 0; c < NUM_CHAINS; ++c) total_sh += st.shares[p][c];

        out[off + 0] = 1.0f;
        out[off + 1] = (p == st.current_player) ? 1.0f : 0.0f;
        out[off + 2] = eff_cash / 20000.0f;
        out[off + 3] = nw / 30000.0f;
        out[off + 4] = st.hand_len[p] / 6.0f;
        out[off + 5] = total_sh / 50.0f;
        for (int c = 0; c < NUM_CHAINS; ++c) {
            int sh = st.shares[p][c] + ((rel == 0 && st.phase == PHASE_BUY_SHARES) ? st.temp_bought[c] : 0);
            out[off + 6 + c] = sh / 25.0f;
        }
    }

    // 5. Global & phase context [1221..1247]
    if (st.phase < 6) {
        out[OBS_GLOBAL_OFFSET + st.phase] = 1.0f;
    }
    float turn_norm = st.turn_number / 80.0f;
    if (turn_norm > 1.5f) turn_norm = 1.5f;
    out[OBS_GLOBAL_OFFSET + 6] = turn_norm;
    out[OBS_GLOBAL_OFFSET + 7] = st.bag_len / 108.0f;
    out[OBS_GLOBAL_OFFSET + 8] = (st.num_players - 3) / 3.0f;
    out[OBS_GLOBAL_OFFSET + 9] = st.can_declare_end ? 1.0f : 0.0f;
    out[OBS_GLOBAL_OFFSET + 10] = st.swapped_dead_this_turn ? 1.0f : 0.0f;
    out[OBS_GLOBAL_OFFSET + 11] = (st.phase == PHASE_BUY_SHARES) ? (MAX_SHARES_PER_TURN - st.temp_bought_total) / 3.0f : 0.0f;
    out[OBS_GLOBAL_OFFSET + 12] = (st.merger_active && st.merger_survivor >= 0) ? (st.merger_survivor + 1) / 7.0f : 0.0f;
    if (st.merger_active && st.merger_survivor >= 0 && st.merger_survivor < NUM_CHAINS) {
        out[OBS_GLOBAL_OFFSET + 13 + st.merger_survivor] = 1.0f;
    }
    if (st.merger_active && st.merger_current_defunct >= 0) {
        out[OBS_GLOBAL_OFFSET + 20] = (st.merger_current_defunct + 1) / 7.0f;
        out[OBS_GLOBAL_OFFSET + 21] = st.merger_defunct_price / 1200.0f;
        if (st.merger_survivor >= 0) {
            out[OBS_GLOBAL_OFFSET + 22] = get_share_price(st.merger_survivor, sizes[st.merger_survivor]) / 1200.0f;
            int surv_bank_left = st.bank_shares[st.merger_survivor] - (st.merger_pending_trade / 2);
            int max_pairs = st.merger_pending_remaining / 2;
            if (surv_bank_left < max_pairs) max_pairs = surv_bank_left;
            out[OBS_GLOBAL_OFFSET + 24] = max_pairs / 12.0f;
        }
        out[OBS_GLOBAL_OFFSET + 23] = st.merger_pending_remaining / 25.0f;
    }
    int q_count = 0;
    for (int c = 0; c < NUM_CHAINS; ++c) {
        if (st.merger_defunct_queue_mask & (1u << c)) q_count += 1;
    }
    out[OBS_GLOBAL_OFFSET + 25] = q_count / 3.0f;
    out[OBS_GLOBAL_OFFSET + 26] = (st.end_reason == END_CHAIN_41) ? 1.0f : (st.end_reason == END_ALL_SAFE ? 0.5f : 0.0f);
}

ACQ_HD float acq_clamp_f(float x, float lo, float hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

ACQ_HD int get_eff_shareholder_rank_code(const int eff_shares[MAX_PLAYERS], int num_players, int target_p) {
    int my_sh = eff_shares[target_p];
    if (my_sh <= 0) return 0; // none
    int max_sh = 0;
    for (int p = 0; p < num_players; ++p) {
        if (eff_shares[p] > max_sh) max_sh = eff_shares[p];
    }
    if (my_sh == max_sh) {
        int cnt = 0;
        for (int p = 0; p < num_players; ++p) {
            if (eff_shares[p] == max_sh) cnt += 1;
        }
        return cnt > 1 ? 3 : 1; // T1 or 1st
    }
    int first_cnt = 0;
    int second_max = 0;
    for (int p = 0; p < num_players; ++p) {
        int sh = eff_shares[p];
        if (sh == max_sh) first_cnt += 1;
        else if (sh > second_max) second_max = sh;
    }
    if (first_cnt > 1 || my_sh != second_max) return 0;
    int sec_cnt = 0;
    for (int p = 0; p < num_players; ++p) {
        if (eff_shares[p] == second_max) sec_cnt += 1;
    }
    return sec_cnt > 1 ? 4 : 2; // T2 or 2nd
}

// V2 observation encoder: channel-major [16, 9, 12] spatial planes + 234 tactical tabular features.
ACQ_HD void encode_observation_v2(const GameState& st, float out[OBS_V2_DIM]) {
    memset(out, 0, sizeof(float) * OBS_V2_DIM);
    int viewer = get_active_decision_player(st);
    if (viewer < 0) viewer = st.current_player;

    int sizes[NUM_CHAINS];
    compute_chain_sizes(st.board, sizes);

    // 1. Spatial board tensor [16, 9, 12] -> channel-major out[ch * 108 + tile_idx]
    for (int i = 0; i < NUM_TILES; ++i) {
        uint8_t cell = st.board[i];
        if (cell < 9) {
            out[cell * NUM_TILES + i] = 1.0f;
        }
        if (cell >= 2 && cell < 2 + NUM_CHAINS) {
            if (sizes[cell - 2] >= SAFE_CHAIN_SIZE) {
                out[14 * NUM_TILES + i] = 1.0f;
            }
        } else if (cell == CELL_EMPTY) {
            TileInfo info = classify_tile(st.board, i, sizes);
            if (info.status == STATUS_MERGE) {
                out[15 * NUM_TILES + i] = 1.0f;
            }
        }
    }

    // Viewer hand planes (ch 9..13) and tactical chain touch mask
    uint8_t hand_chain_mask = 0;
    for (int i = 0; i < st.hand_len[viewer]; ++i) {
        int tid = st.hand[viewer][i];
        if (tid < 0 || tid >= NUM_TILES) continue;
        out[9 * NUM_TILES + tid] = 1.0f;
        TileInfo info = classify_tile(st.board, tid, sizes);
        if (info.status == STATUS_FOUND) {
            out[10 * NUM_TILES + tid] = 1.0f;
        } else if (info.status == STATUS_GROW) {
            out[11 * NUM_TILES + tid] = 1.0f;
            hand_chain_mask |= static_cast<uint8_t>(1u << info.chain_id);
        } else if (info.status == STATUS_MERGE) {
            out[12 * NUM_TILES + tid] = 1.0f;
            hand_chain_mask |= info.adjacent_mask;
        } else if (info.status == STATUS_DEAD || info.status == STATUS_BLOCKED) {
            out[13 * NUM_TILES + tid] = 1.0f;
        }
    }

    // 2. Chain tactical summaries [1728..1839] (7 * 16)
    int is_buy = (st.phase == PHASE_BUY_SHARES) ? 1 : 0;
    int active_chains = 0;
    int safe_chains = 0;
    for (int c = 0; c < NUM_CHAINS; ++c) {
        int off = OBS_V2_CHAIN_OFFSET + c * OBS_V2_CHAIN_STRIDE;
        int sz = sizes[c];
        if (sz > 0) active_chains += 1;
        if (sz >= SAFE_CHAIN_SIZE) safe_chains += 1;
        int price = get_share_price(c, sz);
        int eff_shares[MAX_PLAYERS];
        int max_opp = 0;
        for (int p = 0; p < st.num_players; ++p) {
            int sh = st.shares[p][c] + ((p == viewer && is_buy) ? st.temp_bought[c] : 0);
            eff_shares[p] = sh;
            if (p != viewer && sh > max_opp) max_opp = sh;
        }
        int my_sh = eff_shares[viewer];
        int bank_left = st.bank_shares[c] - (is_buy ? st.temp_bought[c] : 0);
        int rank_code = get_eff_shareholder_rank_code(eff_shares, st.num_players, viewer);

        out[off + 0] = sz > 0 ? 1.0f : 0.0f;
        out[off + 1] = sz / 41.0f;
        out[off + 2] = price / 1200.0f;
        out[off + 3] = bank_left / 25.0f;
        out[off + 4] = sz >= SAFE_CHAIN_SIZE ? 1.0f : 0.0f;
        out[off + 5] = chain_tier(c) / 3.0f;
        out[off + 6] = my_sh / 25.0f;
        out[off + 7] = max_opp / 25.0f;
        out[off + 8] = (is_buy ? st.temp_bought[c] : 0) / 3.0f;
        out[off + 9] = rank_code == 1 ? 1.0f : 0.0f;
        out[off + 10] = rank_code == 3 ? 1.0f : 0.0f;
        out[off + 11] = rank_code == 2 ? 1.0f : 0.0f;
        out[off + 12] = rank_code == 4 ? 1.0f : 0.0f;
        out[off + 13] = acq_clamp_f((max_opp - my_sh) / 10.0f, -1.0f, 1.0f);
        out[off + 14] = (hand_chain_mask & (1u << c)) ? 1.0f : 0.0f;
        out[off + 15] = sz > 0 ? acq_clamp_f((price * 10.0f) / 12000.0f, 0.0f, 1.0f) : 0.0f;
    }

    // Precompute player net worth & effective cash for relative features
    int nw_arr[MAX_PLAYERS];
    int eff_cash_arr[MAX_PLAYERS];
    int max_table_cash = 0;
    for (int p = 0; p < st.num_players; ++p) {
        nw_arr[p] = estimate_net_worth(st, p, sizes);
        int ec = st.cash[p] - ((p == viewer && is_buy) ? st.temp_bought_cost : 0);
        eff_cash_arr[p] = ec;
        if (p == 0 || ec > max_table_cash) max_table_cash = ec;
    }
    int viewer_nw = nw_arr[viewer];
    int best_opp_nw = viewer_nw;
    int has_opp = 0;
    int viewer_nw_rank = 0;
    for (int p = 0; p < st.num_players; ++p) {
        if (p == viewer) continue;
        if (!has_opp || nw_arr[p] > best_opp_nw) {
            best_opp_nw = nw_arr[p];
            has_opp = 1;
        }
        if (nw_arr[p] > viewer_nw) viewer_nw_rank += 1;
    }

    // 3. Egocentric players [1840..1929] (6 * 15)
    for (int rel = 0; rel < st.num_players; ++rel) {
        int p = (viewer + rel) % st.num_players;
        int off = OBS_V2_PLAYER_OFFSET + rel * OBS_V2_PLAYER_STRIDE;
        int eff_cash = eff_cash_arr[p];
        int nw = nw_arr[p];
        int total_sh = 0;
        for (int c = 0; c < NUM_CHAINS; ++c) total_sh += st.shares[p][c];

        out[off + 0] = 1.0f;
        out[off + 1] = (p == st.current_player) ? 1.0f : 0.0f;
        out[off + 2] = eff_cash / 20000.0f;
        out[off + 3] = nw / 30000.0f;
        out[off + 4] = acq_clamp_f((nw - viewer_nw) / 20000.0f, -1.5f, 1.5f);
        out[off + 5] = acq_clamp_f((eff_cash - max_table_cash) / 15000.0f, -1.5f, 0.0f);
        out[off + 6] = st.hand_len[p] / 6.0f;
        out[off + 7] = total_sh / 50.0f;
        for (int c = 0; c < NUM_CHAINS; ++c) {
            int sh = st.shares[p][c] + ((rel == 0 && is_buy) ? st.temp_bought[c] : 0);
            out[off + 8 + c] = sh / 25.0f;
        }
    }

    // 4. Global & phase context [1930..1961] (32)
    if (st.phase < 6) {
        out[OBS_V2_GLOBAL_OFFSET + st.phase] = 1.0f;
    }
    float turn_norm = st.turn_number / 80.0f;
    if (turn_norm > 1.5f) turn_norm = 1.5f;
    out[OBS_V2_GLOBAL_OFFSET + 6] = turn_norm;
    out[OBS_V2_GLOBAL_OFFSET + 7] = st.bag_len / 108.0f;
    out[OBS_V2_GLOBAL_OFFSET + 8] = (st.num_players - 3) / 3.0f;
    out[OBS_V2_GLOBAL_OFFSET + 9] = st.can_declare_end ? 1.0f : 0.0f;
    out[OBS_V2_GLOBAL_OFFSET + 10] = st.swapped_dead_this_turn ? 1.0f : 0.0f;
    out[OBS_V2_GLOBAL_OFFSET + 11] = is_buy ? (MAX_SHARES_PER_TURN - st.temp_bought_total) / 3.0f : 0.0f;
    out[OBS_V2_GLOBAL_OFFSET + 12] = (st.merger_active && st.merger_survivor >= 0) ? (st.merger_survivor + 1) / 7.0f : 0.0f;
    if (st.merger_active && st.merger_survivor >= 0 && st.merger_survivor < NUM_CHAINS) {
        out[OBS_V2_GLOBAL_OFFSET + 13 + st.merger_survivor] = 1.0f;
    }
    if (st.merger_active && st.merger_current_defunct >= 0) {
        out[OBS_V2_GLOBAL_OFFSET + 20] = (st.merger_current_defunct + 1) / 7.0f;
        out[OBS_V2_GLOBAL_OFFSET + 21] = st.merger_defunct_price / 1200.0f;
        if (st.merger_survivor >= 0) {
            out[OBS_V2_GLOBAL_OFFSET + 22] = get_share_price(st.merger_survivor, sizes[st.merger_survivor]) / 1200.0f;
            int surv_bank_left = st.bank_shares[st.merger_survivor] - (st.merger_pending_trade / 2);
            int max_pairs = st.merger_pending_remaining / 2;
            if (surv_bank_left < max_pairs) max_pairs = surv_bank_left;
            out[OBS_V2_GLOBAL_OFFSET + 24] = max_pairs / 12.0f;
        }
        out[OBS_V2_GLOBAL_OFFSET + 23] = st.merger_pending_remaining / 25.0f;
    }
    int q_count = 0;
    for (int c = 0; c < NUM_CHAINS; ++c) {
        if (st.merger_defunct_queue_mask & (1u << c)) q_count += 1;
    }
    out[OBS_V2_GLOBAL_OFFSET + 25] = q_count / 3.0f;
    out[OBS_V2_GLOBAL_OFFSET + 26] = (st.end_reason == END_CHAIN_41) ? 1.0f : (st.end_reason == END_ALL_SAFE ? 0.5f : 0.0f);
    out[OBS_V2_GLOBAL_OFFSET + 27] = active_chains / 7.0f;
    out[OBS_V2_GLOBAL_OFFSET + 28] = safe_chains / 7.0f;
    float rank_denom = static_cast<float>(st.num_players > 1 ? (st.num_players - 1) : 1);
    out[OBS_V2_GLOBAL_OFFSET + 29] = static_cast<float>(viewer_nw_rank) / rank_denom;
    out[OBS_V2_GLOBAL_OFFSET + 30] = acq_clamp_f((viewer_nw - best_opp_nw) / 20000.0f, -1.5f, 1.5f);
    out[OBS_V2_GLOBAL_OFFSET + 31] = (st.can_declare_end && viewer_nw > best_opp_nw) ? 1.0f : 0.0f;
}

// Scripted baseline bots mirroring src/game/ai.ts (casual, balanced, sharp)
ACQ_HD int get_shareholder_rank_code(const GameState& st, int chain_id, int target_p) {
    int my_sh = st.shares[target_p][chain_id];
    if (my_sh <= 0) return 0; // none
    int max_sh = 0;
    for (int p = 0; p < st.num_players; ++p) {
        if (st.shares[p][chain_id] > max_sh) max_sh = st.shares[p][chain_id];
    }
    if (my_sh == max_sh) {
        int cnt = 0;
        for (int p = 0; p < st.num_players; ++p) {
            if (st.shares[p][chain_id] == max_sh) cnt += 1;
        }
        return cnt > 1 ? 3 : 1; // T1 or 1st
    }
    int first_cnt = 0;
    int second_max = 0;
    for (int p = 0; p < st.num_players; ++p) {
        int sh = st.shares[p][chain_id];
        if (sh == max_sh) first_cnt += 1;
        else if (sh > second_max) second_max = sh;
    }
    if (first_cnt > 1 || my_sh != second_max) return 0;
    int sec_cnt = 0;
    for (int p = 0; p < st.num_players; ++p) {
        if (st.shares[p][chain_id] == second_max) sec_cnt += 1;
    }
    return sec_cnt > 1 ? 4 : 2; // T2 or 2nd
}

ACQ_HD int choose_bot_action(const GameState& st, uint8_t difficulty) {
    uint8_t mask[ACTION_DIM];
    if (get_action_mask(st, mask) == 0) return -1;
    int actor = get_active_decision_player(st);
    int sizes[NUM_CHAINS];
    compute_chain_sizes(st.board, sizes);

    switch (st.phase) {
        case PHASE_PLACE_TILE: {
            if (mask[ACT_SWAP_DEAD]) return ACT_SWAP_DEAD;
            if (mask[ACT_SKIP_PLACE]) return ACT_SKIP_PLACE;
            int best_tid = -1;
            float best_score = -1e9f;
            for (int i = 0; i < st.hand_len[actor]; ++i) {
                int tid = st.hand[actor][i];
                if (!mask[ACT_PLACE_OFFSET + tid]) continue;
                TileInfo info = classify_tile(st.board, tid, sizes);
                float score = 0.0f;
                if (info.status == STATUS_NORMAL) score = 10.0f;
                else if (info.status == STATUS_FOUND) score = (difficulty == DIFF_CASUAL) ? 35.0f : 58.0f;
                else if (info.status == STATUS_GROW) {
                    int c = info.chain_id;
                    int owned = st.shares[actor][c];
                    int rank = get_shareholder_rank_code(st, c, actor);
                    score = 15.0f + owned * ((difficulty == DIFF_SHARP) ? 9.0f : 6.0f);
                    if (rank == 1 || rank == 3) score += 20.0f;
                    else if (rank == 2 || rank == 4) score += 10.0f;
                    else if (owned == 0 && sizes[c] >= 5) score -= (difficulty == DIFF_SHARP) ? 12.0f : 4.0f;
                } else if (info.status == STATUS_MERGE) {
                    float mv = 0.0f;
                    for (int c = 0; c < NUM_CHAINS; ++c) {
                        if (!(info.adjacent_mask & (1u << c))) continue;
                        int rank = get_shareholder_rank_code(st, c, actor);
                        int price = get_share_price(c, sizes[c]);
                        if (rank == 1) mv += price * 0.14f;
                        else if (rank == 3) mv += price * 0.08f;
                        else if (rank == 2) mv += price * 0.06f;
                        else if (st.shares[actor][c] == 0 && difficulty == DIFF_SHARP) mv -= 25.0f;
                    }
                    score = 22.0f + mv;
                }
                if (difficulty == DIFF_CASUAL) {
                    int col = (tid % BOARD_COLS) + 1;
                    int code0 = (col >= 10) ? ('0' + col / 10) : ('0' + col);
                    score += ((code0 + st.turn_number * 17) % 25) - 10;
                }
                if (score > best_score) {
                    best_score = score;
                    best_tid = tid;
                }
            }
            return ACT_PLACE_OFFSET + best_tid;
        }
        case PHASE_FOUND_CHAIN: {
            if (difficulty == DIFF_CASUAL) {
                int avail[NUM_CHAINS];
                int n = 0;
                for (int c = 0; c < NUM_CHAINS; ++c) {
                    if (mask[ACT_CHAIN_OFFSET + c]) avail[n++] = c;
                }
                return ACT_CHAIN_OFFSET + avail[st.turn_number % n];
            }
            int best_c = -1;
            int best_pref = -100;
            for (int c = 0; c < NUM_CHAINS; ++c) {
                if (!mask[ACT_CHAIN_OFFSET + c]) continue;
                int t = chain_tier(c);
                int pref = 0;
                if (st.cash[actor] >= 4500) pref = t;
                else if (st.cash[actor] >= 2200) pref = (t == 2) ? 3 : (t == 1 ? 2 : 1);
                else pref = 4 - t;
                if (pref > best_pref) {
                    best_pref = pref;
                    best_c = c;
                }
            }
            return ACT_CHAIN_OFFSET + best_c;
        }
        case PHASE_CHOOSE_SURVIVOR:
        case PHASE_CHOOSE_NEXT_DEFUNCT: {
            bool want_strong = (st.phase == PHASE_CHOOSE_SURVIVOR);
            int best_c = -1;
            int best_val = want_strong ? -10000 : 10000;
            for (int c = 0; c < NUM_CHAINS; ++c) {
                if (!mask[ACT_CHAIN_OFFSET + c]) continue;
                int val = st.shares[actor][c] * 10 + chain_tier(c) * 2;
                if ((want_strong && val > best_val) || (!want_strong && val < best_val)) {
                    best_val = val;
                    best_c = c;
                }
            }
            return ACT_CHAIN_OFFSET + best_c;
        }
        case PHASE_RESOLVE_MERGER: {
            int rem = st.merger_pending_remaining;
            int surv = st.merger_survivor;
            int surv_price = get_share_price(surv, sizes[surv]);
            int def_price = st.merger_defunct_price;
            int surv_bank_left = st.bank_shares[surv] - (st.merger_pending_trade / 2);
            if (mask[ACT_MERGER_TRADE_PAIR] && st.merger_pending_trade == 0) {
                if (surv_price * 0.55f >= def_price) {
                    return ACT_MERGER_TRADE_MAX;
                }
                if (difficulty == DIFF_SHARP && surv_bank_left > 6 && surv_price >= 700 && st.merger_pending_trade < 4) {
                    return ACT_MERGER_TRADE_PAIR;
                }
            } else if (mask[ACT_MERGER_TRADE_PAIR] && difficulty == DIFF_SHARP && surv_bank_left > 6 && surv_price >= 700 && st.merger_pending_trade < 4) {
                return ACT_MERGER_TRADE_PAIR;
            }
            if (rem > 0) {
                if (def_price >= 500 || st.cash[actor] < 1500 || st.bag_len < 30) {
                    return ACT_MERGER_SELL_ALL;
                }
                int target_sell = (st.shares[actor][st.merger_current_defunct] - st.merger_pending_trade + 1) / 2;
                if (st.merger_pending_sell < target_sell && mask[ACT_MERGER_SELL_ONE]) {
                    return ACT_MERGER_SELL_ONE;
                }
            }
            return ACT_MERGER_HOLD_ALL;
        }
        case PHASE_BUY_SHARES: {
            if (st.temp_bought_total >= MAX_SHARES_PER_TURN) {
                if (mask[ACT_FINISH_BUY_END]) {
                    bool should_end = false;
                    if (difficulty == DIFF_CASUAL) should_end = st.turn_number > 18;
                    else {
                        int my_w = estimate_net_worth(st, actor, sizes);
                        int max_o = 0;
                        for (int p = 0; p < st.num_players; ++p) {
                            if (p != actor) {
                                int w = estimate_net_worth(st, p, sizes);
                                if (w > max_o) max_o = w;
                            }
                        }
                        should_end = (my_w >= max_o) || (st.bag_len < 16) ||
                                     (st.end_reason == END_CHAIN_41 && my_w >= max_o * 0.96f);
                    }
                    if (should_end) return ACT_FINISH_BUY_END;
                }
                return ACT_FINISH_BUY;
            }

            int eff_cash = st.cash[actor] - st.temp_bought_cost;
            int reserve = (difficulty == DIFF_SHARP && st.bag_len > 35) ? 400 : 0;
            int best_c = -1;
            float best_score = -1e9f;

            for (int c = 0; c < NUM_CHAINS; ++c) {
                if (!mask[ACT_BUY_OFFSET + c]) continue;
                int sz = sizes[c];
                int price = get_share_price(c, sz);
                if (eff_cash - price < reserve && st.temp_bought[c] > 0) continue;
                int my_sh = st.shares[actor][c] + st.temp_bought[c];
                int max_o = 0;
                for (int p = 0; p < st.num_players; ++p) {
                    if (p != actor && st.shares[p][c] > max_o) max_o = st.shares[p][c];
                }
                int bank_left = st.bank_shares[c] - st.temp_bought[c];
                float score = 0.0f;
                if (difficulty == DIFF_CASUAL) {
                    int rem_buys = MAX_SHARES_PER_TURN - st.temp_bought_total;
                    score = 50.0f - price / 40.0f + ((97 + c * 7 + st.turn_number + rem_buys) % 30);
                } else {
                    if (my_sh == max_o && bank_left > 0) score += 65.0f;
                    else if (my_sh + 1 == max_o) score += 45.0f;
                    else if (my_sh > max_o && my_sh - max_o <= 2) score += 40.0f;
                    else if (my_sh == 0) score += 30.0f;
                    else if (my_sh > max_o + 3 && bank_left < 10) score -= 20.0f;

                    if (sz <= 5) score += 32.0f;
                    else if (sz <= 10) score += 22.0f;
                    else score += 10.0f;

                    score += (1200.0f - price) / 45.0f;
                    if (difficulty == DIFF_SHARP && sz >= 11 && my_sh >= max_o) {
                        score += 12.0f;
                    }
                }
                if (score > best_score) {
                    best_score = score;
                    best_c = c;
                }
            }

            float threshold = (difficulty == DIFF_CASUAL) ? 0.0f : 10.0f;
            if (best_c >= 0 && best_score >= threshold) {
                return ACT_BUY_OFFSET + best_c;
            }
            if (mask[ACT_FINISH_BUY_END]) {
                bool should_end = false;
                if (difficulty == DIFF_CASUAL) should_end = st.turn_number > 18;
                else {
                    int my_w = estimate_net_worth(st, actor, sizes);
                    int max_o = 0;
                    for (int p = 0; p < st.num_players; ++p) {
                        if (p != actor) {
                            int w = estimate_net_worth(st, p, sizes);
                            if (w > max_o) max_o = w;
                        }
                    }
                    should_end = (my_w >= max_o) || (st.bag_len < 16) ||
                                 (st.end_reason == END_CHAIN_41 && my_w >= max_o * 0.96f);
                }
                if (should_end) return ACT_FINISH_BUY_END;
            }
            return ACT_FINISH_BUY;
        }
        default:
            return -1;
    }
}

} // namespace acquire
