# 01 — System Architecture & Game Engine Design

This note explains how the web application is structured so that the same game rules cleanly power live multiplayer rooms, unit tests, rule-based bots, neural network inference, and lookahead tree search.

---

## 1. Design Principle: Pure Core, Thin Shell

Most bugs in board-game AI projects come from duplicating or tangling rules logic inside UI callbacks or server handlers. Here, all game rules live inside **pure TypeScript functions** in `src/game/`:

- **`createInitialState(config)`** (`src/game/engine.ts`) — produces an immutable initial `GameState` from a room configuration.
- **`applyAction(prevState, action)`** (`src/game/engine.ts`) — validates and executes one player action, returning a new `GameState` (or returning `prevState` unchanged if invalid).
- **`getActiveDecisionPlayerId(state)`** (`src/game/engine.ts`) — returns who must act next, including during multi-player merger resolution where turn order differs from the active tile-placer.

Because the engine has **zero side effects** (no DOM, no network, no `Math.random()`, no timers):
1. **Deterministic replays & tests** — same seed + same actions always produce the exact same state.
2. **Safe lookahead search** — `neuralSearch.ts` can clone/determinize states and run dozens of hypothetical futures per turn without risking live game corruption.
3. **Headless benchmarking** — `rl/bench_compare.ts` and `rl/bench_search.ts` run thousands of simulated games directly against the real server rules.

---

## 2. Game Rules State Machine

*Acquire* has a 12×9 grid (**108 tiles**), **7 hotel chains** grouped into 3 price tiers, **25 shares per chain**, **6-tile hands**, and **$6,000** starting cash (`src/game/constants.ts`).

| Chain ID | Name | Tier | Base Price (size 2) |
| :---: | :--- | :---: | :---: |
| `0` | Tower | 1 | $200 |
| `1` | Luxor | 1 | $200 |
| `2` | American | 2 | $300 |
| `3` | Worldwide | 2 | $300 |
| `4` | Festival | 2 | $300 |
| `5` | Imperial | 3 | $400 |
| `6` | Continental | 3 | $400 |

Every turn walks through explicit phases (`state.phase`):

```text
PLACE_TILE ──► (found new chain?) ──► FOUND_CHAIN ──────────────────────────────┐
    │                                                                            │
    ├──► (merger with tied largest?) ──► CHOOSE_SURVIVOR ──┐                     │
    │                                                      ▼                     │
    ├──► (merger with ≥2 defunct?) ──────────────► CHOOSE_NEXT_DEFUNCT ──┐       │
    │                                                                    ▼       │
    ├──► (merger resolving player by player) ────────────────► RESOLVE_MERGER ───┤
    │                                                                            ▼
    └──► (normal / grow / skip / swap dead) ──────────────────────────────► BUY_SHARES ──► next turn or GAME_OVER
```

### Tile Classification (`src/game/rules.ts`)
Every tile in a player's hand is classified purely from the current board:
- **`normal`** — isolated or extends an unincorporated cluster (doesn't touch a chain).
- **`found`** — touches ≥1 unincorporated tile (and no chains), with at least one inactive chain available.
- **`grow`** — touches exactly one existing chain (absorbing any adjacent unincorporated tiles).
- **`merge`** — touches 2 or more distinct chains.
- **`dead`** — would merge 2 or more *safe* chains (size ≥ 11). Permanently unplayable; may be swapped once per turn for a replacement tile.
- **`blocked`** — would found a new chain when all 7 chains are already on the board (temporarily unplayable until a merger frees a chain).

---

## 3. Deterministic RNG (`src/game/rng.ts`)

Both TypeScript (`src/game/rng.ts`, `src/game/neuralSearch.ts`) and C++/CUDA (`rl/acquire_core.h`) use the same **Mulberry32** 32-bit PRNG formula:

```ts
a = (a + 0x6d2b79f5) >>> 0;
let t = Math.imul(a ^ (a >>> 15), 1 | a);
t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
```

Starting turn order is determined by drawing one starter tile per player, placing them unincorporated on the board, and sorting closest to `1A` (lowest column, then row) — matching the classic tabletop rules.

---

## 4. Server-Authoritative Multiplayer & Hidden Information

*Acquire* is an **imperfect-information game**: players can see the board, cash, and stock holdings, **not** opponents' tiles or the draw bag order.

### Room Server (`server.ts` & `src/game/rooms.ts`)
- Rooms are keyed by a URL slug (`/room/<slug>`) so players can play solo against AI or share a link for friends to claim seats.
- The server holds the canonical `GameState` and broadcasts updates via **Server-Sent Events (SSE)** rather than trusting client-side state.
- **`projectStateForViewer(state, viewerId)`** strips out:
  - Opponents' exact tiles (replaced with masked placeholders preserving only tile count).
  - The draw bag's exact order and contents.
- When an AI seat is active, `scheduleAiTurnIfNeeded(room)` computes the move using `chooseAIAction(...)`, applies it on the server, broadcasts the projected state, and subtracts compute time from the target visual delay (`fast` / `normal` / `slow`) so turns feel responsive.

### HTTP & SSE Endpoints (`server.ts`)

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/model/status` | Reports whether Tycoon & Mogul weights are loaded, search availability, and model metadata |
| `POST` | `/api/rooms` | Creates a new room with player count, AI speed, and difficulty lineup |
| `GET` | `/api/rooms/:slug` | Fetches current projected room state for a viewer |
| `POST` | `/api/rooms/:slug/join` | Claims an open/AI seat for a human player |
| `GET` | `/api/rooms/:slug/events` | SSE stream pushing live state updates |
| `POST` | `/api/rooms/:slug/action` | Validates & applies a human player's `GameAction` |
| `POST` | `/api/rooms/:slug/host/release-seat` | Releases a human seat back to AI control |
| `POST` | `/api/rooms/:slug/speed` | Changes AI turn pacing (`fast`, `normal`, `slow`) |
| `POST` | `/api/rooms/:slug/difficulty` | Updates AI difficulty for one or all AI seats mid-match |
| `POST` | `/api/rooms/:slug/restart` | Restarts a match while keeping joined human players attached |

### AI Speed Profiles (`server.ts`)
The server also scales Tycoon's lookahead search budget to match the chosen pace:
- **`fast`**: `{ timeBudgetMs: 60, determinizations: 2, maxCandidates: 8, rolloutTurns: 1 }`
- **`normal` / `slow`**: `{ timeBudgetMs: 180, determinizations: 4, maxCandidates: 12, rolloutTurns: 2 }`

---

## 5. Localization & Frontend (`src/components/`, `src/i18n/`)

- The React 19 + Tailwind CSS v4 frontend renders only projected state (`Board`, `TileRack`, `ActionConsole`, `ChainPanel`, `PlayerStandings`, `GameModals`, `TitleScreen`).
- All UI copy and structured activity-log entries support English and French (`src/i18n/translations.ts`, `src/i18n/logTranslator.ts`).
- `src/game/ai.ts` dynamically formats Tycoon's tooltip using the live `meta.games` count loaded from `/api/model/status` (e.g., *"Self-taught neural AI · Trained on 6.6M games"*).

---

## 6. Verification Strategy

The repo includes **28 automated tests** via Node's built-in test runner (`npx tsx --test src/game/*.test.ts src/i18n/*.test.ts`):
- `rules.test.ts` — Share prices, tile classification, majority/minority ties, deterministic setup, and full AI simulation without deadlocks.
- `rooms.test.ts` — Seat claiming/releasing, hidden-info projection guarantees, rematch human retention, and mid-match difficulty changes.
- `neuralPolicy.test.ts` — Observation dimension/finiteness checks, v1/v2 model validation, exact math parity against reference forward passes (including v2's spatial policy skip), and end-to-end checks against the shipped `acquire-rl.json` and `acquire-rl-v1.json` files.
- `neuralSearch.test.ts` — Determinization privacy (never leaks viewer hand, conserves unseen tiles), terminal reward parity with CUDA, winning end-game declaration preference, and full 4-player legal matches with search enabled.
- `logTranslator.test.ts` — French activity log and tile-reason translation checks.
