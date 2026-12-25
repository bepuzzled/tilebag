import { AI_NAMES } from './constants';
import { Difficulty, GameState } from './types';

export type AiSpeed = 'slow' | 'normal' | 'fast';

export interface PublicRoomSummary {
  slug: string;
  exists: boolean;
  turnNumber: number;
  phase: GameState['phase'];
  totalSeats: number;
  humanCount: number;
  aiSeatsAvailable: number;
  allAi?: boolean;
  aiSpeed?: AiSpeed;
  aiPaused?: boolean;
  players: {
    id: string;
    name: string;
    isHuman: boolean;
    isHost: boolean;
    connected: boolean;
    difficulty?: Difficulty;
  }[];
  difficulty: Difficulty;
}

/**
 * Replaces an AI-controlled seat with a joining human player.
 * Preserves the seat's tiles, cash, shares, and turn order so friends
 * can join seamlessly both before the first move and mid-match.
 */
export function claimAiSeat(
  state: GameState,
  playerName: string
): { state: GameState; playerId: string } | null {
  const aiIndex = state.players.findIndex((p) => !p.isHuman);
  if (aiIndex === -1) return null;

  const target = state.players[aiIndex];
  const cleanName = playerName.trim().slice(0, 24) || 'Guest';
  const previousName = target.name;

  const nextPlayers = state.players.map((p, idx) =>
    idx === aiIndex
      ? {
          ...p,
          name: cleanName,
          isHuman: true,
          connected: true,
          difficulty: undefined,
        }
      : p
  );

  // Keep merger payout display names accurate if already calculated,
  // and update end-game summary standings if someone joined post-game.
  const logEntry = {
    id: state.nextLogId,
    turn: state.turnNumber,
    actorName: cleanName,
    kind: 'system' as const,
    message: `${cleanName} joined the table (replacing ${previousName}).`,
  };

  return {
    playerId: target.id,
    state: {
      ...state,
      players: nextPlayers,
      log: [logEntry, ...state.log].slice(0, 80),
      nextLogId: state.nextLogId + 1,
    },
  };
}

/**
 * Hands a human seat back to an AI bot so a match can continue cleanly
 * if a player disconnects or leaves.
 */
export function releaseSeatToAi(
  state: GameState,
  playerId: string,
  difficulty: Difficulty
): GameState {
  const idx = state.players.findIndex((p) => p.id === playerId);
  if (idx === -1) return state;
  const target = state.players[idx];
  if (!target.isHuman) return state;

  const fallbackAiName = AI_NAMES[idx % AI_NAMES.length];
  const previousName = target.name;

  const nextPlayers = state.players.map((p, i) =>
    i === idx
      ? {
          ...p,
          name: fallbackAiName,
          isHuman: false,
          connected: true,
          difficulty,
        }
      : p
  );

  const logEntry = {
    id: state.nextLogId,
    turn: state.turnNumber,
    actorName: 'Table',
    kind: 'system' as const,
    message: `${fallbackAiName} (AI) took over ${previousName}'s seat.`,
  };

  return {
    ...state,
    players: nextPlayers,
    log: [logEntry, ...state.log].slice(0, 80),
    nextLogId: state.nextLogId + 1,
  };
}

/**
 * Updates the difficulty of a single AI seat (when targetPlayerId is provided)
 * or all AI seats mid-match without disturbing hands, cash, shares, or turn order.
 */
export function setAiDifficulty(
  state: GameState,
  difficulty: Difficulty,
  targetPlayerId?: string,
  difficultyLabel?: string
): GameState {
  const label = difficultyLabel ?? difficulty;
  let changed = false;
  let targetName: string | null = null;

  const nextPlayers = state.players.map((p) => {
    if (p.isHuman) return p;
    if (targetPlayerId && p.id !== targetPlayerId) return p;
    targetName = p.name;
    if (p.difficulty === difficulty) return p;
    changed = true;
    return { ...p, difficulty };
  });

  if (!changed) return state;

  const logEntry = {
    id: state.nextLogId,
    turn: state.turnNumber,
    actorName: 'Table',
    kind: 'system' as const,
    message:
      targetPlayerId && targetName
        ? `${targetName} switched to AI · ${label}.`
        : `AI strength changed to ${label}.`,
  };

  return {
    ...state,
    players: nextPlayers,
    log: [logEntry, ...state.log].slice(0, 80),
    nextLogId: state.nextLogId + 1,
  };
}

/**
 * Marks a human player's live connection status without mutating gameplay state.
 */
export function setPlayerConnected(
  state: GameState,
  playerId: string,
  connected: boolean
): GameState {
  const idx = state.players.findIndex((p) => p.id === playerId);
  if (idx === -1) return state;
  if (Boolean(state.players[idx].connected) === connected) return state;

  return {
    ...state,
    players: state.players.map((p, i) => (i === idx ? { ...p, connected } : p)),
  };
}

/**
 * Produces a server-safe view of the game state for a specific viewer:
 * - Only exposes `tiles` for the viewer's own seat.
 * - Masks the un-drawn tile `bag` contents while exposing `bagCount`.
 */
export function projectStateForViewer(
  state: GameState,
  viewerPlayerId: string | null
): GameState {
  return {
    ...state,
    rngState: 0,
    bag: [],
    bagCount: state.bag.length,
    players: state.players.map((p) => {
      const isViewer = viewerPlayerId !== null && p.id === viewerPlayerId;
      return {
        ...p,
        tiles: isViewer ? [...p.tiles] : [],
        tileCount: p.tiles.length,
      };
    }),
  };
}

export function buildRoomSummary(
  state: GameState,
  difficulty: Difficulty,
  opts?: { allAi?: boolean; aiSpeed?: AiSpeed; aiPaused?: boolean }
): PublicRoomSummary {
  const humanCount = state.players.filter((p) => p.isHuman).length;
  return {
    slug: state.roomSlug,
    exists: true,
    turnNumber: state.turnNumber,
    phase: state.phase,
    totalSeats: state.players.length,
    humanCount,
    aiSeatsAvailable: state.players.length - humanCount,
    allAi: opts?.allAi,
    aiSpeed: opts?.aiSpeed,
    aiPaused: opts?.aiPaused,
    difficulty,
    players: state.players.map((p) => ({
      id: p.id,
      name: p.name,
      isHuman: p.isHuman,
      isHost: Boolean(p.isHost),
      connected: p.isHuman ? p.connected !== false : true,
      difficulty: p.difficulty,
    })),
  };
}

/**
 * Re-seats existing human players when a host restarts a room so friends
 * don't need to re-join the URL slug for a rematch.
 */
export function reattachHumansOnRestart(
  nextState: GameState,
  previousPlayers: GameState['players'],
  difficulty: Difficulty
): { state: GameState; seatIdMap: Map<string, string> } {
  const seatIdMap = new Map<string, string>();
  const oldHumans = previousPlayers.filter((p) => p.isHuman);
  const nextPlayers: GameState['players'] = nextState.players.map((p, idx) => ({
    ...p,
    id: `seat-${idx}`,
    isHuman: false,
    isHost: false,
    connected: true,
    difficulty: p.difficulty ?? difficulty,
  }));

  oldHumans.forEach((oldPlayer, i) => {
    if (i >= nextPlayers.length) return;
    const assigned = nextPlayers[i];
    seatIdMap.set(oldPlayer.id, assigned.id);
    nextPlayers[i] = {
      ...assigned,
      name: oldPlayer.name,
      isHuman: true,
      isHost: Boolean(oldPlayer.isHost),
      connected: oldPlayer.connected !== false,
      difficulty: undefined,
    };
  });

  // Update setup log names to reflect re-seated humans
  const logEntry = {
    id: nextState.nextLogId,
    turn: nextState.turnNumber,
    actorName: 'Table',
    kind: 'setup' as const,
    message: `Rematch started. ${nextPlayers[0].name} opens.`,
  };

  return {
    seatIdMap,
    state: {
      ...nextState,
      players: nextPlayers,
      log: [logEntry],
      nextLogId: nextState.nextLogId + 1,
    },
  };
}
