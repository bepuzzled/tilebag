import { applyAction, createInitialState } from './engine';
import { NeuralModelMeta } from './neuralPolicy';
import { AiSpeed, PublicRoomSummary } from './rooms';
import { Difficulty, GameAction, GameConfig, GameState } from './types';

export type TransportMode = 'local' | 'remote';

export interface RoomDescriptor {
  slug: string;
  mode: TransportMode;
  invitePath: string;
}

export interface RemoteSessionInfo {
  slug: string;
  token: string | null;
  viewerPlayerId: string | null;
  isHost: boolean;
  role: 'player' | 'spectator';
  state: GameState;
  summary: PublicRoomSummary;
}

/**
 * Shared transport boundary for both local Solo vs AI games and
 * server-authoritative Online Rooms backed by URL slugs.
 */
export interface GameTransport {
  readonly mode: TransportMode;
  readonly roomSlug: string;
  getState(): GameState;
  dispatch(action: GameAction): GameState | Promise<GameState>;
  subscribe(listener: (state: GameState) => void): () => void;
  reset(config: GameConfig): GameState | Promise<GameState>;
}

export class LocalGameTransport implements GameTransport {
  readonly mode: TransportMode = 'local';
  readonly roomSlug: string;
  private state: GameState;
  private listeners = new Set<(state: GameState) => void>();

  constructor(config: GameConfig) {
    this.roomSlug = config.roomSlug;
    this.state = createInitialState(config);
  }

  getState(): GameState {
    return this.state;
  }

  dispatch(action: GameAction): GameState {
    const next = applyAction(this.state, action);
    if (next !== this.state) {
      this.state = next;
      this.emit();
    }
    return this.state;
  }

  reset(config: GameConfig): GameState {
    this.state = createInitialState(config);
    this.emit();
    return this.state;
  }

  subscribe(listener: (state: GameState) => void): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  private emit(): void {
    for (const listener of this.listeners) {
      listener(this.state);
    }
  }
}

export async function fetchRoomSummary(slug: string): Promise<PublicRoomSummary | null> {
  const res = await fetch(`/api/rooms/${encodeURIComponent(slug)}`);
  if (!res.ok) return null;
  const data = (await res.json()) as { exists?: boolean } & Partial<PublicRoomSummary>;
  if (!data.exists) return null;
  return data as PublicRoomSummary;
}

export interface ModelStatus {
  loaded: boolean;
  meta: NeuralModelMeta | null;
}

export async function fetchModelStatus(): Promise<ModelStatus> {
  try {
    const res = await fetch('/api/model/status');
    if (!res.ok) return { loaded: false, meta: null };
    return (await res.json()) as ModelStatus;
  } catch {
    return { loaded: false, meta: null };
  }
}

export async function setRemoteAiSpeed(params: {
  slug: string;
  token: string;
  aiSpeed?: AiSpeed;
  aiPaused?: boolean;
}): Promise<void> {
  await fetch(`/api/rooms/${encodeURIComponent(params.slug)}/speed`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${params.token}`,
    },
    body: JSON.stringify({
      ...(params.aiSpeed !== undefined ? { aiSpeed: params.aiSpeed } : {}),
      ...(params.aiPaused !== undefined ? { aiPaused: params.aiPaused } : {}),
    }),
  });
}

export async function setRemoteAiDifficulty(params: {
  slug: string;
  token: string;
  difficulty: Difficulty;
  playerId?: string;
}): Promise<PublicRoomSummary | null> {
  const res = await fetch(`/api/rooms/${encodeURIComponent(params.slug)}/difficulty`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${params.token}`,
    },
    body: JSON.stringify({
      difficulty: params.difficulty,
      ...(params.playerId ? { playerId: params.playerId } : {}),
    }),
  });
  if (!res.ok) {
    const data = await res.json().catch(() => ({}));
    throw new Error(data.error || 'Could not change AI strength.');
  }
  const data = (await res.json()) as { summary?: PublicRoomSummary };
  return data.summary ?? null;
}

export async function createOnlineRoom(params: {
  slug: string;
  hostName: string;
  totalSeats: number;
  difficulty: Difficulty;
  allAi?: boolean;
  mixedArena?: boolean;
  aiSpeed?: AiSpeed;
}): Promise<RemoteSessionInfo> {
  const res = await fetch('/api/rooms', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.error || 'Could not create online room.');
  }
  return data as RemoteSessionInfo;
}

export async function joinOnlineRoom(params: {
  slug: string;
  playerName: string;
  existingToken?: string | null;
}): Promise<RemoteSessionInfo> {
  const headers: Record<string, string> = { 'Content-Type': 'application/json' };
  if (params.existingToken) {
    headers.Authorization = `Bearer ${params.existingToken}`;
  }
  const res = await fetch(`/api/rooms/${encodeURIComponent(params.slug)}/join`, {
    method: 'POST',
    headers,
    body: JSON.stringify({ playerName: params.playerName }),
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.error || 'Could not join online room.');
  }
  return data as RemoteSessionInfo;
}

export async function sendRemoteAction(params: {
  slug: string;
  token: string;
  action: GameAction;
}): Promise<{ state: GameState; summary: PublicRoomSummary }> {
  const res = await fetch(`/api/rooms/${encodeURIComponent(params.slug)}/action`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${params.token}`,
    },
    body: JSON.stringify(params.action),
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.error || 'Move was rejected by the server.');
  }
  return data as { state: GameState; summary: PublicRoomSummary };
}

export async function releaseRemoteSeat(params: {
  slug: string;
  token: string;
  playerId: string;
}): Promise<void> {
  const res = await fetch(`/api/rooms/${encodeURIComponent(params.slug)}/host/release-seat`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${params.token}`,
    },
    body: JSON.stringify({ playerId: params.playerId }),
  });
  if (!res.ok) {
    const data = await res.json().catch(() => ({}));
    throw new Error(data.error || 'Could not hand seat to AI.');
  }
}

export async function restartRemoteRoom(params: {
  slug: string;
  token: string;
}): Promise<{ viewerPlayerId: string; state: GameState; summary: PublicRoomSummary }> {
  const res = await fetch(`/api/rooms/${encodeURIComponent(params.slug)}/restart`, {
    method: 'POST',
    headers: { Authorization: `Bearer ${params.token}` },
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.error || 'Could not restart online room.');
  }
  return data as { viewerPlayerId: string; state: GameState; summary: PublicRoomSummary };
}

/**
 * Connects to the room's Server-Sent Events stream using fetch() so the seat
 * Bearer token stays in request headers rather than appearing in URLs/logs.
 */
export function subscribeToRemoteRoom(params: {
  slug: string;
  token: string | null;
  onUpdate: (payload: {
    state: GameState;
    viewerPlayerId: string | null;
    summary: PublicRoomSummary;
  }) => void;
  onError?: () => void;
}): () => void {
  const controller = new AbortController();
  let stopped = false;

  const connect = async () => {
    while (!stopped) {
      try {
        const headers: Record<string, string> = {};
        if (params.token) {
          headers.Authorization = `Bearer ${params.token}`;
        }
        const res = await fetch(`/api/rooms/${encodeURIComponent(params.slug)}/events`, {
          headers,
          signal: controller.signal,
        });
        if (!res.ok || !res.body) {
          params.onError?.();
          if (res.status === 404 || res.status === 400) return;
          throw new Error('Stream unavailable');
        }

        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';

        while (!stopped) {
          const { value, done } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });

          const blocks = buffer.split('\n\n');
          buffer = blocks.pop() ?? '';

          for (const block of blocks) {
            const lines = block.split('\n');
            let eventType = 'message';
            let dataLine = '';
            for (const line of lines) {
              if (line.startsWith('event:')) {
                eventType = line.slice(6).trim();
              } else if (line.startsWith('data:')) {
                dataLine += line.slice(5).trim();
              }
            }
            if (eventType === 'state' && dataLine) {
              try {
                const parsed = JSON.parse(dataLine);
                params.onUpdate(parsed);
              } catch {
                // Ignore malformed event chunks
              }
            }
          }
        }
      } catch {
        if (stopped) return;
        params.onError?.();
      }
      if (!stopped) {
        await new Promise((r) => setTimeout(r, 1500));
      }
    }
  };

  connect();

  return () => {
    stopped = true;
    controller.abort();
  };
}

export function buildRoomInviteUrl(roomSlug: string): string {
  if (typeof window === 'undefined') {
    return `?room=${encodeURIComponent(roomSlug)}`;
  }
  const url = new URL(window.location.origin + '/');
  url.searchParams.set('room', roomSlug);
  return url.toString();
}

export function readRoomSlugFromUrl(): string | null {
  if (typeof window === 'undefined') return null;
  const params = new URLSearchParams(window.location.search);
  const fromQuery = params.get('room') || params.get('seed');
  if (fromQuery) return fromQuery;
  const match = window.location.pathname.match(/\/room\/([a-zA-Z0-9-]+)/);
  return match ? match[1] : null;
}
