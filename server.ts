import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import express, { Request, Response } from 'express';
import { chooseAIAction, DIFFICULTY_LABELS } from './src/game/ai';
import { applyAction, createInitialState, getActiveDecisionPlayerId } from './src/game/engine';
import { hasNeuralValueHead, NeuralModelWeights, validateNeuralModel } from './src/game/neuralPolicy';
import { generateRoomSlug } from './src/game/rng';
import {
  AiSpeed,
  buildRoomSummary,
  claimAiSeat,
  projectStateForViewer,
  reattachHumansOnRestart,
  releaseSeatToAi,
  setAiDifficulty,
  setPlayerConnected,
} from './src/game/rooms';
import { Difficulty, GameAction, GameState } from './src/game/types';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT || 3000);
const MAX_ROOMS = 200;
const ROOM_IDLE_TTL_MS = 6 * 60 * 60 * 1000;
const AI_TURN_DELAY_SLOW_MS = 1800;
const AI_TURN_DELAY_NORMAL_MS = 650;
const AI_TURN_DELAY_FAST_MS = 140;
const ALLOWED_DIFFICULTIES: readonly Difficulty[] = ['casual', 'balanced', 'sharp', 'neural'];
const MIXED_ARENA_LINEUP: readonly Difficulty[] = ['neural', 'sharp', 'balanced', 'casual', 'sharp', 'balanced'];
const VALID_SLUG_RE = /^[a-z0-9-]{3,32}$/;

function loadNeuralModelFromDisk(filename = 'acquire-rl.json'): NeuralModelWeights | null {
  const candidates = [
    path.resolve(process.cwd(), 'public', 'models', filename),
    path.resolve(process.cwd(), 'dist', 'models', filename),
    path.resolve(__dirname, 'models', filename),
    path.resolve(__dirname, 'dist', 'models', filename),
    path.resolve(__dirname, '..', 'public', 'models', filename),
  ];
  for (const filePath of candidates) {
    try {
      if (!fs.existsSync(filePath)) continue;
      const raw = JSON.parse(fs.readFileSync(filePath, 'utf8'));
      const validated = validateNeuralModel(raw);
      if (validated) {
        console.log(`Loaded RL model from ${filePath} (format=${validated.format}, hidden=${validated.hidden})`);
        return validated;
      }
      console.warn(`RL model at ${filePath} failed schema validation.`);
    } catch (err) {
      console.warn(`Failed to read RL model at ${filePath}:`, err instanceof Error ? err.message : err);
    }
  }
  return null;
}

function resolveMogulModel(primary: NeuralModelWeights | null): NeuralModelWeights | null {
  const dedicatedV1 = loadNeuralModelFromDisk('acquire-rl-v1.json');
  if (dedicatedV1) return dedicatedV1;
  // Until v2 is promoted into acquire-rl.json, reuse v1 without duplicating the file on disk.
  if (primary && primary.format === 'acquire_ppo_mlp_v1') return primary;
  return null;
}

let loadedNeuralModel: NeuralModelWeights | null = loadNeuralModelFromDisk('acquire-rl.json');
let loadedMogulModel: NeuralModelWeights | null = resolveMogulModel(loadedNeuralModel);

interface SeatCredential {
  playerId: string;
  token: string;
  isHost: boolean;
}

interface StreamClient {
  id: string;
  playerId: string | null;
  res: Response;
}

interface ServerRoom {
  slug: string;
  difficulty: Difficulty;
  allAi: boolean;
  seatDifficulties?: Difficulty[];
  aiSpeed: AiSpeed;
  aiPaused: boolean;
  state: GameState;
  credentials: Map<string, SeatCredential>; // token -> credential
  clients: Map<string, StreamClient>;
  aiTimer: NodeJS.Timeout | null;
  lastActivityAt: number;
}

const rooms = new Map<string, ServerRoom>();

function generateToken(): string {
  return crypto.randomBytes(24).toString('hex');
}

function parseBearerToken(req: Request): string | null {
  const header = req.headers.authorization;
  if (!header || typeof header !== 'string') return null;
  const match = header.match(/^Bearer\s+([a-f0-9]{24,128})$/i);
  return match ? match[1] : null;
}

function verifyRoomToken(room: ServerRoom, rawToken: string | null): SeatCredential | null {
  if (!rawToken) return null;
  const candidateBuf = Buffer.from(rawToken, 'utf8');
  for (const [storedToken, cred] of room.credentials.entries()) {
    const storedBuf = Buffer.from(storedToken, 'utf8');
    if (
      storedBuf.length === candidateBuf.length &&
      crypto.timingSafeEqual(storedBuf, candidateBuf)
    ) {
      return cred;
    }
  }
  return null;
}

function cleanName(input: unknown, fallback: string): string {
  if (typeof input !== 'string') return fallback;
  const trimmed = input.trim().replace(/\s+/g, ' ').slice(0, 24);
  return trimmed || fallback;
}

function parseDifficulty(input: unknown): Difficulty {
  if (typeof input === 'string' && ALLOWED_DIFFICULTIES.includes(input as Difficulty)) {
    return input as Difficulty;
  }
  return 'balanced';
}

function parseTotalSeats(input: unknown): number {
  const n = typeof input === 'number' ? Math.floor(input) : Number(input);
  if (!Number.isFinite(n)) return 4;
  return Math.min(6, Math.max(3, n));
}

function parseSlug(raw: unknown): string | null {
  if (typeof raw !== 'string') return null;
  const normalized = raw.trim().toLowerCase();
  return VALID_SLUG_RE.test(normalized) ? normalized : null;
}

function sendSseEvent(res: Response, event: string, data: unknown): void {
  res.write(`event: ${event}\n`);
  res.write(`data: ${JSON.stringify(data)}\n\n`);
}

function broadcastRoom(room: ServerRoom): void {
  room.lastActivityAt = Date.now();
  for (const client of room.clients.values()) {
    try {
      const projected = projectStateForViewer(room.state, client.playerId);
      sendSseEvent(client.res, 'state', {
        state: projected,
        viewerPlayerId: client.playerId,
        summary: buildRoomSummary(room.state, room.difficulty, {
          allAi: room.allAi,
          aiSpeed: room.aiSpeed,
          aiPaused: room.aiPaused,
        }),
      });
    } catch {
      room.clients.delete(client.id);
    }
  }
}

function clearAiTimer(room: ServerRoom): void {
  if (room.aiTimer) {
    clearTimeout(room.aiTimer);
    room.aiTimer = null;
  }
}

function scheduleAiTurnIfNeeded(room: ServerRoom, prevComputeMs = 0): void {
  clearAiTimer(room);
  if (room.state.phase === 'GAME_OVER') return;
  if (room.aiPaused) return;

  const activeId = getActiveDecisionPlayerId(room.state);
  if (!activeId) return;
  const activePlayer = room.state.players.find((p) => p.id === activeId);
  if (!activePlayer || activePlayer.isHuman) return;

  const delayMs =
    room.aiSpeed === 'fast'
      ? AI_TURN_DELAY_FAST_MS
      : room.aiSpeed === 'slow'
        ? AI_TURN_DELAY_SLOW_MS
        : AI_TURN_DELAY_NORMAL_MS;
  const searchProfile =
    room.aiSpeed === 'fast'
      ? { timeBudgetMs: 60, determinizations: 2, maxCandidates: 8, rolloutTurns: 1 }
      : { timeBudgetMs: 180, determinizations: 4, maxCandidates: 12, rolloutTurns: 2 };

  room.aiTimer = setTimeout(() => {
    room.aiTimer = null;
    if (!rooms.has(room.slug)) return;
    const turnStartedAt = performance.now();
    const action = chooseAIAction(room.state, {
      neuralModel: loadedNeuralModel,
      mogulModel: loadedMogulModel,
      search: searchProfile,
    });
    if (!action) return;
    const next = applyAction(room.state, action);
    if (next !== room.state) {
      room.state = next;
      broadcastRoom(room);
      const elapsed = performance.now() - turnStartedAt;
      scheduleAiTurnIfNeeded(room, elapsed);
    }
  }, Math.max(20, delayMs - prevComputeMs));
}

function pruneIdleRooms(): void {
  const now = Date.now();
  for (const [slug, room] of rooms.entries()) {
    if (room.clients.size === 0 && now - room.lastActivityAt > ROOM_IDLE_TTL_MS) {
      clearAiTimer(room);
      rooms.delete(slug);
    }
  }
  if (rooms.size >= MAX_ROOMS) {
    const oldest = Array.from(rooms.values())
      .filter((r) => r.clients.size === 0)
      .sort((a, b) => a.lastActivityAt - b.lastActivityAt)[0];
    if (oldest) {
      clearAiTimer(oldest);
      rooms.delete(oldest.slug);
    }
  }
}

function syncConnectionStatus(room: ServerRoom, playerId: string): void {
  const stillConnected = Array.from(room.clients.values()).some(
    (c) => c.playerId === playerId
  );
  const next = setPlayerConnected(room.state, playerId, stillConnected);
  if (next !== room.state) {
    room.state = next;
    broadcastRoom(room);
  }
}

function sanitizeIncomingAction(body: unknown, verifiedPlayerId: string): GameAction | null {
  if (!body || typeof body !== 'object') return null;
  const raw = body as Record<string, unknown>;
  const type = raw.type;

  switch (type) {
    case 'PLACE_TILE':
      if (typeof raw.tileId !== 'string' || raw.tileId.length > 4) return null;
      return { type, playerId: verifiedPlayerId, tileId: raw.tileId };
    case 'SWAP_DEAD_TILES':
    case 'SKIP_PLACEMENT':
    case 'DECLARE_END_GAME':
      return { type, playerId: verifiedPlayerId };
    case 'FOUND_CHAIN':
    case 'CHOOSE_SURVIVOR':
    case 'CHOOSE_NEXT_DEFUNCT':
      if (typeof raw.chainId !== 'string') return null;
      return { type, playerId: verifiedPlayerId, chainId: raw.chainId as GameState['players'][0]['shares'] extends Record<infer K, number> ? K : never };
    case 'RESOLVE_MERGER_SHARES': {
      const decision = raw.decision;
      if (!decision || typeof decision !== 'object') return null;
      const d = decision as Record<string, unknown>;
      const sell = Number(d.sell);
      const trade = Number(d.trade);
      if (!Number.isFinite(sell) || !Number.isFinite(trade)) return null;
      return { type, playerId: verifiedPlayerId, decision: { sell, trade } };
    }
    case 'FINISH_BUY': {
      const purchasesRaw = raw.purchases;
      const purchases: Record<string, number> = {};
      if (purchasesRaw && typeof purchasesRaw === 'object') {
        for (const [key, val] of Object.entries(purchasesRaw as Record<string, unknown>)) {
          const count = Number(val);
          if (Number.isFinite(count) && count > 0) {
            purchases[key] = Math.floor(count);
          }
        }
      }
      return {
        type,
        playerId: verifiedPlayerId,
        purchases,
        declareEndGame: Boolean(raw.declareEndGame),
      };
    }
    default:
      return null;
  }
}

async function createServer() {
  const app = express();
  app.disable('x-powered-by');
  app.use(express.json({ limit: '16kb' }));
  app.use((_req, res, next) => {
    res.setHeader('X-Content-Type-Options', 'nosniff');
    next();
  });

  // Periodic idle room cleanup
  setInterval(pruneIdleRooms, 15 * 60 * 1000).unref();

  // Read-only status of the optional trained RL model file
  app.get('/api/model/status', (_req: Request, res: Response) => {
    res.setHeader('Cache-Control', 'no-store');
    if (!loadedNeuralModel) {
      loadedNeuralModel = loadNeuralModelFromDisk('acquire-rl.json');
    }
    if (!loadedMogulModel) {
      loadedMogulModel = resolveMogulModel(loadedNeuralModel);
    }
    res.json({
      loaded: Boolean(loadedNeuralModel),
      searchEnabled: hasNeuralValueHead(loadedNeuralModel),
      meta: loadedNeuralModel?.meta ?? null,
      mogulLoaded: Boolean(loadedMogulModel),
      mogulMeta: loadedMogulModel?.meta ?? null,
    });
  });

  // Check public summary of a room by slug
  app.get('/api/rooms/:slug', (req: Request, res: Response) => {
    const slug = parseSlug(req.params.slug);
    if (!slug) {
      res.status(400).json({ error: 'Invalid room slug.' });
      return;
    }
    const room = rooms.get(slug);
    if (!room) {
      res.json({ slug, exists: false });
      return;
    }
    res.json(
      buildRoomSummary(room.state, room.difficulty, {
        allAi: room.allAi,
        aiSpeed: room.aiSpeed,
        aiPaused: room.aiPaused,
      })
    );
  });

  // Create a new online room (host sits in one seat; remaining seats start as AI and can be replaced by joining friends)
  app.post('/api/rooms', (req: Request, res: Response) => {
    pruneIdleRooms();
    const requestedSlug = parseSlug(req.body?.slug) ?? generateRoomSlug();
    if (rooms.has(requestedSlug)) {
      res.status(409).json({
        error: 'A room with that slug already exists. Pick another slug or join it.',
      });
      return;
    }

    const hostName = cleanName(req.body?.hostName, 'Host');
    const totalSeats = parseTotalSeats(req.body?.totalSeats);
    const difficulty = parseDifficulty(req.body?.difficulty);
    const allAi = Boolean(req.body?.allAi);
    const mixedArena = allAi && Boolean(req.body?.mixedArena);
    const aiSpeed: AiSpeed =
      req.body?.aiSpeed === 'fast'
        ? 'fast'
        : req.body?.aiSpeed === 'slow'
          ? 'slow'
          : 'normal';
    const seatDifficulties = mixedArena
      ? MIXED_ARENA_LINEUP.slice(0, totalSeats)
      : undefined;

    const initial = createInitialState({
      roomSlug: requestedSlug,
      humanName: hostName,
      aiCount: totalSeats - 1,
      difficulty,
      mode: 'online',
      allAi,
      seatDifficulties,
    });

    // Assign clean seat IDs and mark the creator as host (or spectator-host for All-AI rooms)
    const players = initial.players.map((p, idx) => ({
      ...p,
      id: `seat-${idx}`,
      isHost: !allAi && p.isHuman,
      connected: true,
    }));
    const hostSeat = allAi ? null : players.find((p) => p.isHost) ?? null;
    const state: GameState = { ...initial, players };

    const token = generateToken();
    const credentials = new Map<string, SeatCredential>();
    credentials.set(token, {
      playerId: hostSeat ? hostSeat.id : '__spectator_host__',
      token,
      isHost: true,
    });

    const room: ServerRoom = {
      slug: requestedSlug,
      difficulty,
      allAi,
      seatDifficulties,
      aiSpeed,
      aiPaused: false,
      state,
      credentials,
      clients: new Map(),
      aiTimer: null,
      lastActivityAt: Date.now(),
    };
    rooms.set(requestedSlug, room);
    scheduleAiTurnIfNeeded(room);

    res.status(201).json({
      slug: requestedSlug,
      token,
      viewerPlayerId: hostSeat ? hostSeat.id : null,
      isHost: true,
      role: hostSeat ? 'player' : 'spectator',
      state: projectStateForViewer(room.state, hostSeat ? hostSeat.id : null),
      summary: buildRoomSummary(room.state, room.difficulty, {
        allAi: room.allAi,
        aiSpeed: room.aiSpeed,
        aiPaused: room.aiPaused,
      }),
    });
  });

  // Join an existing room (replaces an AI seat; reconnects if a valid seat token is provided; falls back to spectator if full)
  app.post('/api/rooms/:slug/join', (req: Request, res: Response) => {
    const slug = parseSlug(req.params.slug);
    if (!slug) {
      res.status(400).json({ error: 'Invalid room slug.' });
      return;
    }
    const room = rooms.get(slug);
    if (!room) {
      res.status(404).json({ error: 'Room not found.' });
      return;
    }

    // Reconnect existing seat holder if they present a valid token
    const existingCred = verifyRoomToken(room, parseBearerToken(req));
    if (existingCred) {
      const seat = room.state.players.find((p) => p.id === existingCred.playerId);
      if (seat && seat.isHuman) {
        room.state = setPlayerConnected(room.state, seat.id, true);
        broadcastRoom(room);
        res.json({
          slug: room.slug,
          token: existingCred.token,
          viewerPlayerId: seat.id,
          isHost: existingCred.isHost,
          role: 'player',
          state: projectStateForViewer(room.state, seat.id),
          summary: buildRoomSummary(room.state, room.difficulty, { allAi: room.allAi, aiSpeed: room.aiSpeed, aiPaused: room.aiPaused }),
        });
        return;
      }
    }

    const playerName = cleanName(req.body?.playerName, 'Guest');
    const claimed = claimAiSeat(room.state, playerName);

    // All seats filled by humans -> allow spectating cleanly
    if (!claimed) {
      res.json({
        slug: room.slug,
        token: null,
        viewerPlayerId: null,
        isHost: false,
        role: 'spectator',
        state: projectStateForViewer(room.state, null),
        summary: buildRoomSummary(room.state, room.difficulty, { allAi: room.allAi, aiSpeed: room.aiSpeed, aiPaused: room.aiPaused }),
      });
      return;
    }

    room.state = claimed.state;
    const token = generateToken();
    room.credentials.set(token, {
      playerId: claimed.playerId,
      token,
      isHost: false,
    });

    broadcastRoom(room);
    scheduleAiTurnIfNeeded(room);

    res.json({
      slug: room.slug,
      token,
      viewerPlayerId: claimed.playerId,
      isHost: false,
      role: 'player',
      state: projectStateForViewer(room.state, claimed.playerId),
      summary: buildRoomSummary(room.state, room.difficulty, { allAi: room.allAi, aiSpeed: room.aiSpeed, aiPaused: room.aiPaused }),
    });
  });

  // Real-time Server-Sent Events stream (authenticated via Authorization: Bearer <token> or spectator if omitted)
  app.get('/api/rooms/:slug/events', (req: Request, res: Response) => {
    const slug = parseSlug(req.params.slug);
    if (!slug) {
      res.status(400).end();
      return;
    }
    const room = rooms.get(slug);
    if (!room) {
      res.status(404).end();
      return;
    }

    const cred = verifyRoomToken(room, parseBearerToken(req));
    const viewerPlayerId = cred ? cred.playerId : null;
    const clientId = crypto.randomBytes(12).toString('hex');

    res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
    res.setHeader('Cache-Control', 'no-cache, no-transform');
    res.setHeader('Connection', 'keep-alive');
    res.setHeader('X-Accel-Buffering', 'no');
    res.flushHeaders?.();

    const client: StreamClient = { id: clientId, playerId: viewerPlayerId, res };
    room.clients.set(clientId, client);

    if (viewerPlayerId) {
      syncConnectionStatus(room, viewerPlayerId);
    }

    // Send initial snapshot immediately
    sendSseEvent(res, 'state', {
      state: projectStateForViewer(room.state, viewerPlayerId),
      viewerPlayerId,
      summary: buildRoomSummary(room.state, room.difficulty, { allAi: room.allAi, aiSpeed: room.aiSpeed, aiPaused: room.aiPaused }),
    });

    const keepAlive = setInterval(() => {
      try {
        res.write(': ping\n\n');
      } catch {
        clearInterval(keepAlive);
      }
    }, 20000);

    req.on('close', () => {
      clearInterval(keepAlive);
      room.clients.delete(clientId);
      if (viewerPlayerId && rooms.has(slug)) {
        syncConnectionStatus(room, viewerPlayerId);
      }
    });
  });

  // Dispatch a player action (server-authoritative)
  app.post('/api/rooms/:slug/action', (req: Request, res: Response) => {
    const slug = parseSlug(req.params.slug);
    if (!slug) {
      res.status(400).json({ error: 'Invalid room slug.' });
      return;
    }
    const room = rooms.get(slug);
    if (!room) {
      res.status(404).json({ error: 'Room not found.' });
      return;
    }

    const cred = verifyRoomToken(room, parseBearerToken(req));
    if (!cred) {
      res.status(401).json({ error: 'Valid seat token required.' });
      return;
    }

    const action = sanitizeIncomingAction(req.body, cred.playerId);
    if (!action) {
      res.status(400).json({ error: 'Invalid action payload.' });
      return;
    }

    const next = applyAction(room.state, action);
    if (next === room.state) {
      res.status(409).json({ error: 'Action is not legal in the current game state.' });
      return;
    }

    room.state = next;
    broadcastRoom(room);
    scheduleAiTurnIfNeeded(room);

    res.json({
      ok: true,
      state: projectStateForViewer(room.state, cred.playerId),
      summary: buildRoomSummary(room.state, room.difficulty, { allAi: room.allAi, aiSpeed: room.aiSpeed, aiPaused: room.aiPaused }),
    });
  });

  // Host action: hand a human seat back to AI (for disconnected/departed friends)
  app.post('/api/rooms/:slug/host/release-seat', (req: Request, res: Response) => {
    const slug = parseSlug(req.params.slug);
    if (!slug) {
      res.status(400).json({ error: 'Invalid room slug.' });
      return;
    }
    const room = rooms.get(slug);
    if (!room) {
      res.status(404).json({ error: 'Room not found.' });
      return;
    }
    const cred = verifyRoomToken(room, parseBearerToken(req));
    if (!cred || !cred.isHost) {
      res.status(403).json({ error: 'Only the room host can hand a seat to AI.' });
      return;
    }
    const targetPlayerId = typeof req.body?.playerId === 'string' ? req.body.playerId : '';
    if (!targetPlayerId || targetPlayerId === cred.playerId) {
      res.status(400).json({ error: 'Choose another human seat to release.' });
      return;
    }

    room.state = releaseSeatToAi(room.state, targetPlayerId, room.difficulty);
    // Revoke token for the released seat so the old browser cannot act on that AI seat
    for (const [token, seatCred] of room.credentials.entries()) {
      if (seatCred.playerId === targetPlayerId) {
        room.credentials.delete(token);
      }
    }
    for (const client of room.clients.values()) {
      if (client.playerId === targetPlayerId) {
        client.playerId = null;
      }
    }

    broadcastRoom(room);
    scheduleAiTurnIfNeeded(room);

    res.json({
      ok: true,
      summary: buildRoomSummary(room.state, room.difficulty, {
        allAi: room.allAi,
        aiSpeed: room.aiSpeed,
        aiPaused: room.aiPaused,
      }),
    });
  });

  // Host action: adjust AI turn pacing or pause/resume (useful for All-AI spectator matches)
  app.post('/api/rooms/:slug/speed', (req: Request, res: Response) => {
    const slug = parseSlug(req.params.slug);
    if (!slug) {
      res.status(400).json({ error: 'Invalid room slug.' });
      return;
    }
    const room = rooms.get(slug);
    if (!room) {
      res.status(404).json({ error: 'Room not found.' });
      return;
    }
    const cred = verifyRoomToken(room, parseBearerToken(req));
    if (!cred || !cred.isHost) {
      res.status(403).json({ error: 'Only the room host can change AI speed.' });
      return;
    }
    if (req.body?.aiSpeed === 'slow' || req.body?.aiSpeed === 'normal' || req.body?.aiSpeed === 'fast') {
      room.aiSpeed = req.body.aiSpeed;
    }
    if (typeof req.body?.aiPaused === 'boolean') {
      room.aiPaused = req.body.aiPaused;
    }
    broadcastRoom(room);
    scheduleAiTurnIfNeeded(room);
    res.json({ ok: true, aiSpeed: room.aiSpeed, aiPaused: room.aiPaused });
  });

  // Host action: change AI strength mid-match (for all AI seats or a specific AI seat)
  app.post('/api/rooms/:slug/difficulty', (req: Request, res: Response) => {
    const slug = parseSlug(req.params.slug);
    if (!slug) {
      res.status(400).json({ error: 'Invalid room slug.' });
      return;
    }
    const room = rooms.get(slug);
    if (!room) {
      res.status(404).json({ error: 'Room not found.' });
      return;
    }
    const cred = verifyRoomToken(room, parseBearerToken(req));
    if (!cred || !cred.isHost) {
      res.status(403).json({ error: 'Only the room host can change AI strength.' });
      return;
    }
    const rawDiff = req.body?.difficulty;
    if (typeof rawDiff !== 'string' || !ALLOWED_DIFFICULTIES.includes(rawDiff as Difficulty)) {
      res.status(400).json({ error: 'Invalid AI difficulty.' });
      return;
    }
    const nextDifficulty = rawDiff as Difficulty;
    const targetPlayerId =
      typeof req.body?.playerId === 'string' && req.body.playerId.trim()
        ? req.body.playerId.trim()
        : undefined;

    if (targetPlayerId) {
      const targetIdx = room.state.players.findIndex((p) => p.id === targetPlayerId);
      if (targetIdx === -1 || room.state.players[targetIdx].isHuman) {
        res.status(400).json({ error: 'Target seat is not an AI player.' });
        return;
      }
      if (room.seatDifficulties) {
        room.seatDifficulties = [...room.seatDifficulties];
        room.seatDifficulties[targetIdx] = nextDifficulty;
      }
    } else {
      room.difficulty = nextDifficulty;
      room.seatDifficulties = undefined;
    }

    room.state = setAiDifficulty(
      room.state,
      nextDifficulty,
      targetPlayerId,
      DIFFICULTY_LABELS[nextDifficulty]
    );
    broadcastRoom(room);
    scheduleAiTurnIfNeeded(room);

    res.json({
      ok: true,
      difficulty: room.difficulty,
      summary: buildRoomSummary(room.state, room.difficulty, {
        allAi: room.allAi,
        aiSpeed: room.aiSpeed,
        aiPaused: room.aiPaused,
      }),
    });
  });

  // Host action: start a fresh rematch keeping all joined human players seated
  app.post('/api/rooms/:slug/restart', (req: Request, res: Response) => {
    const slug = parseSlug(req.params.slug);
    if (!slug) {
      res.status(400).json({ error: 'Invalid room slug.' });
      return;
    }
    const room = rooms.get(slug);
    if (!room) {
      res.status(404).json({ error: 'Room not found.' });
      return;
    }
    const cred = verifyRoomToken(room, parseBearerToken(req));
    if (!cred || !cred.isHost) {
      res.status(403).json({ error: 'Only the room host can restart the match.' });
      return;
    }

    const totalSeats = room.state.players.length;
    const freshSeed = `${room.slug}-${Date.now().toString(36)}`;
    const freshBase = createInitialState({
      roomSlug: freshSeed,
      humanName: 'Host',
      aiCount: totalSeats - 1,
      difficulty: room.difficulty,
      mode: 'online',
      allAi: room.allAi,
      seatDifficulties: room.seatDifficulties,
    });
    const rematch = reattachHumansOnRestart(
      { ...freshBase, roomSlug: room.slug },
      room.state.players,
      room.difficulty
    );

    // Remap tokens and connected SSE clients to their new seat IDs
    for (const seatCred of room.credentials.values()) {
      const mapped = rematch.seatIdMap.get(seatCred.playerId);
      if (mapped) seatCred.playerId = mapped;
    }
    for (const client of room.clients.values()) {
      if (client.playerId) {
        client.playerId = rematch.seatIdMap.get(client.playerId) ?? null;
      }
    }

    room.aiPaused = false;
    room.state = rematch.state;
    broadcastRoom(room);
    scheduleAiTurnIfNeeded(room);

    const viewerId = cred.playerId === '__spectator_host__' ? null : cred.playerId;
    res.json({
      ok: true,
      viewerPlayerId: viewerId,
      state: projectStateForViewer(room.state, viewerId),
      summary: buildRoomSummary(room.state, room.difficulty, {
        allAi: room.allAi,
        aiSpeed: room.aiSpeed,
        aiPaused: room.aiPaused,
      }),
    });
  });

  // Dev: mount Vite middleware; Prod: serve built static assets with SPA fallback
  const isProd = process.env.NODE_ENV === 'production';
  if (!isProd) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname);
    const publicDir = fs.existsSync(path.join(distDir, 'index.html'))
      ? distDir
      : path.resolve(__dirname, 'dist');
    app.use(express.static(publicDir));
    app.get('*', (req, res) => {
      if (req.path.startsWith('/api/')) {
        res.status(404).json({ error: 'Not found' });
        return;
      }
      const indexFile = path.resolve(publicDir, 'index.html');
      if (indexFile.startsWith(publicDir + path.sep) && fs.existsSync(indexFile)) {
        res.sendFile(indexFile);
      } else {
        res.status(404).send('App build not found');
      }
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Acquire server running on http://localhost:${PORT}`);
  });
}

createServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
