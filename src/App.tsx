import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  BookOpen,
  Check,
  Copy,
  Menu,
  Pause,
  Play,
  RotateCcw,
  Trophy,
  Volume2,
  VolumeX,
} from 'lucide-react';
import { ActionConsole } from './components/ActionConsole';
import { Board } from './components/Board';
import { ChainPanel } from './components/ChainPanel';
import { GameOverModal, PauseModal, RulesModal } from './components/GameModals';
import { PlayerStandings } from './components/PlayerStandings';
import { TileRack } from './components/TileRack';
import { TitleScreen } from './components/TitleScreen';
import { createInitialState, getActiveDecisionPlayerId } from './game/engine';
import { generateRoomSlug, sanitizeRoomSlug } from './game/rng';
import { AiSpeed, PublicRoomSummary } from './game/rooms';
import { classifyTile } from './game/rules';
import {
  buildRoomInviteUrl,
  createOnlineRoom,
  fetchModelStatus,
  fetchRoomSummary,
  joinOnlineRoom,
  readRoomSlugFromUrl,
  releaseRemoteSeat,
  restartRemoteRoom,
  sendRemoteAction,
  setRemoteAiDifficulty,
  setRemoteAiSpeed,
  subscribeToRemoteRoom,
} from './game/transport';
import {
  ChainId,
  Difficulty,
  GameAction,
  GameState,
  MergerDecision,
  TileId,
} from './game/types';
import { sound } from './utils/audio';
import { LanguageToggle, LocaleProvider, useLocale } from './i18n/LocaleContext';
import { translateLogMessage } from './i18n/logTranslator';
import {
  formatCurrency,
  getLocalizedDifficultyLabel,
  getLocalizedDifficultyTooltip,
} from './i18n/translations';
import {
  loadMatchHistory,
  loadPreferences,
  MatchRecord,
  recordMatchResult,
  savePreferences,
} from './utils/storage';

type ShellScreen = 'title' | 'playing' | 'paused' | 'gameover';

export default function App() {
  const initialPrefs = useMemo(() => loadPreferences(), []);
  return (
    <LocaleProvider initialLocale={initialPrefs.lang ?? 'en'}>
      <AppContent initialPrefs={initialPrefs} />
    </LocaleProvider>
  );
}

function AppContent({ initialPrefs }: { initialPrefs: ReturnType<typeof loadPreferences> }) {
  const { locale, t } = useLocale();
  const urlSlug = useMemo(() => readRoomSlugFromUrl(), []);
  const autostart = useMemo(() => {
    if (typeof window === 'undefined') return false;
    return new URLSearchParams(window.location.search).get('autostart') === '1';
  }, []);

  const [humanName, setHumanName] = useState(initialPrefs.humanName);
  const [aiCount, setAiCount] = useState(initialPrefs.aiCount);
  const [difficulty, setDifficulty] = useState<Difficulty>(initialPrefs.difficulty);
  const [allAi, setAllAi] = useState(false);
  const [mixedArena, setMixedArena] = useState(true);
  const [aiSpeed, setAiSpeed] = useState<AiSpeed>('fast');
  const [aiPaused, setAiPaused] = useState(false);
  const [modelLoaded, setModelLoaded] = useState(false);
  const [modelStatusChecked, setModelStatusChecked] = useState(false);
  const [modelGames, setModelGames] = useState<number | undefined>(undefined);
  const [muted, setMuted] = useState(initialPrefs.muted);
  const [roomSlug, setRoomSlug] = useState(
    () => sanitizeRoomSlug(urlSlug ?? '') || generateRoomSlug()
  );
  const [history, setHistory] = useState<MatchRecord[]>(() => loadMatchHistory());

  // Room session state (seat token kept strictly in React memory)
  const [existingRoom, setExistingRoom] = useState<PublicRoomSummary | null>(null);
  const [checkingRoom, setCheckingRoom] = useState(false);
  const [busy, setBusy] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [remoteToken, setRemoteToken] = useState<string | null>(null);
  const [viewerPlayerId, setViewerPlayerId] = useState<string | null>(null);
  const [isHost, setIsHost] = useState(false);
  const [isRoomAllAi, setIsRoomAllAi] = useState(false);
  const [roomDifficulty, setRoomDifficulty] = useState<Difficulty>(initialPrefs.difficulty);
  const [copiedInvite, setCopiedInvite] = useState(false);

  const [gameState, setGameState] = useState<GameState>(() =>
    createInitialState({
      roomSlug: sanitizeRoomSlug(urlSlug ?? '') || 'acquire-lobby',
      humanName: initialPrefs.humanName,
      aiCount: initialPrefs.aiCount,
      difficulty: initialPrefs.difficulty,
    })
  );
  const [screen, setScreen] = useState<ShellScreen>('title');
  const [showRules, setShowRules] = useState(false);
  const [showGameOverModal, setShowGameOverModal] = useState(true);
  const [hoveredTile, setHoveredTile] = useState<TileId | null>(null);
  const [highlightedChain, setHighlightedChain] = useState<ChainId | null>(null);

  const recordedRoomRef = useRef<string | null>(null);
  const streamUnsubRef = useRef<(() => void) | null>(null);
  const prevStateRef = useRef<GameState>(gameState);
  const autostartDoneRef = useRef(false);

  useEffect(() => {
    sound.setMuted(muted);
  }, [muted]);

  useEffect(() => {
    savePreferences({
      humanName,
      aiCount,
      difficulty,
      muted,
      aiSpeed,
      lang: locale,
    });
  }, [humanName, aiCount, difficulty, muted, aiSpeed, locale]);

  useEffect(() => {
    document.body.dataset.state = screen;
  }, [screen]);

  // Check whether a trained RL model file is available on the server
  useEffect(() => {
    if (screen !== 'title' && modelStatusChecked) return;
    let cancelled = false;
    void fetchModelStatus().then((status) => {
      if (!cancelled) {
        setModelLoaded(status.loaded);
        setModelGames(status.meta?.games);
        setModelStatusChecked(true);
      }
    });
    return () => {
      cancelled = true;
    };
  }, [screen, modelStatusChecked]);

  // Check if the entered room slug already exists on the server
  useEffect(() => {
    if (screen !== 'title') return;
    const clean = sanitizeRoomSlug(roomSlug);
    if (clean.length < 3) {
      setExistingRoom(null);
      return;
    }

    let cancelled = false;
    setCheckingRoom(true);
    const timer = window.setTimeout(async () => {
      try {
        const summary = await fetchRoomSummary(clean);
        if (!cancelled) {
          setExistingRoom(summary);
        }
      } catch {
        if (!cancelled) {
          setExistingRoom(null);
        }
      } finally {
        if (!cancelled) {
          setCheckingRoom(false);
        }
      }
    }, 200);

    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [roomSlug, screen]);

  const stopStream = useCallback(() => {
    streamUnsubRef.current?.();
    streamUnsubRef.current = null;
  }, []);

  useEffect(() => {
    return () => {
      stopStream();
    };
  }, [stopStream]);

  const playStateSound = useCallback((prev: GameState, next: GameState) => {
    if (next.phase === 'GAME_OVER' && prev.phase !== 'GAME_OVER') {
      sound.playVictory();
      return;
    }
    const latest = next.log[0];
    if (!latest || latest.id === prev.log[0]?.id) return;
    if (latest.kind === 'found') sound.playFoundChain();
    else if (latest.kind === 'merge' || latest.kind === 'payout') sound.playMerger();
    else if (latest.kind === 'buy') sound.playBuyStock();
    else if (latest.kind === 'place' || latest.kind === 'grow') sound.playTilePlace();
  }, []);

  const updateUrlRoomParam = useCallback((slug: string) => {
    if (typeof window === 'undefined') return;
    const url = new URL(window.location.href);
    url.searchParams.delete('autostart');
    url.searchParams.set('room', slug);
    window.history.replaceState({}, '', url.toString());
  }, []);

  const openSession = useCallback(
    (session: {
      slug: string;
      token: string | null;
      viewerPlayerId: string | null;
      isHost: boolean;
      state: GameState;
      summary?: PublicRoomSummary;
    }) => {
      stopStream();
      setRoomSlug(session.slug);
      setRemoteToken(session.token);
      setViewerPlayerId(session.viewerPlayerId);
      setIsHost(session.isHost);
      setIsRoomAllAi(Boolean(session.summary?.allAi));
      if (session.summary?.aiSpeed) setAiSpeed(session.summary.aiSpeed);
      setAiPaused(Boolean(session.summary?.aiPaused));
      if (session.summary?.difficulty) setRoomDifficulty(session.summary.difficulty);
      setGameState(session.state);
      prevStateRef.current = session.state;
      setHoveredTile(null);
      setHighlightedChain(null);
      setShowRules(false);
      setShowGameOverModal(session.state.phase === 'GAME_OVER');
      setErrorMessage(null);
      setActionError(null);
      recordedRoomRef.current = null;
      updateUrlRoomParam(session.slug);

      streamUnsubRef.current = subscribeToRemoteRoom({
        slug: session.slug,
        token: session.token,
        onUpdate: (payload) => {
          const prevPhase = prevStateRef.current.phase;
          playStateSound(prevStateRef.current, payload.state);
          prevStateRef.current = payload.state;
          setGameState(payload.state);
          setViewerPlayerId(payload.viewerPlayerId);
          setIsRoomAllAi(Boolean(payload.summary?.allAi));
          if (payload.summary?.aiSpeed) setAiSpeed(payload.summary.aiSpeed);
          if (typeof payload.summary?.aiPaused === 'boolean') {
            setAiPaused(payload.summary.aiPaused);
          }
          if (payload.summary?.difficulty) setRoomDifficulty(payload.summary.difficulty);
          if (prevPhase !== 'GAME_OVER' && payload.state.phase === 'GAME_OVER') {
            setShowGameOverModal(true);
          }
          setActionError(null);
        },
        onError: () => {
          setActionError(t.errors.reconnecting);
        },
      });

      if (document.activeElement instanceof HTMLElement) {
        document.activeElement.blur();
      }
      setScreen(session.state.phase === 'GAME_OVER' ? 'gameover' : 'playing');
      sound.playClick();
    },
    [stopStream, updateUrlRoomParam, playStateSound, t]
  );

  const handleCreateRoom = useCallback(async () => {
    const clean = sanitizeRoomSlug(roomSlug) || generateRoomSlug();
    setBusy(true);
    setErrorMessage(null);
    try {
      const session = await createOnlineRoom({
        slug: clean,
        hostName: humanName.trim() || t.common.hostFallback,
        totalSeats: aiCount + 1,
        difficulty,
        allAi,
        mixedArena: allAi && mixedArena,
        aiSpeed: allAi ? aiSpeed : 'normal',
      });
      openSession(session);
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : t.errors.startRoom);
    } finally {
      setBusy(false);
    }
  }, [roomSlug, humanName, aiCount, difficulty, allAi, mixedArena, aiSpeed, openSession, t]);

  const handleJoinRoom = useCallback(async () => {
    const clean = sanitizeRoomSlug(roomSlug);
    if (!clean) {
      setErrorMessage(t.errors.invalidSlug);
      return;
    }
    setBusy(true);
    setErrorMessage(null);
    try {
      const session = await joinOnlineRoom({
        slug: clean,
        playerName: humanName.trim() || t.common.guestFallback,
        existingToken: remoteToken,
      });
      openSession(session);
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : t.errors.joinRoom);
    } finally {
      setBusy(false);
    }
  }, [roomSlug, humanName, remoteToken, openSession, t]);

  // Support ?autostart=1 by creating or joining the room automatically
  useEffect(() => {
    if (!autostart || autostartDoneRef.current) return;
    autostartDoneRef.current = true;
    const clean = sanitizeRoomSlug(roomSlug) || generateRoomSlug();
    void (async () => {
      try {
        const existing = await fetchRoomSummary(clean);
        if (existing?.exists) {
          const session = await joinOnlineRoom({
            slug: clean,
            playerName: humanName.trim() || 'Guest',
          });
          openSession(session);
        } else {
          const session = await createOnlineRoom({
            slug: clean,
            hostName: humanName.trim() || 'You',
            totalSeats: aiCount + 1,
            difficulty,
          });
          openSession(session);
        }
      } catch (err) {
        setErrorMessage(err instanceof Error ? err.message : 'Could not start game room.');
      }
    })();
  }, [autostart, roomSlug, humanName, aiCount, difficulty, openSession]);

  const dispatchAction = useCallback(
    async (action: GameAction) => {
      if (!remoteToken) return;
      try {
        setActionError(null);
        const result = await sendRemoteAction({
          slug: gameState.roomSlug,
          token: remoteToken,
          action,
        });
        const prevPhase = prevStateRef.current.phase;
        playStateSound(prevStateRef.current, result.state);
        prevStateRef.current = result.state;
        setGameState(result.state);
        if (prevPhase !== 'GAME_OVER' && result.state.phase === 'GAME_OVER') {
          setShowGameOverModal(true);
        }
      } catch (err) {
        setActionError(err instanceof Error ? err.message : t.errors.sendMove);
      }
    },
    [remoteToken, gameState.roomSlug, playStateSound, t]
  );

  // Sync game over state and record match once into localStorage history
  useEffect(() => {
    if (screen === 'title') return;
    if (gameState.phase === 'GAME_OVER' && gameState.endGameSummary) {
      setScreen('gameover');
      const runKey = `${gameState.roomSlug}-${gameState.turnNumber}`;
      if (recordedRoomRef.current !== runKey) {
        recordedRoomRef.current = runKey;
        const myStanding = viewerPlayerId
          ? gameState.endGameSummary.standings.find((s) => s.playerId === viewerPlayerId)
          : undefined;
        if (myStanding) {
          const nextHistory = recordMatchResult({
            roomSlug: gameState.roomSlug,
            date: new Date().toISOString(),
            finalCash: myStanding.finalCash,
            rank: myStanding.rank,
            won: gameState.endGameSummary.winners.includes(myStanding.playerId),
            players: gameState.players.length,
            difficulty,
          });
          setHistory(nextHistory);
        }
      }
    } else if (screen === 'gameover' && gameState.phase !== 'GAME_OVER') {
      setScreen('playing');
    }
  }, [
    screen,
    gameState.phase,
    gameState.endGameSummary,
    gameState.roomSlug,
    gameState.turnNumber,
    gameState.players.length,
    viewerPlayerId,
    difficulty,
  ]);

  // Keyboard shortcuts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      const inInput = tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT';

      if (screen === 'title') {
        if (!inInput && !showRules && (e.key === 'Enter' || e.key === ' ')) {
          e.preventDefault();
          if (existingRoom?.exists) void handleJoinRoom();
          else void handleCreateRoom();
        } else if (e.key === 'Escape' && showRules) {
          setShowRules(false);
        }
        return;
      }

      if (e.key.toLowerCase() === 'm' && !inInput) {
        setMuted((prev) => !prev);
        return;
      }

      if (showRules) {
        if (e.key === 'Escape') setShowRules(false);
        return;
      }

      if (e.key === 'Escape' || (e.key.toLowerCase() === 'p' && !inInput)) {
        if (screen === 'gameover' && showGameOverModal && e.key === 'Escape') {
          setShowGameOverModal(false);
        } else if (screen === 'playing') {
          setScreen('paused');
        } else if (screen === 'paused') {
          setScreen(gameState.phase === 'GAME_OVER' ? 'gameover' : 'playing');
        }
        return;
      }

      if (screen !== 'playing') return;

      if (!inInput && gameState.phase === 'PLACE_TILE' && viewerPlayerId) {
        const activeId = getActiveDecisionPlayerId(gameState);
        const me = gameState.players.find((p) => p.id === viewerPlayerId);
        if (me && activeId === me.id) {
          const num = parseInt(e.key, 10);
          if (num >= 1 && num <= 6 && me.tiles[num - 1]) {
            const tileId = me.tiles[num - 1];
            const cls = classifyTile(gameState.board, tileId);
            if (cls.status !== 'dead' && cls.status !== 'blocked') {
              e.preventDefault();
              void dispatchAction({ type: 'PLACE_TILE', playerId: me.id, tileId });
              setHoveredTile(null);
            }
          }
        }
      }
    };

    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [
    screen,
    showRules,
    showGameOverModal,
    existingRoom,
    gameState,
    viewerPlayerId,
    handleJoinRoom,
    handleCreateRoom,
    dispatchAction,
  ]);

  const handleLeaveToTitle = useCallback(() => {
    stopStream();
    setShowRules(false);
    setActionError(null);
    setRemoteToken(null);
    setViewerPlayerId(null);
    setIsHost(false);
    setScreen('title');
  }, [stopStream]);

  const handleRestartMatch = useCallback(async () => {
    if (!remoteToken || !isHost) return;
    try {
      const res = await restartRemoteRoom({ slug: gameState.roomSlug, token: remoteToken });
      setViewerPlayerId(res.viewerPlayerId);
      setGameState(res.state);
      prevStateRef.current = res.state;
      setAiPaused(false);
      setShowGameOverModal(false);
      recordedRoomRef.current = null;
      setScreen('playing');
    } catch (err) {
      setActionError(err instanceof Error ? err.message : t.errors.restartRoom);
    }
  }, [gameState.roomSlug, remoteToken, isHost, t]);

  const handleReleaseSeat = useCallback(
    async (targetPlayerId: string) => {
      if (!remoteToken || !isHost) return;
      try {
        await releaseRemoteSeat({
          slug: gameState.roomSlug,
          token: remoteToken,
          playerId: targetPlayerId,
        });
      } catch (err) {
        setActionError(err instanceof Error ? err.message : t.errors.switchSeat);
      }
    },
    [remoteToken, isHost, gameState.roomSlug, t]
  );

  const handleChangeAiSpeed = useCallback(
    async (nextSpeed: AiSpeed) => {
      if (!remoteToken || !isHost) return;
      setAiSpeed(nextSpeed);
      await setRemoteAiSpeed({
        slug: gameState.roomSlug,
        token: remoteToken,
        aiSpeed: nextSpeed,
      });
    },
    [remoteToken, isHost, gameState.roomSlug]
  );

  const handleToggleAiPause = useCallback(async () => {
    if (!remoteToken || !isHost) return;
    const nextPaused = !aiPaused;
    setAiPaused(nextPaused);
    await setRemoteAiSpeed({
      slug: gameState.roomSlug,
      token: remoteToken,
      aiPaused: nextPaused,
    });
  }, [remoteToken, isHost, aiPaused, gameState.roomSlug]);

  const handleChangeAiDifficulty = useCallback(
    async (nextDifficulty: Difficulty, targetPlayerId?: string) => {
      if (!remoteToken || !isHost) return;
      try {
        setActionError(null);
        if (!targetPlayerId) {
          setRoomDifficulty(nextDifficulty);
          setDifficulty(nextDifficulty);
        }
        const summary = await setRemoteAiDifficulty({
          slug: gameState.roomSlug,
          token: remoteToken,
          difficulty: nextDifficulty,
          playerId: targetPlayerId,
        });
        if (summary?.difficulty) {
          setRoomDifficulty(summary.difficulty);
        }
      } catch (err) {
        setActionError(err instanceof Error ? err.message : t.errors.changeAiStrength);
      }
    },
    [remoteToken, isHost, gameState.roomSlug, t]
  );

  const handleCopyInvite = useCallback(async () => {
    if (isRoomAllAi) return;
    try {
      await navigator.clipboard.writeText(buildRoomInviteUrl(gameState.roomSlug));
      setCopiedInvite(true);
      setTimeout(() => setCopiedInvite(false), 1800);
    } catch {
      setCopiedInvite(false);
    }
  }, [isRoomAllAi, gameState.roomSlug]);

  const me = viewerPlayerId ? gameState.players.find((p) => p.id === viewerPlayerId) : null;
  const activeId = getActiveDecisionPlayerId(gameState);
  const isHumanPlacePhase = Boolean(
    screen === 'playing' && me && activeId === me.id && gameState.phase === 'PLACE_TILE'
  );
  const bagRemaining = gameState.bagCount ?? gameState.bag.length;
  const aiPlayers = gameState.players.filter((p) => !p.isHuman);
  const aiDiffSet = new Set(aiPlayers.map((p) => p.difficulty ?? roomDifficulty));
  const uniformAiDifficulty: Difficulty | 'mixed' =
    aiDiffSet.size === 1 ? (aiDiffSet.values().next().value as Difficulty) : aiDiffSet.size > 1 ? 'mixed' : roomDifficulty;

  const bestCash = history.reduce((max, r) => Math.max(max, r.finalCash), 0);
  const winsCount = history.filter((r) => r.won).length;

  if (screen === 'title') {
    return (
      <>
        <TitleScreen
          humanName={humanName}
          aiCount={aiCount}
          difficulty={difficulty}
          allAi={allAi}
          mixedArena={mixedArena}
          modelLoaded={modelLoaded}
          modelStatusChecked={modelStatusChecked}
          modelGames={modelGames}
          roomSlug={roomSlug}
          existingRoom={existingRoom}
          checkingRoom={checkingRoom}
          isBusy={busy}
          errorMessage={errorMessage}
          hasSavedHistory={history.length > 0}
          bestCash={bestCash}
          winsCount={winsCount}
          onHumanNameChange={setHumanName}
          onAiCountChange={setAiCount}
          onDifficultyChange={setDifficulty}
          onAllAiChange={setAllAi}
          onMixedArenaChange={setMixedArena}
          onRoomSlugChange={(val) => {
            setRoomSlug(val);
            setErrorMessage(null);
          }}
          onCreateRoom={() => void handleCreateRoom()}
          onJoinRoom={() => void handleJoinRoom()}
          onOpenRules={() => setShowRules(true)}
        />
        {showRules && <RulesModal modelGames={modelGames} onClose={() => setShowRules(false)} />}
      </>
    );
  }

  return (
    <div className="min-h-screen w-full bg-[#161c20] text-[#f3f1ea] flex flex-col">
      {/* Compact Game HUD Perimeter Strip */}
      <div className="w-full border-b border-white/10 bg-[#12171b] px-4 sm:px-6 py-2.5 flex items-center justify-between gap-4">
        <div className="flex items-center gap-3 min-w-0">
          <span
            className="text-lg font-semibold tracking-tight text-[#f3f1ea] whitespace-nowrap shrink-0"
            style={{ fontFamily: 'var(--font-display)' }}
          >
            Acquire
          </span>
          <span className="text-white/20 hidden sm:inline" aria-hidden="true">|</span>
          <div className="hidden sm:flex items-center gap-2 text-xs font-mono text-[#9da8b0] tabular-nums whitespace-nowrap">
            <span>{t.common.turn} <strong className="text-[#eceae2]">{gameState.turnNumber}</strong></span>
            <span aria-hidden="true">·</span>
            <span>{t.common.bag} <strong className="text-[#eceae2]">{bagRemaining}</strong></span>
            <span aria-hidden="true">·</span>
            <span className="text-[#8d9aa2]">{gameState.roomSlug}</span>
            {gameState.phase === 'GAME_OVER' ? (
              <>
                <span aria-hidden="true">·</span>
                <span className="text-[#e3c170] font-semibold">{t.hud.gameOverBadge}</span>
              </>
            ) : isRoomAllAi && aiPaused ? (
              <>
                <span aria-hidden="true">·</span>
                <span className="text-[#e3c170] font-semibold">{t.hud.pausedBadge}</span>
              </>
            ) : null}
          </div>
          <button
            type="button"
            disabled={isRoomAllAi}
            aria-disabled={isRoomAllAi}
            onClick={() => void handleCopyInvite()}
            className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md border text-[11px] font-medium transition-colors whitespace-nowrap shrink-0 ${
              isRoomAllAi
                ? 'border-white/10 bg-white/5 text-[#6c7780] opacity-50 cursor-not-allowed'
                : 'border-[#c9a14a]/50 bg-[#c9a14a]/10 hover:bg-[#c9a14a]/20 text-[#f3dca0] cursor-pointer'
            }`}
          >
            {copiedInvite && !isRoomAllAi ? (
              <>
                <Check className="w-3 h-3 text-[#5cc48f]" aria-hidden="true" />
                <span>{t.hud.copied}</span>
              </>
            ) : (
              <>
                <Copy className="w-3 h-3" aria-hidden="true" />
                <span>{t.hud.inviteLink}</span>
              </>
            )}
          </button>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          {isHost && aiPlayers.length > 0 && gameState.phase !== 'GAME_OVER' && (
            <label className="inline-flex items-center gap-1.5 text-[11px] font-mono text-[#9da8b0] whitespace-nowrap shrink-0">
              <span className="hidden md:inline">{t.hud.aiSelectLabel}</span>
              <select
                aria-label={t.hud.aiSelectAria}
                title={
                  uniformAiDifficulty === 'mixed'
                    ? t.hud.aiMixedTooltip
                    : getLocalizedDifficultyTooltip(uniformAiDifficulty, locale, modelGames)
                }
                value={uniformAiDifficulty}
                onChange={(e) => {
                  const val = e.target.value;
                  if (val !== 'mixed') {
                    void handleChangeAiDifficulty(val as Difficulty);
                  }
                  e.currentTarget.blur();
                }}
                className={`px-2 py-1 rounded-md border border-white/15 bg-[#1b2227] hover:bg-[#232c32] text-[11px] font-mono cursor-pointer focus:outline-none focus:border-[#c9a14a] transition-colors ${
                  uniformAiDifficulty === 'neural' ? 'text-[#d9b86c]' : 'text-[#eceae2]'
                }`}
              >
                {uniformAiDifficulty === 'mixed' && (
                  <option value="mixed" disabled className="bg-[#161c20] text-[#9da8b0]">
                    {t.common.mixed}
                  </option>
                )}
                {(['casual', 'balanced', 'sharp', 'neural'] as Difficulty[]).map((opt) => (
                  <option key={opt} value={opt} className="bg-[#161c20] text-[#f3f1ea]">
                    {opt === 'neural' && modelStatusChecked && !modelLoaded
                      ? `${getLocalizedDifficultyLabel(opt, locale)} ${t.hud.sharpFallbackSuffix}`
                      : getLocalizedDifficultyLabel(opt, locale)}
                  </option>
                ))}
              </select>
            </label>
          )}
          {isHost && isRoomAllAi && gameState.phase !== 'GAME_OVER' && (
            <div className="inline-flex items-center gap-1.5 shrink-0">
              <button
                type="button"
                onClick={() => void handleToggleAiPause()}
                aria-label={aiPaused ? t.hud.resumeAi : t.hud.pauseAi}
                title={aiPaused ? t.hud.resumeAi : t.hud.pauseAi}
                className={`inline-flex items-center gap-1 px-2 py-1 rounded-md border text-[11px] font-mono transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  aiPaused
                    ? 'border-[#c9a14a]/70 bg-[#c9a14a]/20 hover:bg-[#c9a14a]/30 text-[#f3dca0]'
                    : 'border-white/15 bg-white/5 hover:bg-white/10 text-[#eceae2]'
                }`}
              >
                {aiPaused ? (
                  <Play className="w-3 h-3" aria-hidden="true" />
                ) : (
                  <Pause className="w-3 h-3" aria-hidden="true" />
                )}
                <span>{aiPaused ? t.hud.resumeAi : t.hud.pauseAi}</span>
              </button>
              <select
                aria-label={t.hud.speedLabel}
                title={t.hud.speedLabel}
                value={aiSpeed}
                onChange={(e) => {
                  void handleChangeAiSpeed(e.target.value as AiSpeed);
                  e.currentTarget.blur();
                }}
                className="px-2 py-1 rounded-md border border-white/15 bg-[#1b2227] hover:bg-[#232c32] text-[11px] font-mono text-[#d9b86c] cursor-pointer focus:outline-none focus:border-[#c9a14a] transition-colors"
              >
                <option value="slow" className="bg-[#161c20] text-[#f3f1ea]">
                  {t.hud.speedOptionSlow}
                </option>
                <option value="normal" className="bg-[#161c20] text-[#f3f1ea]">
                  {t.hud.speedOptionNormal}
                </option>
                <option value="fast" className="bg-[#161c20] text-[#f3f1ea]">
                  {t.hud.speedOptionFast}
                </option>
              </select>
            </div>
          )}
          {gameState.phase === 'GAME_OVER' && (
            <button
              type="button"
              onClick={() => setShowGameOverModal(true)}
              className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md border border-[#c9a14a]/70 bg-[#c9a14a]/15 hover:bg-[#c9a14a]/25 text-[11px] font-semibold text-[#f3dca0] transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Trophy className="w-3.5 h-3.5" aria-hidden="true" />
              <span>{t.hud.resultsButton}</span>
            </button>
          )}
          {me && (
            <div className="text-xs font-mono tabular-nums mr-1 sm:mr-2 whitespace-nowrap">
              <span className="text-[#95a1a9] hidden md:inline">{t.common.cash} </span>
              <strong className="text-[#d9b86c]">{formatCurrency(me.cash, locale)}</strong>
            </div>
          )}

          <LanguageToggle />

          <button
            type="button"
            tabIndex={-1}
            onClick={(e) => {
              e.currentTarget.blur();
              setShowRules(true);
            }}
            aria-label={t.hud.rulesAria}
            title={t.hud.rulesTitle}
            className="p-1.5 rounded-md border border-white/15 text-[#aeb9c0] hover:text-white hover:bg-white/5 transition-colors cursor-pointer"
          >
            <BookOpen className="w-4 h-4" />
          </button>

          <button
            type="button"
            tabIndex={-1}
            onClick={(e) => {
              e.currentTarget.blur();
              setMuted((prev) => !prev);
            }}
            aria-label={muted ? t.hud.unmuteAria : t.hud.muteAria}
            title={muted ? t.hud.unmuteAria : t.hud.muteAria}
            className="p-1.5 rounded-md border border-white/15 text-[#aeb9c0] hover:text-white hover:bg-white/5 transition-colors cursor-pointer"
          >
            {muted ? <VolumeX className="w-4 h-4" /> : <Volume2 className="w-4 h-4" />}
          </button>

          <button
            type="button"
            tabIndex={-1}
            onClick={(e) => {
              e.currentTarget.blur();
              setScreen('paused');
            }}
            aria-label={t.hud.menuAria}
            title={t.hud.menuAria}
            className="p-1.5 rounded-md border border-white/15 text-[#aeb9c0] hover:text-white hover:bg-white/5 transition-colors cursor-pointer"
          >
            <Menu className="w-4 h-4" />
          </button>

          {isHost && (
            <button
              type="button"
              tabIndex={-1}
              onClick={(e) => {
                e.currentTarget.blur();
                void handleRestartMatch();
              }}
              aria-label={t.hud.rematchAria}
              title={t.hud.rematchAria}
              className="p-1.5 rounded-md border border-white/15 text-[#aeb9c0] hover:text-white hover:bg-white/5 transition-colors cursor-pointer"
            >
              <RotateCcw className="w-4 h-4" />
            </button>
          )}
        </div>
      </div>

      {actionError && (
        <div
          role="alert"
          className="bg-[#3a2221] border-b border-[#7c413e] px-4 py-1.5 text-center text-xs text-[#f5b4ad]"
        >
          {actionError}
        </div>
      )}

      {/* Main Playing Table Layout */}
      <main className="flex-1 w-full max-w-[1440px] mx-auto px-3 sm:px-5 py-2.5 sm:py-3 grid grid-cols-1 lg:grid-cols-[minmax(0,1fr)_356px] gap-3.5 items-start">
        {/* Left column: Board + Phase Action Console + Player Tile Rack */}
        <div className="flex flex-col gap-2.5 min-w-0">
          <Board
            board={gameState.board}
            humanTiles={me?.tiles ?? []}
            isHumanPlacePhase={isHumanPlacePhase}
            lastPlacedTile={gameState.lastPlacedTile}
            hoveredTile={hoveredTile}
            selectedTile={null}
            highlightedChain={highlightedChain}
            onHoverTile={setHoveredTile}
            onClickBoardTile={(tileId) => {
              if (!me || !isHumanPlacePhase) return;
              void dispatchAction({ type: 'PLACE_TILE', playerId: me.id, tileId });
              setHoveredTile(null);
            }}
          />

          <ActionConsole
            state={gameState}
            viewerPlayerId={viewerPlayerId}
            hoveredTile={hoveredTile}
            aiPaused={aiPaused}
            isHost={isHost}
            onFoundChain={(chainId: ChainId) => {
              if (!me) return;
              void dispatchAction({ type: 'FOUND_CHAIN', playerId: me.id, chainId });
            }}
            onChooseSurvivor={(chainId: ChainId) => {
              if (!me) return;
              void dispatchAction({ type: 'CHOOSE_SURVIVOR', playerId: me.id, chainId });
            }}
            onChooseNextDefunct={(chainId: ChainId) => {
              if (!me) return;
              void dispatchAction({ type: 'CHOOSE_NEXT_DEFUNCT', playerId: me.id, chainId });
            }}
            onResolveMerger={(decision: MergerDecision) => {
              if (!me) return;
              void dispatchAction({ type: 'RESOLVE_MERGER_SHARES', playerId: me.id, decision });
            }}
            onFinishBuy={(purchases: Partial<Record<ChainId, number>>, declareEnd?: boolean) => {
              if (!me) return;
              void dispatchAction({
                type: 'FINISH_BUY',
                playerId: me.id,
                purchases,
                declareEndGame: declareEnd,
              });
            }}
            onDeclareEndGame={() => {
              if (!me) return;
              void dispatchAction({ type: 'DECLARE_END_GAME', playerId: me.id });
            }}
            onOpenResults={() => setShowGameOverModal(true)}
            onPlayAgain={() => void handleRestartMatch()}
            onToggleAiPause={isHost && isRoomAllAi ? () => void handleToggleAiPause() : undefined}
          />

          <TileRack
            state={gameState}
            viewerPlayerId={viewerPlayerId}
            isHumanPlacePhase={isHumanPlacePhase}
            hoveredTile={hoveredTile}
            onHoverTile={setHoveredTile}
            onPlaceTile={(tileId) => {
              if (!me || !isHumanPlacePhase) return;
              void dispatchAction({ type: 'PLACE_TILE', playerId: me.id, tileId });
              setHoveredTile(null);
            }}
            onSwapDeadTiles={() => {
              if (!me) return;
              void dispatchAction({ type: 'SWAP_DEAD_TILES', playerId: me.id });
            }}
            onSkipPlacement={() => {
              if (!me) return;
              void dispatchAction({ type: 'SKIP_PLACEMENT', playerId: me.id });
            }}
          />
        </div>

        {/* Right column: Hotel Chains Ledger + Player Standings + Recent Activity Log */}
        <aside className="flex flex-col gap-3 min-w-0">
          <ChainPanel
            state={gameState}
            viewerPlayerId={viewerPlayerId}
            highlightedChain={highlightedChain}
            onHighlightChain={setHighlightedChain}
          />

          <PlayerStandings
            state={gameState}
            viewerPlayerId={viewerPlayerId}
            isOnline={true}
            isHost={isHost}
            modelLoaded={modelLoaded}
            modelStatusChecked={modelStatusChecked}
            modelGames={modelGames}
            onReleaseSeat={(pid) => void handleReleaseSeat(pid)}
            onChangeAiDifficulty={(pid, diff) => void handleChangeAiDifficulty(diff, pid)}
          />

          <section
            aria-label={t.hud.activityAria}
            className="rounded-xl bg-[#1b2227] border border-white/10 p-3.5"
          >
            <h2 className="text-xs font-semibold tracking-wide text-[#d4dce1] mb-2">
              {t.hud.activityTitle}
            </h2>
            <ul className="space-y-1.5 max-h-[180px] overflow-y-auto pr-1 text-[11px] leading-snug">
              {gameState.log.slice(0, 12).map((entry) => (
                <li
                  key={entry.id}
                  className="flex items-start gap-2 text-[#b4bec5]"
                >
                  <span className="font-mono text-[10px] text-[#78858e] tabular-nums shrink-0 mt-0.5 w-6">
                    T{entry.turn}
                  </span>
                  <span
                    className={
                      entry.kind === 'payout' || entry.kind === 'end'
                        ? 'text-[#e3c170]'
                        : entry.kind === 'merge'
                          ? 'text-[#f1b6a9]'
                          : entry.kind === 'found' || entry.kind === 'system'
                            ? 'text-[#e8e5dc]'
                            : ''
                    }
                  >
                    {translateLogMessage(entry.message, locale)}
                  </span>
                </li>
              ))}
            </ul>
          </section>
        </aside>
      </main>

      {showRules && <RulesModal modelGames={modelGames} onClose={() => setShowRules(false)} />}

      {screen === 'paused' && (
        <PauseModal
          roomSlug={gameState.roomSlug}
          isOnline={true}
          isHost={isHost}
          onResume={() => setScreen(gameState.phase === 'GAME_OVER' ? 'gameover' : 'playing')}
          onRestart={() => void handleRestartMatch()}
          onReturnTitle={handleLeaveToTitle}
        />
      )}

      {screen === 'gameover' && showGameOverModal && (
        <GameOverModal
          state={gameState}
          viewerPlayerId={viewerPlayerId}
          isOnline={true}
          isHost={isHost}
          modelGames={modelGames}
          bestCash={bestCash}
          onPlayAgain={() => void handleRestartMatch()}
          onReturnTitle={handleLeaveToTitle}
          onClose={() => setShowGameOverModal(false)}
        />
      )}
    </div>
  );
}
