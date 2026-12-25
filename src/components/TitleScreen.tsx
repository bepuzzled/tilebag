import { useState } from 'react';
import { BookOpen, Check, Copy, Info, RefreshCw } from 'lucide-react';
import { CHAIN_IDS, CHAINS } from '../game/constants';
import { generateRoomSlug, sanitizeRoomSlug } from '../game/rng';
import { PublicRoomSummary } from '../game/rooms';
import { buildRoomInviteUrl } from '../game/transport';
import { Difficulty } from '../game/types';
import { LanguageToggle, useLocale } from '../i18n/LocaleContext';
import { getLocalizedDifficultyTooltip } from '../i18n/translations';
import { ChainEmblem } from './ChainEmblem';

const TITLE_BACKDROP_URL = '/src/assets/images/acquire_table_bg_1797941695298.jpg';

interface TitleScreenProps {
  humanName: string;
  aiCount: number;
  difficulty: Difficulty;
  allAi: boolean;
  mixedArena: boolean;
  modelLoaded: boolean;
  modelStatusChecked?: boolean;
  modelGames?: number;
  roomSlug: string;
  existingRoom: PublicRoomSummary | null;
  checkingRoom: boolean;
  isBusy: boolean;
  errorMessage: string | null;
  hasSavedHistory: boolean;
  bestCash: number;
  winsCount: number;
  onHumanNameChange: (name: string) => void;
  onAiCountChange: (count: number) => void;
  onDifficultyChange: (difficulty: Difficulty) => void;
  onAllAiChange: (allAi: boolean) => void;
  onMixedArenaChange: (mixed: boolean) => void;
  onRoomSlugChange: (slug: string) => void;
  onCreateRoom: () => void;
  onJoinRoom: () => void;
  onOpenRules: () => void;
}

export function TitleScreen({
  humanName,
  aiCount,
  difficulty,
  allAi,
  mixedArena,
  modelLoaded,
  modelStatusChecked = true,
  modelGames,
  roomSlug,
  existingRoom,
  checkingRoom,
  isBusy,
  errorMessage,
  hasSavedHistory,
  bestCash,
  winsCount,
  onHumanNameChange,
  onAiCountChange,
  onDifficultyChange,
  onAllAiChange,
  onMixedArenaChange,
  onRoomSlugChange,
  onCreateRoom,
  onJoinRoom,
  onOpenRules,
}: TitleScreenProps) {
  const { locale, t } = useLocale();
  const [copied, setCopied] = useState(false);
  const [backdropFailed, setBackdropFailed] = useState(false);

  const handleCopyInvite = async () => {
    const clean = sanitizeRoomSlug(roomSlug) || generateRoomSlug();
    const url = buildRoomInviteUrl(clean);
    try {
      await navigator.clipboard.writeText(url);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  const canJoinExisting = Boolean(existingRoom && existingRoom.exists);
  const aiOpen = existingRoom?.aiSeatsAvailable ?? 0;
  const tycoonTooltip = getLocalizedDifficultyTooltip('neural', locale, modelGames);
  const activeDifficultyTooltip = getLocalizedDifficultyTooltip(difficulty, locale, modelGames);

  return (
    <main className="relative min-h-screen w-full overflow-hidden bg-[#161c20] text-[#f3f1ea] flex flex-col justify-between">
      {/* Generated tabletop studio backdrop */}
      {!backdropFailed && (
        <img
          src={TITLE_BACKDROP_URL}
          alt=""
          aria-hidden="true"
          referrerPolicy="no-referrer"
          onError={() => setBackdropFailed(true)}
          className="absolute inset-0 h-full w-full object-cover object-center opacity-70 pointer-events-none select-none"
        />
      )}
      <div
        className="absolute inset-0 pointer-events-none"
        style={{
          background:
            'radial-gradient(circle at 28% 45%, rgba(22, 28, 32, 0.35) 0%, rgba(16, 21, 25, 0.78) 65%, rgba(14, 18, 22, 0.92) 100%)',
        }}
      />

      {/* Top minimal utility strip */}
      <div className="relative z-10 flex items-center justify-between gap-4 px-6 sm:px-10 pt-6">
        <div className="flex items-center gap-3 text-xs font-mono tracking-wider text-[#c9a14a] min-w-0">
          <span className="whitespace-nowrap">{t.title.gridLabel}</span>
          <span aria-hidden="true" className="text-[#9da8b0]/50">·</span>
          <span className="text-[#c8d0d5] truncate">{t.title.classicLabel}</span>
        </div>
        <div className="flex items-center gap-2 shrink-0">
          <LanguageToggle />
          <button
            type="button"
            onClick={onOpenRules}
            className="inline-flex items-center gap-2 text-xs font-medium text-[#d5dce0] hover:text-white border border-white/15 hover:border-[#c9a14a]/60 rounded-md px-3 py-1.5 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <BookOpen className="w-3.5 h-3.5" aria-hidden="true" />
            {t.title.rulesButton}
          </button>
        </div>
      </div>

      {/* Main asymmetric hero composition */}
      <div className="relative z-10 w-full max-w-6xl mx-auto px-6 sm:px-10 py-8 grid grid-cols-1 lg:grid-cols-12 gap-10 lg:gap-12 items-center">
        {/* Left: Emblem, display wordmark, concise tagline, and hotel chain strip */}
        <section className="lg:col-span-7 flex flex-col items-start">
          <div className="mb-5 flex items-center gap-4">
            <svg
              width="52"
              height="52"
              viewBox="0 0 56 56"
              aria-hidden="true"
              className="shrink-0"
            >
              <rect
                x="2"
                y="2"
                width="52"
                height="52"
                rx="8"
                fill="#1d252b"
                stroke="#c9a14a"
                strokeWidth="1.5"
              />
              <rect x="10" y="28" width="9" height="18" rx="1" fill="#bd3d37" />
              <rect x="23" y="14" width="10" height="32" rx="1" fill="#c9a14a" />
              <rect x="37" y="22" width="9" height="24" rx="1" fill="#255da3" />
              <line x1="8" y1="46" x2="48" y2="46" stroke="#f3f1ea" strokeWidth="1.2" strokeOpacity="0.6" />
            </svg>
            <div className="text-xs font-mono tracking-[0.14em] text-[#9da8b0]">
              {t.title.architecturalSubtitle}
            </div>
          </div>

          <h1
            className="font-semibold tracking-[-0.03em] text-[#f7f5f0] leading-[0.98]"
            style={{
              fontFamily: 'var(--font-display)',
              fontSize: 'clamp(3.25rem, 7vw, 5.5rem)',
              textWrap: 'balance',
            }}
          >
            Acquire
          </h1>

          <p className="mt-4 max-w-lg text-base sm:text-lg text-[#c3ccd2] leading-relaxed">
            {t.title.tagline}
          </p>

          {/* Compact tactile preview of the 7 hotel chains */}
          <div className="mt-8 grid grid-cols-2 sm:grid-cols-4 gap-x-5 gap-y-3 max-w-xl">
            {CHAIN_IDS.map((chainId) => {
              const chain = CHAINS[chainId];
              return (
                <div key={chainId} className="flex items-center gap-2.5 text-sm">
                  <span
                    className="w-6 h-6 rounded flex items-center justify-center shrink-0"
                    style={{ backgroundColor: chain.color, color: chain.textColor }}
                  >
                    <ChainEmblem chainId={chainId} size={14} />
                  </span>
                  <div className="min-w-0">
                    <div className="text-[#eceae2] font-medium leading-tight truncate">
                      {chain.name}
                    </div>
                    <div className="text-[11px] font-mono text-[#92a0a9] tabular-nums">
                      {t.title.basePrice(chain.tier * 100 + 100)}
                    </div>
                  </div>
                </div>
              );
            })}
          </div>

          {hasSavedHistory && (
            <div className="mt-8 flex items-center gap-4 text-xs font-mono text-[#a9b4bc] tabular-nums border-t border-white/10 pt-4">
              <span>{t.title.wins}: <strong className="text-[#f3f1ea]">{winsCount}</strong></span>
              <span aria-hidden="true">·</span>
              <span>{t.title.bestFinish}: <strong className="text-[#d9b86c]">${bestCash.toLocaleString(locale === 'fr' ? 'fr-FR' : 'en-US')}</strong></span>
            </div>
          )}
        </section>

        {/* Right: Unified single-option room setup panel */}
        <section
          aria-label={t.title.setupAria}
          className="lg:col-span-5 w-full rounded-xl bg-[#1e262c]/95 border border-white/12 p-6 sm:p-7 shadow-2xl"
        >
          <h2 className="text-lg font-semibold text-[#f3f1ea] mb-5">
            {canJoinExisting ? t.title.joinRoomTitle : t.title.newRoomTitle}
          </h2>

          <div className="space-y-4">
            <div>
              <label
                htmlFor="player-name-input"
                className={`block text-xs font-medium mb-1.5 transition-opacity ${
                  !canJoinExisting && allAi ? 'text-[#b8c2c8]/50' : 'text-[#b8c2c8]'
                }`}
              >
                {t.title.yourNameLabel}
              </label>
              <input
                id="player-name-input"
                type="text"
                maxLength={24}
                disabled={!canJoinExisting && allAi}
                value={humanName}
                onChange={(e) => onHumanNameChange(e.target.value)}
                placeholder={t.title.yourNamePlaceholder}
                className="w-full rounded-lg bg-[#141a1e] border border-white/15 px-3.5 py-2.5 text-sm text-[#f3f1ea] placeholder-[#6f7b83] disabled:opacity-50 disabled:cursor-not-allowed focus:border-[#c9a14a] focus:outline-none transition-opacity"
              />
            </div>

            {!canJoinExisting && (
              <>
                <div className="grid grid-cols-2 gap-3">
                  <div>
                    <span className="block text-xs font-medium text-[#b8c2c8] mb-1.5">
                      {t.title.totalPlayers}
                    </span>
                    <div className="grid grid-cols-4 gap-1 p-1 rounded-lg bg-[#141a1e] border border-white/10">
                      {[2, 3, 4, 5].map((count) => (
                        <button
                          key={count}
                          type="button"
                          onClick={() => onAiCountChange(count)}
                          aria-pressed={aiCount === count}
                          className={`py-1.5 text-xs font-mono font-medium rounded-md transition-colors cursor-pointer ${
                            aiCount === count
                              ? 'bg-[#c9a14a] text-[#141a1e]'
                              : 'text-[#aeb8bf] hover:text-white hover:bg-white/5'
                          }`}
                        >
                          {count + 1}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div>
                    <div className="flex items-center justify-between gap-1 mb-1.5">
                      <label
                        htmlFor="ai-difficulty-select"
                        className="block text-xs font-medium text-[#b8c2c8]"
                      >
                        {t.title.aiStrength}
                      </label>
                      {difficulty === 'neural' && (
                        <span className="relative group inline-flex items-center">
                          <button
                            type="button"
                            aria-label={tycoonTooltip}
                            title={tycoonTooltip}
                            className="inline-flex items-center justify-center text-[#c9a14a] hover:text-[#f3dca0] focus:outline-none focus-visible:ring-1 focus-visible:ring-[#c9a14a] rounded-full cursor-help"
                          >
                            <Info className="w-3.5 h-3.5" aria-hidden="true" />
                          </button>
                          <span
                            role="tooltip"
                            className="pointer-events-none absolute right-0 bottom-full mb-1.5 z-20 w-52 rounded-md border border-[#c9a14a]/40 bg-[#141a1e] px-2.5 py-1.5 text-[11px] leading-snug text-[#e7e2d5] shadow-lg opacity-0 translate-y-0.5 transition-all duration-150 group-hover:opacity-100 group-hover:translate-y-0 group-focus-within:opacity-100 group-focus-within:translate-y-0"
                          >
                            {tycoonTooltip}
                          </span>
                        </span>
                      )}
                    </div>
                    <select
                      id="ai-difficulty-select"
                      value={difficulty}
                      title={activeDifficultyTooltip}
                      disabled={allAi && mixedArena}
                      onChange={(e) => onDifficultyChange(e.target.value as Difficulty)}
                      className="w-full rounded-lg bg-[#141a1e] border border-white/15 px-3 py-2 text-sm text-[#f3f1ea] disabled:opacity-50 focus:border-[#c9a14a] focus:outline-none cursor-pointer"
                    >
                      <option value="casual">{t.difficultyLabels.casual}</option>
                      <option value="balanced">{t.difficultyLabels.balanced}</option>
                      <option value="sharp">{t.difficultyLabels.sharp}</option>
                      <option value="neural" title={tycoonTooltip}>
                        {modelLoaded || !modelStatusChecked
                          ? t.difficultyLabels.neural
                          : t.title.tycoonNoWeightsOption}
                      </option>
                    </select>
                  </div>
                </div>

                {difficulty === 'neural' && modelStatusChecked && !modelLoaded && !(allAi && mixedArena) && (
                  <p className="text-[11px] leading-snug text-[#d9b86c]">
                    {t.title.noWeightsWarningBefore}
                    <span className="font-mono">public/models/acquire-rl.json</span>
                    {t.title.noWeightsWarningAfter}
                  </p>
                )}

                <div className="space-y-1.5 pt-0.5">
                  <label className="inline-flex items-center gap-2 text-xs text-[#c7d0d6] cursor-pointer select-none">
                    <input
                      type="checkbox"
                      checked={allAi}
                      onChange={(e) => onAllAiChange(e.target.checked)}
                      className="rounded border-white/25 bg-[#141a1e] accent-[#c9a14a]"
                    />
                    <span>{t.title.allAiLabel}</span>
                  </label>
                  {allAi && (
                    <label className="flex items-center gap-2 pl-5 text-[11px] text-[#a9b4bc] cursor-pointer select-none">
                      <input
                        type="checkbox"
                        checked={mixedArena}
                        onChange={(e) => onMixedArenaChange(e.target.checked)}
                        className="rounded border-white/25 bg-[#141a1e] accent-[#c9a14a]"
                      />
                      <span>{t.title.mixedArenaLabel}</span>
                    </label>
                  )}
                </div>
              </>
            )}

            {/* Room slug input */}
            <div>
              <div className="flex items-center justify-between mb-1.5">
                <label
                  htmlFor="room-slug-input"
                  className="text-xs font-medium text-[#b8c2c8]"
                >
                  {t.title.roomSlugLabel}
                </label>
                <span className="text-[11px] text-[#8d9aa2]">
                  {checkingRoom
                    ? t.title.checking
                    : canJoinExisting
                      ? t.title.playersJoined(existingRoom!.humanCount, existingRoom!.totalSeats)
                      : t.title.seatsCount(aiCount + 1)}
                </span>
              </div>
              <div className="flex items-center gap-2">
                <input
                  id="room-slug-input"
                  type="text"
                  maxLength={32}
                  value={roomSlug}
                  onChange={(e) => onRoomSlugChange(e.target.value)}
                  className="flex-1 min-w-0 rounded-lg bg-[#141a1e] border border-white/15 px-3 py-2 text-xs font-mono text-[#e4e8eb] focus:border-[#c9a14a] focus:outline-none"
                />
                <button
                  type="button"
                  onClick={() => onRoomSlugChange(generateRoomSlug())}
                  aria-label={t.title.generateSlugAria}
                  title={t.title.generateSlugAria}
                  className="p-2 rounded-lg bg-[#141a1e] border border-white/15 text-[#b8c2c8] hover:text-white hover:border-white/30 transition-colors shrink-0 cursor-pointer"
                >
                  <RefreshCw className="w-3.5 h-3.5" />
                </button>
                <button
                  type="button"
                  onClick={handleCopyInvite}
                  aria-label={t.title.copyInviteAria}
                  title={t.title.copyInviteAria}
                  className="p-2 rounded-lg bg-[#141a1e] border border-white/15 text-[#b8c2c8] hover:text-white hover:border-white/30 transition-colors shrink-0 cursor-pointer"
                >
                  {copied ? (
                    <Check className="w-3.5 h-3.5 text-[#5cc48f]" />
                  ) : (
                    <Copy className="w-3.5 h-3.5" />
                  )}
                </button>
              </div>

              {canJoinExisting && existingRoom ? (
                <div className="mt-2.5 rounded-lg bg-[#161c20] border border-[#c9a14a]/40 p-2.5 text-xs text-[#d6dde2]">
                  <div className="font-medium text-[#f3e1b4]">
                    {t.title.gameInProgress(existingRoom.turnNumber)}
                  </div>
                  <p className="mt-1 text-[11px] text-[#a9b4bc]">
                    {aiOpen > 0
                      ? t.title.joinReplacesAi(aiOpen)
                      : t.title.joinSpectatorOnly}
                  </p>
                </div>
              ) : (
                <p className="mt-1.5 text-[11px] leading-relaxed text-[#8f9ca4]">
                  {t.title.openSeatsHelp}
                </p>
              )}
            </div>

            {errorMessage && (
              <p role="alert" className="text-xs text-[#f08b82] bg-[#3a2221] border border-[#7c413e] rounded-lg px-3 py-2">
                {errorMessage}
              </p>
            )}

            <button
              type="button"
              data-start="true"
              disabled={isBusy}
              onClick={canJoinExisting ? onJoinRoom : onCreateRoom}
              className="mt-1 w-full py-3 px-6 rounded-lg bg-[#c9a14a] hover:bg-[#d7b25f] active:bg-[#ba923e] disabled:opacity-60 text-[#141a1e] font-semibold text-sm tracking-tight transition-colors cursor-pointer"
            >
              {isBusy
                ? canJoinExisting
                  ? t.title.joining
                  : t.title.starting
                : canJoinExisting
                  ? aiOpen > 0
                    ? t.title.joinGame
                    : t.title.watchLiveMatch
                  : allAi
                    ? t.title.watchAiMatch
                    : t.title.startGame}
            </button>
          </div>
        </section>
      </div>

      {/* Bottom borderless inline control hint */}
      <footer className="relative z-10 px-6 sm:px-10 pb-6 text-center sm:text-left">
        <p className="text-xs text-[#9aa6ae] tracking-wide">
          {t.title.footerShortcuts.place}
          <span className="mx-2 opacity-50" aria-hidden="true">·</span>
          {t.title.footerShortcuts.confirm}
          <span className="mx-2 opacity-50" aria-hidden="true">·</span>
          {t.title.footerShortcuts.pause}
          <span className="mx-2 opacity-50" aria-hidden="true">·</span>
          {t.title.footerShortcuts.sound}
        </p>
      </footer>
    </main>
  );
}
