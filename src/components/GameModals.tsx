import { useState } from 'react';
import { Check, Copy, X } from 'lucide-react';
import { CHAINS, PRICE_TIERS } from '../game/constants';
import { buildRoomInviteUrl } from '../game/transport';
import { Difficulty, GameState } from '../game/types';
import { useLocale } from '../i18n/LocaleContext';
import {
  formatCurrency,
  getLocalizedDifficultyDescription,
  getLocalizedDifficultyLabel,
  getLocalizedDifficultyTooltip,
} from '../i18n/translations';
import { ChainEmblem } from './ChainEmblem';

const AI_LEVELS: readonly Difficulty[] = ['casual', 'balanced', 'sharp', 'neural'];

interface RulesModalProps {
  modelGames?: number;
  onClose: () => void;
}

export function RulesModal({ modelGames, onClose }: RulesModalProps) {
  const { locale, t } = useLocale();

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="rules-modal-title"
      className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/70"
      onClick={onClose}
    >
      <div
        className="w-full max-w-2xl max-h-[88vh] overflow-y-auto rounded-xl bg-[#1b2227] border border-white/15 p-6 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between mb-4">
          <h2
            id="rules-modal-title"
            className="text-xl font-semibold text-[#f3f1ea]"
            style={{ fontFamily: 'var(--font-display)' }}
          >
            {t.rules.title}
          </h2>
          <button
            type="button"
            onClick={onClose}
            aria-label={t.rules.closeAria}
            className="p-1.5 rounded-lg text-[#9da8b0] hover:text-white hover:bg-white/10 transition-colors cursor-pointer"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        <div className="space-y-3 text-sm text-[#c6cfd5] leading-relaxed">
          <p>
            {t.rules.introBefore1}
            <strong className="text-white">{t.rules.intro1Tile}</strong>
            {t.rules.introMid}
            <strong className="text-white">{t.rules.intro3Shares}</strong>
            {t.rules.introEnd}
          </p>
          <ul className="space-y-1.5 text-xs text-[#b7c2c9] list-disc pl-5">
            <li><strong className="text-[#efede6]">{t.rules.foundingLabel}</strong> {t.rules.foundingText}</li>
            <li><strong className="text-[#efede6]">{t.rules.mergersLabel}</strong> {t.rules.mergersText}</li>
            <li><strong className="text-[#efede6]">{t.rules.safeLabel}</strong> {t.rules.safeText}</li>
            <li><strong className="text-[#efede6]">{t.rules.endingLabel}</strong> {t.rules.endingText}</li>
          </ul>
        </div>

        <div className="mt-5 overflow-x-auto">
          <table className="w-full text-xs font-mono tabular-nums border-collapse">
            <thead>
              <tr className="border-b border-white/15 text-[#9aa6ae]">
                <th className="text-left py-2 pr-3 font-medium">{t.rules.colChainSize}</th>
                <th className="text-right py-2 px-2 font-medium">{t.rules.colTier1}</th>
                <th className="text-right py-2 px-2 font-medium">{t.rules.colTier2}</th>
                <th className="text-right py-2 px-2 font-medium">{t.rules.colTier3}</th>
                <th className="text-right py-2 pl-2 font-medium">{t.rules.colBonuses}</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/[0.06]">
              {PRICE_TIERS.map((row) => (
                <tr key={row.label} className="text-[#e6e4dc]">
                  <td className="py-1.5 pr-3 text-[#c9a14a]">{row.label}</td>
                  <td className="py-1.5 px-2 text-right">${row.prices[1]}</td>
                  <td className="py-1.5 px-2 text-right">${row.prices[2]}</td>
                  <td className="py-1.5 px-2 text-right">${row.prices[3]}</td>
                  <td className="py-1.5 pl-2 text-right text-[#9da8b0]">
                    {t.rules.bonusRule}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="mt-5 grid grid-cols-2 sm:grid-cols-4 gap-2 pt-4 border-t border-white/10">
          {(['tower', 'luxor', 'american', 'worldwide', 'festival', 'imperial', 'continental'] as const).map(
            (id) => (
              <div key={id} className="flex items-center gap-2 text-xs">
                <span
                  className="w-5 h-5 rounded flex items-center justify-center shrink-0"
                  style={{ backgroundColor: CHAINS[id].color, color: CHAINS[id].textColor }}
                >
                  <ChainEmblem chainId={id} size={12} />
                </span>
                <span className="text-[#e6e4dc]">{CHAINS[id].name}</span>
                <span className="text-[#8e9aa2] font-mono text-[10px]">T{CHAINS[id].tier}</span>
              </div>
            )
          )}
        </div>

        {/* Plain-text explanation of how the 4 AI levels are programmed */}
        <section className="mt-5 pt-4 border-t border-white/10">
          <h3 className="text-sm font-semibold text-[#f3f1ea] mb-1">
            {t.rules.aiSectionTitle}
          </h3>
          <p className="text-xs text-[#9faab2] leading-relaxed mb-3">
            {t.rules.aiSectionIntro}
          </p>
          <div className="space-y-2.5">
            {AI_LEVELS.map((level) => (
              <div
                key={level}
                className="rounded-lg bg-[#161c20]/80 border border-white/[0.07] px-3.5 py-2.5"
              >
                <div className="flex items-center justify-between gap-2 mb-1">
                  <span
                    className={`text-xs font-semibold ${
                      level === 'neural' ? 'text-[#d9b86c]' : 'text-[#efede6]'
                    }`}
                  >
                    {getLocalizedDifficultyLabel(level, locale)}
                  </span>
                  <span className="text-[10px] font-mono text-[#8d9aa2]">
                    {t.rules.aiKinds[level]}
                  </span>
                </div>
                <p className="text-xs text-[#b7c2c9] leading-relaxed">
                  {getLocalizedDifficultyDescription(level, locale, modelGames)}
                </p>
              </div>
            ))}
          </div>
        </section>
      </div>
    </div>
  );
}

interface PauseModalProps {
  roomSlug: string;
  isOnline?: boolean;
  isHost?: boolean;
  onResume: () => void;
  onRestart: () => void;
  onReturnTitle: () => void;
}

export function PauseModal({
  roomSlug,
  isOnline = false,
  isHost = true,
  onResume,
  onRestart,
  onReturnTitle,
}: PauseModalProps) {
  const { t } = useLocale();
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(buildRoomInviteUrl(roomSlug));
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="pause-modal-title"
      className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/70"
    >
      <div className="w-full max-w-sm rounded-xl bg-[#1b2227] border border-white/15 p-6 shadow-2xl">
        <h2
          id="pause-modal-title"
          className="text-xl font-semibold text-[#f3f1ea] mb-1"
          style={{ fontFamily: 'var(--font-display)' }}
        >
          {isOnline ? t.pause.roomMenu : t.pause.matchPaused}
        </h2>
        <div className="flex items-center gap-2 text-xs font-mono text-[#9ca8b0] mb-5">
          <span>
            {isOnline ? t.pause.inviteLabel : t.pause.seedLabel}: {roomSlug}
          </span>
          <button
            type="button"
            onClick={handleCopy}
            aria-label={t.pause.copyInviteAria}
            className="text-[#c9a14a] hover:text-[#e3c170] cursor-pointer"
          >
            {copied ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
          </button>
        </div>

        <div className="space-y-2.5">
          <button
            type="button"
            onClick={onResume}
            className="w-full py-2.5 rounded-lg bg-[#c9a14a] hover:bg-[#d7b25f] text-[#141a1e] text-sm font-semibold transition-colors cursor-pointer"
          >
            {t.pause.resume}
          </button>
          {(!isOnline || isHost) && (
            <button
              type="button"
              onClick={onRestart}
              className="w-full py-2.5 rounded-lg bg-white/10 hover:bg-white/15 text-[#f3f1ea] text-sm font-medium transition-colors cursor-pointer"
            >
              {isOnline ? t.pause.startRematch : t.pause.restartMatch}
            </button>
          )}
          <button
            type="button"
            onClick={onReturnTitle}
            className="w-full py-2.5 rounded-lg border border-white/15 hover:border-white/30 text-[#c6cfd5] text-sm font-medium transition-colors cursor-pointer"
          >
            {isOnline ? t.pause.leaveRoom : t.pause.backToTitle}
          </button>
        </div>
      </div>
    </div>
  );
}

interface GameOverModalProps {
  state: GameState;
  viewerPlayerId: string | null;
  isOnline?: boolean;
  isHost?: boolean;
  modelGames?: number;
  bestCash: number;
  onPlayAgain: () => void;
  onReturnTitle: () => void;
  onClose?: () => void;
}

export function GameOverModal({
  state,
  viewerPlayerId,
  isOnline = false,
  isHost = true,
  modelGames,
  bestCash,
  onPlayAgain,
  onReturnTitle,
  onClose,
}: GameOverModalProps) {
  const { locale, t } = useLocale();
  const summary = state.endGameSummary;
  if (!summary) return null;

  const humanStanding = viewerPlayerId
    ? summary.standings.find((s) => s.playerId === viewerPlayerId)
    : undefined;
  const humanWon = humanStanding ? summary.winners.includes(humanStanding.playerId) : false;
  const reasonLabel =
    summary.reason === 'chain-41'
      ? t.gameOver.reasonChain41
      : summary.reason === 'all-safe'
        ? t.gameOver.reasonAllSafe
        : t.gameOver.reasonExhausted;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="gameover-modal-title"
      className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/75"
      onClick={onClose}
    >
      <div
        className="w-full max-w-xl rounded-xl bg-[#1b2227] border border-[#c9a14a]/50 p-6 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-start justify-between gap-3">
          <div>
            <div className="text-xs font-mono text-[#d9b86c] mb-1">
              {reasonLabel} · {t.gameOver.turnLabel(state.turnNumber)}
            </div>
            <h2
              id="gameover-modal-title"
              className="text-2xl sm:text-3xl font-semibold text-[#f7f5f0]"
              style={{ fontFamily: 'var(--font-display)' }}
            >
              {humanWon ? t.gameOver.victory : t.gameOver.playerWins(summary.standings[0].playerName)}
            </h2>
          </div>
          {onClose && (
            <button
              type="button"
              onClick={onClose}
              aria-label={t.gameOver.closeAria}
              title={t.gameOver.viewBoard}
              className="p-1.5 rounded-lg text-[#9da8b0] hover:text-white hover:bg-white/10 transition-colors cursor-pointer shrink-0"
            >
              <X className="w-5 h-5" />
            </button>
          )}
        </div>

        {/* 3 headline tabular stats */}
        {humanStanding && (
          <div className="mt-4 grid grid-cols-3 gap-3 py-3 border-y border-white/10">
            <div>
              <div className="text-[11px] text-[#98a4ac]">{t.gameOver.yourPlace}</div>
              <div className="text-lg font-mono font-semibold text-[#f3f1ea] tabular-nums">
                #{humanStanding.rank}
              </div>
            </div>
            <div>
              <div className="text-[11px] text-[#98a4ac]">{t.gameOver.finalCash}</div>
              <div className="text-lg font-mono font-semibold text-[#d9b86c] tabular-nums">
                {formatCurrency(humanStanding.finalCash, locale)}
              </div>
            </div>
            <div>
              <div className="text-[11px] text-[#98a4ac]">{t.gameOver.personalBest}</div>
              <div className="text-lg font-mono font-semibold text-[#f3f1ea] tabular-nums">
                {formatCurrency(Math.max(bestCash, humanStanding.finalCash), locale)}
              </div>
            </div>
          </div>
        )}

        {/* Full standings liquidation breakdown */}
        <div className="mt-4 overflow-x-auto">
          <table className="w-full text-xs font-mono tabular-nums border-collapse">
            <thead>
              <tr className="border-b border-white/10 text-[#8f9ca4]">
                <th className="text-left py-2 pr-2 font-medium">#</th>
                <th className="text-left py-2 px-2 font-medium font-sans">{t.gameOver.colPlayer}</th>
                <th className="text-right py-2 px-2 font-medium">{t.gameOver.colCash}</th>
                <th className="text-right py-2 px-2 font-medium">{t.gameOver.colBonuses}</th>
                <th className="text-right py-2 px-2 font-medium">{t.gameOver.colShares}</th>
                <th className="text-right py-2 pl-2 font-medium">{t.gameOver.colTotal}</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/[0.06]">
              {summary.standings.map((s) => {
                const seatDiff =
                  s.difficulty ?? state.players.find((p) => p.id === s.playerId)?.difficulty;
                const roleLabel = s.isHuman
                  ? t.common.human
                  : seatDiff
                    ? `${t.common.ai} · ${getLocalizedDifficultyLabel(seatDiff, locale)}`
                    : t.common.ai;
                const roleTooltip =
                  !s.isHuman && seatDiff
                    ? getLocalizedDifficultyTooltip(seatDiff, locale, modelGames)
                    : undefined;
                return (
                  <tr
                    key={s.playerId}
                    className={
                      viewerPlayerId !== null && s.playerId === viewerPlayerId
                        ? 'text-[#f6e3b4] font-semibold'
                        : 'text-[#dce2e6]'
                    }
                  >
                    <td className="py-2 pr-2">{s.rank}</td>
                    <td className="py-2 px-2 font-sans whitespace-nowrap">
                      <span>{s.playerName}</span>
                      <span
                        title={roleTooltip}
                        className={`ml-2 text-[10px] font-mono font-normal ${
                          s.isHuman
                            ? 'text-[#a3d4b8]'
                            : seatDiff === 'neural'
                              ? 'text-[#d9b86c] cursor-help'
                              : 'text-[#8997a0]'
                        }`}
                      >
                        {roleLabel}
                      </span>
                    </td>
                    <td className="py-2 px-2 text-right">{formatCurrency(s.startingCash, locale)}</td>
                    <td className="py-2 px-2 text-right text-[#8bd0a4]">
                      +{formatCurrency(s.bonusesEarned, locale)}
                    </td>
                    <td className="py-2 px-2 text-right">
                      +{formatCurrency(s.stockLiquidation, locale)}
                    </td>
                    <td className="py-2 pl-2 text-right text-white">
                      {formatCurrency(s.finalCash, locale)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        <div className="mt-6 flex flex-wrap items-center justify-end gap-2.5">
          {onClose && (
            <button
              type="button"
              onClick={onClose}
              className="px-4 py-2.5 rounded-lg border border-white/15 hover:border-white/30 text-[#c6cfd5] text-sm font-medium transition-colors cursor-pointer mr-auto"
            >
              {t.gameOver.viewBoard}
            </button>
          )}
          <button
            type="button"
            onClick={onReturnTitle}
            className="px-4 py-2.5 rounded-lg border border-white/15 hover:border-white/30 text-[#c6cfd5] text-sm font-medium transition-colors cursor-pointer"
          >
            {t.gameOver.titleScreen}
          </button>
          {(!isOnline || isHost) ? (
            <button
              type="button"
              data-start="true"
              onClick={onPlayAgain}
              className="px-5 py-2.5 rounded-lg bg-[#c9a14a] hover:bg-[#d7b25f] text-[#141a1e] text-sm font-semibold transition-colors cursor-pointer"
            >
              {isOnline ? t.gameOver.playRematch : t.gameOver.playAgain}
            </button>
          ) : (
            <span className="text-xs text-[#9da8b0]">{t.gameOver.waitingHost}</span>
          )}
        </div>
      </div>
    </div>
  );
}
