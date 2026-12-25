import { CHAIN_IDS, CHAINS } from '../game/constants';
import { getActiveDecisionPlayerId } from '../game/engine';
import { estimatePlayerNetWorth } from '../game/rules';
import { GameState, Difficulty } from '../game/types';
import { useLocale } from '../i18n/LocaleContext';
import {
  formatCurrency,
  getLocalizedDifficultyLabel,
  getLocalizedDifficultyTooltip,
} from '../i18n/translations';

const AI_DIFFICULTY_OPTIONS: readonly Difficulty[] = ['casual', 'balanced', 'sharp', 'neural'];

interface PlayerStandingsProps {
  state: GameState;
  viewerPlayerId: string | null;
  isOnline?: boolean;
  isHost?: boolean;
  modelLoaded?: boolean;
  modelStatusChecked?: boolean;
  modelGames?: number;
  onReleaseSeat?: (playerId: string) => void;
  onChangeAiDifficulty?: (playerId: string, difficulty: Difficulty) => void;
}

export function PlayerStandings({
  state,
  viewerPlayerId,
  isOnline = false,
  isHost = false,
  modelLoaded = true,
  modelStatusChecked = false,
  modelGames,
  onReleaseSeat,
  onChangeAiDifficulty,
}: PlayerStandingsProps) {
  const { locale, t } = useLocale();
  const activeId = getActiveDecisionPlayerId(state);

  return (
    <section
      aria-label={t.standings.aria}
      className="rounded-xl bg-[#1b2227] border border-white/10 p-3.5"
    >
      <div className="flex items-center justify-between mb-2.5">
        <h2 className="text-xs font-semibold tracking-wide text-[#d4dce1]">
          {t.standings.heading}
        </h2>
        <div className="flex items-center gap-3 text-[10px] font-mono text-[#8d9aa2] whitespace-nowrap">
          <span>{t.common.cash}</span>
          <span className="w-[68px] text-right">{t.common.estTotal}</span>
        </div>
      </div>

      <div className="space-y-1.5">
        {state.players.map((player) => {
          const isActive = player.id === activeId;
          const isYou = viewerPlayerId !== null && player.id === viewerPlayerId;
          const netWorth = estimatePlayerNetWorth(state, player);
          const ownedChains = CHAIN_IDS.filter((id) => player.shares[id] > 0);
          const isOffline = isOnline && player.isHuman && player.connected === false;
          const canHostRelease = Boolean(
            isOnline && isHost && player.isHuman && !isYou && onReleaseSeat
          );

          const seatTag = isYou
            ? t.common.you
            : player.isHuman
              ? isOffline
                ? t.common.away
                : t.common.friend
              : player.difficulty
                ? `${t.common.ai} · ${getLocalizedDifficultyLabel(player.difficulty, locale)}`
                : t.common.ai;
          const seatTooltip =
            !player.isHuman && player.difficulty
              ? getLocalizedDifficultyTooltip(player.difficulty, locale, modelGames)
              : undefined;

          return (
            <div
              key={player.id}
              className={`rounded-lg px-2.5 py-2 transition-colors border ${
                isActive
                  ? 'bg-[#2a271d] border-[#c9a14a]/60'
                  : 'bg-[#161c20]/60 border-white/[0.05]'
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <div className="min-w-0 flex items-center gap-1.5">
                  <span
                    className={`text-xs font-semibold truncate ${
                      isYou ? 'text-[#f6e3b4]' : 'text-[#eae8e0]'
                    }`}
                  >
                    {player.name}
                  </span>
                  {isOnline &&
                    (isHost &&
                    !player.isHuman &&
                    onChangeAiDifficulty &&
                    state.phase !== 'GAME_OVER' ? (
                      <select
                        aria-label={t.standings.aiStrengthAria(player.name)}
                        title={seatTooltip}
                        value={player.difficulty ?? 'balanced'}
                        onChange={(e) => {
                          onChangeAiDifficulty(player.id, e.target.value as Difficulty);
                          e.currentTarget.blur();
                        }}
                        className={`text-[10px] font-mono shrink-0 bg-[#12171b] border border-white/15 hover:border-white/30 rounded px-1.5 py-0.5 cursor-pointer focus:outline-none focus:border-[#c9a14a] transition-colors ${
                          player.difficulty === 'neural'
                            ? 'text-[#d9b86c]'
                            : 'text-[#aeb9c0]'
                        }`}
                      >
                        {AI_DIFFICULTY_OPTIONS.map((opt) => (
                          <option
                            key={opt}
                            value={opt}
                            className="bg-[#161c20] text-[#f3f1ea]"
                          >
                            {opt === 'neural' && modelStatusChecked && !modelLoaded
                              ? `${getLocalizedDifficultyLabel(opt, locale)} ${t.hud.sharpFallbackSuffix}`
                              : getLocalizedDifficultyLabel(opt, locale)}
                          </option>
                        ))}
                      </select>
                    ) : (
                      <span
                        title={seatTooltip}
                        className={`text-[10px] font-mono shrink-0 ${
                          isOffline
                            ? 'text-[#e08b81]'
                            : player.isHuman
                              ? 'text-[#a3d4b8]'
                              : player.difficulty === 'neural'
                                ? 'text-[#d9b86c] cursor-help'
                                : 'text-[#8997a0]'
                        }`}
                      >
                        {seatTag}
                      </span>
                    ))}
                  {isActive && (
                    <span className="text-[10px] font-mono text-[#d9b86c] shrink-0">
                      {t.standings.turnBadge}
                    </span>
                  )}
                </div>

                <div className="flex items-center gap-3 font-mono text-xs tabular-nums shrink-0">
                  <span className="text-[#dce2e6]">
                    {formatCurrency(player.cash, locale)}
                  </span>
                  <span className="w-[68px] text-right text-[#a7b3bb]">
                    {formatCurrency(netWorth, locale)}
                  </span>
                </div>
              </div>

              <div className="mt-1 flex items-center justify-between gap-2">
                {ownedChains.length > 0 ? (
                  <div className="flex items-center flex-wrap gap-x-2.5 gap-y-1 text-[10px] font-mono tabular-nums">
                    {ownedChains.map((chainId) => {
                      const chain = CHAINS[chainId];
                      return (
                        <span key={chainId} className="inline-flex items-center gap-1 text-[#c6cfd5]">
                          <span
                            className="w-2.5 h-2.5 rounded-[2px] inline-block shrink-0"
                            style={{ backgroundColor: chain.color }}
                            aria-hidden="true"
                          />
                          <span>
                            {chain.code}:{player.shares[chainId]}
                          </span>
                        </span>
                      );
                    })}
                  </div>
                ) : (
                  <div className="text-[10px] text-[#75828b]">{t.standings.noShares}</div>
                )}

                {canHostRelease && (
                  <button
                    type="button"
                    onClick={() => onReleaseSeat?.(player.id)}
                    className="text-[10px] font-medium text-[#b8c4cc] hover:text-[#f3dca0] underline underline-offset-2 shrink-0 cursor-pointer"
                  >
                    {t.standings.switchToAi}
                  </button>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}
