import { useEffect, useState } from 'react';
import { Minus, Plus } from 'lucide-react';
import { CHAIN_IDS, CHAINS, MAX_SHARES_PER_TURN } from '../game/constants';
import { getActiveDecisionPlayerId } from '../game/engine';
import {
  classifyTile,
  getActiveChains,
  getAvailableChains,
  getChainSizes,
  getSharePrice,
} from '../game/rules';
import { ChainId, GameState, MergerDecision, TileId } from '../game/types';
import { useLocale } from '../i18n/LocaleContext';
import { translateLogMessage, translateTileReason } from '../i18n/logTranslator';
import { formatCurrency, getLocalizedDifficultyLabel } from '../i18n/translations';
import { ChainEmblem } from './ChainEmblem';

interface ActionConsoleProps {
  state: GameState;
  viewerPlayerId: string | null;
  hoveredTile: TileId | null;
  aiPaused?: boolean;
  isHost?: boolean;
  onFoundChain: (chainId: ChainId) => void;
  onChooseSurvivor: (chainId: ChainId) => void;
  onChooseNextDefunct: (chainId: ChainId) => void;
  onResolveMerger: (decision: MergerDecision) => void;
  onFinishBuy: (purchases: Partial<Record<ChainId, number>>, declareEnd?: boolean) => void;
  onDeclareEndGame: () => void;
  onOpenResults?: () => void;
  onPlayAgain?: () => void;
  onToggleAiPause?: () => void;
}

export function ActionConsole({
  state,
  viewerPlayerId,
  hoveredTile,
  aiPaused = false,
  isHost = false,
  onFoundChain,
  onChooseSurvivor,
  onChooseNextDefunct,
  onResolveMerger,
  onFinishBuy,
  onDeclareEndGame,
  onOpenResults,
  onPlayAgain,
  onToggleAiPause,
}: ActionConsoleProps) {
  const { locale, t } = useLocale();
  const activeId = getActiveDecisionPlayerId(state);
  const activePlayer = state.players.find((p) => p.id === activeId);
  const isHumanTurn = Boolean(viewerPlayerId !== null && activeId === viewerPlayerId);
  const sizes = getChainSizes(state.board);

  // Local staging state for BUY_SHARES phase
  const [stagedBuys, setStagedBuys] = useState<Partial<Record<ChainId, number>>>({});

  // Local staging state for RESOLVE_MERGER phase
  const [sellCount, setSellCount] = useState(0);
  const [tradeCount, setTradeCount] = useState(0);

  // Reset buy selections when leaving BUY_SHARES or switching player/turn
  useEffect(() => {
    setStagedBuys({});
  }, [state.turnNumber, state.phase, state.currentPlayerIndex]);

  // Reset merger decision sliders when active defunct chain or decider changes
  useEffect(() => {
    setSellCount(0);
    setTradeCount(0);
  }, [state.merger?.currentDefunctId, state.merger?.decisionIndex]);

  // GAME_OVER summary bar when results modal is dismissed so board stays inspectable
  if (state.phase === 'GAME_OVER' && state.endGameSummary) {
    const summary = state.endGameSummary;
    const viewerWon = Boolean(viewerPlayerId && summary.winners.includes(viewerPlayerId));
    const reasonLabel =
      summary.reason === 'chain-41'
        ? t.gameOver.reasonChain41
        : summary.reason === 'all-safe'
          ? t.gameOver.reasonAllSafe
          : t.gameOver.reasonExhausted;
    const winner = summary.standings[0];

    return (
      <section
        aria-live="polite"
        className="rounded-xl bg-[#242117] border border-[#c9a14a]/60 px-4 py-2.5 flex flex-wrap items-center justify-between gap-3 min-h-[56px]"
      >
        <div className="min-w-0">
          <div className="text-xs font-semibold text-[#f6e3b4]">
            {viewerWon
              ? t.console.gameOverVictoryBanner
              : t.console.gameOverWinnerBanner(winner.playerName)}
          </div>
          <p className="text-xs text-[#c5bca3] truncate mt-0.5">
            {reasonLabel} · {t.gameOver.turnLabel(state.turnNumber)} ·{' '}
            {formatCurrency(winner.finalCash, locale)}
          </p>
        </div>
        <div className="flex items-center gap-2 shrink-0">
          {onOpenResults && (
            <button
              type="button"
              onClick={onOpenResults}
              className="px-3 py-1.5 rounded-lg bg-[#c9a14a] hover:bg-[#d7b25f] text-[#141a1e] text-xs font-semibold transition-colors whitespace-nowrap cursor-pointer"
            >
              {t.console.viewResults}
            </button>
          )}
          {isHost && onPlayAgain && (
            <button
              type="button"
              onClick={onPlayAgain}
              className="px-3 py-1.5 rounded-lg border border-white/20 hover:border-white/35 text-[#f3f1ea] text-xs font-medium transition-colors whitespace-nowrap cursor-pointer"
            >
              {t.gameOver.playAgain}
            </button>
          )}
        </div>
      </section>
    );
  }

  if (!activePlayer) return null;

  // Waiting on AI or another human player
  if (!isHumanTurn) {
    const latest = state.log[0];
    const aiLevelLabel =
      !activePlayer.isHuman && activePlayer.difficulty
        ? getLocalizedDifficultyLabel(activePlayer.difficulty, locale)
        : null;
    const headingText = activePlayer.isHuman
      ? state.phase === 'RESOLVE_MERGER'
        ? t.console.waitingHumanMerger(activePlayer.name)
        : t.console.waitingHumanTurn(activePlayer.name)
      : aiPaused
        ? t.console.aiPausedTitle(activePlayer.name, aiLevelLabel ?? undefined)
        : aiLevelLabel
          ? t.console.aiTakingTurnWithLevel(activePlayer.name, aiLevelLabel)
          : t.console.aiTakingTurn(activePlayer.name);
    const subtext = latest?.message
      ? translateLogMessage(latest.message, locale)
      : aiPaused
        ? t.console.aiPausedHint
        : t.console.calculatingMove;

    return (
      <section
        aria-live="polite"
        className={`rounded-xl border px-4 py-2.5 flex items-center justify-between gap-4 min-h-[56px] ${
          aiPaused
            ? 'bg-[#252219] border-[#c9a14a]/50'
            : 'bg-[#1b2227] border-white/10'
        }`}
      >
        <div className="min-w-0">
          <div className="text-xs font-medium text-[#d9b86c]">{headingText}</div>
          <p className="text-xs text-[#a5b0b8] truncate mt-0.5">{subtext}</p>
        </div>
        <div className="flex items-center gap-2.5 shrink-0">
          {aiPaused && isHost && onToggleAiPause && (
            <button
              type="button"
              onClick={onToggleAiPause}
              className="px-2.5 py-1 rounded-md bg-[#c9a14a] hover:bg-[#d7b25f] text-[#141a1e] text-[11px] font-semibold transition-colors whitespace-nowrap cursor-pointer"
            >
              {t.hud.resumeAi}
            </button>
          )}
          <span className="text-[11px] font-mono text-[#8d9aa2] whitespace-nowrap">
            {t.common.turn} {state.turnNumber}
          </span>
        </div>
      </section>
    );
  }

  // PLACE_TILE prompt
  if (state.phase === 'PLACE_TILE') {
    let previewText = t.console.defaultPlacePrompt;
    if (hoveredTile && activePlayer.tiles.includes(hoveredTile)) {
      const cls = classifyTile(state.board, hoveredTile);
      if (cls.status === 'normal') {
        previewText = t.console.previewNormal(hoveredTile);
      } else if (cls.status === 'found') {
        previewText = t.console.previewFound(hoveredTile);
      } else if (cls.status === 'grow') {
        const current = sizes[cls.chainId];
        const next = current + 1 + cls.absorbingCount;
        previewText = t.console.previewGrow(
          hoveredTile,
          CHAINS[cls.chainId].name,
          current,
          next,
          getSharePrice(cls.chainId, next)
        );
      } else if (cls.status === 'merge') {
        const names = cls.adjacentChains.map((id) => CHAINS[id].name).join(' & ');
        previewText = t.console.previewMerge(hoveredTile, names, cls.isTie);
      } else if (cls.status === 'dead') {
        previewText = t.console.previewDead(hoveredTile, translateTileReason(cls.reason, locale));
      } else if (cls.status === 'blocked') {
        previewText = t.console.previewBlocked(
          hoveredTile,
          translateTileReason(cls.reason, locale)
        );
      }
    }

    return (
      <section
        aria-live="polite"
        className="rounded-xl bg-[#1e262c] border border-[#c9a14a]/45 px-4 py-2.5 flex items-center justify-between gap-4 min-h-[56px]"
      >
        <div className="min-w-0">
          <div className="text-xs font-semibold text-[#f3e1b4]">
            {t.console.step1Title}
          </div>
          <p className="text-xs text-[#c2cbd1] mt-0.5">{previewText}</p>
        </div>
        {state.canDeclareEndGame && (
          <button
            type="button"
            onClick={onDeclareEndGame}
            className="px-3 py-1.5 rounded-lg bg-[#bd3d37] hover:bg-[#d14a44] text-white text-xs font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            {t.console.endGameNow}
          </button>
        )}
      </section>
    );
  }

  // FOUND_CHAIN picker
  if (state.phase === 'FOUND_CHAIN') {
    const available = getAvailableChains(state.board);
    return (
      <section
        aria-live="polite"
        className="rounded-xl bg-[#1e262c] border border-[#c9a14a]/60 p-4 animate-panel-in"
      >
        <div className="flex items-center justify-between gap-2 mb-3">
          <div>
            <h3 className="text-sm font-semibold text-[#f6e3b4]">
              {t.console.foundTitle}
            </h3>
            <p className="text-xs text-[#aeb9c0]">
              {t.console.foundSubtitle}
            </p>
          </div>
          <span className="text-xs font-mono text-[#d9b86c]">{state.pendingFoundTile}</span>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-4 md:grid-cols-7 gap-2">
          {available.map((chainId) => {
            const chain = CHAINS[chainId];
            return (
              <button
                key={chainId}
                type="button"
                onClick={() => onFoundChain(chainId)}
                className="flex flex-col items-center gap-1.5 rounded-lg p-2.5 border border-white/15 bg-[#161c20] hover:border-[#c9a14a] hover:bg-[#242e35] transition-colors cursor-pointer"
              >
                <span
                  className="w-8 h-8 rounded-md flex items-center justify-center"
                  style={{ backgroundColor: chain.color, color: chain.textColor }}
                >
                  <ChainEmblem chainId={chainId} size={18} />
                </span>
                <span className="text-xs font-semibold text-[#f3f1ea] leading-tight">
                  {chain.name}
                </span>
                <span className="text-[10px] font-mono text-[#9ba7af] tabular-nums">
                  ${chain.tier * 100 + 100}
                </span>
              </button>
            );
          })}
        </div>
      </section>
    );
  }

  // CHOOSE_SURVIVOR or CHOOSE_NEXT_DEFUNCT
  if (state.phase === 'CHOOSE_SURVIVOR' || state.phase === 'CHOOSE_NEXT_DEFUNCT') {
    const isSurvivor = state.phase === 'CHOOSE_SURVIVOR';
    const candidates = isSurvivor
      ? state.merger?.survivorCandidates ?? []
      : state.merger?.defunctTieCandidates ?? [];

    return (
      <section
        aria-live="polite"
        className="rounded-xl bg-[#1e262c] border border-[#c9a14a]/60 p-4 animate-panel-in"
      >
        <h3 className="text-sm font-semibold text-[#f6e3b4]">
          {isSurvivor ? t.console.tiedSurvivorTitle : t.console.tiedDefunctTitle}
        </h3>
        <div className="mt-3 flex flex-wrap gap-2.5">
          {candidates.map((chainId) => {
            const chain = CHAINS[chainId];
            return (
              <button
                key={chainId}
                type="button"
                onClick={() =>
                  isSurvivor ? onChooseSurvivor(chainId) : onChooseNextDefunct(chainId)
                }
                className="flex items-center gap-2.5 px-4 py-2.5 rounded-lg bg-[#161c20] hover:bg-[#273138] border border-white/15 hover:border-[#c9a14a] transition-colors cursor-pointer"
              >
                <span
                  className="w-7 h-7 rounded flex items-center justify-center shrink-0"
                  style={{ backgroundColor: chain.color, color: chain.textColor }}
                >
                  <ChainEmblem chainId={chainId} size={15} />
                </span>
                <div className="text-left">
                  <div className="text-xs font-semibold text-[#f3f1ea]">{chain.name}</div>
                  <div className="text-[10px] font-mono text-[#9ba7af] tabular-nums">
                    {t.console.tilesAndHold(sizes[chainId], activePlayer.shares[chainId])}
                  </div>
                </div>
              </button>
            );
          })}
        </div>
      </section>
    );
  }

  // RESOLVE_MERGER (human decides sell / trade / hold)
  if (state.phase === 'RESOLVE_MERGER' && state.merger?.currentDefunctId && state.merger?.survivorId) {
    const defunctId = state.merger.currentDefunctId;
    const survivorId = state.merger.survivorId;
    const defunct = CHAINS[defunctId];
    const survivor = CHAINS[survivorId];
    const owned = activePlayer.shares[defunctId];
    const defunctPrice = state.merger.currentDefunctPrice;
    const maxBankTradeDefunct = state.bankShares[survivorId] * 2;
    const maxTrade = Math.min(owned - (owned % 2), maxBankTradeDefunct);
    const maxSell = owned - tradeCount;
    const safeSell = Math.min(sellCount, maxSell);
    const holdCount = owned - tradeCount - safeSell;
    const cashGain = safeSell * defunctPrice;

    return (
      <section
        aria-live="polite"
        className="rounded-xl bg-[#1e262c] border border-[#c9a14a]/70 p-4 animate-panel-in"
      >
        <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
          <div>
            <h3 className="text-sm font-semibold text-[#f6e3b4]">
              {t.console.resolveTitle(defunct.name)}
            </h3>
            <p className="text-xs text-[#aeb9c0]">
              {t.console.resolveSubtitle(
                owned,
                defunct.name,
                defunctPrice,
                survivor.name,
                state.bankShares[survivorId]
              )}
            </p>
          </div>
          {state.merger.lastPayout && state.merger.lastPayout.payouts.length > 0 && (
            <div className="text-[11px] font-mono text-[#d9b86c] tabular-nums">
              {t.console.bonusPaid}{' '}
              {state.merger.lastPayout.payouts
                .filter((p) => p.playerId === activePlayer.id)
                .map((p) => `+${formatCurrency(p.amount, locale)}`)
                .join('') || '$0'}
            </div>
          )}
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 items-center">
          {/* Trade 2:1 */}
          <div className="rounded-lg bg-[#161c20] border border-white/10 p-2.5 flex items-center justify-between">
            <div>
              <div className="text-xs font-medium text-[#efede6]">{t.console.tradeLabel}</div>
              <div className="text-[10px] font-mono text-[#94a1a9]">
                +{tradeCount / 2} {survivor.code}
              </div>
            </div>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                aria-label={t.console.tradeFewerAria}
                disabled={tradeCount <= 0}
                onClick={() => setTradeCount((v) => Math.max(0, v - 2))}
                className="w-7 h-7 rounded bg-white/10 hover:bg-white/20 disabled:opacity-35 flex items-center justify-center cursor-pointer"
              >
                <Minus className="w-3.5 h-3.5" />
              </button>
              <span className="w-6 text-center font-mono text-xs font-semibold tabular-nums">
                {tradeCount}
              </span>
              <button
                type="button"
                aria-label={t.console.tradeMoreAria}
                disabled={tradeCount + 2 > maxTrade}
                onClick={() => {
                  const nextTrade = Math.min(maxTrade, tradeCount + 2);
                  setTradeCount(nextTrade);
                  if (safeSell > owned - nextTrade) {
                    setSellCount(owned - nextTrade);
                  }
                }}
                className="w-7 h-7 rounded bg-white/10 hover:bg-white/20 disabled:opacity-35 flex items-center justify-center cursor-pointer"
              >
                <Plus className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>

          {/* Sell */}
          <div className="rounded-lg bg-[#161c20] border border-white/10 p-2.5 flex items-center justify-between">
            <div>
              <div className="text-xs font-medium text-[#efede6]">{t.console.sellLabel}</div>
              <div className="text-[10px] font-mono text-[#8bd0a4] tabular-nums">
                +{formatCurrency(cashGain, locale)}
              </div>
            </div>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                aria-label={t.console.sellFewerAria}
                disabled={safeSell <= 0}
                onClick={() => setSellCount((v) => Math.max(0, v - 1))}
                className="w-7 h-7 rounded bg-white/10 hover:bg-white/20 disabled:opacity-35 flex items-center justify-center cursor-pointer"
              >
                <Minus className="w-3.5 h-3.5" />
              </button>
              <span className="w-6 text-center font-mono text-xs font-semibold tabular-nums">
                {safeSell}
              </span>
              <button
                type="button"
                aria-label={t.console.sellMoreAria}
                disabled={safeSell >= maxSell}
                onClick={() => setSellCount((v) => Math.min(maxSell, v + 1))}
                className="w-7 h-7 rounded bg-white/10 hover:bg-white/20 disabled:opacity-35 flex items-center justify-center cursor-pointer"
              >
                <Plus className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>

          {/* Hold + Confirm */}
          <div className="flex items-center justify-between sm:justify-end gap-3">
            <div className="text-xs font-mono text-[#a6b2ba] tabular-nums">
              {t.console.holdLabel} <strong className="text-white">{holdCount}</strong>
            </div>
            <button
              type="button"
              onClick={() => onResolveMerger({ sell: safeSell, trade: tradeCount })}
              className="px-4 py-2 rounded-lg bg-[#c9a14a] hover:bg-[#d7b25f] text-[#141a1e] text-xs font-semibold transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              {t.common.confirm}
            </button>
          </div>
        </div>
      </section>
    );
  }

  // BUY_SHARES phase
  const activeChains = getActiveChains(state.board);
  const totalStaged = CHAIN_IDS.reduce((acc, id) => acc + (stagedBuys[id] ?? 0), 0);
  const totalCost = CHAIN_IDS.reduce(
    (acc, id) => acc + (stagedBuys[id] ?? 0) * getSharePrice(id, sizes[id]),
    0
  );
  const remainingCash = activePlayer.cash - totalCost;

  const adjustBuy = (chainId: ChainId, delta: number) => {
    const current = stagedBuys[chainId] ?? 0;
    const next = current + delta;
    if (next < 0) return;
    if (delta > 0) {
      if (totalStaged >= MAX_SHARES_PER_TURN) return;
      if (next > state.bankShares[chainId]) return;
      const price = getSharePrice(chainId, sizes[chainId]);
      if (price > remainingCash) return;
    }
    setStagedBuys({ ...stagedBuys, [chainId]: next });
  };

  return (
    <section
      aria-live="polite"
      className="rounded-xl bg-[#1e262c] border border-[#c9a14a]/50 p-3.5 animate-panel-in"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 mb-2.5">
        <div className="flex items-center gap-3">
          <h3 className="text-xs font-semibold text-[#f6e3b4]">
            {t.console.step2Title(totalStaged, MAX_SHARES_PER_TURN)}
          </h3>
          <span className="text-[11px] font-mono text-[#aeb9c0] tabular-nums">
            {t.console.costAndLeft(
              formatCurrency(totalCost, locale),
              formatCurrency(remainingCash, locale)
            )}
          </span>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          {state.canDeclareEndGame && (
            <button
              type="button"
              onClick={() => onFinishBuy(stagedBuys, true)}
              className="px-3 py-1.5 rounded-lg bg-[#bd3d37] hover:bg-[#d14a44] text-white text-xs font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              {t.console.endGame}
            </button>
          )}
          <button
            type="button"
            onClick={() => onFinishBuy(stagedBuys, false)}
            className="px-4 py-1.5 rounded-lg bg-[#c9a14a] hover:bg-[#d7b25f] text-[#141a1e] text-xs font-semibold transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            {totalStaged > 0 ? t.console.buyAndEnd : t.console.skipAndEnd}
          </button>
        </div>
      </div>

      {activeChains.length === 0 ? (
        <p className="text-xs text-[#9ca8b0]">
          {t.console.noActiveChains}
        </p>
      ) : (
        <div className="flex flex-wrap gap-2">
          {activeChains.map((chainId) => {
            const chain = CHAINS[chainId];
            const price = getSharePrice(chainId, sizes[chainId]);
            const qty = stagedBuys[chainId] ?? 0;
            const bank = state.bankShares[chainId];
            const canAdd =
              totalStaged < MAX_SHARES_PER_TURN && qty < bank && remainingCash >= price;

            return (
              <div
                key={chainId}
                className={`flex items-center gap-2 rounded-lg px-2 py-1.5 border transition-colors ${
                  qty > 0
                    ? 'bg-[#2a271d] border-[#c9a14a]/70'
                    : 'bg-[#161c20] border-white/10'
                }`}
              >
                <span
                  className="w-5 h-5 rounded flex items-center justify-center shrink-0"
                  style={{ backgroundColor: chain.color, color: chain.textColor }}
                >
                  <ChainEmblem chainId={chainId} size={12} />
                </span>
                <div className="mr-1">
                  <div className="text-[11px] font-semibold text-[#efede6] leading-tight">
                    {chain.name}
                  </div>
                  <div className="text-[10px] font-mono text-[#96a3ab] tabular-nums leading-tight">
                    ${price} · {t.console.bankLeft(bank)}
                  </div>
                </div>
                <div className="flex items-center gap-1">
                  <button
                    type="button"
                    aria-label={t.console.removeShareAria(chain.name)}
                    disabled={qty <= 0}
                    onClick={() => adjustBuy(chainId, -1)}
                    className="w-6 h-6 rounded bg-white/10 hover:bg-white/20 disabled:opacity-30 flex items-center justify-center cursor-pointer"
                  >
                    <Minus className="w-3 h-3" />
                  </button>
                  <span className="w-4 text-center font-mono text-xs font-semibold tabular-nums">
                    {qty}
                  </span>
                  <button
                    type="button"
                    aria-label={t.console.addShareAria(chain.name)}
                    disabled={!canAdd}
                    onClick={() => adjustBuy(chainId, 1)}
                    className="w-6 h-6 rounded bg-white/10 hover:bg-white/20 disabled:opacity-30 flex items-center justify-center cursor-pointer"
                  >
                    <Plus className="w-3 h-3" />
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
}
