import { Shield } from 'lucide-react';
import { CHAIN_IDS, CHAINS } from '../game/constants';
import { getChainSizes, getSharePrice, getShareholderRanks, isChainSafe } from '../game/rules';
import { ChainId, GameState } from '../game/types';
import { useLocale } from '../i18n/LocaleContext';
import { ChainEmblem } from './ChainEmblem';

interface ChainPanelProps {
  state: GameState;
  viewerPlayerId: string | null;
  highlightedChain: ChainId | null;
  onHighlightChain: (chainId: ChainId | null) => void;
}

export function ChainPanel({
  state,
  viewerPlayerId,
  highlightedChain,
  onHighlightChain,
}: ChainPanelProps) {
  const { t } = useLocale();
  const sizes = getChainSizes(state.board);
  const human = viewerPlayerId ? state.players.find((p) => p.id === viewerPlayerId) : null;

  return (
    <section
      aria-label={t.chainPanel.aria}
      className="rounded-xl bg-[#1b2227] border border-white/10 p-3.5"
    >
      <div className="flex items-center justify-between mb-2.5">
        <h2 className="text-xs font-semibold tracking-wide text-[#d4dce1]">
          {t.chainPanel.heading}
        </h2>
        <div className="grid grid-cols-[40px_44px_48px_36px] gap-1.5 text-[10px] font-mono text-[#8d9aa2] text-right">
          <span>{t.common.size}</span>
          <span>{t.common.price}</span>
          <span>{t.common.bank}</span>
          <span>{t.chainPanel.you}</span>
        </div>
      </div>

      <div className="divide-y divide-white/[0.06]">
        {CHAIN_IDS.map((chainId) => {
          const chain = CHAINS[chainId];
          const size = sizes[chainId];
          const active = size > 0;
          const safe = isChainSafe(size);
          const price = active ? getSharePrice(chainId, size) : 0;
          const bank = state.bankShares[chainId];
          const owned = human?.shares[chainId] ?? 0;
          const ranks = active ? getShareholderRanks(state.players, chainId) : {};
          const myRank = human ? ranks[human.id] : null;
          const isHighlighted = highlightedChain === chainId;

          return (
            <button
              key={chainId}
              type="button"
              onMouseEnter={() => active && onHighlightChain(chainId)}
              onMouseLeave={() => onHighlightChain(null)}
              onFocus={() => active && onHighlightChain(chainId)}
              onBlur={() => onHighlightChain(null)}
              onClick={() => active && onHighlightChain(isHighlighted ? null : chainId)}
              disabled={!active}
              className={`w-full grid grid-cols-[minmax(0,1fr)_40px_44px_48px_36px] gap-1.5 items-center py-1.5 px-1.5 -mx-1.5 rounded-md text-left transition-colors ${
                active
                  ? isHighlighted
                    ? 'bg-white/10 cursor-pointer'
                    : 'hover:bg-white/[0.05] cursor-pointer'
                  : 'opacity-75 cursor-default'
              }`}
            >
              <div className="flex items-center gap-2 min-w-0">
                <span
                  className="w-5 h-5 rounded flex items-center justify-center shrink-0"
                  style={{ backgroundColor: chain.color, color: chain.textColor }}
                >
                  <ChainEmblem chainId={chainId} size={12} />
                </span>
                <div className="min-w-0">
                  <div className="flex items-center gap-1.5">
                    <span className="text-[12px] font-medium text-[#efede6] truncate">
                      {chain.name}
                    </span>
                    {safe && (
                      <Shield
                        className="w-3 h-3 text-[#d9b86c] shrink-0"
                        aria-label={t.chainPanel.safeAria}
                      />
                    )}
                  </div>
                  <div className="text-[10px] font-mono text-[#8e9aa2] leading-tight">
                    {t.common.tier} {chain.tier}
                    {myRank ? ` · ${t.rankLabels[myRank]}` : ''}
                  </div>
                </div>
              </div>

              <div className="text-right font-mono text-xs tabular-nums text-[#d6dde2]">
                {active ? size : '—'}
              </div>
              <div className="text-right font-mono text-xs tabular-nums text-[#f3f1ea]">
                {active ? `$${price}` : '—'}
              </div>
              <div
                className={`text-right font-mono text-xs tabular-nums ${
                  bank === 0 ? 'text-[#e07c70]' : 'text-[#a5b0b8]'
                }`}
              >
                {bank}
              </div>
              <div
                className={`text-right font-mono text-xs font-semibold tabular-nums ${
                  owned > 0 ? 'text-[#e3c170]' : 'text-[#6c7880]'
                }`}
              >
                {owned}
              </div>
            </button>
          );
        })}
      </div>
    </section>
  );
}
