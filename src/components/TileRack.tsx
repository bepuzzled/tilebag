import { RefreshCw, SkipForward } from 'lucide-react';
import { CHAINS } from '../game/constants';
import { classifyTile, getDeadTiles, hasAnyPlayableTile } from '../game/rules';
import { GameState, TileId } from '../game/types';
import { useLocale } from '../i18n/LocaleContext';

interface TileRackProps {
  state: GameState;
  viewerPlayerId: string | null;
  isHumanPlacePhase: boolean;
  hoveredTile: TileId | null;
  onHoverTile: (tileId: TileId | null) => void;
  onPlaceTile: (tileId: TileId) => void;
  onSwapDeadTiles: () => void;
  onSkipPlacement: () => void;
}

export function TileRack({
  state,
  viewerPlayerId,
  isHumanPlacePhase,
  hoveredTile,
  onHoverTile,
  onPlaceTile,
  onSwapDeadTiles,
  onSkipPlacement,
}: TileRackProps) {
  const { t } = useLocale();
  const viewer = viewerPlayerId ? state.players.find((p) => p.id === viewerPlayerId) : null;
  if (!viewer) {
    const hasAiSeats = state.players.some((p) => !p.isHuman);
    return (
      <section
        aria-label={t.rack.spectatorAria}
        className="rounded-xl bg-[#1b2227] border border-white/10 px-4 py-3 text-xs text-[#aeb9c0]"
      >
        {hasAiSeats ? t.rack.watchingAi : t.rack.watchingFull}
      </section>
    );
  }

  const bagRemaining = state.bagCount ?? state.bag.length;
  const deadTiles = getDeadTiles(state.board, viewer.tiles);
  const canPlayAny = hasAnyPlayableTile(state, viewer);
  const canSwap = isHumanPlacePhase && !state.swappedDeadTilesThisTurn && deadTiles.length > 0 && bagRemaining > 0;
  const canSkip = isHumanPlacePhase && !canPlayAny;

  return (
    <section
      aria-label={t.rack.yourRackAria}
      className="rounded-xl bg-[#1b2227] border border-white/10 px-3 py-2.5 flex flex-col sm:flex-row sm:items-center justify-between gap-3"
    >
      <div className="flex items-center gap-2 sm:gap-2.5 flex-wrap">
        <span className="text-[11px] font-medium text-[#98a4ac] mr-1 hidden md:inline whitespace-nowrap">
          {t.rack.yourRack}
        </span>
        {viewer.tiles.map((tileId, idx) => {
          const playability = classifyTile(state.board, tileId);
          const isDead = playability.status === 'dead';
          const isBlocked = playability.status === 'blocked';
          const playable = isHumanPlacePhase && !isDead && !isBlocked;
          const isHovered = hoveredTile === tileId;

          let hint = '';
          let accentColor: string | undefined;
          if (playability.status === 'found') {
            hint = t.rack.hints.found;
            accentColor = '#c9a14a';
          } else if (playability.status === 'grow') {
            hint = t.shortChainNames[playability.chainId] ?? CHAINS[playability.chainId].name;
            accentColor = CHAINS[playability.chainId].color;
          } else if (playability.status === 'merge') {
            hint = t.rack.hints.merge;
            accentColor = '#e06b5c';
          } else if (isDead) {
            hint = t.rack.hints.dead;
          } else if (isBlocked) {
            hint = t.rack.hints.hold;
          } else {
            hint = t.rack.hints.tile;
          }

          return (
            <button
              key={tileId}
              type="button"
              disabled={!playable}
              onMouseEnter={() => onHoverTile(tileId)}
              onMouseLeave={() => onHoverTile(null)}
              onFocus={() => onHoverTile(tileId)}
              onBlur={() => onHoverTile(null)}
              onClick={() => onPlaceTile(tileId)}
              aria-label={`${t.rack.hints.tile} ${tileId} (${t.rack.ariaKey(idx + 1)})${
                playability.status === 'found'
                  ? t.rack.ariaFound
                  : playability.status === 'grow'
                    ? t.rack.ariaExpand(CHAINS[playability.chainId].name)
                    : playability.status === 'merge'
                      ? t.rack.ariaMerge
                      : isDead
                        ? t.rack.ariaDead
                        : isBlocked
                          ? t.rack.ariaBlocked
                          : ''
              }`}
              className={`relative w-[62px] sm:w-[70px] h-[50px] sm:h-[52px] rounded-lg flex flex-col items-center justify-center transition-all duration-150 tile-rack-shadow tabular-nums shrink-0 ${
                playable
                  ? isHovered
                    ? 'bg-[#c9a14a] text-[#141a1e] -translate-y-0.5 cursor-pointer ring-2 ring-[#f3dca0]'
                    : 'bg-[#f4f0e6] text-[#1b2329] hover:bg-[#c9a14a] hover:text-[#141a1e] cursor-pointer'
                  : isDead
                    ? 'bg-[#2a2324] text-[#9e7c7c] border border-dashed border-[#6e4b4b] cursor-not-allowed'
                    : 'bg-[#283138] text-[#8d9aa2] border border-white/10 cursor-not-allowed'
              }`}
            >
              <span
                className={`absolute top-1 left-1.5 text-[9px] font-mono leading-none ${
                  playable ? (isHovered ? 'text-[#141a1e]/70' : 'text-[#7b7569]') : 'text-[#6c777f]'
                }`}
              >
                {idx + 1}
              </span>
              {accentColor && playable && !isHovered && (
                <span
                  className="absolute top-1.5 right-1.5 w-2 h-2 rounded-sm"
                  style={{ backgroundColor: accentColor }}
                  aria-hidden="true"
                />
              )}
              <span className="font-mono text-sm sm:text-[15px] font-semibold leading-none mt-1">
                {tileId}
              </span>
              <span
                className={`text-[9px] font-medium leading-none mt-1 ${
                  playable
                    ? isHovered
                      ? 'text-[#141a1e]/80'
                      : 'text-[#635e54]'
                    : isDead
                      ? 'text-[#d08585]'
                      : 'text-[#748088]'
                }`}
              >
                {hint}
              </span>
            </button>
          );
        })}
        {viewer.tiles.length === 0 && (
          <span className="text-xs text-[#98a4ac]">{t.rack.noTilesLeft}</span>
        )}
      </div>

      {(canSwap || canSkip) && (
        <div className="flex items-center gap-2 shrink-0">
          {canSwap && (
            <button
              type="button"
              onClick={onSwapDeadTiles}
              className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg text-xs font-medium bg-[#3a2828] hover:bg-[#4c3232] text-[#f5c8c8] border border-[#7c4949] transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <RefreshCw className="w-3.5 h-3.5" aria-hidden="true" />
              {t.rack.swapDead(deadTiles.length)}
            </button>
          )}
          {canSkip && (
            <button
              type="button"
              onClick={onSkipPlacement}
              className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg text-xs font-medium bg-[#c9a14a] hover:bg-[#d7b25f] text-[#141a1e] transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <SkipForward className="w-3.5 h-3.5" aria-hidden="true" />
              {t.rack.skipToBuy}
            </button>
          )}
        </div>
      )}
    </section>
  );
}
