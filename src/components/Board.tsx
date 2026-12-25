import { Shield } from 'lucide-react';
import { BOARD_COLS, BOARD_ROWS, CHAINS } from '../game/constants';
import { classifyTile, getChainSizes, isChainSafe } from '../game/rules';
import { BoardCellState, ChainId, TileId } from '../game/types';
import { useLocale } from '../i18n/LocaleContext';
import { ChainEmblem } from './ChainEmblem';

interface BoardProps {
  board: Record<TileId, BoardCellState>;
  humanTiles: TileId[];
  isHumanPlacePhase: boolean;
  lastPlacedTile: TileId | null;
  hoveredTile: TileId | null;
  selectedTile: TileId | null;
  highlightedChain: ChainId | null;
  onHoverTile: (tileId: TileId | null) => void;
  onClickBoardTile: (tileId: TileId) => void;
}

export function Board({
  board,
  humanTiles,
  isHumanPlacePhase,
  lastPlacedTile,
  hoveredTile,
  selectedTile,
  highlightedChain,
  onHoverTile,
  onClickBoardTile,
}: BoardProps) {
  const { t } = useLocale();
  const sizes = getChainSizes(board);
  const handSet = new Set(humanTiles);
  const previewTile = isHumanPlacePhase ? hoveredTile || selectedTile : null;

  return (
    <div
      className="w-full rounded-xl bg-[#0f1417] p-2 sm:p-2.5 border border-white/10 shadow-xl"
      data-testid="acquire-board"
    >
      {/* Column coordinate strip */}
      <div className="grid grid-cols-[16px_repeat(12,minmax(0,1fr))] gap-1 sm:gap-1.5 mb-1 px-0.5">
        <div aria-hidden="true" />
        {BOARD_COLS.map((col) => (
          <div
            key={col}
            className="text-center text-[10px] sm:text-[11px] font-mono text-[#8e9aa2] select-none tabular-nums"
          >
            {col}
          </div>
        ))}
      </div>

      {/* 12 x 9 architectural ivory board surface */}
      <div className="rounded-lg bg-[#d9d4c9] p-1.5 border border-black/15">
        <div className="space-y-1 sm:space-y-1.5">
          {BOARD_ROWS.map((row) => (
            <div key={row} className="grid grid-cols-[16px_repeat(12,minmax(0,1fr))] gap-1 sm:gap-1.5 items-center">
              <div className="text-center text-[10px] font-mono font-medium text-[#5c574d] select-none">
                {row}
              </div>
              {BOARD_COLS.map((col) => {
                const tileId = `${col}${row}`;
                const cell = board[tileId];
                const inHand = handSet.has(tileId);
                const isLast = lastPlacedTile === tileId;
                const isPreview = previewTile === tileId;
                const playability = isHumanPlacePhase && inHand ? classifyTile(board, tileId) : null;
                const isPlayableHandTile =
                  playability !== null &&
                  playability.status !== 'dead' &&
                  playability.status !== 'blocked';

                const dimForChainHighlight =
                  highlightedChain !== null &&
                  !(cell.kind === 'chain' && cell.chainId === highlightedChain);

                if (cell.kind === 'chain') {
                  const chain = CHAINS[cell.chainId];
                  const safe = isChainSafe(sizes[cell.chainId]);
                  return (
                    <div
                      key={tileId}
                      data-tile={tileId}
                      data-state={`chain-${cell.chainId}`}
                      title={`${tileId} — ${chain.name} (${t.board.tilesLabel(sizes[cell.chainId], safe)})`}
                      style={{
                        backgroundColor: chain.color,
                        color: chain.textColor,
                      }}
                      className={`relative aspect-[1.1/1] lg:aspect-[1.36/1] rounded-[5px] flex flex-col items-center justify-center board-tile-shadow select-none transition-all duration-150 ${
                        isLast ? 'ring-2 ring-[#f5d27a] ring-offset-1 ring-offset-[#d9d4c9] animate-tile-settle z-10' : ''
                      } ${dimForChainHighlight ? 'opacity-35' : 'opacity-100'}`}
                    >
                      <ChainEmblem chainId={cell.chainId} size={13} className="opacity-95 hidden sm:block" />
                      <span className="text-[10px] sm:text-[11px] font-mono font-semibold leading-none tracking-tight mt-0.5 tabular-nums">
                        {tileId}
                      </span>
                      {safe && (
                        <Shield
                          className="absolute top-0.5 right-0.5 w-2.5 h-2.5 opacity-85 hidden md:block"
                          aria-hidden="true"
                        />
                      )}
                    </div>
                  );
                }

                if (cell.kind === 'unincorporated') {
                  return (
                    <div
                      key={tileId}
                      data-tile={tileId}
                      data-state="unincorporated"
                      title={`${tileId} — ${t.board.unincorporated}`}
                      className={`relative aspect-[1.1/1] lg:aspect-[1.36/1] rounded-[5px] bg-[#222b31] text-[#f3f1ea] flex items-center justify-center board-tile-shadow select-none transition-all duration-150 ${
                        isLast ? 'ring-2 ring-[#f5d27a] ring-offset-1 ring-offset-[#d9d4c9] animate-tile-settle z-10' : ''
                      } ${dimForChainHighlight ? 'opacity-35' : 'opacity-100'}`}
                    >
                      <span className="text-[10px] sm:text-[11px] font-mono font-semibold leading-none tabular-nums">
                        {tileId}
                      </span>
                    </div>
                  );
                }

                if (inHand && isHumanPlacePhase) {
                  const isDead = playability?.status === 'dead';
                  const isBlocked = playability?.status === 'blocked';
                  const previewLabel =
                    playability?.status === 'found'
                      ? 'F'
                      : playability?.status === 'merge'
                        ? 'M'
                        : playability?.status === 'grow'
                          ? CHAINS[playability.chainId].code
                          : '';

                  return (
                    <button
                      key={tileId}
                      type="button"
                      data-tile={tileId}
                      data-state={isDead ? 'hand-dead' : isBlocked ? 'hand-blocked' : 'hand-playable'}
                      aria-label={`${t.board.placeTile} ${tileId}${
                        playability?.status === 'found'
                          ? t.board.toFound
                          : playability?.status === 'grow'
                            ? t.board.toExpand(CHAINS[playability.chainId].name)
                            : playability?.status === 'merge'
                              ? t.board.toMerge
                              : isDead
                                ? t.board.unplayableDead
                                : isBlocked
                                  ? t.board.temporarilyBlocked
                                  : ''
                      }`}
                      disabled={!isPlayableHandTile}
                      onMouseEnter={() => onHoverTile(tileId)}
                      onMouseLeave={() => onHoverTile(null)}
                      onFocus={() => onHoverTile(tileId)}
                      onBlur={() => onHoverTile(null)}
                      onClick={() => onClickBoardTile(tileId)}
                      className={`relative aspect-[1.1/1] lg:aspect-[1.36/1] rounded-[5px] flex flex-col items-center justify-center font-mono text-[10px] sm:text-[11px] font-semibold transition-all duration-150 tabular-nums ${
                        isDead || isBlocked
                          ? 'bg-[#d0c9bb] text-[#7c7467] border border-dashed border-[#9b907f] cursor-not-allowed line-through'
                          : isPreview
                            ? 'bg-[#c9a14a] text-[#141a1e] scale-105 shadow-md ring-2 ring-[#141a1e]/40 z-10 cursor-pointer'
                            : 'bg-[#f6f1e4] text-[#1e262c] border-2 border-[#b8913a] hover:bg-[#c9a14a] hover:text-[#141a1e] cursor-pointer'
                      }`}
                    >
                      <span className="leading-none">{tileId}</span>
                      {previewLabel && (
                        <span
                          className={`text-[8px] font-bold leading-none mt-0.5 hidden sm:block ${
                            isPreview ? 'text-[#141a1e]/80' : 'text-[#8c6920]'
                          }`}
                        >
                          {previewLabel}
                        </span>
                      )}
                    </button>
                  );
                }

                return (
                  <div
                    key={tileId}
                    data-tile={tileId}
                    data-state="empty"
                    className={`aspect-[1.1/1] lg:aspect-[1.36/1] rounded-[5px] bg-[#ede9df] border border-[#c9c3b6] flex items-center justify-center select-none transition-opacity duration-150 ${
                      dimForChainHighlight ? 'opacity-70' : 'opacity-100'
                    }`}
                  >
                    <span className="text-[9px] sm:text-[10px] font-mono text-[#7c766b] tabular-nums">
                      {tileId}
                    </span>
                  </div>
                );
              })}
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
