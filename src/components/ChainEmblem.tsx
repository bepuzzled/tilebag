import { CHAINS } from '../game/constants';
import { ChainId } from '../game/types';

interface ChainEmblemProps {
  chainId: ChainId;
  size?: number;
  className?: string;
}

export function ChainEmblem({ chainId, size = 18, className = '' }: ChainEmblemProps) {
  const chain = CHAINS[chainId];

  const renderMark = () => {
    switch (chainId) {
      case 'tower':
        return (
          <path
            d="M12 3.5L14.8 7.5H13.5V19H16V20.5H8V19H10.5V7.5H9.2L12 3.5Z"
            fill="currentColor"
          />
        );
      case 'luxor':
        return (
          <>
            <path d="M12 4L20 19H4L12 4Z" fill="currentColor" fillOpacity="0.95" />
            <path d="M12 10L15 19H9L12 10Z" fill={chain.colorDark} />
          </>
        );
      case 'american':
        return (
          <path
            d="M12 4L14.2 9.4H20L15.3 12.8L17.1 18.2L12 14.9L6.9 18.2L8.7 12.8L4 9.4H9.8L12 4Z"
            fill="currentColor"
          />
        );
      case 'worldwide':
        return (
          <g fill="none" stroke="currentColor" strokeWidth="1.75">
            <circle cx="12" cy="12" r="7.5" />
            <ellipse cx="12" cy="12" rx="3.4" ry="7.5" />
            <line x1="4.8" y1="12" x2="19.2" y2="12" />
          </g>
        );
      case 'festival':
        return (
          <path
            d="M4 11L12 5L20 11H18V19H14V14H10V19H6V11H4Z"
            fill="currentColor"
          />
        );
      case 'imperial':
        return (
          <path
            d="M4.5 17.5L6.5 8L10 12L12 6.5L14 12L17.5 8L19.5 17.5H4.5Z"
            fill="currentColor"
          />
        );
      case 'continental':
        return (
          <g fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
            <circle cx="12" cy="12" r="7.2" />
            <path d="M12 6.8L14 12L12 17.2L10 12L12 6.8Z" fill="currentColor" stroke="none" />
          </g>
        );
    }
  };

  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      className={className}
      aria-hidden="true"
    >
      {renderMark()}
    </svg>
  );
}
