import { ChainId, Difficulty } from '../game/types';

export type Locale = 'en' | 'fr';

export function formatModelGames(modelGames: number | undefined, locale: Locale): string | null {
  if (typeof modelGames !== 'number' || !Number.isFinite(modelGames)) return null;
  if (modelGames >= 1_000_000) {
    const num = (modelGames / 1_000_000).toFixed(1).replace(/\.0$/, '');
    return locale === 'fr' ? `${num.replace('.', ',')} M` : `${num}M`;
  }
  if (modelGames >= 1_000) {
    const num = Math.round(modelGames / 1_000);
    return locale === 'fr' ? `${num} k` : `${num}K`;
  }
  return String(Math.round(modelGames));
}

export function formatCurrency(amount: number, locale: Locale): string {
  return `$${amount.toLocaleString(locale === 'fr' ? 'fr-FR' : 'en-US')}`;
}

export function getLocalizedDifficultyLabel(difficulty: Difficulty, locale: Locale): string {
  return TRANSLATIONS[locale].difficultyLabels[difficulty];
}

export function getLocalizedDifficultyTooltip(
  difficulty: Difficulty,
  locale: Locale,
  modelGames?: number
): string {
  const dict = TRANSLATIONS[locale];
  if (difficulty !== 'neural') return dict.difficultyTooltips[difficulty];
  const formatted = formatModelGames(modelGames, locale);
  if (!formatted) return dict.difficultyTooltips.neural;
  return locale === 'fr'
    ? `IA neuronale autodidacte · Entraînée sur ${formatted} de parties`
    : `Self-taught neural AI · Trained on ${formatted} games`;
}

export function getLocalizedDifficultyDescription(
  difficulty: Difficulty,
  locale: Locale,
  modelGames?: number
): string {
  const dict = TRANSLATIONS[locale];
  if (difficulty !== 'neural') return dict.rules.aiDescriptions[difficulty];
  const formatted = formatModelGames(modelGames, locale);
  if (!formatted) return dict.rules.aiDescriptions.neuralFallback;
  return locale === 'fr'
    ? dict.rules.aiDescriptions.neuralWithCount.replace('{count}', formatted)
    : dict.rules.aiDescriptions.neuralWithCount.replace('{count}', formatted);
}

export interface TranslationDict {
  localeToggleAria: string;
  difficultyLabels: Record<Difficulty, string>;
  difficultyTooltips: Record<Difficulty, string>;
  shortChainNames: Record<ChainId, string>;
  rankLabels: {
    '1st': string;
    '2nd': string;
    T1: string;
    T2: string;
  };
  common: {
    ai: string;
    human: string;
    mixed: string;
    you: string;
    friend: string;
    away: string;
    turn: string;
    bag: string;
    cash: string;
    estTotal: string;
    safe: string;
    tier: string;
    size: string;
    price: string;
    bank: string;
    tiles: string;
    confirm: string;
    close: string;
    hostFallback: string;
    guestFallback: string;
  };
  title: {
    gridLabel: string;
    classicLabel: string;
    rulesButton: string;
    architecturalSubtitle: string;
    tagline: string;
    basePrice: (price: number) => string;
    wins: string;
    bestFinish: string;
    setupAria: string;
    joinRoomTitle: string;
    newRoomTitle: string;
    yourNameLabel: string;
    yourNamePlaceholder: string;
    totalPlayers: string;
    aiStrength: string;
    tycoonNoWeightsOption: string;
    noWeightsWarningBefore: string;
    noWeightsWarningAfter: string;
    allAiLabel: string;
    mixedArenaLabel: string;
    roomSlugLabel: string;
    checking: string;
    playersJoined: (joined: number, total: number) => string;
    seatsCount: (total: number) => string;
    generateSlugAria: string;
    copyInviteAria: string;
    gameInProgress: (turn: number) => string;
    joinReplacesAi: (count: number) => string;
    joinSpectatorOnly: string;
    openSeatsHelp: string;
    joining: string;
    starting: string;
    joinGame: string;
    watchLiveMatch: string;
    watchAiMatch: string;
    startGame: string;
    footerShortcuts: {
      place: string;
      confirm: string;
      pause: string;
      sound: string;
    };
  };
  hud: {
    inviteLink: string;
    copied: string;
    aiSelectLabel: string;
    aiSelectAria: string;
    aiMixedTooltip: string;
    sharpFallbackSuffix: string;
    speedFast: string;
    speedNormal: string;
    speedSlow: string;
    speedLabel: string;
    speedOptionSlow: string;
    speedOptionNormal: string;
    speedOptionFast: string;
    pauseAi: string;
    resumeAi: string;
    pausedBadge: string;
    resultsButton: string;
    gameOverBadge: string;
    rulesAria: string;
    rulesTitle: string;
    unmuteAria: string;
    muteAria: string;
    menuAria: string;
    rematchAria: string;
    activityTitle: string;
    activityAria: string;
  };
  errors: {
    reconnecting: string;
    startRoom: string;
    invalidSlug: string;
    joinRoom: string;
    sendMove: string;
    restartRoom: string;
    switchSeat: string;
    changeAiStrength: string;
  };
  board: {
    safeSuffix: string;
    tilesLabel: (count: number, safe: boolean) => string;
    unincorporated: string;
    placeTile: string;
    toFound: string;
    toExpand: (chainName: string) => string;
    toMerge: string;
    unplayableDead: string;
    temporarilyBlocked: string;
  };
  chainPanel: {
    aria: string;
    heading: string;
    you: string;
    safeAria: string;
  };
  standings: {
    aria: string;
    heading: string;
    aiStrengthAria: (name: string) => string;
    turnBadge: string;
    noShares: string;
    switchToAi: string;
  };
  rack: {
    spectatorAria: string;
    watchingAi: string;
    watchingFull: string;
    yourRackAria: string;
    yourRack: string;
    hints: {
      found: string;
      merge: string;
      dead: string;
      hold: string;
      tile: string;
    };
    ariaKey: (idx: number) => string;
    ariaFound: string;
    ariaExpand: (name: string) => string;
    ariaMerge: string;
    ariaDead: string;
    ariaBlocked: string;
    noTilesLeft: string;
    swapDead: (count: number) => string;
    skipToBuy: string;
  };
  console: {
    waitingHumanMerger: (name: string) => string;
    waitingHumanTurn: (name: string) => string;
    aiTakingTurn: (name: string) => string;
    aiTakingTurnWithLevel: (name: string, level: string) => string;
    aiPausedTitle: (name: string, level?: string) => string;
    aiPausedHint: string;
    calculatingMove: string;
    gameOverVictoryBanner: string;
    gameOverWinnerBanner: (name: string) => string;
    viewResults: string;
    step1Title: string;
    defaultPlacePrompt: string;
    previewNormal: (tile: string) => string;
    previewFound: (tile: string) => string;
    previewGrow: (tile: string, chainName: string, current: number, next: number, price: number) => string;
    previewMerge: (tile: string, names: string, isTie: boolean) => string;
    previewDead: (tile: string, reason: string) => string;
    previewBlocked: (tile: string, reason: string) => string;
    endGameNow: string;
    foundTitle: string;
    foundSubtitle: string;
    tiedSurvivorTitle: string;
    tiedDefunctTitle: string;
    tilesAndHold: (tiles: number, held: number) => string;
    resolveTitle: (defunctName: string) => string;
    resolveSubtitle: (owned: number, defunctName: string, price: number, survivorName: string, bankShares: number) => string;
    bonusPaid: string;
    tradeLabel: string;
    tradeFewerAria: string;
    tradeMoreAria: string;
    sellLabel: string;
    sellFewerAria: string;
    sellMoreAria: string;
    holdLabel: string;
    step2Title: (staged: number, max: number) => string;
    costAndLeft: (cost: string, left: string) => string;
    endGame: string;
    buyAndEnd: string;
    skipAndEnd: string;
    noActiveChains: string;
    bankLeft: (count: number) => string;
    removeShareAria: (chainName: string) => string;
    addShareAria: (chainName: string) => string;
  };
  rules: {
    title: string;
    closeAria: string;
    introBefore1: string;
    intro1Tile: string;
    introMid: string;
    intro3Shares: string;
    introEnd: string;
    foundingLabel: string;
    foundingText: string;
    mergersLabel: string;
    mergersText: string;
    safeLabel: string;
    safeText: string;
    endingLabel: string;
    endingText: string;
    colChainSize: string;
    colTier1: string;
    colTier2: string;
    colTier3: string;
    colBonuses: string;
    bonusRule: string;
    aiSectionTitle: string;
    aiSectionIntro: string;
    aiKinds: Record<Difficulty, string>;
    aiDescriptions: {
      casual: string;
      balanced: string;
      sharp: string;
      neuralWithCount: string;
      neuralFallback: string;
    };
  };
  pause: {
    roomMenu: string;
    matchPaused: string;
    inviteLabel: string;
    seedLabel: string;
    copyInviteAria: string;
    resume: string;
    startRematch: string;
    restartMatch: string;
    leaveRoom: string;
    backToTitle: string;
  };
  gameOver: {
    reasonChain41: string;
    reasonAllSafe: string;
    reasonExhausted: string;
    turnLabel: (turn: number) => string;
    victory: string;
    playerWins: (name: string) => string;
    yourPlace: string;
    finalCash: string;
    personalBest: string;
    colPlayer: string;
    colCash: string;
    colBonuses: string;
    colShares: string;
    colTotal: string;
    titleScreen: string;
    viewBoard: string;
    closeAria: string;
    playRematch: string;
    playAgain: string;
    waitingHost: string;
  };
}

export const TRANSLATIONS: Record<Locale, TranslationDict> = {
  en: {
    localeToggleAria: 'Switch language between English and French',
    difficultyLabels: {
      casual: 'Landlord',
      balanced: 'Developer',
      sharp: 'Mogul',
      neural: 'Tycoon',
    },
    difficultyTooltips: {
      casual: 'Relaxed rule-based bot that makes occasional suboptimal plays',
      balanced: 'Strong rule-based bot focused on equity, cash reserves, and mergers',
      sharp: 'Self-taught v1 neural AI · Fast raw policy without lookahead search',
      neural: 'Self-taught neural AI · Trained on millions of games',
    },
    shortChainNames: {
      tower: 'Tower',
      luxor: 'Luxor',
      american: 'Amer.',
      worldwide: 'World',
      festival: 'Fest.',
      imperial: 'Imp.',
      continental: 'Cont.',
    },
    rankLabels: {
      '1st': '1st',
      '2nd': '2nd',
      T1: 'T-1st',
      T2: 'T-2nd',
    },
    common: {
      ai: 'AI',
      human: 'Human',
      mixed: 'Mixed',
      you: 'You',
      friend: 'Friend',
      away: 'Away',
      turn: 'Turn',
      bag: 'Bag',
      cash: 'Cash',
      estTotal: 'Est. Total',
      safe: 'Safe',
      tier: 'Tier',
      size: 'Size',
      price: 'Price',
      bank: 'Bank',
      tiles: 'tiles',
      confirm: 'Confirm',
      close: 'Close',
      hostFallback: 'Host',
      guestFallback: 'Guest',
    },
    title: {
      gridLabel: '12 × 9 GRID',
      classicLabel: 'Sid Sackson Classic',
      rulesButton: 'Rules & Price Chart',
      architecturalSubtitle: 'Architectural Strategy Game',
      tagline:
        'Found hotel chains, control majority stock, and profit from strategic mergers across a 12×9 city grid.',
      basePrice: (price) => `$${price} base`,
      wins: 'Wins',
      bestFinish: 'Best finish',
      setupAria: 'Game room setup',
      joinRoomTitle: 'Join Game Room',
      newRoomTitle: 'New Game Room',
      yourNameLabel: 'Your Name',
      yourNamePlaceholder: 'You',
      totalPlayers: 'Total Players',
      aiStrength: 'AI Strength',
      tycoonNoWeightsOption: 'Tycoon (no weights yet)',
      noWeightsWarningBefore: 'No trained model found at ',
      noWeightsWarningAfter: ' — Tycoon falls back to Developer until you add one.',
      allAiLabel: 'All-AI spectator match (watch bots play)',
      mixedArenaLabel: 'Mixed arena (Tycoon vs Mogul vs Developer vs Landlord)',
      roomSlugLabel: 'Room Slug',
      checking: 'Checking…',
      playersJoined: (joined, total) => `${joined}/${total} players joined`,
      seatsCount: (total) => `${total} seats`,
      generateSlugAria: 'Generate new room slug',
      copyInviteAria: 'Copy room invite link',
      gameInProgress: (turn) => `Game in progress (Turn ${turn})`,
      joinReplacesAi: (count) =>
        `Joining will take the place of 1 of ${count} AI players, keeping that seat's cash, shares, and tiles.`,
      joinSpectatorOnly: 'All seats are filled by players. You can join as a live spectator.',
      openSeatsHelp:
        'Open seats start as AI players. Anyone who opens this game-slugged URL will automatically take the place of an AI player.',
      joining: 'Joining…',
      starting: 'Starting…',
      joinGame: 'Join Game',
      watchLiveMatch: 'Watch Live Match',
      watchAiMatch: 'Watch AI Match',
      startGame: 'Start Game',
      footerShortcuts: {
        place: 'Click Tile or Keys 1–6 Place',
        confirm: 'Enter Confirm',
        pause: 'Esc Pause',
        sound: 'M Sound',
      },
    },
    hud: {
      inviteLink: 'Invite Link',
      copied: 'Copied',
      aiSelectLabel: 'AI',
      aiSelectAria: 'Change AI strength for all AI seats',
      aiMixedTooltip: 'AI seats use different strengths — choose one to set all',
      sharpFallbackSuffix: '(Developer)',
      speedFast: 'Speed: Fast',
      speedNormal: 'Speed: Normal',
      speedSlow: 'Speed: Slow',
      speedLabel: 'Speed',
      speedOptionSlow: 'Slow',
      speedOptionNormal: 'Normal',
      speedOptionFast: 'Fast',
      pauseAi: 'Pause',
      resumeAi: 'Resume',
      pausedBadge: 'Paused',
      resultsButton: 'Results',
      gameOverBadge: 'Game Over',
      rulesAria: 'Open rules and price chart',
      rulesTitle: 'Rules & price chart',
      unmuteAria: 'Unmute sound (M)',
      muteAria: 'Mute sound (M)',
      menuAria: 'Room menu (Esc)',
      rematchAria: 'Start rematch',
      activityTitle: 'Activity',
      activityAria: 'Recent activity',
    },
    errors: {
      reconnecting: 'Connection interrupted — reconnecting…',
      startRoom: 'Could not start game room.',
      invalidSlug: 'Enter a valid room slug.',
      joinRoom: 'Could not join game room.',
      sendMove: 'Move could not be sent.',
      restartRoom: 'Could not restart room.',
      switchSeat: 'Could not switch seat to AI.',
      changeAiStrength: 'Could not change AI strength.',
    },
    board: {
      safeSuffix: ', Safe',
      tilesLabel: (count, safe) => `${count} tiles${safe ? ', Safe' : ''}`,
      unincorporated: 'Unincorporated building',
      placeTile: 'Place tile',
      toFound: ' to found a chain',
      toExpand: (chainName) => ` to expand ${chainName}`,
      toMerge: ' to merge chains',
      unplayableDead: ' (unplayable dead tile)',
      temporarilyBlocked: ' (temporarily blocked)',
    },
    chainPanel: {
      aria: 'Hotel chains ledger',
      heading: 'Hotel Chains',
      you: 'You',
      safeAria: 'Safe chain',
    },
    standings: {
      aria: 'Player standings',
      heading: 'Players',
      aiStrengthAria: (name) => `${name} AI strength`,
      turnBadge: 'Turn',
      noShares: 'No shares yet',
      switchToAi: 'Switch to AI',
    },
    rack: {
      spectatorAria: 'Spectator notice',
      watchingAi: 'Watching live AI match — share or reopen this URL to take over an AI seat.',
      watchingFull: 'Spectating live match — all seats are currently filled by human players.',
      yourRackAria: 'Your tile rack',
      yourRack: 'Your Rack',
      hints: {
        found: 'Found',
        merge: 'Merge',
        dead: 'Dead',
        hold: 'Hold',
        tile: 'Tile',
      },
      ariaKey: (idx) => `key ${idx}`,
      ariaFound: ' — Found new chain',
      ariaExpand: (name) => ` — Expand ${name}`,
      ariaMerge: ' — Trigger merger',
      ariaDead: ' — Dead unplayable tile',
      ariaBlocked: ' — Temporarily unplayable',
      noTilesLeft: 'No tiles left in hand',
      swapDead: (count) => `Swap ${count} Dead`,
      skipToBuy: 'Skip to Buy',
    },
    console: {
      waitingHumanMerger: (name) => `Waiting for ${name} (merger decision)`,
      waitingHumanTurn: (name) => `Waiting for ${name} (their turn)`,
      aiTakingTurn: (name) => `${name} (AI) is taking their turn`,
      aiTakingTurnWithLevel: (name, level) => `${name} (AI · ${level}) is taking their turn`,
      aiPausedTitle: (name, level) =>
        level ? `Paused — ${name} (AI · ${level})` : `Paused — ${name} (AI)`,
      aiPausedHint: 'Automated match paused. Press Resume to continue.',
      calculatingMove: 'Calculating move…',
      gameOverVictoryBanner: 'Game Over — Victory!',
      gameOverWinnerBanner: (name) => `Game Over — ${name} Wins`,
      viewResults: 'View Results',
      step1Title: 'Step 1 — Place a Tile',
      defaultPlacePrompt:
        'Hover or click a highlighted tile on the board or rack (keys 1–6) to place it.',
      previewNormal: (tile) => `${tile} places an unincorporated building on the grid.`,
      previewFound: (tile) => `${tile} founds a new hotel chain (+1 free founder share).`,
      previewGrow: (tile, chainName, current, next, price) =>
        `${tile} expands ${chainName} (${current} → ${next} tiles · $${price}/share).`,
      previewMerge: (tile, names, isTie) =>
        `${tile} triggers a merger between ${names}${isTie ? ' (tied size — you choose survivor)' : ''}.`,
      previewDead: (tile, reason) => `${tile} cannot be played: ${reason}.`,
      previewBlocked: (tile, reason) => `${tile} is temporarily blocked: ${reason}.`,
      endGameNow: 'End Game Now',
      foundTitle: 'Choose a Hotel Chain to Found',
      foundSubtitle: 'You receive 1 free founder share if available in the bank.',
      tiedSurvivorTitle: 'Tied Merger — Choose the Surviving Chain',
      tiedDefunctTitle: 'Choose Which Tied Defunct Chain Resolves First',
      tilesAndHold: (tiles, held) => `${tiles} tiles · You hold ${held}`,
      resolveTitle: (defunctName) => `Resolve ${defunctName} Merger Shares`,
      resolveSubtitle: (owned, defunctName, price, survivorName, bankShares) =>
        `You hold ${owned} ${defunctName} shares (worth $${price} each). Survivor: ${survivorName} (${bankShares} bank shares).`,
      bonusPaid: 'Bonus paid:',
      tradeLabel: 'Trade 2 → 1',
      tradeFewerAria: 'Trade fewer shares',
      tradeMoreAria: 'Trade more shares',
      sellLabel: 'Sell',
      sellFewerAria: 'Sell fewer shares',
      sellMoreAria: 'Sell more shares',
      holdLabel: 'Hold:',
      step2Title: (staged, max) => `Step 2 — Buy Stock (${staged}/${max})`,
      costAndLeft: (cost, left) => `Cost ${cost} · Left ${left}`,
      endGame: 'End Game',
      buyAndEnd: 'Buy & End Turn',
      skipAndEnd: 'Skip & End Turn',
      noActiveChains:
        'No active hotel chains on the board yet — end your turn to draw a new tile.',
      bankLeft: (count) => `${count} left`,
      removeShareAria: (chainName) => `Remove 1 ${chainName} share`,
      addShareAria: (chainName) => `Add 1 ${chainName} share`,
    },
    rules: {
      title: 'Rules & Price Matrix',
      closeAria: 'Close rules',
      introBefore1: 'Each turn, place ',
      intro1Tile: '1 tile',
      introMid: ' from your rack onto the 12×9 grid, then buy up to ',
      intro3Shares: '3 shares',
      introEnd: ' of any active hotel chain.',
      foundingLabel: 'Founding:',
      foundingText:
        'Placing a tile next to an unincorporated building starts a new chain and grants 1 free founder share.',
      mergersLabel: 'Mergers:',
      mergersText:
        'Connecting 2+ chains absorbs smaller chain(s) into the largest. Majority and minority bonuses (10× and 5× share price) pay out first; holders may then trade 2:1, sell, or hold defunct shares.',
      safeLabel: 'Safe Chains:',
      safeText:
        'Chains with 11 or more tiles are safe and can never be merged into another chain. Tiles that would merge two safe chains are dead and may be swapped.',
      endingLabel: 'Ending the Game:',
      endingText:
        'When any chain reaches 41 tiles, or all active chains are safe, the active player may declare game end. Active chains pay final bonuses and liquidate all shares.',
      colChainSize: 'Chain Size',
      colTier1: 'Tier 1 (T/L)',
      colTier2: 'Tier 2 (A/W/F)',
      colTier3: 'Tier 3 (I/C)',
      colBonuses: '1st / 2nd (T1–T3)',
      bonusRule: '10× / 5× share price',
      aiSectionTitle: 'How the 4 AI Levels Are Programmed',
      aiSectionIntro:
        'Landlord and Developer use hand-crafted scoring rules. Mogul runs the earlier v1 neural network directly for fast play, while Tycoon pairs the latest neural network with live lookahead search.',
      aiKinds: {
        casual: 'Rule-based · Relaxed',
        balanced: 'Rule-based · Strong',
        sharp: 'Neural network v1 · Direct',
        neural: 'Neural network + Search',
      },
      aiDescriptions: {
        casual:
          'Scores tiles and stock purchases with simple rules plus small deterministic variations so it makes occasional suboptimal plays. It prefers founding chains over plain tiles, picks which chain to found by rotating on the turn number, keeps no cash reserve, and calls game end after turn 18 once allowed.',
        balanced:
          'Our strongest rule-based bot with tight equity and merger discipline. It weights existing shareholdings heavily when placing tiles, avoids expanding or triggering mergers in chains it does not own, keeps a $400 cash reserve early in the game, buys selectively to defend leads in larger chains, and times 2:1 merger trades for high-value survivors.',
        sharp:
          'Runs the earlier v1 self-taught neural network (MLP) trained through reinforcement learning (PPO) over millions of self-play games—without live lookahead search—making it fast and noticeably stronger than Developer while remaining beatable. Falls back to Developer if no v1 model file is loaded.',
        neuralWithCount:
          'Our strongest self-taught neural network trained through reinforcement learning (PPO) over {count} self-play games—without hand-coded strategy rules. During a match, it also runs live determinized lookahead search, sampling possible hidden opponent hands and future draws to evaluate its top candidate moves before acting.',
        neuralFallback:
          'Our strongest self-taught neural network trained through reinforcement learning (PPO) over millions of self-play games—without hand-coded strategy rules. During a match, it pairs the network with live lookahead search to evaluate top candidate moves before acting. If no model file is loaded, it falls back to Developer.',
      },
    },
    pause: {
      roomMenu: 'Room Menu',
      matchPaused: 'Match Paused',
      inviteLabel: 'Invite',
      seedLabel: 'Seed',
      copyInviteAria: 'Copy invite link',
      resume: 'Resume',
      startRematch: 'Start Rematch',
      restartMatch: 'Restart Match',
      leaveRoom: 'Leave Room',
      backToTitle: 'Back to Title',
    },
    gameOver: {
      reasonChain41: 'A hotel chain reached 41 tiles',
      reasonAllSafe: 'All active hotel chains became safe',
      reasonExhausted: 'All tiles were exhausted',
      turnLabel: (turn) => `Turn ${turn}`,
      victory: 'Victory!',
      playerWins: (name) => `${name} Wins`,
      yourPlace: 'Your Place',
      finalCash: 'Final Cash',
      personalBest: 'Personal Best',
      colPlayer: 'Player',
      colCash: 'Cash',
      colBonuses: 'Bonuses',
      colShares: 'Shares',
      colTotal: 'Total',
      titleScreen: 'Title Screen',
      viewBoard: 'View Board',
      closeAria: 'Dismiss results and view board',
      playRematch: 'Play Rematch',
      playAgain: 'Play Again',
      waitingHost: 'Waiting for host to start rematch',
    },
  },
  fr: {
    localeToggleAria: 'Changer la langue entre anglais et français',
    difficultyLabels: {
      casual: 'Propriétaire',
      balanced: 'Promoteur',
      sharp: 'Magnat',
      neural: 'Tycoon',
    },
    difficultyTooltips: {
      casual: 'Bot à règles souples qui commet parfois des coups imparfaits',
      balanced: 'Bot à règles avancé axé sur les parts, les réserves et les fusions',
      sharp: 'IA neuronale v1 autodidacte · Politique rapide sans recherche',
      neural: 'IA neuronale autodidacte · Entraînée sur des millions de parties',
    },
    shortChainNames: {
      tower: 'Tower',
      luxor: 'Luxor',
      american: 'Amer.',
      worldwide: 'World',
      festival: 'Fest.',
      imperial: 'Imp.',
      continental: 'Cont.',
    },
    rankLabels: {
      '1st': '1er',
      '2nd': '2e',
      T1: '1er éq.',
      T2: '2e éq.',
    },
    common: {
      ai: 'IA',
      human: 'Humain',
      mixed: 'Mixte',
      you: 'Vous',
      friend: 'Ami',
      away: 'Absent',
      turn: 'Tour',
      bag: 'Pioche',
      cash: 'Argent',
      estTotal: 'Total est.',
      safe: 'Sûre',
      tier: 'Cat.',
      size: 'Taille',
      price: 'Prix',
      bank: 'Banque',
      tiles: 'tuiles',
      confirm: 'Confirmer',
      close: 'Fermer',
      hostFallback: 'Hôte',
      guestFallback: 'Invité',
    },
    title: {
      gridLabel: 'GRILLE 12 × 9',
      classicLabel: 'Classique de Sid Sackson',
      rulesButton: 'Règles et tarifs',
      architecturalSubtitle: 'Jeu de stratégie architecturale',
      tagline:
        'Fondez des chaînes d’hôtels, prenez la majorité des actions et tirez profit de fusions stratégiques sur une grille de 12×9.',
      basePrice: (price) => `${price} $ base`,
      wins: 'Victoires',
      bestFinish: 'Meilleur score',
      setupAria: 'Configuration de la partie',
      joinRoomTitle: 'Rejoindre la salle',
      newRoomTitle: 'Nouvelle salle',
      yourNameLabel: 'Votre nom',
      yourNamePlaceholder: 'Vous',
      totalPlayers: 'Nombre de joueurs',
      aiStrength: 'Niveau de l’IA',
      tycoonNoWeightsOption: 'Tycoon (sans modèle)',
      noWeightsWarningBefore: 'Aucun modèle entraîné trouvé dans ',
      noWeightsWarningAfter: ' — Tycoon joue comme Promoteur jusqu’à ce que vous en ajoutiez un.',
      allAiLabel: 'Partie 100 % IA (regarder les bots jouer)',
      mixedArenaLabel: 'Arène mixte (Tycoon vs Magnat vs Promoteur vs Propriétaire)',
      roomSlugLabel: 'Identifiant de salle',
      checking: 'Vérification…',
      playersJoined: (joined, total) => `${joined}/${total} joueurs inscrits`,
      seatsCount: (total) => `${total} places`,
      generateSlugAria: 'Générer un nouvel identifiant de salle',
      copyInviteAria: 'Copier le lien d’invitation',
      gameInProgress: (turn) => `Partie en cours (Tour ${turn})`,
      joinReplacesAi: (count) =>
        `En rejoignant, vous remplacez 1 des ${count} joueurs IA en conservant son argent, ses actions et ses tuiles.`,
      joinSpectatorOnly:
        'Toutes les places sont occupées par des joueurs. Vous pouvez regarder en direct.',
      openSeatsHelp:
        'Les places libres démarrent avec l’IA. Toute personne ouvrant ce lien remplacera automatiquement un joueur IA.',
      joining: 'Connexion…',
      starting: 'Démarrage…',
      joinGame: 'Rejoindre',
      watchLiveMatch: 'Regarder en direct',
      watchAiMatch: 'Regarder le match IA',
      startGame: 'Commencer',
      footerShortcuts: {
        place: 'Cliquer ou touches 1–6 : Placer',
        confirm: 'Entrée : Valider',
        pause: 'Échap : Pause',
        sound: 'M : Son',
      },
    },
    hud: {
      inviteLink: 'Lien d’invitation',
      copied: 'Copié',
      aiSelectLabel: 'IA',
      aiSelectAria: 'Changer le niveau de toutes les IA',
      aiMixedTooltip: 'Les IA ont des niveaux différents — choisissez un niveau pour toutes les régler',
      sharpFallbackSuffix: '(Promoteur)',
      speedFast: 'Vitesse : Rapide',
      speedNormal: 'Vitesse : Normale',
      speedSlow: 'Vitesse : Lente',
      speedLabel: 'Vitesse',
      speedOptionSlow: 'Lente',
      speedOptionNormal: 'Normale',
      speedOptionFast: 'Rapide',
      pauseAi: 'Pause',
      resumeAi: 'Reprendre',
      pausedBadge: 'En pause',
      resultsButton: 'Résultats',
      gameOverBadge: 'Terminé',
      rulesAria: 'Ouvrir les règles et tarifs',
      rulesTitle: 'Règles et tarifs',
      unmuteAria: 'Activer le son (M)',
      muteAria: 'Couper le son (M)',
      menuAria: 'Menu de la salle (Échap)',
      rematchAria: 'Lancer une revanche',
      activityTitle: 'Activité',
      activityAria: 'Activité récente',
    },
    errors: {
      reconnecting: 'Connexion interrompue — reconnexion…',
      startRoom: 'Impossible de créer la salle.',
      invalidSlug: 'Saisissez un identifiant de salle valide.',
      joinRoom: 'Impossible de rejoindre la salle.',
      sendMove: 'Le coup n’a pas pu être envoyé.',
      restartRoom: 'Impossible de relancer la salle.',
      switchSeat: 'Impossible de confier la place à l’IA.',
      changeAiStrength: 'Impossible de changer le niveau de l’IA.',
    },
    board: {
      safeSuffix: ', Sûre',
      tilesLabel: (count, safe) => `${count} tuiles${safe ? ', Sûre' : ''}`,
      unincorporated: 'Bâtiment indépendant',
      placeTile: 'Placer la tuile',
      toFound: ' pour fonder une chaîne',
      toExpand: (chainName) => ` pour agrandir ${chainName}`,
      toMerge: ' pour fusionner des chaînes',
      unplayableDead: ' (tuile morte injouable)',
      temporarilyBlocked: ' (temporairement bloquée)',
    },
    chainPanel: {
      aria: 'Tableau des chaînes d’hôtels',
      heading: 'Chaînes d’hôtels',
      you: 'Vous',
      safeAria: 'Chaîne sûre',
    },
    standings: {
      aria: 'Classement des joueurs',
      heading: 'Joueurs',
      aiStrengthAria: (name) => `Niveau IA de ${name}`,
      turnBadge: 'Tour',
      noShares: 'Aucune action',
      switchToAi: 'Passer à l’IA',
    },
    rack: {
      spectatorAria: 'Mode spectateur',
      watchingAi: 'Match IA en direct — partagez ou rouvrez ce lien pour prendre la place d’une IA.',
      watchingFull: 'Spectateur en direct — toutes les places sont occupées par des humains.',
      yourRackAria: 'Votre chevalet de tuiles',
      yourRack: 'Vos tuiles',
      hints: {
        found: 'Fonder',
        merge: 'Fusion',
        dead: 'Morte',
        hold: 'Att.',
        tile: 'Tuile',
      },
      ariaKey: (idx) => `touche ${idx}`,
      ariaFound: ' — Fonder une chaîne',
      ariaExpand: (name) => ` — Agrandir ${name}`,
      ariaMerge: ' — Déclencher une fusion',
      ariaDead: ' — Tuile morte injouable',
      ariaBlocked: ' — Temporairement injouable',
      noTilesLeft: 'Plus aucune tuile en main',
      swapDead: (count) => `Échanger ${count} morte${count > 1 ? 's' : ''}`,
      skipToBuy: 'Passer à l’achat',
    },
    console: {
      waitingHumanMerger: (name) => `En attente de ${name} (choix de fusion)`,
      waitingHumanTurn: (name) => `En attente de ${name} (son tour)`,
      aiTakingTurn: (name) => `${name} (IA) joue son tour`,
      aiTakingTurnWithLevel: (name, level) => `${name} (IA · ${level}) joue son tour`,
      aiPausedTitle: (name, level) =>
        level ? `En pause — ${name} (IA · ${level})` : `En pause — ${name} (IA)`,
      aiPausedHint: 'Match automatisé en pause. Cliquez sur Reprendre pour continuer.',
      calculatingMove: 'Calcul du coup…',
      gameOverVictoryBanner: 'Partie terminée — Victoire !',
      gameOverWinnerBanner: (name) => `Partie terminée — ${name} gagne`,
      viewResults: 'Voir les résultats',
      step1Title: 'Étape 1 — Placer une tuile',
      defaultPlacePrompt:
        'Survolez ou cliquez sur une tuile surlignée sur le plateau ou le chevalet (touches 1–6).',
      previewNormal: (tile) => `${tile} place un bâtiment indépendant sur la grille.`,
      previewFound: (tile) => `${tile} fonde une nouvelle chaîne d’hôtels (+1 action gratuite).`,
      previewGrow: (tile, chainName, current, next, price) =>
        `${tile} agrandit ${chainName} (${current} → ${next} tuiles · ${price} $/action).`,
      previewMerge: (tile, names, isTie) =>
        `${tile} déclenche une fusion entre ${names}${isTie ? ' (égalité — vous choisissez la survivante)' : ''}.`,
      previewDead: (tile, reason) => `${tile} ne peut pas être jouée : ${reason}.`,
      previewBlocked: (tile, reason) => `${tile} est temporairement bloquée : ${reason}.`,
      endGameNow: 'Terminer maintenant',
      foundTitle: 'Choisissez la chaîne à fonder',
      foundSubtitle: 'Vous recevez 1 action gratuite de fondateur si disponible en banque.',
      tiedSurvivorTitle: 'Égalité — Choisissez la chaîne survivante',
      tiedDefunctTitle: 'Choisissez la chaîne absorbée à résoudre en premier',
      tilesAndHold: (tiles, held) => `${tiles} tuiles · Vous détenez ${held}`,
      resolveTitle: (defunctName) => `Gérer vos actions ${defunctName}`,
      resolveSubtitle: (owned, defunctName, price, survivorName, bankShares) =>
        `Vous détenez ${owned} actions ${defunctName} (${price} $ chacune). Survivante : ${survivorName} (${bankShares} en banque).`,
      bonusPaid: 'Prime versée :',
      tradeLabel: 'Échanger 2 → 1',
      tradeFewerAria: 'Échanger moins d’actions',
      tradeMoreAria: 'Échanger plus d’actions',
      sellLabel: 'Vendre',
      sellFewerAria: 'Vendre moins d’actions',
      sellMoreAria: 'Vendre plus d’actions',
      holdLabel: 'Garder :',
      step2Title: (staged, max) => `Étape 2 — Acheter des actions (${staged}/${max})`,
      costAndLeft: (cost, left) => `Coût ${cost} · Reste ${left}`,
      endGame: 'Fin de partie',
      buyAndEnd: 'Acheter et finir',
      skipAndEnd: 'Passer et finir',
      noActiveChains:
        'Aucune chaîne active sur le plateau — terminez votre tour pour piocher une tuile.',
      bankLeft: (count) => `${count} dispo`,
      removeShareAria: (chainName) => `Retirer 1 action ${chainName}`,
      addShareAria: (chainName) => `Ajouter 1 action ${chainName}`,
    },
    rules: {
      title: 'Règles et tarifs',
      closeAria: 'Fermer les règles',
      introBefore1: 'À chaque tour, placez ',
      intro1Tile: '1 tuile',
      introMid: ' de votre chevalet sur la grille 12×9, puis achetez jusqu’à ',
      intro3Shares: '3 actions',
      introEnd: ' de n’importe quelle chaîne active.',
      foundingLabel: 'Fondation :',
      foundingText:
        'Poser une tuile à côté d’un bâtiment indépendant crée une nouvelle chaîne et offre 1 action gratuite de fondateur.',
      mergersLabel: 'Fusions :',
      mergersText:
        'Relier 2 chaînes ou plus fait absorber les plus petites par la plus grande. Les primes majoritaire et minoritaire (10× et 5× le cours) sont d’abord versées ; les actionnaires peuvent ensuite échanger 2:1, vendre ou garder leurs titres.',
      safeLabel: 'Chaînes sûres :',
      safeText:
        'Une chaîne de 11 tuiles ou plus est sûre et ne peut plus être absorbée. Toute tuile qui fusionnerait deux chaînes sûres est morte et peut être échangée.',
      endingLabel: 'Fin de partie :',
      endingText:
        'Dès qu’une chaîne atteint 41 tuiles, ou que toutes les chaînes actives sont sûres, le joueur actif peut déclarer la fin de partie. Les chaînes versent les primes finales et toutes les actions sont liquidées.',
      colChainSize: 'Taille',
      colTier1: 'Cat. 1 (T/L)',
      colTier2: 'Cat. 2 (A/W/F)',
      colTier3: 'Cat. 3 (I/C)',
      colBonuses: '1er / 2e (C1–C3)',
      bonusRule: '10× / 5× le cours',
      aiSectionTitle: 'Fonctionnement des 4 niveaux d’IA',
      aiSectionIntro:
        'Propriétaire et Promoteur reposent sur des règles de calcul écrites à la main. Magnat utilise directement le réseau neuronal v1 pour jouer rapidement, tandis que Tycoon combine le dernier réseau neuronal à une recherche anticipée en direct.',
      aiKinds: {
        casual: 'À règles · Détendu',
        balanced: 'À règles · Avancé',
        sharp: 'Réseau neuronal v1 · Direct',
        neural: 'Réseau de neurones + Recherche',
      },
      aiDescriptions: {
        casual:
          'Évalue les tuiles et les achats avec des règles simples agrémentées de petites variations déterministes, ce qui entraîne parfois des coups imparfaits. Il préfère fonder des chaînes plutôt que poser des tuiles neutres, choisit la chaîne selon le numéro du tour, ne garde pas de réserve de trésorerie et déclare la fin de partie après le tour 18 dès que possible.',
        balanced:
          'Notre meilleur bot à règles avec une gestion stricte du capital et des fusions. Il accorde plus de poids à ses actions en posant les tuiles, évite d’agrandir ou de fusionner des chaînes qu’il ne possède pas, garde une réserve de 400 $ en début de partie, achète pour défendre ses avances sur les grandes chaînes et optimise les échanges 2:1 vers les chaînes chères.',
        sharp:
          'Exécute le précédent réseau neuronal autodidacte v1 (MLP) entraîné par apprentissage par renforcement (PPO) sur des millions de parties, sans recherche anticipée, ce qui le rend rapide et nettement plus fort que Promoteur tout en restant abordable. Se rabat sur Promoteur sans fichier v1.',
        neuralWithCount:
          'Notre meilleur réseau de neurones autodidacte entraîné par apprentissage par renforcement (PPO) sur {count} de parties contre lui-même, sans règles stratégiques écrites à la main. Pendant une partie, il effectue aussi une recherche anticipée en simulant des mains adverses et des tirages possibles afin d’évaluer ses meilleurs coups candidats avant de jouer.',
        neuralFallback:
          'Notre meilleur réseau de neurones autodidacte entraîné par apprentissage par renforcement (PPO) sur des millions de parties contre lui-même, sans règles stratégiques écrites à la main. Pendant une partie, il combine le réseau à une recherche anticipée pour évaluer ses meilleurs coups candidats. Sans fichier de modèle chargé, il se rabat sur le niveau Promoteur.',
      },
    },
    pause: {
      roomMenu: 'Menu de la salle',
      matchPaused: 'Partie en pause',
      inviteLabel: 'Invitation',
      seedLabel: 'Graine',
      copyInviteAria: 'Copier le lien d’invitation',
      resume: 'Reprendre',
      startRematch: 'Lancer une revanche',
      restartMatch: 'Recommencer',
      leaveRoom: 'Quitter la salle',
      backToTitle: 'Retour à l’accueil',
    },
    gameOver: {
      reasonChain41: 'Une chaîne d’hôtels a atteint 41 tuiles',
      reasonAllSafe: 'Toutes les chaînes actives sont devenues sûres',
      reasonExhausted: 'Toutes les tuiles ont été jouées',
      turnLabel: (turn) => `Tour ${turn}`,
      victory: 'Victoire !',
      playerWins: (name) => `${name} gagne`,
      yourPlace: 'Votre place',
      finalCash: 'Total final',
      personalBest: 'Record personnel',
      colPlayer: 'Joueur',
      colCash: 'Argent',
      colBonuses: 'Primes',
      colShares: 'Actions',
      colTotal: 'Total',
      titleScreen: 'Accueil',
      viewBoard: 'Voir le plateau',
      closeAria: 'Fermer et voir le plateau',
      playRematch: 'Revanche',
      playAgain: 'Rejouer',
      waitingHost: 'En attente de l’hôte pour la revanche',
    },
  },
};
