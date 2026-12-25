import { Difficulty } from '../game/types';
import { formatCurrency, getLocalizedDifficultyLabel, Locale } from './translations';

const ENGLISH_TO_DIFFICULTY: Record<string, Difficulty> = {
  Landlord: 'casual',
  Developer: 'balanced',
  Mogul: 'sharp',
  Tycoon: 'neural',
  // Legacy names kept for previously recorded log entries
  Casual: 'casual',
  Balanced: 'balanced',
  Sharp: 'sharp',
};

const RANK_MAP_FR: Record<string, string> = {
  '1st+2nd': '1er+2e',
  'T-1st': '1er éq.',
  'T-2nd': '2e éq.',
  '1st': '1er',
  '2nd': '2e',
};

function parseUsd(raw: string): number {
  return Number(raw.replace(/,/g, ''));
}

function localizeDifficultyName(raw: string, locale: Locale): string {
  const key = ENGLISH_TO_DIFFICULTY[raw];
  return key ? getLocalizedDifficultyLabel(key, locale) : raw;
}

export function translateTileReason(reason: string, locale: Locale): string {
  if (locale === 'en') return reason;

  const safeMatch = reason.match(/^Would merge two safe chains \((.+)\)$/);
  if (safeMatch) {
    return `Fusionnerait deux chaînes sûres (${safeMatch[1]})`;
  }
  if (reason === 'All 7 hotel chains are currently on the board') {
    return 'Les 7 chaînes d’hôtels sont déjà sur le plateau';
  }
  return reason;
}

export function translateLogMessage(message: string, locale: Locale): string {
  if (locale === 'en' || !message) return message;

  // Turn order drawn: ... . Winner opens.
  let m = message.match(/^Turn order drawn: (.+)\. (.+) opens\.$/);
  if (m) {
    return `Ordre de jeu tiré : ${m[1]}. ${m[2]} commence.`;
  }

  // Rematch started. Winner opens.
  m = message.match(/^Rematch started\. (.+) opens\.$/);
  if (m) {
    return `Revanche lancée. ${m[1]} commence.`;
  }

  // Room seat management messages
  m = message.match(/^(.+) joined the table \(replacing (.+)\)\.$/);
  if (m) {
    return `${m[1]} a rejoint la table (à la place de ${m[2]}).`;
  }

  m = message.match(/^(.+) \(AI\) took over (.+)'s seat\.$/);
  if (m) {
    return `${m[1]} (IA) a repris la place de ${m[2]}.`;
  }

  m = message.match(/^(.+) switched to AI · (.+)\.$/);
  if (m) {
    return `${m[1]} est passé à IA · ${localizeDifficultyName(m[2], locale)}.`;
  }

  m = message.match(/^AI strength changed to (.+)\.$/);
  if (m) {
    return `Niveau IA changé en ${localizeDifficultyName(m[1], locale)}.`;
  }

  // Game ended
  m = message.match(/^Game ended\. (.+) wins with \$([\d,]+)!$/);
  if (m) {
    return `Partie terminée. ${m[1]} gagne avec ${formatCurrency(parseUsd(m[2]), locale)} !`;
  }

  // Dead tile discard
  m = message.match(/^(.+) discarded (\d+) dead tiles? \((.+)\)\.$/);
  if (m) {
    const count = Number(m[2]);
    const noun = count > 1 ? 'tuiles mortes' : 'tuile morte';
    return `${m[1]} a défaussé ${count} ${noun} (${m[3]}).`;
  }

  // Skip placement
  m = message.match(/^(.+) had no playable tiles and skipped placement\.$/);
  if (m) {
    return `${m[1]} n’avait aucune tuile jouable et a passé la pose.`;
  }

  // Triggered tied merger
  m = message.match(/^(.+) triggered a tied merger at ([0-9]+[A-I])\. Choosing survivor…$/);
  if (m) {
    return `${m[1]} a déclenché une fusion à égalité en ${m[2]}. Choix de la survivante…`;
  }

  // Placed to found a new chain
  m = message.match(/^(.+) placed ([0-9]+[A-I]) to found a new chain\.$/);
  if (m) {
    return `${m[1]} a posé ${m[2]} pour fonder une chaîne.`;
  }

  // Simple place
  m = message.match(/^(.+) placed ([0-9]+[A-I])\.$/);
  if (m) {
    return `${m[1]} a posé ${m[2]}.`;
  }

  // Expanded chain
  m = message.match(/^(.+) expanded (.+) to (\d+) tiles \(([0-9]+[A-I])\)\.$/);
  if (m) {
    return `${m[1]} a agrandi ${m[2]} à ${m[3]} tuiles (${m[4]}).`;
  }

  // Founded chain
  m = message.match(/^(.+) founded (.+?)(?: \(\+1 founder share\))?\.$/);
  if (m) {
    const hasBonus = message.includes('(+1 founder share)');
    return `${m[1]} a fondé ${m[2]}${hasBonus ? ' (+1 action gratuite)' : ''}.`;
  }

  // Chain had no shareholders
  m = message.match(/^(.+) had no shareholders\.$/);
  if (m) {
    return `${m[1]} n’avait aucun actionnaire.`;
  }

  // Chain bonuses payout
  m = message.match(/^(.+) bonuses: (.+)$/);
  if (m) {
    const parts = m[2].split(' · ').map((part) => {
      const pm = part.match(/^(.+) \+\$([\d,]+) \((.+)\)$/);
      if (!pm) return part;
      const rankFr = RANK_MAP_FR[pm[3]] ?? pm[3];
      return `${pm[1]} +${formatCurrency(parseUsd(pm[2]), locale)} (${rankFr})`;
    });
    return `Primes ${m[1]} : ${parts.join(' · ')}`;
  }

  // Simple defunct absorbed into survivor
  m = message.match(/^([A-Za-z]+) merged into ([A-Za-z]+)\.$/);
  if (m) {
    return `${m[1]} a été absorbée par ${m[2]}.`;
  }

  // Player triggered merger
  m = message.match(/^(.+) merged (.+) into (.+) at ([0-9]+[A-I])\.$/);
  if (m) {
    return `${m[1]} a fusionné ${m[2]} dans ${m[3]} en ${m[4]}.`;
  }

  // Bought shares
  m = message.match(/^(.+) bought (.+) \(\$([\d,]+)\)\.$/);
  if (m) {
    return `${m[1]} a acheté ${m[2]} (${formatCurrency(parseUsd(m[3]), locale)}).`;
  }

  // Resolved merger shares (traded / sold / held)
  m = message.match(/^(.+?) ((?:traded|sold|held) .+) of ([A-Za-z]+)\.$/);
  if (m) {
    const translatedActions = m[2]
      .split(', ')
      .map((seg) => {
        const tm = seg.match(/^traded (\d+→\d+ .+)$/);
        if (tm) return `a échangé ${tm[1]}`;
        const sm = seg.match(/^sold (\d+) \(\+\$([\d,]+)\)$/);
        if (sm) return `a vendu ${sm[1]} (+${formatCurrency(parseUsd(sm[2]), locale)})`;
        const hm = seg.match(/^held (\d+)$/);
        if (hm) return `a gardé ${hm[1]}`;
        return seg;
      })
      .join(', ');
    return `${m[1]} ${translatedActions} de ${m[3]}.`;
  }

  return message;
}
