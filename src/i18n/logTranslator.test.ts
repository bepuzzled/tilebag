import assert from 'node:assert/strict';
import test from 'node:test';
import { translateLogMessage, translateTileReason } from './logTranslator';

test('translateLogMessage translates core gameplay activity entries into French', () => {
  assert.equal(
    translateLogMessage('Nadia Chen bought 3 Tower ($900).', 'fr'),
    'Nadia Chen a acheté 3 Tower ($900).'
  );
  assert.equal(
    translateLogMessage('Clara Vance bought 1 Imperial, 2 Luxor ($1,500).', 'fr'),
    'Clara Vance a acheté 1 Imperial, 2 Luxor ($1\u202f500).'
  );
  assert.equal(
    translateLogMessage('Arthur Sterling placed 7C to found a new chain.', 'fr'),
    'Arthur Sterling a posé 7C pour fonder une chaîne.'
  );
  assert.equal(
    translateLogMessage('Arthur Sterling founded Imperial (+1 founder share).', 'fr'),
    'Arthur Sterling a fondé Imperial (+1 action gratuite).'
  );
  assert.equal(
    translateLogMessage('Nadia Chen expanded Tower to 5 tiles (4D).', 'fr'),
    'Nadia Chen a agrandi Tower à 5 tuiles (4D).'
  );
  assert.equal(
    translateLogMessage('Tower merged into Imperial.', 'fr'),
    'Tower a été absorbée par Imperial.'
  );
  assert.equal(
    translateLogMessage('Clara Vance merged Tower into Imperial at 5E.', 'fr'),
    'Clara Vance a fusionné Tower dans Imperial en 5E.'
  );
  assert.equal(
    translateLogMessage('Tower bonuses: Clara Vance +$6,000 (1st) · Nadia Chen +$3,000 (2nd)', 'fr'),
    'Primes Tower : Clara Vance +$6\u202f000 (1er) · Nadia Chen +$3\u202f000 (2e)'
  );
  assert.equal(
    translateLogMessage('Nadia Chen traded 2→1 Imperial, sold 1 (+$400), held 1 of Tower.', 'fr'),
    'Nadia Chen a échangé 2→1 Imperial, a vendu 1 (+$400), a gardé 1 de Tower.'
  );
  assert.equal(
    translateLogMessage('Clara Vance switched to AI · Mogul.', 'fr'),
    'Clara Vance est passé à IA · Magnat.'
  );
  assert.equal(
    translateLogMessage('Clara Vance switched to AI · Sharp.', 'fr'),
    'Clara Vance est passé à IA · Magnat.'
  );
  assert.equal(
    translateLogMessage('AI strength changed to Developer.', 'fr'),
    'Niveau IA changé en Promoteur.'
  );
  assert.equal(
    translateLogMessage('Game ended. Clara Vance wins with $53,300!', 'fr'),
    'Partie terminée. Clara Vance gagne avec $53\u202f300 !'
  );
  assert.equal(
    translateLogMessage('Nadia Chen discarded 2 dead tiles (4A, 8H).', 'fr'),
    'Nadia Chen a défaussé 2 tuiles mortes (4A, 8H).'
  );
  // English passthrough
  assert.equal(
    translateLogMessage('Nadia Chen bought 3 Tower ($900).', 'en'),
    'Nadia Chen bought 3 Tower ($900).'
  );
});

test('translateTileReason translates dead and blocked reasons into French', () => {
  assert.equal(
    translateTileReason('Would merge two safe chains (Tower & Imperial)', 'fr'),
    'Fusionnerait deux chaînes sûres (Tower & Imperial)'
  );
  assert.equal(
    translateTileReason('All 7 hotel chains are currently on the board', 'fr'),
    'Les 7 chaînes d’hôtels sont déjà sur le plateau'
  );
});
