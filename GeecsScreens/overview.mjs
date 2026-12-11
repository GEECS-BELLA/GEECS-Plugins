export function overviewScreens(overview, namePattern = /^[\p{L}\p{N}_-]+$/u) {
  if (typeof overview?.title !== 'string' || !overview.title.trim() || !Array.isArray(overview.elements)) throw new Error('Expected an overview title and elements');
  const screens = new Set();
  for (const { label, screen, symbol, group } of overview.elements) {
    if (typeof label !== 'string' || !label.trim()) throw new Error('Each overview element needs a label');
    if (symbol !== undefined && typeof symbol !== 'string') throw new Error('Expected a text symbol for ' + label);
    if (group !== undefined && (!screen || typeof group !== 'string' || !group.trim())) throw new Error('Expected a group name and screen for ' + label);
    if (screen === undefined) continue;
    if (typeof screen !== 'string' || !namePattern.test(screen) || screens.has(screen)) {
      throw new Error('Expected a unique sibling screen name: ' + screen);
    }
    screens.add(screen);
  }
  if (typeof overview.initial !== 'string' || !screens.has(overview.initial)) throw new Error('Expected an initial panel listed in the overview');
  return screens;
}
