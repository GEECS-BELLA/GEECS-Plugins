import { dirname, join } from 'node:path';
import { readFile } from 'node:fs/promises';
import { loadDocuments } from './check.mjs';
import { expandFixtures } from './documents.mjs';

export async function loadOverview(path) {
  const overview = JSON.parse(await readFile(path, 'utf8'));
  if (typeof overview?.title !== 'string' || !overview.title.trim() || !Array.isArray(overview.elements)) throw new Error('Expected an overview title and elements');
  const panels = Object.create(null);
  const files = [path];
  for (const { label, screen, symbol } of overview.elements) {
    if (typeof label !== 'string' || !label.trim()) throw new Error('Each overview element needs a label');
    if (symbol !== undefined && typeof symbol !== 'string') throw new Error('Expected a text symbol for ' + label);
    if (screen === undefined) continue;
    if (typeof screen !== 'string' || !/^[a-z0-9]+(?:-[a-z0-9]+)*$/.test(screen) || Object.hasOwn(panels, screen)) {
      throw new Error('Expected a unique sibling screen name: ' + screen);
    }
    const base = join(dirname(path), screen);
    const docs = await loadDocuments(base + '.screen.json');
    panels[screen] = { screen: docs.screen, fixtures: expandFixtures(docs.fixtures) };
    files.push(base + '.screen.json', base + '.fixtures.json');
  }
  if (typeof overview.initial !== 'string' || !Object.hasOwn(panels, overview.initial)) throw new Error('Expected an initial panel listed in the overview');
  return { data: { overview, panels }, files };
}
