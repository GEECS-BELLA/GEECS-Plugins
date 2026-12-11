import { readFile } from 'node:fs/promises';
import { pathToFileURL } from 'node:url';
import { dirname, join } from 'node:path';
import { checkDocuments, expandFixtures } from './documents.mjs';

export async function loadDocuments(screenPath) {
  const fixturePath = screenPath.replace(/\.screen\.json$/, '.fixtures.json');
  const screen = JSON.parse(await readFile(screenPath, 'utf8'));
  const fixtures = JSON.parse(await readFile(fixturePath, 'utf8'));
  checkDocuments(screen, fixtures);
  return { screen, fixtures };
}

export async function loadOverview(path, watch = () => {}) {
  const overview = JSON.parse(await readFile(path, 'utf8'));
  if (typeof overview?.title !== 'string' || !overview.title.trim() || !Array.isArray(overview.elements)) throw new Error('Expected an overview title and elements');
  const panels = Object.create(null);
  const bases = new Map();
  for (const { label, screen, symbol, group } of overview.elements) {
    if (typeof label !== 'string' || !label.trim()) throw new Error('Each overview element needs a label');
    if (symbol !== undefined && typeof symbol !== 'string') throw new Error('Expected a text symbol for ' + label);
    if (group !== undefined && (!screen || typeof group !== 'string' || !group.trim())) throw new Error('Expected a group name and screen for ' + label);
    if (screen === undefined) continue;
    if (typeof screen !== 'string' || !/^[a-z0-9]+(?:-[a-z0-9]+)*$/.test(screen) || bases.has(screen)) {
      throw new Error('Expected a unique sibling screen name: ' + screen);
    }
    bases.set(screen, join(dirname(path), screen));
  }
  if (typeof overview.initial !== 'string' || !bases.has(overview.initial)) throw new Error('Expected an initial panel listed in the overview');
  watch([path, ...Array.from(bases.values()).flatMap(base => [base + '.screen.json', base + '.fixtures.json'])]);
  for (const [screen, base] of bases) {
    const docs = await loadDocuments(base + '.screen.json');
    panels[screen] = { screen: docs.screen, fixtures: expandFixtures(docs.fixtures) };
  }
  return { overview, panels };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [path, ...extra] = process.argv.slice(2);
  try {
    if (extra.length || !path) throw new Error('Expected one screen or overview file');
    if (path.endsWith('.overview.json')) await loadOverview(path);
    else if (path.endsWith('.screen.json')) await loadDocuments(path);
    else throw new Error('Usage: pnpm check <file.screen.json|file.overview.json>');
    console.log('Valid screen and fixtures:', path);
  } catch (err) {
    console.error(err.message);
    process.exitCode = 1;
  }
}
