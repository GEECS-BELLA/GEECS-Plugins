import { overviewScreens } from './overview.mjs';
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
  const panels = Object.create(null);
  const bases = new Map(Array.from(overviewScreens(overview, /^[a-z0-9]+(?:-[a-z0-9]+)*$/), name => [name, join(dirname(path), name)]));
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
