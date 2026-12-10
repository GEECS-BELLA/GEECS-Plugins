import { readFile } from 'node:fs/promises';
import { pathToFileURL } from 'node:url';
import { checkDocuments } from './documents.mjs';

export async function loadDocuments(screenPath) {
  const fixturePath = screenPath.replace(/\.screen\.json$/, '.fixtures.json');
  const screen = JSON.parse(await readFile(screenPath, 'utf8'));
  const fixtures = JSON.parse(await readFile(fixturePath, 'utf8'));
  checkDocuments(screen, fixtures);
  return { screen, fixtures };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [path, ...extra] = process.argv.slice(2);
  try {
    if (extra.length || !path?.endsWith('.screen.json')) throw new Error('Usage: pnpm check <file.screen.json>');
    await loadDocuments(path);
    console.log('Valid screen and fixtures:', path);
  } catch (err) {
    console.error(err.message);
    process.exitCode = 1;
  }
}
