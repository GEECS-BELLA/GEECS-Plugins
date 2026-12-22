import { fileURLToPath } from 'node:url';
import { loadDocuments } from '../check.mjs';
import { expandFixtures } from '../documents.mjs';

export async function openExample(page, name, folder = '../examples/') {
  const path = fileURLToPath(new URL(folder + name + '.screen.json', import.meta.url));
  const { screen, fixtures } = await loadDocuments(path);
  const cases = expandFixtures(fixtures);
  await page.route('**/preview-documents.json', route => route.fulfill({ json: { screen, fixtures: cases } }));
  await page.goto('/');
  return cases;
}
