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

const siblingName = /^[a-z0-9]+(?:-[a-z0-9]+)*$/;

export async function loadOverview(path, watch = () => {}) {
  const overview = JSON.parse(await readFile(path, 'utf8'));
  const assemblies = new Set();
  // The rail only needs a selection ID; document resolution stays offline.
  for (const element of overview.elements ?? []) {
    if (!Object.hasOwn(element, 'assembly')) continue;
    if (Object.hasOwn(element, 'screen') || typeof element.assembly !== 'string' ||
        !siblingName.test(element.assembly)) throw new Error('Expected one sibling assembly name');
    assemblies.add(element.assembly);
    element.screen = element.assembly;
  }
  const names = overviewScreens(overview, siblingName);
  const files = new Set([path]);
  const leaves = new Map();
  function sibling(name, suffix) {
    const file = join(dirname(path), name + suffix);
    files.add(file);
    return file;
  }
  function registerScreen(name) {
    const file = sibling(name, '.screen.json');
    sibling(name, '.fixtures.json');
    return file;
  }
  for (const name of names) {
    if (assemblies.has(name)) sibling(name, '.assembly.json');
    else registerScreen(name);
  }
  watch([...files]);
  async function panel(name) {
    if (!leaves.has(name)) {
      const { screen, fixtures } = await loadDocuments(registerScreen(name));
      leaves.set(name, { screen, fixtures: expandFixtures(fixtures) });
    }
    return leaves.get(name);
  }
  const panels = Object.create(null);
  for (const name of names) {
    if (!assemblies.has(name)) {
      panels[name] = await panel(name);
      continue;
    }
    const { title, components } = JSON.parse(await readFile(sibling(name, '.assembly.json'), 'utf8'));
    if (typeof title !== 'string' || !title.trim() || !Array.isArray(components) || !components.length ||
        components.some(id => typeof id !== 'string' || !siblingName.test(id)) ||
        new Set(components).size !== components.length) {
      throw new Error(name + ': expected an assembly title and a nonempty list of unique sibling screen names');
    }
    components.forEach(registerScreen);
    watch([...files]);
    const children = [];
    for (const id of components) children.push({ id, ...await panel(id) });
    panels[name] = { title, components: children };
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
