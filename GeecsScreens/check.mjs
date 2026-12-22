import { parseOverview, validateAssembly } from './overview.mjs';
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
  const { overview, names, assemblies } = parseOverview(JSON.parse(await readFile(path, 'utf8')), { offline: true });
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
    const manifest = JSON.parse(await readFile(sibling(name, '.assembly.json'), 'utf8'));
    const { title, components } = validateAssembly(name, manifest, { offline: true });
    components.forEach(registerScreen);
    watch([...files]);
    const children = [];
    for (const id of components) children.push({ id, ...await panel(id) });
    panels[name] = { title, components: children };
  }
  const cameras = new Set(overview.elements.map(e => e.camera).filter(Boolean));
  function hasCompanionCamera(node) {
    return (node.type === 'geecs-frame-viewer' && cameras.has(node.props.camera)) ||
      node.children?.some(hasCompanionCamera);
  }
  if (cameras.size) {
    for (const element of overview.elements.filter(e => e.screen && e.camera !== false)) {
      const visible = element.group ? overview.elements.filter(e => e.group === element.group) : [element];
      for (const member of visible) {
        const panel = panels[member.screen];
        if ((panel.components ?? [panel]).some(p => hasCompanionCamera(p.screen.root))) {
          throw new Error(element.label + ': set camera to false to avoid opening a second viewer for the same camera');
        }
      }
    }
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
