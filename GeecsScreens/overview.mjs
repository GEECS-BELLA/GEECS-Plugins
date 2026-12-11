const siblingName = /^[a-z0-9]+(?:-[a-z0-9]+)*$/;
const liveName = /^[\p{L}\p{N}_-]+$/u;

export function overviewScreens(overview, namePattern = liveName, { offline = false } = {}) {
  if (typeof overview?.title !== 'string' || !overview.title.trim() || !Array.isArray(overview.elements)) throw new Error('Expected an overview title and elements');
  const screens = new Set();
  for (const element of overview.elements) {
    const { label, assembly, symbol, group } = element ?? {};
    if (typeof label !== 'string' || !label.trim()) throw new Error('Each overview element needs a label');
    if (assembly !== undefined) {
      if (!offline) throw new Error(label + ': assembly references are offline only');
      if (element.screen !== undefined || typeof assembly !== 'string' || !siblingName.test(assembly)) {
        throw new Error(label + ': expected one sibling assembly name');
      }
    }
    const screen = assembly ?? element.screen;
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


export function offlineOverview(document) {
  const names = overviewScreens(document, siblingName, { offline: true });
  const assemblies = new Set();
  const elements = document.elements.map(element => {
    if (!element.assembly) return element;
    const { assembly, ...station } = element;
    assemblies.add(assembly);
    return { ...station, screen: assembly };
  });
  return { overview: { ...document, elements }, names, assemblies };
}

export function validateAssembly(name, document) {
  const { title, components } = document ?? {};
  if (typeof title !== 'string' || !title.trim() || !Array.isArray(components) || !components.length ||
      components.some(id => typeof id !== 'string' || !siblingName.test(id)) ||
      new Set(components).size !== components.length) {
    throw new Error(name + ': expected an assembly title and a nonempty list of unique sibling screen names');
  }
  return { title, components };
}
