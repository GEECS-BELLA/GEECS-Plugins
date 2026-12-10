import { outcomes } from './outcomes.mjs';
import { validate } from '@slaclab/canopy-screen-ir';

// The offline authoring subset. A new renderer is enabled
// here only when the authoring path supports it.
const propsByType = {
  'geecs-readout': ['pv', 'label', 'fontSize', 'foregroundColor', 'labels'],
  'geecs-command': ['target', 'readback', 'value', 'label', 'tone'],
  'geecs-set': ['target', 'readback', 'min', 'max', 'label', 'presets'],
  'geecs-scaled-path': ['pv', 'visibleWhen', 'knownWhen', 'label', 'points', 'lineColor', 'lineWidth'],
  'absolute-canvas': ['backgroundColor'],
  'text-label': ['text', 'fontSize', 'foregroundColor'],
  rectangle: ['fill', 'fillColor', 'lineColor', 'lineWidth', 'cornerRadius'],
  'pv-label': ['pv', 'fontSize'],
};
const geometry = new Set(['x', 'y', 'width', 'height']);

// Flat fixture arrays from the initial authoring kit are still valid.
export function expandFixtures(document) {
  if (Array.isArray(document)) return document;
  if (!Array.isArray(document?.cases) || !document.cases.length) throw new Error('Expected one or more fixture cases');
  return document.cases.map(item => ({
    targets: document.targets, ...item, channels: { ...document.channels, ...item.channels },
  }));
}

export function checkDocuments(screen, fixtures) {
  const errors = validate(screen);
  if (errors.length) throw new Error(errors.join('\n'));
  if (screen.schemaVersion !== '1.0' || screen.kind !== 'screen' || screen.macros.length) {
    throw new Error('Expected a Screen IR 1.0 screen without macros');
  }
  const addresses = new Set();
  const commands = new Set();
  const formulas = new Set();
  for (const formula of screen.formulas ?? []) {
    if (formulas.has(formula.name) || (formula.kind ?? 'scalar') !== 'scalar') {
      throw new Error('Expected a unique scalar formula: ' + formula.name);
    }
    formulas.add(formula.name);
    for (const address of Object.values(formula.bindings)) addresses.add(address);
  }
  const ids = new Set();
  function visit(node) {
    if (ids.has(node.id)) throw new Error('Duplicate widget id: ' + node.id);
    ids.add(node.id);
    if (!Object.hasOwn(propsByType, node.type)) throw new Error('Unsupported preview widget: ' + node.type);
    for (const key of Object.keys(node.props)) {
      if (!propsByType[node.type].includes(key)) throw new Error(node.id + ': unsupported property ' + key);
    }
    if (node.type === 'geecs-set' && node.props.presets !== undefined &&
        !(Array.isArray(node.props.presets) && node.props.presets.every(Number.isFinite))) {
      throw new Error(node.id + ': expected numeric draft presets');
    }
    if (node.actions?.length) throw new Error(node.id + ': actions are unsupported');
    if (['pv-label', 'geecs-readout', 'geecs-scaled-path'].includes(node.type)) addresses.add(node.props.pv);
    if (node.props.visibleWhen) addresses.add(node.props.visibleWhen);
    if (node.props.knownWhen) addresses.add(node.props.knownWhen);
    if (['geecs-set', 'geecs-command'].includes(node.type)) {
      if (node.type === 'geecs-set' || node.props.readback !== undefined) addresses.add(node.props.readback);
      commands.add(node.props.target);
      if (!/^geecs:\/\/[^/]+\/[^/]+(?:\/[^/]+)?$/.test(node.props.target) ||
          (node.type === 'geecs-command' && !Number.isFinite(node.props.value))) {
        throw new Error(node.id + ': expected a logical target and explicit command value');
      }
    }
    if (node.type === 'geecs-scaled-path' && !(Array.isArray(node.props.points) &&
        node.props.points.length >= 2 && node.props.points.every(point =>
          Array.isArray(point) && point.length === 3 && point.every(Number.isFinite)))) {
      throw new Error(node.id + ': expected [x, y, scale] path vertices');
    }
    for (const rule of node.rules ?? []) {
      if (!geometry.has(rule.targetProperty) || !formulas.has(rule.formula)) {
        throw new Error(node.id + ': expected a geometry rule with a named formula');
      }
    }
    for (const child of node.children ?? []) visit(child);
  }
  visit(screen.root);
  const declaredTargets = fixtures?.targets;
  fixtures = expandFixtures(fixtures);
  if (!Array.isArray(fixtures) || !fixtures.length) throw new Error('Expected one or more fixtures');
  const names = new Set();
  for (const fixture of fixtures) {
    if (names.has(fixture.name)) throw new Error('Duplicate fixture name: ' + fixture.name);
    names.add(fixture.name);
    if (fixture.outcome !== undefined && !Object.hasOwn(outcomes, fixture.outcome)) {
      throw new Error('Unsupported fixture outcome: ' + fixture.outcome);
    }
    if (fixture.reason !== undefined && typeof fixture.reason !== 'string') throw new Error('Expected fixture reason text');
    if (fixture.targets !== undefined && !(Array.isArray(fixture.targets) &&
        fixture.targets.every(target => typeof target === 'string'))) throw new Error('Expected fixture target list');
    if (fixture.drawingAvailable !== undefined && typeof fixture.drawingAvailable !== 'boolean') throw new Error('Invalid drawing state');
    if (!fixture.name || !fixture.channels) throw new Error('Fixture needs a name and channels');
    for (const address of addresses) {
      const sample = fixture.channels[address];
      if (!sample || ![undefined, 'live', 'stale', 'unknown'].includes(sample.state) || !Number.isFinite(sample.value) || typeof sample.units !== 'string' ||
          !Number.isInteger(sample.precision) || sample.precision < 0 || sample.precision > 15) {
        throw new Error(fixture.name + ': missing or invalid numeric fixture for ' + address);
      }
    }
  }
  // Legacy flat arrays declare availability per case. A document with a base
  // target list may withhold any of those targets in an individual case.
  const catalog = new Set(declaredTargets ?? fixtures.flatMap(item => item.targets ?? []));
  for (const target of commands) {
    if (!catalog.has(target)) throw new Error('No fixture declares command target ' + target);
  }
  for (const fixture of fixtures) {
    if (fixture.targets?.some(target => !catalog.has(target))) throw new Error('Undeclared target in ' + fixture.name);
  }
}
