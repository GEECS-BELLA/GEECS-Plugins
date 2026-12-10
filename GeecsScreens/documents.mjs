import { validate } from '@slaclab/canopy-screen-ir';

// The drawing and readback slice of the pilot. A new renderer is enabled
// here only when the authoring path supports it.
const propsByType = {
  'absolute-canvas': ['backgroundColor'],
  'text-label': ['text', 'fontSize', 'foregroundColor'],
  rectangle: ['fill', 'fillColor', 'lineColor', 'lineWidth', 'cornerRadius'],
  'pv-label': ['pv', 'fontSize'],
};
const geometry = new Set(['x', 'y', 'width', 'height']);

export function checkDocuments(screen, fixtures) {
  const errors = validate(screen);
  if (errors.length) throw new Error(errors.join('\n'));
  if (screen.schemaVersion !== '1.0' || screen.kind !== 'screen' || screen.macros.length) {
    throw new Error('Expected a Screen IR 1.0 screen without macros');
  }
  const addresses = new Set();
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
    if (node.type === 'pv-label') addresses.add(node.props.pv);
    for (const rule of node.rules ?? []) {
      if (!geometry.has(rule.targetProperty) || !formulas.has(rule.formula)) {
        throw new Error(node.id + ': expected a geometry rule with a named formula');
      }
    }
    for (const child of node.children ?? []) visit(child);
  }
  visit(screen.root);
  if (!Array.isArray(fixtures) || !fixtures.length) throw new Error('Expected one or more fixtures');
  for (const fixture of fixtures) {
    if (!fixture.name || !fixture.channels) throw new Error('Fixture needs a name and channels');
    for (const address of addresses) {
      const sample = fixture.channels[address];
      if (!sample || !Number.isFinite(sample.value) || typeof sample.units !== 'string' ||
          !Number.isInteger(sample.precision) || sample.precision < 0 || sample.precision > 15) {
        throw new Error(fixture.name + ': missing or invalid numeric fixture for ' + address);
      }
    }
  }
}
