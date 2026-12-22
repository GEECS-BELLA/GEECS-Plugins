import { outcomes } from './outcomes.mjs';
import { validate } from '@slaclab/canopy-screen-ir';

import { Ajv2020 } from 'ajv/dist/2020.js';
import profile from '../GEECS-Schemas/geecs_schemas/screen_ir/pilot.schema.json' with { type: 'json' };

const validateProfile = new Ajv2020({ strict: false }).compile(profile);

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
  if (!validateProfile(screen)) {
    const [error] = validateProfile.errors;
    throw new Error(error.instancePath + ': ' + error.message);
  }
  const addresses = new Set();
  const commands = new Set();
  const numeric = new Set();
  const formulas = new Map();
  for (const formula of screen.formulas ?? []) {
    if (formulas.has(formula.name) || (formula.kind ?? 'scalar') !== 'scalar') {
      throw new Error('Expected a unique scalar formula: ' + formula.name);
    }
    formulas.set(formula.name, Object.values(formula.bindings));
    for (const address of Object.values(formula.bindings)) { addresses.add(address); numeric.add(address); }
  }
  const top = new Map((screen.root.children ?? []).map(widget => [widget.id, widget.type]));
  const ids = new Set();
  function visit(node) {
    if (ids.has(node.id)) throw new Error('Duplicate widget id: ' + node.id);
    ids.add(node.id);
    if (node.type === 'geecs-select' && (!top.has(node.id) ||
        node.props.shows.some(id => !top.has(id) || top.get(id) === 'geecs-select'))) {
      throw new Error(node.id + ': selection needs top-level detail widgets');
    }
    for (const [key, value] of Object.entries(node.props)) {
      const ref = profile.$defs[node.type].properties[key].$ref;
      if (ref === '#/$defs/read') {
        addresses.add(value);
        if (!['geecs-readout','pv-label','geecs-frame-viewer'].includes(node.type)) numeric.add(value);
      }
      if (ref === '#/$defs/write') commands.add(value);
    }
    for (const rule of node.rules ?? []) {
      const inputs = formulas.get(rule.formula);
      if (!inputs) throw new Error(node.id + ': expected a named scalar formula');
      const sources = new Set(inputs.map(address =>
        address.startsWith('geecs://') ? address.split('/').slice(0, 3).join('/') : address));
      if (sources.size > 1) throw new Error(node.id + ': geometry uses multiple devices');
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
    if (fixture.echo !== undefined) {
      if (!fixture.echo || typeof fixture.echo !== 'object' || Array.isArray(fixture.echo))
        throw new Error('Expected a mapping of simulated targets to readbacks');
      for (const [target, channel] of Object.entries(fixture.echo)) {
        if (!commands.has(target) || !addresses.has(channel) || !Number.isFinite(fixture.channels[channel]?.value))
          throw new Error('Invalid simulated readback for ' + target);
      }
    }
    if (fixture.responses !== undefined && (!fixture.responses || typeof fixture.responses !== 'object' || Array.isArray(fixture.responses)))
      throw new Error('Invalid simulated responses');
    for (const [target, responses] of Object.entries(fixture.responses ?? {})) {
      if (!commands.has(target) || !responses || typeof responses !== 'object' || Array.isArray(responses))
        throw new Error('Invalid simulated command response for ' + target);
      for (const [value, updates] of Object.entries(responses)) {
        if (String(Number(value)) !== value || !Number.isFinite(Number(value)) || !updates || typeof updates !== 'object' ||
            Array.isArray(updates) || !Object.keys(updates).length ||
            Object.entries(updates).some(([pv, result]) => !addresses.has(pv) || !Number.isFinite(result)))
          throw new Error('Invalid simulated readbacks for ' + target);
      }
    }
    for (const address of addresses) {
      const sample = fixture.channels[address];
      if (sample?.majorValue !== undefined && (sample.state !== 'unknown' || !Number.isSafeInteger(sample.majorValue))) {
        throw new Error(fixture.name + ': invalid MAJOR fixture for ' + address);
      }
      if (!sample || ![undefined, 'live', 'stale', 'unknown'].includes(sample.state) || (!Number.isFinite(sample.value) && (numeric.has(address) || typeof sample.value !== 'string')) || typeof sample.units !== 'string' ||
          !Number.isInteger(sample.precision) || sample.precision < 0 || sample.precision > 15) {
        throw new Error(fixture.name + ': missing or invalid fixture for ' + address);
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
