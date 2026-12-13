import { expect, test } from '@playwright/test';
import { readFileSync } from 'node:fs';
import { checkDocuments } from '../documents.mjs';

function example(extension) {
  return JSON.parse(readFileSync(new URL('../examples/chicane.' + extension + '.json', import.meta.url)));
}
async function choose(page, label) {
  await page.getByLabel('Offline fixture').selectOption({ label });
}

test('fixture motion and transmission are independent', async ({ page }) => {
  await page.goto('/');
  const shape = id => page.locator('[data-shape="' + id + '"] polyline');
  const points = id => shape(id).getAttribute('points');
  const upper = await points('highJaw');
  const lower = await points('lowJaw');
  const beam = await points('incoming');
  async function ordinate(id, index) {
    return shape(id).evaluate((line, i) => {
      const point = line.points.getItem(i);
      return new DOMPoint(point.x, point.y).matrixTransform(line.getScreenCTM()).y;
    }, index);
  }
  async function passesSlit() {
    const beamY = await ordinate('incoming', 3);
    return beamY > await ordinate('highJaw', 1) && beamY < await ordinate('lowJaw', 0);
  }
  expect(await passesSlit()).toBe(true);
  await choose(page, 'High jaw advanced');
  await expect(shape('highJaw')).not.toHaveAttribute('points', upper);
  await expect(shape('lowJaw')).toHaveAttribute('points', lower);
  await expect(shape('outgoing')).toHaveCount(0);
  expect(await passesSlit()).toBe(false);
  await choose(page, 'Low jaw advanced');
  await expect(shape('lowJaw')).not.toHaveAttribute('points', lower);
  await expect(shape('highJaw')).toHaveAttribute('points', upper);
  await choose(page, 'Inner current changed');
  await page.reload();
  await expect(shape('incoming')).not.toHaveAttribute('points', beam);
  await expect(shape('highJaw')).toHaveAttribute('points', upper);
  await expect(shape('lowJaw')).toHaveAttribute('points', lower);
  await expect(shape('outgoing')).toBeVisible();
  expect(await passesSlit()).toBe(true);
});

test('an unreferenced jaw still has a step count and relative controls', async ({ page }) => {
  await page.goto('/');
  await choose(page, 'Unreferenced jaws');
  for (const [axis, count] of [['High', 175], ['Low', -80]]) {
    await expect(page.getByLabel(axis + ' counted steps')).toHaveText(count + ' steps');
    await expect(page.getByLabel(axis + ' jaw reference')).toHaveText('Unreferenced');
    await expect(page.getByRole('img', { name: axis + '-energy jaw unknown' })).toBeVisible();
    await expect(page.locator('[data-shape="' + axis.toLowerCase() + 'Jaw"]')).toHaveCount(0);
    await expect(page.getByRole('spinbutton', { name: axis + ' relative move' })).toBeEnabled();
  }
  await choose(page, 'Low step count unknown');
  await expect(page.locator('[data-shape="highJaw"]')).toBeVisible();
  await expect(page.locator('[data-shape="lowJaw"]')).toHaveCount(0);
});

test('commands require deliberate input and report the selected offline outcome', async ({ page }) => {
  const requests = [];
  page.on('request', r => requests.push([r.method(), new URL(r.url()).hostname]));
  await page.goto('/');
  const input = page.getByRole('spinbutton', { name: 'Set R56' });
  const log = page.locator('footer');
  await page.getByRole('button', { name: '800 µm' }).click();
  await expect(input).toHaveValue('800');
  await input.blur();
  await expect(log).toContainText('Commands stay');
  await input.press('Enter');
  await expect(log).toContainText('Accepted · geecs://Compression/r56_sp ← 800');
  await expect(input).toHaveValue('');
  await expect(page.getByLabel('R56 readback')).toHaveText('400 µm');
  for (const [name, result] of [['Command denied', 'Denied'], ['Command refused', 'Refused'], ['Response lost', 'journal'], ['Dispatched', 'not settled']]) {
    await choose(page, name);
    const jog = page.getByRole('button', { name: '+100 steps', exact: true }).last();
    await jog.click();
    await expect(log).toContainText(result);
    if (name === 'Response lost') await expect(jog).toBeDisabled();
    if (name === 'Dispatched') await expect(jog).toBeEnabled();
    await expect(page.getByRole('button', { name: 'Stop low' })).toBeEnabled();
  }
  await choose(page, 'Target unavailable');
  await expect(page.getByRole('button', { name: 'Stop low' })).toBeDisabled();
  await choose(page, 'Low step count unknown');
  await expect(page.getByRole('spinbutton', { name: 'Low relative move' })).toBeDisabled();
  await page.getByRole('button', { name: 'Stop low' }).click();
  await expect(log).toContainText('Accepted · geecs://EnergySlit/stop/m2 ← 1');
  await choose(page, 'Stale readback');
  await expect(input).toBeDisabled();
  await expect(page.getByLabel('R56 readback')).toContainText('Stale');
  await choose(page, 'Unknown readback');
  await expect(page.getByLabel('Inner pair current')).toHaveText('Unknown');
  await choose(page, 'Drawing unknown');
  await expect(page.getByLabel('Upstream beam unknown')).toBeVisible();
  await expect(page.locator('[data-shape]')).toHaveCount(0);
  expect(requests.every(([method, host]) => method === 'GET' && host === '127.0.0.1')).toBe(true);
});

test('validates widget contracts and fixture bindings', () => {
  const screen = example('screen');
  const fixtures = example('fixtures');
  expect(() => checkDocuments(screen, fixtures)).not.toThrow();
  expect(() => checkDocuments(screen, {})).toThrow(/fixture cases/);
  const set = screen.root.children.find(n => n.type === 'geecs-set');
  for (const bindings of [undefined, {}]) {
    const invalid = { ...screen, formulas: [{ name: 'origin', expression: '120', bindings }] };
    expect(() => checkDocuments(invalid, fixtures)).toThrow(/bindings|properties/);
  }
  const label = set.props.label;
  set.props.label = 'formula://missing';
  expect(() => checkDocuments(screen, fixtures)).toThrow(/no formulas.*declares/);
  set.props.label = label;
  const original = set.props.target;
  const first = fixtures.cases[0];
  for (const echo of [[], { missing: set.props.readback }, { [original]: 'missing' }]) {
    first.echo = echo;
    expect(() => checkDocuments(screen, fixtures)).toThrow(/simulated/);
  }
  delete first.echo;
  first.responses = { [original]: { '1.0': { [set.props.readback]: 2 } } };
  expect(() => checkDocuments(screen, fixtures)).toThrow(/simulated readbacks/);
  first.responses = { [original]: { '1': { [set.props.readback]: 2 } } };
  expect(() => checkDocuments(screen, fixtures)).not.toThrow();
  delete first.responses;
  const selector = { id: 'select', type: 'geecs-select', geometry: set.geometry,
    props: { label: 'Select control', shows: ['absent'] } };
  screen.root.children.push(selector);
  expect(() => checkDocuments(screen, fixtures)).toThrow(/top-level/);
  selector.props.shows = [set.id];
  screen.formulas = [{ name: 'origin', expression: 's', bindings: { s: set.props.readback } }];
  selector.rules = [{ id: 'move', name: 'move', formula: 'origin', targetProperty: 'x', default: 0 }];
  expect(() => checkDocuments(screen, fixtures)).toThrow(/false schema|boolean schema/);
  screen.root.children.pop();
  set.props.target += '_typo';
  expect(() => checkDocuments(screen, fixtures)).toThrow(/No fixture declares/);
  set.props.target = original;
  delete fixtures.channels['geecs://EnergySlit/rbv/m1'];
  expect(() => checkDocuments(screen, fixtures)).toThrow(/rbv\/m1/);
  screen.root.children[0].type = 'pv-slider';
  expect(() => checkDocuments(screen, fixtures)).toThrow(/allowed values/);
});

test('a geometry rule loses its shape when its source becomes stale', async ({ page }) => {
  const screen = example('screen');
  const pv = 'geecs://Axis/position';
  const shape = screen.root.children[0];
  screen.root.children = [shape];
  screen.formulas = [{ name: 'offset', kind: 'scalar', expression: 'P', bindings: { P: pv } }];
  shape.rules = [{ id: 'shift', name: 'shift', targetProperty: 'x', formula: 'offset', default: 0 }];
  const fixtures = [{ name: 'Stale', channels: { [pv]: { value: 4, units: 'mm', precision: 0, state: 'stale' } } }];
  checkDocuments(screen, fixtures);
  await page.route('**/preview-documents.json', r => r.fulfill({ json: { screen, fixtures } }));
  await page.goto('/');
  await expect(page.getByLabel(shape.id + ' unknown')).toBeVisible();
});

test('the Python gate uses the installed SDK structural schema', () => {
  const copy = new URL('../../GEECS-Schemas/geecs_schemas/screen_ir/screen-ir.schema.json', import.meta.url);
  expect(readFileSync(copy).equals(readFileSync(new URL(import.meta.resolve('@slaclab/canopy-screen-ir/schema.json'))))).toBe(true);
});

test('both supported readout widgets display text from fixtures', async ({ page }) => {
  const screen=example('screen');
  const geometry={x:0,y:0,width:120,height:30};
  screen.root.children=[
    {id:'text',type:'geecs-readout',geometry,props:{pv:'SIM:STATUS',label:'Status'}},
    {id:'pv',type:'pv-label',geometry:{...geometry,y:50},props:{pv:'SIM:STATUS'}},
  ];
  const fixtures=[{name:'Text',channels:{'SIM:STATUS':{value:'Ready',units:'',precision:0}}}];
  checkDocuments(screen,fixtures);
  await page.route('**/preview-documents.json',r=>r.fulfill({json:{screen,fixtures}}));
  await page.goto('/');
  await expect(page.getByLabel('Status',{exact:true})).toHaveText('Ready');
  await expect(page.getByLabel('SIM:STATUS')).toHaveText('Ready');
});

test('a categorical MAJOR label belongs only to its opted-in readout', async ({ page }) => {
  const screen = example('screen');
  const address = 'geecs://Slide/position';
  const readout = { id: 'position', type: 'geecs-readout',
    geometry: { x: 0, y: 0, width: 200, height: 24 },
    props: { pv: address, label: 'Slide position', majorLabels: { 3: 'Position conflict' } } };
  screen.root.children = [readout, { ...readout, id: 'plain',
    geometry: { ...readout.geometry, y: 30 }, props: { pv: address, label: 'Plain position' } }];
  screen.formulas = [];
  const fixtures = [3, 2, undefined].map((majorValue, index) => ({
    name: ['Both switches', 'Unmapped alarm', 'Lost input'][index],
    targets: [], channels: { [address]: { value: 0, state: 'unknown', units: '', precision: 0, majorValue } },
  }));
  checkDocuments(screen, fixtures);
  const bad = structuredClone(fixtures);
  bad[0].channels[address].state = 'live';
  expect(() => checkDocuments(screen, bad)).toThrow(/MAJOR fixture/);
  const typo = structuredClone(screen);
  typo.root.children[0].props.majorLabels = { '3.0': 'Position conflict' };
  expect(() => checkDocuments(typo, fixtures)).toThrow();
  await page.route('**/preview-documents.json', route => route.fulfill({ json: { screen, fixtures } }));
  await page.goto('/');
  await expect(page.getByLabel('Slide position')).toHaveText('Position conflict');
  await expect(page.getByLabel('Plain position')).toHaveText('Unknown');
  for (const name of ['Unmapped alarm', 'Lost input']) {
    await choose(page, name);
    await expect(page.getByLabel('Slide position')).toHaveText('Unknown');
  }
});
