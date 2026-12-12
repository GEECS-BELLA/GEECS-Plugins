import { readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { loadOverview } from '../check.mjs';
import { expect, test } from '@playwright/test';

test('live groups share one operator and release their sessions when leaving', async ({ page }) => {
  const { overview: manifest, panels } = await loadOverview(fileURLToPath(new URL('./data/regression.overview.json', import.meta.url)));
  manifest.elements.find(element => element.label === 'S4').screen = 'Steering_S4';
  const loads = [];
  let opened = 0, closed = 0;
  await page.routeWebSocket('**/hare/v1/ws/pvs*', socket => { opened++; socket.onClose(() => { closed++; }); });
  await page.route('**/config.json', r => r.fulfill({ json: { base: '', readKey: 'fixture', experiment: 'Sim' } }));
  await page.route('**/transport.overview.json', r => r.fulfill({ json: manifest }));
  await page.route('**/geecs/v1/screens/Sim/state*', r => r.fulfill({ json: { experiment: 'Sim', devices: {} } }));
  await page.route('**/documents/*', async r => {
    const name = r.request().url().split('/').pop();
    loads.push(name);
    const sibling = name === 'Steering_S4' ? 'steering-s4' : name;
    const { screen, fixtures } = panels[sibling];
    await r.fulfill({ json: { experiment: 'Sim', screen, reads: Object.keys(fixtures[0].channels), targets: [] } });
  });
  await page.goto('/transport.html#panel=steering-s3');
  await expect(page.getByRole('heading', { name: 'S4 steering pair' })).toBeVisible();
  const operator = page.getByLabel('Operator', { exact: true });
  await expect.poll(() => opened).toBe(4);
  await operator.fill('test');
  await expect(page.getByText('Enter your operator name to enable commands.', { exact: true })).toHaveCount(0);
  await page.getByRole('button', { name: 'S1', exact: true }).click();
  expect(loads.sort()).toEqual(['Steering_S4', 'steering-s1', 'steering-s2', 'steering-s3']);
  await page.getByRole('button', { name: 'Chicane', exact: true }).click();
  await expect(page.getByRole('heading', { name: 'Magnetic chicane' })).toBeVisible();
  await expect(operator).toHaveValue('test');
  await expect.poll(() => closed).toBe(4);
});

test('live drawing composes assembly and blade travel in absolute IR coordinates', async () => {
  const { resolveDrawing } = await import('../src/live-drawing.mjs');
  const screen = JSON.parse(await readFile(new URL('./data/moving-drawing.screen.json', import.meta.url)));
  const assembly = screen.root.children.find(node => node.id === 'jetAssembly');
  const values = { stageLeft: assembly.geometry.x - 20, stageTop: assembly.geometry.y + 10,
    bladeLeft: 130, bladeTop: 155 };
  const resolve = () => resolveDrawing(assembly, name => values[name]);
  const find = id => resolve().children.find(node => node.id === id);
  const nozzle = assembly.children.find(node => node.id === 'nozzle');
  expect(find('nozzle').geometry).toMatchObject({ x: nozzle.geometry.x - 20, y: nozzle.geometry.y + 10 });
  expect(find('gasPlume').geometry).toEqual(find('nozzle').geometry);
  expect(find('blade').geometry).toMatchObject({ x: 110, y: 165 });
  delete values.bladeLeft;
  expect(find('blade').type).toBe('geecs-unknown');
  expect(find('nozzle').type).toBe('geecs-illustration');
  delete values.stageTop;
  expect(resolve()).toMatchObject({ type: 'geecs-unknown', children: [] });
});

test('live categorical alarm keeps the sensed enum only for a valid MAJOR sample', async ({ page }) => {
  const screen = JSON.parse(await readFile(new URL('../examples/chicane.screen.json', import.meta.url)));
  const address = 'SIM:Slide:state';
  const readout = { id: 'slideState', type: 'geecs-readout',
    geometry: { x: 0, y: 0, width: 240, height: 24 },
    props: { pv: address, label: 'Slide state', labels: { 0: 'Moving' }, majorLabels: { 3: 'Position conflict' } } };
  const logical = 'geecs://Slide/position';
  screen.root.children = [readout, { ...readout, id: 'logical', geometry: { ...readout.geometry, y: 30 },
    props: { ...readout.props, label: 'Logical position', pv: logical } }];
  let current = false, verdict = 'live';
  screen.formulas = [];
  await page.route('**/config.json', r => r.fulfill({ json: { base: '', readKey: 'fixture', experiment: 'Sim' } }));
  await page.route('**/geecs/v1/screens/Sim/state*', r => r.fulfill({ json: { experiment: 'Sim', devices: { Slide: { source: 'native', heartbeat: 'live', roles: [
    { role: 'position', axis: null, pv: address, read: 'monitor', verdict, majorCurrent: current },
  ] } } } }));
  await page.route('**/documents/slide', r => r.fulfill({ json: { experiment: 'Sim', screen, reads: [address, logical], targets: [] } }));
  let sendSample;
  await page.routeWebSocket('**/hare/v1/ws/pvs*', socket => {
    socket.onMessage(raw => {
      if (JSON.parse(raw).type !== 'subscribe') return;
      sendSample = (value, severity, connected = true) => socket.send(JSON.stringify({
        type: 'diff', data: { [address]: { value, severity, connected, valueKind: 'enum', tsNs: 0 } },
      }));
      sendSample(0, 'MINOR');
    });
  });
  await page.goto('/operator.html?screen=slide');
  const position = page.getByLabel('Slide state');
  await expect(position).toHaveText('Moving');
  verdict = 'error';
  for (const [value, severity, connected, text] of [
    [3, 'MAJOR', true, 'Position conflict'], [3, 'INVALID', true, 'Unknown'],
    [3, 'MAJOR', true, 'Position conflict'], [3, 'MAJOR', false, 'Unknown'],
  ]) {
    sendSample(value, severity, connected);
    await expect(position).toHaveText(text);
    if (severity === 'MAJOR' && connected) {
      const logicalOutput = page.getByLabel('Logical position');
      await expect(logicalOutput).toHaveText('Unknown');
      current = true;
      await expect(logicalOutput).toHaveText('Position conflict');
      current = false;
      await expect(logicalOutput).toHaveText('Unknown');
    }
  }
});
