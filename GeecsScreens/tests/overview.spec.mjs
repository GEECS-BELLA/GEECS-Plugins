import { mkdtemp, writeFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { loadOverview } from '../check.mjs';
import { expect, test } from '@playwright/test';

test('the offline beamline selects one child and its own fixture readings', async ({ page }) => {
  const writes = [];
  page.on('request', req => { if (req.method() !== 'GET') writes.push(req.url()); });
  await page.goto('http://127.0.0.1:5419');
  const nav = page.getByRole('navigation', { name: 'Transport elements' });
  const panel = page.getByRole('region', { name: 'Selected panel' });
  await expect(nav.getByRole('button', { name: 'Chicane' })).toHaveAttribute('aria-pressed', 'true');
  await expect(nav.getByText('Diagnostic')).toBeVisible();
  await expect(nav.getByText('◇')).toBeVisible();
  await expect(nav.getByRole('button', { name: /Diagnostic/ })).toHaveCount(0);
  const r56 = panel.getByRole('spinbutton', { name: 'Set R56' });
  await r56.fill('475');
  const currents = [['0.412', '-0.087'], ['0.265', '-0.123'], ['-0.318', '0.156'], ['0.194', '0.072']];
  for (const [i, [horizontal, vertical]] of currents.entries()) {
    const pair = 'S' + (i + 1);
    await nav.getByRole('button', { name: pair, exact: true }).click();
    await expect(panel.getByRole('heading', { name: pair + ' steering pair' })).toBeVisible();
    const h = panel.getByLabel(pair + ' horizontal current');
    const v = panel.getByLabel(pair + ' vertical current');
    await expect(h).toHaveText(horizontal + ' A');
    await expect(v).toHaveText(vertical + ' A');
    await expect(panel.getByRole('article')).toHaveCount(4);
    const selected = panel.getByRole('article', { name: pair, exact: true });
    await expect(selected.getByText('Selected', { exact: true })).toBeVisible();
    await selected.getByLabel('Offline fixture').selectOption({ label: 'Vertical current unknown' });
    await nav.getByRole('button', { name: i === 0 ? 'S2' : 'S1', exact: true }).click();
    await expect(v).toHaveText('Unknown');
    await nav.getByRole('button', { name: pair, exact: true }).click();
    await selected.getByLabel('Offline fixture').selectOption({ label: 'Vertical current unknown' });
    await page.reload();
    await expect(v).toHaveText('Unknown');
    await expect(h).toHaveText(horizontal + ' A');
    await expect(r56).toHaveCount(0);
  }
  await nav.getByRole('button', { name: 'Chicane' }).click();
  await expect(r56).toHaveValue('');
  await expect(panel.getByLabel('R56 readback')).toHaveText('400 µm');
  await expect(panel.getByRole('status').last()).toContainText('Commands stay in this preview');
  expect(writes).toEqual([]);
});

test('validates overview references before loading children and watches missing siblings', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'overview-test-'));
  const path = join(dir, 'example.overview.json');
  const element = { label: 'Pair', screen: 'pair' };
  async function save(elements, initial = 'pair') {
    await writeFile(path, JSON.stringify({ title: 'Test', elements, initial }));
  }
  try {
    for (const [elements, initial, error] of [
      [[{ ...element, screen: '../pair' }], 'pair', /sibling screen name/],
      [[element, element], 'pair', /unique sibling/],
      [[{ ...element, group: ' ' }], 'pair', /group name/],
      [[element], 'missing', /initial panel/],
      [[{ ...element, label: 5 }], 'pair', /label/],
      [[{ ...element, symbol: {} }], 'pair', /symbol/],
    ]) {
      await save(elements, initial);
      await expect(loadOverview(path)).rejects.toThrow(error);
    }
    await save([element]);
    let watched;
    await expect(loadOverview(path, files => { watched = files; })).rejects.toThrow(/ENOENT/);
    expect(watched).toEqual([path, join(dir, 'pair.screen.json'), join(dir, 'pair.fixtures.json')]);
  } finally {
    await rm(dir, { recursive: true });
  }
});

test('transport detail panels show axis motion, timing freshness and individual triplet availability', async ({ page }) => {
  await page.goto('http://127.0.0.1:5419/#panel=axis-motion');
  const nav = page.getByRole('navigation', { name: 'Transport elements' });
  const fixture = page.getByLabel('Offline fixture');
  await expect(page.getByLabel('Z position readback')).toHaveText('18.300 mm');
  await expect(page.getByLabel('V rotation readback')).toHaveText('0.010 °');
  await fixture.selectOption({ label: 'Z moving' });
  await expect(page.getByLabel('Z position motion')).toHaveText('Moving');

  await nav.getByRole('button', { name: 'Drawing', exact: true }).click();
  await expect(page.getByLabel('Pressure control voltage readback')).toHaveText('2.40 V');
  await expect(page.getByLabel('Valve opening duration readback')).toHaveText('0.002000 s');
  for (const [axis, value] of [['Jet X', '6.200'], ['Jet Y', '-7.900'], ['Jet Z', '12.000'], ['Jet blade', '-18.000']]) {
    await expect(page.getByLabel(axis + ' readback')).toHaveText(value + ' mm');
    await expect(page.getByRole('spinbutton', { name: axis + ' setpoint (mm)' })).toBeEnabled();
  }
  await fixture.selectOption({ label: 'Blade position unknown' });
  await expect(page.getByRole('spinbutton', { name: 'Jet blade setpoint (mm)' })).toBeDisabled();
  await expect(page.getByRole('spinbutton', { name: 'Jet Y setpoint (mm)' })).toBeEnabled();
  for (const [button, value] of [['Off (0.5 V)', 0.5], ['On (4 V)', 4]]) {
    await page.getByRole('button', { name: button, exact: true }).click();
    await expect(page.locator('footer')).toContainText('geecs://JetTrigger/target ← ' + value);
    await expect(page.getByLabel('Trigger amplitude readback')).toHaveText('4.0 V');
  }
  await fixture.selectOption({ label: 'Jet Z moving' });
  await expect(page.getByLabel('Jet Z motion')).toHaveText('Moving');
  await page.getByRole('button', { name: 'Stop jet z', exact: true }).click();
  await expect(page.locator('footer')).toContainText('geecs://JetStage/stop/m3 ← 1');
  await fixture.selectOption({ label: 'Trigger amplitude unknown' });
  for (const name of ['Off (0.5 V)', 'On (4 V)']) {
    await expect(page.getByRole('button', { name, exact: true })).toBeDisabled();
  }
  await fixture.selectOption({ label: 'Trigger off' });
  await expect(page.getByLabel('Trigger amplitude readback')).toHaveText('0.5 V');
  await fixture.selectOption({ label: 'Timing readback stale' });
  await expect(page.getByRole('spinbutton', { name: 'Valve opening duration setpoint (s)' })).toBeDisabled();
  await expect(page.getByRole('spinbutton', { name: 'Pressure control voltage setpoint (V)' })).toBeEnabled();

  await nav.getByRole('button', { name: 'Channels', exact: true }).click();
  await expect(page.getByLabel('Q2 current readback')).toHaveText('-3.010 A');
  await fixture.selectOption({ label: 'Q2 changing polarity' });
  await expect(page.getByLabel('Q2 current sequence')).toHaveText('Switching polarity');
  await expect(page.getByRole('spinbutton', { name: 'Q2 current setpoint (A)' })).toBeDisabled();
  await expect(page.getByRole('spinbutton', { name: 'Q1 current setpoint (A)' })).toBeEnabled();
});

test('jet geometry follows independent readbacks in facility coordinates', async ({ page }) => {
  await page.goto('http://127.0.0.1:5419/#panel=moving-drawing');
  const fixture = page.getByLabel('Offline fixture');
  const nozzle = page.locator('[data-shape="nozzle"]');
  const blade = page.locator('[data-shape="blade"]');
  const position = shape => shape.evaluate(element => {
    const box = element.getBoundingClientRect();
    const canvas = element.closest('.canvas').getBoundingClientRect();
    return { x: box.x - canvas.x, y: box.y - canvas.y };
  });
  const start = await position(nozzle);
  const inserted = await position(blade);
  await page.getByRole('spinbutton', { name: 'Jet Z setpoint (mm)' }).fill('15');
  expect(await position(nozzle)).toEqual(start);
  await fixture.selectOption({ label: 'Nozzle shifted' });
  await expect.poll(async () => (await position(nozzle)).x).toBeLessThan(start.x);
  expect((await position(nozzle)).y).toBeGreaterThan(start.y);
  const moved = await position(nozzle);
  const carried = await position(blade);
  expect(carried.x - inserted.x).toBeCloseTo(moved.x - start.x, 1);
  expect(carried.y - inserted.y).toBeCloseTo(moved.y - start.y, 1);
  await fixture.selectOption({ label: 'Blade retracted' });
  await expect.poll(async () => (await position(blade)).x).toBeLessThan(inserted.x);
  const withdrawn = await position(blade);
  expect((withdrawn.y - inserted.y) / (inserted.x - withdrawn.x)).toBeCloseTo(Math.tan(22 * Math.PI / 180), 2);
  expect(await position(nozzle)).toEqual(start);
  await fixture.selectOption({ label: 'Blade position unknown' });
  await expect(blade).toHaveCount(0);
  await expect(nozzle).toBeVisible();
  await expect(page.getByRole('button', { name: 'Stop jet blade' })).toBeEnabled();
});

test('simulated nozzle, blade and gas plume respond only to their own inputs', async ({ page }) => {
  await page.goto('http://127.0.0.1:5419/#panel=moving-drawing');
  const fixture = page.getByLabel('Offline fixture');
  const plume = page.getByRole('img', { name: 'Commanded gas plume', exact: true });
  const nozzle = page.locator('[data-shape="nozzle"]');
  const position = () => nozzle.evaluate(node => {
    const box = node.getBoundingClientRect();
    const canvas = node.closest('.canvas').getBoundingClientRect();
    return [box.x - canvas.x, box.y - canvas.y];
  });
  const origin = await position();
  for (const [axis, deltaX, deltaY] of [['X', 0, 0], ['Y', 0, 1], ['Z', -1, 0]]) {
    await fixture.selectOption({ label: 'Jet +' + axis });
    await expect.poll(async () => (await position()).map((v, i) => Math.sign(v - origin[i]))).toEqual([deltaX, deltaY]);
    if (axis === 'X') await expect(page.getByLabel('Jet X readback')).toHaveText('7.200 mm');
    await expect(plume).toBeVisible();
    expect(await plume.boundingBox()).toEqual(await nozzle.boundingBox());
  }
  await fixture.selectOption({ label: 'Interactive simulation' });
  const tip = page.locator('[data-shape="blade"]');
  const offset = () => tip.evaluate(node => {
    const tipBox = node.getBoundingClientRect();
    const view = node.closest('.canvas').getBoundingClientRect();
    return { x: tipBox.x - view.x, y: tipBox.y - view.y };
  });
  const center = await offset();
  const travel = page.getByRole('spinbutton', { name: 'Jet blade setpoint (mm)' });
  await travel.fill('-16.5');
  await travel.press('Enter');
  const edge = await offset();
  const radians = 22 * Math.PI / 180;
  expect(edge.x - center.x).toBeCloseTo(-18 * Math.cos(radians), 1);
  expect(edge.y - center.y).toBeCloseTo(18 * Math.sin(radians), 1);
  const set = page.getByRole('spinbutton', { name: 'Pressure control voltage setpoint (V)' });
  for (const voltage of [1, 4, 0, 2]) {
    await set.fill(String(voltage));
    await set.press('Enter');
    if (voltage) await expect(plume).toHaveCSS('opacity', String(voltage / 4));
    else await expect(plume).toHaveCount(0);
  }
  await page.getByRole('button', { name: 'Off (0.5 V)', exact: true }).click();
  await expect(plume).toHaveCount(0);
  await page.getByRole('button', { name: 'On (4 V)', exact: true }).click();
  await expect(plume).toHaveCSS('opacity', '0.5');
  const z = page.getByRole('spinbutton', { name: 'Jet Z setpoint (mm)' });
  await z.fill('25');
  await z.press('Enter');
  const beyond = await position();
  await z.fill('30');
  await z.press('Enter');
  await expect.poll(async () => (await position())[0]).toBeLessThan(beyond[0]);
  await fixture.selectOption({ label: 'Trigger amplitude unknown' });
  await expect(plume).toHaveCount(0);
  await expect(page.getByRole('img', { name: 'Commanded gas plume unknown' })).toBeVisible();
});

test('simulated laser presence at the jet is independent of energy mode and gas commands', async ({ page }) => {
  await page.goto('http://127.0.0.1:5419/#panel=moving-drawing');
  const fixture = page.getByLabel('Offline fixture');
  const beam = page.locator('[data-shape="laserBeam"]');
  const presence = page.getByLabel('Beam at jet', { exact: true });
  const mode = page.getByLabel('Laser mode', { exact: true });
  await expect(presence).toHaveText('Unknown');
  await page.getByRole('button', { name: 'On (4 V)', exact: true }).click();
  await expect(beam).toHaveCount(0);
  await fixture.selectOption({ label: 'Laser mode known · presence unknown' });
  await expect(mode).toHaveText('2.5 J');
  await expect(page.getByRole('img', { name: 'Laser present at jet unknown' })).toBeVisible();
  await expect(presence).toHaveText('Unknown');
  await expect(beam).toHaveCount(0);
  for (const level of ['low power', '40 mJ', '2.5 J']) {
    await fixture.selectOption({ label: 'Laser present · ' + level });
    await expect(presence).toHaveText('Present');
    await expect(mode).toHaveText(level === 'low power' ? 'Low power' : level);
    await expect(beam).toBeVisible();
  }
  await fixture.selectOption({ label: 'Laser absent' });
  await expect(presence).toHaveText('Absent');
  await expect(beam).toHaveCount(0);
});

test('nominal nozzle and blade profiles agree with the reference clearance', async () => {
  const { readFile } = await import('node:fs/promises');
  const resource = name => readFile(new URL(name, import.meta.url), 'utf8');
  const screen = JSON.parse(await resource('./data/moving-drawing.screen.json'));
  const assembly = screen.root.children.find(node => node.id === 'jetAssembly');
  const faces = {};
  for (const id of ['blade', 'nozzle', 'gasPlume']) {
    const node = assembly.children.find(child => child.id === id);
    const svg = await resource('../src/illustrations/' + node.props.asset + '.svg');
    const [, originX, originY, width, height] = svg.match(/viewBox="([\d.-]+) ([\d.-]+) ([\d.]+) ([\d.]+)"/).map(Number);
    const [, x, y, angle] = svg.match(/translate\(([\d.-]+) ([\d.-]+)\) rotate\(([\d.-]+)\)/).map(Number);
    expect(angle).toBe(-22);
    const box = node.geometry;
    const scale = Math.min(box.width / width, box.height / height);
    faces[id] = [box.x + (box.width - width * scale) / 2 + (x - originX) * scale,
      box.y + (box.height - height * scale) / 2 + (y - originY) * scale];
  }
  expect(faces.gasPlume).toEqual(faces.nozzle);
  const radians = 22 * Math.PI / 180;
  const distance = (faces.nozzle[0] - faces.blade[0]) * Math.sin(radians)
    + (faces.nozzle[1] - faces.blade[1]) * Math.cos(radians);
  expect(distance / 12).toBeCloseTo(1, 1);
});

test('camera follows, pins, closes and yields to a panel with its own viewer', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 920 });
  await page.goto('http://127.0.0.1:5419/#panel=axis-motion');
  const camera = page.getByRole('complementary', { name: 'Screen viewer' });
  const go = name => page.getByRole('navigation').getByRole('button', { name, exact: true }).click();
  await expect(camera.locator('canvas')).toBeVisible();
  await go('Profile');
  await expect(camera.getByLabel('BenchProfile intensity image')).toBeVisible();
  await go('Motion');
  await expect(camera.getByLabel('BenchScreen intensity image')).toBeVisible();
  await camera.getByRole('button', { name: 'Pin camera' }).click();
  await camera.getByLabel('Palette').selectOption('viridis');
  const width = async () => (await camera.boundingBox()).width;
  const compact = await width();
  await go('Profile');
  await expect(camera.getByLabel('BenchScreen intensity image')).toBeVisible();
  await go('Drawing');
  await expect(camera.getByLabel('BenchScreen intensity image')).toBeVisible();
  await expect(camera.getByLabel('Palette')).toHaveValue('viridis');
  expect(await width()).toBeLessThan(compact);
  await page.setViewportSize({ width: 1150, height: 920 });
  const canvas = page.getByRole('region', { name: 'Selected panel' }).locator('.canvas');
  await expect.poll(() => canvas.evaluate(el => {
    const content = el.firstElementChild;
    const rendered = content.getBoundingClientRect().width;
    return el.scrollWidth <= el.clientWidth + 1 && rendered < content.offsetWidth &&
      Math.abs(rendered - el.clientWidth) <= 1;
  })).toBe(true);
  await go('Channels');
  await expect(camera).toHaveCount(0);
  await go('Motion');
  await expect(camera.getByRole('button', { name: 'Unpin' })).toBeVisible();
  await camera.getByRole('button', { name: 'Close viewer' }).click();
  await go('Drawing');
  await go('Motion');
  await expect(camera).toHaveCount(0);
  await page.getByRole('button', { name: 'Open camera' }).click();
  await expect(camera.getByRole('button', { name: 'Pin camera' })).toBeVisible();
  await page.setViewportSize({ width: 700, height: 900 });
  const panel = await page.getByRole('region', { name: 'Selected panel' }).boundingBox();
  expect((await camera.boundingBox()).y).toBeGreaterThanOrEqual(panel.y + panel.height - 1);
});
