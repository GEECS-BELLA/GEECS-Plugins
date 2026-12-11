import { mkdtemp, writeFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { loadOverview } from '../check.mjs';
import { expect, test } from '@playwright/test';

test('the offline beamline selects one child and its own fixture readings', async ({ page }) => {
  const writes = [];
  page.on('request', req => { if (req.method() !== 'GET') writes.push(req.url()); });
  await page.goto('http://127.0.0.1:5418');
  const nav = page.getByRole('navigation', { name: 'Transport elements' });
  const panel = page.getByRole('region', { name: 'Selected panel' });
  await expect(nav.getByRole('button', { name: 'Chicane' })).toHaveAttribute('aria-pressed', 'true');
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
  await page.goto('http://127.0.0.1:5418/#panel=pmq-hexapod');
  const nav = page.getByRole('navigation', { name: 'Transport elements' });
  const fixture = page.getByLabel('Offline fixture');
  await expect(page.getByLabel('Z position readback')).toHaveText('18.300 mm');
  await expect(page.getByLabel('V rotation readback')).toHaveText('0.010 °');
  await fixture.selectOption({ label: 'Z moving' });
  await expect(page.getByLabel('Z position motion')).toHaveText('Moving');

  await nav.getByRole('button', { name: 'Gas jet', exact: true }).click();
  await expect(page.getByLabel('Pressure control voltage readback')).toHaveText('2.40 V');
  await expect(page.getByLabel('Valve opening duration readback')).toHaveText('0.002000 s');
  await fixture.selectOption({ label: 'Timing readback stale' });
  await expect(page.getByRole('spinbutton', { name: 'Valve opening duration setpoint (s)' })).toBeDisabled();
  await expect(page.getByRole('spinbutton', { name: 'Pressure control voltage setpoint (V)' })).toBeEnabled();

  await nav.getByRole('button', { name: 'EMQ triplet', exact: true }).click();
  await expect(page.getByLabel('Q2 current readback')).toHaveText('-3.010 A');
  await fixture.selectOption({ label: 'Q2 changing polarity' });
  await expect(page.getByLabel('Q2 current sequence')).toHaveText('Switching polarity');
  await expect(page.getByRole('spinbutton', { name: 'Q2 current setpoint (A)' })).toBeDisabled();
  await expect(page.getByRole('spinbutton', { name: 'Q1 current setpoint (A)' })).toBeEnabled();
});
