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
  await choose(page, 'High jaw advanced');
  await expect(shape('highJaw')).not.toHaveAttribute('points', upper);
  await expect(shape('lowJaw')).toHaveAttribute('points', lower);
  await expect(shape('outgoing')).toHaveCount(0);
  await choose(page, 'Low jaw advanced');
  await expect(shape('lowJaw')).not.toHaveAttribute('points', lower);
  await expect(shape('highJaw')).toHaveAttribute('points', upper);
  await choose(page, 'Inner current changed');
  await page.reload();
  await expect(shape('incoming')).not.toHaveAttribute('points', beam);
  await expect(shape('highJaw')).toHaveAttribute('points', upper);
  await expect(shape('lowJaw')).toHaveAttribute('points', lower);
  await expect(shape('outgoing')).toBeVisible();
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
  await expect(log).toContainText('Accepted · geecs://Compression/r56 ← 800');
  await expect(page.getByLabel('R56 readback')).toHaveText('400 µm');
  for (const [name, result] of [['Command refused', 'Refused'], ['Response lost', 'journal'], ['Dispatched', 'not settled']]) {
    await choose(page, name);
    await page.getByRole('button', { name: 'Stop low' }).click();
    await expect(log).toContainText(result);
    if (name !== 'Command refused') await expect(page.getByRole('button', { name: 'Stop low' })).toBeDisabled();
  }
  await choose(page, 'Target unavailable');
  await expect(page.getByRole('button', { name: 'Stop low' })).toBeDisabled();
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
  delete fixtures.channels['geecs://EnergySlit/position/high'];
  expect(() => checkDocuments(screen, fixtures)).toThrow(/position\/high/);
  screen.root.children[0].type = 'pv-slider';
  expect(() => checkDocuments(screen, fixtures)).toThrow(/Unsupported preview widget/);
});
