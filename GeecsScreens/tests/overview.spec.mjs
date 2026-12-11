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
    await panel.getByLabel('Offline fixture').selectOption({ label: 'Vertical current unknown' });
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
