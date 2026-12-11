import { expect, test } from '@playwright/test';
import { openExample } from './open-example.mjs';

test('S1 displays each axis independently across its offline fixtures', async ({ page }) => {
  await openExample(page, 'steering-s1');
  const horizontal = page.getByLabel('S1 horizontal current');
  const vertical = page.getByLabel('S1 vertical current');
  const picker = page.getByLabel('Offline fixture');
  await expect(horizontal).toHaveText('0.412 A');
  await expect(vertical).toHaveText('-0.087 A');

  await picker.selectOption({ label: 'Horizontal current stale' });
  await expect(horizontal).toHaveText('0.400 A · Stale');
  await expect(vertical).toHaveText('-0.087 A');

  await picker.selectOption({ label: 'Vertical current unknown' });
  await expect(horizontal).toHaveText('0.412 A');
  await expect(vertical).toHaveText('Unknown');
  await expect(page.locator('.canvas').getByRole('button')).toHaveCount(0);
});

test('the bundled teaching overview opens both sibling documents', async ({ page }) => {
  await page.goto('http://127.0.0.1:5418');
  await expect(page.getByRole('heading', { name: 'Magnetic chicane' })).toBeVisible();
  await page.getByRole('button', { name: 'S1', exact: true }).click();
  await expect(page.getByLabel('S1 horizontal current')).toHaveText('0.412 A');
});
