import { expect, test } from '@playwright/test';
import { fileURLToPath } from 'node:url';
import { loadDocuments } from '../check.mjs';
import { expandFixtures } from '../documents.mjs';

test('S1 displays each axis independently across its offline fixtures', async ({ page }) => {
  const path = fileURLToPath(new URL('../examples/steering-s1.screen.json', import.meta.url));
  const { screen, fixtures } = await loadDocuments(path);
  await page.route('**/preview-documents.json', route =>
    route.fulfill({ json: { screen, fixtures: expandFixtures(fixtures) } }),
  );
  await page.goto('/');
  const horizontal = page.getByLabel('S1 horizontal current');
  const vertical = page.getByLabel('S1 vertical current');
  const picker = page.getByLabel('Offline fixture');
  await expect(horizontal).toHaveText('0.412 A');
  await expect(vertical).toHaveText('-0.087 A');

  await picker.selectOption({ label: 'Horizontal current stale' });
  await expect(horizontal).toHaveText('0.412 A · Stale');
  await expect(vertical).toHaveText('-0.087 A');

  await picker.selectOption({ label: 'Vertical current unknown' });
  await expect(horizontal).toHaveText('0.412 A');
  await expect(vertical).toHaveText('Unknown');
  await expect(page.locator('.canvas').getByRole('button')).toHaveCount(0);
});
