import { expect, test } from '@playwright/test';
import { readFileSync } from 'node:fs';
import { checkDocuments } from '../documents.mjs';

function example(extension) {
  return JSON.parse(readFileSync(new URL('../examples/chicane.' + extension + '.json', import.meta.url)));
}

test('a fixture change moves only the jaw it names', async ({ page }) => {
  const requests = new Set();
  page.on('request', request => requests.add(new URL(request.url()).hostname));
  await page.goto('/');
  await expect(page.getByText('1.25 A')).toBeVisible();
  const jaw = page.locator('[data-testid=screen-root] div[style*="left: 425px"][style*="top: 56px"]');
  const lowJaw = page.locator('[data-testid=screen-root] div[style*="left: 425px"][style*="width: 20px"]').filter({ visible: true }).last();
  async function checkLowJaw(top, height) {
    await expect(lowJaw).toHaveCSS('top', top);
    await expect(lowJaw).toHaveCSS('height', height);
  }
  await checkLowJaw('174px', '50px');
  await expect(jaw).toHaveCSS('height', '60px');
  await page.getByLabel('Offline fixture').selectOption({ label: 'High jaw advanced' });
  await page.reload();
  await expect(page.getByLabel('Offline fixture')).toHaveValue('1');
  await checkLowJaw('174px', '50px');
  await expect(jaw).toHaveCSS('height', '76px');
  await expect(page.getByText('2.00 mm')).toBeVisible();
  await page.getByLabel('Offline fixture').selectOption({ label: 'Inner current changed' });
  await expect(page.getByText('2.75 A')).toBeVisible();
  await expect(jaw).toHaveCSS('height', '60px');
  await checkLowJaw('174px', '50px');
  await page.getByLabel('Offline fixture').selectOption({ label: 'Low jaw advanced' });
  await checkLowJaw('166px', '58px');
  await expect(jaw).toHaveCSS('height', '60px');
  expect([...requests]).toEqual(['127.0.0.1']);
});

test('refuses an unsupported widget or an unresolved fixture binding', () => {
  const screen = example('screen');
  const fixtures = example('fixtures');
  expect(() => checkDocuments(screen, fixtures)).not.toThrow();
  screen.root.children[0].type = 'pv-slider';
  expect(() => checkDocuments(screen, fixtures)).toThrow(/Unsupported preview widget/);
  delete fixtures[0].channels['geecs://InnerSupply/current'];
  expect(() => checkDocuments(example('screen'), fixtures)).toThrow(/InnerSupply/);
});
