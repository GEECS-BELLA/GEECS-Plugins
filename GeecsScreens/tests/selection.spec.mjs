import { expect, test } from '@playwright/test';

test('selecting a region by keyboard switches its details without issuing a command', async ({ page }) => {
  await page.route('**/preview-documents.json', async route => {
    const response = await route.fetch();
    const documents = await response.json();
    const children = documents.screen.root.children;
    for (const [index, id] of ['diagramTitle', 'diagramHint'].entries()) {
      children.push({
        id: 'select' + index, type: 'geecs-select',
        geometry: { x: 10 + index * 40, y: 10, width: 35, height: 30 },
        props: { label: 'Select ' + id, shows: [id] },
      });
    }
    await route.fulfill({ json: documents });
  });
  await page.goto('/');
  const title = page.getByRole('button', { name: 'Select diagramTitle' });
  const hint = page.getByRole('button', { name: 'Select diagramHint' });
  await expect(title).toHaveAttribute('aria-pressed', 'true');
  await expect(page.getByText('BEAM PATH', { exact: true })).toBeVisible();
  await hint.focus();
  await page.keyboard.press('Enter');
  await expect(hint).toHaveAttribute('aria-pressed', 'true');
  await expect(title).toHaveAttribute('aria-pressed', 'false');
  await expect(page.getByText('BEAM PATH', { exact: true })).toHaveCount(0);
  await expect(page.getByText('Deflection follows inner current', { exact: false })).toBeVisible();
  await expect(page.locator('footer')).toContainText('Commands stay in this preview');
});
