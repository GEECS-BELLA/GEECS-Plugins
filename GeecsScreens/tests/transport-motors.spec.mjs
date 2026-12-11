import { expect, test } from '@playwright/test';
import { fileURLToPath } from 'node:url';
import { loadDocuments } from '../check.mjs';
import { expandFixtures } from '../documents.mjs';

test('ten motor drafts submit only to their own simulated targets', async ({ page }) => {
  const path = fileURLToPath(new URL('../examples/transport-motors.screen.json', import.meta.url));
  const { screen, fixtures } = await loadDocuments(path);
  await page.route('**/preview-documents.json', route =>
    route.fulfill({ json: { screen, fixtures: expandFixtures(fixtures) } }),
  );
  const requests = [];
  page.on('request', request => {
    if (request.method() !== 'GET' || new URL(request.url()).hostname !== '127.0.0.1') requests.push(request.url());
  });
  await page.goto('/');
  const axes = ['Tube In', 'Comp In', 'DM Surf.', 'BCave In', 'OAP1 In'].flatMap(pair =>
    ['X', 'Y'].map(direction => pair + ' ' + direction),
  );
  const log = page.locator('footer');
  const bounds = await page.locator('.canvas > div').first().boundingBox();
  expect(bounds.width).toBeLessThanOrEqual(515);
  expect(bounds.y + bounds.height).toBeLessThanOrEqual(page.viewportSize().height);
  await expect(page.getByRole('spinbutton')).toHaveCount(axes.length);
  for (const [i, axis] of axes.entries()) {
    const draft = page.getByLabel(axis + ' draft');
    const readback = page.getByLabel(axis + ' readback');
    const setpoint = page.getByLabel(axis + ' setpoint');
    const target = 'geecs://Motor' + String(i + 1).padStart(2, '0') + '/target';
    const now = await readback.textContent();
    const lastSet = await setpoint.textContent();
    const oldLog = await log.textContent();
    await draft.fill(String(i + 1));
    await draft.blur();
    await expect(log).toHaveText(oldLog);
    await draft.press('Enter');
    await expect(log).toContainText('Accepted · ' + target + ' ← ' + (i + 1));
    await expect(draft).toHaveValue('');
    await expect(readback).toHaveText(now);
    await expect(setpoint).toHaveText(lastSet);
  }
  const picker = page.getByLabel('Offline fixture');
  for (const [axis, fixture, state] of [
    ['Tube In Y', 'Tube In Y stale', 'stale'],
    ['DM Surf. X', 'DM Surf. X unknown', 'unknown'],
  ]) {
    await picker.selectOption({ label: fixture });
    await expect(page.getByLabel(axis + ' readback')).toHaveAttribute('data-state', state);
    await expect(page.getByLabel(axis + ' draft')).toBeDisabled();
    await expect(page.getByRole('spinbutton').and(page.locator(':enabled'))).toHaveCount(9);
  }
  await picker.selectOption({ label: 'Command refused' });
  const draft = page.getByLabel('DM Surf. X draft');
  await expect(page.getByLabel('DM Surf. X readback')).toHaveText('-4.37011 mm');
  await expect(page.getByLabel('DM Surf. X setpoint')).toHaveText('-4.37211 mm');
  await draft.fill('2.25');
  await draft.press('Enter');
  await expect(draft).toHaveValue('2.25');
  await expect(page.locator('.canvas form').filter({ has: draft }).getByRole('status')).toContainText('Refused');
  await expect(page.locator('.canvas').getByText(/Refused/)).toHaveCount(1);
  await expect(log).toContainText('geecs://Motor05/target ← 2.25');
  expect(requests).toEqual([]);
});
