// This driver issues commands only against the dedicated local simulator fixture.
import assert from 'node:assert/strict';
import { chromium, expect } from '@playwright/test';
const origin = 'http://127.0.0.1:18271';
const url = origin + '/canopy/screens/operator.html?screen=chicane';
const api = origin + '/canopy/geecs/v1';
const headers = { 'X-API-Key': 'm2-screen-fixture' };
async function journal() {
  return (await fetch(api + '/journal', { headers })).json();
}
const roster = await (await fetch(api + '/devices', { headers })).json();
assert.equal(roster.experiment, 'Sim');
assert.ok(roster.devices.some((d) => d.name === 'Compression' && d.prefix === 'SIM:Compression:'));
const browser = await chromium.launch();
try {
  const page = await browser.newPage();
  const posts = [];
  page.on('request', (r) => {
    if (r.method() === 'POST') posts.push(r.url());
  });
  const before = await journal();
  await page.goto(url);
  await page.reload();
  const output = page.getByLabel('R56 readback');
  await expect(output).toHaveAttribute('data-state', 'live');
  await expect(page.locator('footer')).toContainText('JawReference, JawRelative, Transmission');
  await expect(page.getByLabel('Set R56')).toBeDisabled();
  await page.getByLabel('Operator', { exact: true }).fill('sim');
  await expect(page.getByLabel('High relative move')).toBeDisabled();
  await expect(page.getByRole('button', { name: 'Stop high' })).toBeEnabled();
  assert.deepEqual(await journal(), before);
  const next = parseFloat(await output.textContent()) === 420 ? 410 : 420;
  const input = page.getByLabel('Set R56');
  await input.fill(String(next));
  await input.blur();
  assert.equal(posts.length, 0);
  await input.press('Enter');
  await expect(output).toContainText(String(next));
  assert.equal(posts.length, 1);
  const after = await journal();
  assert.equal(
    after.filter((e) => e.outcome === 'attempted').length,
    before.filter((e) => e.outcome === 'attempted').length + 1,
  );
  await page.getByLabel('Operator', { exact: true }).fill('ungranted');
  await input.fill('430');
  await input.press('Enter');
  await expect(input.locator('..').getByRole('status')).toContainText('not_permitted');
  await page.getByLabel('Operator', { exact: true }).fill('sim');
  const button = page.getByRole('button', { name: 'Off', exact: true }).first();
  const priorHazard = await journal();
  const priorPosts = posts.length;
  page.once('dialog', (dialog) => dialog.dismiss());
  await button.click();
  await expect(button.locator('..').getByRole('status')).toContainText('Cancelled');
  assert.deepEqual(await journal(), priorHazard);
  assert.equal(posts.length, priorPosts);
  page.once('dialog', (dialog) => dialog.accept());
  await button.click();
  await expect(button.locator('..').getByRole('status')).toContainText('Accepted');
  assert.equal(posts.length, priorPosts + 1);
  await page.route('**/put?experiment=Sim', async (route) => {
    await route.fetch(); // the module dispatched the command, then its reply was lost
    await route.abort('failed');
  });
  await input.fill('432');
  await input.press('Enter');
  await expect(output).toContainText('432');
  await expect(input.locator('..').getByRole('status')).toContainText('Outcome unknown');
  await expect(input).toBeDisabled();
  const count = posts.length;
  await page.reload();
  await expect(output).toContainText('432');
  assert.equal(posts.length, count);
  console.log(
    'Reload and blur made zero writes; one Enter dispatched once; refusal, hazard cancel/confirm and lost response verified.',
  );
  await page.route('**/state?*', (route) => route.abort());
  await expect(page.getByRole('status').filter({ hasText: 'Module unavailable' })).toBeVisible();
  await expect(output).toHaveText('Unknown');
  await expect(page.getByRole('button', { name: 'Stop high' })).toBeDisabled();
  await page.unroute('**/state?*');
  await page.route('**/state?*', async (route) => {
    const response = await route.fetch();
    const state = await response.json();
    state.devices.Compression.roles.find((r) => r.role === 'r56').verdict = 'stale';
    await route.fulfill({ json: state });
  });
  await expect(output).toContainText('Stale');
  await expect(input).toBeDisabled();
  await page.unroute('**/state?*');
  await page.route('**/state?*', async (route) => {
    const state = await (await route.fetch()).json();
    state.gatewayRosterUnavailable = true;
    delete state.devices.Compression.roles.find((r) => r.role === 'r56').verdict;
    state.devices.Compression.roles = state.devices.Compression.roles.filter(r => r.role !== 'r56_sp');
    await route.fulfill({ json: state });
  });
  await expect(output).toHaveText('Unknown');
  await expect(page.locator('footer')).toContainText('DB roster unavailable. Unresolved devices: JawReference');
  await expect(page.locator('footer')).toContainText('Unknown role or axis: geecs://Compression/r56_sp');
  await expect(input).toBeDisabled();
  await page.unroute('**/state?*');
  let downstream;
  await page.routeWebSocket('**/formula-engine/v1/ws/formulas*', (route) => {
    downstream = route;
    route.connectToServer();
  });
  await page.goto(origin + '/canopy/screens/operator.html?screen=formula');
  await expect(page.getByLabel('geecs://EnergySlit/egu/m1')).toHaveText('counted steps');
  await expect(page.getByLabel('Position marker')).toContainText('432', { timeout: 15000 });
  await page.routeWebSocket('**/formula-engine/v1/ws/formulas*', (route) => route.close());
  downstream.close();
  await expect(page.getByLabel('marker unknown')).toBeVisible();
  await expect(page.getByLabel('Independent readback')).toHaveAttribute('data-state', 'live');
  console.log(
    'Module loss disabled controls; Formula Engine loss replaced a live position marker with unknown geometry.',
  );
  const initialPosts = posts.length;
  const beforeAssembly = await journal();
  await page.goto(origin + '/canopy/screens/transport.html');
  const assembly = page.getByRole('region', { name: 'Simulated instrument' });
  await expect(assembly.getByRole('alert')).toContainText('not-installed');
  await expect(assembly.getByLabel('R56 readback')).toHaveAttribute('data-state', 'live');
  await expect(assembly.getByLabel('Independent readback')).toHaveAttribute('data-state', 'live');
  await page.getByLabel('Operator', { exact: true }).fill('sim');
  const demand = assembly.getByLabel('Set R56');
  await demand.fill('418');
  await assembly.getByRole('button', { name: 'Retry not-installed' }).click();
  await expect(assembly.getByRole('alert')).toContainText('not-installed');
  await expect(demand).toHaveValue('418');
  assert.deepEqual(await journal(), beforeAssembly);
  await demand.press('Enter');
  await expect(assembly.getByLabel('R56 readback')).toContainText('418');
  await expect(assembly.getByLabel('Independent readback')).toContainText('418');
  assert.equal(posts.length, initialPosts + 1);
  console.log('A missing child and its retry preserved both live siblings and the draft; one deliberate simulator put reached both readbacks.');
} finally {
  await browser.close();
}
