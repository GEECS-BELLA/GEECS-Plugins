// Run against the local Sim fixture. All traffic from this test is read-only.
import assert from 'node:assert/strict';
import { chromium, expect } from '@playwright/test';
const origin = 'http://127.0.0.1:18271';
const read = async (path) => {
  const res = await fetch(origin + '/canopy/' + path, { headers: { 'X-API-Key': 'm2-screen-fixture' } });
  assert.equal(res.status, 200);
  return res.json();
};
const health = () => read('hare/v1/health/summary');
const baseline = await health();
const journal = await read('geecs/v1/journal');
const browser = await chromium.launch();
const screens = [],
  errors = [];
const sockets = new Map();
let disconnected = false;
let batches = 0,
  detail = 0,
  writes = 0;
async function interceptSocket(page) {
  await page.routeWebSocket('**/hare/v1/ws/pvs*', (route) => {
    if (disconnected) {
      route.close();
      return;
    }
    sockets.set(page, { client: route, server: route.connectToServer() });
  });
}
async function open(shift) {
  const page = await browser.newPage();
  page.on('request', (r) => {
    if (r.method() !== 'GET') writes++;
    if (r.url().includes('/state?')) batches++;
    if (r.url().includes('/v1/devices/')) detail++;
  });
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(origin + '/canopy/screens/operator.html?screen=dense' + shift);
  return page;
}
async function measure(label, shifts) {
  const before = batches;
  const start = performance.now();
  await Promise.all(
    screens.map(async (page, i) => {
      const label = 'D' + shifts[i] + ' current';
      await expect(page.getByLabel(label)).toHaveAttribute('data-state', 'live', { timeout: 20000 });
      await expect(page.locator('output[data-state=live]')).toHaveCount(80);
      await page.evaluate((label) => {
        window.sampleAges = [];
        const el = Array.from(document.querySelectorAll('output')).find(
          (e) => e.getAttribute('aria-label') === label,
        );
        const record = () => window.sampleAges.push(Date.now() - 1000 * parseFloat(el.textContent));
        window.ageObserver?.disconnect();
        window.ageObserver = new MutationObserver(record);
        window.ageObserver.observe(el, { childList: true, subtree: true, characterData: true });
      }, label);
    }),
  );
  await new Promise((resolve) => setTimeout(resolve, 4000));
  const ages = (await Promise.all(screens.map((page) => page.evaluate(() => window.sampleAges))))
    .flat()
    .sort((a, b) => a - b);
  const stats = await health();
  assert.ok(ages.length >= screens.length * 5, 'Too few rendered updates');
  assert.equal(stats.clients, baseline.clients + screens.length);
  assert.equal(stats.subscriptions, baseline.subscriptions + 80 * screens.length);
  assert.equal(
    stats.activeMonitors,
    baseline.activeMonitors,
    'These native roles are already monitored by the module',
  );
  const rate = (batches - before) / ((performance.now() - start) / 1000);
  assert.ok(rate <= screens.length * 1.5, 'Excess verdict requests');
  const p95 = ages[Math.floor(0.95 * ages.length)];
  assert.ok(p95 >= -100 && p95 < 3000, 'Rendered IOC timestamp outside the simulator freshness window');
  console.log(label, {
    screens: screens.length,
    backendMonitors: stats.activeMonitors,
    screenSubscriptions: stats.subscriptions - baseline.subscriptions,
    verdictRequestsPerSecond: +rate.toFixed(1),
    displayAgeP95ms: Math.round(p95),
    samples: ages.length,
  });
}
try {
  screens.push(await open(0));
  await measure('one', [0]);
  screens.push(...(await Promise.all(Array.from({ length: 9 }, () => open(0)))));
  await measure('identical', Array(10).fill(0));
  await Promise.all(screens.map((p) => p.reload()));
  await measure('reload', Array(10).fill(0));

  await Promise.all(screens.map((p, i) => p.goto(origin + '/canopy/screens/operator.html?screen=dense' + i)));
  await measure(
    'partial overlap',
    screens.map((_, i) => i),
  );
  // Interpose a socket only for fault injection, after measuring native Chromium transport.
  await Promise.all(screens.map(interceptSocket));
  await Promise.all(screens.map((p) => p.goto(origin + '/canopy/screens/operator.html?screen=dense0')));
  await Promise.all(
    screens.map((p) => expect(p.getByLabel('D0 current')).toHaveAttribute('data-state', 'live')),
  );
  disconnected = true;
  assert.equal(sockets.size, 10);
  await Promise.all([...sockets.values()].flatMap(({ client, server }) => [client.close(), server.close()]));
  await Promise.all(screens.map((page) => expect(page.getByLabel('D0 current')).toHaveText('Unknown')));
  disconnected = false;
  await Promise.all(
    screens.map((page) =>
      expect(page.locator('output[data-state=live]')).toHaveCount(80, { timeout: 20000 }),
    ),
  );
  await Promise.all(
    screens.map(async (page) => {
      const clock = page.getByLabel('D0 current');
      const snapshot = await clock.textContent();
      await expect
        .poll(async () => {
          const value = parseFloat(await clock.textContent());
          return Number.isFinite(value) && value > parseFloat(snapshot);
        })
        .toBe(true);
    }),
  );
  const recovered = await health();
  assert.equal(recovered.subscriptions, baseline.subscriptions + 800);
  assert.equal(recovered.activeMonitors, baseline.activeMonitors);
  assert.equal(recovered.clients, baseline.clients + 10);
  console.log('Fault injection: all ten screens showed Unknown and recovered automatically.');
} finally {
  await browser.close();
}
await expect.poll(async () => (await health()).subscriptions).toBe(baseline.subscriptions);
assert.equal((await health()).activeMonitors, baseline.activeMonitors);
assert.equal(detail, 0);
assert.equal(writes, 0);
assert.deepEqual(errors, []);
assert.deepEqual(await read('geecs/v1/journal'), journal);
console.log('Closed to baseline. Zero device-detail requests, browser writes, or new journal entries.');
