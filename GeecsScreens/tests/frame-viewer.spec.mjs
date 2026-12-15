import { expect, test } from '@playwright/test';

test('camera widget uses a fixture overview and releases it on navigation', async ({ page }) => {
  await page.route('**/preview-documents.json', async route => {
    const documents = await (await route.fetch()).json();
    documents.screen.root.children = [{
      id: 'cam', type: 'geecs-frame-viewer', props: {camera:'FixtureCamera'},
      geometry: {x:0, y:0, width:820, height:400},
    }];
    await route.fulfill({json:documents});
  });
  await page.goto('/');
  const viewer = page.getByRole('region',{name:'FixtureCamera frame viewer'});
  await expect(viewer.getByRole('status')).toContainText(/Frame \d+/);
  await expect(viewer.locator('canvas')).toBeVisible();
  await viewer.getByLabel('White',{exact:true}).fill('800');
  await page.route('**/__fixture_frames/frame/*', route => route.fulfill({status:503, body:'No frame'}));
  await expect(viewer.getByRole('status')).toContainText('Image unavailable');
  await expect(viewer.locator('canvas')).toBeHidden();
  const release = page.waitForRequest(request => request.method()==='POST' && request.url().includes('/__fixture_frames/release?viewer='));
  await page.goto('about:blank');
  await release;
});

test('bundled operator view keeps two relay sources independent through loss and recovery', async ({ page }) => {
  const names = ['CameraA', 'CameraB'];
  const screen = {
    schemaVersion: '1.0', kind: 'screen', id: 'pair', metadata: {title: 'Camera pair', size: {width: 840, height: 500}},
    macros: [], root: { id: 'canvas', type: 'absolute-canvas', geometry: {x:0, y:0, width:840, height:500}, props: {},
      children: names.map((camera, i) => ({ id: camera, type:'geecs-frame-viewer', props:{camera},
        geometry:{x:0, y:i*250, width:820, height:245} })) },
  };
  let lost = false;
  const leases = new Map();
  await page.route('**/config.json', r => r.fulfill({json:{base:'',experiment:'Sim',readKey:'fixture'}}));
  await page.route('**/documents/pair', r => r.fulfill({json:{experiment:'Sim',screen,reads:[],targets:[]}}));
  await page.route('**/Sim/state*', r => r.fulfill({json:{experiment:'Sim',devices:{}}}));
  await page.routeWebSocket('**/hare/v1/ws/pvs*', () => {});
  await page.route('**/api/devices/*/frame-relay', r => {
    const name = new URL(r.request().url()).pathname.split('/')[3];
    return r.fulfill({json:{url:'/relay/frame/'+name}});
  });
  await page.route('**/relay/frame/*', async r => {
    const url = new URL(r.request().url()), name = url.pathname.split('/').pop();
    leases.set(name, url.searchParams.get('viewer'));
    if (lost && name === names[0]) return r.fulfill({status:503,body:'No frame'});
    const response = await page.request.get('http://127.0.0.1:5417/__fixture_frames/frame/'+name+url.search);
    await r.fulfill({response});
  });
  await page.goto('http://127.0.0.1:5420/operator.html?screen=pair');
  const panels = names.map(name => page.getByRole('region',{name:name+' frame viewer'}));
  for (const panel of panels) await expect(panel.getByRole('status')).toContainText(/Frame \d+/);
  expect(new Set(leases.values()).size).toBe(2);
  await panels[0].getByLabel('Palette').selectOption('grey');
  await expect(panels[1].getByLabel('Palette')).toHaveValue('viridis');
  lost = true;
  await expect(panels[0].locator('canvas')).toBeHidden();
  await expect(panels[1].locator('canvas')).toBeVisible();
  lost = false;
  await expect(panels[0].getByRole('status')).toContainText(/Frame \d+/);
});
