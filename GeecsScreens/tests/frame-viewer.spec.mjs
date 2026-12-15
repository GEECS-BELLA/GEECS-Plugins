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
  await page.route('**/config.json', r => r.fulfill({json:{base:'/canopy', experiment:'Sim', readKey:'fixture',frameRelays:Object.fromEntries(names.map(name=>[name,'/relay/frame/'+name]))}}));
  await page.route('**/documents/pair', r => r.fulfill({json:{experiment:'Sim',screen,reads:[],targets:[]}}));
  await page.route('**/Sim/state*', r => r.fulfill({json:{experiment:'Sim',devices:{}}}));
  await page.routeWebSocket('**/hare/v1/ws/pvs*', () => {});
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
  await expect(panels[1].getByLabel('Palette')).toHaveValue('grey'); // every viewer's default
  await panels[0].getByLabel('Palette').selectOption('viridis');
  await expect(panels[1].getByLabel('Palette')).toHaveValue('grey'); // each panel keeps its own
  lost = true;
  await expect(panels[0].locator('canvas')).toBeHidden();
  await expect(panels[1].locator('canvas')).toBeVisible();
  lost = false;
  await expect(panels[0].getByRole('status')).toContainText(/Frame \d+/);
});

test('shared canvas maps signed intensities and cropped, rotated sensor coordinates', async ({ page }) => {
  await page.goto('/');
  const result = await page.evaluate(() => {
    const api = window.GeecsFrameViewer;
    const canvas = document.createElement('canvas');
    canvas.width = 3;
    canvas.height = 1;
    const raster = api.create(canvas);
    raster.setFrame({width:3, height:1, data:new Float32Array([-1,0.5,NaN])}, [0,0,0,100,100,100,255,255,255], -1, 1);
    raster.draw({scale:1, ox:0, oy:0}, 3, 1, null, 1);
    const frame = {originX:30, originY:200, sw:10, sh:8, orientation:'Rot90'};
    return {
      pixels: [...canvas.getContext('2d').getImageData(0,0,3,1).data],
      point: api.sensorToView(frame,{scale:2, ox:5, oy:4},32,203),
      saturated: api.autoLevels([0,0,1]),
    };
  });
  expect(result).toEqual({pixels:[0,0,0,255,255,255,255,255,0,0,0,0],point:[13,8],saturated:{black:1,white:2}});
});

test('the widget applies its orientation binding and labels an unknown sensor view', async ({page}) => {
  await page.route('**/preview-documents.json', async route => {
    const documents = await (await route.fetch()).json();
    const orientation = 'geecs://FixtureCamera/transform';
    documents.screen.root.children = ['Rotated', 'Unknown'].map((name, i) => ({
      id:name, type:'geecs-frame-viewer', props:{camera:name,...(i === 0 ? {orientation} : {})},
      geometry:{x:0, y:i*250, width:800, height:245},
    }));
    for (const fixture of documents.fixtures) fixture.channels[orientation] = {value:'Rot90'};
    await route.fulfill({json:documents});
  });
  await page.goto('/');
  const viewers = ['Rotated','Unknown'].map(name => page.getByRole('region',{name:name+' frame viewer'}));
  const aspect = (viewer) => viewer.locator('canvas').evaluate(canvas => {
    const {width, height} = canvas, rgba = canvas.getContext('2d').getImageData(0,0,width,height).data;
    let columns=0, rows=0;
    for (let x=0;x<width;x++) if (rgba[4*(Math.floor(height/2)*width+x)+3]) columns++;
    for (let y=0;y<height;y++) if (rgba[4*(y*width+Math.floor(width/2))+3]) rows++;
    return columns/rows;
  });
  await expect(viewers[1].getByRole('status')).toContainText('sensor orientation');
  await expect.poll(() => aspect(viewers[0])).toBeLessThan(0.5);
  await expect.poll(() => aspect(viewers[1])).toBeGreaterThan(2);
});

test('zoom anchors the inspected bin, pan follows the pointer and Fit restores the view', async ({page}) => {
  await page.route('**/preview-documents.json', async route => {
    const docs = await (await route.fetch()).json();
    docs.screen.root.children = [{id:'cam', type:'geecs-frame-viewer', props:{camera:'FixtureCamera'},
      geometry:{x:0, y:0, width:820, height:400}}];
    await route.fulfill({json:docs});
  });
  await page.goto('/');
  const panel = page.getByRole('region', {name:'FixtureCamera frame viewer'});
  await expect(panel.getByRole('status')).toContainText(/Frame \d+/);
  const canvas = panel.locator('canvas');
  await canvas.scrollIntoViewIfNeeded();
  const box = await canvas.boundingBox();
  const x = Math.round(box.x + box.width*0.54), y = Math.round(box.y + box.height/2);
  const reading = panel.locator('.frame-inspect span').last();
  const xOf = text => Number(text.split(/\s+/)[1]);
  const coords = async () => (await reading.textContent()).split(' ·')[0];
  await page.mouse.move(x,y);
  await expect(reading).toContainText('counts');
  const start = await coords();
  await page.mouse.wheel(0,-120);
  await page.mouse.move(x+30,y);
  const zoomed = await coords();
  await page.mouse.move(x,y);
  await expect.poll(coords).toBe(start);
  await page.mouse.down();
  await page.mouse.move(x+40,y,{steps:5});
  await page.mouse.up();
  await page.mouse.move(x,y);
  const afterPan = xOf(await coords());
  const expectedShift = (xOf(zoomed) - xOf(start))*40/30;
  expect(afterPan).toBeLessThan(xOf(start));
  expect(Math.abs(xOf(start)-afterPan-expectedShift)).toBeLessThanOrEqual(2);
  await panel.getByRole('button',{name:'Fit',exact:true}).click();
  await page.mouse.move(x,y);
  await expect.poll(coords).toBe(start);
  await page.mouse.move(x+30,y);
  await expect.poll(coords).not.toBe(zoomed);
});
