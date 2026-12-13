import { expect, test } from '@playwright/test';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { loadDocuments } from '../check.mjs';
import { expandFixtures } from '../documents.mjs';

test('generated shutter actions identify the device, isolate feedback and clear selection', async ({ page }) => {
  const dir = mkdtempSync(join(tmpdir(), 'shutter-'));
  const write = (name, value) => writeFileSync(join(dir, name), JSON.stringify(value));
  try {
    const screen = JSON.parse(readFileSync('examples/chicane.screen.json'));
    screen.id = 'synthetic';
    screen.formulas = [];
    screen.beamPaths = [];
    screen.root.children = [{id:'colDevice', type:'text-label',
      geometry:{x:4,y:250,width:160,height:20}, props:{text:'Device'}}];
    write('schematic.json', screen);
    write('shutter-layout.json', {buttonWidth:80,buttonGap:12,bladeTravel:20});
    const initial = {state:1,expected:1,busy:0,timeout:0,mismatch:0};
    const bindings = Object.fromEntries(Object.keys(initial).map(role => [role,'sim:slide:'+role]));
    write('shutters.json', [{symbol:'slide',title:'Test slide',caption:'Slide',orientation:'vertical-path',
      glyph:'blade',blade:[25,30],card:[70,40],initial,bindings:{...bindings,command:'geecs://Slide/cmd'}}]);
    write('base.fixtures.json', {channels:{},targets:[],cases:[{name:'Test',channels:{},responses:{}}]});
    const args = ['authoring/shutters.py',dir,dir];
    execFileSync('python3',args);
    execFileSync('python3',[...args,'--check']);
    const family = JSON.parse(readFileSync('../GEECS-Schemas/geecs_schemas/epics/families/plc_shutter.json'));
    expect(Object.keys(initial).sort()).toEqual(family.panel.readings.toSorted());
    const docs = await loadDocuments(join(dir,'synthetic.screen.json'));
    const alarmReadouts = docs.screen.root.children.filter(widget => widget.props.majorLabels);
    const alarmRoles = family.roles.filter(role => role.fields?.includes('SEVR')).map(role => role.name);
    expect(alarmReadouts.map(widget => widget.props.pv).sort()).toEqual(alarmRoles.map(role => bindings[role]).sort());
    await page.route('**/preview-documents.json', route => route.fulfill({json:{
      screen:docs.screen, fixtures:expandFixtures(docs.fixtures),
    }}));
    await page.goto('/');
    const insert=page.getByRole('button',{name:'Insert Test slide'});
    const retract=page.getByRole('button',{name:'Retract Test slide'});
    await insert.click();
    await expect(page.locator('.group-action small').filter({hasText:'Accepted'})).toHaveCount(1);
    await retract.click();
    await expect(insert.locator('..').getByRole('status')).toBeEmpty();
    await expect(retract.locator('..').getByRole('status')).toContainText('Accepted');
    await page.keyboard.press('Escape');
    const select=page.getByRole('button',{name:'Select Test slide'});
    await expect(select).toBeFocused();
    await expect(insert).toHaveCount(0);
    await select.click();
    await page.getByTestId('screen-root').click({position:{x:20,y:120}});
    await expect(select).toHaveAttribute('aria-pressed','false');
  } finally {
    rmSync(dir,{recursive:true,force:true});
  }
});
