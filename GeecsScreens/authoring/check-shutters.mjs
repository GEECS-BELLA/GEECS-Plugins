// Runs a fresh fixture server, measures real button edges and saves visual evidence.
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {mkdirSync,readFileSync} from 'node:fs';
import {resolve,join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {createInterface} from 'node:readline';
import {chromium} from '@playwright/test';

const [source, screen, evidence] = process.argv.slice(2);
if (!source || !screen || !evidence) throw new Error('Usage: node authoring/check-shutters.mjs SOURCE SCREEN EVIDENCE_DIR');
const root=fileURLToPath(new URL('../',import.meta.url));
const read=name=>JSON.parse(readFileSync(join(source,name),'utf8'));
const devices=read('shutters.json'), layout=read('shutter-layout.json');
mkdirSync(evidence,{recursive:true});
const server=spawn(process.execPath,['preview.mjs',resolve(screen)],{
  cwd:root,env:{...process.env,PREVIEW_PORT:'0',NO_COLOR:'1'},stdio:['ignore','pipe','inherit']
});
let browser;
try {
  const lines=createInterface({input:server.stdout});
  let url;
  for await (const line of lines) {
    const address=line.match(/http:\/\/127\.0\.0\.1:\d+\//);
    if(address) { url=new URL(address[0]); break; }
  }
  assert(url,'Fixture server exited at startup');
  assert.equal(url.hostname,'127.0.0.1');
  browser=await chromium.launch(process.env.CHROME_BIN ? {executablePath:process.env.CHROME_BIN} :
    {channel:'chrome'});
  const page=await browser.newPage({viewport:{width:1450,height:1100},deviceScaleFactor:1});
  const errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  await page.route('**/*',route=>{
    const req=route.request();
    if(new URL(req.url()).origin===url.origin && req.method()==='GET')return route.continue();
    errors.push('Unexpected request: '+req.method()+' '+req.url());return route.abort();
  });
  await page.goto(url.href);
  const doc=JSON.parse(readFileSync(screen,'utf8'));
  const widgets=new Map(doc.root.children.map(w=>[w.id,w]));
  const outputs=()=>page.locator('output').evaluateAll(os=>Object.fromEntries(os.map(o=>[o.getAttribute('aria-label'),o.textContent])));
  await page.locator('.select-region').first().waitFor({timeout:10000});
  assert.equal(await page.locator('.select-region').count(),devices.length);
  const beamIds=read('schematic.json').beamPaths;
  const box=g=>({x:g.x,y:g.y,width:g.width,height:g.height});
  function separate(a,b,pad=0){
    return a.x+a.width+pad<=b.x || b.x+b.width+pad<=a.x ||
           a.y+a.height+pad<=b.y || b.y+b.height+pad<=a.y;
  }
  const frames=devices.map(d=>box(widgets.get(d.symbol+'frame').geometry));
  for(const [i,frame] of frames.entries()){
    assert(frame.x>=0 && frame.y>=0 && frame.x+frame.width<=doc.metadata.size.width &&
           frame.y+frame.height<=doc.metadata.size.height,'card outside canvas');
    for(const id of beamIds)assert(separate(frame,widgets.get(id).geometry,8),devices[i].symbol+' clearance from '+id);
    for(const d of devices){
      const parts=d.glyph==='aperture' ? 2 : 1;
      for(let j=0;j<parts;j++){
        const blade=box(widgets.get(d.symbol+'blade'+j).geometry);
        assert(separate(frame,blade,4),'card touches inserted blade '+d.symbol);
        blade[d.orientation==='horizontal-path'?'y':'x']-=layout.bladeTravel;
        assert(separate(frame,blade,4),'card touches retracted blade '+d.symbol);
      }
    }
    for(const other of frames.slice(i+1))assert(separate(frame,other,4),'overlapping shutter cards');
  }
  const snap=name=>page.screenshot({path:join(evidence,name+'.png'),fullPage:true});
  for(const device of devices){
    const select=page.getByRole('button',{name:'Select '+device.title,exact:true});
    await select.click();
    const buttons=['Insert','Retract'].map(name=>page.getByRole('button',{name:name+' '+device.title,exact:true}));
    const [a,b]=await Promise.all(buttons.map(btn=>btn.boundingBox()));
    assert(a && b,'Missing button on '+device.title);
    assert.equal(b.x-a.x-a.width,layout.buttonGap,device.title+' visible gap');
    for(const btn of buttons){
      assert(await btn.evaluate(el=>{const range=document.createRange();range.selectNodeContents(el);
        const t=range.getBoundingClientRect(),r=el.getBoundingClientRect();
        return t.left>=r.left && t.right<=r.right && t.bottom<=r.bottom && t.top>=r.top;}),'Clipped button label');
    }
    const label=widgets.get(device.symbol+'state').props.label;
    for(const [index,position] of ['Inserted','Retracted'].entries()){
      const before=await outputs();
      await buttons[index].click();
      await page.waitForFunction(({target,value})=>document.querySelector('footer').textContent.includes(target+' ← '+value),{target:device.bindings.command,value:1-index});
      await page.waitForFunction(({label,position})=>[...document.querySelectorAll('output')].some(o=>o.getAttribute('aria-label')===label && o.textContent===position),{label,position});
      const after=await outputs(), expectedLabel=widgets.get(device.symbol+'expected').props.label;
      assert.equal(after[expectedLabel],position);
      for(const key of Object.keys(before))if(key!==label && key!==expectedLabel)assert.equal(after[key],before[key],key);
      const frame=widgets.get(device.symbol+'frame').geometry;
      const reply=page.locator('.shutter-action small').filter({hasText:'Accepted'});
      assert.equal(await reply.count(),1,'one latest reply per shutter');
      const rb=await reply.boundingBox();
      const currentRoot=await page.locator('[data-testid="screen-root"]').boundingBox();
      const local={...rb,x:rb.x-currentRoot.x,y:rb.y-currentRoot.y};
      assert(local.x>=frame.x && local.y>=frame.y && local.x+local.width<=frame.x+frame.width &&
             local.y+local.height<=frame.y+frame.height,'reply outside '+device.title);
      for(const id of beamIds)assert(separate(local,widgets.get(id).geometry,8),'reply intersects '+id);
      if(device===devices[0])await snap(device.symbol+'-'+position.toLowerCase());
    }
  }
  await snap('selected');
  const footer=await page.locator('footer').innerText();
  const canvas=page.getByTestId('screen-root');
  const blank=await canvas.evaluate(root=>{
    const r=root.getBoundingClientRect();
    for(let y=4;y<Math.min(r.height,innerHeight-r.top);y+=8){
      for(let x=4;x<Math.min(r.width,innerWidth-r.left);x+=8){
        const hit=document.elementFromPoint(r.left+x,r.top+y);
        if(hit===root || hit===root.firstElementChild)return {x,y};
      }
    }
  });
  assert(blank,'Visible canvas has no empty area');
  await canvas.click({position:blank});
  assert.equal(await page.locator('.select-region[aria-pressed=true]').count(),0);
  assert.equal(await page.locator('.shutter-action').count(),0);
  assert.equal(await page.locator('footer').innerText(),footer);
  await snap('deselected');
  assert.deepEqual(errors,[]);
  console.log(devices.length+' shutters, '+devices.length*2+' actions, '+layout.buttonGap+' px visible gap; feedback containment, beam/blade/card clearance, isolated feedback, label fit and deselection passed. Screenshots in evidence/.');
}finally{try{await browser?.close();}finally{server.kill();}}
