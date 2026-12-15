// Loopback preview only. Produce an overview frame using the relay's wire format.
export function fixtureRelay(req, res, next) {
  const url = new URL(req.url, 'http://localhost');
  if (!url.pathname.startsWith('/__fixture_frames/')) return next();
  const [, , action, encoded, suffix] = url.pathname.split('/');
  if (action === 'release' && req.method === 'POST') { res.writeHead(204).end(); return; }
  if (req.method !== 'GET' || !encoded) { res.writeHead(404).end(); return; }
  if (action === 'device' && suffix === 'frame-relay') {
    res.setHeader('Content-Type','application/json');
    res.end(JSON.stringify({url:'/__fixture_frames/frame/'+encoded}));
    return;
  }
  if (action !== 'frame' || url.searchParams.get('form') !== 'overview') { res.writeHead(404).end(); return; }
  const number = Math.floor(Date.now()/1000);
  if (url.searchParams.get('since') === String(number)) {res.writeHead(204).end();return;}
  const width=256, height=104, phase=number % 120 * Math.PI / 60;
  const body=Buffer.alloc(width*height*2);
  for(let y=0;y<height;y++) for(let x=0;x<width;x++){
    const center=height*.52+6*Math.sin(x/90+phase*.1);
    const dx=(x-115-8*Math.sin(phase))/40, dy=(y-center)/5.5;
    const light=2500*Math.exp(-dx*dx-dy*dy)+420*Math.exp(-((x-155)**2)/5000-((y-center)**2)/270);
    const noise=((x*193+y*373+x*y*37+number*17)%113);
    body.writeUInt16LE(Math.round(80+noise+light),2*(y*width+x));
  }
  for(const [key,value] of Object.entries({Contract:'0.2',Source:decodeURIComponent(encoded),Number:number,
    Token:number, Timestamp:number,Age:0,Form:'overview',Width:width,Height:height,Dtype:'uint16',
    'Full-Scale':4095,Origin:'0,0',Sensor:'512,208',Bin:2,'Bin-Mode':'peak'}))
    res.setHeader('X-Frame-'+key,String(value));
  res.setHeader('Content-Type','application/octet-stream'); res.end(body);
}
