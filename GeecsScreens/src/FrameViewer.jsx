import React, { useEffect, useRef, useState, useMemo } from 'react';
import '../../GeecsWebTheme/geecs_web_theme/static/frame-viewer.js';
import '../../GeecsWebTheme/geecs_web_theme/static/frame_relay_client.js';

export function FrameViewer({camera, offline, endpoint, orientation}) {
  const canvas = useRef(null), viewer = useRef(null);
  const [frame, setFrame] = useState(null), [status, setStatus] = useState('Waiting for frame');
  const [palette, setPalette] = useState('viridis'), [levels, setLevels] = useState(null);
  const [age, setAge] = useState(0), [scaleMode, setScaleMode] = useState('linear');
  const navigation = useRef({factor:1, x:0.5, y:0.5}), drag = useRef(null);
  const redraw = useRef(null), projection = useRef(null), cursor = useRef(null), readout = useRef(null);
  function fitImage() {
    navigation.current = {factor:1, x:0.5, y:0.5};
    redraw.current?.();
  }
  function inspect() {
    const pos = cursor.current, v = projection.current;
    let text = '';
    if (v && pos) {
      const x = Math.floor((pos.x-v.ox)/v.scale+1e-9), y = Math.floor((pos.y-v.oy)/v.scale+1e-9);
      if (x>=0 && y>=0 && x<v.width && y<v.height) {
        const col = Math.floor((x+v.left)/v.step), row = Math.floor((y+v.top)/v.step);
        text = `x ${x}  y ${y} · bin peak ${v.pixels[row*v.columns+col]} counts`;
      }
    }
    if (readout.current) readout.current.textContent = text;
  }
  function locate(e) {
    const box = e.currentTarget.getBoundingClientRect();
    return {x:e.clientX-box.left, y:e.clientY-box.top};
  }
  function move(e) {
    const pos = locate(e), v = projection.current, last = drag.current;
    if (v && last && last.id === e.pointerId) {
      navigation.current.x -= (pos.x-last.x)/(v.width*v.scale);
      navigation.current.y -= (pos.y-last.y)/(v.height*v.scale);
      drag.current = {...pos, id:e.pointerId};
    }
    cursor.current = pos;
    if (last) redraw.current?.(); else inspect();
  }
  useEffect(() => {
    const el = canvas.current;
    function wheel(e) {
      const v = projection.current;
      if (!v) return;
      e.preventDefault();
      // Wheel events round client coordinates in some browsers; keep the last
      // pointer position when both events refer to the same CSS pixel.
      const eventPos = locate(e), last = cursor.current;
      const pos = last && Math.hypot(last.x-eventPos.x,last.y-eventPos.y)<1.5 ? last : eventPos;
      const nav = navigation.current;
      const factor = Math.min(32, Math.max(0.5, nav.factor*(e.deltaY<0?1.25:0.8)));
      const scale = v.scale*factor/nav.factor;
      nav.x += (pos.x-v.viewportW/2)*(1/v.scale-1/scale)/v.width;
      nav.y += (pos.y-v.viewportH/2)*(1/v.scale-1/scale)/v.height;
      nav.factor = factor; cursor.current = pos; redraw.current?.();
    }
    el.addEventListener('wheel',wheel,{passive:false});
    return () => el.removeEventListener('wheel',wheel);
  }, []);
  const rules = window.GeecsFrameViewer;
  const auto = f => rules.autoLevels(rules.histogram(f.data, f.full), f.full);
  useEffect(() => {
    let stream, last, pageOpen = true;
    const visible = () => stream?.(pageOpen && !document.hidden ? 'overview' : null);
    const hide = () => { pageOpen = false; visible(); };
    const show = () => { pageOpen = true; visible(); };
    const url = offline ? '/__fixture_frames/frame/'+encodeURIComponent(camera) : endpoint;
    if (url) {
      stream = window.GeecsFrameRelayClient(new URL(url, location.href).href, camera, 2, f => {
        last = f;
        setFrame(f); setLevels(current => current ?? auto(f)); setAge(f.age);
      }, message => {
        if (message) { last = null; setFrame(null); setStatus('Image unavailable · ' + message); }
      }, 'screen-viewer');
      visible();
    } else {
      setFrame(null);
      setStatus('Image unavailable · No frame relay configured');
    }
    const timer = setInterval(() => { if (last) setAge(rules.relayFrameAge(last, performance.now())); }, 1000);
    document.addEventListener('visibilitychange', visible);
    window.addEventListener('pagehide', hide); window.addEventListener('pageshow', show);
    return () => {
      hide(); clearInterval(timer);
      document.removeEventListener('visibilitychange', visible);
      window.removeEventListener('pagehide', hide); window.removeEventListener('pageshow', show);
    };
  }, [camera, offline, endpoint]);
  const full = frame?.full;
  const table = useMemo(() => levels && full && levels.white > levels.black
    ? rules.lut(palette, scaleMode, levels.black, levels.white, full) : null,
    [full, levels, palette, scaleMode, rules]);
  const geometry = useMemo(() => frame && rules.overviewGeometry(orientation, frame.sw, frame.sh, frame.step),
    [frame, orientation, rules]);
  useEffect(() => {
    if (!frame || !table) { projection.current = null; inspect(); return; }
    const el = canvas.current;
    viewer.current ??= window.GeecsFrameViewer.create(el);
    const oriented = rules.transformFrame(orientation, frame.data, frame.width, frame.height);
    viewer.current.setFrame(oriented ? {...frame, ...oriented} : frame, table);
    const image = oriented || frame;
    function draw() {
      const {width, height} = el.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      if (el.width !== Math.round(width*dpr)) el.width = Math.round(width*dpr);
      if (el.height !== Math.round(height*dpr)) el.height = Math.round(height*dpr);
      const nav = navigation.current;
      const scale = Math.min(width/geometry.width, height/geometry.height)*nav.factor;
      const ox = width/2 - nav.x*geometry.width*scale, oy = height/2 - nav.y*geometry.height*scale;
      projection.current = {...geometry, viewportW:width, viewportH:height, scale, ox, oy, pixels:image.data, columns:image.width};
      viewer.current.draw({scale, ox, oy},
        geometry.width, geometry.height, geometry, dpr);
      inspect();
    }
    redraw.current = draw; draw();
    const observer = new ResizeObserver(draw); observer.observe(el);
    return () => { observer.disconnect(); redraw.current = null; };
  }, [frame, table, orientation, geometry]);
  return <section className="frame-viewer" aria-label={camera+' frame viewer'}>
    <div className="frame-heading"><strong>{camera}{offline && ' · simulated frame'}</strong>
      <span role="status">{frame ? (age > 3 ? 'Last frame ' : 'Frame ')+frame.number+' · '+Math.floor(age)+' s ago'+(rules.knownOrientation(orientation) ? '' : ' · sensor orientation') : status}</span></div>
    <div className="frame-graph"><canvas ref={canvas} title="Scroll to zoom · drag to pan · double-click to fit"
      onPointerMove={move} onDoubleClick={fitImage}
      onPointerDown={e=>{if (e.button===0) { drag.current={...locate(e), id:e.pointerId}; e.currentTarget.setPointerCapture(e.pointerId); }}}
      onLostPointerCapture={()=>{drag.current=null;}} onPointerLeave={()=>{cursor.current=null; inspect();}} hidden={!frame || !table} aria-label={camera+' intensity image'}/></div>
    <div className="frame-tools"><label>Palette <select value={palette} onChange={e=>setPalette(e.target.value)}>
      {[...Object.keys(rules.MAPS),'binary'].map(name=><option key={name}>{name}</option>)}</select></label>
      <label>Scale <select value={scaleMode} onChange={e=>setScaleMode(e.target.value)}>
        {['linear','sqrt','log'].map(mode=><option key={mode}>{mode}</option>)}</select></label>
      {['black','white'].map(key=><label key={key}>{key==='black'?'Black':'White'} <input type="number" min="0" max={frame?.full}
        disabled={!levels} value={levels?.[key] ?? ''} onChange={e=>setLevels({...levels,[key]:Number(e.target.value)})}/></label>)}
      <button disabled={!frame} onClick={()=>setLevels(auto(frame))}>Auto levels</button>
      <button onClick={fitImage}>Fit</button>
      <button aria-label="Zoom in" onClick={()=>{navigation.current.factor=Math.min(32,navigation.current.factor*1.25);redraw.current?.();}}>+</button>
      <button aria-label="Zoom out" onClick={()=>{navigation.current.factor=Math.max(0.5,navigation.current.factor/1.25);redraw.current?.();}}>−</button>
    </div><div className="frame-inspect"><span>Scroll to zoom · drag to pan</span><span ref={readout}/></div>{levels && levels.white<=levels.black && <small>White must exceed black.</small>}
  </section>;
}
