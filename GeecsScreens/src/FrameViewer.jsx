import React, { useEffect, useRef, useState } from 'react';
import '../../GeecsWebTheme/geecs_web_theme/static/frame-viewer.js';
import '../../GeecsControlRoom/geecs_control_room/static/camera_rules.js';
import '../../GeecsControlRoom/geecs_control_room/static/frame_relay_client.js';

export function FrameViewer({camera, offline}) {
  const canvas = useRef(null), viewer = useRef(null);
  const [frame, setFrame] = useState(null), [status, setStatus] = useState('Waiting for frame');
  const [palette, setPalette] = useState('viridis'), [levels, setLevels] = useState(null);
  const [zoom, setZoom] = useState(1), [age, setAge] = useState(0);
  const rules = window.GeecsCameraRules;
  const auto = f => rules.autoLevels(rules.histogram(f.data, f.full), f.full);
  useEffect(() => {
    const stop = new AbortController();
    let stream, last, pageOpen = true;
    const visible = () => stream?.(pageOpen && !document.hidden ? 'overview' : null);
    const hide = () => { pageOpen = false; visible(); };
    const show = () => { pageOpen = true; visible(); };
    async function connect() {
      const route = offline ? '/__fixture_frames/device/' : '/api/devices/';
      const response = await fetch(route + encodeURIComponent(camera) + '/frame-relay', {signal:stop.signal});
      if (!response.ok) throw new Error('No frame relay configured');
      const {url} = await response.json();
      if (stop.signal.aborted) return;
      stream = window.GeecsFrameRelayClient(new URL(url, location.href).href, camera, 2, f => {
        last = f;
        setFrame(f); setLevels(current => current ?? auto(f)); setAge(f.age);
      }, message => {
        if (message) { last = null; setFrame(null); setStatus('Image unavailable · ' + message); }
      }, 'screen-viewer');
      visible();
    }
    connect().catch(error => { if (!stop.signal.aborted) setStatus('Image unavailable · '+error.message); });
    const timer = setInterval(() => { if (last) setAge(rules.relayFrameAge(last, performance.now())); }, 1000);
    document.addEventListener('visibilitychange', visible);
    window.addEventListener('pagehide', hide); window.addEventListener('pageshow', show);
    return () => {
      stop.abort(); hide(); clearInterval(timer);
      document.removeEventListener('visibilitychange', visible);
      window.removeEventListener('pagehide', hide); window.removeEventListener('pageshow', show);
    };
  }, [camera, offline]);
  useEffect(() => {
    if (!frame || !levels || levels.white <= levels.black) return;
    const el = canvas.current;
    viewer.current ??= window.GeecsFrameViewer.create(el);
    viewer.current.setFrame(frame, rules.lut(palette, 'linear', levels.black, levels.white, frame.full));
    function draw() {
      const {width, height} = el.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      el.width = Math.round(width*dpr); el.height = Math.round(height*dpr);
      const scale = Math.min(width/frame.sw, height/frame.sh)*zoom;
      viewer.current.draw({scale, ox:(width-frame.sw*scale)/2, oy:(height-frame.sh*scale)/2},
        frame.sw, frame.sh, {left:0, top:0, step:frame.step}, dpr);
    }
    draw();
    const observer = new ResizeObserver(draw); observer.observe(el);
    return () => observer.disconnect();
  }, [frame, palette, levels, zoom]);
  return <section className="frame-viewer" aria-label={camera+' frame viewer'}>
    <div className="frame-heading"><strong>{camera}{offline && ' · simulated frame'}</strong>
      <span role="status">{frame ? (age > 3 ? 'Last frame ' : 'Frame ')+frame.number+' · '+Math.floor(age)+' s ago' : status}</span></div>
    <div className="frame-graph"><canvas ref={canvas} hidden={!frame} aria-label={camera+' intensity image'}/></div>
    <div className="frame-tools"><label>Palette <select value={palette} onChange={e=>setPalette(e.target.value)}>
      {['viridis','grey','inferno'].map(name=><option key={name}>{name}</option>)}</select></label>
      {['black','white'].map(key=><label key={key}>{key==='black'?'Black':'White'} <input type="number" min="0" max={frame?.full}
        disabled={!levels} value={levels?.[key] ?? ''} onChange={e=>setLevels({...levels,[key]:Number(e.target.value)})}/></label>)}
      <button disabled={!frame} onClick={()=>setLevels(auto(frame))}>Auto levels</button>
      <label>Zoom <select value={zoom} onChange={e=>setZoom(Number(e.target.value))}>
        {[1,2,4].map(n=><option key={n} value={n}>{n===1?'Fit':n+'×'}</option>)}</select></label>
    </div>{levels && levels.white<=levels.black && <small>White must exceed black.</small>}
  </section>;
}
