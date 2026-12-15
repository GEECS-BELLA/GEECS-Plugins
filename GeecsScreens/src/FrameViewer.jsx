import React, { useEffect, useRef, useState, useMemo } from 'react';
import '../../GeecsWebTheme/geecs_web_theme/static/frame-viewer.js';
import '../../GeecsWebTheme/geecs_web_theme/static/frame_relay_client.js';

export function FrameViewer({camera, offline, endpoint, orientation}) {
  const canvas = useRef(null), viewer = useRef(null);
  const [frame, setFrame] = useState(null), [status, setStatus] = useState('Waiting for frame');
  const [palette, setPalette] = useState('viridis'), [levels, setLevels] = useState(null);
  const [zoom, setZoom] = useState(1), [age, setAge] = useState(0);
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
    ? rules.lut(palette, 'linear', levels.black, levels.white, full) : null,
    [full, levels, palette, rules]);
  const geometry = useMemo(() => frame && rules.overviewGeometry(orientation, frame.sw, frame.sh, frame.step),
    [frame, orientation, rules]);
  useEffect(() => {
    if (!frame || !table) return;
    const el = canvas.current;
    viewer.current ??= window.GeecsFrameViewer.create(el);
    const oriented = rules.transformFrame(orientation, frame.data, frame.width, frame.height);
    viewer.current.setFrame(oriented ? {...frame, ...oriented} : frame, table);
    function draw() {
      const {width, height} = el.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      el.width = Math.round(width*dpr); el.height = Math.round(height*dpr);
      const scale = Math.min(width/geometry.width, height/geometry.height)*zoom;
      viewer.current.draw({scale, ox:(width-geometry.width*scale)/2, oy:(height-geometry.height*scale)/2},
        geometry.width, geometry.height, geometry, dpr);
    }
    draw();
    const observer = new ResizeObserver(draw); observer.observe(el);
    return () => observer.disconnect();
  }, [frame, table, orientation, geometry, zoom]);
  return <section className="frame-viewer" aria-label={camera+' frame viewer'}>
    <div className="frame-heading"><strong>{camera}{offline && ' · simulated frame'}</strong>
      <span role="status">{frame ? (age > 3 ? 'Last frame ' : 'Frame ')+frame.number+' · '+Math.floor(age)+' s ago'+(rules.knownOrientation(orientation) ? '' : ' · sensor orientation') : status}</span></div>
    <div className="frame-graph"><canvas ref={canvas} hidden={!frame || !table} aria-label={camera+' intensity image'}/></div>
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
