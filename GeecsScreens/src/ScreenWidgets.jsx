import { FrameViewer } from './FrameViewer.jsx';
import React, { createContext, useContext, useState } from 'react';
import { widgetRegistry } from '@slaclab/canopy-screen-widgets';

import './action-group.css';
import { ActionGroup, SelectRegion } from './SelectableScreen.jsx';
import nozzle from './illustrations/nozzle.svg';
import blade from './illustrations/blade.svg';
import plume from './illustrations/plume.svg';
import laser from './illustrations/laser.svg';

const illustrations = { nozzle, blade, plume, laser };

export const ScreenContext = createContext(null);

function Readout({ props }) {
  const { channels } = useContext(ScreenContext);
  const sample = channels[props.pv ?? props.pvName];
  const state = sample.state ?? 'live';
  let text = 'Unknown';
  if (state === 'unknown' && Number.isInteger(sample.majorValue)) {
    text = props.majorLabels?.[sample.majorValue] ?? text;
  } else if (state !== 'unknown') {
    const numeric = Number.isFinite(sample.value);
    text = props.labels?.[sample.value] ?? (numeric ? [sample.value.toFixed(sample.precision), sample.units].join(' ').trim() : sample.value);
    if (state === 'stale') text += ' · Stale';
  }
  return <output className="readout" aria-label={props.label ?? props.pvName} data-state={state}
    style={{ fontSize: props.fontSize, color: state === 'live' ? props.foregroundColor : undefined }}>{text}</output>;
}

function UnknownShape({ props, layout }) {
  return <span className="unknown-shape" role="img" aria-label={props.label + ' unknown'}>{layout.width >= 80 && 'Unknown'}</span>;
}

function Illustration({ id, props, layout }) {
  const { channels, drawingAvailable } = useContext(ScreenContext);
  const sample = address => {
    const channel = channels[address];
    return channel && (!channel.state || channel.state === 'live') && Number.isFinite(channel.value)
      ? channel.value : undefined;
  };
  const unknown = <UnknownShape props={props} layout={layout} />;
  if (drawingAvailable === false) return unknown;
  if (props.gate) {
    const gate = sample(props.gate);
    if (gate === props.offValue) return null;
    if (gate !== props.onValue) return unknown;
  }
  let opacity = 1;
  if (props.intensity) {
    const value = sample(props.intensity);
    if (value === undefined) return unknown;
    opacity = Math.max(0, Math.min(1, value / props.fullScale));
    if (!opacity) return null;
  }
  return <img data-shape={id} src={illustrations[props.asset]} alt={props.label}
    width={layout.width} height={layout.height} style={{ opacity }} />;
}

function ScaledPath({ id, props, layout }) {
  const { channels, drawingAvailable } = useContext(ScreenContext);
  const sample = channels[props.pv];
  const gate = props.visibleWhen && channels[props.visibleWhen];
  const reference = props.knownWhen && channels[props.knownWhen];
  if (!drawingAvailable || !Number.isFinite(sample.value) || [gate, reference].some(s => s && !Number.isFinite(s.value)) || (reference && !reference.value) || [sample, gate, reference].some(s => s && s.state && s.state !== 'live')) {
    return <UnknownShape props={props} layout={layout} />;
  }
  if (gate && !gate.value) return null;
  const points = props.points.map(([x, y, factor]) => [x, y + factor * sample.value].join(',')).join(' ');
  return <svg role="img" aria-label={props.label} data-shape={id} width={layout.width} height={layout.height}>
    <polyline points={points} fill="none" stroke={props.lineColor} strokeWidth={props.lineWidth} />
  </svg>;
}

function Control({ id, props }) {
  const feedback = useContext(ActionGroup);
  const groupAction = feedback?.members.includes(id) && props.value !== undefined;
  const { channels, targets, locked, send } = useContext(ScreenContext);
  const [draft, setDraft] = useState('');
  const [reply, setReply] = useState('');
  const numeric = props.value === undefined;
  const sample = channels[props.readback];
  const disabled = locked[props.target] || !targets?.includes(props.target) || (sample?.state && sample.state !== 'live');
  const reason = locked[props.target] ?? (!targets?.includes(props.target) ? 'Target unavailable' : 'Readback ' + sample?.state);
  async function submit(event) {
    event.preventDefault();
    if (disabled || (numeric && (!draft.trim() || !Number.isFinite(Number(draft))))) return;
    if (groupAction) { feedback.setLastAction(id); setReply(''); }
    const { code, message } = await send(props.target, numeric ? Number(draft) : props.value);
    setReply(message);
    if (numeric && ['accepted','attempted'].includes(code)) setDraft('');
  }
  return <form className={groupAction ? "fixture-control group-action" : "fixture-control"} onSubmit={submit}>
    {numeric && <input type="number" aria-label={props.label} placeholder={sample.units} required
      step="any" min={props.min} max={props.max} disabled={!!disabled} value={draft}
      onChange={event => { setDraft(event.target.value); setReply(''); }} />}
    <button aria-label={groupAction ? props.label + ' ' + feedback.label : undefined} className={props.tone} disabled={!!disabled} type="submit" title={disabled ? reason : props.label}>{numeric ? 'Set' : props.label}</button>
    {props.presets && <div className="draft-presets" aria-label="Draft values">{props.presets.map(value =>
      <button type="button" key={value} disabled={!!disabled} onClick={() => { setDraft(String(value)); setReply(''); }}>{value} {sample.units}</button>
    )}</div>}
    <small role="status" title={disabled ? reason : reply}>{disabled ? reason : (!groupAction || feedback.lastAction === id) ? reply : ''}</small>
  </form>;
}

function CameraFrame({ props }) {
  const { offline, frameRelays, channels } = useContext(ScreenContext);
  const sample = channels[props.orientation];
  const orientation = sample?.state === "live" || (offline && sample && !sample.state) ? sample.enumLabel ?? sample.value : null;
  return <FrameViewer key={props.camera} camera={props.camera} offline={!!offline} endpoint={frameRelays?.[props.camera]} orientation={orientation}/>;
}

export function registerScreenWidgets() {
  widgetRegistry.register({ type: 'PVTextDisplay', component: Readout });
  for (const [type, component] of Object.entries({
    'geecs-frame-viewer': CameraFrame, 'geecs-select': SelectRegion, 'geecs-unknown': UnknownShape, 'geecs-readout': Readout, 'geecs-set': Control, 'geecs-command': Control, 'geecs-scaled-path': ScaledPath, 'geecs-illustration': Illustration,
  })) widgetRegistry.register({ type, component });
}
