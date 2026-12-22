import { PanelCanvas } from './PanelCanvas.jsx';
import { SelectableScreen } from './SelectableScreen.jsx';
import React, { useEffect, useReducer, useState } from 'react';
import { PVServiceProvider } from '@slaclab/canopy-react';
import { registerBuiltinWidgets } from '@slaclab/canopy-screen-widgets';
import { ScreenContext, registerScreenWidgets } from './ScreenWidgets.jsx';
import { openSession } from './live-session.mjs';
import '@slaclab/canopy-screen-widgets/styles.css';
import './preview.css';

registerBuiltinWidgets();
registerScreenWidgets();

export function OperatorField({ operator, setOperator }) {
  return <label>Operator <input value={operator} onChange={e => setOperator(e.target.value)} /></label>;
}

export function LiveScreen({ config, document, commandLocks, operator }) {
  const [, changed] = useReducer((n) => n + 1, 0);
  const [session, setSession] = useState(null);
  useEffect(() => {
    const active = openSession(config, document, changed, commandLocks);
    setSession(active);
    return () => active.close();
  }, [config, document, commandLocks]);
  if (!session) return <p>Connecting…</p>;
  const state = session.snapshot(operator);
  return (
    <>
      <PanelCanvas screen={state.screen}>
        <ScreenContext.Provider
          value={{ ...state, frameRelays: config.frameRelays, send: (target, value) => session.send(target, value, operator) }}
        >
          <PVServiceProvider service={session.pv}>
            <SelectableScreen screen={state.screen} />
          </PVServiceProvider>
        </ScreenContext.Provider>
      </PanelCanvas>
      <footer role="status">
        {!state.online
          ? 'Module unavailable'
          : !operator.trim()
            ? 'Enter your operator name to enable commands.'
            : ''}
        {state.online && state.missingDevices.length > 0 &&
          <div>{state.gatewayRosterUnavailable ? 'DB roster unavailable. Unresolved devices: ' : 'Absent from the current device roster: '}{state.missingDevices.join(', ')}</div>}
        {state.online && state.missingRoles.length > 0 &&
          <div>Unknown role or axis: {state.missingRoles.join(', ')}</div>}
      </footer>
    </>
  );
}


export async function loadConfig() {
  const res = await fetch('./config.json', { cache: 'no-store' });
  if (!res.ok) throw new Error('Viewer configuration unavailable');
  const config = await res.json();
  if (!config.experiment || !config.readKey || typeof config.base !== 'string')
    throw new Error('Viewer configuration missing');
  return config;
}

export async function loadScreen(config, name, signal) {
  const url = config.base + '/geecs/v1/screens/' + encodeURIComponent(config.experiment)
    + '/documents/' + encodeURIComponent(name);
  const response = await fetch(url, { headers: { 'X-API-Key': config.readKey }, cache: 'no-store', signal });
  const document = await response.json();
  if (!response.ok || document.experiment !== config.experiment)
    throw new Error(document.detail ?? 'Experiment mismatch');
  return document;
}
