import React, { useEffect, useReducer, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { PVServiceProvider } from '@slaclab/canopy-react';
import { ScreenRenderer } from '@slaclab/canopy-screen-runtime';
import { registerBuiltinWidgets } from '@slaclab/canopy-screen-widgets';
import { ScreenContext, registerScreenWidgets } from './ScreenWidgets.jsx';
import { openSession } from './live-session.mjs';
import '@slaclab/canopy-screen-widgets/styles.css';
import './preview.css';

registerBuiltinWidgets();
registerScreenWidgets({ live: true });

function LiveScreen({ config, document }) {
  const [, changed] = useReducer((n) => n + 1, 0);
  const [session, setSession] = useState(null);
  const [operator, setOperator] = useState('');
  useEffect(() => {
    const active = openSession(config, document, changed);
    setSession(active);
    return () => active.close();
  }, [config, document]);
  if (!session) return <p>Connecting…</p>;
  const state = session.snapshot(operator);
  return (
    <>
      <header>
        <h1>{document.screen.metadata.title}</h1>
        <span>{config.experiment}</span>
        <label>
          Operator <input value={operator} onChange={(e) => setOperator(e.target.value)} />
        </label>
      </header>
      <div className="canvas">
        <ScreenContext.Provider
          value={{ ...state, send: (target, value) => session.send(target, value, operator) }}
        >
          <PVServiceProvider service={session.pv}>
            <ScreenRenderer screen={state.screen} />
          </PVServiceProvider>
        </ScreenContext.Provider>
      </div>
      <footer role="status">
        {!state.online
          ? 'Module unavailable'
          : !operator.trim()
            ? 'Enter your operator name to enable commands.'
            : ''}
      </footer>
    </>
  );
}

const root = createRoot(document.getElementById('root'));
try {
  const res = await fetch('./config.json', { cache: 'no-store' });
  if (!res.ok) throw new Error('Viewer configuration unavailable');
  const config = await res.json();
  const name = new URLSearchParams(location.search).get('screen');
  if (!name || !config.experiment || !config.readKey || typeof config.base !== 'string')
    throw new Error('Screen or viewer configuration missing');
  const url =
    config.base +
    '/geecs/v1/screens/' +
    encodeURIComponent(config.experiment) +
    '/documents/' +
    encodeURIComponent(name);
  const response = await fetch(url, { headers: { 'X-API-Key': config.readKey }, cache: 'no-store' });
  const document = await response.json();
  if (!response.ok || document.experiment !== config.experiment)
    throw new Error(document.detail ?? 'Experiment mismatch');
  root.render(<LiveScreen {...{ config, document }} />);
} catch (err) {
  root.render(<p role="alert">{err.message}</p>);
}
