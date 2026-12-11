import React, { useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { Overview } from './Overview.jsx';
import { LiveScreen, OperatorField, loadConfig, loadScreen } from './live.jsx';
import { overviewScreens } from '../overview.mjs';

// Keep pending and uncertain commands locked when navigation unmounts a panel.
const commandLocks = new Map();

function Panel({ config, name, operator }) {
  const [document, setDocument] = useState(null);
  const [error, setError] = useState('');
  useEffect(() => {
    const controller = new AbortController();
    loadScreen(config, name, controller.signal).then(value => {
      if (!controller.signal.aborted) setDocument(value);
    }).catch(reason => {
      if (!controller.signal.aborted) setError(reason.message);
    });
    return () => controller.abort();
  }, [config, name]);
  if (error) return <p role="alert">{name}: {error}</p>;
  return document ? <><header><h2>{document.screen.metadata.title}</h2></header>
    <LiveScreen {...{ config, document, commandLocks, operator }} /></> : <p>Loading {name}…</p>;
}

function Transport({ config, overview }) {
  const [operator, setOperator] = useState('');
  return <Overview overview={overview} mode={config.experiment}
    headerAction={<OperatorField {...{ operator, setOperator }} />}
    renderPanel={name => <Panel key={name} {...{ config, name, operator }} />} />;
}

const root = createRoot(document.getElementById('root'));
try {
  const config = await loadConfig();
  const response = await fetch('./transport.overview.json', { cache: 'no-store' });
  if (!response.ok) throw new Error('Transport overview unavailable');
  const overview = await response.json();
  overviewScreens(overview);
  root.render(<Transport {...{ config, overview }} />);
} catch (error) {
  root.render(<p role="alert">{error.message}</p>);
}
