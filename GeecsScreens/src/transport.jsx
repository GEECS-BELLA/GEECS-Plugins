import React, { useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { Overview } from './Overview.jsx';
import { LiveScreen, loadConfig, loadScreen } from './live.jsx';
import overview from '../examples/transport.overview.json';

// Keep pending and uncertain commands locked when navigation unmounts a panel.
const commandLocks = new Map();

function Panel({ config, name }) {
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
  return document ? <LiveScreen {...{ config, document, commandLocks }} /> : <p>Loading {name}…</p>;
}

const root = createRoot(document.getElementById('root'));
try {
  const config = await loadConfig();
  root.render(<Overview overview={overview} mode={config.experiment}
    renderPanel={name => <Panel key={name} config={config} name={name} />} />);
} catch (error) {
  root.render(<p role="alert">{error.message}</p>);
}
