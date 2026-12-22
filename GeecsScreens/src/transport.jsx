import React, { useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { Overview } from './Overview.jsx';
import { LiveScreen, OperatorField, loadConfig, loadScreen } from './live.jsx';
import { parseOverview, validateAssembly } from '../overview.mjs';

// Keep pending and uncertain commands locked when navigation unmounts a panel.
const commandLocks = new Map();

async function loadAssembly(name, signal) {
  const response = await fetch('./' + encodeURIComponent(name) + '.assembly.json', { cache: 'no-store', signal });
  if (!response.ok) throw new Error('Assembly unavailable (HTTP ' + response.status + ')');
  return validateAssembly(name, await response.json());
}

function Panel({ config, name, operator, assembly = false }) {
  const [document, setDocument] = useState(null);
  const [error, setError] = useState('');
  const [attempt, retry] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    const signal = AbortSignal.any([controller.signal, AbortSignal.timeout(10000)]);
    const request = assembly ? loadAssembly(name, signal) : loadScreen(config, name, signal);
    request.then(value => {
      if (!controller.signal.aborted) setDocument(value);
    }).catch(reason => {
      if (!controller.signal.aborted) setError(reason.message);
    });
    return () => controller.abort();
  }, [config, name, assembly, attempt]);
  if (error) return <div><p role="alert">{name}: {error}</p>
    <button type="button" aria-label={'Retry ' + name} onClick={() => {
      setError('');
      retry(n => n + 1);
    }}>Retry</button></div>;
  if (!document) return <p>Loading {name}…</p>;
  if (assembly) return <section aria-label={document.title}><h2>{document.title}</h2>
    {document.components.map(child => <Panel key={child} name={child} {...{ config, operator }} />)}
  </section>;
  return <><header><h2>{document.screen.metadata.title}</h2></header>
    <LiveScreen {...{ config, document, commandLocks, operator }} /></>;
}

function Transport({ config, overview, assemblies }) {
  const [operator, setOperator] = useState('');
  return <Overview overview={overview} mode={config.experiment} frameRelays={config.frameRelays}
    headerAction={<OperatorField {...{ operator, setOperator }} />}
    renderPanel={name => <Panel key={name} assembly={assemblies.has(name)} {...{ config, name, operator }} />} />;
}

const root = createRoot(document.getElementById('root'));
try {
  const config = await loadConfig();
  const response = await fetch('./transport.overview.json', { cache: 'no-store' });
  if (!response.ok) throw new Error('Transport overview unavailable');
  const { overview, assemblies } = parseOverview(await response.json());
  root.render(<Transport {...{ config, overview, assemblies }} />);
} catch (error) {
  root.render(<p role="alert">{error.message}</p>);
}
