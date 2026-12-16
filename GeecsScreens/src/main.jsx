import React from 'react';
import { createRoot } from 'react-dom/client';
import { Overview } from './Overview.jsx';
import { Preview } from './Preview.jsx';
import '@slaclab/canopy-screen-widgets/styles.css';
import './preview.css';

function OfflinePanel({ panel, selection, onFixtureSelect }) {
  if (!panel.components) {
    return <Preview {...panel} embedded={selection} onFixtureSelect={onFixtureSelect} />;
  }
  return <section aria-label={panel.title}><h2>{panel.title}</h2>
    {panel.components.map(({ id, screen, fixtures }) =>
      <Preview key={id} {...{ screen, fixtures, onFixtureSelect }} embedded={selection} component={id} />)}
  </section>;
}

const root = createRoot(document.getElementById('root'));
try {
  const response = await fetch('/preview-documents.json');
  const data = await response.json();
  if (!response.ok) throw new Error(data.error);
  root.render(data.overview ? <Overview overview={data.overview} mode="Offline preview" offline renderPanel={(screen, onFixtureSelect) =>
    <OfflinePanel panel={data.panels[screen]} selection={screen} onFixtureSelect={onFixtureSelect} />} /> : <Preview {...data} />);
} catch (error) {
  root.render(<p role="alert">{error.message}</p>);
}
