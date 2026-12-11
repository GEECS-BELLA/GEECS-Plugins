import React from 'react';
import { createRoot } from 'react-dom/client';
import { Overview } from './Overview.jsx';
import { Preview } from './Preview.jsx';
import '@slaclab/canopy-screen-widgets/styles.css';
import './preview.css';

const root = createRoot(document.getElementById('root'));
try {
  const response = await fetch('/preview-documents.json');
  const data = await response.json();
  if (!response.ok) throw new Error(data.error);
  root.render(data.overview ? <Overview overview={data.overview} mode="Offline preview" renderPanel={(screen, onFixtureSelect) =>
    <Preview {...data.panels[screen]} embedded={screen} onFixtureSelect={onFixtureSelect} />} /> : <Preview {...data} />);
} catch (error) {
  root.render(<p role="alert">{error.message}</p>);
}
