import React from 'react';
import { createRoot } from 'react-dom/client';
import { LiveScreen, loadConfig, loadScreen } from './live.jsx';

const root = createRoot(document.getElementById('root'));
try {
  const config = await loadConfig();
  const name = new URLSearchParams(location.search).get('screen');
  if (!name) throw new Error('Screen name missing');
  const document = await loadScreen(config, name);
  root.render(<LiveScreen {...{ config, document }} />);
} catch (error) {
  root.render(<p role="alert">{error.message}</p>);
}
