import React from 'react';
import { createRoot } from 'react-dom/client';
import { LiveScreen, OperatorField, loadConfig, loadScreen } from './live.jsx';

function Standalone({ config, document }) {
  const [operator, setOperator] = React.useState('');
  return <>
    <header><h1>{document.screen.metadata.title}</h1><span>{config.experiment}</span>
      <OperatorField {...{ operator, setOperator }} /></header>
    <LiveScreen {...{ config, document, operator }} />
  </>;
}

const root = createRoot(document.getElementById('root'));
try {
  const config = await loadConfig();
  const name = new URLSearchParams(location.search).get('screen');
  if (!name) throw new Error('Screen name missing');
  const document = await loadScreen(config, name);
  root.render(<Standalone {...{ config, document }} />);
} catch (error) {
  root.render(<p role="alert">{error.message}</p>);
}
