import React, { useState } from 'react';

import { FrameViewer } from './FrameViewer.jsx';
import { FitPanel } from './PanelCanvas.jsx';

export function Overview({ overview, mode, headerAction, renderPanel, offline = false, frameRelays }) {
  const [selection, setSelection] = useState(() => {
    const saved = new URLSearchParams(location.hash.slice(1)).get('panel');
    return saved && overview.elements.some(e => e.screen === saved) ? saved : overview.initial;
  });
  function select(screen) {
    if (selection === screen) return;
    history.replaceState(null, '', '#' + new URLSearchParams({ panel: screen }));
    setSelection(screen);
  }
  const selected = overview.elements.find(element => element.screen === selection);
  const group = selected.group;
  const cameras = overview.elements.filter(element => typeof element.camera === 'string');
  const [pin, setPin] = useState('');
  const [closed, setClosed] = useState(false);
  const available = cameras.length > 0 && selected.camera !== false;
  const camera = available && !closed && (pin || selected.camera);
  function chooseCamera(name) {
    setClosed(false);
    setPin(name);
  }
  const picker = <label>Watch a screen <select value={camera || ''} onChange={e => chooseCamera(e.target.value)}>
    <option disabled value="">Choose camera…</option>
    {cameras.map(element => <option key={element.screen} value={element.camera}>{element.label}</option>)}
  </select></label>;
  const selectedCard = React.useRef(null);
  React.useEffect(() => {
    const card = selectedCard.current;
    if (card && card.getBoundingClientRect().top >= window.innerHeight)
      card.scrollIntoView({ block: 'nearest' });
  }, [selection]);
  return <div className="overview">
    <header><h1>{overview.title}</h1><span>{mode}</span>{headerAction}</header>
    <nav aria-label="Transport elements"><ol>
      {overview.elements.map(({ label, screen, symbol }, index) => {
        const contents = <><i aria-hidden="true">{symbol}</i><span>{label}</span></>;
        return <li key={index}>{screen
          ? <button type="button" aria-pressed={selection === screen}
              onClick={() => select(screen)}>{contents}</button>
          : <div>{contents}</div>}</li>;
      })}
    </ol></nav>
    {available && !camera && <div className="watch-tools">{selected.camera
      ? <button type="button" onClick={() => setClosed(false)}>Open camera</button> : picker}</div>}
    <div className={camera ? 'watch-layout' : undefined}>
    <FitPanel.Provider value={!!camera}><section aria-label="Selected panel">
      {group ? <>
        <h2 className="panel-group-title">{group}</h2>
        <div className="panel-group">
          {overview.elements.filter(element => element.group === group).map(({ screen, label }) =>
            <article key={screen} aria-label={label} data-selected={screen === selection}
              ref={screen === selection ? selectedCard : null}>
              {screen === selection && <span className="selected-label">Selected</span>}
              {renderPanel(screen, () => setSelection(screen))}
            </article>
          )}
        </div>
      </> : <React.Fragment key={selection}>{renderPanel(selection, () => {})}</React.Fragment>}
    </section></FitPanel.Provider>
    {camera && <aside className="watch-camera" aria-label="Screen viewer">
      <div className="watch-tools">{picker}
        <button type="button" onClick={() => setPin(pin ? '' : camera)}>{pin ? 'Unpin' : 'Pin camera'}</button>
        <button type="button" aria-label="Close viewer" onClick={() => { setClosed(true); setPin(''); }}>Close</button>
      </div>
      <FrameViewer key={camera} camera={camera} offline={offline} endpoint={frameRelays?.[camera]}/>
    </aside>}
    </div>
  </div>;
}
