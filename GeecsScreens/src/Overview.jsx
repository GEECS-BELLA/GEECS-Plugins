import React, { useState } from 'react';
import { Preview } from './Preview.jsx';

export function Overview({ overview, panels }) {
  const [selection, setSelection] = useState(() => {
    const saved = new URLSearchParams(location.hash.slice(1)).get('panel');
    return saved && Object.hasOwn(panels, saved) ? saved : overview.initial;
  });
  function select(screen) {
    if (selection === screen) return;
    history.replaceState(null, '', '#' + new URLSearchParams({ panel: screen }));
    setSelection(screen);
  }
  return <div className="overview">
    <header><h1>{overview.title}</h1><span>Offline preview</span></header>
    <nav aria-label="Transport elements"><ol>
      {overview.elements.map(({ label, screen, symbol }, index) => {
        const contents = <><i aria-hidden="true">{symbol}</i><span>{label}</span></>;
        return <li key={index}>{screen
          ? <button type="button" aria-pressed={selection === screen}
              onClick={() => select(screen)}>{contents}</button>
          : <div>{contents}</div>}</li>;
      })}
    </ol></nav>
    <section aria-label="Selected panel">
      <Preview key={selection} {...panels[selection]} embedded={selection} />
    </section>
  </div>;
}
