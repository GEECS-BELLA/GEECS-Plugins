import React, { useState } from 'react';

export function Overview({ overview, mode, headerAction, renderPanel }) {
  const [selection, setSelection] = useState(() => {
    const saved = new URLSearchParams(location.hash.slice(1)).get('panel');
    return saved && overview.elements.some(e => e.screen === saved) ? saved : overview.initial;
  });
  function select(screen) {
    if (selection === screen) return;
    history.replaceState(null, '', '#' + new URLSearchParams({ panel: screen }));
    setSelection(screen);
  }
  const group = overview.elements.find(element => element.screen === selection)?.group;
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
    <section aria-label="Selected panel">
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
    </section>
  </div>;
}
