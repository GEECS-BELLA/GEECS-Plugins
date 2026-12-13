import React, { createContext, useContext, useState } from 'react';
import { ScreenRenderer } from '@slaclab/canopy-screen-runtime';

export const ActionGroup = createContext(null);
const Selection = createContext(null);

export function SelectRegion({ id, props }) {
  const { selected, select } = useContext(Selection);
  return <button type="button" className="select-region" aria-label={props.label}
    aria-pressed={selected === id} onClick={() => select(id)} />;
}

export function SelectableScreen({ screen }) {
  const [choice, select] = useState(undefined);
  const [lastAction, setLastAction] = useState(null);
  const children = screen.root.children ?? [];
  const selectors = children.filter(widget => widget.type === 'geecs-select');
  if (!selectors.length) return <ScreenRenderer screen={screen} />;
  const active = choice === undefined ? selectors[0] : selectors.find(widget => widget.id === choice);
  const details = new Set(selectors.flatMap(widget => widget.props.shows));
  const visible = children.filter(widget => !details.has(widget.id) || active?.props.shows.includes(widget.id));
  const group = active?.props.actionGroup ? {
    label: active.props.actionGroup, members: active.props.shows, lastAction, setLastAction,
  } : null;
  function clear() {
    select(null);
    setLastAction(null);
  }
  return <Selection.Provider value={{ selected: active?.id, select }}>
    <ActionGroup.Provider value={group}>
      <div style={{ width: 'fit-content' }} onKeyDown={event => {
        if (event.key === 'Escape') {
          event.currentTarget.querySelector('.select-region[aria-pressed="true"]')?.focus();
          clear();
        }
      }} onClick={event => {
        const canvas = event.currentTarget.firstElementChild;
        if (event.target === canvas || event.target === canvas?.firstElementChild) clear();
      }}>
        <ScreenRenderer screen={{ ...screen, root: { ...screen.root, children: visible } }} />
      </div>
    </ActionGroup.Provider>
  </Selection.Provider>;
}
