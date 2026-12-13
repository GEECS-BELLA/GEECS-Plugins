import React, { createContext, useContext, useState } from 'react';
import { ScreenRenderer } from '@slaclab/canopy-screen-runtime';

export const ShutterFeedback = createContext(null);
export const ShutterActions = createContext(new Set());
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
  const actionIds = active?.props.shows ?? [];
  const commandsOnly = actionIds.every(id => children.some(w => w.id === id && w.type === 'geecs-command'));
  return <Selection.Provider value={{ selected: active?.id, select }}>
    <ShutterFeedback.Provider value={{ lastAction, setLastAction }}>
    <ShutterActions.Provider value={new Set(commandsOnly ? actionIds : [])}>
    <div onClick={event => {
      const canvas = event.currentTarget.firstElementChild;
      if (event.target === canvas || event.target === canvas?.firstElementChild) select(null);
    }}>
      <ScreenRenderer screen={{ ...screen, root: { ...screen.root, children: visible } }} />
    </div>
    </ShutterActions.Provider>
    </ShutterFeedback.Provider>
  </Selection.Provider>;
}
