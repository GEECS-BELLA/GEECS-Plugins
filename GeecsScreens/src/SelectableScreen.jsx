import React, { createContext, useContext, useState } from 'react';
import { ScreenRenderer } from '@slaclab/canopy-screen-runtime';

const Selection = createContext(null);

export function SelectRegion({ id, props }) {
  const { selected, select } = useContext(Selection);
  return <button type="button" className="select-region" aria-label={props.label}
    aria-pressed={selected === id} onClick={() => select(id)} />;
}

export function SelectableScreen({ screen }) {
  const [choice, select] = useState(null);
  const children = screen.root.children ?? [];
  const selectors = children.filter(widget => widget.type === 'geecs-select');
  if (!selectors.length) return <ScreenRenderer screen={screen} />;
  const active = selectors.find(widget => widget.id === choice) ?? selectors[0];
  const details = new Set(selectors.flatMap(widget => widget.props.shows));
  const visible = children.filter(widget => !details.has(widget.id) || active.props.shows.includes(widget.id));
  return <Selection.Provider value={{ selected: active.id, select }}>
    <ScreenRenderer screen={{ ...screen, root: { ...screen.root, children: visible } }} />
  </Selection.Provider>;
}
