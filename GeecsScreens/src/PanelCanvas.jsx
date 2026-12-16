import React, { createContext, useContext, useLayoutEffect, useRef, useState } from 'react';

export const FitPanel = createContext(false);

export function PanelCanvas({ screen, children }) {
  const fit = useContext(FitPanel);
  const canvas = useRef(null);
  const width = screen.metadata.size?.width ?? screen.root.geometry.width;
  const [scale, setScale] = useState(1);
  useLayoutEffect(() => {
    if (!fit) return;
    const element = canvas.current;
    const resize = () => setScale(Math.min(1, element.clientWidth / width));
    resize();
    const observer = new ResizeObserver(resize);
    observer.observe(element);
    return () => observer.disconnect();
  }, [fit, width]);
  return <div className="canvas" ref={canvas}
    style={fit ? { width, maxWidth: '100%' } : undefined}>
    <div style={{ width, zoom: fit ? scale : undefined }}>{children}</div>
  </div>;
}
