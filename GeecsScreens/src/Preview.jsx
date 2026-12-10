import React, { useState } from 'react';
import { DISCONNECTED_PV } from '@slaclab/canopy-client';
import { PVServiceProvider } from '@slaclab/canopy-react';
import { ScreenRenderer, FormulaSubscriberContext, evaluatePyExpr } from '@slaclab/canopy-screen-runtime';
import { registerBuiltinWidgets } from '@slaclab/canopy-screen-widgets';

registerBuiltinWidgets();

function fixtureServices(channels) {
  function snapshot(address) {
    const sample = Object.hasOwn(channels, address) && channels[address];
    if (!sample) return DISCONNECTED_PV;
    return {
      ...DISCONNECTED_PV, connected: true, severity: 0, value: sample.value,
      units: sample.units, precision: sample.precision,
      displayValue: [sample.value.toFixed(sample.precision), sample.units].join(' ').trim(),
    };
  }
  return {
    pv: {
      getSnapshot: snapshot,
      subscribe(address, listener) { listener(snapshot(address)); return () => {}; },
      put() { throw new Error('The offline preview has no device write service'); },
      isConnected: true,
      connect() {},
      disconnect() {},
    },
    formulas: {
      subscribe(spec, { onResult }) {
        const values = new Map();
        for (const [token, address] of Object.entries(spec.bindings)) {
          const sample = snapshot(address);
          if (!sample.connected) throw new Error('Missing formula input: ' + address);
          values.set(token, sample.value);
        }
        onResult(evaluatePyExpr(spec.expression, values));
        return () => {};
      },
    },
  };
}

class PreviewError extends React.Component {
  state = { error: null };
  static getDerivedStateFromError(error) { return { error }; }
  render() {
    return this.state.error ? <p role="alert">{this.state.error.message}</p> : this.props.children;
  }
}

export function Preview({ screen, fixtures }) {
  const [index, setIndex] = useState(0);
  const fixture = fixtures[index];
  const { pv, formulas } = React.useMemo(() => fixtureServices(fixture.channels), [fixture]);
  return <>
    <header>
      <h1>{screen.metadata.title}</h1>
      <label>Offline fixture <select value={index} onChange={e => setIndex(Number(e.target.value))}>
        {fixtures.map((item, i) => <option key={i} value={i}>{item.name}</option>)}
      </select></label>
    </header>
    <div className="canvas">
      <PreviewError key={index}><PVServiceProvider service={pv}><FormulaSubscriberContext.Provider value={formulas}>
        <ScreenRenderer screen={screen} />
      </FormulaSubscriberContext.Provider></PVServiceProvider></PreviewError>
    </div>
  </>;
}
