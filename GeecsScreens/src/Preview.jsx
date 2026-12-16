import { PanelCanvas } from './PanelCanvas.jsx';
import { SelectableScreen } from './SelectableScreen.jsx';
import React, { useState } from 'react';
import { DISCONNECTED_PV } from '@slaclab/canopy-client';
import { PVServiceProvider } from '@slaclab/canopy-react';
import { FormulaSubscriberContext, evaluatePyExpr } from '@slaclab/canopy-screen-runtime';
import { registerBuiltinWidgets } from '@slaclab/canopy-screen-widgets';

import { outcomes } from '../outcomes.mjs';
import { ScreenContext, registerScreenWidgets } from './ScreenWidgets.jsx';

registerBuiltinWidgets();
registerScreenWidgets();

function fixtureServices(channels) {
  function snapshot(address) {
    const sample = Object.hasOwn(channels, address) && channels[address];
    if (!sample || sample.state === 'unknown') return DISCONNECTED_PV;
    return {
      ...DISCONNECTED_PV, connected: true, severity: 0, value: sample.value,
      units: sample.units, precision: sample.precision,
      displayValue: [typeof sample.value === 'string' ? sample.value : sample.value.toFixed(sample.precision), sample.units].join(' ').trim() + (sample.state === 'stale' ? ' · Stale' : ''),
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

// A missing formula result must never leave a plausible default drawing.
function fixtureScreen(screen, fixture) {
  const unavailable = new Set((screen.formulas ?? []).filter(formula =>
    fixture.drawingAvailable === false || Object.values(formula.bindings).some(address =>
      ['unknown', 'stale'].includes(fixture.channels[address]?.state))
  ).map(formula => formula.name));
  if (!unavailable.size) return screen;
  function visit(node) {
    if (node.rules?.some(rule => unavailable.has(rule.formula))) {
      return { ...node, type: 'geecs-unknown', props: { label: node.id }, children: [], rules: [] };
    }
    return node.children ? { ...node, children: node.children.map(visit) } : node;
  }
  return { ...screen, root: visit(screen.root) };
}

class PreviewError extends React.Component {
  state = { error: null };
  static getDerivedStateFromError(error) { return { error }; }
  render() {
    return this.state.error ? <p role="alert">{this.state.error.message}</p> : this.props.children;
  }
}

export function Preview({ screen, fixtures, embedded = false, component, onFixtureSelect }) {
  const [index, setIndex] = useState(() => {
    const hash = new URLSearchParams(location.hash.slice(1));
    if (embedded && hash.get('panel') !== embedded) return 0;
    if (component && hash.get('component') !== component) return 0;
    const name = hash.get('fixture');
    return Math.max(0, fixtures.findIndex(item => item.name === name));
  });
  function selectFixture(event) {
    const next = Number(event.target.value);
    const hash = new URLSearchParams({ fixture: fixtures[next].name });
    if (embedded) hash.set('panel', embedded);
    if (component) hash.set('component', component);
    history.replaceState(null, '', '#' + hash);
    onFixtureSelect?.();
    setIndex(next);
  }
  const fixture = fixtures[index];
  return <Session key={fixture.name} {...{ screen, fixture, fixtures, index, selectFixture, embedded }} />;
}

function Session({ screen, fixture, fixtures, index, selectFixture, embedded }) {
  const Heading = embedded ? 'h2' : 'h1';
  const [event, setEvent] = useState(null);
  const [locked, setLocked] = useState({});
  const [channels, setChannels] = useState(fixture.channels);
  const { pv, formulas } = React.useMemo(() => fixtureServices(channels), [channels]);
  function send(target, value) {
    const code = fixture.outcome ?? 'accepted';
    const { label, lock } = outcomes[code];
    const message = [label, fixture.reason].filter(Boolean).join(' · ');
    if (lock) setLocked(previous => ({ ...previous, [target]: message }));
    const echo = fixture.echo?.[target];
    const updates = fixture.responses?.[target]?.[value] ?? (echo ? { [echo]: value } : null);
    if (updates && code === 'accepted') {
      setChannels(previous => {
        const next = { ...previous };
        for (const [address, result] of Object.entries(updates)) next[address] = { ...previous[address], value: result };
        return next;
      });
    }
    setEvent({ target, value, code, message });
    return { code, message };
  }
  const drawing = React.useMemo(() => fixtureScreen(screen, { ...fixture, channels }), [screen, fixture, channels]);
  const context = { ...fixture, offline: true, channels, locked, drawingAvailable: fixture.drawingAvailable !== false, send };
  return <>
    <header><Heading>{screen.metadata.title}</Heading>
      <label>Offline fixture <select value={index} onChange={selectFixture}>
        {fixtures.map((item, i) => <option key={item.name} value={i}>{item.name}</option>)}
      </select></label>
    </header>
    <PanelCanvas screen={drawing}><PreviewError><ScreenContext.Provider value={context}>
      <PVServiceProvider service={pv}><FormulaSubscriberContext.Provider value={formulas}>
        <SelectableScreen screen={drawing} />
      </FormulaSubscriberContext.Provider></PVServiceProvider>
    </ScreenContext.Provider></PreviewError></PanelCanvas>
    <footer role="status">{event ? event.message + ' · ' + event.target + ' ← ' + event.value : 'Offline · Commands stay in this preview.'}
      {event && (event.code === 'unknown' ? ' · Read the device and the journal before repeating it.' :
        (fixture.echo?.[event.target] || fixture.responses?.[event.target]?.[event.value]) && event.code === 'accepted' ? ' · Simulated readback.' :
        event.code === 'accepted' ? ' · Readbacks come from the selected fixture.' : '')}
    </footer>
  </>;
}
