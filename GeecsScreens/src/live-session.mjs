import { resolveDrawing } from './live-drawing.mjs';
import { DISCONNECTED_PV, FormulaEngineService, HarePVService } from '@slaclab/canopy-client';
import { toWireExpression } from '@slaclab/canopy-screen-runtime';
import { commandSession } from './live-commands.mjs';

const inactive = { value: 0, precision: 0, units: '', state: 'unknown' };

function roleFor(devices, address) {
  const [name, role, axis] = address.slice(8).split('/');
  return devices[name]?.roles.find((entry) => entry.role === role && entry.axis === (axis ?? null));
}

export function openSession(config, document, onChange, commandLocks) {
  const { base, readKey, experiment } = config;
  const { screen, reads, targets } = document;
  const moduleUrl = base + '/geecs/v1/screens/' + encodeURIComponent(experiment);
  const addresses = [...new Set([...reads, ...targets])];
  const names = [
    ...new Set(addresses.filter((a) => a.startsWith('geecs://')).map((a) => a.slice(8).split('/')[0])),
  ];
  const query = new URLSearchParams(names.map((name) => ['device', name]));
  const watches = new Map(),
    formulas = new Map(),
    results = new Map();
  let devices = {},
    missingDevices = [],
    gatewayRosterUnavailable = false,
    missingRoles = [],
    online = false,
    closed = false,
    timer,
    frame;
  const controller = new AbortController();
  function changed() {
    if (!closed && !frame)
      frame = requestAnimationFrame(() => {
        frame = 0;
        onChange();
      });
  }
  const href = new URL(base + '/hare/v1/ws/pvs', location.href);
  href.protocol = href.protocol === 'https:' ? 'wss:' : 'ws:';
  const hare = new HarePVService({ url: href.href, apiKey: readKey, onStatusChange: changed });
  const engine = new FormulaEngineService({
    baseUrl: base,
    apiKey: readKey,
    onStatusChange(status) {
      if (status !== 'connected') results.clear();
      changed();
    },
  });
  const commands = commandSession({
    locks: commandLocks,
    base,
    readKey,
    experiment,
    changed,
    confirmHazard: (target, value, detail) => window.confirm([detail, target + ' ← ' + value].join('\n')),
  });

  function pvName(address) {
    if (!address.startsWith('geecs://')) return address;
    const role = roleFor(devices, address);
    return role && role.read !== 'never' ? role.pv : null;
  }
  function sample(address) {
    const pv = pvName(address);
    const data = pv && hare.getSnapshot(pv);
    if (!online || !data?.connected || data.displayValue === '---' || data.severity > 2) return inactive;
    const entry = address.startsWith('geecs://') && roleFor(devices, address);
    let value = data.value;
    if (entry?.text === 'char_array' && Array.isArray(value)) {
      const end = value.indexOf(0);
      value = new TextDecoder().decode(Uint8Array.from(end < 0 ? value : value.slice(0, end)));
    }
    if (typeof value !== 'string' && !Number.isFinite(value)) return inactive;
    const device = entry && devices[address.slice(8).split('/')[0]];
    if (entry && (!Object.hasOwn(entry, 'verdict') || !device.source)) return inactive;
    const fallback = device?.source === 'gateway' ? device.state ?? 'unknown'
      : entry?.read === 'monitor' ? 'unknown' : 'live';
    const roleState = entry && (entry.verdict ?? fallback);
    const verdict = roleState === 'live' && device.heartbeat ? device.heartbeat : roleState;
    if (data.severity === 2) {
      const current = entry?.read === 'monitor' && device?.source === 'native'
        ? entry.majorCurrent === true && verdict === 'error'
        : !verdict || verdict === 'live';
      if (!current || !Number.isInteger(value)) return inactive;
      return { ...inactive, majorValue: value };
    }
    if (verdict && !['stale', 'live'].includes(verdict)) return inactive;
    return {
      value,
      enumLabel: data.enumChoices?.[value],
      precision: Math.min(15, Math.max(0, data.precision || 0)),
      units: data.units || entry?.units || '',
      state: verdict || 'live',
    };
  }
  function syncBindings() {
    const wanted = new Set(reads.map(pvName).filter(Boolean));
    for (const [pv, stop] of watches)
      if (!wanted.has(pv)) {
        stop();
        watches.delete(pv);
      }
    for (const pv of wanted) if (!watches.has(pv)) watches.set(pv, hare.subscribe(pv, changed));
    for (const spec of screen.formulas ?? []) {
      const bindings = Object.fromEntries(Object.entries(spec.bindings).map(([key, a]) => [key, pvName(a)]));
      const signature = JSON.stringify(bindings);
      if (formulas.get(spec.name)?.signature === signature) continue;
      formulas.get(spec.name)?.stop();
      results.delete(spec.name);
      const stop = Object.values(bindings).every(Boolean)
        ? engine.subscribe(
            {
              kind: 'scalar',
              expression: toWireExpression(spec.expression, Object.keys(bindings)),
              bindings,
            },
            {
              onResult({ scalar }) {
                if (
                  scalar &&
                  Number.isFinite(scalar.value) &&
                  ['NO_ALARM', 'MINOR'].includes(scalar.severity)
                )
                  results.set(spec.name, scalar.value);
                else results.delete(spec.name);
                changed();
              },
              onError() {
                results.delete(spec.name);
                changed();
              },
            },
          )
        : () => {};
      formulas.set(spec.name, { signature, stop });
    }
  }
  async function poll() {
    try {
      const res = await fetch(moduleUrl + '/state?' + query, {
        headers: { 'X-API-Key': readKey },
        cache: 'no-store',
        signal: AbortSignal.any([controller.signal, AbortSignal.timeout(2500)]),
      });
      if (!res.ok) throw new Error('Module unavailable');
      const state = await res.json();
      if (state.experiment !== experiment || !state.devices) throw new Error('Experiment mismatch');
      if (closed) return;
      devices = state.devices;
      gatewayRosterUnavailable = state.gatewayRosterUnavailable === true;
      missingDevices = state.missingDevices ?? [];
      missingRoles = addresses.filter(address => address.startsWith('geecs://') &&
        devices[address.slice(8).split('/')[0]] && !roleFor(devices, address));
      online = true;
    } catch {
      online = false;
      devices = {};
    }
    if (closed) return;
    syncBindings();
    if (hare.status === 'idle') hare.connect();
    changed();
    timer = setTimeout(poll, 1000);
  }
  if (screen.formulas?.length) engine.connect();
  poll();
  // The renderer can only observe PVs. All operator intents pass through commandSession.
  const pv = {
    getSnapshot(address) {
      return hare.getSnapshot(pvName(address)) ?? DISCONNECTED_PV;
    },
    subscribe(address, listener) {
      const name = pvName(address);
      if (name) return hare.subscribe(name, listener);
      listener(DISCONNECTED_PV);
      return () => {};
    },
    put() {
      throw new Error('Use an operator control');
    },
  };
  function formulaValue(name) {
    const formula = screen.formulas.find(f => f.name === name);
    if (Object.values(formula.bindings).every(address => sample(address).state === 'live'))
      return results.get(name);
  }
  function available(target) {
    return online && roleFor(devices, target)?.writable && hare.isConnected;
  }
  return {
    pv,
    snapshot(operator) {
      return {
        screen: { ...screen, root: resolveDrawing(screen.root, formulaValue) },
        channels: Object.fromEntries(reads.map((a) => [a, sample(a)])),
        targets: operator.trim() ? targets.filter(available) : [],
        locked: Object.fromEntries(commands.locks),
        drawingAvailable: true,
        online,
        missingDevices,
        gatewayRosterUnavailable,
        missingRoles,
      };
    },
    send(target, value, operator) {
      if (!targets.includes(target) || !available(target))
        return { code: 'refused', message: 'Target unavailable' };
      return commands.send(target, value, operator);
    },
    close() {
      closed = true;
      controller.abort();
      clearTimeout(timer);
      cancelAnimationFrame(frame);
      for (const stop of watches.values()) stop();
      for (const { stop } of formulas.values()) stop();
      hare.disconnect();
      engine.dispose();
    },
  };
}
