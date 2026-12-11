import { test, expect } from '@playwright/test';
import { commandSession } from '../src/live-commands.mjs';

test('an in-flight command blocks repeats and an acknowledged dispatch permits Stop on the same target', async () => {
  const original = globalThis.fetch;
  let release;
  const pending = new Promise((resolve) => {
    release = resolve;
  });
  const writes = [];
  globalThis.fetch = async (_url, init) => {
    if (!init.body) return Response.json({ roles: [{ role: 'acquire', axis: null, writable: true }] });
    writes.push(JSON.parse(init.body).value);
    await pending;
    return Response.json({ outcome: 'accepted', settled: false });
  };
  try {
    const options = {
      locks: new Map(),
      base: '',
      experiment: 'Sim',
      readKey: 'fixture',
      changed() {},
      confirmHazard() {
        return false;
      },
    };
    const session = commandSession(options);
    const target = 'geecs://Camera/acquire';
    const start = session.send(target, 1, 'sim');
    expect((await commandSession(options).send(target, 1, 'sim')).code).toBe('refused');
    release();
    expect((await start).code).toBe('attempted');
    expect((await session.send(target, 0, 'sim')).code).toBe('attempted');
    expect(writes).toEqual([1, 0]);
  } finally {
    globalThis.fetch = original;
  }
});
