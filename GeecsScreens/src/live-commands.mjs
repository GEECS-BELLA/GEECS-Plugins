// The browser read key goes only to the module's gated put route.
export function commandSession({ base, experiment, readKey, changed, confirmHazard }) {
  const locks = new Map();
  return {
    locks,
    async send(target, value, operator) {
      if (locks.has(target)) return { code: 'refused', message: locks.get(target) };
      if (!operator.trim() || !Number.isFinite(value))
        return { code: 'refused', message: 'Operator and numeric value required' };
      const [device, role, axis] = target.slice('geecs://'.length).split('/');
      locks.set(target, 'Pending');
      changed();
      const url =
        base +
        '/geecs/v1/devices/' +
        encodeURIComponent(device) +
        '/put?' +
        new URLSearchParams({ experiment });
      const post = async (confirm) => {
        const response = await fetch(url, {
          method: 'POST',
          redirect: 'error',
          signal: AbortSignal.timeout(45000),
          headers: { 'Content-Type': 'application/json', 'X-API-Key': readKey },
          body: JSON.stringify({ role, axis, value, operator: operator.trim(), confirm }),
        });
        return { status: response.status, answer: await response.json() };
      };
      try {
        let { status, answer } = await post(false);
        if (
          status === 428 &&
          answer.code === 'confirm_required' &&
          confirmHazard(target, value, answer.detail)
        ) {
          ({ status, answer } = await post(true));
        }
        if (status === 200 && answer.outcome === 'accepted') {
          if (answer.settled === false) {
            locks.set(target, 'Dispatched · not settled');
            return { code: 'attempted', message: locks.get(target) };
          }
          return { code: 'accepted', message: answer.detail || 'Accepted' };
        }
        if (['denied', 'refused'].includes(answer.outcome) || answer.code === 'experiment_mismatch') {
          return {
            code: 'refused',
            message: [answer.outcome ?? 'Refused', answer.code, answer.detail].filter(Boolean).join(' · '),
          };
        }
        throw new Error('Unrecognized reply');
      } catch {
        locks.set(target, 'Outcome unknown · Read the device and the journal before repeating it.');
        return { code: 'unknown', message: locks.get(target) };
      } finally {
        if (locks.get(target) === 'Pending') locks.delete(target);
        changed();
      }
    },
  };
}
