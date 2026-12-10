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
        // Read hazard marks only on a deliberate action. This uses the same policy
        // and role metadata as the existing Control Room device page.
        let targetRole;
        try {
          const response = await fetch(base + '/geecs/v1/devices/' + encodeURIComponent(device), {
            headers: { 'X-API-Key': readKey },
            cache: 'no-store',
            signal: AbortSignal.timeout(2500),
          });
          if (response.ok)
            targetRole = (await response.json()).roles.find(
              (r) => r.role === role && r.axis === (axis ?? null),
            );
        } catch {
          /* No put has been attempted. */
        }
        if (!targetRole?.writable) return { code: 'refused', message: 'Target unavailable' };
        const hazard = targetRole.confirm === 'hazard';
        if (hazard && !confirmHazard(target, value, 'Confirm hazard'))
          return { code: 'cancelled', message: 'Cancelled' };
        let { status, answer } = await post(hazard);
        if (
          !hazard &&
          status === 428 &&
          answer.code === 'confirm_required' &&
          confirmHazard(target, value, answer.detail)
        ) {
          ({ status, answer } = await post(true));
        }
        if (status === 200 && answer.outcome === 'accepted') {
          if (answer.settled === false) {
            return { code: 'attempted', message: 'Dispatched · not settled' };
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
