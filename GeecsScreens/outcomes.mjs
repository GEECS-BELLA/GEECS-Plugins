// Module outcome codes plus the viewer's lost-response state.
export const outcomes = Object.freeze({
  accepted: { label: 'Accepted' },
  denied: { label: 'Denied' },
  refused: { label: 'Refused' },
  attempted: { label: 'Dispatched · not settled', lock: true },
  unknown: { label: 'Outcome unknown', lock: true },
});
