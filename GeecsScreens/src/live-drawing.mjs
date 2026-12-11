// IR children have absolute design coordinates. Move their positions with their
// parent before the renderer subtracts the parent's resolved origin.
export function resolveDrawing(node, formulaValue, parentDx = 0, parentDy = 0) {
  const geometry = { ...node.geometry };
  for (const rule of node.rules ?? []) {
    const value = formulaValue(rule.formula);
    if (!Number.isFinite(value)) {
      return { ...node, type: 'geecs-unknown', props: { label: node.id }, rules: [], children: [],
        geometry: { ...node.geometry, x: node.geometry.x + parentDx, y: node.geometry.y + parentDy } };
    }
    geometry[rule.targetProperty] = value;
  }
  geometry.x += parentDx;
  geometry.y += parentDy;
  const dx = geometry.x - node.geometry.x;
  const dy = geometry.y - node.geometry.y;
  return { ...node, geometry, rules: [], children: node.children?.map(child => resolveDrawing(child, formulaValue, dx, dy)) };
}
