import type { Flow, InspectNode, Kind } from './inspection';

const processingKinds = new Set<Kind>([
  'image_adjust',
  'denoise',
  'grayscale',
  'clahe',
]);

function connectedImageChain(flow: Flow): InspectNode[] {
  const roots = flow.nodes.filter((node) =>
    ['input', 'train_input'].includes(node.data.kind),
  );
  if (roots.length !== 1)
    throw new Error('影像流程必須有一個圖片入口，才能還原影像處理。');
  const nodes = new Map(flow.nodes.map((node) => [node.id, node]));
  const visited = new Set<string>();
  const chain: InspectNode[] = [];
  let current = roots[0];
  while (current) {
    if (visited.has(current.id))
      throw new Error('影像流程包含循環，無法還原影像處理。');
    visited.add(current.id);
    chain.push(current);
    const outgoing = flow.edges.filter((edge) => edge.source === current.id);
    if (!outgoing.length) return chain;
    const next = nodes.get(outgoing[0].target);
    if (outgoing.length !== 1 || !next)
      throw new Error('影像流程連線不完整或包含分支，無法還原影像處理。');
    current = next;
  }
  return chain;
}

function uniqueId(preferred: string, used: Set<string>): string {
  let id = preferred;
  let suffix = 1;
  while (used.has(id)) id = `${preferred}-${suffix++}`;
  used.add(id);
  return id;
}

// Restore the saved image settings and pixel operations without replacing the
// training template's model nodes or using canvas coordinates as execution order.
export function restoreTrainingProcessing(template: Flow, recipe: Flow): Flow {
  const savedSize = recipe.nodes.find((node) => node.data.kind === 'preprocess')
    ?.data.size;
  const savedMatch = recipe.nodes.find((node) => node.data.kind === 'align')
    ?.data.match_threshold;
  const settingsChanged = template.nodes.some(
    ({ data }) =>
      (data.kind === 'preprocess' &&
        savedSize !== undefined &&
        data.size !== savedSize) ||
      (data.kind === 'align' &&
        savedMatch !== undefined &&
        data.match_threshold !== savedMatch),
  );
  const removeCrop =
    !recipe.nodes.some((node) => node.data.kind === 'crop') &&
    template.nodes.some((node) => node.data.kind === 'crop');
  const processors = recipe.nodes.some((node) =>
    processingKinds.has(node.data.kind),
  )
    ? connectedImageChain(recipe).filter((node) =>
        processingKinds.has(node.data.kind),
      )
    : [];
  if (!processors.length && !settingsChanged && !removeCrop) return template;

  const restored = structuredClone(template);
  for (const { data } of restored.nodes) {
    if (data.kind === 'preprocess' && savedSize !== undefined)
      data.size = savedSize;
    if (data.kind === 'align' && savedMatch !== undefined)
      data.match_threshold = savedMatch;
  }
  if (removeCrop) {
    connectedImageChain(restored);
    for (const crop of restored.nodes.filter(
      (node) => node.data.kind === 'crop',
    )) {
      const incoming = restored.edges.filter((edge) => edge.target === crop.id);
      const outgoing = restored.edges.filter((edge) => edge.source === crop.id);
      if (incoming.length !== 1 || outgoing.length !== 1)
        throw new Error(
          '訓練流程的 ROI 連線不完整，無法還原未裁切的影像流程。',
        );
      outgoing[0].source = incoming[0].source;
      outgoing[0].sourceHandle = incoming[0].sourceHandle;
      restored.edges = restored.edges.filter((edge) => edge !== incoming[0]);
      restored.nodes = restored.nodes.filter((node) => node.id !== crop.id);
    }
  }
  if (!processors.length) return restored;

  const stages = connectedImageChain(restored);
  const index = stages.findIndex((node) => node.data.kind === 'preprocess');
  const before = stages[index - 1];
  const after = stages[index];
  if (
    !before ||
    !after ||
    !['train_input', 'align', 'crop'].includes(before.data.kind)
  )
    throw new Error('訓練流程缺少影像前處理入口，無法還原影像處理。');

  const usedNodeIds = new Set(restored.nodes.map((node) => node.id));
  const added = structuredClone(processors).map((node) => ({
    ...node,
    id: uniqueId(
      usedNodeIds.has(node.id) ? `${node.id}-training` : node.id,
      usedNodeIds,
    ),
  }));
  const bridge = restored.edges.find(
    (edge) => edge.source === before.id && edge.target === after.id,
  )!;
  const sourceHandle = bridge.sourceHandle;
  bridge.source = added[added.length - 1].id;
  bridge.sourceHandle = undefined;
  const usedEdgeIds = new Set(restored.edges.map((edge) => edge.id));
  added.forEach((node, position) => {
    restored.edges.push({
      id: uniqueId(`${node.id}-training-edge`, usedEdgeIds),
      source: position ? added[position - 1].id : before.id,
      target: node.id,
      sourceHandle: position ? undefined : sourceHandle,
    });
  });
  const ordered = [...stages.slice(0, index), ...added, ...stages.slice(index)];
  const origin = stages[0].position;
  ordered.forEach((node, position) => {
    node.position = { x: origin.x + position * 270, y: origin.y };
  });
  restored.nodes.push(...added);
  return restored;
}
