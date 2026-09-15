import {
  labels,
  type Flow,
  type InspectNode,
  type Kind,
  type Method,
  type WorkspaceMode,
} from './inspection';

export const yoloAugmentationKinds = new Set<Kind>([
  'augment_mosaic',
  'augment_mixup',
  'augment_cutmix',
  'augment_hsv',
]);

export const augmentationKinds = new Set<Kind>([
  'augment_flip',
  'augment_rotate',
  'augment_color',
  ...yoloAugmentationKinds,
]);

export const NODE_GROUPS: { label: string; kinds: Kind[] }[] = [
  { label: '資料', kinds: ['train_input', 'input'] },
  {
    label: '影像處理',
    kinds: [
      'align',
      'crop',
      'image_adjust',
      'denoise',
      'grayscale',
      'clahe',
      'preprocess',
    ],
  },
  {
    label: '訓練',
    kinds: ['train_patchcore', 'train_classifier', 'train_detector'],
  },
  {
    label: '檢測與判定',
    kinds: [
      'memory_bank',
      'patchcore',
      'classifier',
      'detector',
      'detection_filter',
      'classification_decision',
      'detection_decision',
      'threshold',
      'result',
    ],
  },
  {
    label: '資料擴增（分類／YOLO）',
    kinds: ['augment_flip', 'augment_rotate', 'augment_color'],
  },
  { label: 'YOLO 訓練時擴增', kinds: [...yoloAugmentationKinds] },
  { label: '完成', kinds: ['validation', 'publish'] },
];

export function availableNodeGroups(
  method: Method,
  mode: WorkspaceMode,
  flow: Pick<Flow, 'nodes'>,
) {
  return NODE_GROUPS.map((group) => ({
    ...group,
    kinds: group.kinds.filter((kind) =>
      mode === 'train'
        ? !!modelMethods[kind] ||
          nodeInsertionIssue(kind, method, mode) === null
        : flow.nodes.some((node) => node.data.kind === kind),
    ),
  })).filter((group) => group.kinds.length > 0);
}

const stage: Partial<Record<Kind, number>> = {
  train_input: 0,
  input: 0,
  align: 1,
  crop: 2,
  image_adjust: 3,
  denoise: 3,
  grayscale: 3,
  clahe: 3,
  preprocess: 4,
  augment_flip: 4.5,
  augment_rotate: 4.5,
  augment_color: 4.5,
  augment_mosaic: 4.6,
  augment_mixup: 4.6,
  augment_cutmix: 4.6,
  augment_hsv: 4.6,
  train_patchcore: 5,
  train_classifier: 5,
  train_detector: 5,
  validation: 6,
  publish: 7,
};
const modelMethods: Partial<Record<Kind, Method>> = {
  train_patchcore: 'patchcore',
  train_classifier: 'classifier',
  train_detector: 'detector',
};
const methodNames: Record<Method, string> = {
  patchcore: 'PatchCore',
  classifier: '影像分類',
  detector: '物件偵測',
};

export function nodeInsertionIssue(
  kind: Kind,
  method: Method,
  mode: WorkspaceMode,
  flow?: Pick<Flow, 'nodes'>,
): string | null {
  if (mode === 'inference')
    return 'Inference 載入已保存的固定版本；請切換到 Train 編輯流程。';
  if (yoloAugmentationKinds.has(kind) && method !== 'detector')
    return '此擴增節點僅適用於 YOLO 物件偵測訓練。';
  if (augmentationKinds.has(kind) && method === 'patchcore')
    return '資料擴增僅適用於分類與 YOLO 訓練。';
  const nodeMethod = modelMethods[kind];
  const existingTraining = flow?.nodes.find(
    (node) => modelMethods[node.data.kind],
  );
  if (nodeMethod && existingTraining && existingTraining.data.kind !== kind)
    return `流程已加入「${labels[existingTraining.data.kind]}」，同一流程只能使用一種訓練節點。`;
  if (nodeMethod && nodeMethod !== method)
    return `請選用「${methodNames[nodeMethod]}」預建流程，再加入此訓練節點。`;
  if (kind === 'reference' || kind === 'pixel_compare')
    return '此節點供已保存或舊版檢測流程使用，不支援加入 Train；定位參考請在模板定位節點設定。';
  if (kind === 'feature_extract' || kind === 'coreset')
    return '此舊版節點已整合到 PatchCore 建庫，請使用 PatchCore 預建流程。';
  if (kind === 'input' || stage[kind] === undefined)
    return '此節點用於檢測；完成 Train 並保存版本後，在 Inference 載入。';
  return null;
}

// Only splice a complete, unambiguous linear draft. Other components (such
// as a saved reference node) stay untouched; disconnected train stages do not
// imply an execution order and must be connected by the user.
function orderedStages(flow: Flow): InspectNode[] | null {
  const candidates = flow.nodes.filter((n) => stage[n.data.kind] !== undefined);
  if (!candidates.length) return null;
  const byId = new Map(flow.nodes.map((n) => [n.id, n]));
  if (byId.size !== flow.nodes.length) return null;
  const roots = candidates.filter(
    (n) => !flow.edges.some((e) => e.target === n.id),
  );
  if (roots.length !== 1) return null;
  const ordered: InspectNode[] = [];
  const visited = new Set<string>();
  let current: InspectNode | undefined = roots[0];
  while (current) {
    if (visited.has(current.id) || stage[current.data.kind] === undefined)
      return null;
    visited.add(current.id);
    const incoming = flow.edges.filter((e) => e.target === current?.id);
    if (incoming.length !== (ordered.length ? 1 : 0)) return null;
    const previous = ordered.at(-1);
    if (previous) {
      const previousStage = stage[previous.data.kind]!;
      const currentStage = stage[current.data.kind]!;
      if (
        currentStage < previousStage ||
        (currentStage === previousStage &&
          currentStage !== 3 &&
          currentStage !== 4.5 &&
          currentStage !== 4.6)
      )
        return null;
    }
    ordered.push(current);
    const outgoing = flow.edges.filter((e) => e.source === current?.id);
    if (outgoing.length > 1) return null;
    if (!outgoing.length) break;
    current = byId.get(outgoing[0].target);
    if (!current) return null;
  }
  return ordered.length === candidates.length ? ordered : null;
}

function defaultData(flow: Flow, kind: Kind): InspectNode['data'] {
  const preprocessing = flow.nodes.find((n) => n.data.kind === 'preprocess');
  const training = flow.nodes.find((n) => modelMethods[n.data.kind]);
  const model = training?.data.kind ?? kind;
  const size =
    preprocessing?.data.size ??
    training?.data.size ??
    (model === 'train_classifier'
      ? 224
      : model === 'train_detector'
        ? 640
        : 256);
  const data: InspectNode['data'] = { kind, label: labels[kind], size };
  if (augmentationKinds.has(kind)) data.augment_probability = 1;
  if (yoloAugmentationKinds.has(kind))
    data.augment_probability = kind === 'augment_mosaic' ? 0.5 : 0.1;
  if (kind === 'augment_hsv') {
    data.augment_probability = 1;
    data.hsv_h = 0.015;
    data.hsv_s = 0.4;
    data.hsv_v = 0.2;
  }
  if (kind === 'augment_flip') data.flip_axis = 'horizontal';
  if (kind === 'augment_rotate') data.rotation_angle = 90;
  if (kind === 'augment_color') {
    data.augment_brightness = 20;
    data.augment_contrast = 0.2;
  }
  if (kind === 'align') data.match_threshold = 0.7;
  if (kind === 'image_adjust') {
    data.brightness = 0;
    data.contrast = 1;
  }
  if (kind === 'denoise') data.blur_kernel = 3;
  if (kind === 'clahe') {
    data.clip_limit = 2;
    data.tile_grid_size = 8;
  }
  return data;
}

const width = (node: InspectNode) => node.measured?.width ?? node.width ?? 220;
const height = (node: InspectNode) =>
  node.measured?.height ?? node.height ?? 120;
const spacing = (node: InspectNode) => Math.max(240, width(node) + 20);
function overlaps(a: InspectNode, b: InspectNode) {
  return (
    a.position.x < b.position.x + width(b) + 20 &&
    a.position.x + width(a) + 20 > b.position.x &&
    a.position.y < b.position.y + height(b) + 20 &&
    a.position.y + height(a) + 20 > b.position.y
  );
}

export function insertWorkflowNode(
  flow: Flow,
  kind: Kind,
  id: string,
  selectedId: string | null = null,
): Flow {
  if (flow.nodes.some((n) => n.id === id || n.data.kind === kind)) return flow;
  if (modelMethods[kind] && flow.nodes.some((n) => modelMethods[n.data.kind]))
    return flow;
  const ordered = orderedStages(flow);
  const rank = stage[kind];
  let insertion = -1;
  if (
    ordered &&
    rank !== undefined &&
    !ordered.some(
      (n) =>
        rank !== 3 &&
        rank !== 4.5 &&
        rank !== 4.6 &&
        stage[n.data.kind] === rank,
    )
  ) {
    insertion = ordered.findIndex((n) => stage[n.data.kind]! > rank);
    if (insertion === -1) insertion = ordered.length;
    if (rank === 3 || rank === 4.5 || rank === 4.6) {
      const selected = ordered.findIndex(
        (n) => n.id === selectedId && stage[n.data.kind] === rank,
      );
      if (selected !== -1) insertion = selected + 1;
    }
  }
  const before = insertion > 0 ? ordered?.[insertion - 1] : undefined;
  const after = insertion >= 0 ? ordered?.[insertion] : undefined;
  const added: InspectNode = {
    id,
    type: 'inspection',
    position: before
      ? { x: before.position.x + spacing(before), y: before.position.y }
      : after
        ? { x: after.position.x - 240, y: after.position.y }
        : {
            x: flow.nodes.length
              ? Math.max(...flow.nodes.map((n) => n.position.x + spacing(n)))
              : 60,
            y: 240,
          },
    data: defaultData(flow, kind),
  };
  const downstream = new Set(
    after ? ordered!.slice(insertion).map((n) => n.id) : [],
  );
  const stationary = flow.nodes.filter((n) => !downstream.has(n.id));
  while (stationary.some((n) => overlaps(added, n))) added.position.y += 140;
  let shift = after
    ? Math.max(0, added.position.x + spacing(added) - after.position.x)
    : 0;
  if (shift > 0) shift = Math.max(240, shift);
  let nodes = flow.nodes;
  if (after) {
    // Shift the entire downstream chain together; find enough free space for
    // it without moving unrelated draft nodes or changing their connections.
    while (true) {
      const moved = flow.nodes.map((n) =>
        downstream.has(n.id) && shift > 0
          ? { ...n, position: { ...n.position, x: n.position.x + shift } }
          : n,
      );
      const blocked = moved.some(
        (n) =>
          downstream.has(n.id) &&
          [added, ...stationary].some((other) => overlaps(n, other)),
      );
      if (!blocked) {
        nodes = moved;
        break;
      }
      shift += 240;
    }
  }

  let edges = flow.edges;
  const edgeId = (suffix: string) => {
    const prefix = `${id}-${suffix}`;
    let value = prefix;
    let index = 1;
    while (flow.edges.some((e) => e.id === value))
      value = `${prefix}-${index++}`;
    return value;
  };
  if (before && after) {
    const original = flow.edges.find(
      (e) => e.source === before.id && e.target === after.id,
    )!;
    const incoming = { ...original, id: edgeId('in'), target: id };
    const outgoing = { ...original, source: id };
    delete incoming.targetHandle;
    delete outgoing.sourceHandle;
    edges = [
      ...flow.edges.map((e) => (e === original ? outgoing : e)),
      incoming,
    ];
  } else if (before) {
    edges = [
      ...flow.edges,
      { id: edgeId('in'), source: before.id, target: id },
    ];
  } else if (after) {
    edges = [
      ...flow.edges,
      { id: edgeId('out'), source: id, target: after.id },
    ];
  }
  return { nodes: [...nodes, added], edges };
}

export function removeWorkflowNode(flow: Flow, id: string): Flow {
  if (!flow.nodes.some((n) => n.id === id)) return flow;
  const nodes = flow.nodes.filter((n) => n.id !== id);
  const incoming = flow.edges.filter((e) => e.target === id);
  const outgoing = flow.edges.filter((e) => e.source === id);
  const edges = flow.edges.filter((e) => e.source !== id && e.target !== id);
  if (incoming.length !== 1 || outgoing.length !== 1) return { nodes, edges };
  const before = incoming[0];
  const after = outgoing[0];
  if (
    before.source === after.target ||
    !nodes.some((n) => n.id === before.source) ||
    !nodes.some((n) => n.id === after.target) ||
    edges.some((e) => e.source === before.source && e.target === after.target)
  )
    return { nodes, edges };

  // A malformed draft may already contain a return path. Removing a stage
  // should remove that cycle, not recreate it with the replacement edge.
  const visited = new Set<string>();
  const pending = [after.target];
  while (pending.length) {
    const current = pending.pop()!;
    if (current === before.source) return { nodes, edges };
    if (visited.has(current)) continue;
    visited.add(current);
    pending.push(
      ...edges.filter((e) => e.source === current).map((e) => e.target),
    );
  }
  const joined = { ...before, ...after, source: before.source };
  delete joined.sourceHandle;
  delete joined.targetHandle;
  if (before.sourceHandle !== undefined)
    joined.sourceHandle = before.sourceHandle;
  if (after.targetHandle !== undefined)
    joined.targetHandle = after.targetHandle;
  // Retaining the outgoing edge's place also restores edge ordering after an
  // insertion followed by removal, which avoids a spurious saved-flow change.
  const restored = flow.edges.flatMap((edge) => {
    if (edge === after) return [joined];
    if (edge.source === id || edge.target === id) return [];
    return [edge];
  });
  return { nodes, edges: restored };
}
