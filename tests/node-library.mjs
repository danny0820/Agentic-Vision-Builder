import assert from 'node:assert/strict';
import { register } from 'node:module';

// Resolve the app's extensionless TypeScript import for Node's native TS runner.
register(
  `data:text/javascript,${encodeURIComponent(`
    export async function resolve(specifier, context, nextResolve) {
      if (specifier === './inspection' && context.parentURL?.endsWith('/node-library.ts')) {
        return nextResolve('./inspection.ts', context);
      }
      return nextResolve(specifier, context);
    }
  `)}`,
  import.meta.url,
);
const {
  NODE_GROUPS,
  availableNodeGroups,
  nodeInsertionIssue,
  insertWorkflowNode,
  removeWorkflowNode,
} = await import('../lib/node-library.ts');

const node = (id, kind, x, data = {}) => ({
  id,
  type: 'inspection',
  position: { x, y: 240 },
  data: { kind, label: `saved ${kind}`, ...data },
});
const chain = (kinds) => ({
  nodes: kinds.map((kind, i) => node(kind, kind, 60 + i * 270)),
  edges: kinds.slice(1).map((kind, i) => ({
    id: `edge-${i}`,
    source: kinds[i],
    target: kind,
  })),
});
const order = (flow) => {
  const root = flow.nodes.find(
    (n) => !flow.edges.some((e) => e.target === n.id),
  );
  const result = [];
  let current = root;
  while (current) {
    assert.ok(!result.includes(current.id), 'insertion must not create cycles');
    result.push(current.id);
    const outgoing = flow.edges.filter((e) => e.source === current.id);
    assert.ok(outgoing.length <= 1, 'insertion must not create branches');
    current = flow.nodes.find((n) => n.id === outgoing[0]?.target);
  }
  assert.equal(result.length, flow.nodes.length);
  return result;
};
const overlap = (a, b) =>
  Math.abs(a.position.x - b.position.x) < 240 &&
  Math.abs(a.position.y - b.position.y) < 140;

const kinds = NODE_GROUPS.flatMap((group) => group.kinds);
const active = [
  'train_input',
  'input',
  'align',
  'crop',
  'image_adjust',
  'denoise',
  'grayscale',
  'clahe',
  'augment_flip',
  'augment_rotate',
  'augment_color',
  'augment_mosaic',
  'augment_mixup',
  'augment_cutmix',
  'augment_hsv',
  'preprocess',
  'train_patchcore',
  'train_classifier',
  'train_detector',
  'memory_bank',
  'patchcore',
  'classifier',
  'detector',
  'detection_filter',
  'classification_decision',
  'detection_decision',
  'threshold',
  'result',
  'validation',
  'publish',
];
assert.deepEqual(new Set(kinds), new Set(active));
assert.equal(kinds.length, active.length, 'each active kind appears once');
const visible = (method, mode, flow = { nodes: [] }) =>
  availableNodeGroups(method, mode, flow).flatMap((group) => group.kinds);
assert.deepEqual(visible('patchcore', 'train'), [
  'train_input',
  'align',
  'crop',
  'image_adjust',
  'denoise',
  'grayscale',
  'clahe',
  'preprocess',
  'train_patchcore',
  'train_classifier',
  'train_detector',
  'validation',
  'publish',
]);
assert.ok(visible('classifier', 'train').includes('train_patchcore'));
assert.ok(visible('classifier', 'train').includes('train_classifier'));
for (const method of ['patchcore', 'classifier', 'detector']) {
  const trainingFlow = chain([`train_${method}`]);
  for (const other of ['patchcore', 'classifier', 'detector']) {
    if (other === method) continue;
    assert.match(
      nodeInsertionIssue(`train_${other}`, method, 'train', trainingFlow),
      /只能使用一種/,
    );
    assert.equal(
      insertWorkflowNode(trainingFlow, `train_${other}`, 'new'),
      trainingFlow,
    );
  }
}
assert.deepEqual(
  visible('patchcore', 'inference', {
    nodes: [node('bank', 'memory_bank', 0), node('score', 'patchcore', 10)],
  }),
  ['memory_bank', 'patchcore'],
);
for (const method of ['patchcore', 'classifier', 'detector']) {
  for (const kind of kinds) {
    assert.ok(nodeInsertionIssue(kind, method, 'inference'));
  }
  for (const kind of [
    'train_input',
    'align',
    'crop',
    'image_adjust',
    'denoise',
    'grayscale',
    'clahe',
    'preprocess',
    'validation',
    'publish',
    `train_${method}`,
  ]) {
    assert.equal(nodeInsertionIssue(kind, method, 'train'), null);
  }
  for (const kind of [
    'input',
    'reference',
    'memory_bank',
    'patchcore',
    'classifier',
    'detector',
    'threshold',
    'pixel_compare',
    'result',
    'feature_extract',
    'coreset',
  ]) {
    assert.ok(nodeInsertionIssue(kind, method, 'train'));
  }
}
assert.match(
  nodeInsertionIssue('train_detector', 'classifier', 'train'),
  /預建流程/,
);

const base = chain([
  'train_input',
  'crop',
  'preprocess',
  'train_patchcore',
  'validation',
  'publish',
]);
base.nodes.find((n) => n.id === 'preprocess').data.size = 512;
base.edges[1] = {
  ...base.edges[1],
  label: 'saved connection',
  animated: true,
  style: { stroke: '#123456' },
  data: { note: 'preserve' },
  targetHandle: 'saved-input',
};
const before = structuredClone(base);
const adjusted = insertWorkflowNode(base, 'image_adjust', 'adjust');
assert.deepEqual(order(adjusted), [
  'train_input',
  'crop',
  'adjust',
  'preprocess',
  'train_patchcore',
  'validation',
  'publish',
]);
assert.deepEqual(adjusted.nodes.find((n) => n.id === 'adjust').data, {
  kind: 'image_adjust',
  label: '亮度／對比',
  size: 512,
  brightness: 0,
  contrast: 1,
});
assert.deepEqual(base, before, 'input flow must remain immutable');
for (const original of base.nodes) {
  assert.deepEqual(
    adjusted.nodes.find((n) => n.id === original.id).data,
    original.data,
  );
}
assert.deepEqual(
  adjusted.edges.find((e) => e.id === 'edge-1'),
  {
    ...base.edges[1],
    source: 'adjust',
  },
);
for (const a of adjusted.nodes) {
  for (const b of adjusted.nodes) {
    if (a.id !== b.id) assert.ok(!overlap(a, b), `${a.id} overlaps ${b.id}`);
  }
}
assert.ok(
  adjusted.nodes.find((n) => n.id === 'preprocess').position.x -
    base.nodes.find((n) => n.id === 'preprocess').position.x >=
    240,
);

const aligned = insertWorkflowNode(base, 'align', 'align');
assert.deepEqual(order(aligned), [
  'train_input',
  'align',
  'crop',
  'preprocess',
  'train_patchcore',
  'validation',
  'publish',
]);
assert.equal(
  aligned.nodes.find((n) => n.id === 'align').data.match_threshold,
  0.7,
);
const blurred = insertWorkflowNode(adjusted, 'denoise', 'blur');
const gray = insertWorkflowNode(blurred, 'grayscale', 'gray', 'adjust');
assert.deepEqual(order(gray), [
  'train_input',
  'crop',
  'adjust',
  'gray',
  'blur',
  'preprocess',
  'train_patchcore',
  'validation',
  'publish',
]);
assert.equal(blurred.nodes.find((n) => n.id === 'blur').data.blur_kernel, 3);
const enhanced = insertWorkflowNode(gray, 'clahe', 'clahe');
assert.equal(enhanced.nodes.find((n) => n.id === 'clahe').data.clip_limit, 2);
assert.equal(
  enhanced.nodes.find((n) => n.id === 'clahe').data.tile_grid_size,
  8,
);

// Array order and canvas positions do not define execution order.
const shuffled = { ...base, nodes: [...base.nodes].reverse() };
assert.deepEqual(order(insertWorkflowNode(shuffled, 'denoise', 'blur')), [
  'train_input',
  'crop',
  'blur',
  'preprocess',
  'train_patchcore',
  'validation',
  'publish',
]);
for (const missing of [
  'train_input',
  'crop',
  'preprocess',
  'train_patchcore',
  'validation',
  'publish',
]) {
  const partial = chain(
    [
      'train_input',
      'crop',
      'preprocess',
      'train_patchcore',
      'validation',
      'publish',
    ].filter((kind) => kind !== missing),
  );
  assert.deepEqual(order(insertWorkflowNode(partial, missing, missing)), [
    'train_input',
    'crop',
    'preprocess',
    'train_patchcore',
    'validation',
    'publish',
  ]);
}
const empty = { nodes: [], edges: [] };
const root = insertWorkflowNode(empty, 'train_input', 'root');
assert.equal(root.nodes.length, 1);
assert.deepEqual(root.edges, []);
assert.deepEqual(empty, { nodes: [], edges: [] });
assert.equal(
  insertWorkflowNode(base, 'denoise', 'crop'),
  base,
  'duplicate IDs are ignored',
);

const broken = {
  nodes: [node('a', 'train_input', 60), node('b', 'crop', 330)],
  edges: [],
};
const detached = insertWorkflowNode(broken, 'preprocess', 'pre');
assert.deepEqual(
  detached.edges,
  broken.edges,
  'do not repair disconnected drafts',
);
const branched = {
  ...base,
  nodes: [...base.nodes, node('other', 'crop', 60)],
  edges: [
    ...base.edges,
    { id: 'branch', source: 'train_input', target: 'other' },
  ],
};
assert.deepEqual(
  insertWorkflowNode(branched, 'denoise', 'blur').edges,
  branched.edges,
);
const cycle = {
  ...base,
  edges: [
    ...base.edges,
    { id: 'cycle', source: 'publish', target: 'train_input' },
  ],
};
assert.deepEqual(
  insertWorkflowNode(cycle, 'denoise', 'blur').edges,
  cycle.edges,
);

// Shifting a downstream chain must not move it onto an unrelated draft node.
const occupied = {
  ...base,
  nodes: [...base.nodes, node('reference', 'reference', 1140)],
};
const moved = insertWorkflowNode(occupied, 'denoise', 'blur');
const unchangedReference = moved.nodes.find((n) => n.id === 'reference');
assert.deepEqual(unchangedReference, occupied.nodes.at(-1));
for (const existing of moved.nodes.filter((n) => n.id !== 'reference')) {
  assert.ok(!overlap(existing, unchangedReference));
}

const removed = removeWorkflowNode(adjusted, 'adjust');
assert.deepEqual(order(removed), order(base));
assert.deepEqual(
  removed.edges,
  base.edges,
  'removal restores saved edge metadata',
);
assert.equal(adjusted.nodes.length, 7, 'removal must not mutate the input');
assert.equal(removeWorkflowNode(base, 'missing'), base);
assert.deepEqual(order(removeWorkflowNode(base, 'train_input')), [
  'crop',
  'preprocess',
  'train_patchcore',
  'validation',
  'publish',
]);
assert.deepEqual(order(removeWorkflowNode(base, 'publish')), [
  'train_input',
  'crop',
  'preprocess',
  'train_patchcore',
  'validation',
]);
const forkedNode = {
  ...base,
  nodes: [...base.nodes, node('other', 'reference', 60)],
  edges: [...base.edges, { id: 'extra', source: 'crop', target: 'other' }],
};
const removedBranch = removeWorkflowNode(forkedNode, 'crop');
assert.deepEqual(
  removedBranch.edges,
  forkedNode.edges.filter((e) => e.source !== 'crop' && e.target !== 'crop'),
);
const shortcut = {
  ...adjusted,
  edges: [
    ...adjusted.edges,
    { id: 'direct', source: 'crop', target: 'preprocess' },
  ],
};
assert.equal(
  removeWorkflowNode(shortcut, 'adjust').edges.filter(
    (e) => e.source === 'crop' && e.target === 'preprocess',
  ).length,
  1,
  'removal does not duplicate an existing edge',
);
const loop = {
  nodes: [node('a', 'crop', 60), node('b', 'denoise', 330)],
  edges: [
    { id: 'ab', source: 'a', target: 'b' },
    { id: 'ba', source: 'b', target: 'a' },
  ],
};
assert.deepEqual(removeWorkflowNode(loop, 'b').edges, []);
const cyclic = {
  ...adjusted,
  edges: [
    ...adjusted.edges,
    { id: 'return', source: 'preprocess', target: 'crop' },
  ],
};
assert.ok(
  !removeWorkflowNode(cyclic, 'adjust').edges.some(
    (e) => e.source === 'crop' && e.target === 'preprocess',
  ),
  'removal must not re-create a cycle',
);

console.log(
  'Node library: complete catalog, mode gates, safe insertion, defaults, and immutable placement passed.',
);

for (const method of ['classifier', 'detector']) {
  let flow = chain([
    'train_input',
    'crop',
    'preprocess',
    `train_${method}`,
    'validation',
    'publish',
  ]);
  for (const kind of ['augment_flip', 'augment_rotate', 'augment_color']) {
    assert.ok(visible(method, 'train').includes(kind));
    flow = insertWorkflowNode(flow, kind, kind);
  }
  assert.deepEqual(order(flow), [
    'train_input',
    'crop',
    'preprocess',
    'augment_flip',
    'augment_rotate',
    'augment_color',
    `train_${method}`,
    'validation',
    'publish',
  ]);
  assert.equal(
    flow.nodes.find((n) => n.data.kind === 'augment_flip').data.flip_axis,
    'horizontal',
  );
  assert.ok(nodeInsertionIssue('augment_flip', 'patchcore', 'train'));
  assert.ok(nodeInsertionIssue('augment_flip', method, 'inference'));
}

const nativeKinds = [
  'augment_mosaic',
  'augment_mixup',
  'augment_cutmix',
  'augment_hsv',
];
let nativeFlow = chain([
  'train_input',
  'crop',
  'preprocess',
  'train_detector',
  'validation',
  'publish',
]);
for (const kind of nativeKinds) {
  assert.ok(visible('detector', 'train').includes(kind));
  assert.ok(!visible('classifier', 'train').includes(kind));
  assert.ok(nodeInsertionIssue(kind, 'classifier', 'train'));
  nativeFlow = insertWorkflowNode(nativeFlow, kind, kind);
}
nativeFlow = insertWorkflowNode(nativeFlow, 'augment_flip', 'flip');
assert.deepEqual(order(nativeFlow), [
  'train_input',
  'crop',
  'preprocess',
  'flip',
  ...nativeKinds,
  'train_detector',
  'validation',
  'publish',
]);
