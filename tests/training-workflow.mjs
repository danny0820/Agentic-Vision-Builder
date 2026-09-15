import assert from 'node:assert/strict';
import { restoreTrainingProcessing } from '../lib/training-workflow.ts';

const chain = (entries) => ({
  nodes: entries.map(([id, kind, data = {}], index) => ({
    id,
    type: 'inspection',
    position: { x: 60 + index * 270, y: 240 },
    data: { kind, label: `Saved ${id}`, ...data },
  })),
  edges: entries.slice(1).map(([id], index) => ({
    id: `edge-${index}`,
    source: entries[index][0],
    target: id,
  })),
});
const order = (flow) => {
  const result = [];
  let current = flow.nodes.find((node) =>
    ['input', 'train_input'].includes(node.data.kind),
  );
  while (current) {
    assert.ok(!result.includes(current), 'flow must not contain a cycle');
    result.push(current);
    const edges = flow.edges.filter((edge) => edge.source === current.id);
    assert.ok(edges.length <= 1, 'image chain must not branch');
    current = flow.nodes.find((node) => node.id === edges[0]?.target);
  }
  return result;
};
const template = chain([
  ['input', 'train_input'],
  ['align', 'align', { match_threshold: 0.85 }],
  ['crop', 'crop'],
  ['pre', 'preprocess', { size: 512 }],
  ['model', 'train_patchcore', { size: 512, options: { device: 'cpu' } }],
  ['validate', 'validation'],
  ['publish', 'publish'],
]);
for (const model of ['train_classifier', 'train_detector']) {
  const noCrop = chain([
    ['source', 'train_input'],
    ['pre', 'preprocess'],
    ['model', model],
    ['validate', 'validation'],
    ['publish', 'publish'],
  ]);
  const oldRecipe = chain([
    ['input', 'input'],
    ['source', 'crop'],
    ['adjust', 'image_adjust'],
    ['pre', 'preprocess'],
    ['model', model === 'train_classifier' ? 'classifier' : 'detector'],
  ]);
  const restored = restoreTrainingProcessing(noCrop, oldRecipe);
  assert.deepEqual(
    order(restored).map((node) => node.data.kind),
    [
      'train_input',
      'crop',
      'image_adjust',
      'preprocess',
      model,
      'validation',
      'publish',
    ],
  );
  assert.equal(
    new Set(restored.nodes.map((node) => node.id)).size,
    restored.nodes.length,
  );
}
template.edges[2] = {
  ...template.edges[2],
  targetHandle: 'image',
  sourceHandle: 'output',
  data: { note: ['retained'] },
};
const recipe = chain([
  ['source', 'input'],
  ['region', 'crop'],
  ['model', 'image_adjust', { brightness: 17, contrast: 1.25 }],
  ['smooth', 'denoise', { blur_kernel: 7 }],
  ['again', 'image_adjust', { brightness: -8, contrast: 0.8 }],
  ['mono', 'grayscale', { extra: { values: [1, 2] } }],
  ['detail', 'clahe', { clip_limit: 3.5, tile_grid_size: 12 }],
  ['resize', 'preprocess', { size: 512 }],
  ['score', 'patchcore'],
  ['result', 'result'],
]);
recipe.nodes.push({
  id: 'bank',
  type: 'inspection',
  position: { x: 400, y: 10 },
  data: { kind: 'memory_bank', label: 'Saved model' },
});
recipe.edges.push({
  id: 'bank-edge',
  source: 'bank',
  target: 'score',
  targetHandle: 'memory',
});
// Deliberately detach a processor: only the connected image chain is restored.
recipe.nodes.push({
  id: 'detached',
  type: 'inspection',
  position: { x: -200, y: 10 },
  data: { kind: 'denoise', label: 'Unused', blur_kernel: 15 },
});
recipe.nodes.reverse();
recipe.edges.reverse();
recipe.nodes.forEach((node, index) => {
  node.position = { x: 35 + index * 17, y: 80 + index * 23 };
});
const beforeTemplate = structuredClone(template);
const beforeRecipe = structuredClone(recipe);
const restored = restoreTrainingProcessing(template, recipe);
const ordered = order(restored);
assert.deepEqual(
  ordered.map((node) => node.data.kind),
  [
    'train_input',
    'align',
    'crop',
    'image_adjust',
    'denoise',
    'image_adjust',
    'grayscale',
    'clahe',
    'preprocess',
    'train_patchcore',
    'validation',
    'publish',
  ],
);
assert.equal(restored.nodes.length, ordered.length);
assert.equal(
  new Set(restored.nodes.map((node) => node.id)).size,
  restored.nodes.length,
);
assert.equal(
  new Set(restored.edges.map((edge) => edge.id)).size,
  restored.edges.length,
);
for (const node of beforeTemplate.nodes) {
  assert.deepEqual(
    restored.nodes.find((item) => item.id === node.id).data,
    node.data,
  );
}
assert.deepEqual(
  ordered[3].data,
  recipe.nodes.find((node) => node.id === 'model').data,
);
assert.notEqual(
  ordered[3].id,
  'model',
  'processor must not collide with template model',
);
assert.deepEqual(
  ordered[5].data,
  recipe.nodes.find((node) => node.id === 'again').data,
);
assert.deepEqual(
  restored.edges.find((edge) => edge.id === 'edge-2'),
  { ...template.edges[2], source: 'detail', sourceHandle: undefined },
);
ordered.forEach((node, index) => {
  assert.deepEqual(node.position, { x: 60 + index * 270, y: 240 });
});
assert.deepEqual(template, beforeTemplate);
assert.deepEqual(recipe, beforeRecipe);
ordered[6].data.extra.values.push(3);
restored.nodes.find((node) => node.id === 'model').data.options.device = 'cuda';
restored.edges.find((edge) => edge.id === 'edge-2').data.note.push('changed');
assert.deepEqual(
  template,
  beforeTemplate,
  'restored template data and edges must be independent',
);
assert.deepEqual(
  recipe,
  beforeRecipe,
  'restored processor parameters must be deep copied',
);

const plain = chain([
  ['input', 'input'],
  ['crop', 'crop'],
  ['pre', 'preprocess'],
  ['model', 'classifier'],
]);
template.nodes[0].position = { x: 121, y: 68 };
assert.equal(
  restoreTrainingProcessing(template, plain),
  template,
  'no processors means no layout change',
);
const withoutCrop = chain([
  ['in', 'train_input'],
  ['align', 'align'],
  ['pre', 'preprocess'],
  ['model', 'train_classifier'],
]);
assert.deepEqual(
  order(restoreTrainingProcessing(withoutCrop, recipe)).map(
    (node) => node.data.kind,
  ),
  [
    'train_input',
    'align',
    'crop',
    'image_adjust',
    'denoise',
    'image_adjust',
    'grayscale',
    'clahe',
    'preprocess',
    'train_classifier',
  ],
);
// Exercise a collision with the ID generated for an already-colliding processor.
const collisionTemplate = structuredClone(beforeTemplate);
collisionTemplate.nodes.find((node) => node.id === 'publish').id =
  'model-training';
collisionTemplate.edges.find((edge) => edge.target === 'publish').target =
  'model-training';
collisionTemplate.edges[0].id = 'smooth-training-edge';
const collisionResult = restoreTrainingProcessing(collisionTemplate, recipe);
assert.equal(
  new Set(collisionResult.nodes.map((node) => node.id)).size,
  collisionResult.nodes.length,
);
assert.equal(
  new Set(collisionResult.edges.map((edge) => edge.id)).size,
  collisionResult.edges.length,
);
assert.equal(order(collisionResult).length, collisionResult.nodes.length);

const withoutAlign = chain([
  ['in', 'train_input'],
  ['crop', 'crop'],
  ['pre', 'preprocess'],
  ['model', 'train_detector'],
]);
assert.deepEqual(
  order(restoreTrainingProcessing(withoutAlign, recipe)).map(
    (node) => node.data.kind,
  ),
  [
    'train_input',
    'crop',
    'image_adjust',
    'denoise',
    'image_adjust',
    'grayscale',
    'clahe',
    'preprocess',
    'train_detector',
  ],
);

const detachedOnly = structuredClone(plain);
detachedOnly.nodes.push(recipe.nodes.find((node) => node.id === 'detached'));
assert.equal(restoreTrainingProcessing(template, detachedOnly), template);

const broken = structuredClone(recipe);
broken.edges.push({ id: 'branch', source: 'source', target: 'detached' });
assert.throws(() => restoreTrainingProcessing(template, broken), /分支/);
assert.throws(
  () => restoreTrainingProcessing({ nodes: [], edges: [] }, recipe),
  /圖片入口/,
);

const defaultTemplate = chain([
  ['input', 'train_input'],
  ['align', 'align', { match_threshold: 0.7, size: 256 }],
  ['crop', 'crop'],
  ['pre', 'preprocess', { size: 256 }],
  ['model', 'train_patchcore', { size: 256 }],
]);
defaultTemplate.nodes[0].position = { x: 120, y: 35 };
const savedSettings = chain([
  ['saved-input', 'input'],
  ['saved-align', 'align', { match_threshold: 0.9, size: 512 }],
  ['saved-crop', 'crop'],
  ['saved-pre', 'preprocess', { size: 512 }],
  ['saved-model', 'patchcore', { size: 512 }],
]);
const beforeDefaults = structuredClone(defaultTemplate);
const beforeSettings = structuredClone(savedSettings);
const configured = restoreTrainingProcessing(defaultTemplate, savedSettings);
assert.equal(configured.nodes.find((node) => node.id === 'pre').data.size, 512);
assert.equal(
  configured.nodes.find((node) => node.id === 'align').data.match_threshold,
  0.9,
);
assert.equal(
  configured.nodes.find((node) => node.id === 'align').data.size,
  256,
);
assert.deepEqual(
  configured.nodes.find((node) => node.id === 'model'),
  defaultTemplate.nodes.at(-1),
);
configured.nodes.forEach((node, index) => {
  assert.equal(node.id, defaultTemplate.nodes[index].id);
  assert.equal(node.data.kind, defaultTemplate.nodes[index].data.kind);
  assert.equal(node.data.label, defaultTemplate.nodes[index].data.label);
  assert.deepEqual(node.position, defaultTemplate.nodes[index].position);
});
assert.deepEqual(configured.edges, defaultTemplate.edges);
assert.equal(
  restoreTrainingProcessing(configured, savedSettings),
  configured,
  'matching settings without processors preserve template identity',
);
configured.nodes.find((node) => node.id === 'pre').data.size = 768;
assert.deepEqual(defaultTemplate, beforeDefaults);
assert.deepEqual(savedSettings, beforeSettings);

const savedProcessingSettings = structuredClone(savedSettings);
savedProcessingSettings.nodes.push({
  id: 'saved-gray',
  type: 'inspection',
  position: { x: 100, y: 100 },
  data: { kind: 'grayscale', label: 'Saved grayscale' },
});
savedProcessingSettings.edges.find(
  (edge) => edge.target === 'saved-pre',
).target = 'saved-gray';
savedProcessingSettings.edges.push({
  id: 'gray-pre',
  source: 'saved-gray',
  target: 'saved-pre',
});
const configuredProcessing = restoreTrainingProcessing(
  defaultTemplate,
  savedProcessingSettings,
);
assert.equal(
  configuredProcessing.nodes.find((node) => node.id === 'pre').data.size,
  512,
);
assert.equal(
  configuredProcessing.nodes.find((node) => node.id === 'align').data
    .match_threshold,
  0.9,
);
assert.ok(
  configuredProcessing.nodes.some((node) => node.data.kind === 'grayscale'),
);

// Backend templates include crop even when the saved version intentionally
// bypassed a previously configured, non-full ROI.
for (const aligned of [false, true]) {
  for (const processing of [false, true]) {
    const cropTemplate = chain([
      ['input', 'train_input'],
      ...(aligned ? [['align', 'align']] : []),
      ['crop', 'crop'],
      ['pre', 'preprocess', { size: 256 }],
      ['model', 'train_patchcore', { size: 256 }],
      ['publish', 'publish'],
    ]);
    const incoming = cropTemplate.edges.find((edge) => edge.target === 'crop');
    incoming.sourceHandle = 'upstream-image';
    const outgoing = cropTemplate.edges.find((edge) => edge.source === 'crop');
    outgoing.targetHandle = 'model-image';
    outgoing.data = { note: ['saved template edge'] };
    const uncroppedVersion = {
      roi: { x: 0.2, y: 0.1, w: 0.4, h: 0.6 },
      workflow: chain([
        ['saved-input', 'input'],
        ...(aligned ? [['saved-align', 'align']] : []),
        ...(processing ? [['saved-blur', 'denoise', { blur_kernel: 5 }]] : []),
        ['saved-pre', 'preprocess', { size: 256 }],
        ['saved-model', 'patchcore'],
        ['saved-result', 'result'],
      ]),
    };
    const originalTemplate = structuredClone(cropTemplate);
    const originalVersion = structuredClone(uncroppedVersion);
    const uncropped = restoreTrainingProcessing(
      cropTemplate,
      uncroppedVersion.workflow,
    );
    assert.deepEqual(
      order(uncropped).map((node) => node.data.kind),
      [
        'train_input',
        ...(aligned ? ['align'] : []),
        ...(processing ? ['denoise'] : []),
        'preprocess',
        'train_patchcore',
        'publish',
      ],
      'editing an uncropped version must not reintroduce ROI cropping',
    );
    assert.ok(!uncropped.nodes.some((node) => node.data.kind === 'crop'));
    assert.ok(
      uncropped.edges.every(
        (edge) => edge.source !== 'crop' && edge.target !== 'crop',
      ),
    );
    assert.equal(order(uncropped).length, uncropped.nodes.length);
    assert.equal(
      new Set(uncropped.edges.map((edge) => edge.id)).size,
      uncropped.edges.length,
    );
    assert.deepEqual(
      uncropped.nodes.find((node) => node.id === 'model').data,
      cropTemplate.nodes.find((node) => node.id === 'model').data,
    );
    const restoredEdge = uncropped.edges.find(
      (edge) => edge.id === outgoing.id,
    );
    assert.equal(restoredEdge.target, 'pre');
    assert.equal(restoredEdge.targetHandle, 'model-image');
    assert.deepEqual(restoredEdge.data, outgoing.data);
    if (!processing) {
      assert.equal(restoredEdge.source, aligned ? 'align' : 'input');
      assert.equal(restoredEdge.sourceHandle, 'upstream-image');
      for (const node of uncropped.nodes) {
        assert.deepEqual(
          node.position,
          cropTemplate.nodes.find((item) => item.id === node.id).position,
        );
      }
      assert.equal(
        restoreTrainingProcessing(uncropped, uncroppedVersion.workflow),
        uncropped,
      );
    }
    restoredEdge.data.note.push('local edit');
    assert.deepEqual(cropTemplate, originalTemplate);
    assert.deepEqual(uncroppedVersion, originalVersion);
  }
}

console.log(
  'Training workflow restoration: execution order, repeated kinds, ID collisions, deep copies, and unchanged empty recipes passed.',
);
