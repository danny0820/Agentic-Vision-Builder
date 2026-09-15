import assert from 'node:assert/strict';
import {
  reconcileImageSets,
  latestTrainingArtifactId,
  nodeHasVisualOutput,
  latestCalibration,
  trainingRecipeIssue,
  calibrationImageIssue,
  refreshWorkspaceImages,
  assignUploadedImages,
} from '../lib/training-flow.ts';

for (const kind of [
  'train_classifier',
  'train_detector',
  'feature_extract',
  'coreset',
  'train_patchcore',
  'memory_bank',
  'publish',
]) {
  assert.equal(nodeHasVisualOutput(kind, 'train'), false);
}
for (const kind of ['crop', 'preprocess', 'validation']) {
  assert.equal(nodeHasVisualOutput(kind, 'train'), true);
}
assert.equal(nodeHasVisualOutput('memory_bank', 'inference'), false);
assert.equal(nodeHasVisualOutput('classifier', 'inference'), true);
assert.equal(nodeHasVisualOutput('augment_flip', 'train'), false);

const base = { train: ['a', 'b'], calibration: [], test: [] };
assert.deepEqual(
  assignUploadedImages(base, ['new-cal', 'new-cal'], 'calibration'),
  {
    train: ['a', 'b'],
    calibration: ['new-cal'],
    test: [],
  },
);
assert.deepEqual(assignUploadedImages(base, ['new-train'], 'train'), {
  train: ['a', 'b', 'new-train'],
  calibration: [],
  test: [],
});
const edited = { ...base, train: ['b', 'c'] };
const remote = { train: ['a', 'b', 'new'], calibration: ['cal'], test: [] };
assert.deepEqual(
  reconcileImageSets(base, edited, remote, ['a', 'c', 'new', 'cal']),
  {
    train: ['new', 'c'],
    calibration: ['cal'],
    test: [],
  },
);
const project = {
  method: 'patchcore',
  jobs: [
    {
      id: 'old-cal',
      method: 'patchcore',
      kind: 'calibration',
      artifact_id: 'old',
      created: 1,
    },
    {
      id: 'new-train',
      method: 'patchcore',
      kind: 'training',
      artifact_id: 'new',
      created: 2,
    },
    {
      id: 'new-cal',
      method: 'patchcore',
      kind: 'calibration',
      artifact_id: 'new',
      created: 3,
    },
    {
      id: 'other',
      method: 'classifier',
      kind: 'calibration',
      artifact_id: 'foreign',
      created: 4,
    },
  ],
  calibration: { artifact_id: 'old' },
};
assert.equal(latestTrainingArtifactId(project), 'new');
assert.equal(latestCalibration(project, 'new').id, 'new-cal');
assert.equal(latestCalibration(project, 'old').id, 'old-cal');
assert.equal(latestCalibration(project, 'absent'), undefined);
const recipe = {
  roi: { x: 0.1, y: 0.1, w: 0.8, h: 0.8 },
  training: { size: 256 },
  workflow: {
    nodes: [
      { id: 'crop', data: { kind: 'crop' } },
      { id: 'pre', data: { kind: 'preprocess', size: 256 } },
    ],
  },
};
assert.equal(trainingRecipeIssue(recipe, { recipe }), null);
assert.ok(
  trainingRecipeIssue(
    { ...recipe, roi: { ...recipe.roi, w: 0.5 } },
    { recipe },
  ),
);
assert.ok(
  trainingRecipeIssue({ ...recipe, training: { size: 128 } }, { recipe }),
);
assert.equal(
  trainingRecipeIssue({ ...recipe, threshold: 100 }, { recipe }),
  null,
);
const processingRecipe = {
  ...recipe,
  workflow: {
    nodes: [
      {
        id: 'adjust',
        data: { kind: 'image_adjust', brightness: 10, contrast: 1 },
      },
      { id: 'blur', data: { kind: 'denoise', blur_kernel: 3 } },
    ],
    edges: [{ id: 'ab', source: 'adjust', target: 'blur' }],
  },
};
assert.equal(
  trainingRecipeIssue(processingRecipe, { recipe: processingRecipe }),
  null,
);
assert.ok(
  trainingRecipeIssue(
    {
      ...processingRecipe,
      workflow: {
        ...processingRecipe.workflow,
        nodes: processingRecipe.workflow.nodes.map((n) =>
          n.id === 'adjust' ? { ...n, data: { ...n.data, brightness: 30 } } : n,
        ),
      },
    },
    { recipe: processingRecipe },
  ),
  'Changing image processing must require retraining',
);
assert.equal(
  trainingRecipeIssue(
    {
      ...processingRecipe,
      workflow: {
        ...processingRecipe.workflow,
        nodes: [...processingRecipe.workflow.nodes].reverse(),
      },
    },
    { recipe: processingRecipe },
  ),
  null,
  'Node array order must not change an identical connected recipe',
);
assert.ok(
  trainingRecipeIssue(
    {
      ...processingRecipe,
      workflow: {
        ...processingRecipe.workflow,
        edges: [{ id: 'ba', source: 'blur', target: 'adjust' }],
      },
    },
    { recipe: processingRecipe },
  ),
  'Processing order changes the trained recipe',
);
const images = [
  { id: 'train', sha: 'aaa', name: 'normal' },
  { id: 'copy', sha: 'aaa', name: 'duplicate' },
  { id: 'cal', sha: 'bbb' },
];
const artifact = { sources: [{ id: 'train', sha: 'aaa' }] };
assert.ok(calibrationImageIssue(['copy'], images, artifact));
assert.ok(calibrationImageIssue(['deleted'], images, artifact));
assert.ok(calibrationImageIssue([], images, artifact));
assert.equal(calibrationImageIssue(['cal'], images, artifact), null);
const workspace = { golden_id: 'removed', image_sets: base, roi: recipe.roi };
const refreshed = refreshWorkspaceImages(workspace, ['b']);
assert.equal(refreshed.golden_id, null);
assert.deepEqual(refreshed.image_sets.train, ['b']);
assert.deepEqual(refreshed.roi, recipe.roi);
assert.equal(
  refreshWorkspaceImages({ ...workspace, golden_id: 'b' }, ['b']).golden_id,
  'b',
);
console.log(
  'Training flow: selection merging, calibration recovery, recipe mismatch and duplicate images passed.',
);
