import assert from 'node:assert/strict';
import { inferenceSelection } from '../lib/inference-selection.ts';
const images = [
  { id: 'train', sha: 'changed-content', name: 'train.png' },
  { id: 'copy', sha: 'train-sha', name: 'copy.png' },
  { id: 'cal', sha: 'cal-sha', name: 'cal.png' },
  { id: 'same-group', sha: 'unique', group_id: 'lot-1', name: 'group.png' },
  { id: 'removed-copy', sha: 'removed-sha', name: 'removed-copy.png' },
  { id: 'golden', sha: 'golden-sha', name: 'golden.png' },
  { id: 'test-a', sha: 'test-a-sha', group_id: '', name: 'test-a.png' },
  { id: 'test-b', name: 'test-b.png' },
];
const sources = [
  { id: 'train', sha: 'train-sha' },
  { id: 'cal', sha: 'cal-sha' },
  { id: 'source-in-lot', sha: 'another', group_id: 'lot-1' },
  { id: 'removed-original', sha: 'removed-sha' },
  { id: 'no-metadata', group_id: '' },
];
const selected = inferenceSelection(
  images,
  sources,
  'cal',
  ['train', 'cal', 'missing', 'test-b', 'test-a', 'test-b'],
  'golden',
);
assert.deepEqual(
  selected.images.map((image) => image.id),
  ['test-a', 'test-b'],
);
assert.equal(
  selected.imageId,
  'test-a',
  'Single picker replaces a source image',
);
assert.deepEqual(
  selected.imageIds,
  ['test-b', 'test-a'],
  'Batch and modal retain only eligible selections',
);
assert.equal(
  inferenceSelection(images, sources, 'test-b', [], 'golden').imageId,
  'test-b',
  'Keep an eligible single selection',
);
const nextVersion = inferenceSelection(
  images,
  [{ id: 'test-a', sha: 'test-a-sha' }, { id: 'test-b' }],
  selected.imageId,
  selected.imageIds,
  'golden',
);
assert.equal(
  nextVersion.imageId,
  'train',
  'Changing versions reconciles the single selection',
);
assert.deepEqual(
  nextVersion.imageIds,
  [],
  'Changing versions removes newly excluded batch selections',
);
assert.ok(
  nextVersion.images.some((image) => image.id === 'cal'),
  "Only this version's frozen sources are excluded",
);
assert.deepEqual(
  inferenceSelection(images, images, 'test-a', ['test-a']),
  { images: [], imageId: '', imageIds: [] },
  'No eligible images must disable both run paths',
);
assert.deepEqual(
  images.map((image) => image.id),
  [
    'train',
    'copy',
    'cal',
    'same-group',
    'removed-copy',
    'golden',
    'test-a',
    'test-b',
  ],
);
console.log(
  'Inference selection: IDs, hashes, groups, removed sources, version switches, and single/batch reconciliation passed.',
);
