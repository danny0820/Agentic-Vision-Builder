import assert from 'node:assert/strict';
const { nodeImages, registerNodeUpload } =
  await import('../lib/node-images.ts');
const sets = { train: ['train'], calibration: ['cal'], test: ['test'] };
const workspace = { image_sets: sets };
const images = ['train', 'cal', 'test', 'test-extra', 'unassigned'].map(
  (id) => ({ id }),
);
assert.deepEqual(
  nodeImages({ ...workspace, images }, 'train').map((i) => i.id),
  ['train'],
);
const uploaded = registerNodeUpload(
  workspace,
  ['test-extra', 'test-extra'],
  'test',
);
assert.deepEqual(uploaded.image_sets.test, ['test', 'test-extra']);
assert.deepEqual(uploaded.image_collections, {
  ...sets,
  test: ['test', 'test-extra'],
});
assert.deepEqual(sets.test, ['test']);
const deselected = {
  ...uploaded,
  image_sets: { ...uploaded.image_sets, test: [] },
  images,
};
assert.deepEqual(
  nodeImages(deselected, 'test').map((i) => i.id),
  ['test', 'test-extra'],
);
assert.deepEqual(
  nodeImages(deselected, 'train').map((i) => i.id),
  ['train'],
);
assert.deepEqual(
  nodeImages(
    { ...deselected, images: images.filter((i) => i.id !== 'test') },
    'test',
  ).map((i) => i.id),
  ['test-extra'],
);
assert.deepEqual(
  nodeImages(
    {
      ...deselected,
      image_collections: { train: [], calibration: [], test: [] },
    },
    'train',
  ),
  [],
);
console.log(
  'Node-owned image collections: migration, upload, deselection, isolation and deletion passed.',
);
