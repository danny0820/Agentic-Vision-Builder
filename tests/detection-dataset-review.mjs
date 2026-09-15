import assert from 'node:assert/strict';
import {
  parseYoloLabel,
  datasetIssues,
  removeDatasetFile,
  removeAllDatasetIssues,
} from '../lib/detection-dataset-review.ts';
const file = (id, path, error) => ({ id, path, error });
assert.deepEqual(parseYoloLabel('0 .5 .5 .2 .2\n1 .5 .5 .4 .4'), {
  classIds: ['0', '1'],
});
assert.deepEqual(parseYoloLabel(''), { classIds: [] });
for (const line of [
  '0 NaN .5 .2 .2',
  '0 .5 .5 -1 .2',
  '0 .5 .5 .2 .2 8',
  'x .5 .5 .2 .2',
  '0 .99 .5 .2 .2',
])
  assert.ok(parseYoloLabel(line).error);
const images = [
  file('a', 'a.jpg'),
  file('b', 'b.jpg'),
  file('bad', 'broken.png', '圖片無法解碼'),
];
const labels = [file('bl', 'b.txt'), file('orphan', 'extra.txt')];
assert.equal(datasetIssues(images, [], false).length, 1);
const issues = datasetIssues(images, labels, true);
assert.deepEqual(
  issues.map((issue) => issue.id),
  ['a', 'bad', 'orphan'],
);
assert.equal(issues[0].repair, 'label');
assert.equal(issues[2].repair, 'image');
assert.equal(datasetIssues([images[1]], [labels[0]], true).length, 0);
const duplicates = [file('b2', 'b.png'), images[1]];
assert.equal(datasetIssues(duplicates, [labels[0]], true).length, 2);
const removed = removeDatasetFile(
  duplicates,
  [labels[0]],
  datasetIssues(duplicates, [labels[0]], true)[0],
);
assert.equal(removed.labels.length, 1);
assert.equal(removed.images.length, 1);
const removedPair = removeDatasetFile(
  [images[1]],
  [file('bl', 'b.txt', 'bad label')],
  datasetIssues([images[1]], [file('bl', 'b.txt', 'bad label')], true)[0],
);
assert.equal(removedPair.images.length, 0);
assert.equal(removedPair.labels.length, 0);
console.log(
  'Dataset review: parsing, pairing, invalid files, duplicate repair and pair removal passed.',
);

const manyBad = Array.from({ length: 25 }, (_, i) =>
  file(`bad${i}`, `bad${i}.png`, 'broken'),
);
const validImage = file('valid', 'valid.png');
const validLabel = file('valid-label', 'valid.txt');
const allImages = [...manyBad, validImage];
const allLabels = [
  ...manyBad.map((entry) =>
    file(`${entry.id}-label`, entry.path.replace('.png', '.txt')),
  ),
  validLabel,
];
const bulk = removeAllDatasetIssues(
  allImages,
  allLabels,
  datasetIssues(allImages, allLabels, true),
);
assert.deepEqual(bulk.images, [validImage]);
assert.deepEqual(bulk.labels, [validLabel]);
assert.equal(datasetIssues(bulk.images, bulk.labels, true).length, 0);
assert.equal(
  allImages.length,
  26,
  'Bulk removal does not mutate the original selection',
);
assert.deepEqual(
  removeAllDatasetIssues(manyBad, [], datasetIssues(manyBad, [], false)),
  { images: [], labels: [] },
);
console.log(
  'Bulk removal: all pages, paired labels, valid samples and empty remainder passed.',
);
