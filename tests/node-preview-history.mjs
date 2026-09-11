import assert from 'node:assert/strict';
import { latestNodeOutputs } from '../lib/node-preview-history.ts';

const output = (image_id, url, id = 'crop', kind = 'crop') => ({
  image_id,
  url,
  id,
  kind,
});
const older = {
  created: 1,
  node_outputs: [output('a', '/old-a'), output('b', '/b')],
};
const newer = { created: 2, node_outputs: [output('a', '/new-a')] };
const unrelated = {
  created: 3,
  node_outputs: [
    output('a', '/different-node', 'other'),
    output('a', '/different-kind', 'crop', 'input'),
  ],
};
const active = new Set(['a', 'b']);
const collect = (jobs, images = active) =>
  latestNodeOutputs(jobs, 'crop', 'crop', images).map((e) => e.output);
assert.deepEqual(collect([newer, unrelated, older]), [
  output('b', '/b'),
  output('a', '/new-a'),
]);
assert.deepEqual(collect([older, newer, newer]), collect([older, newer]));
assert.deepEqual(collect([older, newer], new Set(['b'])), [output('b', '/b')]);
assert.deepEqual(collect([older, newer], new Set()), []);
const withGolden = {
  created: 4,
  node_outputs: [output('golden', '/golden'), output('a', '/query')],
};
assert.deepEqual(
  latestNodeOutputs(
    [withGolden],
    'crop',
    'crop',
    new Set(['golden', 'a']),
    'golden',
  ).map((e) => e.output),
  [output('a', '/query')],
);
assert.deepEqual(
  collect([older, { created: 4, node_outputs: [] }]),
  older.node_outputs,
);
const references = [1, 2].map((created) => ({
  created,
  snapshot: { golden_id: 'golden' },
  node_outputs: [
    output(`query-${created}`, `/reference-${created}`, 'ref', 'reference'),
  ],
}));
assert.deepEqual(
  latestNodeOutputs(
    references,
    'ref',
    'reference',
    new Set(['golden']),
    'golden',
  ).map((e) => e.output),
  [output('golden', '/reference-2', 'ref', 'reference')],
);
assert.deepEqual(
  latestNodeOutputs(
    references,
    'ref',
    'reference',
    new Set(['query-1', 'query-2']),
  ),
  [],
);
console.log(
  'Node preview history: reruns, ordering, node isolation, references, and removed images passed.',
);
