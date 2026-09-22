import assert from 'node:assert/strict';
import test from 'node:test';
import {
  reconcileParams,
  validatePipeline,
  upstreamClassifierId,
  upstreamDetectionRoi,
  isDetectionRoi,
} from '../lib/custom-flow.ts';

const node = (id, kind, extra = {}) => ({
  id,
  position: { x: 0, y: 0 },
  data: { kind, params: {}, ...extra },
});
const edge = (source, target) => ({
  id: `${source}-${target}`,
  source,
  target,
});

void test('ROI requires a valid original-frame region and downstream detector', () => {
  const roi = { x: 0.2, y: 0.1, w: 0.6, h: 0.8 };
  assert.equal(isDetectionRoi(roi), true);
  for (const invalid of [
    null,
    { ...roi, w: 0 },
    { ...roi, x: 0.9 },
    { ...roi, h: NaN },
    { ...roi, x: true },
  ])
    assert.equal(isDetectionRoi(invalid), false);
  const make = (kinds) => {
    const nodes = kinds.map((kind, index) =>
      node(String(index), kind, {
        artifact_id: ['detector', 'classifier'].includes(kind)
          ? `${kind}-model`
          : undefined,
        params: kind === 'detection_roi' ? { roi } : {},
      }),
    );
    return validatePipeline(
      nodes,
      nodes.slice(1).map((item, index) => edge(nodes[index].id, item.id)),
    );
  };
  assert.deepEqual(
    make(['input', 'detection_roi', 'preprocess', 'detector', 'result']),
    [],
  );
  for (const kinds of [
    ['input', 'detection_roi', 'result'],
    ['input', 'detector', 'detection_roi', 'result'],
    ['input', 'preprocess', 'detection_roi', 'detector', 'result'],
    ['input', 'detection_roi', 'detection_roi', 'detector', 'result'],
    ['input', 'detection_roi', 'classifier', 'detector', 'result'],
  ])
    assert.ok(make(kinds).length);
});

void test('line editor uses the connected upstream ROI only', () => {
  const roi = { x: 0.1, y: 0.2, w: 0.7, h: 0.6 };
  const nodes = [
    node('roi', 'detection_roi', { params: { roi } }),
    node('other', 'detection_roi'),
    node('detector', 'detector'),
    node('line', 'custom_logic'),
  ];
  const edges = [edge('roi', 'detector'), edge('detector', 'line')];
  assert.deepEqual(upstreamDetectionRoi(nodes, edges, 'line'), roi);
  assert.equal(upstreamDetectionRoi(nodes, [], 'line'), undefined);
  assert.equal(
    upstreamDetectionRoi(nodes, [...edges, edge('other', 'line')], 'line'),
    undefined,
  );
  assert.equal(
    upstreamDetectionRoi(
      nodes,
      [edge('detector', 'line'), edge('line', 'detector')],
      'line',
    ),
    undefined,
  );
});

void test('classification forms use only the connected upstream classifier, not other models', () => {
  const nodes = [
    node('first', 'classifier', { artifact_id: 'first-model' }),
    node('second', 'classifier', { artifact_id: 'second-model' }),
    node('rules', 'custom_logic'),
  ];
  assert.equal(
    upstreamClassifierId(nodes, [edge('second', 'rules')], 'rules'),
    'second-model',
  );
  assert.equal(upstreamClassifierId(nodes, [], 'rules'), undefined);
  assert.equal(
    upstreamClassifierId(
      nodes,
      [edge('first', 'rules'), edge('second', 'rules')],
      'rules',
    ),
    undefined,
  );
});

void test('classification discovery stops at replaced detections and cycles', () => {
  const nodes = [
    node('model', 'classifier', { artifact_id: 'model' }),
    node('detect', 'detector'),
    node('rules', 'custom_logic'),
    node('extra', 'custom_logic'),
  ];
  assert.equal(
    upstreamClassifierId(
      nodes,
      [edge('model', 'detect'), edge('detect', 'rules')],
      'rules',
    ),
    undefined,
  );
  assert.equal(
    upstreamClassifierId(
      nodes,
      [edge('extra', 'rules'), edge('rules', 'extra')],
      'rules',
    ),
    undefined,
  );
});

void test('schema revisions remove obsolete closed-schema parameters while preserving supported values', () => {
  assert.deepEqual(
    reconcileParams(
      {
        type: 'object',
        additionalProperties: false,
        properties: {
          threshold: { type: 'number', default: 0.7 },
          mode: { type: 'string', default: 'new' },
        },
      },
      { threshold: 0.9, legacy_threshold: 0.2 },
    ),
    { threshold: 0.9, mode: 'new' },
  );
  assert.deepEqual(
    reconcileParams({ type: 'object', properties: {} }, { custom: 4 }),
    { custom: 4 },
  );
});

void test('a user-wired chain accepts multiple independent custom node instances', () => {
  assert.deepEqual(
    validatePipeline(
      [
        node('in', 'input'),
        node('logic1', 'custom_logic', {
          definition_id: 'a',
          definition_version: 1,
        }),
        node('logic2', 'custom_logic', {
          definition_id: 'a',
          definition_version: 1,
        }),
        node('out', 'result'),
      ],
      [edge('in', 'logic1'), edge('logic1', 'logic2'), edge('logic2', 'out')],
    ),
    [],
  );
});

void test('disconnected nodes and ambiguous branches cannot be saved as a runnable flow', () => {
  assert.ok(
    validatePipeline(
      [node('in', 'input'), node('out', 'result'), node('extra', 'tracker')],
      [edge('in', 'out')],
    ).length,
  );
  assert.ok(
    validatePipeline(
      [node('in', 'input'), node('out', 'result'), node('other', 'result')],
      [edge('in', 'out'), edge('in', 'other')],
    ).length,
  );
});

void test('model nodes require their own artifact and crop requires upstream detections', () => {
  assert.ok(
    validatePipeline(
      [node('in', 'input'), node('model', 'classifier'), node('out', 'result')],
      [edge('in', 'model'), edge('model', 'out')],
    ).length,
  );
  assert.ok(
    validatePipeline(
      [node('in', 'input'), node('crop', 'object_crop'), node('out', 'result')],
      [edge('in', 'crop'), edge('crop', 'out')],
    ).length,
  );
});
