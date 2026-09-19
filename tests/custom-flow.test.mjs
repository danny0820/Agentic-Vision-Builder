import assert from 'node:assert/strict';
import test from 'node:test';
import { reconcileParams, validatePipeline } from '../lib/custom-flow.ts';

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
