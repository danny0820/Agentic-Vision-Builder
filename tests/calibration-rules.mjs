import assert from 'node:assert/strict';
import { calibrationRuleDefaults } from '../lib/calibration-rules.ts';

const flow = (entries) => ({
  nodes: entries.map(([kind, data]) => ({ data: { kind, ...data } })),
  edges: [],
});
const project = {
  method: 'detector',
  threshold: 0.5,
  pixel_threshold: 0.4,
  min_area: 2,
  workspaces: {
    'detector:inference': {
      workflow: flow([
        ['detection_filter', { class_names: ['screw'], confidence: 0.6 }],
        ['detection_decision', { expected_count: 4 }],
      ]),
    },
  },
};
const initial = calibrationRuleDefaults(project);
assert.equal(initial.expected_count, 4);
assert.deepEqual(initial.class_names, ['screw']);
assert.equal(initial.confidence, 0.6);
assert.equal(initial.threshold, 0.5);
assert.equal(initial.pixel_threshold, 0.4);
assert.equal(initial.decision_enabled, true);

const artifact = {
  method: 'detector',
  recipe: {
    workflow: flow([
      ['detection_filter', { class_names: ['bolt'], confidence: 0.7 }],
      ['detection_decision', { expected_count: 6, decision_enabled: false }],
    ]),
  },
};
assert.equal(calibrationRuleDefaults(project, artifact).expected_count, 6);
assert.deepEqual(calibrationRuleDefaults(project, artifact).class_names, [
  'bolt',
]);
assert.equal(calibrationRuleDefaults(project, artifact).decision_enabled, true);
const saved = {
  expected_count: 0,
  class_names: [],
  confidence: 0,
  decision_enabled: false,
};
const restored = calibrationRuleDefaults(project, artifact, saved);
for (const [key, value] of Object.entries(saved))
  assert.deepEqual(restored[key], value);
assert.equal(
  calibrationRuleDefaults(project, { ...artifact, method: 'classifier' })
    .expected_count,
  4,
);
assert.equal(
  calibrationRuleDefaults({ ...project, workspaces: {} }).expected_count,
  -1,
);

const classifier = {
  ...project,
  method: 'classifier',
  workspaces: {
    'classifier:inference': {
      workflow: flow([
        [
          'classification_decision',
          { normal_classes: ['good'], confidence: 0.85 },
        ],
      ]),
    },
  },
};
assert.deepEqual(calibrationRuleDefaults(classifier).normal_classes, ['good']);
assert.equal(calibrationRuleDefaults(classifier).confidence, 0.85);
assert.equal(calibrationRuleDefaults(classifier).expected_count, -1);
console.log('Calibration rule inheritance checks passed');
