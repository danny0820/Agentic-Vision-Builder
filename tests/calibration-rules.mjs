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
assert.equal(initial.expected_count, -1);
assert.deepEqual(initial.class_names, []);
assert.equal(initial.confidence, 0.6);
assert.equal(initial.threshold, 0.5);
assert.equal(initial.pixel_threshold, 0.4);
assert.equal(initial.decision_enabled, false);

const artifact = {
  method: 'detector',
  recipe: {
    workflow: flow([
      ['detection_filter', { class_names: ['bolt'], confidence: 0.7 }],
      ['detection_decision', { expected_count: 6, decision_enabled: false }],
    ]),
  },
};
assert.equal(calibrationRuleDefaults(project, artifact).expected_count, -1);
assert.deepEqual(calibrationRuleDefaults(project, artifact).class_names, []);
assert.equal(
  calibrationRuleDefaults(project, artifact).decision_enabled,
  false,
);
assert.equal(
  calibrationRuleDefaults(project, artifact, { decision_enabled: true })
    .decision_enabled,
  false,
);
assert.equal(
  calibrationRuleDefaults({ ...project, method: 'patchcore' }).decision_enabled,
  true,
);
const saved = {
  expected_count: -1,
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
  -1,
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
assert.deepEqual(calibrationRuleDefaults(classifier).normal_classes, []);
assert.equal(calibrationRuleDefaults(classifier).confidence, 0.85);
assert.equal(calibrationRuleDefaults(classifier).expected_count, -1);
assert.equal(calibrationRuleDefaults(classifier).decision_enabled, false);
console.log('Calibration rule inheritance checks passed');

for (const method of ['classifier', 'detector']) {
  const legacy = calibrationRuleDefaults({ ...project, method }, undefined, {
    confidence: 0.73,
    decision_enabled: true,
    normal_classes: ['good'],
    class_names: ['screw'],
    expected_count: 4,
  });
  assert.equal(legacy.confidence, 0.73);
  assert.equal(legacy.decision_enabled, false);
  assert.deepEqual(legacy.normal_classes, []);
  assert.deepEqual(legacy.class_names, []);
  assert.equal(legacy.expected_count, -1);
}
