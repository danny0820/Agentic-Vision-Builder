import assert from 'node:assert/strict';
import { applyWorkflowPreset } from '../lib/workflow-presets.ts';

const defaults = { model_path: '', size: 256 };
const node = (id, kind, size) => ({
  id,
  data: { kind, size },
  position: { x: 0, y: 0 },
});
const template = {
  nodes: [node('input', 'train_input'), node('pre', 'preprocess', 256)],
  edges: [],
};
const customized = { nodes: [node('custom', 'image_adjust')], edges: [] };
const workspace = {
  workflow: customized,
  roi: { x: 0, y: 0, w: 1, h: 1 },
  golden_id: null,
  template_roi: null,
  threshold: 1,
  pixel_threshold: 1,
  min_area: 30,
  training: { ...defaults, size: 512 },
  image_sets: { train: ['a'], calibration: ['b'], test: [] },
};
const project = {
  ...workspace,
  id: 'project',
  method: 'patchcore',
  mode: 'train',
  workspaces: {},
  active_versions: { patchcore: 'saved-version' },
  images: [{ id: 'a' }],
  jobs: [],
};
const before = structuredClone(project);
const same = applyWorkflowPreset(project, template, 'patchcore', defaults);
assert.deepEqual(same.previousFlow, customized);
assert.deepEqual(
  same.project.workflow.nodes.map((n) => n.data.kind),
  ['train_input', 'preprocess'],
);
assert.equal(same.project.workflow.nodes[1].data.size, 512);
assert.deepEqual(same.project.image_sets, workspace.image_sets);
assert.deepEqual(same.project.active_versions, project.active_versions);
assert.deepEqual(project, before);
assert.equal(template.nodes[1].data.size, 256);

const classifierDraft = {
  ...workspace,
  training: { model_path: 'classifier.pt', size: 224 },
};
const cross = applyWorkflowPreset(
  { ...project, workspaces: { 'classifier:train': classifierDraft } },
  template,
  'classifier',
  defaults,
);
assert.equal(cross.project.method, 'classifier');
assert.equal(cross.project.mode, 'train');
assert.equal(cross.project.training.model_path, 'classifier.pt');
assert.deepEqual(cross.previousFlow, classifierDraft.workflow);
assert.deepEqual(
  cross.project.workspaces['classifier:train'].workflow,
  cross.project.workflow,
);

const fromInference = applyWorkflowPreset(
  { ...project, mode: 'inference' },
  template,
  'detector',
  defaults,
);
assert.equal(fromInference.project.mode, 'train');
assert.equal(fromInference.project.training.size, 640);
assert.equal(fromInference.project.training.model_path, '');
assert.equal(fromInference.previousFlow, null);
assert.deepEqual(fromInference.project.images, project.images);
console.log(
  'Workflow presets: reloading, method settings, undo and saved resources passed.',
);
