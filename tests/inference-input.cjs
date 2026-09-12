/* eslint-disable typescript/no-require-imports -- Standalone CommonJS SSR harness. */
require('./node-sidebar.cjs');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const Module = require('node:module');
const ts = require('typescript');
const React = require('react');
const { renderToStaticMarkup } = require('react-dom/server');

// Exercise the real open modal form without mocking React or changing its
// production exports. The dialog itself is closed during server rendering.
const filename = path.resolve(
  __dirname,
  '../components/node-operation-dialog.tsx',
);
const compiled = ts.transpileModule(
  `${fs.readFileSync(filename, 'utf8')}\nexport { OperationForm };`,
  {
    compilerOptions: {
      module: ts.ModuleKind.CommonJS,
      jsx: ts.JsxEmit.ReactJSX,
      target: ts.ScriptTarget.ES2022,
      esModuleInterop: true,
    },
    fileName: filename,
  },
);
const formModule = new Module(filename, module);
formModule.filename = filename;
formModule.paths = Module._nodeModulePaths(path.dirname(filename));
formModule._compile(compiled.outputText, filename);
const images = [
  { id: 'train', sha: 'train-sha', name: 'training.png' },
  { id: 'cal-copy', sha: 'cal-sha', name: 'calibration-copy.png' },
  { id: 'group', group_id: 'source-lot', name: 'same-group.png' },
  { id: 'test', sha: 'test-sha', name: 'eligible-test.png' },
].map((image) => ({
  ...image,
  width: 100,
  height: 100,
  url: `/${image.id}.png`,
}));
const noop = () => {};
const html = renderToStaticMarkup(
  React.createElement(formModule.exports.OperationForm, {
    project: {
      mode: 'inference',
      images,
      golden_id: null,
      image_sets: {
        train: ['train'],
        calibration: [],
        test: ['train', 'test'],
      },
    },
    node: { data: { kind: 'input' } },
    selectedImage: 'train',
    inferenceSources: [
      { id: 'train', sha: 'train-sha' },
      { id: 'removed-cal', sha: 'cal-sha' },
      { id: 'removed-group', group_id: 'source-lot' },
    ],
    disabled: false,
    saving: false,
    uploadProgress: '',
    onUpload: noop,
    onFolder: noop,
    onRemove: noop,
    onRemoveAll: noop,
    onModelSettings: noop,
    onApply: noop,
    setSaving: noop,
    close: noop,
  }),
);
const picker = html.match(
  /<details class="flow-image-picker">([\s\S]*?)<\/details>/,
)?.[1];
assert.ok(picker, 'The open input modal must render its batch picker');
assert.doesNotMatch(
  picker,
  /training\.png|calibration-copy\.png|same-group\.png/,
  'Modal picker excludes every source identity',
);
assert.match(picker, /已選 1 張/);
assert.match(picker, /eligible-test\.png/);
assert.match(
  html,
  /class="operation-input-preview"><p>eligible-test\.png<\/p>/,
  'Modal single preview reconciles a formerly selected source',
);
console.log(
  'Inference input modal: eligible batch options/count and single-image fallback passed.',
);

assert.doesNotMatch(
  html,
  /aria-label="移除圖片 (training|calibration-copy|same-group)\.png"/,
  'Inference gallery and removal controls must not include another node’s images',
);
const trainingHtml = renderToStaticMarkup(
  React.createElement(formModule.exports.OperationForm, {
    project: {
      mode: 'train',
      images,
      golden_id: null,
      image_sets: {
        train: ['train'],
        calibration: ['cal-copy'],
        test: ['test'],
      },
      image_collections: {
        train: ['train'],
        calibration: ['cal-copy'],
        test: ['test'],
      },
    },
    node: { data: { kind: 'train_input' } },
    selectedImage: 'test',
    disabled: false,
    saving: false,
    uploadProgress: '',
    onUpload: noop,
    onFolder: noop,
    onRemove: noop,
    onRemoveAll: noop,
    onModelSettings: noop,
    onApply: noop,
    setSaving: noop,
    close: noop,
  }),
);
assert.doesNotMatch(
  trainingHtml,
  /flow-image-picker|type="checkbox"|正常訓練圖片|全選|清除選取/,
);
assert.match(trainingHtml, /training\.png/);
assert.doesNotMatch(
  trainingHtml,
  /eligible-test\.png|calibration-copy\.png|same-group\.png/,
);
console.log(
  'Training input: all uploads used without a picker; gallery and removal scoped to this node.',
);
