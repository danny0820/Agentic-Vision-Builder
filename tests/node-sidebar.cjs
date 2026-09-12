/* eslint-disable typescript/no-require-imports -- Standalone CommonJS SSR harness. */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const Module = require('node:module');
const ts = require('typescript');

const root = path.resolve(__dirname, '..');

// Compile the real TSX components and resolve the app's @/ aliases in this
// standalone process. These hooks also work on the supported Node 22.13 runtime,
// before synchronous module.registerHooks was available; no test dependency or
// application module is mocked.
const originalResolve = Module._resolveFilename;
Module._resolveFilename = function (request, parent, ...rest) {
  return originalResolve.call(
    this,
    request.startsWith('@/') ? path.join(root, request.slice(2)) : request,
    parent,
    ...rest,
  );
};
for (const extension of ['.ts', '.tsx']) {
  Module._extensions[extension] = (module, filename) => {
    const result = ts.transpileModule(fs.readFileSync(filename, 'utf8'), {
      compilerOptions: {
        module: ts.ModuleKind.CommonJS,
        jsx: ts.JsxEmit.ReactJSX,
        target: ts.ScriptTarget.ES2022,
        esModuleInterop: true,
      },
      fileName: filename,
    });
    module._compile(result.outputText, filename);
  };
}

const React = require('react');
const { renderToStaticMarkup } = require('react-dom/server');
const TrainingPanel = require('../components/training-panel.tsx').default;

const project = {
  id: 'p',
  method: 'patchcore',
  jobs: [],
  images: [],
  image_sets: { train: [], calibration: [], test: [] },
  training: {},
  threshold: 0.5,
  pixel_threshold: 0.5,
  min_area: 1,
  calibration: null,
};
const noop = () => {};
const props = {
  project,
  artifacts: [],
  job: null,
  disabled: false,
  prepare: async () => project,
  onConfig: noop,
  onProject: noop,
  onJob: noop,
  onArtifact: noop,
  onRefresh: async () => {},
  onImages: noop,
  onUpload: noop,
  onCalibrationUpload: noop,
  onCalibrationFolder: noop,
  onInference: noop,
  onBusyChange: noop,
};
const render = (selectedKind, overrides = {}) =>
  renderToStaticMarkup(
    React.createElement(TrainingPanel, {
      ...props,
      selectedKind,
      ...overrides,
    }),
  );

assert.equal(
  render(null),
  '',
  'No selection must not show training operations',
);
for (const kind of [
  'crop',
  'preprocess',
  'align',
  'reference',
  'input',
  'train_input',
  'result',
]) {
  assert.equal(render(kind), '', `${kind} must not show training operations`);
}

const calibration = render('validation');
assert.match(calibration, /校準圖片/);
assert.match(calibration, /選擇產物/);
assert.doesNotMatch(
  calibration,
  /Coreset 比例|版本名稱|本機初始權重路徑|訓練資料與設定/,
);

const publish = render('publish');
assert.match(publish, /版本名稱/);
assert.match(publish, /選擇產物/);
assert.doesNotMatch(publish, /上傳校準圖片|Coreset 比例|本機初始權重路徑/);

const coreset = render('coreset');
assert.match(coreset, /Coreset 比例/);
assert.doesNotMatch(coreset, /版本名稱|本機初始權重路徑|校準圖片/);

const extract = render('feature_extract');
assert.match(extract, /本機初始權重路徑/);
assert.doesNotMatch(extract, /Coreset 比例|版本名稱|校準圖片/);

const memory = render('memory_bank');
assert.match(memory, /選擇產物/);
assert.doesNotMatch(memory, /Coreset 比例|版本名稱|校準圖片|本機初始權重路徑/);

const trainingInput = render('train_input', {
  project: { ...project, method: 'classifier' },
});
assert.match(trainingInput, /外部訓練資料集 JSON 路徑/);
assert.doesNotMatch(trainingInput, /Epochs|版本名稱|上傳校準圖片/);

const patchcore = render('train_patchcore');
for (const field of [
  /本機初始權重路徑/,
  /輸入尺寸/,
  /運算裝置/,
  /Coreset 比例/,
  /記憶庫向量上限/,
  /隨機種子/,
  /開始建立 Memory Bank/,
]) {
  assert.match(patchcore, field, 'PatchCore must retain its training controls');
}
assert.doesNotMatch(patchcore, /校準圖片|版本名稱|保存校準與品質規則|Epochs/);

for (const method of ['classifier', 'detector']) {
  const training = render(`train_${method}`, {
    project: { ...project, method },
  });
  for (const field of [
    /本機初始權重路徑/,
    /輸入尺寸/,
    /運算裝置/,
    /Epochs/,
    /Batch size/,
    /Learning rate/,
    /Early stopping patience/,
    /隨機種子/,
    /開始本機訓練/,
  ]) {
    assert.match(
      training,
      field,
      `${method} must retain its training controls`,
    );
  }
  assert.doesNotMatch(
    training,
    /Coreset 比例|校準圖片|版本名稱|保存校準與品質規則|外部訓練資料集 JSON 路徑/,
  );
}

console.log('Node sidebar: selection isolation and training controls passed.');
