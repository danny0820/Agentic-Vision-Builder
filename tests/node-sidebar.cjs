/* eslint-disable typescript/no-require-imports -- Standalone CommonJS SSR harness. */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const Module = require('node:module');
const ts = require('typescript');

const root = path.resolve(__dirname, '..');
// Stylesheets have no runtime exports in this markup-only SSR harness.
Module._extensions['.css'] = () => {};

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
for (const method of ['classifier', 'detector']) {
  const simple = render('validation', { project: { ...project, method } });
  assert.match(simple, /最低信心/);
  assert.doesNotMatch(simple, /進階設定（選用）|啟用 OK／NG|保留物件類別/);
  assert.doesNotMatch(simple, /合格類別（逗號分隔）|預期物件數量/);
  assert.match(simple, /保存信心設定/);
}
const agentDetectorCalibration = render('validation', {
  project: {
    ...project,
    method: 'detector',
    workspaces: {
      'detector:inference': {
        workflow: {
          nodes: [
            { data: { kind: 'detection_filter', class_names: ['screw'] } },
            { data: { kind: 'detection_decision', expected_count: 4 } },
          ],
          edges: [],
        },
      },
    },
  },
});
assert.doesNotMatch(agentDetectorCalibration, /保留物件類別/);
assert.doesNotMatch(agentDetectorCalibration, /預期物件數量/);
const savedQuality = render('validation', {
  project: {
    ...project,
    method: 'detector',
    calibration: {
      method: 'detector',
      artifact_id: 'saved-model',
      rules: { decision_enabled: true, expected_count: 4 },
    },
  },
});
assert.doesNotMatch(savedQuality, /預期物件數量|啟用 OK／NG/);
assert.match(savedQuality, /保存信心設定/);
assert.match(calibration, /校準圖片/);
assert.doesNotMatch(calibration, /訓練結果|metadata-json/);
assert.doesNotMatch(calibration, /training-artifact|選擇產物/);
assert.match(calibration, /檢視圖片與調整門檻/);
assert.doesNotMatch(calibration, /class="calibration-preview"/);
assert.doesNotMatch(
  calibration,
  /Coreset 比例|版本名稱|本機初始權重路徑|訓練資料與設定/,
);

const publish = render('publish');
assert.match(publish, /版本名稱/);
assert.doesNotMatch(publish, /訓練結果|metadata-json/);
assert.doesNotMatch(publish, /training-artifact|選擇產物/);
assert.doesNotMatch(publish, /上傳校準圖片|Coreset 比例|本機初始權重路徑/);

const coreset = render('coreset');
assert.match(coreset, /Coreset 比例/);
assert.doesNotMatch(coreset, /版本名稱|本機初始權重路徑|校準圖片/);

const extract = render('feature_extract');
assert.match(extract, /本機初始權重路徑/);
assert.doesNotMatch(extract, /Coreset 比例|版本名稱|校準圖片/);

const memory = render('memory_bank');
assert.doesNotMatch(memory, /訓練結果|metadata-json/);
assert.doesNotMatch(memory, /training-artifact|選擇產物/);
assert.doesNotMatch(memory, /Coreset 比例|版本名稱|校準圖片|本機初始權重路徑/);

const trainingInput = render('train_input', {
  project: { ...project, method: 'classifier' },
});
assert.match(trainingInput, /選擇 JSON 檔案/);
assert.match(trainingInput, /直接子資料夾/);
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
  assert.match(training, /請先在訓練資料節點/);
  const configured = render(`train_${method}`, {
    project: {
      ...project,
      method,
      training: { dataset_path: 'C:/data/train.json' },
    },
  });
  assert.doesNotMatch(
    configured,
    /請先在訓練資料節點設定已標註資料集 JSON 路徑/,
  );
}

const NodeOperationDialog =
  require('../components/node-operation-dialog.tsx').default;
for (const method of ['patchcore', 'classifier', 'detector']) {
  const operation = renderToStaticMarkup(
    React.createElement(NodeOperationDialog, {
      project: { ...project, method },
      node: { id: 'input', data: { kind: 'train_input' } },
      selectedImage: '',
      disabled: false,
      uploadProgress: '',
      onUpload: noop,
      onFolder: noop,
      onRemove: noop,
      onRemoveAll: noop,
      onApply: async () => {},
    }),
  );
  if (method === 'patchcore') assert.match(operation, /管理訓練圖片/);
  else
    assert.equal(
      operation,
      '',
      'Supervised inputs must not show preprocessing preview management',
    );
}

console.log('Node sidebar: selection isolation and training controls passed.');

const CalibrationPreview =
  require('../components/calibration-preview.tsx').default;
const previewProps = {
  images: [
    {
      image: {
        id: 'a',
        name: 'sample.png',
        url: '/original.png',
        width: 20,
        height: 20,
      },
      result: {
        image_id: 'a',
        name: 'sample.png',
        image_score: 8,
        max_score: 12,
        decision: 'NG',
        heat: '/heat.png',
      },
    },
  ],
  method: 'patchcore',
  selectedId: 'a',
  jobId: 'calibration-job',
  ready: true,
  disabled: false,
  threshold: 8,
  pixelThreshold: 4,
  minArea: 3,
  confidence: 0.25,
  onConfidence: noop,
  onSelect: noop,
  onThreshold: noop,
  onPixelThreshold: noop,
  onMinArea: noop,
  onClose: noop,
};
const renderPreview = (overrides = {}) =>
  renderToStaticMarkup(
    React.createElement(CalibrationPreview, { ...previewProps, ...overrides }),
  );
const preview = renderPreview();
assert.match(preview, /每張圖片異常分數/);
assert.match(preview, /aria-label="圖片 sample.png，異常分數 8，OK"/);
assert.match(preview, /aria-label="分布圖整圖門檻"/);
assert.match(preview, /放大校準視窗/);
assert.match(preview, /aria-label="整圖異常門檻滑桿"/);
assert.match(preview, /aria-label="區域異常門檻滑桿"/);
assert.match(preview, /max="13\.2/);
assert.match(preview, /目前圖片判定">OK · 8\.0000/);
assert.match(renderPreview({ threshold: 7 }), /目前圖片判定">NG · 8\.0000/);
assert.match(preview, /threshold=8&amp;pixel_threshold=4&amp;min_area=3/);
assert.match(preview, /aria-label="檢視 sample.png"/);
const beforeCalibration = renderPreview({ ready: false });
assert.doesNotMatch(beforeCalibration, /\/preview\/a\?/);
assert.match(beforeCalibration, /sample.png 原圖/);
assert.match(beforeCalibration, /執行校準集後即可拖拉門檻/);
assert.doesNotMatch(renderPreview({ method: 'classifier' }), /異常門檻滑桿/);
const supervisedImage = {
  ...previewProps.images[0].image,
  width: 1280,
  height: 720,
};
const classifierPreview = renderPreview({
  method: 'classifier',
  images: [
    {
      image: supervisedImage,
      result: {
        image_id: 'a',
        name: 'sample.png',
        decision: 'NG',
        predicted_class: 'scratch',
        confidence: 0.93,
        crop: '/classifier-input.png',
        heat: '/not-a-heatmap.png',
        overlay: '/classifier-old-overlay.png',
      },
    },
  ],
});
assert.match(classifierPreview, /分類 scratch/);
assert.match(classifierPreview, /93\.0%/);
assert.match(classifierPreview, /aria-label="最低信心滑桿"/);
assert.match(classifierPreview, /src="\/classifier-input.png"/);
assert.doesNotMatch(classifierPreview, /熱圖|異常分數|整圖異常門檻|分数分布/);

const detectorResult = {
  image_id: 'a',
  name: 'sample.png',
  decision: 'NG',
  crop: '/detector-input.png',
  overlay: '/stale-detector-overlay.png',
  heat: '/not-a-heatmap.png',
  traces: [{ id: 'model', kind: 'detector', shape: [320, 640] }],
  detections: [
    {
      name: 'scratch',
      confidence: 0.5,
      bbox: [32, 48, 192, 112],
      original_bbox: [640, 720, 960, 848],
    },
  ],
};
const renderDetector = (result, overrides = {}) =>
  renderPreview({
    method: 'detector',
    images: [{ image: supervisedImage, result }],
    ...overrides,
  });
const detectorPreview = renderDetector(detectorResult);
assert.match(detectorPreview, /物件 1 個/);
assert.match(detectorPreview, /scratch 50\.0%/);
assert.match(detectorPreview, /src="\/detector-input.png"/);
assert.match(detectorPreview, /viewBox="0 0 640 320"/);
assert.match(detectorPreview, /<rect x="32" y="48" width="160" height="64"/);
assert.doesNotMatch(
  detectorPreview,
  /stale-detector-overlay|熱圖|異常分數|異常門檻/,
);
const filteredDetector = renderDetector({
  ...detectorResult,
  decision: 'OK',
  detections: [],
});
assert.match(filteredDetector, /目前圖片判定">未偵測到物件/);
assert.match(filteredDetector, /物件 0 個/);
assert.doesNotMatch(filteredDetector, /<rect|scratch|stale-detector-overlay/);
const detectorBeforeCalibration = renderDetector(detectorResult, {
  ready: false,
});
assert.match(detectorBeforeCalibration, /src="\/original.png"/);
assert.doesNotMatch(detectorBeforeCalibration, /<rect|分類 scratch|物件 1 個/);
const AnomalyScoreChart =
  require('../components/anomaly-score-chart.tsx').default;
const chart = renderToStaticMarkup(
  React.createElement(AnomalyScoreChart, {
    ...previewProps,
    images: [
      previewProps.images[0],
      {
        image: { id: 'b', name: 'second.png' },
        result: { image_score: 0, max_score: 10 },
      },
      {
        image: { id: 'c', name: 'failed.png' },
        result: { image_score: 12, error: 'failed' },
      },
      { image: { id: 'd', name: 'waiting.png' } },
      { image: { id: 'e', name: 'invalid.png' }, result: { image_score: NaN } },
      { image: { id: 'f', name: 'anomaly.png' }, result: { image_score: 16 } },
    ],
  }),
);
assert.equal((chart.match(/class="chart-point-dot"/g) || []).length, 3);
assert.match(chart, /圖片 second.png，異常分數 0，OK/);
assert.match(chart, /圖片 anomaly.png，異常分數 16，NG/);
assert.doesNotMatch(chart, /圖片 failed.png，異常分數/);
assert.match(chart, /3 張尚無有效分數/);
assert.match(chart, /aria-valuenow="8"/);
assert.match(chart, /OK 2 · NG 1/);
const thresholdLine = chart.match(
  /class="chart-threshold-line" x1="([^"]+)" x2="([^"]+)" y1="([^"]+)" y2="([^"]+)"/,
);
assert.ok(thresholdLine);
assert.equal(
  thresholdLine[1],
  thresholdLine[2],
  'Threshold line must be vertical',
);
assert.notEqual(thresholdLine[3], thresholdLine[4]);
const scoreDots = [
  ...chart.matchAll(
    /<circle cx="([^"]+)" cy="([^"]+)" r="[^"]+" class="chart-point-dot"/g,
  ),
];
assert.ok(
  Number(scoreDots[1][1]) < Number(scoreDots[0][1]),
  'Zero score must lie left of score 8',
);
assert.ok(
  Number(scoreDots[2][1]) > Number(scoreDots[0][1]),
  'Score 16 must lie right of score 8',
);
assert.ok(
  Number(scoreDots[2][2]) < Number(scoreDots[0][2]),
  'Higher image indices must lie above lower indices',
);
console.log(
  'Calibration preview: raw scores above 1, threshold equality, separate region threshold, and raw-image fallback passed.',
);

const classifierInput = render('train_input', {
  project: { ...project, method: 'classifier' },
});
assert.match(classifierInput, /上傳分類資料夾/);
assert.match(classifierInput, /直接子資料夾/);
assert.match(classifierInput, /訓練集比例/);
assert.match(classifierInput, /80%/);
assert.match(classifierInput, /20%/);
const importedTraining = render('train_classifier', {
  project: {
    ...project,
    method: 'classifier',
    training: { dataset_id: 'a'.repeat(32), train_ratio: 0.7 },
  },
});
assert.doesNotMatch(importedTraining, /請先在訓練資料節點/);
assert.doesNotMatch(
  importedTraining,
  /重新上傳分類資料夾|上傳分類資料夾|選擇 JSON 檔案|type="file"|訓練集比例/,
);
assert.match(importedTraining, /訓練設定/);

const NodeOutputPreview =
  require('../components/node-output-preview.tsx').default;
const { resultLabel } = require('../lib/result-presentation.ts');
const renderResult = (method, payload, kind = 'result') =>
  renderToStaticMarkup(
    React.createElement(NodeOutputPreview, {
      method,
      kind,
      running: false,
      onClose: noop,
      entries: [
        {
          name: 'sample.png',
          stale: false,
          output: {
            kind,
            image_id: 'sample',
            url: '/generated-detection-overlay.png',
            payload,
          },
        },
      ],
    }),
  );
const classResult = {
  decision: 'OK',
  predicted_class: 'scratch',
  confidence: 0.973,
};
assert.equal(resultLabel('classifier', classResult), 'scratch');
assert.equal(
  resultLabel('classifier', { ...classResult, confidence_passed: false }),
  '低於信心門檻',
);
assert.equal(
  resultLabel('classifier', {
    classes: [
      { name: 'a', confidence: 0.1 },
      { name: 'b', confidence: 0.9 },
    ],
  }),
  'b',
);
assert.equal(
  resultLabel('classifier', { predicted_class: 'a', confidence: NaN }),
  'a',
);
assert.equal(
  resultLabel('classifier', { predicted_class: 'a', confidence: 0 }),
  'a',
);
assert.match(renderResult('classifier', classResult), /scratch/);
assert.doesNotMatch(
  renderResult('classifier', classResult),
  /正常|異常|信心|97\.3%/,
);
assert.match(
  renderResult(
    'classifier',
    { classes: [{ name: 'b', confidence: 0.9 }] },
    'classifier',
  ),
  /b/,
);
const detectionResult = renderResult('detector', {
  decision: 'NG',
  detections: [{ name: 'screw', confidence: 0.95, bbox: [1, 2, 30, 40] }],
});
assert.match(detectionResult, /src="\/generated-detection-overlay.png"/);
assert.match(detectionResult, /偵測到 1 個物件/);
assert.doesNotMatch(detectionResult, /正常|異常|result-image-status/);
assert.equal(resultLabel('detector', { detections: [] }), '未偵測到物件');
assert.match(renderResult('patchcore', { decision: 'NG' }), /異常/);
console.log(
  'Result presentation: classification labels, detection overlay, empty detections and PatchCore verdict passed.',
);
