// Uses a temporary localhost Vite server and intercepted API fixtures only.
// Run with Playwright installed, or PLAYWRIGHT_MODULE pointing to index.mjs.
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';

const { chromium } = await import(
  process.env.PLAYWRIGHT_MODULE || 'playwright'
);
const root = fileURLToPath(new URL('../', import.meta.url));
const server = await createServer({
  root,
  configFile: fileURLToPath(new URL('../vite.config.ts', import.meta.url)),
  mode: 'workstation',
  server: { host: '127.0.0.1', port: 0, watch: null },
});
const makeFlow = (kinds) => ({
  nodes: kinds.map((kind, index) => ({
    id: `node-${index}`,
    type: 'inspection',
    position: { x: index * 240, y: 100 },
    data: { kind, label: kind },
  })),
  edges: kinds.slice(1).map((_, index) => ({
    id: `edge-${index}`,
    source: `node-${index}`,
    target: `node-${index + 1}`,
  })),
});
const train = makeFlow([
  'train_input',
  'preprocess',
  'train_patchcore',
  'validation',
  'publish',
]);
const inference = makeFlow(['input', 'preprocess', 'patchcore', 'result']);
let project = {
  id: 'mode-test',
  name: 'Mode switch fixture',
  method: 'patchcore',
  mode: 'train',
  workflow: train,
  training: {},
  workspaces: {},
  active_versions: {},
  images: [],
  jobs: [],
  image_sets: { train: [], calibration: [], test: [] },
  roi: { x: 0, y: 0, w: 1, h: 1 },
  golden_id: null,
  template_roi: null,
  threshold: 1,
  pixel_threshold: 1,
  min_area: 1,
  calibration: null,
  revision: 0,
};
const generatedRequests = [];
let artifacts = [];
let projectWrites = 0;
let delayedTrainSave;
let browser;
try {
  await server.listen();
  browser = await chromium.launch({ headless: true });
  const page = await browser.newPage({
    viewport: { width: 1440, height: 1100 },
  });
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await page.route('**/api/**', async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    const path = url.pathname;
    let response;
    if (path === '/api/health') response = {};
    else if (path === '/api/projects') response = [project];
    else if (path === '/api/projects/mode-test') {
      if (request.method() === 'PUT') {
        projectWrites += 1;
        if (request.postDataJSON().mode === 'train' && delayedTrainSave)
          await delayedTrainSave;
        project = {
          ...project,
          ...request.postDataJSON(),
          revision: project.revision + 1,
        };
      }
      response = project;
    } else if (path === '/api/templates/patchcore')
      response =
        url.searchParams.get('mode') === 'inference' ? inference : train;
    else if (path === '/api/custom-nodes/runner')
      response = { ready: false, detail: 'UI fixture; no Python execution' };
    else if (path === '/api/agent/config')
      response = {
        provider: 'gemini',
        model: 'fixture',
        configured: false,
        has_api_key: false,
        key_storage: 'none',
      };
    else if (path === '/api/projects/mode-test/custom-node-agent') {
      generatedRequests.push(request.postDataJSON());
      response = {
        definitions: [],
        explanation: '功能需求已收到',
        tests: [],
        passed: false,
        provider: 'fixture',
        model: 'fixture',
      };
    } else if (path === '/api/projects/mode-test/artifacts')
      response = artifacts;
    else if (path === '/api/jobs/active-training/cancel') {
      project.jobs[0] = { ...project.jobs[0], status: 'cancelled' };
      response = project.jobs[0];
    } else if (path === '/api/jobs/active-training') response = project.jobs[0];
    else if (
      path === '/api/custom-nodes' ||
      /\/(artifacts|versions|pipelines)$/.test(path)
    )
      response = [];
    else {
      await route.fulfill({
        status: 404,
        json: { detail: `Unmocked fixture route: ${path}` },
      });
      return;
    }
    await route.fulfill({ json: response });
  });
  await page.goto(server.resolvedUrls.local[0]);
  const modes = page.getByRole('tablist', { name: '流程模式', exact: true });
  await modes.waitFor();
  assert.deepEqual(await modes.getByRole('tab').allTextContents(), [
    '訓練',
    '檢測',
    '應用',
  ]);
  assert.equal(
    await modes.count(),
    1,
    'only one flow mode selector is rendered',
  );
  assert.equal(
    await modes
      .getByRole('tab', { name: '訓練', exact: true })
      .getAttribute('aria-selected'),
    'true',
  );
  await modes.getByRole('tab', { name: '應用', exact: true }).click();
  await page.getByRole('heading', { name: 'Application 應用流程' }).waitFor();
  assert.equal(
    await page.locator('.lifecycle-methods:visible').count(),
    0,
    'model choices are hidden in Application',
  );
  await page
    .getByRole('textbox', { name: '流程名稱', exact: true })
    .fill('尚未保存的 Application');
  await page
    .getByRole('complementary', { name: '檢測節點庫' })
    .getByRole('button', { name: /影像輸入/ })
    .click();
  await page.getByRole('button', { name: /新增自訂節點/ }).click();
  if (process.env.CUSTOM_EDITOR_SCREENSHOT)
    await page
      .locator('.cf-editor')
      .screenshot({ path: process.env.CUSTOM_EDITOR_SCREENSHOT });
  await page
    .getByRole('textbox', { name: '節點名稱', exact: true })
    .fill('未保存的 Python');
  assert.equal(
    await page.locator('.cf-editor textarea:visible').count(),
    1,
    'only natural-language description is initially visible',
  );
  await page.getByText('進階編輯（程式與資料）', { exact: true }).click();
  await page
    .getByRole('textbox', { name: 'Python 程式', exact: true })
    .fill(
      'def run(payload, state, params):\n    return {"outputs": {}, "state": state, "events": [], "metrics": {}}\n',
    );
  await modes.getByRole('tab', { name: '訓練', exact: true }).click();
  await page.locator('.lifecycle-methods').waitFor({ state: 'visible' });
  await modes.getByRole('tab', { name: '檢測', exact: true }).click();
  await page
    .getByText('請先完成訓練並保存檢測版本。', { exact: true })
    .waitFor();
  assert.equal(
    project.mode,
    'inference',
    'Inference switches the existing project workspace',
  );
  await modes.getByRole('tab', { name: '應用', exact: true }).click();
  assert.equal(
    await page
      .getByRole('textbox', { name: '流程名稱', exact: true })
      .inputValue(),
    '尚未保存的 Application',
  );
  assert.equal(await page.locator('.cf-canvas .react-flow__node').count(), 1);
  assert.equal(
    await page
      .getByRole('textbox', { name: '節點名稱', exact: true })
      .inputValue(),
    '未保存的 Python',
  );
  await page.getByRole('button', { name: '關閉自訂節點編輯器' }).click();
  await page.getByRole('tab', { name: 'Agent', exact: true }).click();
  await page.getByRole('button', { name: '請 Agent 建立自訂功能節點' }).click();
  assert.equal(
    await modes
      .getByRole('tab', { name: '應用', exact: true })
      .getAttribute('aria-selected'),
    'true',
  );
  assert.equal(
    await page.locator('.cf-canvas .react-flow__node').count(),
    1,
    'Agent entry preserves the existing application graph',
  );
  await page
    .getByRole('textbox', { name: '讓 Agent 協助建立或修改節點' })
    .fill('建立我的自訂判斷邏輯');
  await page.getByRole('button', { name: '建立／修改功能' }).click();
  await page.getByText('功能需求已收到', { exact: true }).waitFor();
  assert.equal(
    'required_checks' in generatedRequests[0],
    false,
    'users do not choose independent checks',
  );
  assert.equal(generatedRequests[0].current_flow.nodes[0].data.kind, 'input');
  assert.deepEqual(generatedRequests[0].upstream_sample, {});
  assert.equal(
    await page.getByText('指定獨立驗收項目（選填）', { exact: true }).count(),
    0,
  );
  assert.equal(await page.locator('.cf-editor textarea:visible').count(), 1);

  // A workspace request may finish after the user returns to Application.
  await page.getByRole('button', { name: '關閉自訂節點編輯器' }).click();
  let finishTrainSave;
  delayedTrainSave = new Promise((resolve) => {
    finishTrainSave = resolve;
  });
  const switching = page.waitForRequest(
    (request) =>
      request.method() === 'PUT' &&
      new URL(request.url()).pathname === '/api/projects/mode-test' &&
      request.postDataJSON().mode === 'train',
  );
  await modes.getByRole('tab', { name: '訓練', exact: true }).click();
  await switching;
  await modes.getByRole('tab', { name: '應用', exact: true }).click();
  finishTrainSave();
  await page.waitForFunction(
    () => !document.querySelector('.save-action')?.disabled,
  );
  delayedTrainSave = undefined;
  assert.equal(
    await modes
      .getByRole('tab', { name: '應用', exact: true })
      .getAttribute('aria-selected'),
    'true',
    'a completed workspace request must not replace the later Application selection',
  );
  assert.equal(
    await page
      .getByRole('textbox', { name: '流程名稱', exact: true })
      .inputValue(),
    '尚未保存的 Application',
  );

  // Newly trained models must become available without remounting the draft.
  await modes.getByRole('tab', { name: '訓練', exact: true }).click();
  artifacts = [
    {
      id: 'new-detector',
      method: 'detector',
      status: 'ready',
      created: 1,
      metadata: { name: '新訓練偵測模型' },
    },
  ];
  await modes.getByRole('tab', { name: '應用', exact: true }).click();
  await page
    .getByRole('complementary', { name: '檢測節點庫' })
    .getByRole('button', { name: /^物件偵測/ })
    .click();
  await page
    .getByRole('combobox', { name: /綁定模型/ })
    .selectOption('new-detector');
  assert.equal(
    await page
      .getByRole('textbox', { name: '流程名稱', exact: true })
      .inputValue(),
    '尚未保存的 Application',
  );
  assert.equal(await page.locator('.cf-canvas .react-flow__node').count(), 2);

  // Viewing the current Train workspace must remain possible during its job.
  project = {
    ...project,
    mode: 'train',
    workflow: train,
    jobs: [
      {
        id: 'active-training',
        status: 'running',
        kind: 'training',
        method: 'patchcore',
        progress: 1,
        total: 8,
        created: 1,
        stage: 'training',
        message: 'Running training fixture',
        split: 'train',
        results: [],
        snapshot: { ...project, jobs: [] },
      },
    ],
  };
  await page.reload();
  await page.getByRole('button', { name: '取消工作', exact: true }).waitFor();
  const beforeReturn = projectWrites;
  await modes.getByRole('tab', { name: '應用', exact: true }).click();
  assert.equal(
    await modes.getByRole('tab', { name: '訓練', exact: true }).isEnabled(),
    true,
    'current workspace is viewable while its job runs',
  );
  assert.equal(
    await modes.getByRole('tab', { name: '檢測', exact: true }).isDisabled(),
    true,
    'changing workspaces remains blocked while training',
  );
  await modes.getByRole('tab', { name: '訓練', exact: true }).click();
  await page.getByRole('button', { name: '取消工作', exact: true }).waitFor();
  assert.equal(
    projectWrites,
    beforeReturn,
    'returning to the current job must not save or change a workspace',
  );
  const cancelled = page.waitForRequest(
    (request) =>
      new URL(request.url()).pathname === '/api/jobs/active-training/cancel',
  );
  await page.getByRole('button', { name: '取消工作', exact: true }).click();
  await cancelled;
  assert.deepEqual(errors, []);
  console.log(
    'Flow modes browser checks passed: mode navigation, retained drafts, natural-language node creation, delayed-switch intent, refreshed models and active-job cancellation access.',
  );
} finally {
  await browser?.close();
  await server.close();
}
