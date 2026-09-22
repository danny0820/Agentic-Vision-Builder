// Exercises real chat/editor interactions; API fixtures avoid paid model calls.
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';

const { chromium } = await import(
  process.env.PLAYWRIGHT_MODULE || 'playwright'
);
const root = fileURLToPath(new URL('../', import.meta.url));
const server = await createServer({
  root,
  mode: 'workstation',
  server: { host: '127.0.0.1', port: 0, watch: null },
});
const project = {
  id: 'application-agent',
  name: 'Application demo',
  method: 'patchcore',
  mode: 'train',
  workflow: { nodes: [], edges: [] },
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
const otherProject = { ...project, id: 'other-project', name: '另一個專案' };
const kinds = [
  'input',
  'detector',
  'tracker',
  'object_crop',
  'classifier',
  'custom_logic',
  'custom_logic',
  'custom_logic',
  'result',
];
const proposal = {
  id: 'proposal-1',
  project_id: project.id,
  name: '產品分類與跨線計數',
  summary: '追蹤每件產品，分類後依跨線事件累計數量。',
  warnings: [],
  todos: [],
  ready: true,
  nodes: kinds.map((kind, index) => ({
    id: `app-${index}`,
    type: 'pipeline',
    position: {
      x: 60 + (index % 3) * 300,
      y: 60 + Math.floor(index / 3) * 200,
    },
    data: {
      kind,
      label:
        kind === 'custom_logic'
          ? ['分類判斷', '跨線判斷', '去重計數'][index - 5]
          : kind,
      params: {},
      ...(['detector', 'classifier'].includes(kind)
        ? { artifact_id: `model-${kind}` }
        : {}),
      ...(kind === 'custom_logic'
        ? { definition_id: `logic-${index}`, definition_version: 1 }
        : {}),
    },
  })),
  edges: kinds.slice(1).map((_, index) => ({
    id: `app-edge-${index}`,
    source: `app-${index}`,
    target: `app-${index + 1}`,
  })),
};
const definitions = [5, 6, 7].map((index) => ({
  id: `logic-${index}`,
  version: 1,
  name: ['分類判斷', '跨線判斷', '去重計數'][index - 5],
  description: 'Fixture node',
  code: '',
  params_schema: {
    type: 'object',
    properties:
      index === 5
        ? {
            routes: { type: 'object', title: '產品類別 → 路由', default: {} },
            thresholds: {
              type: 'object',
              title: '各類別信心門檻',
              default: {},
            },
            default_threshold: {
              type: 'number',
              title: '預設信心門檻',
              default: 0.8,
              minimum: 0,
              maximum: 1,
            },
            options: { type: 'object', title: '補充設定', default: {} },
            tags: {
              type: 'array',
              title: '標籤清單',
              default: [],
              items: { type: 'string' },
            },
          }
        : {},
  },
  output_schema: {},
  initial_state: {},
  tests: [],
}));
let pipelines = [];
let projectWrites = 0;
let requestBody = '';
let nextProposal = proposal;
let nextQuestions = [];
let turnNumber = 0;
let delayedReply;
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
    const path = new URL(request.url()).pathname;
    let response;
    if (path === '/api/health') response = {};
    else if (path === '/api/projects') response = [project, otherProject];
    else if (path === `/api/projects/${otherProject.id}`)
      response = otherProject;
    else if (path === `/api/projects/${project.id}`) {
      if (request.method() !== 'GET') projectWrites++;
      response = project;
    } else if (path === '/api/agent/config')
      response = {
        provider: 'gemini',
        model: 'fixture',
        configured: true,
        has_api_key: true,
        key_storage: 'session',
      };
    else if (path === '/api/agent/chat') {
      requestBody = request.postData();
      if (delayedReply) await delayedReply;
      response = {
        id: `turn-${++turnNumber}`,
        message: '應用流程已準備好，可載入畫布調整。',
        questions: nextQuestions,
        plan: null,
        application_plan: nextProposal,
        provider: 'gemini',
        model: 'fixture',
      };
    } else if (path === '/api/custom-nodes') response = definitions;
    else if (path.endsWith('/artifacts'))
      response = ['detector', 'classifier'].map((method) => ({
        id: `model-${method}`,
        method,
        status: 'ready',
        created: 1,
        metadata: {
          name: method,
          class_names:
            method === 'classifier' ? ['apple', 'banana'] : ['product'],
        },
      }));
    else if (path === `/api/projects/${project.id}/pipelines`) {
      if (request.method() === 'POST')
        pipelines = [
          {
            ...request.postDataJSON(),
            id: 'saved-1',
            project_id: project.id,
            version: 1,
          },
        ];
      response = request.method() === 'POST' ? pipelines[0] : pipelines;
    } else if (
      path.endsWith('/versions') ||
      path.endsWith('/pipelines') ||
      path === '/api/realtime/sessions'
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
  await modes.getByRole('tab', { name: '應用', exact: true }).click();
  await page
    .getByRole('textbox', { name: '流程名稱', exact: true })
    .fill('保留我的草稿');
  await page
    .getByRole('complementary', { name: '檢測節點庫' })
    .getByRole('button', { name: /影像輸入/ })
    .click();
  await page
    .getByRole('button', { name: '請 Agent 組合應用流程', exact: true })
    .click();
  await page
    .getByRole('textbox', { name: '聊天訊息' })
    .fill('請使用現有節點建立產品分類與跨線計數應用流程');
  await page.getByRole('button', { name: '送出訊息', exact: true }).click();
  await page
    .getByText('應用流程已準備好，可載入畫布調整。', { exact: true })
    .waitFor();
  assert.match(requestBody, /name="project_id"\r\n\r\napplication-agent/);
  assert.match(requestBody, /保留我的草稿/);
  await page.getByRole('button', { name: '查看應用流程建議' }).click();
  await page
    .getByRole('dialog')
    .locator('.agent-flow-node')
    .filter({ hasText: '去重計數' })
    .waitFor();
  if (process.env.APPLICATION_AGENT_SCREENSHOT_PREFIX)
    await page.getByRole('dialog').screenshot({
      path: `${process.env.APPLICATION_AGENT_SCREENSHOT_PREFIX}-proposal.png`,
    });
  await page.getByRole('button', { name: '載入應用畫布', exact: true }).click();
  await page.getByRole('button', { name: '保留目前草稿', exact: true }).click();
  await page.getByRole('button', { name: '載入應用畫布', exact: true }).click();
  await page
    .getByRole('button', { name: '取代草稿並載入', exact: true })
    .click();
  await page.getByRole('heading', { name: 'Application 應用流程' }).waitFor();
  assert.equal(
    await page
      .getByRole('textbox', { name: '流程名稱', exact: true })
      .inputValue(),
    '產品分類與跨線計數',
  );
  assert.equal(await page.locator('.cf-canvas .react-flow__node').count(), 9);
  await page.waitForFunction(
    () =>
      document.querySelectorAll('.cf-canvas .react-flow__edge').length === 8,
  );
  if (process.env.APPLICATION_AGENT_SCREENSHOT_PREFIX) {
    const library = page.getByRole('complementary', { name: '檢測節點庫' });
    for (const name of ['分類判斷', '跨線判斷', '去重計數'])
      assert.equal(
        await library
          .getByRole('button', { name: new RegExp(`^${name}`) })
          .count(),
        1,
      );
    await library.evaluate((element) => {
      element.scrollTop = element.scrollHeight;
    });
    await page.evaluate(
      () =>
        new Promise((resolve) =>
          requestAnimationFrame(() => requestAnimationFrame(resolve)),
        ),
    );
    await page.screenshot({
      path: `${process.env.APPLICATION_AGENT_SCREENSHOT_PREFIX}-canvas.png`,
      fullPage: true,
    });
  }
  assert.equal(
    projectWrites,
    0,
    'Application proposal cannot rewrite train/inference project settings',
  );
  assert.equal(
    pipelines.length,
    0,
    'loading a proposal leaves it editable and unsaved',
  );
  // Classification settings are usable without typing JSON; stored ABI stays unchanged.
  await page.locator('.react-flow__node[data-id="app-5"]').click();
  const inspector = page.getByRole('complementary', { name: '節點設定' });
  await inspector.getByRole('button', { name: '使用模型類別' }).click();
  await inspector
    .getByRole('textbox', { name: 'apple 分流名稱' })
    .fill('A 通道');
  await inspector
    .getByRole('spinbutton', { name: 'apple 信心門檻（%）' })
    .fill('92');
  await inspector
    .getByRole('spinbutton', { name: '預設信心門檻（%）' })
    .fill('75');
  await inspector.getByRole('checkbox', { name: '啟用 banana 分流' }).uncheck();
  if (process.env.APPLICATION_AGENT_SCREENSHOT_PREFIX)
    await inspector.screenshot({
      path: `${process.env.APPLICATION_AGENT_SCREENSHOT_PREFIX}-settings.png`,
    });
  const options = inspector.getByRole('group', {
    name: '補充設定',
    exact: true,
  });
  await options
    .getByRole('textbox', { name: '補充設定 新項目名稱' })
    .fill('檢查次數');
  await options
    .getByRole('combobox', { name: '補充設定 新項目類型' })
    .selectOption('number');
  await options.getByRole('button', { name: '新增項目', exact: true }).click();
  await options
    .getByRole('spinbutton', { name: '補充設定 檢查次數', exact: true })
    .fill('');
  assert.equal(
    await options
      .getByRole('spinbutton', { name: '補充設定 檢查次數', exact: true })
      .count(),
    1,
    'clearing an untyped number keeps its numeric control',
  );
  await options
    .getByRole('spinbutton', { name: '補充設定 檢查次數', exact: true })
    .fill('3');
  await options
    .getByRole('textbox', { name: '補充設定 新項目名稱' })
    .fill('檢查次數');
  await options.getByRole('button', { name: '新增項目', exact: true }).click();
  await options.getByRole('alert').waitFor();
  assert.equal(
    await options
      .getByRole('spinbutton', { name: '補充設定 檢查次數', exact: true })
      .inputValue(),
    '3',
  );
  const tags = inspector.getByRole('group', { name: '標籤清單', exact: true });
  await tags.getByRole('button', { name: '新增清單項目' }).click();
  await tags.getByRole('textbox', { name: '標籤清單 項目 1' }).fill('fragile');
  await tags.getByRole('button', { name: '新增清單項目' }).click();
  await tags
    .getByRole('textbox', { name: '標籤清單 項目 2' })
    .fill('remove-me');
  await tags.getByRole('button', { name: '刪除 標籤清單 項目 2' }).click();
  assert.equal(await inspector.locator('textarea:visible').count(), 0);
  await page.locator('.react-flow__node[data-id="app-7"]').click();
  await page.locator('.react-flow__node[data-id="app-5"]').click();
  assert.equal(
    await inspector
      .getByRole('textbox', { name: 'apple 分流名稱' })
      .inputValue(),
    'A 通道',
  );
  await page.getByRole('button', { name: '保存流程版本', exact: true }).click();
  await page.getByText(/已保存「產品分類與跨線計數」/).waitFor();
  assert.equal(pipelines[0].nodes[7].data.definition_id, 'logic-7');
  assert.deepEqual(pipelines[0].nodes[5].data.params, {
    routes: { apple: 'A 通道' },
    thresholds: { apple: 0.92 },
    default_threshold: 0.75,
    options: { 檢查次數: 3 },
    tags: ['fragile'],
  });
  await page.getByRole('tab', { name: 'Real-time 檢測', exact: true }).click();
  await page
    .getByRole('option', { name: '產品分類與跨線計數 · v1' })
    .waitFor({ state: 'attached' });

  // Missing models must yield an editable draft, never an executable saved flow.
  nextProposal = {
    ...proposal,
    id: 'proposal-missing',
    ready: false,
    todos: ['請綁定分類模型'],
    nodes: proposal.nodes.map((node) =>
      node.data.kind === 'classifier'
        ? { ...node, data: { ...node.data, artifact_id: undefined } }
        : node,
    ),
  };
  await page.getByRole('tab', { name: 'Agent', exact: true }).click();
  await page
    .getByRole('textbox', { name: '聊天訊息' })
    .fill('建立尚未綁定分類模型的草稿');
  await page.getByRole('button', { name: '送出訊息', exact: true }).click();
  await page.getByRole('button', { name: '查看應用流程建議' }).click();
  await page
    .getByRole('dialog')
    .getByText('請綁定分類模型', { exact: true })
    .waitFor();
  await page.getByRole('button', { name: '載入應用畫布', exact: true }).click();
  await page
    .getByRole('button', { name: '取代草稿並載入', exact: true })
    .click();
  await page.getByText('分類模型：請指定模型。', { exact: true }).waitFor();
  await page.getByRole('button', { name: '保存流程版本', exact: true }).click();
  assert.equal(
    pipelines.length,
    1,
    'missing model cannot save a new runnable version',
  );

  // Questions and unsent answers from one project must not leak into another.
  nextProposal = null;
  nextQuestions = [
    {
      id: 'direction',
      question: '產品移動方向？',
      options: ['由左到右', '由右到左'],
    },
  ];
  await page.getByRole('tab', { name: 'Agent', exact: true }).click();
  await page.getByRole('textbox', { name: '聊天訊息' }).fill('請確認計數方向');
  await page.getByRole('button', { name: '送出訊息', exact: true }).click();
  await page.getByRole('radio', { name: '由左到右', exact: true }).check();
  await page.getByRole('combobox', { name: '切換專案' }).click();
  await page.getByRole('option', { name: '另一個專案', exact: true }).click();
  await page.getByRole('status').filter({ hasText: '已切換專案' }).waitFor();
  assert.equal(
    await page.getByRole('radio', { name: '由左到右', exact: true }).count(),
    0,
  );
  nextQuestions = [];
  await page.getByRole('textbox', { name: '聊天訊息' }).fill('請說明目前專案');
  await page.getByRole('button', { name: '送出訊息', exact: true }).click();
  await page
    .getByText('應用流程已準備好，可載入畫布調整。', { exact: true })
    .waitFor();
  assert.doesNotMatch(requestBody, /name="previous_turn_id"/);
  assert.match(requestBody, /name="answers"\r\n\r\n\[\]/);
  await page.getByRole('combobox', { name: '切換專案' }).click();
  await page
    .getByRole('option', { name: 'Application demo', exact: true })
    .click();
  await page.waitForFunction(() =>
    document
      .querySelector('#current-project')
      ?.textContent.includes('Application demo'),
  );

  // A response created for the old project cannot overwrite the newly selected one.
  let finishReply;
  delayedReply = new Promise((resolve) => {
    finishReply = resolve;
  });
  nextProposal = { ...proposal, id: 'proposal-delayed' };
  await page.getByRole('tab', { name: 'Agent', exact: true }).click();
  await page.getByRole('textbox', { name: '聊天訊息' }).fill('重新組合應用');
  const sent = page.waitForRequest(
    (request) => new URL(request.url()).pathname === '/api/agent/chat',
  );
  await page.getByRole('button', { name: '送出訊息', exact: true }).click();
  await sent;
  await page.getByRole('combobox', { name: '切換專案' }).click();
  await page.getByRole('option', { name: '另一個專案', exact: true }).click();
  await page.waitForFunction(() =>
    document
      .querySelector('#current-project')
      ?.textContent.includes('另一個專案'),
  );
  finishReply();
  await page.getByRole('status').filter({ hasText: '已切換專案' }).waitFor();
  assert.equal(
    await page.getByRole('button', { name: '查看應用流程建議' }).count(),
    0,
  );
  await page.getByRole('tab', { name: '流程建置', exact: true }).click();
  assert.equal(await page.locator('.cf-canvas .react-flow__node').count(), 0);
  assert.deepEqual(errors, []);
  console.log(
    'Application Agent browser checks passed: contextual chat, preview, protected draft replacement, editable graph, realtime handoff, missing models, project-scoped questions and discarded delayed responses.',
  );
} finally {
  await browser?.close();
  await server.close();
}
