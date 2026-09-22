// Real editor interactions with local API fixtures; no model/provider calls.
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';

const { chromium } = await import(
  process.env.PLAYWRIGHT_MODULE || 'playwright'
);
const server = await createServer({
  root: fileURLToPath(new URL('../', import.meta.url)),
  mode: 'workstation',
  server: { host: '127.0.0.1', port: 0, watch: null },
});
const image = {
  id: 'reference',
  name: '產線參考影像',
  width: 640,
  height: 360,
  url:
    'data:image/svg+xml,' +
    encodeURIComponent(
      '<svg xmlns="http://www.w3.org/2000/svg" width="640" height="360"><rect width="640" height="360" fill="#25343a"/><rect x="140" y="110" width="80" height="80" fill="#a68d51"/><path d="M0 250H640" stroke="#55666b" stroke-width="40"/></svg>',
    ),
};
const project = {
  id: 'roi-ui',
  name: 'ROI 計數測試',
  method: 'patchcore',
  mode: 'train',
  workflow: { nodes: [], edges: [] },
  training: {},
  workspaces: {},
  active_versions: {},
  images: [image],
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
const definition = {
  id: 'application-line-contact-count',
  version: 1,
  name: '碰線計數',
  description: '偵測框碰到有限線段就加一，同一追蹤產品只計一次。',
  code: '',
  params_schema: {
    type: 'object',
    properties: {
      line: {
        type: 'object',
        format: 'line',
        title: '計數線',
        default: { x1: 0.5, y1: 0.1, x2: 0.5, y2: 0.9 },
      },
      line_id: { type: 'string', title: '計數線名稱', default: 'count-line' },
      max_keys: { type: 'integer', title: '最多記錄產品數量', default: 512 },
    },
  },
  output_schema: {},
  initial_state: {},
  tests: [],
};
const kinds = [
  'input',
  'detection_roi',
  'detector',
  'tracker',
  'custom_logic',
  'result',
];
let saved = {
  id: 'flow-1',
  project_id: project.id,
  name: 'ROI 碰線計數',
  version: 1,
  nodes: kinds.map((kind, index) => ({
    id: `node-${index}`,
    type: 'pipeline',
    position: { x: (index % 3) * 290, y: Math.floor(index / 3) * 190 },
    data: {
      kind,
      params: {},
      ...(kind === 'detector' ? { artifact_id: 'detector-model' } : {}),
      ...(kind === 'custom_logic'
        ? {
            definition_id: definition.id,
            definition_version: 1,
            label: definition.name,
          }
        : {}),
    },
  })),
  edges: kinds.slice(1).map((_, index) => ({
    id: `edge-${index}`,
    source: `node-${index}`,
    target: `node-${index + 1}`,
  })),
};
let saveCount = 0;
let browser;
try {
  await server.listen();
  browser = await chromium.launch({ headless: true });
  const page = await browser.newPage({
    viewport: { width: 1700, height: 1200 },
  });
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await page.route('**/api/**', async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    let response;
    if (path === '/api/health') response = {};
    else if (path === '/api/projects') response = [project];
    else if (path === `/api/projects/${project.id}`) response = project;
    else if (path === '/api/agent/config')
      response = { configured: false, provider: 'gemini', model: 'fixture' };
    else if (path === '/api/custom-nodes') response = [definition];
    else if (path.endsWith('/artifacts'))
      response = [
        {
          id: 'detector-model',
          method: 'detector',
          status: 'ready',
          metadata: { name: '測試偵測器' },
        },
      ];
    else if (path === `/api/projects/${project.id}/pipelines`) {
      if (request.method() === 'POST') {
        saveCount++;
        saved = {
          ...saved,
          ...request.postDataJSON(),
          id: `flow-${saveCount + 1}`,
          version: saveCount + 1,
        };
      }
      response = request.method() === 'POST' ? saved : [saved];
    } else if (path === `/api/projects/${project.id}/pipelines/${saved.id}`)
      response = saved;
    else if (path.endsWith('/versions') || path === '/api/realtime/sessions')
      response = [];
    else {
      await route.fulfill({
        status: 404,
        json: { detail: `Unexpected route ${path}` },
      });
      return;
    }
    await route.fulfill({ json: response });
  });
  await page.goto(server.resolvedUrls.local[0]);
  await page
    .getByRole('tablist', { name: '流程模式', exact: true })
    .getByRole('tab', { name: '應用', exact: true })
    .click();
  const library = page.getByRole('complementary', { name: '檢測節點庫' });
  await library.getByRole('button', { name: /檢測 ROI/ }).waitFor();
  await library.getByRole('button', { name: /碰線計數/ }).waitFor();
  await page
    .getByRole('combobox', { name: '已保存流程' })
    .selectOption(saved.id);
  await page.locator('.react-flow__node[data-id="node-1"]').click();
  const inspector = page.getByRole('complementary', { name: '節點設定' });
  const roiSvg = inspector.getByLabel('檢測 ROI 繪製區：拖曳框選檢測範圍');
  await roiSvg.scrollIntoViewIfNeeded();
  const bounds = await roiSvg.boundingBox();
  const drag = async (box, from, to) => {
    await page.mouse.move(
      box.x + box.width * from[0],
      box.y + box.height * from[1],
    );
    await page.mouse.down();
    await page.mouse.move(
      box.x + box.width * to[0],
      box.y + box.height * to[1],
      { steps: 8 },
    );
    await page.mouse.up();
  };
  await drag(bounds, [0.15, 0.2], [0.85, 0.8]);
  await page.getByRole('button', { name: '保存流程版本', exact: true }).click();
  await page
    .locator('.cf-success')
    .filter({ hasText: /已保存.*ROI 碰線計數/ })
    .waitFor();
  const roi = saved.nodes[1].data.params.roi;
  assert.ok(Math.abs(roi.x - 0.15) < 0.01 && Math.abs(roi.y - 0.2) < 0.01);
  assert.ok(Math.abs(roi.w - 0.7) < 0.01 && Math.abs(roi.h - 0.6) < 0.01);
  if (process.env.ROI_SCREENSHOT_PREFIX)
    await inspector.screenshot({
      path: `${process.env.ROI_SCREENSHOT_PREFIX}-roi.png`,
    });
  await page.locator('.react-flow__node[data-id="node-4"]').click();
  const lineSvg = inspector.getByLabel('計數線繪製區：拖曳設定兩個端點');
  await lineSvg.scrollIntoViewIfNeeded();
  assert.equal(
    await lineSvg.locator('text').filter({ hasText: '+ 正向' }).count(),
    0,
  );
  assert.equal(
    await lineSvg.locator('text').filter({ hasText: '檢測 ROI' }).count(),
    1,
  );
  const lineBounds = await lineSvg.boundingBox();
  await drag(lineBounds, [0.3, 0.3], [0.7, 0.7]);
  // Move the endpoint, then the entire line, retaining its new length/angle.
  // Editing dismisses the saved notice above the canvas; remeasure after layout changes.
  await drag(await lineSvg.boundingBox(), [0.7, 0.7], [0.75, 0.65]);
  await drag(await lineSvg.boundingBox(), [0.525, 0.475], [0.575, 0.525]);
  await page.getByRole('button', { name: '保存流程版本', exact: true }).click();
  await page.waitForFunction(() =>
    document.querySelector('.cf-success')?.textContent?.includes('v3'),
  );
  const line = saved.nodes[4].data.params.line;
  for (const [key, expected] of Object.entries({
    x1: 0.35,
    y1: 0.35,
    x2: 0.8,
    y2: 0.7,
  }))
    assert.ok(
      Math.abs(line[key] - expected) < 0.025,
      `${key}: ${line[key]} vs ${expected}`,
    );
  if (process.env.ROI_SCREENSHOT_PREFIX)
    await inspector.screenshot({
      path: `${process.env.ROI_SCREENSHOT_PREFIX}-line.png`,
    });
  await page.getByRole('button', { name: '新增空白流程', exact: true }).click();
  await page
    .getByRole('combobox', { name: '已保存流程' })
    .selectOption(saved.id);
  await page.locator('.react-flow__node[data-id="node-1"]').click();
  await inspector.getByText('精確範圍（百分比）', { exact: true }).click();
  assert.ok(
    Math.abs(
      Number(
        await inspector
          .getByRole('spinbutton', { name: '區域寬度 %', exact: true })
          .inputValue(),
      ) - 70,
    ) < 1,
  );
  assert.deepEqual(saved.nodes[1].data.params.roi, roi);
  await page.locator('.react-flow__node[data-id="node-4"]').click();
  await inspector.getByText('精確位置（百分比）', { exact: true }).click();
  assert.ok(
    Math.abs(
      Number(
        await inspector
          .getByRole('spinbutton', { name: '起點左右位置 %', exact: true })
          .inputValue(),
      ) - 35,
    ) < 2.5,
  );
  assert.equal(saveCount, 2);
  assert.deepEqual(errors, []);
  console.log(
    'PASS: visual ROI, finite count-line drawing/endpoints/move, original-frame overlay and save/reload',
  );
} finally {
  await browser?.close();
  await server.close();
}
