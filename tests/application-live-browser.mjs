// Opt-in: uses the actual saved public-data models and real local FastAPI.
// No API fixtures, provider calls or production service changes.
import assert from 'node:assert/strict';
import { readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawn } from 'node:child_process';
import { createServer as createSocket } from 'node:net';
import { setTimeout as delay } from 'node:timers/promises';
import { createServer } from 'vite';

const { chromium } = await import(
  process.env.PLAYWRIGHT_MODULE || 'playwright'
);
const root = fileURLToPath(new URL('../', import.meta.url));
const run = path.resolve(
  process.env.APPLICATION_RUN_DIR ||
    path.join(root, 'data/system-validation-20260922/applications'),
);
assert.ok(
  run.startsWith(path.join(root, 'data/system-validation-20260922/')),
  'Only isolated validation runtimes are allowed',
);
const report = JSON.parse(
  await readFile(path.join(run, 'report.json'), 'utf8'),
);
const browserReport = {
  passed: false,
  started_at: new Date().toISOString(),
};
await writeFile(
  path.join(run, 'browser-report.json'),
  JSON.stringify(browserReport, null, 2),
);
const flowId = report.agent?.passed
  ? report.agent.pipeline_id
  : report.applications['classified-contact-count'].pipeline_id;
const countId = report.agent?.passed ? report.agent.count_node_id : 'count';
const socket = createSocket();
await new Promise((resolve) => socket.listen(0, '127.0.0.1', resolve));
const port = socket.address().port;
await new Promise((resolve) => socket.close(resolve));
const backend = `http://127.0.0.1:${port}`;
const worker = spawn(
  path.join(root, '.venv312/bin/python'),
  [
    '-m',
    'uvicorn',
    'backend.main:app',
    '--host',
    '127.0.0.1',
    '--port',
    String(port),
  ],
  {
    cwd: root,
    env: {
      ...process.env,
      INSPECTFLOW_DATA: path.join(run, 'runtime'),
      OMP_NUM_THREADS: '4',
      MKL_NUM_THREADS: '4',
    },
    stdio: ['ignore', 'pipe', 'pipe'],
  },
);
let logs = '';
worker.stdout.on('data', (chunk) => {
  logs += chunk;
});
worker.stderr.on('data', (chunk) => {
  logs += chunk;
});
let server;
let browser;
let activeSession;
let page;
try {
  let ready = false;
  for (let i = 0; i < 120; i++) {
    try {
      ready = (await fetch(`${backend}/api/projects`)).ok;
    } catch {
      /* starting */
    }
    if (ready) break;
    await delay(100);
  }
  assert.ok(ready, logs);
  server = await createServer({
    root,
    mode: 'workstation',
    server: {
      host: '127.0.0.1',
      port: 0,
      watch: null,
      // Stream the original multipart bytes; browser route.fetch() omits file
      // bodies when Chromium exposes intercepted multipart requests.
      proxy: {
        '/api': {
          target: backend,
          changeOrigin: true,
          headers: { origin: 'http://localhost:5173' },
        },
      },
    },
  });
  await server.listen();
  browser = await chromium.launch({ headless: true });
  page = await browser.newPage({
    viewport: { width: 1600, height: 1150 },
  });
  page.setDefaultTimeout(30000);
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  page.on('response', async (response) => {
    const request = response.request();
    const url = new URL(response.url());
    if (!url.pathname.startsWith('/api/')) return;
    if (!response.ok())
      console.error(
        'API failure',
        request.method(),
        url.pathname,
        response.status(),
        await response.text(),
      );
    if (
      url.pathname === `/api/projects/${report.project_id}/realtime` &&
      request.method() === 'POST' &&
      response.ok()
    )
      activeSession = await response.json();
  });
  await page.goto(server.resolvedUrls.local[0]);
  await page
    .getByRole('tablist', { name: '流程模式', exact: true })
    .getByRole('tab', { name: '應用', exact: true })
    .click();
  await page.getByRole('combobox', { name: '已保存流程' }).selectOption(flowId);
  await page.locator('.react-flow__node').first().waitFor();
  assert.ok((await page.locator('.react-flow__node').count()) >= 8);
  await page.screenshot({
    path: path.join(run, 'browser-application.png'),
    fullPage: true,
  });
  await page.getByRole('tab', { name: 'Real-time 檢測', exact: true }).click();
  const realtime = page.getByRole('region', {
    name: 'Real-time 即時檢測',
    exact: true,
  });
  await realtime
    .getByRole('combobox', { name: '檢測流程', exact: true })
    .selectOption(flowId);
  await realtime
    .getByRole('combobox', { name: '取像來源', exact: true })
    .selectOption('video');
  await realtime
    .locator('input[type=file]')
    .setInputFiles(
      path.join(
        root,
        'data/application-smoke-fixtures/composed/fruit-crossing-composed.avi',
      ),
    );
  await realtime
    .getByText('fruit-crossing-composed.avi', { exact: true })
    .waitFor();
  await realtime.getByRole('button', { name: '開始檢測', exact: true }).click();
  await realtime
    .getByText('影片播放完畢', { exact: true })
    .waitFor({ timeout: 180000 });
  await realtime.getByRole('img', { name: /檢測影格 36，/ }).waitFor();
  await page.waitForFunction(() => {
    const image = document.querySelector('img[alt^="檢測影格 36，"]');
    return (
      image instanceof HTMLImageElement &&
      image.complete &&
      image.naturalWidth === 640 &&
      image.naturalHeight === 640
    );
  });
  assert.match(
    await realtime.locator('.cf-session-status').innerText(),
    /處理 36 幀/,
  );
  const total = realtime
    .locator('.cf-metric')
    .filter({ has: page.getByText('total', { exact: true }) });
  assert.equal(await total.locator('strong').innerText(), '3');
  const labels = await realtime
    .locator('.cf-object-list strong')
    .allInnerTexts();
  assert.deepEqual(labels.sort(), ['apple', 'banana', 'orange']);
  await page.screenshot({
    path: path.join(run, 'browser-realtime.png'),
    fullPage: true,
  });
  assert.ok(activeSession?.id);
  const session = await (
    await fetch(`${backend}/api/realtime/sessions/${activeSession.id}`)
  ).json();
  assert.equal(session.status, 'completed');
  assert.deepEqual(session.last_result.metrics[countId], {
    total: 3,
    by_class: { apple: 1, banana: 1, orange: 1 },
  });
  assert.deepEqual(errors, []);
  await writeFile(
    path.join(run, 'browser-report.json'),
    JSON.stringify(
      {
        ...browserReport,
        passed: true,
        pipeline_id: flowId,
        session_id: session.id,
        processed_frames: session.processed_frames,
        metrics: session.last_result.metrics,
        product_labels: labels,
        scope:
          'Real browser + real API + real models; composed public-photo video',
      },
      null,
      2,
    ),
  );
  console.log(
    'PASS: actual saved workflow loads in Application, real video upload/start, matched final image, product labels and count metrics',
  );
} catch (error) {
  browserReport.error = error instanceof Error ? error.message : String(error);
  await writeFile(
    path.join(run, 'browser-report.json'),
    JSON.stringify(browserReport, null, 2),
  );
  await page
    ?.screenshot({
      path: path.join(run, 'browser-failure.png'),
      fullPage: true,
    })
    .catch(() => {});
  throw error;
} finally {
  if (activeSession?.id) {
    try {
      await fetch(`${backend}/api/realtime/sessions/${activeSession.id}/stop`, {
        method: 'POST',
      });
    } catch {
      /* already stopped */
    }
  }
  await browser?.close();
  await server?.close();
  worker.kill('SIGTERM');
  await Promise.race([
    new Promise((resolve) => worker.once('exit', resolve)),
    delay(5000),
  ]);
  if (worker.exitCode === null) worker.kill('SIGKILL');
  await writeFile(path.join(run, 'browser-backend.log'), logs);
}
