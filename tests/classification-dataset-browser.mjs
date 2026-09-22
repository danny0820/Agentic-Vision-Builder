// Activate the Python virtual environment before running. Creates only temporary
// synthetic datasets; requires Playwright (or PLAYWRIGHT_MODULE pointing to it).
import assert from 'node:assert/strict';
import { mkdtemp, mkdir, writeFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawn } from 'node:child_process';
import { createServer as createSocket } from 'node:net';
import { setTimeout as delay } from 'node:timers/promises';
import { createServer } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/postcss';

const { chromium } = await import(
  process.env.PLAYWRIGHT_MODULE || 'playwright'
);
const root = fileURLToPath(new URL('../', import.meta.url));
const temporary = await mkdtemp(path.join(tmpdir(), 'classification-browser-'));
const socket = createSocket();
await new Promise((resolve) => socket.listen(0, '127.0.0.1', resolve));
const port = socket.address().port;
await new Promise((resolve) => socket.close(resolve));
const backend = `http://127.0.0.1:${port}`;
const worker = spawn(
  'python',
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
    env: { ...process.env, INSPECTFLOW_DATA: path.join(temporary, 'runtime') },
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
try {
  let ready = false;
  for (let i = 0; i < 100; i++) {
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
    configFile: false,
    root,
    plugins: [react()],
    css: { postcss: { plugins: [tailwindcss()] } },
    resolve: { alias: { '@': root } },
    server: {
      watch: null,
      host: '127.0.0.1',
      port: 0,
      proxy: {
        '/api': {
          target: backend,
          headers: { origin: 'http://localhost:5173' },
        },
      },
    },
  });
  await server.listen();
  browser = await chromium.launch({ headless: true });
  const page = await browser.newPage({
    viewport: { width: 1050, height: 1100 },
  });
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  async function openJsonDataset(title = '使用既有 JSON 資料集') {
    const section = page
      .locator('summary')
      .filter({ has: page.getByText(title, { exact: true }) })
      .locator('..');
    await section.waitFor();
    if (!(await section.evaluate((element) => element.open)))
      await section.locator('summary').click();
  }
  const folder = path.join(temporary, '零件資料集');
  // BMP is deliberately generated locally: each image has different pixel bytes.
  for (const [classIndex, label] of ['正常', '刮傷', '缺角'].entries()) {
    const directory = path.join(folder, label, '批次一');
    await mkdir(directory, { recursive: true });
    for (let i = 0; i < 5; i++) {
      const image = Buffer.alloc(54 + 32 * 32 * 3, (classIndex * 5 + i) * 15);
      image.write('BM');
      image.writeUInt32LE(image.length, 2);
      image.fill(0, 6, 54);
      image.writeUInt32LE(54, 10);
      image.writeUInt32LE(40, 14);
      image.writeInt32LE(32, 18);
      image.writeInt32LE(32, 22);
      image.writeUInt16LE(1, 26);
      image.writeUInt16LE(24, 28);
      await writeFile(path.join(directory, `${i}.bmp`), image);
    }
  }
  await writeFile(path.join(folder, '說明.txt'), 'Ignored non-image file');
  await page.goto(
    server.resolvedUrls.local[0] + 'tests/classification-dataset.html',
  );
  await page
    .getByRole('button', { name: '上傳分類資料夾', exact: true })
    .waitFor();
  await page.getByLabel('選取分類資料集資料夾').setInputFiles(folder);
  await page.getByText('已匯入 3 類、15 張圖片。', { exact: true }).waitFor();
  const table = page.getByRole('table');
  await table.waitFor();
  assert.equal(await table.locator('tbody tr').count(), 3);
  assert.match(await table.locator('tfoot').innerText(), /合計\s+15\s+12\s+3/);
  const ratioInput = page.getByLabel('訓練集比例（%）');
  await ratioInput.fill('');
  await ratioInput.pressSequentially('10');
  assert.equal(await ratioInput.inputValue(), '10');
  assert.match(await table.locator('tfoot').innerText(), /合計\s+15\s+3\s+12/);
  await page.getByLabel('訓練集比例（%）').fill('60');
  assert.match(await table.locator('tfoot').innerText(), /合計\s+15\s+9\s+6/);
  await page.getByRole('button', { name: '保存流程' }).click();
  await page.getByText('流程已保存', { exact: true }).waitFor();
  await page.reload();
  await table.waitFor();
  assert.equal(await page.getByLabel('訓練集比例（%）').inputValue(), '60');
  assert.match(await table.locator('tfoot').innerText(), /合計\s+15\s+9\s+6/);
  const invalid = path.join(temporary, '無分類子資料夾');
  await mkdir(invalid);
  await writeFile(path.join(invalid, 'input.png'), 'invalid');
  await page.getByLabel('選取分類資料集資料夾').setInputFiles(invalid);
  await page.getByRole('alert').filter({ hasText: '分類子資料夾' }).waitFor();
  assert.equal(
    await table.locator('tbody tr').count(),
    3,
    'Failed replacement preserves previous dataset',
  );
  assert.equal(
    await page.getByRole('button', { name: '重新上傳分類資料夾' }).isEnabled(),
    true,
  );
  await openJsonDataset();
  const manifestPath = path.join(folder, 'training.json');
  await writeFile(
    manifestPath,
    JSON.stringify({
      samples: ['正常', '刮傷', '缺角'].flatMap((label) =>
        Array.from({ length: 5 }, (_, i) => ({
          image_path: `${label}/批次一/${i}.bmp`,
          split: i < 3 ? 'train' : 'validation',
          target: { classification_label: label },
        })),
      ),
    }),
  );
  await page.getByLabel('訓練資料集 JSON 檔案').setInputFiles(manifestPath);
  await page.getByLabel('JSON 圖片資料夾').setInputFiles(folder);
  await page
    .getByRole('button', { name: '上傳訓練資料集', exact: true })
    .click();
  await page
    .getByText('已匯入 training.json，共 15 張圖片。', { exact: true })
    .waitFor();
  assert.equal(await page.getByLabel('訓練集比例（%）').count(), 0);
  await page.getByRole('button', { name: '加入旋轉擴增', exact: true }).click();
  await page.getByRole('button', { name: '設定旋轉擴增', exact: true }).click();
  await page.getByRole('combobox', { name: '順時針旋轉角度' }).click();
  await page.getByRole('option', { name: '180°', exact: true }).click();
  await page.getByRole('spinbutton', { name: /隨機套用圖片比例/ }).fill('30');
  await page.getByRole('button', { name: '套用並保存', exact: true }).click();
  await page.getByRole('button', { name: '保存流程', exact: true }).click();
  await page.getByText('流程已保存', { exact: true }).waitFor();
  await page.reload();
  await page.getByRole('button', { name: '加入旋轉擴增', exact: true }).click();
  await page.getByRole('button', { name: '設定旋轉擴增', exact: true }).click();
  assert.match(
    await page.getByRole('combobox', { name: '順時針旋轉角度' }).innerText(),
    /180/,
  );
  assert.equal(
    await page
      .getByRole('spinbutton', { name: /隨機套用圖片比例/ })
      .inputValue(),
    '30',
  );
  await page.getByRole('button', { name: '取消', exact: true }).click();
  await openJsonDataset();
  await page
    .getByText('目前已設定 JSON 訓練資料集。', { exact: true })
    .waitFor();
  await page.getByRole('button', { name: '設定 ROI', exact: true }).click();
  await page.getByRole('button', { name: '框選 ROI', exact: true }).click();
  assert.equal(
    await page
      .getByRole('button', { name: '上傳框選用圖片', exact: true })
      .isEnabled(),
    true,
  );
  await page.getByRole('button', { name: '取消', exact: true }).click();
  await page.screenshot({
    path: '/tmp/inspectflow-classification-dataset.png',
    fullPage: true,
  });
  await page.goto(
    server.resolvedUrls.local[0] +
      'tests/classification-dataset.html?method=detector',
  );
  await page
    .getByRole('button', { name: '選擇圖片資料夾', exact: true })
    .first()
    .waitFor();
  assert.equal(
    await page
      .getByRole('button', { name: '選擇 label 資料夾', exact: true })
      .isEnabled(),
    false,
  );
  await writeFile(path.join(folder, 'broken.png'), 'not an image');
  for (let i = 0; i < 25; i++)
    await writeFile(path.join(folder, `unsupported-${i}.txt`), 'unsupported');
  await page.getByLabel('偵測訓練圖片資料夾').setInputFiles(folder);
  const review = page.getByRole('dialog', { name: '訓練資料檢查' });
  await review.waitFor();
  await review.getByRole('button', { name: '下一頁', exact: true }).waitFor();
  await review
    .getByRole('button', { name: '一鍵移除全部問題資料', exact: true })
    .click();
  await review.getByRole('button', { name: '完成檢查', exact: true }).click();
  // Review removal changes only the pending selection; the original still exists.
  await page.getByText('已選取 15 張訓練圖片。', { exact: true }).waitFor();

  const labelFolder = path.join(temporary, 'labels');
  for (const label of ['正常', '刮傷', '缺角']) {
    const directory = path.join(labelFolder, label, '批次一');
    await mkdir(directory, { recursive: true });
    for (let i = 0; i < 5; i++)
      await writeFile(path.join(directory, `${i}.txt`), '0 0.5 0.5 0.4 0.4');
  }
  await writeFile(path.join(labelFolder, 'classes.txt'), 'part\n');
  await rm(path.join(labelFolder, '正常', '批次一', '0.txt'));
  await writeFile(
    path.join(labelFolder, '正常', '批次一', '1.txt'),
    '0 NaN 0.5 0.4 0.4',
  );
  await writeFile(path.join(labelFolder, 'extra.txt'), '0 0.5 0.5 0.4 0.4');
  await page.getByLabel('偵測訓練 label 資料夾').setInputFiles(labelFolder);
  await review.waitFor();
  assert.equal(
    await review
      .getByRole('button', { name: '完成檢查', exact: true })
      .isEnabled(),
    false,
  );
  await review.getByText('正常/批次一/0.bmp', { exact: true }).waitFor();
  await page.screenshot({
    path: '/tmp/inspectflow-dataset-review.png',
    fullPage: true,
    animations: 'disabled',
  });
  const replacementLabel = path.join(temporary, 'corrected.txt');
  await writeFile(replacementLabel, '0 0.5 0.5 0.4 0.4');
  for (const name of ['正常/批次一/0.bmp', '正常/批次一/1.txt']) {
    const row = review
      .getByRole('row')
      .filter({ has: page.getByText(name, { exact: true }) });
    const chooser = page.waitForEvent('filechooser');
    await row
      .getByRole('button', { name: '補上／替換 label', exact: true })
      .click();
    await (await chooser).setFiles(replacementLabel);
    await row.waitFor({ state: 'detached' });
  }
  await review
    .getByRole('row')
    .filter({ has: page.getByText('extra.txt', { exact: true }) })
    .getByRole('button', { name: '從本次上傳移除', exact: true })
    .click();
  await review
    .getByText('問題已全部處理完成，可以繼續確認類別與上傳。', { exact: true })
    .waitFor();
  await review.getByRole('button', { name: '完成檢查', exact: true }).click();

  await page.getByText('已配對 15 張圖片與標註。', { exact: true }).waitFor();
  assert.equal(await page.getByLabel('類別 0 名稱').inputValue(), 'part');
  await page.getByLabel('訓練集比例（%）').fill('60');
  await page.screenshot({
    path: '/tmp/inspectflow-detection-upload-steps.png',
    fullPage: true,
  });
  await page
    .getByRole('button', { name: '確認並上傳訓練資料集', exact: true })
    .click();
  await page
    .getByText(
      '已匯入 YOLO 圖片與標註資料集，共 15 張圖片。訓練集 9 張、驗證集 6 張。',
      { exact: true },
    )
    .waitFor();
  await page.getByRole('button', { name: '保存流程', exact: true }).click();
  await page.reload();
  await page
    .getByText('已設定訓練資料集；完成新的上傳後才會替換。', { exact: true })
    .waitFor();
  await rm(path.join(folder, 'broken.png'));
  await openJsonDataset('使用 JSON 資料集');
  await page.getByLabel('JSON 圖片資料夾').setInputFiles(folder);
  const detectorManifest = path.join(temporary, 'detector.json');
  await writeFile(
    detectorManifest,
    JSON.stringify({
      samples: ['正常', '刮傷', '缺角'].flatMap((label) =>
        Array.from({ length: 5 }, (_, i) => ({
          image_path: `${label}/批次一/${i}.bmp`,
          split: i < 3 ? 'train' : 'validation',
          target: {
            boxes: [{ label: 'part', x: 0.1, y: 0.1, w: 0.5, h: 0.5 }],
          },
        })),
      ),
    }),
  );
  await page.getByLabel('訓練資料集 JSON 檔案').setInputFiles(detectorManifest);
  await page.getByText('已選取 15 張圖片。', { exact: true }).waitFor();
  await page
    .getByRole('button', { name: '上傳訓練資料集', exact: true })
    .click();
  await page
    .getByText('已匯入 detector.json，共 15 張圖片。', { exact: true })
    .waitFor();
  for (const title of [
    'Mosaic 四圖拼接',
    'MixUp 影像混合',
    'CutMix 區域混合',
    'HSV 色彩擴增',
  ])
    await page
      .getByRole('button', { name: `加入${title}`, exact: true })
      .waitFor();
  await page
    .getByRole('button', { name: '加入CutMix 區域混合', exact: true })
    .click();
  await page
    .getByRole('button', { name: '設定 CutMix 擴增', exact: true })
    .click();
  await page.getByRole('spinbutton', { name: /隨機套用圖片比例/ }).fill('25');
  await page.getByRole('button', { name: '套用並保存', exact: true }).click();
  await page.getByRole('button', { name: '保存流程', exact: true }).click();
  await page.getByText('流程已保存', { exact: true }).waitFor();
  await page.reload();
  await page
    .getByRole('button', { name: '加入CutMix 區域混合', exact: true })
    .click();
  await page
    .getByRole('button', { name: '設定 CutMix 擴增', exact: true })
    .click();
  assert.equal(
    await page
      .getByRole('spinbutton', { name: /隨機套用圖片比例/ })
      .inputValue(),
    '25',
  );
  await page.screenshot({
    path: '/tmp/inspectflow-yolo-cutmix.png',
    fullPage: true,
  });
  assert.deepEqual(errors, []);
  console.log(
    'Classification browser: real folder upload, 3 classes, per-class split, save/reload, failed replacement, JSON file import and rotation node configuration passed.',
  );
} finally {
  await browser?.close();
  await server?.close();
  worker.kill('SIGTERM');
  await new Promise((resolve) => {
    if (worker.exitCode !== null) resolve();
    else worker.once('exit', resolve);
  });
  await rm(temporary, { recursive: true, force: true });
}
