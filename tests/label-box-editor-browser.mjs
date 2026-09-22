// Run with Playwright installed, or set PLAYWRIGHT_MODULE to its index.mjs.
// Uses synthetic API fixtures; never reads or writes workstation datasets.
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';
import react from '@vitejs/plugin-react';

const { chromium } = await import(
  process.env.PLAYWRIGHT_MODULE || 'playwright'
);
const root = fileURLToPath(new URL('../', import.meta.url));
const server = await createServer({
  configFile: false,
  root,
  plugins: [react()],
  resolve: { alias: { '@': root } },
  server: { host: '127.0.0.1', port: 0, watch: null },
});
await server.listen();
const browser = await chromium.launch({ headless: true });
try {
  const page = await browser.newPage({
    viewport: { width: 1440, height: 1000 },
  });
  const errors = [];
  let pendingSave = null;
  page.on('pageerror', (error) => errors.push(error.message));
  const original = { class_id: 0, x: 0.2, y: 0.2, w: 0.3, h: 0.3 };
  const dataset = {
    id: 'fixture',
    name: 'Mouse regression',
    mode: 'detection',
    classes: ['scratch'],
    created: 0,
    image_count: 1,
    labeled_count: 1,
    images: [
      {
        id: 'image',
        name: 'fixture.svg',
        width: 600,
        height: 400,
        url:
          'data:image/svg+xml,' +
          encodeURIComponent(
            '<svg xmlns="http://www.w3.org/2000/svg" width="600" height="400"><rect width="600" height="400" fill="#304050"/></svg>',
          ),
        boxes: [{ ...original }],
        label: null,
        reviewed: true,
      },
    ],
  };
  await page.route('**/api/**', async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    if (request.method() === 'PUT' && path.endsWith('/images/image')) {
      if (pendingSave) await pendingSave;
      Object.assign(dataset.images[0], request.postDataJSON());
      await route.fulfill({ json: dataset.images[0] });
    } else if (path === '/api/labels/datasets') {
      await route.fulfill({ json: [dataset] });
    } else if (path === '/api/labels/datasets/fixture') {
      await route.fulfill({ json: dataset });
    } else {
      await route.fulfill({ status: 404, json: { detail: path } });
    }
  });
  const url = server.resolvedUrls.local[0] + 'tests/label-box-editor.html';
  const canvas = page.getByLabel('物件標註畫布');
  const outlines = canvas.locator('.label-outline > rect').first();
  async function reset() {
    dataset.images[0].boxes = [{ ...original }];
    await page.goto(url);
    await outlines.waitFor();
    await page.waitForFunction(
      () =>
        document
          .querySelector('[aria-label="物件標註畫布"]')
          ?.getBoundingClientRect().width > 500,
    );
  }
  async function drag(from, to, button = 'left') {
    const bounds = await canvas.boundingBox();
    await page.mouse.move(
      bounds.x + bounds.width * from[0],
      bounds.y + bounds.height * from[1],
    );
    await page.mouse.down({ button });
    await page.mouse.move(
      bounds.x + bounds.width * to[0],
      bounds.y + bounds.height * to[1],
      { steps: 8 },
    );
    await page.mouse.up({ button });
  }
  async function expectBox(expected) {
    const actual = await outlines.evaluate((rect) =>
      ['x', 'y', 'width', 'height'].map((key) =>
        Number(rect.getAttribute(key)),
      ),
    );
    expected.forEach((value, i) =>
      assert.ok(
        Math.abs(actual[i] - value) < 1.1,
        `coordinate ${i}: expected ${value}, got ${actual[i]}`,
      ),
    );
    assert.equal(
      await canvas.locator('.label-outline').count(),
      1,
      'editing must not create another box',
    );
  }
  await reset();
  await drag([0.35, 0.35], [0.45, 0.45]);
  await expectBox([180, 120, 180, 120]);
  await page.getByRole('button', { name: '保存', exact: true }).click();
  await page.getByText('標註已保存', { exact: true }).waitFor();
  assert.ok(
    Math.abs(dataset.images[0].boxes[0].x - 0.3) < 0.002,
    'save moved coordinates',
  );
  await page.reload();
  await outlines.waitFor();
  await expectBox([180, 120, 180, 120]);

  // A click only selects; cancelled gestures must leave saved data untouched.
  await reset();
  await outlines.click();
  assert.equal(
    await page.getByRole('button', { name: '保存', exact: true }).isDisabled(),
    true,
  );
  for (const cancel of ['escape', 'pointercancel', 'lostcapture']) {
    const bounds = await canvas.boundingBox();
    await canvas.evaluate((element) => {
      element.addEventListener(
        'gotpointercapture',
        (event) => {
          element.dataset.pointerId = String(event.pointerId);
        },
        { once: true },
      );
    });
    await page.mouse.move(
      bounds.x + bounds.width * 0.35,
      bounds.y + bounds.height * 0.35,
    );
    await page.mouse.down();
    await page.mouse.move(
      bounds.x + bounds.width * 0.45,
      bounds.y + bounds.height * 0.45,
      { steps: 3 },
    );
    await expectBox([180, 120, 180, 120]);
    if (cancel === 'escape') {
      await page.keyboard.press('Escape');
    } else {
      await canvas.evaluate((element, kind) => {
        const pointerId = Number(element.dataset.pointerId);
        if (kind === 'lostcapture') element.releasePointerCapture(pointerId);
        else
          element.dispatchEvent(
            new PointerEvent('pointercancel', { pointerId, bubbles: true }),
          );
      }, cancel);
    }
    await page.mouse.up();
    await expectBox([120, 80, 180, 120]);
    assert.equal(
      await page
        .getByRole('button', { name: '保存', exact: true })
        .isDisabled(),
      true,
    );
  }

  // The existing save lock must prevent editing and drawing while a save is pending.
  await drag([0.35, 0.35], [0.45, 0.45]);
  let finishSave;
  pendingSave = new Promise((resolve) => {
    finishSave = resolve;
  });
  await page.getByRole('button', { name: '保存', exact: true }).click();
  await page.getByText('處理中…', { exact: true }).waitFor();
  await drag([0.45, 0.45], [0.55, 0.55]);
  await drag([0.8, 0.8], [0.9, 0.9]);
  await expectBox([180, 120, 180, 120]);
  finishSave();
  pendingSave = null;
  await page.getByText('標註已保存', { exact: true }).waitFor();

  // Every corner/edge must resize only the intended dimensions.
  for (const [from, to, expected] of [
    [
      [0.2, 0.2],
      [0.1, 0.1],
      [60, 40, 240, 160],
    ],
    [
      [0.35, 0.2],
      [0.4, 0.1],
      [120, 40, 180, 160],
    ],
    [
      [0.5, 0.2],
      [0.6, 0.1],
      [120, 40, 240, 160],
    ],
    [
      [0.5, 0.35],
      [0.6, 0.4],
      [120, 80, 240, 120],
    ],
    [
      [0.5, 0.5],
      [0.6, 0.6],
      [120, 80, 240, 160],
    ],
    [
      [0.35, 0.5],
      [0.4, 0.6],
      [120, 80, 180, 160],
    ],
    [
      [0.2, 0.5],
      [0.1, 0.6],
      [60, 80, 240, 160],
    ],
    [
      [0.2, 0.35],
      [0.1, 0.4],
      [60, 80, 240, 120],
    ],
  ]) {
    await reset();
    await outlines.click();
    await drag(from, to);
    await expectBox(expected);
  }
  await reset();
  await drag([0.35, 0.35], [-0.2, -0.2]);
  await expectBox([0, 0, 180, 120]);
  await reset();
  await drag([0.35, 0.35], [1.2, 1.2]);
  await expectBox([420, 280, 180, 120]);
  await reset();
  await outlines.click();
  await drag([0.5, 0.5], [1.2, 1.2]);
  await expectBox([120, 80, 480, 320]);
  await reset();
  await outlines.click();
  await drag([0.2, 0.2], [0.7, 0.7]);
  await expectBox([298, 198, 2, 2]);
  const label = await canvas.locator('.label-outline text').boundingBox();
  const tinyCanvas = await canvas.boundingBox();
  await page.mouse.move(label.x + label.width / 2, label.y + label.height / 2);
  await page.mouse.down();
  await page.mouse.move(
    label.x + label.width / 2 + tinyCanvas.width * 0.1,
    label.y + label.height / 2 + tinyCanvas.height * 0.1,
    { steps: 3 },
  );
  await page.mouse.up();
  await expectBox([358, 238, 2, 2]);
  await reset();
  await page.getByLabel('放大標註影像').click();
  await drag([0.35, 0.35], [0.45, 0.45]);
  await expectBox([180, 120, 180, 120]);
  if (process.env.LABEL_EDITOR_SCREENSHOT)
    await page.screenshot({ path: process.env.LABEL_EDITOR_SCREENSHOT });
  await reset();
  await drag([0.35, 0.35], [0.45, 0.45], 'right');
  await expectBox([120, 80, 180, 120]);
  await drag([0.8, 0.8], [0.6, 0.6]);
  assert.equal(
    await canvas.locator('.label-outline').count(),
    2,
    'blank canvas still draws',
  );
  // Move the first box while the newly drawn second box is selected.
  await drag([0.35, 0.35], [0.45, 0.45]);
  await page.getByRole('button', { name: '保存', exact: true }).click();
  await page.getByText('標註已保存', { exact: true }).waitFor();
  assert.equal(dataset.images[0].boxes.length, 2);
  const [first, second] = dataset.images[0].boxes;
  assert.ok(Math.abs(first.x - 0.3) < 0.002 && Math.abs(first.y - 0.3) < 0.002);
  assert.ok(
    Math.abs(second.x - 0.6) < 0.002 && Math.abs(second.w - 0.2) < 0.002,
  );
  assert.equal(first.class_id, 0);
  dataset.classes.push('dent');
  second.class_id = 1;
  await page.reload();
  await outlines.waitFor();
  await drag([0.7, 0.7], [0.8, 0.7]);
  await page.getByRole('button', { name: '保存', exact: true }).click();
  await page.getByText('標註已保存', { exact: true }).waitFor();
  assert.deepEqual(
    dataset.images[0].boxes[0],
    first,
    'moving box 2 preserves box 1',
  );
  assert.equal(
    dataset.images[0].boxes[1].class_id,
    1,
    'moving box 2 preserves its class',
  );
  assert.ok(Math.abs(dataset.images[0].boxes[1].x - 0.7) < 0.002);
  assert.deepEqual(errors, [], 'no browser errors');
  console.log(
    'Label box browser regression passed: move, eight handles, boundaries, minimum size, zoom, draw, selection, cancellation, save lock, save/reload.',
  );
} finally {
  await browser.close();
  await server.close();
}
