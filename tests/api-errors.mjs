import assert from 'node:assert/strict';
import { api } from '../lib/inspection.ts';

const originalFetch = globalThis.fetch;
try {
  for (const [status, message] of [
    [504, /逾時/],
    [502, /無法連線/],
    [413, /過大/],
    [500, /500/],
  ]) {
    globalThis.fetch = async () =>
      new Response('<html>Proxy error</html>', { status });
    await assert.rejects(api('/test', 'POST'), message);
  }
  globalThis.fetch = async () =>
    Response.json({ detail: '標註缺少對應圖片' }, { status: 422 });
  await assert.rejects(api('/test', 'POST'), /標註缺少對應圖片/);
  globalThis.fetch = async () => Response.json({ status: 'ok' });
  assert.deepEqual(await api('/test'), { status: 'ok' });
} finally {
  globalThis.fetch = originalFetch;
}
console.log('API errors: proxy statuses and backend validation passed.');
