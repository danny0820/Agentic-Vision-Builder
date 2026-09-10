import { createFrameResizeObserver } from '../lib/frame-resize-observer.ts';
const Native = window.ResizeObserver;
const Deferred = createFrameResizeObserver(
  Native,
  requestAnimationFrame,
  cancelAnimationFrame,
);
const fixture = document.getElementById('fixture');
const result = document.getElementById('result');
async function exercise(Observer) {
  fixture.style.width = '100px';
  let loopErrors = 0;
  let callbacks = 0;
  const onError = (event) => {
    if (
      event.message ===
      'ResizeObserver loop completed with undelivered notifications.'
    )
      loopErrors++;
  };
  window.addEventListener('error', onError);
  const observer = new Observer(() => {
    callbacks++;
    if (fixture.offsetWidth === 100) fixture.style.width = '150px';
  });
  observer.observe(fixture);
  // Allow native delivery, deferred callback, follow-up resize, and settling.
  for (let i = 0; i < 10; i++) await new Promise(requestAnimationFrame);
  observer.disconnect();
  window.removeEventListener('error', onError);
  return { loopErrors, callbacks, width: fixture.offsetWidth };
}
const native = await exercise(Native);
const deferred = await exercise(Deferred);
await import('../instrumentation-client.ts');
const installed = await exercise(window.ResizeObserver);
const passed =
  native.loopErrors > 0 &&
  deferred.loopErrors === 0 &&
  deferred.callbacks >= 2 &&
  deferred.width === 150 &&
  installed.loopErrors === 0 &&
  installed.callbacks >= 2 &&
  installed.width === 150;
result.textContent = JSON.stringify(
  { passed, native, deferred, installed },
  null,
  2,
);
document.title = passed
  ? 'PASS: ResizeObserver regression'
  : 'FAIL: ResizeObserver regression';
