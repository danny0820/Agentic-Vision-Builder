import assert from 'node:assert/strict';
import { observeElementSize } from '../lib/observe-element-size.ts';

const originals = {
  ResizeObserver: globalThis.ResizeObserver,
  requestAnimationFrame: globalThis.requestAnimationFrame,
  cancelAnimationFrame: globalThis.cancelAnimationFrame,
};
const frames = new Map();
let frameId = 0;
let observer;
globalThis.requestAnimationFrame = (callback) => {
  frames.set(++frameId, callback);
  return frameId;
};
globalThis.cancelAnimationFrame = (id) => frames.delete(id);
globalThis.ResizeObserver = class {
  constructor(callback) {
    this.callback = callback;
    observer = this;
  }
  observe(element) {
    this.element = element;
  }
  disconnect() {
    this.disconnected = true;
  }
  notify() {
    this.callback([], this);
  }
};
function paint() {
  const pending = [...frames.values()];
  frames.clear();
  for (const callback of pending) callback();
}

try {
  let visible = true;
  const element = {
    clientWidth: 320,
    clientHeight: 240,
    checkVisibility: () => visible,
  };
  const measurements = [];
  const stop = observeElementSize(element, (size) => {
    measurements.push(size);
    // Model a React render changing the observed layout. Its notification
    // must never re-enter the callback in the same delivery/paint cycle.
    if (measurements.length === 1) {
      element.clientWidth = 300;
      observer.notify();
    }
  });
  assert.equal(observer.element, element);
  observer.notify();
  observer.notify();
  assert.equal(
    measurements.length,
    0,
    'initial and resize callbacks are deferred',
  );
  assert.equal(frames.size, 1, 'rapid notifications share one frame');
  paint();
  assert.deepEqual(measurements, [{ width: 320, height: 240 }]);
  assert.equal(frames.size, 1, 'layout feedback is deferred to a later frame');
  paint();
  assert.deepEqual(measurements[1], { width: 300, height: 240 });
  observer.notify();
  paint();
  assert.equal(
    measurements.length,
    2,
    'unchanged dimensions do not render again',
  );

  visible = false;
  element.clientWidth = 0;
  observer.notify();
  paint();
  assert.equal(
    measurements.length,
    2,
    'closed details retain their last real size',
  );
  visible = true;
  observer.notify();
  paint();
  assert.equal(measurements.length, 2, 'zero-size containers are not fitted');
  element.clientWidth = 360;
  observer.notify();
  paint();
  assert.deepEqual(measurements[2], { width: 360, height: 240 });

  observer.notify();
  const pending = [...frames.values()][0];
  stop();
  assert.equal(observer.disconnected, true);
  assert.equal(frames.size, 0, 'unmount cancels pending work');
  pending();
  observer.notify();
  assert.equal(
    measurements.length,
    3,
    'late callbacks cannot update unmounted UI',
  );
  assert.equal(frames.size, 0);
  console.log('Resize observer regression checks passed.');
} finally {
  for (const [key, value] of Object.entries(originals)) {
    if (value === undefined) delete globalThis[key];
    else globalThis[key] = value;
  }
}
