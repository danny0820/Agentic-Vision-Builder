import assert from 'node:assert/strict';
import {
  createFrameResizeObserver,
  installFrameResizeObserver,
} from '../lib/frame-resize-observer.ts';

const frames = new Map();
let id = 0;
const requestFrame = (callback) => {
  frames.set(++id, callback);
  return id;
};
const cancelFrame = (frame) => frames.delete(frame);
const callbacks = new WeakMap();
class NativeObserver {
  constructor(callback) {
    callbacks.set(this, callback);
  }
  observe(target, options) {
    this.lastObservation = { target, options };
  }
  unobserve(target) {
    this.lastUnobserved = target;
  }
  disconnect() {
    this.disconnected = true;
  }
}
const notify = (observer, entries) =>
  callbacks.get(observer)(entries, observer);
const paint = () => {
  const batch = [...frames.values()];
  frames.clear();
  for (const callback of batch) callback();
};
const Observer = createFrameResizeObserver(
  NativeObserver,
  requestFrame,
  cancelFrame,
);
const first = {};
const second = {};
const calls = [];
const observer = new Observer(function (entries, instance) {
  calls.push({ entries, instance, receiver: this });
});
observer.observe(first, { box: 'border-box' });
assert.deepEqual(observer.lastObservation, {
  target: first,
  options: { box: 'border-box' },
});
observer.observe(second);
notify(observer, [{ target: first, width: 100 }]);
notify(observer, [
  { target: first, width: 120 },
  { target: second, width: 80 },
]);
assert.equal(
  calls.length,
  0,
  'dependency callback does not run during native delivery',
);
assert.equal(frames.size, 1);
paint();
assert.deepEqual(calls[0].entries, [
  { target: first, width: 120 },
  { target: second, width: 80 },
]);
assert.equal(calls[0].instance, observer);
assert.equal(calls[0].receiver, observer);
assert.ok(observer instanceof NativeObserver);

notify(observer, [{ target: first }, { target: second }]);
observer.unobserve(first);
paint();
assert.deepEqual(calls[1].entries, [{ target: second }]);
notify(observer, [{ target: second }]);
observer.disconnect();
assert.equal(frames.size, 0);
notify(observer, [{ target: second }]);
assert.equal(frames.size, 0, 'late notifications after disconnect are ignored');
observer.observe(first);
notify(observer, [{ target: first }]);
paint();
assert.equal(calls.length, 3, 'a disconnected observer can be reused');

let feedbackCalls = 0;
const feedback = new Observer(() => {
  if (++feedbackCalls === 1) notify(feedback, [{ target: first }]);
});
feedback.observe(first);
notify(feedback, [{ target: first }]);
paint();
assert.equal(feedbackCalls, 1);
paint();
assert.equal(
  feedbackCalls,
  2,
  'callback layout feedback is delivered next frame',
);
feedback.disconnect();

const boom = new Error('callback failure');
const failing = new Observer(() => {
  throw boom;
});
failing.observe(first);
notify(failing, [{ target: first }]);
assert.throws(
  paint,
  (error) => error === boom,
  'real errors are never suppressed',
);
failing.disconnect();
assert.throws(() => new Observer(null), TypeError);

installFrameResizeObserver(); // Safe in SSR/Node where window does not exist.
const previousWindow = globalThis.window;
try {
  globalThis.window = {
    ResizeObserver: NativeObserver,
    requestAnimationFrame: requestFrame,
    cancelAnimationFrame: cancelFrame,
  };
  installFrameResizeObserver();
  const installed = window.ResizeObserver;
  installFrameResizeObserver();
  assert.equal(window.ResizeObserver, installed, 'bootstrap/HMR is idempotent');
} finally {
  if (previousWindow === undefined) delete globalThis.window;
  else globalThis.window = previousWindow;
}
console.log('Frame resize observer regression checks passed.');
