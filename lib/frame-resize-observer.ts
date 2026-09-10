const installationMarker = Symbol.for('inspectflow.frameResizeObserver');

/** Keep dependency-owned resize callbacks out of the native delivery cycle. */
export function createFrameResizeObserver(
  NativeObserver: typeof ResizeObserver,
  requestFrame: typeof requestAnimationFrame,
  cancelFrame: typeof cancelAnimationFrame,
): typeof ResizeObserver {
  return class FrameResizeObserver extends NativeObserver {
    private readonly targets = new Set<Element>();
    private readonly pending = new Map<Element, ResizeObserverEntry>();
    private frame: number | null = null;

    constructor(callback: ResizeObserverCallback) {
      if (typeof callback !== 'function') {
        throw new TypeError('ResizeObserver callback must be a function');
      }
      super((entries) => {
        for (const entry of entries) {
          if (this.targets.has(entry.target)) {
            this.pending.set(entry.target, entry);
          }
        }
        if (!this.pending.size || this.frame !== null) return;
        this.frame = requestFrame(() => {
          this.frame = null;
          const batch = [...this.pending.values()];
          this.pending.clear();
          // No error filtering: exceptions still reach the browser/overlay.
          if (batch.length) callback.call(this, batch, this);
        });
      });
    }

    observe(target: Element, options?: ResizeObserverOptions) {
      super.observe(target, options);
      this.targets.add(target);
    }

    unobserve(target: Element) {
      super.unobserve(target);
      this.targets.delete(target);
      this.pending.delete(target);
      if (!this.pending.size) this.cancelPendingFrame();
    }

    disconnect() {
      super.disconnect();
      this.targets.clear();
      this.pending.clear();
      this.cancelPendingFrame();
    }

    private cancelPendingFrame() {
      if (this.frame !== null) cancelFrame(this.frame);
      this.frame = null;
    }
  };
}

export function installFrameResizeObserver() {
  if (typeof window === 'undefined' || !window.ResizeObserver) return;
  const NativeObserver = window.ResizeObserver;
  // Client bootstrap/HMR may execute again; never stack scheduling wrappers.
  if (Reflect.get(NativeObserver, installationMarker) === true) return;
  const Observer = createFrameResizeObserver(
    NativeObserver,
    window.requestAnimationFrame.bind(window),
    window.cancelAnimationFrame.bind(window),
  );
  Object.defineProperty(Observer, installationMarker, { value: true });
  window.ResizeObserver = Observer;
}
