export type ElementSize = { width: number; height: number };

/** Deliver measurements outside the browser's ResizeObserver layout cycle. */
export function observeElementSize(
  element: HTMLElement,
  onSize: (size: ElementSize) => void,
) {
  let frame: number | null = null;
  let disposed = false;
  let previous: ElementSize | undefined;

  const schedule = () => {
    if (disposed || frame !== null) return;
    frame = requestAnimationFrame(() => {
      frame = null;
      // Native details retain their children while closed. Do not force a
      // measurement or publish a fake 1px size for that hidden subtree.
      if (disposed || element.checkVisibility?.() === false) return;
      const width = element.clientWidth;
      const height = element.clientHeight;
      if (width <= 0 || height <= 0) return;
      const next = { width, height };
      if (previous?.width === width && previous.height === height) return;
      previous = next;
      onSize(next);
    });
  };

  const observer = new ResizeObserver(schedule);
  observer.observe(element);
  // Initial observation follows the same deferred path as subsequent changes.
  schedule();
  return () => {
    disposed = true;
    observer.disconnect();
    if (frame !== null) cancelAnimationFrame(frame);
  };
}
