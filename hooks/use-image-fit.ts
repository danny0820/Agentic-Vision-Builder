'use client';

import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
} from 'react';
import { observeElementSize } from '@/lib/observe-element-size';

/** Fit both dimensions; the same explicit size is shared by the image and overlay. */
export function useImageFit(
  width: number,
  height: number,
  zoom: number | null,
) {
  const [container, setContainer] = useState<HTMLDivElement | null>(null);
  const viewportRef = useRef<HTMLDivElement | null>(null);
  const [size, setSize] = useState({ width: 0, height: 0 });
  const setViewport = useCallback((element: HTMLDivElement | null) => {
    viewportRef.current = element;
    setContainer(element);
  }, []);
  useEffect(() => {
    if (!container) return;
    return observeElementSize(container, (measured) => {
      // Leave room for fractional CSS pixels so fitting cannot toggle scrollbars.
      const next = {
        width: Math.max(1, measured.width - 2),
        height: Math.max(1, measured.height - 2),
      };
      setSize((previous) =>
        previous.width === next.width && previous.height === next.height
          ? previous
          : next,
      );
    });
  }, [container]);
  const scale =
    zoom ??
    (width > 0 && height > 0 && size.width && size.height
      ? Math.min(size.width / width, size.height / height, 1)
      : 0);
  const imageWidth = Math.max(1, width * scale);
  const imageHeight = Math.max(1, height * scale);
  const previous = useRef({ width: imageWidth, height: imageHeight });
  useLayoutEffect(() => {
    const viewport = viewportRef.current;
    if (viewport && previous.current.width > 1 && previous.current.height > 1) {
      const old = previous.current;
      const cw = viewport.clientWidth;
      const ch = viewport.clientHeight;
      const x =
        (viewport.scrollLeft + cw / 2 - Math.max(0, (cw - old.width) / 2)) /
        old.width;
      const y =
        (viewport.scrollTop + ch / 2 - Math.max(0, (ch - old.height) / 2)) /
        old.height;
      viewport.scrollLeft =
        zoom === null
          ? 0
          : x * imageWidth + Math.max(0, (cw - imageWidth) / 2) - cw / 2;
      viewport.scrollTop =
        zoom === null
          ? 0
          : y * imageHeight + Math.max(0, (ch - imageHeight) / 2) - ch / 2;
    }
    previous.current = { width: imageWidth, height: imageHeight };
  }, [container, imageWidth, imageHeight, zoom]);
  return {
    setViewport,
    style: { width: imageWidth, height: imageHeight },
    scale,
  };
}
