'use client';

import {
  createContext,
  useContext,
  useEffect,
  useRef,
  useState,
  type CSSProperties,
  type HTMLAttributes,
} from 'react';
import { observeElementSize } from '@/lib/observe-element-size';

type Side = 'left' | 'right';
const ResizeContext = createContext<(side: Side, width: number) => void>(
  () => {},
);

export default function ResizableWorkspace({
  children,
  style,
  ...props
}: HTMLAttributes<HTMLDivElement>) {
  const root = useRef<HTMLDivElement>(null);
  const [widths, setWidths] = useState<Partial<Record<Side, number>>>({});
  useEffect(() => {
    const container = root.current;
    if (!container) return;
    return observeElementSize(container, () => {
      const visibleWidths: Partial<Record<Side, number>> = {};
      for (const side of ['left', 'right'] as const) {
        const handle = container.querySelector<HTMLElement>(
          `[data-resize-side="${side}"]`,
        );
        if (handle?.getClientRects().length && handle.parentElement) {
          visibleWidths[side] =
            handle.parentElement.getBoundingClientRect().width;
        }
      }
      setWidths((previous) => {
        let next = previous;
        for (const side of ['left', 'right'] as const) {
          const requested = previous[side];
          const visible = visibleWidths[side];
          if (requested && visible && requested > visible + 1) {
            next = { ...next, [side]: visible };
          }
        }
        return next;
      });
    });
  }, []);

  function resize(side: Side, width: number) {
    const container = root.current;
    if (!container) return;
    const handle = container.querySelector<HTMLElement>(
      `[data-resize-side="${side}"]`,
    );
    const pane = handle?.parentElement;
    if (!pane || !handle.getClientRects().length) return;
    const other = container.querySelector<HTMLElement>(
      `[data-resize-side="${side === 'left' ? 'right' : 'left'}"]`,
    );
    const otherRect = other?.getClientRects().length
      ? other.parentElement?.getBoundingClientRect()
      : undefined;
    const sameRow =
      otherRect &&
      Math.abs(otherRect.top - pane.getBoundingClientRect().top) < 1;
    const otherWidth = sameRow ? otherRect.width : 0;
    const style = getComputedStyle(container);
    const padding =
      parseFloat(style.paddingLeft) + parseFloat(style.paddingRight);
    const gaps = (parseFloat(style.columnGap) || 0) * (otherWidth ? 2 : 1);
    const minimum =
      parseFloat(getComputedStyle(pane).getPropertyValue('--pane-min-width')) ||
      160;
    const available = Math.max(
      0,
      container.clientWidth - padding - gaps - otherWidth - 280,
    );
    setWidths((previous) => ({
      ...previous,
      [side]: Math.min(available, Math.max(minimum, width)),
    }));
  }
  return (
    <ResizeContext.Provider value={resize}>
      <div
        {...props}
        ref={root}
        style={
          {
            ...style,
            '--pane-left': widths.left ? `${widths.left}px` : undefined,
            '--pane-right': widths.right ? `${widths.right}px` : undefined,
          } as CSSProperties
        }
      >
        {children}
      </div>
    </ResizeContext.Provider>
  );
}

export function PanelResizeHandle({
  side,
  label,
}: {
  side: Side;
  label: string;
}) {
  const resize = useContext(ResizeContext);
  const drag = useRef<{ x: number; width: number } | null>(null);
  const direction = side === 'left' ? 1 : -1;
  return (
    <button
      type="button"
      className={`panel-resize-handle resize-${side}`}
      data-resize-side={side}
      aria-label={`調整${label}寬度`}
      title={`拖曳或使用左右方向鍵調整${label}寬度`}
      onPointerDown={(event) => {
        event.preventDefault();
        event.currentTarget.focus();
        event.currentTarget.setPointerCapture(event.pointerId);
        drag.current = {
          x: event.clientX,
          width:
            event.currentTarget.parentElement!.getBoundingClientRect().width,
        };
      }}
      onPointerMove={(event) => {
        if (drag.current)
          resize(
            side,
            drag.current.width + direction * (event.clientX - drag.current.x),
          );
      }}
      onPointerUp={() => {
        drag.current = null;
      }}
      onPointerCancel={() => {
        drag.current = null;
      }}
      onLostPointerCapture={() => {
        drag.current = null;
      }}
      onKeyDown={(event) => {
        if (!['ArrowLeft', 'ArrowRight'].includes(event.key)) return;
        event.preventDefault();
        const delta = (event.key === 'ArrowRight' ? 20 : -20) * direction;
        resize(
          side,
          event.currentTarget.parentElement!.getBoundingClientRect().width +
            delta,
        );
      }}
    >
      <span aria-hidden />
    </button>
  );
}
