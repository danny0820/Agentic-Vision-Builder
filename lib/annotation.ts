import type { Box, Rect } from './inspection';
export type Point = { x: number; y: number };
export type ResizeHandle = 'nw' | 'n' | 'ne' | 'e' | 'se' | 's' | 'sw' | 'w';
export const clamp = (value: number, low: number, high: number) =>
  Math.min(high, Math.max(low, value));
export function drawRect(a: Point, b: Point): Rect {
  return {
    x: Math.min(a.x, b.x),
    y: Math.min(a.y, b.y),
    w: Math.abs(a.x - b.x),
    h: Math.abs(a.y - b.y),
  };
}
export function moveBox(box: Box, dx: number, dy: number): Box {
  return {
    ...box,
    x: clamp(box.x + dx, 0, 1 - box.w),
    y: clamp(box.y + dy, 0, 1 - box.h),
  };
}
export function resizeBox(
  box: Box,
  handle: ResizeHandle,
  p: Point,
  minW: number,
  minH: number,
): Box {
  let x = box.x,
    y = box.y,
    right = box.x + box.w,
    bottom = box.y + box.h;
  if (handle.includes('w')) x = clamp(p.x, 0, right - minW);
  if (handle.includes('e')) right = clamp(p.x, x + minW, 1);
  if (handle.includes('n')) y = clamp(p.y, 0, bottom - minH);
  if (handle.includes('s')) bottom = clamp(p.y, y + minH, 1);
  return { ...box, x, y, w: right - x, h: bottom - y };
}
export function classColor(name: string) {
  const colors = [
    '#e2c993',
    '#7dd3fc',
    '#86efac',
    '#fca5a5',
    '#c4b5fd',
    '#fdba74',
  ];
  return colors[
    Array.from(name).reduce(
      (hash, c) => (hash * 31 + c.charCodeAt(0)) >>> 0,
      0,
    ) % colors.length
  ];
}
