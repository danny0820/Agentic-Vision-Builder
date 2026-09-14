'use client';

import { useEffect, useRef, useState } from 'react';
import { Minus, Plus, Scan } from 'lucide-react';
import { useImageFit } from '@/hooks/use-image-fit';
import Button from '@/components/label-button';
import type { LabelBox, LabelImage } from '@/lib/labeling';

type Point = { x: number; y: number };
const handles = [
  ['nw', 0, 0],
  ['n', 0.5, 0],
  ['ne', 1, 0],
  ['e', 1, 0.5],
  ['se', 1, 1],
  ['s', 0.5, 1],
  ['sw', 0, 1],
  ['w', 0, 0.5],
] as const;
type Handle = (typeof handles)[number][0];
type Gesture = {
  pointerId: number;
  start: Point;
} & (
  | { kind: 'draw'; classId: number }
  | { kind: 'move' | Handle; index: number; box: LabelBox }
);

function clamp(value: number, min: number, max: number) {
  return Math.max(min, Math.min(max, value));
}

export default function LabelBoxEditor({
  image,
  boxes,
  classes,
  activeClass,
  selected,
  disabled,
  detection,
  onDraw,
  onEdit,
  onSelect,
}: {
  image: LabelImage;
  boxes: LabelBox[];
  classes: string[];
  activeClass: number;
  selected: number | null;
  disabled: boolean;
  detection: boolean;
  onDraw: (box: LabelBox) => void;
  onEdit: (index: number, box: LabelBox) => void;
  onSelect: (index: number) => void;
}) {
  const svg = useRef<SVGSVGElement>(null);
  const gesture = useRef<Gesture | null>(null);
  const [preview, setPreview] = useState<{
    index: number | null;
    box: LabelBox;
  } | null>(null);
  const [zoom, setZoom] = useState<number | null>(null);
  const { setViewport, style, scale } = useImageFit(
    image.width,
    image.height,
    zoom,
  );
  const canDraw = detection && !disabled && classes.length > 0;
  const displayScale = Math.max(0.01, scale);
  function point(event: React.PointerEvent): Point {
    const bounds = svg.current!.getBoundingClientRect();
    return {
      x: Math.max(0, Math.min(1, (event.clientX - bounds.left) / bounds.width)),
      y: Math.max(0, Math.min(1, (event.clientY - bounds.top) / bounds.height)),
    };
  }
  function rectangle(current: Gesture, end: Point): LabelBox {
    if (current.kind === 'draw') {
      return {
        class_id: current.classId,
        x: Math.min(current.start.x, end.x),
        y: Math.min(current.start.y, end.y),
        w: Math.abs(end.x - current.start.x),
        h: Math.abs(end.y - current.start.y),
      };
    }
    const { box, kind } = current;
    const dx = end.x - current.start.x;
    const dy = end.y - current.start.y;
    if (dx === 0 && dy === 0) return box;
    if (kind === 'move') {
      return {
        ...box,
        x: clamp(box.x + dx, 0, 1 - box.w),
        y: clamp(box.y + dy, 0, 1 - box.h),
      };
    }
    let left = box.x;
    let top = box.y;
    let right = box.x + box.w;
    let bottom = box.y + box.h;
    // Preserve smaller imported boxes; prevent handles crossing the opposite edge.
    const minWidth = Math.min(box.w, 2 / image.width);
    const minHeight = Math.min(box.h, 2 / image.height);
    if (kind.includes('w')) left = clamp(left + dx, 0, right - minWidth);
    if (kind.includes('e')) right = clamp(right + dx, left + minWidth, 1);
    if (kind.includes('n')) top = clamp(top + dy, 0, bottom - minHeight);
    if (kind.includes('s')) bottom = clamp(bottom + dy, top + minHeight, 1);
    return { ...box, x: left, y: top, w: right - left, h: bottom - top };
  }
  function capture(event: React.PointerEvent, next: Gesture) {
    event.preventDefault();
    svg.current!.setPointerCapture(event.pointerId);
    gesture.current = next;
    setPreview(null);
  }
  function beginEdit(
    event: React.PointerEvent,
    index: number,
    kind: 'move' | Handle,
  ) {
    event.stopPropagation();
    if (!canDraw || event.button !== 0 || gesture.current) return;
    onSelect(index);
    capture(event, {
      pointerId: event.pointerId,
      start: point(event),
      kind,
      index,
      box: boxes[index],
    });
  }
  function cancelGesture() {
    const current = gesture.current;
    gesture.current = null;
    setPreview(null);
    if (current && svg.current?.hasPointerCapture(current.pointerId))
      svg.current.releasePointerCapture(current.pointerId);
  }
  useEffect(() => {
    function onKeyDown(event: KeyboardEvent) {
      if (event.key === 'Escape' && gesture.current) cancelGesture();
    }
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  });
  const visiblePreview = canDraw ? preview : null;
  const displayedBoxes = boxes.map((box, index) =>
    visiblePreview?.index === index ? visiblePreview.box : box,
  );
  const selectedBox = selected === null ? null : displayedBoxes[selected];
  const draft = visiblePreview?.index === null ? visiblePreview.box : null;
  return (
    <div className="label-editor">
      <div className="label-image-tools">
        <span>
          {image.width} × {image.height}
        </span>
        <Button
          variant="ghost"
          aria-label="縮小標註影像"
          onClick={() => setZoom(Math.max(0.05, scale / 1.25))}
        >
          <Minus />
        </Button>
        <span className="label-zoom">{Math.round(scale * 100)}%</span>
        <Button
          variant="ghost"
          aria-label="放大標註影像"
          onClick={() => setZoom(Math.min(8, scale * 1.25))}
        >
          <Plus />
        </Button>
        <Button variant="ghost" onClick={() => setZoom(null)}>
          <Scan />
          適合視窗
        </Button>
      </div>
      <div className="label-image-scroll" ref={setViewport}>
        <div className="label-image-stage" style={style}>
          {/* eslint-disable-next-line next/no-img-element -- Labels use original decoded image dimensions for exact coordinates. */}
          <img src={image.url} alt={image.name} draggable={false} />
          {detection && (
            <svg
              ref={svg}
              viewBox={`0 0 ${image.width} ${image.height}`}
              aria-label="物件標註畫布"
              className={canDraw ? 'can-draw' : ''}
              onPointerDown={(event) => {
                if (!canDraw || event.button !== 0 || gesture.current) return;
                capture(event, {
                  pointerId: event.pointerId,
                  start: point(event),
                  kind: 'draw',
                  classId: activeClass,
                });
              }}
              onPointerMove={(event) => {
                const current = gesture.current;
                if (!current || current.pointerId !== event.pointerId) return;
                if (!canDraw) return cancelGesture();
                setPreview({
                  index: current.kind === 'draw' ? null : current.index,
                  box: rectangle(current, point(event)),
                });
              }}
              onPointerUp={(event) => {
                const current = gesture.current;
                if (!current || current.pointerId !== event.pointerId) return;
                if (canDraw) {
                  const box = rectangle(current, point(event));
                  if (current.kind === 'draw') {
                    if (box.w * image.width >= 2 && box.h * image.height >= 2)
                      onDraw(box);
                  } else if (
                    box.x !== current.box.x ||
                    box.y !== current.box.y ||
                    box.w !== current.box.w ||
                    box.h !== current.box.h
                  ) {
                    onEdit(current.index, box);
                  }
                }
                cancelGesture();
              }}
              onPointerCancel={cancelGesture}
              onLostPointerCapture={cancelGesture}
            >
              {[...displayedBoxes, ...(draft ? [draft] : [])].map(
                (box, index) => (
                  <g
                    key={index}
                    className={
                      index === selected || index === boxes.length
                        ? 'label-outline selected'
                        : 'label-outline'
                    }
                  >
                    <rect
                      style={{
                        cursor:
                          canDraw && index < boxes.length ? 'move' : undefined,
                        pointerEvents:
                          index === boxes.length ? 'none' : undefined,
                      }}
                      x={box.x * image.width}
                      y={box.y * image.height}
                      width={box.w * image.width}
                      height={box.h * image.height}
                      vectorEffect="non-scaling-stroke"
                      onPointerDown={(event) => beginEdit(event, index, 'move')}
                    />
                    <text
                      x={box.x * image.width + 4 / displayScale}
                      y={Math.max(
                        16 / displayScale,
                        box.y * image.height - 5 / displayScale,
                      )}
                      fontSize={13 / displayScale}
                      pointerEvents={
                        index === boxes.length ? 'none' : undefined
                      }
                      style={{ cursor: canDraw ? 'move' : undefined }}
                      onPointerDown={(event) => beginEdit(event, index, 'move')}
                    >
                      {index + 1} · {classes[box.class_id] ?? '類別'}
                    </text>
                  </g>
                ),
              )}
              {canDraw && selectedBox && selected !== null && (
                <g className="label-box-handles">
                  {handles.map(([handle, x, y]) => (
                    <rect
                      key={handle}
                      aria-label={`調整標註框 ${selected + 1} ${handle}`}
                      x={
                        (selectedBox.x + selectedBox.w * x) * image.width -
                        5 / displayScale
                      }
                      y={
                        (selectedBox.y + selectedBox.h * y) * image.height -
                        5 / displayScale
                      }
                      width={10 / displayScale}
                      height={10 / displayScale}
                      vectorEffect="non-scaling-stroke"
                      style={{ cursor: `${handle}-resize` }}
                      onPointerDown={(event) =>
                        beginEdit(event, selected, handle)
                      }
                    />
                  ))}
                </g>
              )}
            </svg>
          )}
        </div>
      </div>
      {detection && (
        <p className="label-canvas-hint">
          {classes.length
            ? '空白處拖曳新增框；拖曳框內或框旁文字移動，選取後拖曳四角或四邊控制點調整大小。Esc 取消本次拖曳，完成後按「保存」。'
            : '先在右側新增物件類別。'}
        </p>
      )}
    </div>
  );
}
