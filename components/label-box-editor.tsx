'use client';

import { useRef, useState } from 'react';
import { Minus, Plus, Scan } from 'lucide-react';
import { useImageFit } from '@/hooks/use-image-fit';
import Button from '@/components/label-button';
import type { LabelBox, LabelImage } from '@/lib/labeling';

type Point = { x: number; y: number };

export default function LabelBoxEditor({
  image,
  boxes,
  classes,
  activeClass,
  selected,
  disabled,
  detection,
  onDraw,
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
  onSelect: (index: number) => void;
}) {
  const svg = useRef<SVGSVGElement>(null);
  const start = useRef<Point | null>(null);
  const [draft, setDraft] = useState<LabelBox | null>(null);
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
  function rectangle(end: Point): LabelBox | null {
    if (!start.current) return null;
    return {
      class_id: activeClass,
      x: Math.min(start.current.x, end.x),
      y: Math.min(start.current.y, end.y),
      w: Math.abs(end.x - start.current.x),
      h: Math.abs(end.y - start.current.y),
    };
  }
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
                if (!canDraw || event.button !== 0) return;
                event.currentTarget.setPointerCapture(event.pointerId);
                start.current = point(event);
                setDraft(null);
              }}
              onPointerMove={(event) => {
                if (start.current) setDraft(rectangle(point(event)));
              }}
              onPointerUp={(event) => {
                const box = rectangle(point(event));
                if (
                  box &&
                  box.w * image.width >= 2 &&
                  box.h * image.height >= 2
                )
                  onDraw(box);
                start.current = null;
                setDraft(null);
                if (event.currentTarget.hasPointerCapture(event.pointerId))
                  event.currentTarget.releasePointerCapture(event.pointerId);
              }}
              onPointerCancel={() => {
                start.current = null;
                setDraft(null);
              }}
            >
              {[...boxes, ...(draft ? [draft] : [])].map((box, index) => (
                <g
                  key={index}
                  className={
                    index === selected || index === boxes.length
                      ? 'label-outline selected'
                      : 'label-outline'
                  }
                >
                  <rect
                    x={box.x * image.width}
                    y={box.y * image.height}
                    width={box.w * image.width}
                    height={box.h * image.height}
                    vectorEffect="non-scaling-stroke"
                  />
                  <text
                    x={box.x * image.width + 4 / displayScale}
                    y={Math.max(
                      16 / displayScale,
                      box.y * image.height - 5 / displayScale,
                    )}
                    fontSize={13 / displayScale}
                    onPointerDown={(event) => {
                      if (index >= boxes.length || disabled) return;
                      event.stopPropagation();
                      onSelect(index);
                    }}
                  >
                    {index + 1} · {classes[box.class_id] ?? '類別'}
                  </text>
                </g>
              ))}
            </svg>
          )}
        </div>
      </div>
      {detection && (
        <p className="label-canvas-hint">
          {classes.length
            ? '拖曳框選物件，也可使用右側「新增框」調整座標。'
            : '先在右側新增物件類別。'}
        </p>
      )}
    </div>
  );
}
