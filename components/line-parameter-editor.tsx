'use client';

import { useId, useState } from 'react';
import type { Asset } from '@/lib/inspection';
import type { LineParameter } from '@/lib/custom-flow';

export default function LineParameterEditor({
  value,
  onChange,
  image,
  disabled = false,
}: {
  value: LineParameter;
  onChange: (value: LineParameter) => void;
  image?: Asset;
  disabled?: boolean;
}) {
  const markerId = useId();
  const [start, setStart] = useState<{ x: number; y: number } | null>(null);
  const [draft, setDraft] = useState<LineParameter | null>(null);
  const line = draft ?? value;
  const width = image?.width ?? 640;
  const height = image?.height ?? 360;
  const dx = (line.x2 - line.x1) * width;
  const dy = (line.y2 - line.y1) * height;
  const length = Math.hypot(dx, dy) || 1;
  const mx = ((line.x1 + line.x2) * width) / 2;
  const my = ((line.y1 + line.y2) * height) / 2;
  const arrowLength = Math.min(width, height) * 0.1;
  function point(event: React.PointerEvent<SVGSVGElement>) {
    const bounds = event.currentTarget.getBoundingClientRect();
    return {
      x: Math.max(0, Math.min(1, (event.clientX - bounds.left) / bounds.width)),
      y: Math.max(0, Math.min(1, (event.clientY - bounds.top) / bounds.height)),
    };
  }
  return (
    <div className="cf-line-editor">
      <div
        className="cf-line-stage"
        style={{ aspectRatio: `${width} / ${height}` }}
      >
        {/* eslint-disable-next-line next/no-img-element -- Original image dimensions must match the editable line coordinates. */}
        {image && <img src={image.url} alt={image.name} draggable={false} />}
        <svg
          viewBox={`0 0 ${width} ${height}`}
          aria-label="計數線繪製區：拖曳設定兩個端點"
          onPointerDown={(event) => {
            if (disabled) return;
            event.currentTarget.setPointerCapture(event.pointerId);
            setStart(point(event));
          }}
          onPointerMove={(event) => {
            if (!start) return;
            const end = point(event);
            setDraft({ x1: start.x, y1: start.y, x2: end.x, y2: end.y });
          }}
          onPointerUp={(event) => {
            if (start) {
              const end = point(event);
              if (
                Math.hypot(
                  (end.x - start.x) * width,
                  (end.y - start.y) * height,
                ) >= 2
              )
                onChange({ x1: start.x, y1: start.y, x2: end.x, y2: end.y });
            }
            setStart(null);
            setDraft(null);
          }}
          onPointerCancel={() => {
            setStart(null);
            setDraft(null);
          }}
        >
          <defs>
            <marker
              id={markerId}
              viewBox="0 0 10 10"
              refX="8"
              refY="5"
              markerWidth="5"
              markerHeight="5"
              orient="auto"
            >
              <path d="M 0 0 L 10 5 L 0 10 z" fill="#ffcc66" />
            </marker>
          </defs>
          <line
            x1={line.x1 * width}
            y1={line.y1 * height}
            x2={line.x2 * width}
            y2={line.y2 * height}
            stroke="#ffcc66"
            strokeWidth={3}
            vectorEffect="non-scaling-stroke"
          />
          <circle
            cx={line.x1 * width}
            cy={line.y1 * height}
            r={Math.min(width, height) * 0.012}
            fill="#71ddd4"
          />
          <circle
            cx={line.x2 * width}
            cy={line.y2 * height}
            r={Math.min(width, height) * 0.012}
            fill="#ffcc66"
          />
          <line
            x1={mx + ((dy / length) * arrowLength) / 2}
            y1={my - ((dx / length) * arrowLength) / 2}
            x2={mx - (dy / length) * arrowLength}
            y2={my + (dx / length) * arrowLength}
            stroke="#ffcc66"
            strokeWidth={2}
            vectorEffect="non-scaling-stroke"
            markerEnd={`url(#${markerId})`}
          />
          <text
            x={mx - (dy / length) * arrowLength}
            y={
              my + (dx / length) * arrowLength + Math.min(width, height) * 0.055
            }
            fill="#ffcc66"
            fontSize={Math.min(width, height) * 0.05}
            textAnchor="middle"
          >
            + 正向
          </text>
        </svg>
      </div>
      <p className="cf-hint">
        拖曳設定有限線段。箭頭指向由負側到正側；實際計數方向由節點參數／程式決定。
      </p>
      <div className="cf-line-coordinates">
        {(['x1', 'y1', 'x2', 'y2'] as const).map((key) => (
          <label key={key}>
            {key}
            <input
              type="number"
              min={0}
              max={1}
              step={0.01}
              value={value[key]}
              disabled={disabled}
              onChange={(event) =>
                onChange({
                  ...value,
                  [key]: Math.max(0, Math.min(1, Number(event.target.value))),
                })
              }
            />
          </label>
        ))}
      </div>
    </div>
  );
}
