'use client';

import { useId, useState } from 'react';
import type { Asset, Rect } from '@/lib/inspection';
import type { LineParameter } from '@/lib/custom-flow';
import { DetectionRoiOverlay } from '@/components/detection-roi-editor';

export default function LineParameterEditor({
  value,
  onChange,
  image,
  roi,
  directional = true,
  disabled = false,
}: {
  value: LineParameter;
  onChange: (value: LineParameter) => void;
  image?: Asset;
  roi?: Rect;
  directional?: boolean;
  disabled?: boolean;
}) {
  const markerId = useId();
  const [start, setStart] = useState<{ x: number; y: number } | null>(null);
  const [draft, setDraft] = useState<LineParameter | null>(null);
  const [dragMode, setDragMode] = useState('draw');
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
  function moved(end: { x: number; y: number }): LineParameter {
    if (!start) return value;
    if (dragMode === 'start') return { ...value, x1: end.x, y1: end.y };
    if (dragMode === 'end') return { ...value, x2: end.x, y2: end.y };
    if (dragMode === 'move') {
      const x = Math.max(
        -Math.min(value.x1, value.x2),
        Math.min(1 - Math.max(value.x1, value.x2), end.x - start.x),
      );
      const y = Math.max(
        -Math.min(value.y1, value.y2),
        Math.min(1 - Math.max(value.y1, value.y2), end.y - start.y),
      );
      return {
        x1: value.x1 + x,
        y1: value.y1 + y,
        x2: value.x2 + x,
        y2: value.y2 + y,
      };
    }
    return { x1: start.x, y1: start.y, x2: end.x, y2: end.y };
  }
  return (
    <div className="cf-line-editor">
      <div
        className="cf-line-stage"
        style={{
          aspectRatio: `${width} / ${height}`,
          width: `min(100%, ${(width / height) * 64}dvh)`,
        }}
      >
        {/* eslint-disable-next-line next/no-img-element -- Original image dimensions must match the editable line coordinates. */}
        {image && <img src={image.url} alt={image.name} draggable={false} />}
        <svg
          viewBox={`0 0 ${width} ${height}`}
          aria-label="計數線繪製區：拖曳設定兩個端點"
          onPointerDown={(event) => {
            if (disabled) return;
            event.preventDefault();
            event.currentTarget.setPointerCapture(event.pointerId);
            setStart(point(event));
            setDragMode(
              event.target instanceof Element
                ? (event.target.getAttribute('data-handle') ?? 'draw')
                : 'draw',
            );
            setDraft(null);
          }}
          onPointerMove={(event) => {
            if (!start || disabled) return;
            setDraft(moved(point(event)));
          }}
          onPointerUp={(event) => {
            if (start && !disabled) {
              const next = moved(point(event));
              if (
                Math.hypot(
                  (next.x2 - next.x1) * width,
                  (next.y2 - next.y1) * height,
                ) >= 2
              )
                onChange(next);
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
          {roi && (
            <DetectionRoiOverlay roi={roi} width={width} height={height} />
          )}
          <line
            x1={line.x1 * width}
            y1={line.y1 * height}
            x2={line.x2 * width}
            y2={line.y2 * height}
            stroke="#ffcc66"
            strokeWidth={3}
            vectorEffect="non-scaling-stroke"
            pointerEvents="none"
          />
          <line
            x1={line.x1 * width}
            y1={line.y1 * height}
            x2={line.x2 * width}
            y2={line.y2 * height}
            stroke="transparent"
            strokeWidth={16}
            vectorEffect="non-scaling-stroke"
            data-handle="move"
            style={{ cursor: 'move' }}
          />
          <circle
            cx={line.x1 * width}
            cy={line.y1 * height}
            r={Math.min(width, height) * 0.02}
            fill="#71ddd4"
            data-handle="start"
            style={{ cursor: 'grab' }}
          />
          <circle
            cx={line.x2 * width}
            cy={line.y2 * height}
            r={Math.min(width, height) * 0.02}
            fill="#ffcc66"
            data-handle="end"
            style={{ cursor: 'grab' }}
          />
          {directional && (
            <g pointerEvents="none">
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
                  my +
                  (dx / length) * arrowLength +
                  Math.min(width, height) * 0.055
                }
                fill="#ffcc66"
                fontSize={Math.min(width, height) * 0.05}
                textAnchor="middle"
              >
                + 正向
              </text>
            </g>
          )}
        </svg>
      </div>
      <p className="cf-hint">
        拖曳空白處畫線；拖動整條線可移動位置，拖動端點可調整長度與角度。
        {directional && '箭頭表示正向，計數方向依節點設定。'}
      </p>
      {!image && (
        <p className="cf-hint">
          請在下方選擇與相機相同視角的參考影像，方便對準位置。
        </p>
      )}
      {roi && (
        <p className="cf-hint">青色框是上游檢測 ROI，計數線請放在框內。</p>
      )}
      <details>
        <summary>精確位置（百分比）</summary>
        <div className="cf-line-coordinates">
          {(
            [
              ['x1', '起點左右位置'],
              ['y1', '起點上下位置'],
              ['x2', '終點左右位置'],
              ['y2', '終點上下位置'],
            ] as const
          ).map(([key, label]) => (
            <label key={key}>
              {label} %
              <input
                aria-label={`${label} %`}
                type="number"
                min={0}
                max={100}
                step={0.1}
                value={Math.round(value[key] * 1000) / 10}
                disabled={disabled}
                onChange={(event) =>
                  onChange({
                    ...value,
                    [key]: Math.max(
                      0,
                      Math.min(1, Number(event.target.value) / 100),
                    ),
                  })
                }
              />
            </label>
          ))}
        </div>
      </details>
    </div>
  );
}
