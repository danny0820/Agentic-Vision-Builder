'use client';

import { useState } from 'react';
import type { Asset, Rect } from '@/lib/inspection';

export function DetectionRoiOverlay({
  roi,
  width,
  height,
}: {
  roi: Rect;
  width: number;
  height: number;
}) {
  const x = roi.x * width;
  const y = roi.y * height;
  const w = roi.w * width;
  const h = roi.h * height;
  return (
    <g pointerEvents="none">
      <path
        d={`M0 0H${width}V${height}H0Z M${x} ${y}h${w}v${h}h${-w}Z`}
        fill="rgba(0, 0, 0, 0.55)"
        fillRule="evenodd"
      />
      <rect
        x={x}
        y={y}
        width={w}
        height={h}
        fill="none"
        stroke="#71ddd4"
        strokeWidth={2}
        vectorEffect="non-scaling-stroke"
      />
      <text
        x={x + 5}
        y={y + Math.min(width, height) * 0.06}
        fill="#71ddd4"
        fontSize={Math.min(width, height) * 0.045}
      >
        檢測 ROI
      </text>
    </g>
  );
}

export default function DetectionRoiEditor({
  value,
  onChange,
  image,
  disabled = false,
}: {
  value: Rect;
  onChange: (value: Rect) => void;
  image?: Asset;
  disabled?: boolean;
}) {
  const [start, setStart] = useState<{ x: number; y: number } | null>(null);
  const [draft, setDraft] = useState<Rect | null>(null);
  const width = image?.width ?? 640;
  const height = image?.height ?? 360;
  const roi = draft ?? value;
  function point(event: React.PointerEvent<SVGSVGElement>) {
    const bounds = event.currentTarget.getBoundingClientRect();
    return {
      x: Math.max(0, Math.min(1, (event.clientX - bounds.left) / bounds.width)),
      y: Math.max(0, Math.min(1, (event.clientY - bounds.top) / bounds.height)),
    };
  }
  function rectangle(end: { x: number; y: number }): Rect | null {
    return start
      ? {
          x: Math.min(start.x, end.x),
          y: Math.min(start.y, end.y),
          w: Math.abs(end.x - start.x),
          h: Math.abs(end.y - start.y),
        }
      : null;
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
        {/* eslint-disable-next-line next/no-img-element -- ROI coordinates must match the original reference image. */}
        {image && <img src={image.url} alt={image.name} draggable={false} />}
        <svg
          viewBox={`0 0 ${width} ${height}`}
          aria-label="檢測 ROI 繪製區：拖曳框選檢測範圍"
          onPointerDown={(event) => {
            if (disabled) return;
            event.preventDefault();
            event.currentTarget.setPointerCapture(event.pointerId);
            setStart(point(event));
            setDraft(null);
          }}
          onPointerMove={(event) => {
            if (start && !disabled) setDraft(rectangle(point(event)));
          }}
          onPointerUp={(event) => {
            const next = rectangle(point(event));
            if (
              !disabled &&
              next &&
              next.w * width >= 2 &&
              next.h * height >= 2
            )
              onChange(next);
            setStart(null);
            setDraft(null);
          }}
          onPointerCancel={() => {
            setStart(null);
            setDraft(null);
          }}
        >
          <DetectionRoiOverlay roi={roi} width={width} height={height} />
        </svg>
      </div>
      <p className="cf-hint">
        拖曳框選要顯示偵測框的範圍。模型仍檢測整張影像；只有完整位於 ROI
        內的框會保留。重新拖曳即可調整。
      </p>
      {!image && (
        <p className="cf-hint">
          請在下方選擇與相機相同視角的參考影像，方便對準位置。
        </p>
      )}
      <button
        type="button"
        disabled={disabled}
        onClick={() => onChange({ x: 0, y: 0, w: 1, h: 1 })}
      >
        使用整個畫面
      </button>
      <details>
        <summary>精確範圍（百分比）</summary>
        <div className="cf-line-coordinates">
          {(
            [
              ['x', '左側位置'],
              ['y', '頂端位置'],
              ['w', '區域寬度'],
              ['h', '區域高度'],
            ] as const
          ).map(([key, label]) => (
            <label key={key}>
              {label} %
              <input
                aria-label={`${label} %`}
                type="number"
                min={key === 'w' || key === 'h' ? 0.1 : 0}
                max={100}
                step={0.1}
                value={Math.round(value[key] * 1000) / 10}
                disabled={disabled}
                onChange={(event) => {
                  if (!event.target.value) return;
                  const amount = Math.max(
                    0,
                    Math.min(1, Number(event.target.value) / 100),
                  );
                  const next = { ...value };
                  if (key === 'x') next.x = Math.min(amount, 1 - value.w);
                  if (key === 'y') next.y = Math.min(amount, 1 - value.h);
                  if (key === 'w')
                    next.w = Math.min(Math.max(0.001, amount), 1 - value.x);
                  if (key === 'h')
                    next.h = Math.min(Math.max(0.001, amount), 1 - value.y);
                  onChange(next);
                }}
              />
            </label>
          ))}
        </div>
      </details>
    </div>
  );
}
