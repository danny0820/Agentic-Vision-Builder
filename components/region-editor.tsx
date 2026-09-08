'use client';
import { useRef, useState } from 'react';
import type { Asset, Rect, Box } from '@/lib/inspection';
export default function RegionEditor({
  asset,
  rect,
  boxes = [],
  onDraw,
  mode,
}: {
  asset: Asset;
  rect?: Rect | null;
  boxes?: Box[];
  onDraw: (r: Rect) => void;
  mode: string;
}) {
  const svg = useRef<SVGSVGElement>(null);
  const [start, setStart] = useState<{ x: number; y: number } | null>(null);
  const [draft, setDraft] = useState<Rect | null>(null);
  const [zoom, setZoom] = useState(1);
  function point(e: React.PointerEvent) {
    const r = svg.current!.getBoundingClientRect();
    return {
      x: Math.max(0, Math.min(1, (e.clientX - r.left) / r.width)),
      y: Math.max(0, Math.min(1, (e.clientY - r.top) / r.height)),
    };
  }
  const outlines = [
    ...boxes.map((b) => ({ ...b, title: b.label })),
    ...(rect
      ? [{ ...rect, title: mode === 'template' ? '定位模板' : '檢查 ROI' }]
      : []),
    ...(draft ? [{ ...draft, title: '繪製中' }] : []),
  ];
  return (
    <div>
      <div className="image-tools">
        <span>
          拖曳框選 · {asset.width} × {asset.height}
        </span>
        <button
          onClick={() => setZoom((z) => Math.max(1, z - 0.5))}
          aria-label="縮小影像"
        >
          −
        </button>
        <span>{zoom * 100}%</span>
        <button
          onClick={() => setZoom((z) => Math.min(3, z + 0.5))}
          aria-label="放大影像"
        >
          ＋
        </button>
      </div>
      <div className="image-scroll">
        <div
          className="image-stage"
          style={{
            width: `${zoom * 100}%`,
            aspectRatio: `${asset.width}/${asset.height}`,
          }}
        >
          <img src={asset.url} alt={asset.name} draggable={false} />
          <svg
            ref={svg}
            viewBox={`0 0 ${asset.width} ${asset.height}`}
            aria-label="影像框選畫布"
            onPointerDown={(e) => {
              e.currentTarget.setPointerCapture(e.pointerId);
              setStart(point(e));
              setDraft(null);
            }}
            onPointerMove={(e) => {
              if (!start) return;
              const p = point(e);
              setDraft({
                x: Math.min(start.x, p.x),
                y: Math.min(start.y, p.y),
                w: Math.abs(p.x - start.x),
                h: Math.abs(p.y - start.y),
              });
            }}
            onPointerUp={() => {
              if (
                draft &&
                draft.w * asset.width >= 2 &&
                draft.h * asset.height >= 2
              )
                onDraw(draft);
              setStart(null);
              setDraft(null);
            }}
            onPointerCancel={() => {
              setStart(null);
              setDraft(null);
            }}
          >
            {outlines.map((r, i) => (
              <g key={i}>
                <rect
                  x={r.x * asset.width}
                  y={r.y * asset.height}
                  width={r.w * asset.width}
                  height={r.h * asset.height}
                  fill="#19d3b518"
                  stroke={i === outlines.length - 1 ? '#5cffe0' : '#ffc35e'}
                  strokeWidth={2}
                  vectorEffect="non-scaling-stroke"
                />
                <text
                  x={r.x * asset.width + 4}
                  y={Math.max(16, r.y * asset.height - 5)}
                  fill="#fff"
                  stroke="#122639"
                  strokeWidth={0.8}
                  paintOrder="stroke"
                  fontSize={Math.max(14, asset.width / 40)}
                >
                  {r.title}
                </text>
              </g>
            ))}
          </svg>
        </div>
      </div>
    </div>
  );
}
