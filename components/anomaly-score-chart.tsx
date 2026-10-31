'use client';
/* eslint-disable jsx-a11y/prefer-tag-over-role -- SVG controls need explicit roles; keyboard handlers and equivalent native threshold inputs are provided. */
import { useRef, useState } from 'react';
import type { CalibrationImage } from '@/components/calibration-preview';

const WIDTH = 720;
const HEIGHT = 264;
const LEFT = 58;
const RIGHT = 696;
const TOP = 30;
const BOTTOM = 224;

export default function AnomalyScoreChart({
  images,
  selectedId,
  threshold,
  disabled,
  onSelect,
  onThreshold,
}: {
  images: CalibrationImage[];
  selectedId: string;
  threshold: number;
  disabled: boolean;
  onSelect: (id: string) => void;
  onThreshold: (value: number) => void;
}) {
  const points = images.flatMap(({ image, result }, index) => {
    const score = result?.image_score ?? result?.max_score;
    return result &&
      !result.error &&
      score !== undefined &&
      Number.isFinite(score) &&
      score >= 0
      ? [{ id: image.id, name: image.name, score, index: index + 1 }]
      : [];
  });
  const observedMax = Math.max(1, ...points.map(({ score }) => score)) * 1.1;
  const [extent, setExtent] = useState(() =>
    Math.max(observedMax, threshold * 1.1),
  );
  const svgRef = useRef<SVGSVGElement>(null);
  const [dragging, setDragging] = useState(false);
  // Expand for numeric thresholds above the plot and shrink back once one
  // returns within the scores, without rescaling on every drag.
  if (threshold > extent) setExtent(threshold * 1.1);
  else if (!dragging && extent > observedMax && threshold * 1.1 <= observedMax)
    setExtent(observedMax);
  const maximum = Math.max(extent, observedMax, threshold);
  const [focusedId, setFocusedId] = useState('');
  const selected = points.find(({ id }) => id === (focusedId || selectedId));
  const x = (score: number) => LEFT + (score / maximum) * (RIGHT - LEFT);
  const y = (index: number) =>
    images.length <= 1
      ? (TOP + BOTTOM) / 2
      : BOTTOM - ((index - 1) / (images.length - 1)) * (BOTTOM - TOP);
  const labelX = Math.max(LEFT, Math.min(RIGHT - 124, x(threshold) - 62));
  const ng = points.filter(({ score }) => score > threshold).length;
  function updateThreshold(clientX: number) {
    const bounds = svgRef.current?.getBoundingClientRect();
    if (!bounds?.width || disabled) return;
    const viewX = ((clientX - bounds.left) / bounds.width) * WIDTH;
    const next = Math.max(
      0,
      Math.min(maximum, ((viewX - LEFT) / (RIGHT - LEFT)) * maximum),
    );
    onThreshold(Number(next.toPrecision(7)));
  }
  return (
    <section className="anomaly-score-chart" aria-label="每張圖片異常分數">
      <div className="anomaly-chart-heading">
        <strong>每張圖片異常分數</strong>
        <span>
          OK {points.length - ng} · NG {ng}
        </span>
      </div>
      {points.length ? (
        <>
          <div className="anomaly-chart-scroll">
            <svg
              ref={svgRef}
              viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
              aria-label="圖片異常分數散點圖"
            >
              <text x={LEFT} y={16} className="chart-axis-label">
                圖片序號
              </text>
              {[0, 1, 2, 3, 4].map((tick) => {
                const value = (maximum * tick) / 4;
                return (
                  <g key={tick} className="chart-grid">
                    <line x1={x(value)} x2={x(value)} y1={TOP} y2={BOTTOM} />
                    <text x={x(value)} y={BOTTOM + 18} textAnchor="middle">
                      {Number(value.toPrecision(4))}
                    </text>
                  </g>
                );
              })}
              <text
                x={(LEFT + RIGHT) / 2}
                y={HEIGHT - 6}
                textAnchor="middle"
                className="chart-axis-label"
              >
                異常分數
              </text>
              {[...new Set([1, Math.ceil(images.length / 2), images.length])]
                .filter((index) => index > 0)
                .map((index) => (
                  <text
                    key={index}
                    x={LEFT - 8}
                    y={y(index) + 4}
                    textAnchor="end"
                    className="chart-axis-label"
                  >
                    {index}
                  </text>
                ))}
              <line
                className="chart-threshold-line"
                x1={x(threshold)}
                x2={x(threshold)}
                y1={TOP}
                y2={BOTTOM}
              />
              <g
                role="slider"
                tabIndex={disabled ? -1 : 0}
                aria-label="分布圖整圖門檻"
                aria-orientation="horizontal"
                aria-valuemin={0}
                aria-valuemax={maximum}
                aria-valuenow={threshold}
                aria-disabled={disabled}
                className={`chart-threshold-handle ${dragging ? 'is-dragging' : ''}`}
                onPointerDown={(event) => {
                  if (disabled) return;
                  event.preventDefault();
                  event.currentTarget.setPointerCapture(event.pointerId);
                  setDragging(true);
                  updateThreshold(event.clientX);
                }}
                onPointerMove={(event) => {
                  if (event.currentTarget.hasPointerCapture(event.pointerId))
                    updateThreshold(event.clientX);
                }}
                onPointerUp={(event) => {
                  if (event.currentTarget.hasPointerCapture(event.pointerId))
                    event.currentTarget.releasePointerCapture(event.pointerId);
                  setDragging(false);
                }}
                onPointerCancel={() => setDragging(false)}
                onKeyDown={(event) => {
                  if (disabled) return;
                  const step = maximum / (event.shiftKey ? 10 : 100);
                  const next =
                    event.key === 'ArrowUp' || event.key === 'ArrowRight'
                      ? threshold + step
                      : event.key === 'ArrowDown' || event.key === 'ArrowLeft'
                        ? threshold - step
                        : event.key === 'Home'
                          ? 0
                          : event.key === 'End'
                            ? maximum
                            : null;
                  if (next !== null) {
                    event.preventDefault();
                    onThreshold(
                      Number(
                        Math.max(0, Math.min(maximum, next)).toPrecision(7),
                      ),
                    );
                  }
                }}
              >
                <rect
                  x={x(threshold) - 11}
                  y={TOP}
                  width={22}
                  height={BOTTOM - TOP}
                  className="chart-threshold-target"
                />
                <rect
                  x={labelX}
                  y={TOP + 6}
                  width={124}
                  height={22}
                  rx={4}
                  className="chart-threshold-label"
                />
                <text x={labelX + 62} y={TOP + 21} textAnchor="middle">
                  門檻 {Number(threshold.toPrecision(5))}
                </text>
              </g>
              {points.map((point) => (
                <g
                  key={point.id}
                  role="button"
                  tabIndex={0}
                  aria-label={`圖片 ${point.name}，異常分數 ${point.score}，${point.score > threshold ? 'NG' : 'OK'}`}
                  aria-pressed={point.id === selectedId}
                  className={`chart-image-point ${point.score > threshold ? 'is-ng' : 'is-ok'} ${point.id === selectedId ? 'is-selected' : ''}`}
                  onMouseEnter={() => setFocusedId(point.id)}
                  onMouseLeave={() => setFocusedId('')}
                  onFocus={() => setFocusedId(point.id)}
                  onBlur={() => setFocusedId('')}
                  onClick={() => onSelect(point.id)}
                  onKeyDown={(event) => {
                    if (event.key === 'Enter' || event.key === ' ') {
                      event.preventDefault();
                      onSelect(point.id);
                    }
                  }}
                >
                  <title>{`${point.name} · ${point.score.toFixed(4)}`}</title>
                  <circle
                    cx={x(point.score)}
                    cy={y(point.index)}
                    r={13}
                    className="chart-point-target"
                  />
                  <circle
                    cx={x(point.score)}
                    cy={y(point.index)}
                    r={point.id === selectedId ? 7 : 5}
                    className="chart-point-dot"
                  />
                </g>
              ))}
            </svg>
          </div>
          {selected && (
            <div className="anomaly-chart-caption">
              <span>{`${selected.name} · ${selected.score.toFixed(4)}`}</span>
            </div>
          )}
        </>
      ) : (
        <p className="muted">尚無校準分數</p>
      )}
      {images.length > points.length && (
        <p className="muted chart-missing">
          {images.length - points.length} 張尚無有效分數，未列入分布。
        </p>
      )}
    </section>
  );
}
