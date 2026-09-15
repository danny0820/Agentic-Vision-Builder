'use client';
/* eslint-disable next/no-img-element -- Local calibration images retain their original URLs. */
import { useEffect, useId, useState } from 'react';
import { X, Maximize2, Minimize2 } from 'lucide-react';
import { resultLabel } from '@/lib/result-presentation';
import AnomalyScoreChart from '@/components/anomaly-score-chart';
import ConfidenceControl from '@/components/confidence-control';
import './calibration-preview.css';
import {
  Dialog,
  DialogContent,
  DialogTitle,
  DialogDescription,
} from '@/components/ui/dialog';
import { type Asset, type Method, type Result } from '@/lib/inspection';

export type CalibrationImage = { image: Asset; result?: Result };

function DetectionPreview({ sample, name }: { sample: Result; name: string }) {
  const [loadedSize, setLoadedSize] = useState<{
    source: string;
    width: number;
    height: number;
  } | null>(null);
  const shape = sample.traces?.find(
    (trace) => trace.kind === 'detector',
  )?.shape;
  // Detection bbox coordinates use the processed model input, not the original
  // upload or original_bbox. The loaded crop remains authoritative for old jobs.
  const width =
    loadedSize && loadedSize.source === sample.crop
      ? loadedSize.width
      : shape?.[1];
  const height =
    loadedSize && loadedSize.source === sample.crop
      ? loadedSize.height
      : shape?.[0];
  const validSize = width && height && width > 0 && height > 0;
  const fontSize = validSize ? Math.max(width, height) / 48 : 12;
  return (
    <div className="calibration-detection-preview">
      <img
        src={sample.crop}
        alt={`${name} 校準物件疊圖`}
        onLoad={(event) => {
          const image = event.currentTarget;
          setLoadedSize({
            source: sample.crop || '',
            width: image.naturalWidth,
            height: image.naturalHeight,
          });
        }}
      />
      {validSize && (
        <svg
          viewBox={`0 0 ${width} ${height}`}
          preserveAspectRatio="xMidYMid meet"
          aria-label={`保留 ${sample.detections?.length || 0} 個物件`}
        >
          {(sample.detections || []).map((detection, index) => {
            const [x, y, x2, y2] = detection.bbox;
            if (![x, y, x2, y2].every(Number.isFinite) || x2 <= x || y2 <= y)
              return null;
            const label = `${detection.name} ${(detection.confidence * 100).toFixed(1)}%`;
            return (
              <g key={index}>
                <title>{label}</title>
                <rect
                  x={x}
                  y={y}
                  width={x2 - x}
                  height={y2 - y}
                  vectorEffect="non-scaling-stroke"
                />
                <text
                  x={Math.max(0, x)}
                  y={Math.max(fontSize, y - fontSize * 0.3)}
                  fontSize={fontSize}
                >
                  {label}
                </text>
              </g>
            );
          })}
        </svg>
      )}
    </div>
  );
}

function ThresholdControl({
  label,
  value,
  maximum,
  disabled,
  onChange,
}: {
  label: string;
  value: number;
  maximum: number;
  disabled: boolean;
  onChange: (value: number) => void;
}) {
  const id = useId();
  // Keep the scale fixed while dragging; numeric entry may extend it.
  const [limit, setLimit] = useState(() => Math.max(maximum, value, 1));
  return (
    <div className="calibration-threshold">
      <label htmlFor={`${id}-number`}>{label}</label>
      <input
        id={`${id}-number`}
        type="number"
        min="0"
        step="any"
        value={value}
        disabled={disabled}
        onChange={(event) => {
          const next = event.target.valueAsNumber;
          if (Number.isFinite(next) && next >= 0) {
            setLimit((previous) => Math.max(previous, maximum, next));
            onChange(next);
          }
        }}
      />
      <input
        type="range"
        aria-label={`${label}滑桿`}
        min="0"
        max={Math.max(limit, maximum, value)}
        step="any"
        value={value}
        disabled={disabled}
        onChange={(event) => onChange(event.target.valueAsNumber)}
      />
    </div>
  );
}

type Props = {
  initialExpanded?: boolean;
  images: CalibrationImage[];
  selectedId: string;
  onSelect: (id: string) => void;
  method: Method;
  jobId: string;
  ready: boolean;
  disabled: boolean;
  threshold: number;
  pixelThreshold: number;
  minArea: number;
  confidence: number;
  onConfidence: (value: number) => void;
  onThreshold: (value: number) => void;
  onPixelThreshold: (value: number) => void;
  onMinArea: (value: number) => void;
  onClose: () => void;
};

export default function CalibrationPreview(props: Props) {
  const { images, method, threshold, pixelThreshold, minArea, jobId, ready } =
    props;
  const entry =
    images.find(({ image }) => image.id === props.selectedId) || images[0];
  const sample = entry?.result;
  const [expanded, setExpanded] = useState(props.initialExpanded ?? false);
  const [view, setView] = useState<'original' | 'heat' | 'overlay'>('overlay');
  const [previewRules, setPreviewRules] = useState({
    threshold,
    pixelThreshold,
    minArea,
  });
  useEffect(() => {
    const timer = setTimeout(
      () => setPreviewRules({ threshold, pixelThreshold, minArea }),
      180,
    );
    return () => clearTimeout(timer);
  }, [threshold, pixelThreshold, minArea]);
  const scores = images.flatMap(({ result }) =>
    !result || result.error
      ? []
      : [result.image_score, result.max_score].filter(
          (value): value is number =>
            value !== undefined && Number.isFinite(value),
        ),
  );
  const maximum = Math.max(1, ...scores) * 1.1;
  const hasResult = ready && sample && !sample.error;
  const heat = hasResult && method === 'patchcore' ? sample.heat : undefined;
  const overlay = hasResult
    ? method === 'patchcore'
      ? `/api/jobs/${jobId}/preview/${sample.image_id}?threshold=${previewRules.threshold}&pixel_threshold=${previewRules.pixelThreshold}&min_area=${previewRules.minArea}`
      : sample.crop
    : undefined;
  const activeView =
    view === 'heat' && heat
      ? 'heat'
      : view === 'overlay' && overlay
        ? 'overlay'
        : 'original';
  const source =
    activeView === 'heat'
      ? heat
      : activeView === 'overlay'
        ? overlay
        : entry?.image.url;
  const imageScore = sample?.image_score ?? sample?.max_score;
  const title =
    method === 'patchcore' ? '校準圖片與門檻' : '信心門檻與辨識預覽';
  const decision = sample?.error
    ? '錯誤'
    : method === 'patchcore' && hasResult && imageScore !== undefined
      ? imageScore > threshold
        ? 'NG'
        : 'OK'
      : hasResult
        ? resultLabel(method, sample)
        : '尚未校準';
  const content = (
    <section
      className={`node-output-preview calibration-node-preview nodrag nopan nowheel ${expanded ? 'is-expanded' : ''}`}
      aria-label={title}
    >
      <div className="node-output-header">
        <strong>{title}</strong>
        <div className="calibration-window-actions">
          <button
            type="button"
            aria-label={expanded ? '回到節點旁' : '放大校準視窗'}
            title={expanded ? '回到節點旁' : '放大校準視窗'}
            onClick={() => setExpanded(!expanded)}
          >
            {expanded ? <Minimize2 size={16} /> : <Maximize2 size={16} />}
          </button>
          <button
            type="button"
            aria-label="收合校準圖片"
            onClick={props.onClose}
          >
            <X size={16} />
          </button>
        </div>
      </div>
      <div className="calibration-review-grid has-thresholds">
        <div className="calibration-visual">
          <div
            className="calibration-view-options"
            aria-label="校準圖片顯示方式"
          >
            {(
              [
                ['original', '原圖'],
                ['heat', '熱圖'],
                [
                  'overlay',
                  method === 'classifier'
                    ? '模型輸入'
                    : method === 'detector'
                      ? '偵測框'
                      : '判定疊圖',
                ],
              ] as const
            )
              .filter(([value]) => value !== 'heat' || method === 'patchcore')
              .map(([value, label]) => (
                <button
                  key={value}
                  type="button"
                  aria-pressed={activeView === value}
                  disabled={
                    value === 'heat'
                      ? !heat
                      : value === 'overlay'
                        ? !overlay
                        : !entry
                  }
                  onClick={() => setView(value)}
                >
                  {label}
                </button>
              ))}
          </div>
          <div className="calibration-image-stage">
            {source &&
            method === 'detector' &&
            activeView === 'overlay' &&
            hasResult ? (
              <DetectionPreview
                key={sample.image_id}
                sample={sample}
                name={entry?.image.name || ''}
              />
            ) : source ? (
              <img
                src={source}
                alt={`${entry?.image.name} ${activeView === 'original' ? '原圖' : activeView === 'heat' ? '固定色階異常熱圖' : method === 'classifier' ? '模型輸入' : '校準判定疊圖'}`}
              />
            ) : (
              <p className="muted">請先上傳並選取校準圖片</p>
            )}
          </div>
          {entry && (
            <div className="calibration-image-caption">
              <span title={entry.image.name}>{entry.image.name}</span>
              <output aria-label="目前圖片判定">
                {decision}
                {method === 'patchcore' &&
                imageScore !== undefined &&
                !sample?.error
                  ? ` · ${imageScore.toFixed(4)}`
                  : ''}
              </output>
            </div>
          )}
          {hasResult && method !== 'patchcore' && (
            <div className="calibration-recognition" aria-label="校準辨識結果">
              {method === 'classifier' ? (
                <p>
                  {sample.confidence_passed === false
                    ? '低於信心門檻'
                    : sample.predicted_class
                      ? `分類 ${sample.predicted_class}`
                      : '尚無分類結果'}
                  {sample.confidence !== undefined &&
                    ` · ${(sample.confidence * 100).toFixed(1)}%`}
                </p>
              ) : (
                <>
                  <p>物件 {sample.detections?.length || 0} 個</p>
                  {!!sample.detections?.length && (
                    <p>
                      {sample.detections
                        .map(
                          (detection) =>
                            `${detection.name} ${(detection.confidence * 100).toFixed(1)}%`,
                        )
                        .join('、')}
                    </p>
                  )}
                </>
              )}
            </div>
          )}
          {sample?.error && <p className="notice error">{sample.error}</p>}
          <div className="calibration-thumbnails" aria-label="選擇校準預覽圖片">
            {images.map(({ image, result }) => (
              <button
                type="button"
                key={image.id}
                aria-label={`檢視 ${image.name}`}
                aria-pressed={image.id === entry?.image.id}
                onClick={() => props.onSelect(image.id)}
                title={image.name}
              >
                <img src={image.url} alt="" loading="lazy" />
                <span>{result?.error ? '錯誤' : image.name}</span>
              </button>
            ))}
          </div>
        </div>
        {method !== 'patchcore' && (
          <div className="calibration-controls">
            <ConfidenceControl
              value={props.confidence}
              disabled={props.disabled || !ready}
              onChange={props.onConfidence}
            />
            <p className="muted calibration-hint">
              {ready
                ? '調整信心門檻即可更新辨識結果，完成後請保存設定。'
                : '執行校準集後即可調整信心門檻並查看結果。'}
            </p>
          </div>
        )}
        {method === 'patchcore' && (
          <div className="calibration-controls">
            <AnomalyScoreChart
              images={images}
              selectedId={entry?.image.id || ''}
              threshold={threshold}
              disabled={props.disabled || !ready}
              onSelect={props.onSelect}
              onThreshold={props.onThreshold}
            />
            <div className="calibration-threshold-fields">
              <ThresholdControl
                label="整圖異常門檻"
                value={threshold}
                maximum={maximum}
                disabled={props.disabled || !ready}
                onChange={props.onThreshold}
              />
              <ThresholdControl
                label="區域異常門檻"
                value={pixelThreshold}
                maximum={maximum}
                disabled={props.disabled || !ready}
                onChange={props.onPixelThreshold}
              />
              <label className="calibration-min-area">
                顯示最小面積（px）
                <input
                  type="number"
                  min="1"
                  step="1"
                  value={minArea}
                  disabled={props.disabled || !ready}
                  onChange={(event) => {
                    const value = event.target.valueAsNumber;
                    if (Number.isInteger(value) && value >= 1)
                      props.onMinArea(value);
                  }}
                />
              </label>
            </div>
            <p className="muted calibration-hint">
              {ready
                ? '整圖門檻決定 OK／NG；區域門檻控制定位。分數可超過 1，調整後請保存規則。'
                : '執行校準集後即可拖拉門檻。'}
            </p>
          </div>
        )}
      </div>
    </section>
  );
  return expanded ? (
    <Dialog
      open
      onOpenChange={(open) => {
        if (!open) props.onClose();
      }}
    >
      <DialogContent className="calibration-dialog" showCloseButton={false}>
        <DialogTitle className="sr-only">
          {method === 'patchcore' ? '校準圖片與分數分布' : title}
        </DialogTitle>
        <DialogDescription className="sr-only">
          {method === 'patchcore'
            ? '點選圖片圓點查看影像，拖動門檻線調整判定。'
            : '選擇校準圖片，檢查辨識結果與目前品質規則的判定。'}
        </DialogDescription>
        {content}
      </DialogContent>
    </Dialog>
  ) : (
    content
  );
}
