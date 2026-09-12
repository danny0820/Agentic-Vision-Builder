'use client';
/* eslint-disable next/no-img-element -- Local calibration images retain their original URLs. */
import { useEffect, useId, useState } from 'react';
import { X, Maximize2, Minimize2 } from 'lucide-react';
import AnomalyScoreChart from '@/components/anomaly-score-chart';
import {
  Dialog,
  DialogContent,
  DialogTitle,
  DialogDescription,
} from '@/components/ui/dialog';
import {
  decisionLabel,
  type Asset,
  type Method,
  type Result,
} from '@/lib/inspection';

export type CalibrationImage = { image: Asset; result?: Result };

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
  const heat = hasResult ? sample.heat : undefined;
  const overlay = hasResult
    ? method === 'patchcore'
      ? `/api/jobs/${jobId}/preview/${sample.image_id}?threshold=${previewRules.threshold}&pixel_threshold=${previewRules.pixelThreshold}&min_area=${previewRules.minArea}`
      : sample.overlay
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
  const decision = sample?.error
    ? '錯誤'
    : method === 'patchcore' && hasResult && imageScore !== undefined
      ? imageScore > threshold
        ? 'NG'
        : 'OK'
      : hasResult
        ? decisionLabel(sample.decision)
        : '尚未校準';
  const content = (
    <section
      className={`node-output-preview calibration-node-preview nodrag nopan nowheel ${expanded ? 'is-expanded' : ''}`}
      aria-label="校準圖片與門檻"
    >
      <div className="node-output-header">
        <strong>校準圖片與門檻</strong>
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
      <div
        className={`calibration-review-grid ${method === 'patchcore' ? 'has-thresholds' : ''}`}
      >
        <div className="calibration-visual">
          <div
            className="calibration-view-options"
            aria-label="校準圖片顯示方式"
          >
            {(
              [
                ['original', '原圖'],
                ['heat', '熱圖'],
                ['overlay', '判定疊圖'],
              ] as const
            ).map(([value, label]) => (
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
            {source ? (
              <img
                src={source}
                alt={`${entry?.image.name} ${activeView === 'original' ? '原圖' : activeView === 'heat' ? '固定色階異常熱圖' : '校準判定疊圖'}`}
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
                {imageScore !== undefined && !sample?.error
                  ? ` · ${imageScore.toFixed(4)}`
                  : ''}
              </output>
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
        <DialogTitle className="sr-only">校準圖片與分數分布</DialogTitle>
        <DialogDescription className="sr-only">
          點選圖片圓點查看影像，拖動門檻線調整判定。
        </DialogDescription>
        {content}
      </DialogContent>
    </Dialog>
  ) : (
    content
  );
}
