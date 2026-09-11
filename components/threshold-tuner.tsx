'use client';
/* eslint-disable next/no-img-element -- These are dynamic, local inference image URLs. */
/* eslint-disable jsx-a11y/prefer-tag-over-role -- SVG chart marks have keyboard-accessible button roles and a matching HTML list. */
import ResizableWorkspace, {
  PanelResizeHandle,
} from '@/components/resizable-workspace';
import CollapsibleSection from '@/components/collapsible-section';
import { useEffect, useState } from 'react';
import {
  Dialog,
  DialogContent,
  DialogTitle,
  DialogDescription,
} from '@/components/ui/dialog';
import {
  CheckSquare2,
  Images,
  LoaderCircle,
  Play,
  RotateCcw,
  Save,
  ShieldCheck,
  SlidersHorizontal,
  XCircle,
} from 'lucide-react';
import { api, type Job, type Project, type Result } from '@/lib/inspection';

type Point = Result & { anomaly_score?: number };

export default function ThresholdTuner({
  project,
  disabled,
  prepare,
  onSaved,
}: {
  project: Project;
  disabled: boolean;
  prepare: () => Promise<Project>;
  onSaved: (project: Project) => void;
}) {
  const [open, setOpen] = useState(false);
  const [selection, setSelection] = useState<string[]>([]);
  const [search, setSearch] = useState('');
  const [job, setJob] = useState<Job | null>(null);
  const [points, setPoints] = useState<Point[]>([]);
  const [selected, setSelected] = useState('');
  const [threshold, setThreshold] = useState(project.threshold);
  const [area, setArea] = useState(project.min_area);
  const [previewThreshold, setPreviewThreshold] = useState(threshold);
  const [busy, setBusy] = useState(false);
  const [loadingScores, setLoadingScores] = useState(false);
  const [error, setError] = useState('');
  const running = job?.status === 'queued' || job?.status === 'running';
  const jobId = job?.id;
  const completed = job?.status === 'completed';
  const locked = busy || running;
  const available = project.images.filter((i) => i.id !== project.golden_id);
  const selectableIds = available.slice(0, 64).map((image) => image.id);
  const allSelected =
    selectableIds.length > 0 &&
    selectableIds.every((id) => selection.includes(id));
  const point = points.find((p) => p.image_id === selected) || points[0];
  const staleSelection =
    !!job &&
    (selection.length !== job.results.length ||
      selection.some((id) => !job.results.some((r) => r.image_id === id)));
  const ready =
    job?.status === 'completed' &&
    !staleSelection &&
    !loadingScores &&
    points.length > 0 &&
    points.every((p) => p.anomaly_score !== undefined);
  const ng = points.filter(
    (p) => p.anomaly_score !== undefined && p.anomaly_score > threshold,
  ).length;

  useEffect(() => {
    if (!running || !jobId) return;
    let disposed = false;
    const timer = setInterval(() => {
      void api<Job>('/jobs/' + jobId)
        .then((j) => {
          if (!disposed) {
            setJob(j);
            if (j.status === 'completed') setLoadingScores(true);
            if (j.error) setError(j.error);
          }
        })
        .catch((e) => {
          if (!disposed) setError(String(e));
        });
    }, 500);
    return () => {
      disposed = true;
      clearInterval(timer);
    };
  }, [jobId, running]);

  useEffect(() => {
    if (!open || !completed || !jobId) return;
    const controller = new AbortController();
    const timer = setTimeout(() => {
      void api<{ results: Point[] }>(
        `/jobs/${jobId}/tuning-scores?min_area=${area}`,
        'GET',
        undefined,
        controller.signal,
      )
        .then((data) => {
          if (!controller.signal.aborted) setPoints(data.results);
        })
        .catch((e) => {
          if (!controller.signal.aborted) setError(String(e));
        })
        .finally(() => {
          if (!controller.signal.aborted) setLoadingScores(false);
        });
    }, 200);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [open, jobId, completed, area]);

  useEffect(() => {
    const timer = setTimeout(() => setPreviewThreshold(threshold), 180);
    return () => clearTimeout(timer);
  }, [threshold]);

  async function execute() {
    setBusy(true);
    setError('');
    setPoints([]);
    setJob(null);
    try {
      const saved = await prepare();
      const j = await api<Job>(`/projects/${saved.id}/run`, 'POST', {
        image_ids: selection,
      });
      setJob(j);
      setSelected(selection[0]);
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  }
  async function saveThreshold() {
    if (!job || !ready) return;
    setBusy(true);
    setError('');
    try {
      const saved = await api<Project>(`/jobs/${job.id}/calibrate`, 'POST', {
        threshold,
        min_area: area,
      });
      onSaved(saved);
      setOpen(false);
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  }
  return (
    <>
      <button
        type="button"
        className="primary"
        disabled={disabled}
        onClick={() => {
          setThreshold(project.threshold);
          setArea(project.min_area);
          setError('');
          setJob(null);
          setPoints([]);
          setOpen(true);
        }}
      >
        <SlidersHorizontal size={17} aria-hidden="true" />
        選圖查看異常程度／調整 threshold
      </button>
      <Dialog
        open={open}
        onOpenChange={(value) => {
          if (!locked) setOpen(value);
        }}
      >
        <DialogContent className="threshold-dialog" showCloseButton={!locked}>
          <DialogTitle>異常程度與 threshold</DialogTitle>
          <DialogDescription>
            挑選圖片 → 產生 anomaly map →
            拖動門檻。選用圖片會記為調整樣本，不列為獨立測試成績。
          </DialogDescription>
          {error && (
            <p role="alert" className="tuner-error">
              {error}
            </p>
          )}
          <ResizableWorkspace className="tuner-layout">
            <section className="tuner-selection" aria-label="選擇門檻調整圖片">
              <PanelResizeHandle side="left" label="調整圖片清單" />
              <CollapsibleSection title={'門檻調整圖片'}>
                <label>
                  搜尋圖片
                  <input
                    value={search}
                    onChange={(e) => setSearch(e.target.value)}
                    placeholder="檔名"
                  />
                </label>
                <div className="tuner-selection-summary">
                  <div
                    className="tuner-selection-count"
                    role="status"
                    aria-live="polite"
                    aria-atomic="true"
                  >
                    <span className="tuner-selection-count-icon">
                      <Images size={20} aria-hidden="true" />
                    </span>
                    <span>
                      <small>已選圖片</small>
                      <strong>
                        {selection.length}
                        <span>／64 張</span>
                      </strong>
                    </span>
                  </div>
                  <button
                    type="button"
                    className="secondary tuner-select-all"
                    disabled={locked || selectableIds.length === 0}
                    aria-pressed={allSelected}
                    onClick={() =>
                      setSelection(allSelected ? [] : selectableIds)
                    }
                  >
                    {allSelected ? (
                      <RotateCcw size={17} aria-hidden="true" />
                    ) : (
                      <CheckSquare2 size={17} aria-hidden="true" />
                    )}
                    {allSelected
                      ? '取消全選'
                      : available.length > 64
                        ? '全選前 64 張'
                        : '全選'}
                  </button>
                </div>
                <div className="tuner-selection-note">
                  <ShieldCheck size={15} aria-hidden="true" />
                  Golden 參考圖已自動排除
                </div>
                <div className="tuner-assets">
                  {available
                    .filter((i) =>
                      i.name.toLowerCase().includes(search.toLowerCase()),
                    )
                    .map((i) => (
                      <label key={i.id} className="tuner-asset">
                        <input
                          type="checkbox"
                          checked={selection.includes(i.id)}
                          disabled={
                            locked ||
                            (!selection.includes(i.id) &&
                              selection.length >= 64)
                          }
                          onChange={(e) =>
                            setSelection((ids) =>
                              e.target.checked
                                ? [...ids, i.id]
                                : ids.filter((id) => id !== i.id),
                            )
                          }
                        />
                        <img src={i.url} alt="" loading="lazy" />
                        <span>
                          {i.name}
                          <small>
                            {i.annotation.label} · {i.annotation.split}
                          </small>
                        </span>
                      </label>
                    ))}
                </div>
                <button
                  type="button"
                  className="primary full"
                  disabled={locked || !selection.length}
                  onClick={() => void execute()}
                >
                  {running ? (
                    <LoaderCircle
                      className="button-spinner"
                      size={17}
                      aria-hidden="true"
                    />
                  ) : (
                    <Play size={17} aria-hidden="true" />
                  )}
                  {running
                    ? `產生中 ${job?.progress}／${job?.total}`
                    : '產生所選圖片的 anomaly map'}
                </button>
                {running && (
                  <button
                    type="button"
                    className="danger-quiet full"
                    onClick={() => {
                      void api<Job>(`/jobs/${job.id}/cancel`, 'POST')
                        .then(setJob)
                        .catch((e) => setError(String(e)));
                    }}
                  >
                    <XCircle size={17} aria-hidden="true" />
                    取消執行
                  </button>
                )}
                {staleSelection && !running && (
                  <p>圖片選取已變更，請重新產生 anomaly map。</p>
                )}
              </CollapsibleSection>
            </section>
            <section className="tuner-analysis" aria-label="異常分數與門檻">
              <div className="tuner-controls">
                <label>
                  Threshold <b>{threshold.toFixed(4)}</b>
                  <input
                    aria-label="調整視窗 threshold"
                    type="range"
                    min="0"
                    max="1"
                    step="0.0001"
                    value={threshold}
                    disabled={locked}
                    onChange={(e) => setThreshold(Number(e.target.value))}
                  />
                </label>
                <label>
                  精確門檻
                  <input
                    aria-label="精確門檻"
                    type="number"
                    min="0"
                    max="1"
                    step="0.0001"
                    value={threshold}
                    disabled={locked}
                    onChange={(e) =>
                      setThreshold(
                        Math.min(1, Math.max(0, Number(e.target.value))),
                      )
                    }
                  />
                </label>
                <label>
                  最小異常面積（px）
                  <input
                    type="number"
                    min="1"
                    max="10000000"
                    value={area}
                    disabled={locked}
                    onChange={(e) => {
                      const nextArea = Math.min(
                        10000000,
                        Math.max(1, Math.round(Number(e.target.value))),
                      );
                      if (nextArea !== area) {
                        setArea(nextArea);
                        setPoints([]);
                        setLoadingScores(completed);
                      }
                    }}
                  />
                </label>
              </div>
              {points.length && !loadingScores ? (
                <div
                  className="tuner-result-summary"
                  role="status"
                  aria-live="polite"
                  aria-atomic="true"
                >
                  <div>
                    <span>本次圖片</span>
                    <strong>{points.length}</strong>
                    <small>張</small>
                  </div>
                  <div className="OK">
                    <span>判定正常</span>
                    <strong>{points.length - ng}</strong>
                    <small>張</small>
                  </div>
                  <div className="NG">
                    <span>判定異常</span>
                    <strong>{ng}</strong>
                    <small>張</small>
                  </div>
                </div>
              ) : (
                <p className="tuner-empty-state" aria-live="polite">
                  {loadingScores
                    ? '正在計算每張圖片的異常程度…'
                    : '先在左側選擇圖片並產生 anomaly map。'}
                </p>
              )}
              <p className="muted">
                每個點是一張圖片，越右越異常；虛線右側判為
                NG。分數已套用最小面積條件，不是瑕疵機率。點選圓點或下方圖片可查看
                anomaly map。
              </p>
              <svg
                className="tuner-chart"
                viewBox="0 0 720 220"
                role="img"
                aria-label="各圖片異常程度散點圖，分數範圍零至一"
              >
                {[0, 0.2, 0.4, 0.6, 0.8, 1].map((v) => (
                  <g key={v}>
                    <line
                      x1={30 + v * 660}
                      x2={30 + v * 660}
                      y1="12"
                      y2="190"
                      stroke="currentColor"
                      opacity=".15"
                    />
                    <text
                      x={30 + v * 660}
                      y="212"
                      textAnchor="middle"
                      fill="currentColor"
                      fontSize="12"
                    >
                      {v.toFixed(1)}
                    </text>
                  </g>
                ))}
                <line
                  x1={30 + threshold * 660}
                  x2={30 + threshold * 660}
                  y1="5"
                  y2="192"
                  stroke="var(--champagne, #d1b879)"
                  strokeWidth="2"
                  strokeDasharray="5 4"
                />
                {points.map((p, i) =>
                  p.anomaly_score === undefined ? null : (
                    <circle
                      key={p.image_id}
                      cx={30 + p.anomaly_score * 660}
                      cy={22 + (i % 16) * 10}
                      r={p.image_id === point?.image_id ? 7 : 5}
                      fill={p.anomaly_score > threshold ? '#fb7185' : '#5eead4'}
                      stroke={p.image_id === point?.image_id ? 'white' : 'none'}
                      role="button"
                      tabIndex={0}
                      aria-label={`${p.name} 異常分數 ${p.anomaly_score.toFixed(4)}`}
                      onClick={() => setSelected(p.image_id)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter' || e.key === ' ') {
                          e.preventDefault();
                          setSelected(p.image_id);
                        }
                      }}
                    >
                      <title>
                        {p.name}：{p.anomaly_score.toFixed(4)}
                      </title>
                    </circle>
                  ),
                )}
              </svg>
              <CollapsibleSection title={'圖片分數清單'}>
                <div className="tuner-point-list">
                  {points.map((p) => (
                    <button
                      type="button"
                      className="secondary"
                      key={p.image_id}
                      aria-pressed={p.image_id === point?.image_id}
                      onClick={() => setSelected(p.image_id)}
                    >
                      {p.name} ·{' '}
                      {p.anomaly_score === undefined
                        ? '失敗'
                        : `${p.anomaly_score.toFixed(4)} · ${p.anomaly_score > threshold ? 'NG' : 'OK'}`}
                    </button>
                  ))}
                </div>
              </CollapsibleSection>
              {point && (
                <>
                  <p>
                    {point.name} · 最高像素分數 {point.max_score?.toFixed(4)}
                    {point.error && ` · ${point.error}`}
                  </p>
                  <div className="tuner-images">
                    <figure>
                      <figcaption>原始 ROI</figcaption>
                      <img src={point.crop} alt={`${point.name} 原始 ROI`} />
                    </figure>
                    <figure>
                      <figcaption>Anomaly map · 固定 0–1 色階</figcaption>
                      <img src={point.heat} alt={`${point.name} anomaly map`} />
                      <div className="anomaly-scale">
                        <span>0 低</span>
                        <span>1 高</span>
                      </div>
                    </figure>
                    <figure>
                      <figcaption>Threshold 判定疊圖</figcaption>
                      <img
                        src={`/api/jobs/${job?.id}/preview/${point.image_id}?threshold=${previewThreshold}&min_area=${area}`}
                        alt={`${point.name} 門檻疊圖`}
                      />
                    </figure>
                  </div>
                </>
              )}
            </section>
          </ResizableWorkspace>
          <div className="tuner-footer">
            <span>調整滑桿只更新判定，不重跑 DINO。關閉視窗不會套用門檻。</span>
            <button
              type="button"
              className="primary save-action"
              disabled={!ready || locked}
              onClick={() => void saveThreshold()}
            >
              <Save size={17} aria-hidden="true" />
              套用並保存 threshold
            </button>
          </div>
        </DialogContent>
      </Dialog>
    </>
  );
}
