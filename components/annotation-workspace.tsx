'use client';
/* eslint-disable jsx-a11y/no-noninteractive-element-interactions, jsx-a11y/no-noninteractive-tabindex -- The labeled SVG application is a focusable drawing editor; keyboard events are delegated from its workspace, with equivalent labeled form controls. */
import ResizableWorkspace, {
  PanelResizeHandle,
} from '@/components/resizable-workspace';
import { useImageFit } from '@/hooks/use-image-fit';
import CollapsibleSection from '@/components/collapsible-section';
import { Choice } from '@/components/inspection-controls';
import { useRef, useState, type PointerEvent, type KeyboardEvent } from 'react';
import {
  ArrowLeft,
  ArrowRight,
  MousePointer2,
  Square,
  Save,
  Undo2,
  Redo2,
  Trash2,
  Upload,
  ZoomIn,
  ZoomOut,
  Download,
  CheckCircle2,
  CircleX,
  Folder,
} from 'lucide-react';
import { Tabs, TabsList, TabsTrigger } from '@/components/ui/tabs';
import {
  type Annotation,
  type Asset,
  type Box,
  type Rect,
  type Project,
} from '@/lib/inspection';
import {
  clamp,
  drawRect,
  moveBox,
  resizeBox,
  classColor,
  type Point,
  type ResizeHandle,
} from '@/lib/annotation';

type Props = {
  project: Project;
  selectedId: string;
  onSelect: (id: string) => void;
  drafts: Record<string, Annotation>;
  onChange: (id: string, annotation: Annotation) => void;
  onSave: (id: string, annotation: Annotation) => Promise<boolean>;
  onRemove: (asset: Asset) => void;
  onUpload: () => void;
  onFolder: () => void;
  busy: boolean;
  uploadProgress: string;
};
type Gesture = {
  start: Point;
  original?: Box;
  index: number;
  handle?: ResizeHandle;
};
const handles: ResizeHandle[] = ['nw', 'n', 'ne', 'e', 'se', 's', 'sw', 'w'];
const splits = {
  reference: '正常參考',
  train: '訓練資料',
  validation: '模型驗證',
  calibration: '品質校準',
  test: '獨立測試',
};

export default function AnnotationWorkspace(props: Props) {
  const { project, selectedId, onSelect, drafts, onChange, onSave } = props;
  const [reviewing, setReviewing] = useState(false);
  const reviewLock = useRef(false);
  const busy = props.busy || reviewing;
  const asset = project.images.find((i) => i.id === selectedId);
  const annotation = asset ? drafts[asset.id] || asset.annotation : undefined;
  const [tool, setTool] = useState<'select' | 'box'>('box');
  const [mode, setMode] = useState<'yolo' | 'review' | 'classification'>(
    project.method === 'classifier'
      ? 'classification'
      : project.method === 'patchcore'
        ? 'review'
        : 'yolo',
  );
  const [selected, setSelected] = useState(-1);
  const [label, setLabel] = useState('刮痕');
  const [zoom, setZoom] = useState<number | null>(null);
  const {
    setViewport,
    style: imageStyle,
    scale,
  } = useImageFit(asset?.width || 1, asset?.height || 1, zoom);
  const [filter, setFilter] = useState('all');
  const [search, setSearch] = useState('');
  const [gesture, setGesture] = useState<Gesture | null>(null);
  const [preview, setPreview] = useState<Rect | null>(null);
  const [history, setHistory] = useState<Record<string, Annotation[]>>({});
  const [future, setFuture] = useState<Record<string, Annotation[]>>({});
  const svg = useRef<SVGSVGElement>(null);
  const dirty =
    !!asset &&
    !!annotation &&
    JSON.stringify(annotation) !== JSON.stringify(asset.annotation);
  const classes = [
    ...new Set(
      project.images
        .flatMap((i) =>
          (drafts[i.id] || i.annotation).boxes.map((b) => b.label),
        )
        .concat(label)
        .filter(Boolean),
    ),
  ];
  const visible = project.images.filter(
    (i) =>
      i.name.toLowerCase().includes(search.toLowerCase()) &&
      (filter === 'all' ||
        (filter === 'unlabeled'
          ? i.annotation.label === 'unknown'
          : filter === 'OK' || filter === 'NG'
            ? i.annotation.label === filter
            : i.annotation.split === filter)),
  );
  const index = visible.findIndex((i) => i.id === selectedId);
  const selectedBox = annotation?.boxes[selected];
  const normalCount = project.images.filter(
    (i) => i.annotation.label === 'OK',
  ).length;
  const abnormalCount = project.images.filter(
    (i) => i.annotation.label === 'NG',
  ).length;
  const remainingCount = project.images.length - normalCount - abnormalCount;
  const hasDrafts = project.images.some((i) => !!drafts[i.id]);
  const reviewComplete =
    project.images.length > 0 && remainingCount === 0 && !hasDrafts;
  function choose(id: string) {
    onSelect(id);
    setSelected(-1);
    setGesture(null);
    setPreview(null);
  }
  function commit(next: Annotation) {
    if (!asset || !annotation || busy) return;
    setHistory((h) => ({
      ...h,
      [asset.id]: [
        ...(h[asset.id] || []).slice(-39),
        structuredClone(annotation),
      ],
    }));
    setFuture((h) => ({ ...h, [asset.id]: [] }));
    onChange(asset.id, next);
  }
  function undo(redo = false) {
    if (!asset || !annotation || busy) return;
    const stack = (redo ? future : history)[asset.id] || [];
    if (!stack.length) return;
    (redo ? setFuture : setHistory)((h) => ({
      ...h,
      [asset.id]: stack.slice(0, -1),
    }));
    (redo ? setHistory : setFuture)((h) => ({
      ...h,
      [asset.id]: [...(h[asset.id] || []), annotation],
    }));
    onChange(asset.id, stack[stack.length - 1]);
    setSelected(-1);
  }
  function removeSelected() {
    if (annotation && selectedBox) {
      commit({
        ...annotation,
        boxes: annotation.boxes.filter((_, i) => i !== selected),
      });
      setSelected(-1);
    }
  }
  function point(e: PointerEvent): Point {
    const r = svg.current!.getBoundingClientRect();
    return {
      x: clamp((e.clientX - r.left) / r.width, 0, 1),
      y: clamp((e.clientY - r.top) / r.height, 0, 1),
    };
  }
  function rectAt(e: PointerEvent, g: Gesture): Rect {
    const p = point(e);
    if (!g.original) return drawRect(g.start, p);
    return g.handle
      ? resizeBox(
          g.original,
          g.handle,
          p,
          Math.min(g.original.w, 2 / asset!.width),
          Math.min(g.original.h, 2 / asset!.height),
        )
      : moveBox(g.original, p.x - g.start.x, p.y - g.start.y);
  }
  function begin(e: PointerEvent<SVGSVGElement>) {
    if (mode !== 'yolo' || !asset || !annotation || busy || e.button !== 0)
      return;
    const target = (e.target as Element).closest('[data-box-index]');
    const i = target ? Number(target.getAttribute('data-box-index')) : -1;
    const handle = target?.getAttribute('data-handle') as ResizeHandle | null;
    svg.current?.focus();
    if (i >= 0 && (tool === 'select' || handle)) {
      setSelected(i);
      setTool('select');
      setGesture({
        start: point(e),
        original: annotation.boxes[i],
        index: i,
        handle: handle || undefined,
      });
    } else if (
      tool === 'box' &&
      label.trim() &&
      annotation.boxes.length < 500
    ) {
      setSelected(-1);
      setGesture({ start: point(e), index: -1 });
    } else {
      setSelected(-1);
      return;
    }
    setPreview(null);
    e.currentTarget.setPointerCapture(e.pointerId);
  }
  function finish(e: PointerEvent<SVGSVGElement>) {
    if (!gesture || !annotation || !asset) return;
    const rect = rectAt(e, gesture);
    if (rect.w * asset.width >= 2 - 1e-6 && rect.h * asset.height >= 2 - 1e-6) {
      if (gesture.original) {
        if (JSON.stringify(rect) !== JSON.stringify(gesture.original))
          commit({
            ...annotation,
            boxes: annotation.boxes.map((b, i) =>
              i === gesture.index ? { ...b, ...rect } : b,
            ),
          });
      } else {
        commit({
          ...annotation,
          boxes: [...annotation.boxes, { ...rect, label: label.trim() }],
        });
        setSelected(annotation.boxes.length);
        setTool('select');
      }
    }
    setGesture(null);
    setPreview(null);
    if (e.currentTarget.hasPointerCapture(e.pointerId))
      e.currentTarget.releasePointerCapture(e.pointerId);
  }
  async function save(next = false) {
    if (!asset || !annotation || busy) return;
    const nextImage = visible[index + 1];
    if ((await onSave(asset.id, annotation)) && next && nextImage)
      choose(nextImage.id);
  }
  async function review(label: 'OK' | 'NG') {
    if (!asset || !annotation || busy || reviewLock.current) return;
    reviewLock.current = true;
    setReviewing(true);
    const next = { ...annotation, label };
    const currentIndex = project.images.findIndex((i) => i.id === asset.id);
    const queue = [
      ...project.images.slice(currentIndex + 1),
      ...project.images.slice(0, currentIndex),
    ];
    const nextImage = queue.find(
      (i) => i.annotation.label === 'unknown' || drafts[i.id],
    );
    // Keep a failed save as a retryable draft; only advance after persistence succeeds.
    onChange(asset.id, next);
    try {
      if (await onSave(asset.id, next)) {
        setHistory((h) => ({ ...h, [asset.id]: [] }));
        setFuture((h) => ({ ...h, [asset.id]: [] }));
        if (nextImage) {
          setFilter('all');
          setSearch('');
          choose(nextImage.id);
        }
      }
    } finally {
      reviewLock.current = false;
      setReviewing(false);
    }
  }
  function keyDown(e: KeyboardEvent) {
    if (mode === 'review') return;
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 's') {
      e.preventDefault();
      void save();
      return;
    }
    if ((e.target as Element).closest('input,select,textarea,button') || busy)
      return;
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
      e.preventDefault();
      undo(e.shiftKey);
    } else if (mode === 'yolo' && e.key.toLowerCase() === 'b') setTool('box');
    else if (mode === 'yolo' && e.key.toLowerCase() === 'v') setTool('select');
    else if (e.key === 'Escape') {
      setGesture(null);
      setPreview(null);
      setSelected(-1);
    } else if (
      mode === 'yolo' &&
      (e.key === 'Delete' || e.key === 'Backspace')
    ) {
      e.preventDefault();
      removeSelected();
    }
  }
  return (
    <ResizableWorkspace
      role="application"
      className="label-workspace"
      aria-label="圖片標註工作區"
      onKeyDown={keyDown}
    >
      <header className="panel label-heading">
        <div>
          <h2>資料與標註</h2>
          <p className="muted">
            類別、物件標註與品質答案各自保存；訓練、驗證、校準及測試資料分開使用。
          </p>
        </div>
        <Tabs
          value={mode}
          onValueChange={(value) => {
            setMode(value as 'yolo' | 'review' | 'classification');
            setGesture(null);
            setPreview(null);
            setSelected(-1);
            setFilter('all');
            if (value === 'review') {
              setSearch('');
              const pending = project.images.find(
                (i) => i.annotation.label === 'unknown' || drafts[i.id],
              );
              if (pending) choose(pending.id);
            }
          }}
        >
          <TabsList aria-label="標註模式">
            <TabsTrigger value="classification" disabled={busy}>
              整圖分類標註
            </TabsTrigger>
            <TabsTrigger value="yolo" disabled={busy}>
              YOLO 物件標註
            </TabsTrigger>
            <TabsTrigger value="review" disabled={busy}>
              整圖正常／異常審核
            </TabsTrigger>
          </TabsList>
        </Tabs>
      </header>
      <aside className="panel label-gallery">
        <PanelResizeHandle side="left" label="資料集" />
        <CollapsibleSection title={`資料集 · ${project.images.length} 張`}>
          <div className="inspector-actions">
            <button
              className="primary"
              disabled={busy}
              onClick={props.onUpload}
            >
              <Upload size={15} />
              上傳圖片
            </button>
            <button
              className="secondary"
              disabled={busy}
              onClick={props.onFolder}
            >
              上傳資料集資料夾
            </button>
          </div>
          <output className="muted" aria-live="polite">
            {props.uploadProgress || 'PNG / JPEG / WebP'}
          </output>
          <label>
            搜尋圖片
            <input
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="檔名"
            />
          </label>
          <label htmlFor="annotation-image-filter">
            篩選
            <Choice
              id="annotation-image-filter"
              label="篩選圖片"
              value={filter}
              onChange={setFilter}
              options={[
                { value: 'all', label: '全部圖片' },
                ...(mode === 'review'
                  ? [
                      { value: 'unlabeled', label: '尚未判定' },
                      { value: 'OK', label: '正常 OK' },
                      { value: 'NG', label: '異常 NG' },
                    ]
                  : []),
                ...Object.entries(splits).map(([value, label]) => ({
                  value,
                  label,
                })),
              ]}
            />
          </label>
          <div className="label-thumbnails">
            {visible.map((i) => {
              const ann = drafts[i.id] || i.annotation;
              const pending =
                JSON.stringify(ann) !== JSON.stringify(i.annotation);
              return (
                <div className="image-list-item" key={i.id}>
                  <button
                    type="button"
                    className={`thumbnail ${i.id === selectedId ? 'active' : ''}`}
                    aria-pressed={i.id === selectedId}
                    disabled={busy}
                    onClick={() => choose(i.id)}
                  >
                    {/* Local uploaded images should bypass optimization. */}
                    {/* eslint-disable-next-line next/no-img-element */}
                    <img src={i.url} alt={i.name} />
                    <span>
                      <strong>{i.name}</strong>
                      <small>
                        {mode === 'classification'
                          ? ann.classification_label || '待標類別'
                          : mode === 'yolo'
                            ? `${ann.boxes.length} 框`
                            : ann.label === 'OK'
                              ? '正常'
                              : ann.label === 'NG'
                                ? '異常'
                                : '待審核'}
                        {pending ? ' · 未儲存' : ''}
                      </small>
                    </span>
                  </button>
                  <button
                    type="button"
                    className="image-remove"
                    aria-label={`移除圖片 ${i.name}`}
                    title="移除圖片"
                    disabled={busy}
                    onClick={() => props.onRemove(i)}
                  >
                    <Trash2 size={14} aria-hidden="true" />
                  </button>
                </div>
              );
            })}
          </div>
          {mode === 'yolo' && (
            <>
              <a
                className="secondary full"
                href={`/api/projects/${project.id}/export`}
              >
                匯出 YOLO／COCO 標註
              </a>
              <p className="muted">
                已儲存的物件框可直接匯出 YOLO，無需整圖審核。 正常參考圖不納入
                YOLO 訓練資料。
              </p>
            </>
          )}
        </CollapsibleSection>
      </aside>
      <section className="panel label-editor">
        {asset && annotation ? (
          <>
            <div className="section-row">
              <div>
                <h2>{asset.name}</h2>
                <p className="muted">
                  {asset.width} × {asset.height} ·{' '}
                  {dirty ? '未儲存變更' : '已儲存'}
                </p>
              </div>
              <div className="toolbar">
                <button
                  className="secondary"
                  aria-label="上一張圖片"
                  disabled={busy || index <= 0}
                  onClick={() => choose(visible[index - 1].id)}
                >
                  <ArrowLeft size={16} />
                </button>
                <span>
                  {index < 0 ? '—' : index + 1} / {visible.length}
                </span>
                <button
                  className="secondary"
                  aria-label="下一張圖片"
                  disabled={busy || index < 0 || index >= visible.length - 1}
                  onClick={() => choose(visible[index + 1].id)}
                >
                  <ArrowRight size={16} />
                </button>
              </div>
            </div>
            <div className="label-toolbar" aria-label="標註工具">
              {mode === 'yolo' && (
                <>
                  <button
                    className="secondary"
                    aria-pressed={tool === 'select'}
                    onClick={() => setTool('select')}
                  >
                    <MousePointer2 size={16} />
                    選取 V
                  </button>
                  <button
                    className="secondary"
                    aria-pressed={tool === 'box'}
                    onClick={() => setTool('box')}
                  >
                    <Square size={16} />
                    畫框 B
                  </button>
                </>
              )}
              {mode === 'yolo' && (
                <>
                  <button
                    className="secondary"
                    disabled={busy || !history[asset.id]?.length}
                    aria-label="復原標註"
                    onClick={() => undo()}
                  >
                    <Undo2 size={16} />
                  </button>
                  <button
                    className="secondary"
                    disabled={busy || !future[asset.id]?.length}
                    aria-label="重做標註"
                    onClick={() => undo(true)}
                  >
                    <Redo2 size={16} />
                  </button>
                </>
              )}
              <button
                className="secondary"
                aria-label="縮小標註圖片"
                onClick={() =>
                  setZoom((z) => Math.max(0.05, (z ?? scale) / 1.25))
                }
              >
                <ZoomOut size={16} />
              </button>
              <span className="zoom-percentage">
                {Math.round(scale * 100)}%
              </span>
              <button className="secondary" onClick={() => setZoom(1)}>
                100%
              </button>
              <button className="secondary" onClick={() => setZoom(null)}>
                適合視窗
              </button>
              <button
                className="secondary"
                aria-label="放大標註圖片"
                onClick={() => setZoom((z) => Math.min(8, (z ?? scale) * 1.25))}
              >
                <ZoomIn size={16} />
              </button>
            </div>
            <div className="label-canvas-scroll" ref={setViewport}>
              <div
                className={`label-canvas ${mode === 'yolo' ? tool : 'review'}`}
                style={imageStyle}
              >
                {/* Local uploaded images should bypass optimization. */}
                {/* eslint-disable-next-line next/no-img-element */}
                <img src={asset.url} alt={asset.name} draggable={false} />
                {mode === 'yolo' && (
                  <svg
                    ref={svg}
                    viewBox="0 0 1000 1000"
                    preserveAspectRatio="none"
                    role="application"
                    tabIndex={0}
                    aria-label="瑕疵標註畫布"
                    onPointerDown={begin}
                    onPointerMove={(e) => {
                      if (gesture) setPreview(rectAt(e, gesture));
                    }}
                    onPointerUp={finish}
                    onPointerCancel={() => {
                      setGesture(null);
                      setPreview(null);
                    }}
                  >
                    {annotation.boxes.map((box, i) => {
                      const b =
                        gesture?.index === i && preview
                          ? { ...box, ...preview }
                          : box;
                      return (
                        <g key={i} data-box-index={i}>
                          <rect
                            x={b.x * 1000}
                            y={b.y * 1000}
                            width={b.w * 1000}
                            height={b.h * 1000}
                            fill={classColor(b.label) + '18'}
                            stroke={classColor(b.label)}
                            strokeWidth={selected === i ? 3 : 1.5}
                            vectorEffect="non-scaling-stroke"
                          />
                          <text
                            x={b.x * 1000 + 5}
                            y={Math.max(22, b.y * 1000 - 7)}
                            fill={classColor(b.label)}
                            fontSize="22"
                          >
                            {i + 1}. {b.label}
                          </text>
                          {selected === i &&
                            handles.map((h) => {
                              const x =
                                (b.x +
                                  (h.includes('w')
                                    ? 0
                                    : h.includes('e')
                                      ? b.w
                                      : b.w / 2)) *
                                1000;
                              const y =
                                (b.y +
                                  (h.includes('n')
                                    ? 0
                                    : h.includes('s')
                                      ? b.h
                                      : b.h / 2)) *
                                1000;
                              return (
                                <g
                                  key={h}
                                  data-box-index={i}
                                  data-handle={h}
                                  style={{ cursor: h + '-resize' }}
                                >
                                  <rect
                                    x={x - 18}
                                    y={y - 18}
                                    width="36"
                                    height="36"
                                    fill="transparent"
                                  />
                                  <rect
                                    x={x - 6}
                                    y={y - 6}
                                    width="12"
                                    height="12"
                                    fill="white"
                                    stroke={classColor(b.label)}
                                    strokeWidth="1"
                                    vectorEffect="non-scaling-stroke"
                                    pointerEvents="none"
                                  />
                                </g>
                              );
                            })}
                        </g>
                      );
                    })}
                    {gesture?.index === -1 && preview && (
                      <rect
                        x={preview.x * 1000}
                        y={preview.y * 1000}
                        width={preview.w * 1000}
                        height={preview.h * 1000}
                        fill="none"
                        stroke={classColor(label)}
                        strokeDasharray="6 4"
                        strokeWidth="2"
                        vectorEffect="non-scaling-stroke"
                      />
                    )}
                  </svg>
                )}
              </div>
            </div>
            <p className="muted">
              {mode === 'yolo'
                ? '拖曳新增框；選取框可移動、縮放。B 畫框 · V 選取 · Delete 刪除 · Ctrl+Z 復原 · Ctrl+S 儲存。'
                : mode === 'classification'
                  ? '輸入整圖分類類別，按「儲存並下一張」繼續。分類類別與品質答案各自保存。'
                  : '點選「正常」或「異常」會自動儲存並跳到下一張待審圖片。可從左側選圖修改判定。'}
            </p>
            {
              <div className="label-savebar">
                <button
                  className="primary save-action"
                  disabled={
                    busy || annotation.boxes.some((b) => !b.label.trim())
                  }
                  onClick={() => void save()}
                >
                  <Save size={16} />
                  {busy ? '儲存中…' : '儲存標註'}
                </button>
                <button
                  className="secondary"
                  disabled={
                    busy || annotation.boxes.some((b) => !b.label.trim())
                  }
                  onClick={() => void save(true)}
                >
                  儲存並下一張
                </button>
                <span className="muted">
                  切換圖片／頁籤會保留草稿，關閉頁面前請儲存。
                </span>
              </div>
            }
          </>
        ) : (
          <div className="empty-state">
            <Upload size={36} />
            <h2>
              {project.images.length
                ? '選取圖片開始標註'
                : '上傳資料集開始標註'}
            </h2>
            <p>可多選圖片或上傳資料夾，再進行 YOLO 框選或整圖審核。</p>
          </div>
        )}
      </section>
      <aside className="panel label-properties">
        <PanelResizeHandle side="right" label="標註設定" />
        <CollapsibleSection
          title={
            mode === 'yolo'
              ? '物件類別與標註'
              : mode === 'classification'
                ? '整圖分類標籤'
                : '整張圖片品質'
          }
        >
          {asset && annotation ? (
            <>
              <label htmlFor="annotation-shared-split">
                資料切分
                <Choice
                  id="annotation-shared-split"
                  label="資料切分"
                  value={annotation.split}
                  disabled={busy || asset.id === project.golden_id}
                  onChange={(value) =>
                    commit({
                      ...annotation,
                      split: value as Annotation['split'],
                    })
                  }
                  options={Object.entries(splits).map(([value, label]) => ({
                    value,
                    label,
                  }))}
                />
              </label>
              <label>
                零件／批次群組
                <input
                  value={annotation.group}
                  maxLength={100}
                  disabled={busy}
                  onChange={(e) =>
                    commit({ ...annotation, group: e.target.value })
                  }
                  placeholder="同一零件使用同一群組"
                />
              </label>
              {mode === 'classification' && (
                <>
                  <label>
                    整張圖片的分類類別
                    <input
                      value={annotation.classification_label || ''}
                      maxLength={80}
                      disabled={busy}
                      list="whole-image-classes"
                      placeholder="例如：正常、刮傷、髒污"
                      onChange={(e) =>
                        commit({
                          ...annotation,
                          classification_label: e.target.value || null,
                        })
                      }
                    />
                  </label>
                  <datalist id="whole-image-classes">
                    {[
                      ...new Set(
                        project.images
                          .map(
                            (i) =>
                              (drafts[i.id] || i.annotation)
                                .classification_label,
                          )
                          .filter(Boolean),
                      ),
                    ].map((c) => (
                      <option key={c} value={c!}>
                        {c}
                      </option>
                    ))}
                  </datalist>
                  <p className="muted">
                    這個類別用於訓練分類模型。OK／NG
                    是獨立的品質答案，請到品質審核頁設定。
                  </p>
                </>
              )}
              {mode === 'yolo' && (
                <label className="operation-checkbox">
                  <input
                    type="checkbox"
                    checked={annotation.detection_reviewed || false}
                    disabled={busy}
                    onChange={(e) =>
                      commit({
                        ...annotation,
                        detection_reviewed: e.target.checked,
                      })
                    }
                  />
                  已完成物件框審核（無物件也需勾選）
                </label>
              )}
              {mode === 'review' && (
                <>
                  <output className="review-progress" aria-live="polite">
                    {reviewing
                      ? '正在儲存判定…'
                      : `已審核 ${normalCount + abnormalCount} / ${project.images.length} 張`}
                  </output>
                  <div className="review-actions" aria-label="整圖品質判定">
                    <button
                      className="secondary"
                      aria-pressed={annotation.label === 'OK'}
                      disabled={busy}
                      onClick={() => void review('OK')}
                    >
                      <CheckCircle2 size={24} aria-hidden />
                      正常
                    </button>
                    <button
                      className="secondary"
                      aria-pressed={annotation.label === 'NG'}
                      disabled={busy || asset.id === project.golden_id}
                      onClick={() => void review('NG')}
                    >
                      <CircleX size={24} aria-hidden />
                      異常
                    </button>
                  </div>
                  {asset.id === project.golden_id && (
                    <p className="muted">
                      此圖是流程使用中的正常參考，需先解除參考設定才能改判異常。
                    </p>
                  )}
                  <div className="review-download">
                    <h3>
                      {reviewComplete ? '全部審核完成' : '審核完成後下載'}
                    </h3>
                    <p className="muted">
                      {remainingCount > 0
                        ? `還有 ${remainingCount} 張待審核。`
                        : hasDrafts
                          ? '請先完成尚未儲存的標註。'
                          : '已依判定整理為兩個資料夾。'}
                    </p>
                    <div className="review-folder">
                      <Folder size={18} aria-hidden />
                      <span>正常／</span>
                      <strong>{normalCount} 張</strong>
                    </div>
                    <div className="review-folder">
                      <Folder size={18} aria-hidden />
                      <span>異常／</span>
                      <strong>{abnormalCount} 張</strong>
                    </div>
                    {reviewComplete && !busy ? (
                      <a
                        className="primary full"
                        href={`/api/projects/${project.id}/review-export`}
                      >
                        <Download size={16} aria-hidden />
                        下載兩個資料夾（ZIP）
                      </a>
                    ) : (
                      <button className="primary full" disabled>
                        <Download size={16} aria-hidden />
                        下載兩個資料夾（ZIP）
                      </button>
                    )}
                  </div>
                </>
              )}
              {mode === 'yolo' && (
                <>
                  <label>
                    畫框類別
                    <input
                      list="annotation-classes"
                      value={label}
                      maxLength={80}
                      onChange={(e) => setLabel(e.target.value)}
                    />
                    <datalist id="annotation-classes">
                      {classes.map((c) => (
                        <option key={c} value={c}>
                          {c}
                        </option>
                      ))}
                    </datalist>
                  </label>
                  <p className="muted">
                    輸入新名稱即可建立類別，畫框後會隨標註保存。
                  </p>
                </>
              )}
              {mode === 'yolo' && (
                <>
                  {asset.id === project.golden_id && (
                    <p className="muted">
                      此圖已被流程指定為正常參考；更改切分前，請先在流程解除參考設定並儲存。
                    </p>
                  )}
                  <CollapsibleSection
                    title={`標註清單 · ${annotation.boxes.length}`}
                  >
                    <div className="label-object-list">
                      {annotation.boxes.map((b, i) => (
                        <button
                          key={i}
                          className="secondary full"
                          aria-pressed={i === selected}
                          onClick={() => {
                            setSelected(i);
                            setTool('select');
                          }}
                        >
                          <span style={{ color: classColor(b.label) }}>■</span>
                          {i + 1}. {b.label}
                          <small>
                            {Math.round(b.w * asset.width)} ×{' '}
                            {Math.round(b.h * asset.height)}
                          </small>
                        </button>
                      ))}
                    </div>
                  </CollapsibleSection>
                  {!annotation.boxes.length && (
                    <p className="muted">
                      尚無方框。輸入物件類別後，在圖片上拖曳框選物件。
                    </p>
                  )}
                  {selectedBox && (
                    <div className="label-object-settings">
                      <label>
                        選取框的類別
                        <input
                          value={selectedBox.label}
                          maxLength={80}
                          list="annotation-classes"
                          disabled={busy}
                          onChange={(e) =>
                            commit({
                              ...annotation,
                              boxes: annotation.boxes.map((b, i) =>
                                i === selected
                                  ? { ...b, label: e.target.value }
                                  : b,
                              ),
                            })
                          }
                        />
                      </label>
                      <div className="label-coordinates">
                        {(['x', 'y', 'w', 'h'] as const).map((axis) => (
                          <label key={axis}>
                            {axis.toUpperCase()}（px）
                            <input
                              type="number"
                              min={axis === 'w' || axis === 'h' ? 2 : 0}
                              step="1"
                              value={Math.round(
                                selectedBox[axis] *
                                  (axis === 'x' || axis === 'w'
                                    ? asset.width
                                    : asset.height),
                              )}
                              disabled={busy}
                              onChange={(e) => {
                                const b = { ...selectedBox };
                                const size =
                                  axis === 'x' || axis === 'w'
                                    ? asset.width
                                    : asset.height;
                                const limit =
                                  axis === 'x'
                                    ? 1 - b.w
                                    : axis === 'y'
                                      ? 1 - b.h
                                      : axis === 'w'
                                        ? 1 - b.x
                                        : 1 - b.y;
                                b[axis] = clamp(
                                  Number(e.target.value) / size,
                                  axis === 'w' || axis === 'h' ? 2 / size : 0,
                                  limit,
                                );
                                commit({
                                  ...annotation,
                                  boxes: annotation.boxes.map((box, i) =>
                                    i === selected ? b : box,
                                  ),
                                });
                              }}
                            />
                          </label>
                        ))}
                      </div>
                      <button
                        className="secondary full"
                        disabled={busy}
                        onClick={removeSelected}
                      >
                        <Trash2 size={15} />
                        刪除選取框
                      </button>
                    </div>
                  )}
                </>
              )}
              <button
                className="text-button danger-quiet"
                disabled={busy}
                onClick={() => props.onRemove(asset)}
              >
                <Trash2 size={15} />
                移除這張圖片
              </button>
            </>
          ) : (
            <p className="muted">選取圖片後顯示品質、資料切分與標註清單。</p>
          )}
        </CollapsibleSection>
      </aside>
    </ResizableWorkspace>
  );
}
