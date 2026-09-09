'use client';
/* eslint-disable jsx-a11y/no-noninteractive-element-interactions, jsx-a11y/no-noninteractive-tabindex -- The labeled SVG application is a focusable drawing editor; keyboard events are delegated from its workspace, with equivalent labeled form controls. */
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
  CheckCircle2,
} from 'lucide-react';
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
  onGolden: (id: string, annotation: Annotation) => Promise<void>;
  onRemove: (asset: Asset) => void;
  onUpload: () => void;
  onFolder: () => void;
  onDemo: () => void;
  onConfigure: () => void;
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
  calibration: '校準／驗證',
  test: '獨立測試',
};

export default function AnnotationWorkspace(props: Props) {
  const { project, selectedId, onSelect, drafts, onChange, onSave, busy } =
    props;
  const asset = project.images.find((i) => i.id === selectedId);
  const annotation = asset ? drafts[asset.id] || asset.annotation : undefined;
  const [tool, setTool] = useState<'select' | 'box'>('box');
  const [selected, setSelected] = useState(-1);
  const [label, setLabel] = useState('刮痕');
  const [zoom, setZoom] = useState(1);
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
          ? (drafts[i.id] || i.annotation).label === 'unknown'
          : (drafts[i.id] || i.annotation).split === filter)),
  );
  const index = visible.findIndex((i) => i.id === selectedId);
  const selectedBox = annotation?.boxes[selected];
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
    if (!asset || !annotation || busy || e.button !== 0) return;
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
    if ((await onSave(asset.id, annotation)) && next && visible[index + 1])
      choose(visible[index + 1].id);
  }
  function keyDown(e: KeyboardEvent) {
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
    } else if (e.key.toLowerCase() === 'b') setTool('box');
    else if (e.key.toLowerCase() === 'v') setTool('select');
    else if (e.key === 'Escape') {
      setGesture(null);
      setPreview(null);
      setSelected(-1);
    } else if (e.key === 'Delete' || e.key === 'Backspace') {
      e.preventDefault();
      removeSelected();
    }
  }
  return (
    <div
      role="application"
      className="label-workspace"
      aria-label="圖片標註工作區"
      onKeyDown={keyDown}
    >
      <aside className="panel label-gallery">
        <div className="section-row">
          <h2>資料集</h2>
          <span>{project.images.length} 張</span>
        </div>
        <div className="inspector-actions">
          <button className="primary" disabled={busy} onClick={props.onUpload}>
            <Upload size={15} />
            上傳圖片
          </button>
          <button
            className="secondary"
            disabled={busy}
            onClick={props.onFolder}
          >
            資料夾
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
        <label>
          篩選
          <select value={filter} onChange={(e) => setFilter(e.target.value)}>
            <option value="all">全部圖片</option>
            <option value="unlabeled">尚未判定</option>
            {Object.entries(splits).map(([v, name]) => (
              <option key={v} value={v}>
                {name}
              </option>
            ))}
          </select>
        </label>
        <div className="label-thumbnails">
          {visible.map((i) => {
            const ann = drafts[i.id] || i.annotation;
            const pending =
              JSON.stringify(ann) !== JSON.stringify(i.annotation);
            return (
              <button
                key={i.id}
                className={`thumbnail ${i.id === selectedId ? 'active' : ''}`}
                aria-pressed={i.id === selectedId}
                onClick={() => choose(i.id)}
              >
                {/* Local uploaded images should bypass optimization. */}
                {/* eslint-disable-next-line next/no-img-element */}
                <img src={i.url} alt={i.name} />
                <span>
                  <strong>{i.name}</strong>
                  <small>
                    {i.id === project.golden_id ? 'Golden' : ann.label} ·{' '}
                    {ann.boxes.length} 框{pending ? ' · 未儲存' : ''}
                  </small>
                </span>
              </button>
            );
          })}
        </div>
        {!project.images.length && (
          <button
            className="secondary full"
            disabled={busy}
            onClick={props.onDemo}
          >
            載入合成練習資料
          </button>
        )}
        <a
          className="secondary full"
          href={`/api/projects/${project.id}/export`}
        >
          匯出 COCO + YOLO
        </a>
        <p className="muted">
          匯出已儲存標註。校準資料匯出為 YOLO val；正常參考圖獨立保留。
        </p>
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
                  disabled={index <= 0}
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
                  disabled={index < 0 || index >= visible.length - 1}
                  onClick={() => choose(visible[index + 1].id)}
                >
                  <ArrowRight size={16} />
                </button>
              </div>
            </div>
            <div className="label-toolbar" aria-label="標註工具">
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
              <button
                className="secondary"
                aria-label="縮小標註圖片"
                onClick={() => setZoom((z) => Math.max(1, z - 0.5))}
              >
                <ZoomOut size={16} />
              </button>
              <button className="secondary" onClick={() => setZoom(1)}>
                {Math.round(zoom * 100)}% · 適合
              </button>
              <button
                className="secondary"
                aria-label="放大標註圖片"
                onClick={() => setZoom((z) => Math.min(5, z + 0.5))}
              >
                <ZoomIn size={16} />
              </button>
            </div>
            <div className="label-canvas-scroll">
              <div
                className={`label-canvas ${tool}`}
                style={{
                  width: `${zoom * 100}%`,
                  aspectRatio: `${asset.width}/${asset.height}`,
                }}
              >
                {/* Local uploaded images should bypass optimization. */}
                {/* eslint-disable-next-line next/no-img-element */}
                <img src={asset.url} alt={asset.name} draggable={false} />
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
              </div>
            </div>
            <p className="muted">
              拖曳新增框；點選框可移動，拖曳控制點可縮放。B 畫框 · V 選取 ·
              Delete 刪除 · Ctrl+Z 復原 · Ctrl+S 儲存。
            </p>
            <div className="label-savebar">
              <button
                className="primary"
                disabled={busy || annotation.boxes.some((b) => !b.label.trim())}
                onClick={() => void save()}
              >
                <Save size={16} />
                {busy ? '儲存中…' : '儲存標註'}
              </button>
              <button
                className="secondary"
                disabled={busy || annotation.boxes.some((b) => !b.label.trim())}
                onClick={() => void save(true)}
              >
                儲存並下一張
              </button>
              <span className="muted">
                切換圖片／頁籤會保留草稿，關閉頁面前請儲存。
              </span>
            </div>
          </>
        ) : (
          <div className="empty-state">
            <Upload size={36} />
            <h2>上傳圖片開始標註</h2>
            <p>先選取圖片，再標示實際品質與瑕疵位置。</p>
          </div>
        )}
      </section>
      <aside className="panel label-properties">
        {asset && annotation ? (
          <>
            <h2>標註與類別</h2>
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
            <div className="label-quality" aria-label="實際品質">
              {(['OK', 'NG', 'unknown'] as const).map((value) => (
                <button
                  key={value}
                  className="secondary"
                  aria-pressed={annotation.label === value}
                  disabled={busy || asset.id === project.golden_id}
                  onClick={() => commit({ ...annotation, label: value })}
                >
                  {value === 'unknown' ? '未判定' : value}
                </button>
              ))}
            </div>
            <label>
              資料切分
              <select
                value={annotation.split}
                disabled={busy || asset.id === project.golden_id}
                onChange={(e) =>
                  commit({
                    ...annotation,
                    split: e.target.value as Annotation['split'],
                  })
                }
              >
                {Object.entries(splits).map(([v, name]) => (
                  <option key={v} value={v}>
                    {name}
                  </option>
                ))}
              </select>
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
            <h3>標註清單 · {annotation.boxes.length}</h3>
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
            {!annotation.boxes.length && (
              <p className="muted">
                尚無方框。正常圖片可直接標為 OK；瑕疵圖片可標為 NG 並框選位置。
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
                          i === selected ? { ...b, label: e.target.value } : b,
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
            <details className="label-reference">
              <summary>正常參考與檢查區域</summary>
              <p className="muted">
                DINOv3 使用正常參考圖做特徵比對；方框是人工真值，不會自動訓練
                DINOv3。
              </p>
              <button
                className="secondary full"
                disabled={busy || asset.id === project.golden_id}
                onClick={() => void props.onGolden(asset.id, annotation)}
              >
                <CheckCircle2 size={15} />
                {asset.id === project.golden_id
                  ? '目前 Golden'
                  : '設為正常 Golden'}
              </button>
              <button className="secondary full" onClick={props.onConfigure}>
                到節點設定 ROI／定位
              </button>
            </details>
            <button
              className="text-button danger-quiet"
              disabled={busy || asset.id === project.golden_id}
              onClick={() => props.onRemove(asset)}
            >
              <Trash2 size={15} />
              移除這張圖片
            </button>
          </>
        ) : (
          <p className="muted">選取圖片後顯示品質、資料切分與標註清單。</p>
        )}
      </aside>
    </div>
  );
}
