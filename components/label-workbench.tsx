'use client';

import { useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  Check,
  ChevronLeft,
  ChevronRight,
  Download,
  FolderUp,
  ImagePlus,
  Plus,
  Save,
  SquareDashed,
  Tag,
  Trash2,
  X,
} from 'lucide-react';
import { api } from '@/lib/inspection';
import type {
  LabelBox,
  LabelDataset,
  LabelDatasetSummary,
  LabelImage,
  LabelMode,
  LabelUploadResult,
} from '@/lib/labeling';
import { Choice } from '@/components/inspection-controls';
import Button from '@/components/label-button';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog';
import LabelBoxEditor from '@/components/label-box-editor';
import './label-workbench.css';

type Annotation = Pick<LabelImage, 'boxes' | 'label' | 'class_id' | 'reviewed'>;
const emptyAnnotation: Annotation = {
  boxes: [],
  label: null,
  class_id: null,
  reviewed: false,
};
const modeNames = {
  detection: '物件偵測',
  classification: '影像分類',
  binary: '正常／異常',
};

function annotation(image: LabelImage): Annotation {
  return {
    boxes: image.boxes,
    label: image.label,
    class_id: image.class_id ?? null,
    reviewed: image.reviewed,
  };
}

function imageStatus(
  image: Pick<LabelImage, 'reviewed' | 'label' | 'class_id' | 'boxes'>,
  classes: string[] = [],
) {
  if (!image.reviewed) return '未標註';
  if (image.class_id != null) return classes[image.class_id] ?? '類別未設定';
  if (image.label) return image.label === 'normal' ? '正常' : '異常';
  return image.boxes.length ? `${image.boxes.length} 個物件` : '無物件';
}

export default function LabelWorkbench({
  onUnsavedChange,
}: {
  onUnsavedChange?: (dirty: boolean) => void;
}) {
  const [datasets, setDatasets] = useState<LabelDatasetSummary[]>([]);
  const [dataset, setDataset] = useState<LabelDataset | null>(null);
  const [imageId, setImageId] = useState('');
  const [draft, setDraft] = useState<Annotation>(emptyAnnotation);
  const [activeClass, setActiveClass] = useState(0);
  const [selectedBox, setSelectedBox] = useState<number | null>(null);
  const [className, setClassName] = useState('');
  const [filter, setFilter] = useState(false);
  const [busy, setBusy] = useState(false);
  const busyRef = useRef(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [importingFiles, setImportingFiles] = useState(0);
  const [createOpen, setCreateOpen] = useState(false);
  const [newName, setNewName] = useState('');
  const [newMode, setNewMode] = useState<LabelMode>('detection');
  const [newClasses, setNewClasses] = useState(['類別 1', '類別 2']);
  const [remove, setRemove] = useState<'dataset' | 'image' | null>(null);
  const imageInput = useRef<HTMLInputElement>(null);
  const folderInput = useRef<HTMLInputElement>(null);
  const zipInput = useRef<HTMLInputElement>(null);
  const current = dataset?.images.find((image) => image.id === imageId) ?? null;
  const dirty =
    !!current && JSON.stringify(draft) !== JSON.stringify(annotation(current));
  const images =
    dataset?.images.filter(
      (image) => !filter || !image.reviewed || image.id === imageId,
    ) ?? [];
  const index = images.findIndex((image) => image.id === imageId);
  const box = selectedBox === null ? null : draft.boxes[selectedBox];

  useEffect(() => {
    const controller = new AbortController();
    void api<LabelDatasetSummary[]>(
      '/labels/datasets',
      'GET',
      undefined,
      controller.signal,
    )
      .then(async (items) => {
        setDatasets(items);
        if (items[0]) {
          const detail = await api<LabelDataset>(
            `/labels/datasets/${items[0].id}`,
            'GET',
            undefined,
            controller.signal,
          );
          setDataset(detail);
          const first =
            detail.images.find((image) => !image.reviewed) ?? detail.images[0];
          setImageId(first?.id ?? '');
          setDraft(first ? annotation(first) : emptyAnnotation);
        }
      })
      .catch((reason: unknown) => {
        if (!controller.signal.aborted)
          setError(
            reason instanceof Error ? reason.message : '無法載入標註資料集',
          );
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });
    return () => controller.abort();
  }, []);

  useEffect(() => {
    onUnsavedChange?.(dirty);
  }, [dirty, onUnsavedChange]);
  useEffect(() => {
    if (!dirty && !busy) return;
    function beforeUnload(event: BeforeUnloadEvent) {
      event.preventDefault();
    }
    window.addEventListener('beforeunload', beforeUnload);
    return () => window.removeEventListener('beforeunload', beforeUnload);
  }, [dirty, busy]);

  function lock() {
    if (busyRef.current) return false;
    busyRef.current = true;
    setBusy(true);
    setError('');
    return true;
  }
  function unlock() {
    busyRef.current = false;
    setBusy(false);
  }
  function failed(reason: unknown) {
    setError(reason instanceof Error ? reason.message : '操作失敗，請重試');
  }
  function updateDataset(next: LabelDataset) {
    setDataset(next);
    setDatasets((items) =>
      items.some((item) => item.id === next.id)
        ? items.map((item) => (item.id === next.id ? next : item))
        : [next, ...items],
    );
  }
  function selectImage(image: LabelImage | undefined) {
    setImageId(image?.id ?? '');
    setDraft(image ? annotation(image) : emptyAnnotation);
    setSelectedBox(null);
  }
  function applyDataset(next: LabelDataset) {
    updateDataset(next);
    selectImage(next.images.find((image) => !image.reviewed) ?? next.images[0]);
    setActiveClass(0);
    setClassName('');
    setFilter(false);
  }
  async function save(value: Annotation = draft, advance = false) {
    if (!dataset || !current || !lock()) return false;
    try {
      const saved = await api<LabelImage>(
        `/labels/datasets/${dataset.id}/images/${current.id}`,
        'PUT',
        value,
      );
      const nextImages = dataset.images.map((image) =>
        image.id === saved.id ? saved : image,
      );
      updateDataset({
        ...dataset,
        images: nextImages,
        labeled_count: nextImages.filter((image) => image.reviewed).length,
      });
      setDraft(annotation(saved));
      setNotice('標註已保存');
      if (advance) {
        const remaining = nextImages.filter(
          (image) => !filter || !image.reviewed || image.id === saved.id,
        );
        const position = remaining.findIndex((image) => image.id === saved.id);
        const next =
          remaining[position + 1] ??
          remaining.find((image) => !image.reviewed && image.id !== saved.id);
        if (next) selectImage(next);
        else setNotice('標註已保存，已到最後一張');
      }
      return true;
    } catch (reason) {
      failed(reason);
      return false;
    } finally {
      unlock();
    }
  }
  async function navigate(next: LabelImage | undefined) {
    if (!next || next.id === imageId || busyRef.current) return;
    if (dirty && !(await save())) return;
    selectImage(next);
    setNotice('');
  }
  async function loadDataset(id: string) {
    if (id === dataset?.id || busyRef.current) return;
    if (dirty && !(await save())) return;
    if (!lock()) return;
    try {
      applyDataset(await api<LabelDataset>(`/labels/datasets/${id}`));
      setNotice('');
    } catch (reason) {
      failed(reason);
    } finally {
      unlock();
    }
  }
  async function createDataset(event: React.SyntheticEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!newName.trim() || !lock()) return;
    try {
      const next = await api<LabelDataset>('/labels/datasets', 'POST', {
        name: newName.trim(),
        mode: newMode,
        classes:
          newMode === 'classification'
            ? newClasses.map((name) => name.trim())
            : [],
      });
      applyDataset(next);
      setCreateOpen(false);
      setNewName('');
      setNotice('資料集已建立，可以上傳圖片');
    } catch (reason) {
      failed(reason);
    } finally {
      unlock();
    }
  }
  async function upload(files: FileList | null) {
    if (!dataset || !files?.length || busyRef.current) return;
    const selected = Array.from(files);
    // Reset after taking a copy so choosing the same files can retry a failed save.
    for (const input of [imageInput, folderInput, zipInput])
      if (input.current) input.current.value = '';
    if (dirty && !(await save())) return;
    if (!lock()) return;
    setImportingFiles(selected.length);
    setNotice('');
    try {
      const form = new FormData();
      for (const file of selected)
        form.append('files', file, file.webkitRelativePath || file.name);
      const next = await api<LabelUploadResult>(
        `/labels/datasets/${dataset.id}/images`,
        'POST',
        form,
      );
      updateDataset(next);
      const firstNew = next.images.find(
        (image) => !dataset.images.some((previous) => previous.id === image.id),
      );
      selectImage(
        firstNew ??
          next.images.find((image) => image.id === imageId) ??
          next.images[0],
      );
      setNotice(
        `已匯入 ${next.imported} 張圖片${next.warnings.length ? `。${next.warnings.join('；')}` : ''}`,
      );
    } catch (reason) {
      failed(reason);
    } finally {
      setImportingFiles(0);
      unlock();
      for (const input of [imageInput, folderInput, zipInput])
        if (input.current) input.current.value = '';
    }
  }
  async function addClass(event: React.SyntheticEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!dataset || !className.trim() || busyRef.current) return;
    const name = className.trim();
    if (dataset.classes.includes(name)) {
      setError('類別名稱已存在');
      return;
    }
    if (dirty && !(await save())) return;
    if (!lock()) return;
    try {
      const next = await api<LabelDataset>(
        `/labels/datasets/${dataset.id}`,
        'PUT',
        { classes: [...dataset.classes, name] },
      );
      updateDataset(next);
      setActiveClass(next.classes.length - 1);
      setClassName('');
      setNotice('類別已新增');
    } catch (reason) {
      failed(reason);
    } finally {
      unlock();
    }
  }
  function updateBoxes(boxes: LabelBox[]) {
    setDraft({ boxes, label: null, reviewed: boxes.length > 0 });
    setNotice('');
  }
  function addBox(next: LabelBox) {
    setSelectedBox(draft.boxes.length);
    updateBoxes([...draft.boxes, next]);
  }
  function editBox(next: LabelBox) {
    updateBoxes(
      draft.boxes.map((item, i) => (i === selectedBox ? next : item)),
    );
  }
  function coordinate(field: 'x' | 'y' | 'w' | 'h', raw: string) {
    if (!box || raw === '' || !Number.isFinite(Number(raw))) return;
    const next = {
      ...box,
      [field]: Math.max(
        field === 'w' || field === 'h' ? 0.0001 : 0,
        Math.min(1, Number(raw) / 100),
      ),
    };
    if (field === 'x') next.x = Math.min(next.x, 1 - next.w);
    if (field === 'y') next.y = Math.min(next.y, 1 - next.h);
    if (field === 'w') next.w = Math.min(next.w, 1 - next.x);
    if (field === 'h') next.h = Math.min(next.h, 1 - next.y);
    editBox(next);
  }
  async function download() {
    if (!dataset || busyRef.current) return;
    if (dirty && !(await save())) return;
    if (!lock()) return;
    try {
      const response = await fetch(`/api/labels/datasets/${dataset.id}/export`);
      if (!response.ok) {
        const detail = (await response.json()) as { detail?: string };
        throw new Error(detail.detail ?? '下載失敗');
      }
      const url = URL.createObjectURL(await response.blob());
      const link = document.createElement('a');
      link.href = url;
      link.download = `${dataset.name.replace(/[<>:"/\\|?*]/g, '_')}-${dataset.mode === 'detection' ? 'yolo' : dataset.mode === 'classification' ? 'classes' : 'normal-anomaly'}.zip`;
      link.click();
      window.setTimeout(() => URL.revokeObjectURL(url), 30000);
      setNotice('已下載標註檔案（不含圖片）');
    } catch (reason) {
      failed(reason);
    } finally {
      unlock();
    }
  }
  async function deleteItem() {
    if (!dataset || !remove || !lock()) return;
    try {
      const path = `/labels/datasets/${dataset.id}${remove === 'image' && current ? `/images/${current.id}` : ''}`;
      await api<unknown>(path, 'DELETE');
      if (remove === 'image') {
        const next = await api<LabelDataset>(`/labels/datasets/${dataset.id}`);
        updateDataset(next);
        selectImage(
          next.images[Math.min(Math.max(0, index), next.images.length - 1)],
        );
      } else {
        const remaining = datasets.filter((item) => item.id !== dataset.id);
        setDatasets(remaining);
        setDataset(null);
        selectImage(undefined);
        if (remaining[0])
          applyDataset(
            await api<LabelDataset>(`/labels/datasets/${remaining[0].id}`),
          );
      }
      setRemove(null);
      setNotice('已刪除');
    } catch (reason) {
      failed(reason);
    } finally {
      unlock();
    }
  }

  return (
    <section className="label-workbench" aria-label="Label 標註工作台">
      <header className="label-heading">
        <div>
          <h1>
            <Tag size={22} />
            Label 資料標註
          </h1>
        </div>
        <Button
          variant="outline"
          disabled={busy || loading}
          onClick={async () => {
            if (dirty && !(await save())) return;
            setError('');
            setCreateOpen(true);
          }}
        >
          <Plus />
          新增資料集
        </Button>
      </header>
      {error && !createOpen && !remove && (
        <div className="label-feedback error" role="alert">
          <AlertCircle size={17} />
          <span>{error}</span>
          <Button
            variant="ghost"
            aria-label="關閉標註錯誤"
            onClick={() => setError('')}
          >
            <X />
          </Button>
        </div>
      )}
      {notice && (
        <output className="label-feedback">
          <Check size={16} />
          <span>{notice}</span>
        </output>
      )}
      {loading ? (
        <output className="label-empty">正在載入資料集…</output>
      ) : !dataset ? (
        <div className="label-empty label-first-use">
          <Tag size={38} />
          <h2>建立第一個標註資料集</h2>
          <Button
            onClick={() => {
              setError('');
              setCreateOpen(true);
            }}
          >
            <Plus />
            新增資料集
          </Button>
        </div>
      ) : (
        <div className="label-layout" aria-busy={busy}>
          <aside className="label-library" aria-label="標註資料集圖片">
            <div className="label-library-top">
              <label htmlFor="label-dataset-choice">
                資料集
                <Choice
                  id="label-dataset-choice"
                  value={dataset.id}
                  onChange={(id) => void loadDataset(id)}
                  options={datasets.map((item) => ({
                    value: item.id,
                    label: item.name,
                  }))}
                  label="標註資料集"
                  disabled={busy}
                />
              </label>
              <div className="label-progress">
                <span>{modeNames[dataset.mode]}</span>
                <strong>
                  {dataset.labeled_count} / {dataset.image_count} 已標註
                </strong>
              </div>
              <progress
                value={dataset.labeled_count}
                max={Math.max(1, dataset.image_count)}
                aria-label="資料集標註進度"
              />
              <div className="label-upload-actions">
                <Button
                  variant="outline"
                  disabled={busy}
                  onClick={() => imageInput.current?.click()}
                >
                  <ImagePlus />
                  圖片
                </Button>
                <Button
                  variant="outline"
                  disabled={busy}
                  onClick={() => folderInput.current?.click()}
                >
                  <FolderUp />
                  資料夾
                </Button>
                <Button
                  variant="outline"
                  disabled={busy}
                  onClick={() => zipInput.current?.click()}
                >
                  ZIP
                </Button>
              </div>
              <input
                ref={imageInput}
                hidden
                type="file"
                accept="image/png,image/jpeg,image/bmp,image/webp,image/tiff"
                multiple
                aria-label="上傳標註圖片"
                onChange={(event) => void upload(event.target.files)}
              />
              <input
                ref={folderInput}
                hidden
                type="file"
                multiple
                {...{ webkitdirectory: '' }}
                aria-label="上傳標註資料夾"
                onChange={(event) => void upload(event.target.files)}
              />
              <input
                ref={zipInput}
                hidden
                type="file"
                accept=".zip"
                multiple
                aria-label="上傳標註 ZIP 資料集"
                onChange={(event) => void upload(event.target.files)}
              />
              <label className="label-filter">
                <input
                  type="checkbox"
                  checked={filter}
                  disabled={busy}
                  onChange={(event) => setFilter(event.target.checked)}
                />
                只看未標註
              </label>
              {importingFiles > 0 && (
                <output className="label-import-progress">
                  <span>正在載入 {importingFiles} 個檔案…</span>
                  <progress
                    className="label-import-track"
                    aria-label="資料集載入進度"
                    aria-valuetext="正在上傳與處理圖片"
                  />
                </output>
              )}
            </div>
            <div className="label-image-list">
              {images.map((image, i) => (
                <button
                  key={image.id}
                  className={`label-image-item${image.id === imageId ? ' active' : ''}`}
                  aria-current={image.id === imageId ? 'true' : undefined}
                  disabled={busy}
                  onClick={() => void navigate(image)}
                >
                  {/* eslint-disable-next-line next/no-img-element -- Local thumbnails do not use a remote image optimizer. */}
                  <img src={image.url} alt="" loading="lazy" />
                  <span>
                    <strong>{image.name}</strong>
                    <small>
                      {image.id === imageId && dirty
                        ? '尚未保存'
                        : imageStatus(image, dataset.classes)}
                    </small>
                  </span>
                  <span className="label-image-number">{i + 1}</span>
                </button>
              ))}
              {!images.length && (
                <p className="label-list-empty">
                  {dataset.image_count
                    ? '所有圖片都已標註'
                    : '上傳圖片開始標註'}
                </p>
              )}
            </div>
            <div className="label-library-footer">
              <Button
                variant="outline"
                disabled={busy || (!dataset.labeled_count && !draft.reviewed)}
                onClick={() => void download()}
              >
                <Download />
                下載標註檔案
              </Button>
              <small>
                {dataset.mode === 'detection'
                  ? 'YOLO TXT 與類別資訊，不含圖片'
                  : dataset.mode === 'classification'
                    ? 'CSV：原圖片路徑與分類類別，不含圖片'
                    : 'CSV：原圖片路徑與正常／異常標籤'}
              </small>
              <Button
                variant="ghost"
                disabled={busy}
                onClick={() => {
                  setError('');
                  setRemove('dataset');
                }}
              >
                <Trash2 />
                刪除資料集
              </Button>
            </div>
          </aside>
          <main className="label-viewer">
            {current ? (
              <>
                <div className="label-current-heading">
                  <strong title={current.name}>{current.name}</strong>
                  <output>
                    {busy
                      ? '處理中…'
                      : dirty
                        ? '尚未保存'
                        : imageStatus(current, dataset.classes)}
                  </output>
                </div>
                <LabelBoxEditor
                  key={current.id}
                  image={current}
                  boxes={draft.boxes}
                  classes={dataset.classes}
                  activeClass={activeClass}
                  selected={selectedBox}
                  disabled={busy}
                  detection={dataset.mode === 'detection'}
                  onDraw={addBox}
                  onEdit={(index, next) =>
                    updateBoxes(
                      draft.boxes.map((item, i) => (i === index ? next : item)),
                    )
                  }
                  onSelect={setSelectedBox}
                />
                <div className="label-navigation">
                  <Button
                    variant="outline"
                    disabled={busy || index <= 0}
                    onClick={() => void navigate(images[index - 1])}
                  >
                    <ChevronLeft />
                    上一張
                  </Button>
                  <span>
                    {index + 1} / {images.length}
                  </span>
                  <Button
                    variant="outline"
                    disabled={busy || index >= images.length - 1}
                    onClick={() => void navigate(images[index + 1])}
                  >
                    下一張
                    <ChevronRight />
                  </Button>
                </div>
              </>
            ) : (
              <div className="label-empty">
                <ImagePlus size={36} />
                <p>上傳圖片或資料集開始標註</p>
                <Button
                  disabled={busy}
                  onClick={() => imageInput.current?.click()}
                >
                  上傳圖片
                </Button>
              </div>
            )}
          </main>
          <aside className="label-inspector" aria-label="標註操作">
            {dataset.mode === 'detection' ? (
              <>
                <div className="label-control-section">
                  <h2>物件類別</h2>
                  {dataset.classes.length > 0 && (
                    <Choice
                      value={String(activeClass)}
                      onChange={(value) => setActiveClass(Number(value))}
                      options={dataset.classes.map((name, i) => ({
                        value: String(i),
                        label: `${i} · ${name}`,
                      }))}
                      label="框選物件類別"
                      disabled={busy}
                    />
                  )}
                  <form
                    className="label-add-class"
                    onSubmit={(event) => void addClass(event)}
                  >
                    <input
                      aria-label="新增物件類別名稱"
                      placeholder="新增類別名稱"
                      value={className}
                      maxLength={100}
                      disabled={busy}
                      onChange={(event) => setClassName(event.target.value)}
                    />
                    <Button
                      variant="outline"
                      type="submit"
                      aria-label="新增物件類別"
                      disabled={busy || !className.trim()}
                    >
                      <Plus />
                    </Button>
                  </form>
                </div>
                <div className="label-control-section">
                  <div className="label-section-heading">
                    <h2>
                      標註框 <span>{draft.boxes.length}</span>
                    </h2>
                    <Button
                      variant="outline"
                      disabled={busy || !current || !dataset.classes.length}
                      onClick={() =>
                        addBox({
                          class_id: activeClass,
                          x: 0.25,
                          y: 0.25,
                          w: 0.5,
                          h: 0.5,
                        })
                      }
                    >
                      <Plus />
                      新增框
                    </Button>
                  </div>
                  <div className="label-box-list">
                    {draft.boxes.map((item, i) => (
                      <div
                        key={i}
                        className={
                          selectedBox === i
                            ? 'label-box-row selected'
                            : 'label-box-row'
                        }
                      >
                        <button
                          disabled={busy}
                          onClick={() => setSelectedBox(i)}
                        >
                          {i + 1} · {dataset.classes[item.class_id]}
                        </button>
                        <Button
                          variant="ghost"
                          disabled={busy}
                          aria-label={`刪除標註框 ${i + 1}`}
                          onClick={() => {
                            updateBoxes(draft.boxes.filter((_, n) => n !== i));
                            setSelectedBox(null);
                          }}
                        >
                          <Trash2 />
                        </Button>
                      </div>
                    ))}
                  </div>
                  {!draft.boxes.length && (
                    <p className="label-muted">
                      {current?.reviewed ? '這張圖片沒有物件' : '尚未框選物件'}
                    </p>
                  )}
                  {box && (
                    <div className="label-box-fields">
                      <label htmlFor="label-box-class-choice">
                        框 {selectedBox! + 1} 的類別
                        <Choice
                          id="label-box-class-choice"
                          value={String(box.class_id)}
                          onChange={(value) =>
                            editBox({ ...box, class_id: Number(value) })
                          }
                          options={dataset.classes.map((name, i) => ({
                            value: String(i),
                            label: name,
                          }))}
                          label="選取框的類別"
                          disabled={busy}
                        />
                      </label>
                      <div className="label-coordinate-grid">
                        {(
                          [
                            ['x', '左 X'],
                            ['y', '上 Y'],
                            ['w', '寬 W'],
                            ['h', '高 H'],
                          ] as const
                        ).map(([field, name]) => (
                          <label key={field}>
                            {name} (%)
                            <input
                              type="number"
                              min={field === 'w' || field === 'h' ? 0.01 : 0}
                              max={100}
                              step={0.1}
                              value={Number((box[field] * 100).toFixed(3))}
                              disabled={busy}
                              onChange={(event) =>
                                coordinate(field, event.target.value)
                              }
                            />
                          </label>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
                <div className="label-save-actions">
                  <Button
                    disabled={
                      busy ||
                      !current ||
                      (!draft.reviewed && !draft.boxes.length)
                    }
                    onClick={() =>
                      void save({ ...draft, reviewed: true }, true)
                    }
                  >
                    <Save />
                    保存並下一張
                  </Button>
                  <Button
                    variant="outline"
                    disabled={busy || !current || !dirty}
                    onClick={() => void save()}
                  >
                    <Save />
                    保存
                  </Button>
                  <Button
                    variant="outline"
                    disabled={busy || !current}
                    onClick={() =>
                      void save(
                        { boxes: [], label: null, reviewed: true },
                        true,
                      )
                    }
                  >
                    <SquareDashed />
                    標記無物件
                  </Button>
                </div>
              </>
            ) : dataset.mode === 'classification' ? (
              <div className="label-control-section label-classification-controls">
                <h2>
                  圖片類別 <span>{dataset.classes.length} 類</span>
                </h2>
                <p className="label-muted">點選類別即保存，並切換下一張。</p>
                <fieldset className="label-class-buttons" aria-label="快速分類">
                  {dataset.classes.map((name, classId) => (
                    <Button
                      key={classId}
                      variant="outline"
                      aria-pressed={draft.class_id === classId}
                      disabled={busy || !current}
                      onClick={() =>
                        void save(
                          {
                            boxes: [],
                            label: null,
                            class_id: classId,
                            reviewed: true,
                          },
                          true,
                        )
                      }
                    >
                      <Tag />
                      <span>{name}</span>
                    </Button>
                  ))}
                </fieldset>
                <form
                  className="label-add-class"
                  onSubmit={(event) => void addClass(event)}
                >
                  <input
                    aria-label="新增影像分類類別名稱"
                    placeholder="新增類別名稱"
                    value={className}
                    maxLength={100}
                    disabled={busy || dataset.classes.length >= 256}
                    onChange={(event) => setClassName(event.target.value)}
                  />
                  <Button
                    variant="outline"
                    type="submit"
                    aria-label="新增影像分類類別"
                    disabled={
                      busy || !className.trim() || dataset.classes.length >= 256
                    }
                  >
                    <Plus />
                  </Button>
                </form>
                {current?.reviewed && (
                  <p className="label-current-status">
                    目前類別：{imageStatus(current, dataset.classes)}
                  </p>
                )}
              </div>
            ) : (
              <div className="label-control-section label-binary-controls">
                <h2>這張圖片是？</h2>
                <p className="label-muted">選擇後會保存，並切換下一張。</p>
                <Button
                  className="label-normal"
                  disabled={busy || !current}
                  onClick={() =>
                    void save(
                      { boxes: [], label: 'normal', reviewed: true },
                      true,
                    )
                  }
                >
                  <Check />
                  正常
                </Button>
                <Button
                  className="label-anomaly"
                  variant="outline"
                  disabled={busy || !current}
                  onClick={() =>
                    void save(
                      { boxes: [], label: 'anomaly', reviewed: true },
                      true,
                    )
                  }
                >
                  <AlertCircle />
                  異常
                </Button>
                {current?.label && (
                  <p className="label-current-status">
                    目前標註：{imageStatus(current, dataset.classes)}
                  </p>
                )}
              </div>
            )}
            {current && (
              <div className="label-inspector-footer">
                <Button
                  variant="ghost"
                  disabled={busy || !current.reviewed}
                  onClick={() => void save(emptyAnnotation)}
                >
                  改為未標註
                </Button>
                <Button
                  variant="ghost"
                  disabled={busy}
                  onClick={() => {
                    setError('');
                    setRemove('image');
                  }}
                >
                  <Trash2 />
                  刪除圖片
                </Button>
              </div>
            )}
          </aside>
        </div>
      )}
      <Dialog
        open={createOpen}
        onOpenChange={(open) => {
          if (!busy) setCreateOpen(open);
        }}
      >
        <DialogContent className="label-dialog">
          <DialogHeader>
            <DialogTitle>新增標註資料集</DialogTitle>
            <DialogDescription>
              選擇標註方式，圖片會保存在這個獨立資料集中。
            </DialogDescription>
          </DialogHeader>
          {error && (
            <p className="label-dialog-error" role="alert">
              {error}
            </p>
          )}
          <form onSubmit={(event) => void createDataset(event)}>
            <label>
              資料集名稱
              <input
                required
                maxLength={100}
                value={newName}
                disabled={busy}
                onChange={(event) => setNewName(event.target.value)}
                placeholder="輸入資料集名稱"
              />
            </label>
            <label htmlFor="label-mode-choice">
              標註方式
              <Choice
                id="label-mode-choice"
                value={newMode}
                onChange={(value) => setNewMode(value as LabelMode)}
                options={[
                  { value: 'detection', label: '物件偵測 · 框選物件 / YOLO' },
                  { value: 'classification', label: '影像分類 · 自訂多個類別' },
                  { value: 'binary', label: '正常／異常 · 品質標註' },
                ]}
                label="標註方式"
                disabled={busy}
              />
            </label>
            {newMode === 'classification' && (
              <fieldset className="label-class-setup">
                <legend>分類類別</legend>
                <label>
                  類別數量
                  <input
                    type="number"
                    min={1}
                    max={256}
                    step={1}
                    value={newClasses.length}
                    disabled={busy}
                    onChange={(event) => {
                      const count = Number(event.target.value);
                      if (
                        Number.isInteger(count) &&
                        count >= 1 &&
                        count <= 256
                      ) {
                        setNewClasses((names) =>
                          Array.from(
                            { length: count },
                            (_, index) => names[index] ?? `類別 ${index + 1}`,
                          ),
                        );
                      }
                    }}
                  />
                </label>
                <div className="label-class-name-fields">
                  {newClasses.map((name, index) => (
                    <label key={index}>
                      類別 {index + 1} 名稱
                      <input
                        required
                        maxLength={100}
                        value={name}
                        disabled={busy}
                        onChange={(event) =>
                          setNewClasses((names) =>
                            names.map((value, i) =>
                              i === index ? event.target.value : value,
                            ),
                          )
                        }
                      />
                    </label>
                  ))}
                </div>
                <p className="label-muted">
                  每個類別會成為一個快速分類按鈕，下載時匯出圖片與類別的 CSV
                  對照表。
                </p>
              </fieldset>
            )}
            <DialogFooter>
              <Button
                type="button"
                variant="outline"
                disabled={busy}
                onClick={() => setCreateOpen(false)}
              >
                取消
              </Button>
              <Button
                type="submit"
                disabled={
                  busy ||
                  !newName.trim() ||
                  (newMode === 'classification' &&
                    (newClasses.some((name) => !name.trim()) ||
                      new Set(
                        newClasses.map((name) => name.trim().toLowerCase()),
                      ).size !== newClasses.length))
                }
              >
                建立資料集
              </Button>
            </DialogFooter>
          </form>
        </DialogContent>
      </Dialog>
      <Dialog
        open={remove !== null}
        onOpenChange={(open) => {
          if (!open && !busy) setRemove(null);
        }}
      >
        <DialogContent className="label-dialog">
          <DialogHeader>
            <DialogTitle>
              {remove === 'dataset' ? '刪除標註資料集？' : '刪除這張圖片？'}
            </DialogTitle>
            <DialogDescription>
              {remove === 'dataset'
                ? `「${dataset?.name ?? ''}」的圖片與標註將永久刪除。`
                : `「${current?.name ?? ''}」與其標註將永久刪除。`}
            </DialogDescription>
          </DialogHeader>
          {error && (
            <p className="label-dialog-error" role="alert">
              {error}
            </p>
          )}
          <DialogFooter>
            <Button
              variant="outline"
              disabled={busy}
              onClick={() => setRemove(null)}
            >
              取消
            </Button>
            <Button
              variant="destructive"
              disabled={busy}
              onClick={() => void deleteItem()}
            >
              <Trash2 />
              確認刪除
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </section>
  );
}
