'use client';
/* eslint-disable next/no-img-element -- Local dataset images must retain their original URLs. */
import { useState, type SyntheticEvent } from 'react';
import { Maximize2, Trash2, Upload } from 'lucide-react';
import {
  Dialog,
  DialogTrigger,
  DialogContent,
  DialogTitle,
} from '@/components/ui/dialog';
import StudioButton from '@/components/studio-button';
import { Choice } from '@/components/inspection-controls';
import RegionEditor from '@/components/region-editor';
import FlowImagePicker from '@/components/flow-image-picker';
import { reconcileImageSets } from '@/lib/training-flow';
import { inferenceSelection } from '@/lib/inference-selection';
import { nodeImages } from '@/lib/node-images';
import ResizableWorkspace, {
  PanelResizeHandle,
} from '@/components/resizable-workspace';
import {
  labels,
  type InspectNode,
  type Project,
  type Asset,
  type ImageSource,
  type Rect,
  type Kind,
} from '@/lib/inspection';

type ProjectChanges = Partial<
  Pick<Project, 'golden_id' | 'roi' | 'template_roi' | 'image_sets'>
>;
export type NodeOperationChanges = {
  project: ProjectChanges;
  data: InspectNode['data'];
  selectedImage: string;
};
// Outcome of the latest upload; ids grow with every upload.
export type UploadResult = { id: number; message: string; error: string };
type Props = {
  project: Project;
  node: InspectNode;
  selectedImage: string;
  inferenceSources?: ImageSource[];
  disabled: boolean;
  uploadProgress: string;
  uploadResult?: UploadResult | null;
  modelMessage?: string;
  onUpload: () => void;
  onFolder: () => void;
  onRemove: (asset: Asset) => void;
  onRemoveAll: (assets: Asset[]) => void;
  onApply: (changes: NodeOperationChanges) => Promise<void>;
  // Optional controlled state, so an Agent handoff can open the dialog and
  // point at the real upload button. Uncontrolled when `open` is omitted.
  open?: boolean;
  onOpenChange?: (open: boolean) => void;
  // Your own pointer, key or input inside the open dialog: from then on it
  // holds your edits, even if an Agent handoff opened it.
  onInteract?: () => void;
};

const taskNames: Partial<Record<Kind, string>> = {
  input: '管理檢測圖片',
  reference: '選擇參考圖',
  crop: '框選 ROI',
  align: '框選模板',
  patchcore: '模型設定',
  train_input: '管理訓練圖片',
  preprocess: '前處理設定',
  image_adjust: '調整亮度與對比',
  denoise: '降噪設定',
  grayscale: '灰階設定',
  clahe: '局部對比設定',
  pixel_compare: '比對設定',
  detector: '模型設定',
  classifier: '模型設定',
  detection_filter: '篩選設定',
  detection_decision: '判定規則',
  classification_decision: '判定規則',
  augment_flip: '設定翻轉擴增',
  augment_rotate: '設定旋轉擴增',
  augment_color: '設定亮度／對比擴增',
  augment_mosaic: '設定 Mosaic 擴增',
  augment_mixup: '設定 MixUp 擴增',
  augment_cutmix: '設定 CutMix 擴增',
  augment_hsv: '設定 HSV 擴增',
};

type ImageOperationField = {
  key:
    | 'augment_probability'
    | 'hsv_h'
    | 'hsv_s'
    | 'hsv_v'
    | 'augment_brightness'
    | 'augment_contrast'
    | 'brightness'
    | 'contrast'
    | 'blur_kernel'
    | 'clip_limit'
    | 'tile_grid_size';
  label: string;
  defaultValue: number;
  min: number;
  max: number;
  step: number | 'any';
  hint: string;
};

const imageOperationFields: Partial<Record<Kind, ImageOperationField[]>> = {
  augment_hsv: [
    {
      key: 'hsv_h',
      label: '色相變動強度',
      defaultValue: 0.015,
      min: 0,
      max: 1,
      step: 'any',
      hint: '0 不改變色相；適合從小幅度開始。',
    },
    {
      key: 'hsv_s',
      label: '飽和度變動強度',
      defaultValue: 0.4,
      min: 0,
      max: 1,
      step: 'any',
      hint: '控制色彩濃淡的隨機變化範圍；0 不改變。',
    },
    {
      key: 'hsv_v',
      label: '明度變動強度',
      defaultValue: 0.2,
      min: 0,
      max: 1,
      step: 'any',
      hint: '控制影像明暗的隨機變化範圍；0 不改變。',
    },
  ],
  augment_color: [
    {
      key: 'augment_brightness',
      label: '隨機亮度偏移範圍（±）',
      defaultValue: 20,
      min: 0,
      max: 100,
      step: 1,
      hint: '例如 20 表示在 -20 到 +20 像素亮度之間隨機調整。',
    },
    {
      key: 'augment_contrast',
      label: '隨機對比變動範圍（±）',
      defaultValue: 0.2,
      min: 0,
      max: 0.9,
      step: 0.05,
      hint: '例如 0.2 表示對比倍率在 0.8 到 1.2 之間隨機變化。',
    },
  ],
  image_adjust: [
    {
      key: 'brightness',
      label: '亮度偏移',
      defaultValue: 0,
      min: -100,
      max: 100,
      step: 1,
      hint: '0 保持原亮度；負值變暗，正值變亮。',
    },
    {
      key: 'contrast',
      label: '對比倍率',
      defaultValue: 1,
      min: 0.1,
      max: 3,
      step: 'any',
      hint: '1 保持原對比；較高數值會拉大明暗差異。',
    },
  ],
  denoise: [
    {
      key: 'blur_kernel',
      label: '高斯模糊範圍（px）',
      defaultValue: 3,
      min: 1,
      max: 15,
      step: 2,
      hint: '使用 1–15 的奇數；1 不模糊。範圍越大，細小紋理越容易消失。',
    },
  ],
  clahe: [
    {
      key: 'clip_limit',
      label: '對比限制',
      defaultValue: 2,
      min: 0.1,
      max: 10,
      step: 'any',
      hint: '較高數值會增強細節，也可能放大雜訊。',
    },
    {
      key: 'tile_grid_size',
      label: '分區數量（每邊）',
      defaultValue: 8,
      min: 2,
      max: 16,
      step: 1,
      hint: '8 表示分成 8 × 8 區，分別調整局部對比。',
    },
  ],
};

export default function NodeOperationDialog(props: Props) {
  const [localOpen, setLocalOpen] = useState(false);
  const [saving, setSaving] = useState(false);
  const open = props.open ?? localOpen;
  const setOpen = (value: boolean) => {
    if (props.open === undefined) setLocalOpen(value);
    props.onOpenChange?.(value);
  };
  // Trusted events only: the Agent's cursor never dispatches real input.
  const interact = (event: SyntheticEvent) => {
    if (event.isTrusted) props.onInteract?.();
  };
  const { node, project } = props;
  const supervisedInput =
    node.data.kind === 'train_input' && project.method !== 'patchcore';
  const inference = inferenceSelection(
    nodeImages(project, 'test'),
    props.inferenceSources || [],
    props.selectedImage,
    project.image_sets.test,
    project.golden_id,
  );
  const summary =
    node.data.kind === 'crop'
      ? `目前 ROI：${Math.round(project.roi.w * 100)}% × ${Math.round(project.roi.h * 100)}%`
      : node.data.kind === 'align'
        ? project.template_roi
          ? '已設定定位模板'
          : '尚未框選定位模板'
        : ['input', 'train_input'].includes(node.data.kind)
          ? node.data.kind === 'train_input'
            ? `訓練圖片：${nodeImages(project, 'train').length} 張`
            : `已選 ${inference.imageIds.length} 張圖片`
          : node.data.kind === 'reference'
            ? `參考圖：${project.images.find((i) => i.id === project.golden_id)?.name || '尚未選擇'}`
            : null;
  if (supervisedInput) return null;
  return (
    <Dialog
      open={open}
      onOpenChange={(value) => {
        if (!saving) setOpen(value);
      }}
    >
      <DialogTrigger
        render={
          <StudioButton
            className="primary full"
            disabled={props.disabled}
            data-agent-anchor="node-dialog.open"
          />
        }
      >
        <Maximize2 size={16} />
        {taskNames[node.data.kind] || '開啟節點操作'}
      </DialogTrigger>
      {summary && <p className="muted operation-summary">{summary}</p>}
      <DialogContent
        className={`node-operation-dialog ${['crop', 'align', 'input', 'train_input'].includes(node.data.kind) ? 'operation-wide' : ''}`}
        showCloseButton={!saving}
        onPointerDownCapture={interact}
        onKeyDownCapture={interact}
        onInputCapture={interact}
      >
        <DialogTitle>{labels[node.data.kind]}</DialogTitle>
        {open && (
          <OperationForm
            {...props}
            saving={saving}
            setSaving={setSaving}
            close={() => setOpen(false)}
          />
        )}
      </DialogContent>
    </Dialog>
  );
}

function OperationForm({
  project,
  node,
  selectedImage,
  inferenceSources,
  disabled,
  uploadProgress,
  uploadResult,
  modelMessage,
  onUpload,
  onFolder,
  onRemove,
  onRemoveAll,
  onApply,
  saving,
  setSaving,
  close,
}: Props & {
  saving: boolean;
  setSaving: (value: boolean) => void;
  close: () => void;
}) {
  const kind = node.data.kind;
  const spatial = kind === 'crop' || kind === 'align';
  const usesGolden = kind === 'reference' || kind === 'align';
  const previewImages = nodeImages(
    project,
    project.mode === 'train' ? 'train' : 'test',
  ).filter((image) => image.id !== project.golden_id);
  const [data, setData] = useState(() => ({ ...node.data }));
  const [initialSets, setInitialSets] = useState(project.image_sets);
  const [draftSets, setImageSets] = useState(project.image_sets);
  const imageSets = reconcileImageSets(
    initialSets,
    draftSets,
    project.image_sets,
    project.images.map((i) => i.id),
  );
  const [goldenId, setGoldenId] = useState(project.golden_id || '');
  const [imageId, setImageId] = useState(
    spatial
      ? previewImages.some((image) => image.id === selectedImage)
        ? selectedImage
        : previewImages[0]?.id || ''
      : selectedImage,
  );
  const [rect, setRect] = useState<Rect | null>(
    kind === 'align' ? project.template_roi : project.roi,
  );
  const [classes, setClasses] = useState((data.class_names || []).join(', '));
  const [normalClasses, setNormalClasses] = useState(
    (data.normal_classes || ['OK', 'normal']).join(', '),
  );
  const [error, setError] = useState('');
  // Uploads made while this dialog is open report here too: the page notices
  // sit behind its backdrop.
  const [uploadsBefore] = useState(uploadResult?.id ?? 0);
  const upload =
    uploadResult && uploadResult.id > uploadsBefore ? uploadResult : null;
  const uploadOutcome = upload && (
    <>
      {upload.error && (
        <p role="alert" className="operation-error">
          {upload.error}
        </p>
      )}
      {upload.message && <output aria-live="polite">{upload.message}</output>}
    </>
  );
  const inferenceInput = kind === 'input' && project.mode === 'inference';
  const inference = inferenceSelection(
    nodeImages(project, 'test'),
    inferenceSources || [],
    imageId,
    imageSets.test,
    project.golden_id,
  );
  const galleryImages =
    kind === 'train_input'
      ? nodeImages(project, 'train')
      : inferenceInput
        ? inference.images
        : previewImages;
  const inputImageId = inferenceInput
    ? inference.imageId
    : kind === 'train_input' && !galleryImages.some((i) => i.id === imageId)
      ? galleryImages[0]?.id || ''
      : imageId;
  const eligibleInputIds = new Set(inference.images.map((image) => image.id));
  const image = project.images.find(
    (i) => i.id === (usesGolden ? goldenId : inputImageId),
  );
  const references = project.images;
  const locked = saving || disabled;
  const px =
    image && rect
      ? {
          x: Math.floor(rect.x * image.width),
          y: Math.floor(rect.y * image.height),
          w:
            Math.round((rect.x + rect.w) * image.width) -
            Math.floor(rect.x * image.width),
          h:
            Math.round((rect.y + rect.h) * image.height) -
            Math.floor(rect.y * image.height),
        }
      : null;
  const validRegion = !spatial || !!(image && px && px.w >= 2 && px.h >= 2);

  function updatePixel(key: keyof Rect, value: number) {
    if (!image || !Number.isFinite(value)) return;
    const next = {
      ...(px || { x: 0, y: 0, w: image.width, h: image.height }),
      [key]: Math.round(value),
    };
    next.x = Math.max(0, Math.min(image.width - 2, next.x));
    next.y = Math.max(0, Math.min(image.height - 2, next.y));
    next.w = Math.max(2, Math.min(image.width - next.x, next.w));
    next.h = Math.max(2, Math.min(image.height - next.y, next.h));
    setRect({
      x: next.x / image.width,
      y: next.y / image.height,
      w: next.w / image.width,
      h: next.h / image.height,
    });
  }
  async function apply() {
    if (locked || !validRegion) return;
    setError('');
    setSaving(true);
    const patch: ProjectChanges = {};
    if (kind === 'train_input' || kind === 'input')
      patch.image_sets = inferenceInput
        ? { ...imageSets, test: inference.imageIds }
        : imageSets;
    if (usesGolden)
      patch.golden_id = project.images.some((asset) => asset.id === goldenId)
        ? goldenId
        : null;
    if (kind === 'crop' && rect) patch.roi = rect;
    if (kind === 'align' && rect) patch.template_roi = rect;
    const nextData = { ...data };
    if (kind.startsWith('augment_')) nextData.augment_probability ??= 0.15;
    for (const field of imageOperationFields[kind] || [])
      nextData[field.key] ??= field.defaultValue;
    if (kind === 'detection_filter')
      nextData.class_names = classes
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean);
    if (kind === 'classification_decision')
      nextData.normal_classes = normalClasses
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean);
    try {
      await onApply({
        project: patch,
        data: nextData,
        selectedImage: project.images.some(
          (i) =>
            i.id ===
            (['input', 'train_input'].includes(kind)
              ? inputImageId
              : selectedImage),
        )
          ? ['input', 'train_input'].includes(kind)
            ? inputImageId
            : selectedImage
          : '',
      });
      close();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setSaving(false);
    }
  }
  const referencePicker = (
    <label htmlFor="operation-golden-image">
      正常參考圖（Golden）
      <Choice
        id="operation-golden-image"
        label="正常參考圖"
        value={goldenId}
        disabled={locked}
        onChange={setGoldenId}
        options={[
          { value: '', label: '請選擇正常參考圖' },
          ...references.map((i) => ({ value: i.id, label: i.name })),
        ]}
      />
    </label>
  );

  return (
    <form
      className="node-operation-form"
      onSubmit={(e) => {
        e.preventDefault();
        void apply();
      }}
    >
      {error && (
        <p role="alert" className="operation-error">
          {error}
        </p>
      )}
      {spatial ? (
        <ResizableWorkspace className="operation-region-layout">
          <section className="operation-canvas" aria-label="區域框選工作區">
            {kind === 'align' ? (
              referencePicker
            ) : (
              <label htmlFor="operation-preview-image">
                框選用圖片
                <Choice
                  id="operation-preview-image"
                  label="框選用圖片"
                  value={imageId}
                  disabled={locked}
                  onChange={setImageId}
                  options={[
                    { value: '', label: '請選擇待測圖片' },
                    ...previewImages.map((i) => ({
                      value: i.id,
                      label: i.name,
                    })),
                  ]}
                />
              </label>
            )}
            {project.mode === 'train' && project.method !== 'patchcore' && (
              <>
                <StudioButton
                  type="button"
                  className="secondary"
                  disabled={locked}
                  onClick={onUpload}
                >
                  <Upload size={16} />
                  上傳框選用圖片
                </StudioButton>
                {uploadProgress && (
                  <output aria-live="polite">{uploadProgress}</output>
                )}
                {uploadOutcome}
              </>
            )}
            {image ? (
              <fieldset disabled={locked} className="operation-editor">
                <RegionEditor
                  key={image.id}
                  asset={image}
                  mode={kind === 'align' ? 'template' : 'roi'}
                  rect={rect}
                  onDraw={(r) => {
                    if (!locked) setRect(r);
                  }}
                />
              </fieldset>
            ) : (
              <div className="operation-empty">
                {kind === 'align' ? '尚無正常參考圖片' : '尚無可框選圖片'}
              </div>
            )}
          </section>
          <aside className="operation-region-settings">
            <PanelResizeHandle side="right" label="區域設定" />
            <h3>{kind === 'align' ? '定位模板' : '檢查 ROI'}</h3>
            <div className="operation-coordinates">
              {(['x', 'y', 'w', 'h'] as const).map((key) => (
                <label key={key}>
                  {{ x: 'X 起點', y: 'Y 起點', w: '寬度', h: '高度' }[key]}
                  （px）
                  <input
                    type="number"
                    step="1"
                    min={key === 'x' || key === 'y' ? 0 : 2}
                    value={px?.[key] ?? ''}
                    disabled={!image || locked}
                    onChange={(e) => updatePixel(key, Number(e.target.value))}
                  />
                </label>
              ))}
            </div>
            <div className="operation-buttons">
              <StudioButton
                type="button"
                className="secondary"
                disabled={!image || locked}
                onClick={() => setRect({ x: 0, y: 0, w: 1, h: 1 })}
              >
                使用全圖
              </StudioButton>
              <StudioButton
                type="button"
                className="text-button"
                disabled={locked}
                onClick={() =>
                  setRect(kind === 'align' ? project.template_roi : project.roi)
                }
              >
                還原原設定
              </StudioButton>
            </div>
            {kind === 'align' && (
              <label>
                定位成功門檻
                <input
                  type="number"
                  min="0"
                  max="1"
                  step="0.01"
                  value={data.match_threshold ?? 0.7}
                  disabled={locked}
                  onChange={(e) =>
                    setData({
                      ...data,
                      match_threshold: Number(e.target.value),
                    })
                  }
                />
              </label>
            )}
            {image && px && (
              <figure className="operation-region-preview">
                <figcaption>
                  選取區域預覽 · {px.w} × {px.h}
                </figcaption>
                <svg
                  viewBox={`${px.x} ${px.y} ${px.w} ${px.h}`}
                  aria-label="選取區域預覽"
                >
                  <image
                    href={image.url}
                    width={image.width}
                    height={image.height}
                  />
                </svg>
              </figure>
            )}
          </aside>
        </ResizableWorkspace>
      ) : ['input', 'train_input'].includes(kind) ? (
        <ResizableWorkspace className="operation-input-layout">
          <section className="operation-gallery">
            {kind !== 'train_input' && (
              <FlowImagePicker
                label="批次檢測圖片"
                images={inferenceInput ? inference.images : previewImages}
                selected={inferenceInput ? inference.imageIds : imageSets.test}
                disabled={locked}
                onChange={(ids) => {
                  // Edits after an upload apply to the current collection,
                  // including newly uploaded selections, not only the open-time set.
                  setInitialSets(project.image_sets);
                  setImageSets({
                    ...imageSets,
                    test: ids,
                  });
                }}
              />
            )}
            <PanelResizeHandle side="left" label="圖片清單" />
            <div className="operation-buttons">
              <StudioButton
                type="button"
                className="primary"
                disabled={locked}
                data-agent-anchor="images.upload"
                onClick={onUpload}
              >
                <Upload size={16} />
                上傳圖片
              </StudioButton>
              <StudioButton
                type="button"
                className="secondary"
                disabled={locked}
                data-agent-anchor="images.upload-folder"
                onClick={onFolder}
              >
                上傳資料夾
              </StudioButton>
              <StudioButton
                type="button"
                className="danger-quiet"
                disabled={locked || !galleryImages.length}
                onClick={() => onRemoveAll(galleryImages)}
              >
                <Trash2 size={16} />
                全部刪除
              </StudioButton>
            </div>
            {uploadProgress && (
              <output aria-live="polite">{uploadProgress}</output>
            )}
            {uploadOutcome}
            <div className="operation-image-list">
              {galleryImages.map((i) => (
                <div className="image-list-item" key={i.id}>
                  <button
                    className="image-select"
                    type="button"
                    aria-pressed={i.id === inputImageId}
                    disabled={
                      locked || (inferenceInput && !eligibleInputIds.has(i.id))
                    }
                    onClick={() => setImageId(i.id)}
                  >
                    <img src={i.url} alt="" loading="lazy" />
                    <span>
                      {i.name}
                      <small>
                        {i.width} × {i.height}
                      </small>
                    </span>
                  </button>
                  <button
                    type="button"
                    className="image-remove"
                    aria-label={`移除圖片 ${i.name}`}
                    title="移除圖片"
                    disabled={locked}
                    onClick={() => onRemove(i)}
                  >
                    <Trash2 size={14} aria-hidden="true" />
                  </button>
                </div>
              ))}
            </div>
          </section>
          <section className="operation-input-preview">
            {image ? (
              <>
                <p>{image.name}</p>
                <img src={image.url} alt={image.name} />
              </>
            ) : (
              <div className="operation-empty">尚未上傳圖片。</div>
            )}
          </section>
        </ResizableWorkspace>
      ) : (
        <div className="operation-fields">
          {usesGolden && referencePicker}
          {kind.startsWith('augment_') && (
            <label htmlFor="operation-augmentation-percent">
              隨機套用圖片比例（%）
              <input
                id="operation-augmentation-percent"
                type="number"
                min={0}
                max={100}
                step="any"
                required
                value={
                  Number.isNaN(data.augment_probability)
                    ? ''
                    : Number(
                        ((data.augment_probability ?? 0.15) * 100).toFixed(8),
                      )
                }
                disabled={locked}
                title="每張訓練圖片的套用機率；0 關閉、100 每張都嘗試套用"
                onChange={(event) =>
                  setData({
                    ...data,
                    augment_probability: event.target.valueAsNumber / 100,
                  })
                }
              />
            </label>
          )}
          {kind === 'augment_flip' && (
            <label htmlFor="operation-flip-axis">
              翻轉方向
              <Choice
                id="operation-flip-axis"
                label="翻轉方向"
                value={data.flip_axis ?? 'horizontal'}
                disabled={locked}
                onChange={(value) =>
                  setData({
                    ...data,
                    flip_axis: value as 'horizontal' | 'vertical' | 'both',
                  })
                }
                options={[
                  { value: 'horizontal', label: '水平翻轉' },
                  { value: 'vertical', label: '垂直翻轉' },
                  { value: 'both', label: '水平與垂直翻轉' },
                ]}
              />
            </label>
          )}
          {kind === 'augment_rotate' && (
            <label htmlFor="operation-rotation-angle">
              順時針旋轉角度
              <Choice
                id="operation-rotation-angle"
                label="順時針旋轉角度"
                value={String(data.rotation_angle ?? 90)}
                disabled={locked}
                onChange={(value) =>
                  setData({
                    ...data,
                    rotation_angle: Number(value) as 90 | 180 | 270,
                  })
                }
                options={[90, 180, 270].map((angle) => ({
                  value: String(angle),
                  label: `${angle}°`,
                }))}
              />
            </label>
          )}
          {(imageOperationFields[kind] || []).map((field) => (
            <label key={field.key} htmlFor={`operation-${field.key}`}>
              {field.label}
              <input
                id={`operation-${field.key}`}
                type="number"
                required
                min={field.min}
                max={field.max}
                step={field.step}
                value={
                  Number.isNaN(data[field.key])
                    ? ''
                    : (data[field.key] ?? field.defaultValue)
                }
                title={field.hint}
                disabled={locked}
                onChange={(e) =>
                  setData({ ...data, [field.key]: e.target.valueAsNumber })
                }
              />
            </label>
          ))}
          {kind === 'grayscale' && <p className="muted">無需設定</p>}
          {['patchcore', 'detector', 'classifier'].includes(kind) &&
            modelMessage && <p className="muted">{modelMessage}</p>}
          {kind === 'preprocess' && (
            <label htmlFor="operation-model-input-size">
              模型輸入尺寸
              <Choice
                id="operation-model-input-size"
                label="模型輸入尺寸"
                value={String(data.size || 256)}
                disabled={locked}
                onChange={(value) => setData({ ...data, size: Number(value) })}
                options={[
                  ...new Set([
                    128,
                    224,
                    256,
                    384,
                    512,
                    640,
                    768,
                    data.size || 256,
                  ]),
                ]
                  .sort((a, b) => a - b)
                  .map((size) => ({
                    value: String(size),
                    label: `${size} × ${size}`,
                  }))}
              />
            </label>
          )}
          {['detection_filter', 'classification_decision'].includes(kind) && (
            <label>
              最低模型信心
              <input
                type="number"
                min="0"
                max="1"
                step="0.01"
                value={data.confidence ?? 0.25}
                disabled={locked}
                onChange={(e) =>
                  setData({ ...data, confidence: Number(e.target.value) })
                }
              />
            </label>
          )}
          {kind === 'detection_filter' && (
            <label>
              保留類別名稱
              <input
                value={classes}
                disabled={locked}
                onChange={(e) => setClasses(e.target.value)}
                placeholder="逗號分隔；留空保留所有類別"
              />
            </label>
          )}
          {['detection_decision', 'classification_decision'].includes(kind) && (
            <label className="operation-checkbox">
              <input
                type="checkbox"
                checked={data.decision_enabled ?? true}
                disabled={locked}
                onChange={(e) =>
                  setData({ ...data, decision_enabled: e.target.checked })
                }
              />
              啟用 OK／NG 品質判定
            </label>
          )}
          {kind === 'classification_decision' && (
            <label>
              合格類別名稱
              <input
                value={normalClasses}
                disabled={locked}
                onChange={(e) => setNormalClasses(e.target.value)}
                placeholder="逗號分隔"
              />
            </label>
          )}
          {kind === 'detection_decision' && (
            <label>
              預期物件數量
              <input
                type="number"
                min="-1"
                max="10000"
                step="1"
                value={data.expected_count ?? -1}
                title="-1：找到任一瑕疵即 NG；其他數值：數量符合才判為 OK"
                disabled={locked}
                onChange={(e) =>
                  setData({ ...data, expected_count: Number(e.target.value) })
                }
              />
            </label>
          )}
          {image && usesGolden && (
            <figure className="operation-reference-preview">
              <figcaption>正常參考圖 · {image.name}</figcaption>
              <img src={image.url} alt={image.name} />
            </figure>
          )}
        </div>
      )}
      <footer className="operation-footer">
        <div className="operation-buttons">
          {kind === 'train_input' ? (
            <StudioButton
              type="button"
              className="primary"
              data-agent-anchor="node-dialog.done"
              disabled={locked}
              onClick={close}
            >
              完成
            </StudioButton>
          ) : (
            <>
              <StudioButton
                type="button"
                className="secondary"
                disabled={saving}
                onClick={close}
              >
                取消
              </StudioButton>
              <StudioButton
                type="submit"
                className="primary save-action"
                data-agent-anchor="node-dialog.save"
                busy={saving}
                disabled={
                  locked ||
                  !validRegion ||
                  (usesGolden && !goldenId) ||
                  (kind === 'input' && !image)
                }
              >
                套用並保存
              </StudioButton>
            </>
          )}
        </div>
      </footer>
    </form>
  );
}
