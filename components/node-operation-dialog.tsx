'use client';
/* eslint-disable next/no-img-element -- Local dataset images must retain their original URLs. */
import { useState } from 'react';
import { Maximize2, Trash2, Upload } from 'lucide-react';
import {
  Dialog,
  DialogTrigger,
  DialogContent,
  DialogTitle,
  DialogDescription,
} from '@/components/ui/dialog';
import StudioButton from '@/components/studio-button';
import { Choice } from '@/components/inspection-controls';
import RegionEditor from '@/components/region-editor';
import FlowImagePicker from '@/components/flow-image-picker';
import { reconcileImageSets } from '@/lib/training-flow';
import ResizableWorkspace, {
  PanelResizeHandle,
} from '@/components/resizable-workspace';
import {
  labels,
  type InspectNode,
  type Project,
  type Asset,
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
type Props = {
  project: Project;
  node: InspectNode;
  selectedImage: string;
  disabled: boolean;
  uploadProgress: string;
  modelMessage?: string;
  onUpload: () => void;
  onFolder: () => void;
  onRemove: (asset: Asset) => void;
  onRemoveAll: (assets: Asset[]) => void;
  onModelSettings: () => void;
  onApply: (changes: NodeOperationChanges) => Promise<void>;
};

const taskNames: Partial<Record<Kind, string>> = {
  input: '管理檢測圖片',
  reference: '選擇參考圖',
  crop: '框選 ROI',
  align: '框選模板',
  patchcore: '模型設定',
  train_input: '管理訓練圖片',
  preprocess: '前處理設定',
  pixel_compare: '比對設定',
  detector: '模型設定',
  classifier: '模型設定',
  detection_filter: '篩選設定',
  detection_decision: '判定規則',
  classification_decision: '判定規則',
};

export default function NodeOperationDialog(props: Props) {
  const [open, setOpen] = useState(false);
  const [saving, setSaving] = useState(false);
  const { node, project } = props;
  const summary =
    node.data.kind === 'crop'
      ? `目前 ROI：${Math.round(project.roi.w * 100)}% × ${Math.round(project.roi.h * 100)}%`
      : node.data.kind === 'align'
        ? project.template_roi
          ? '已設定定位模板'
          : '尚未框選定位模板'
        : ['input', 'train_input'].includes(node.data.kind)
          ? `已選 ${project.image_sets[node.data.kind === 'train_input' ? 'train' : 'test'].length} 張圖片`
          : node.data.kind === 'reference'
            ? `參考圖：${project.images.find((i) => i.id === project.golden_id)?.name || '尚未選擇'}`
            : null;
  return (
    <Dialog
      open={open}
      onOpenChange={(value) => {
        if (!saving) setOpen(value);
      }}
    >
      <DialogTrigger
        render={
          <StudioButton className="primary full" disabled={props.disabled} />
        }
      >
        <Maximize2 size={16} />
        {taskNames[node.data.kind] || '開啟節點操作'}
      </DialogTrigger>
      {summary && <p className="muted operation-summary">{summary}</p>}
      <DialogContent
        className={`node-operation-dialog ${['crop', 'align', 'input', 'train_input'].includes(node.data.kind) ? 'operation-wide' : ''}`}
        showCloseButton={!saving}
      >
        <DialogTitle>{labels[node.data.kind]}</DialogTitle>
        <DialogDescription>
          {node.data.kind === 'crop'
            ? '拖曳框選檢查範圍，ROI 依比例套用至流程圖片。'
            : node.data.kind === 'align'
              ? '在參考圖上框選定位特徵，僅校正平移。'
              : '完成後套用設定。'}
        </DialogDescription>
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
  disabled,
  uploadProgress,
  modelMessage,
  onUpload,
  onFolder,
  onRemove,
  onRemoveAll,
  onModelSettings,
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
  const previewImages = project.images.filter(
    (image) => image.id !== project.golden_id,
  );
  const [data, setData] = useState(() => ({ ...node.data }));
  const [initialSets] = useState(project.image_sets);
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
  const image = project.images.find(
    (i) => i.id === (usesGolden ? goldenId : imageId),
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
      patch.image_sets = imageSets;
    if (usesGolden)
      patch.golden_id = project.images.some((asset) => asset.id === goldenId)
        ? goldenId
        : null;
    if (kind === 'crop' && rect) patch.roi = rect;
    if (kind === 'align' && rect) patch.template_roi = rect;
    const nextData = { ...data };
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
            (['input', 'train_input'].includes(kind) ? imageId : selectedImage),
        )
          ? ['input', 'train_input'].includes(kind)
            ? imageId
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
      <small>請選擇正常圖片作為定位基準。</small>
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
                {kind === 'align'
                  ? '請先匯入正常參考圖片，再選擇並框選定位模板。'
                  : '尚無可框選圖片。請先從影像輸入節點上傳圖片。'}
              </div>
            )}
          </section>
          <aside className="operation-region-settings">
            <PanelResizeHandle side="right" label="區域設定" />
            <h3>{kind === 'align' ? '定位模板' : '檢查 ROI'}</h3>
            <p className="muted">
              拖曳框選，或輸入像素座標。最小範圍為 2 × 2 像素。
            </p>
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
            {!validRegion && (
              <p className="muted">請選擇圖片並框選有效區域後套用。</p>
            )}
          </aside>
        </ResizableWorkspace>
      ) : ['input', 'train_input'].includes(kind) ? (
        <ResizableWorkspace className="operation-input-layout">
          <section className="operation-gallery">
            <FlowImagePicker
              label={kind === 'train_input' ? '正常訓練圖片' : '批次檢測圖片'}
              images={previewImages}
              selected={
                kind === 'train_input' ? imageSets.train : imageSets.test
              }
              disabled={locked}
              onChange={(ids) =>
                setImageSets({
                  ...imageSets,
                  [kind === 'train_input' ? 'train' : 'test']: ids,
                })
              }
            />
            <PanelResizeHandle side="left" label="圖片清單" />
            <div className="operation-buttons">
              <StudioButton
                type="button"
                className="primary"
                disabled={locked}
                onClick={onUpload}
              >
                <Upload size={16} />
                上傳圖片
              </StudioButton>
              <StudioButton
                type="button"
                className="secondary"
                disabled={locked}
                onClick={onFolder}
              >
                上傳資料夾
              </StudioButton>
              <StudioButton
                type="button"
                className="danger-quiet"
                disabled={locked || !project.images.length}
                onClick={() => onRemoveAll(project.images)}
              >
                <Trash2 size={16} />
                全部刪除
              </StudioButton>
            </div>
            {kind === 'train_input' && (
              <p className="muted">
                上傳的圖片會自動加入正常訓練清單，不需要逐張勾選。
              </p>
            )}
            {uploadProgress && (
              <output aria-live="polite">{uploadProgress}</output>
            )}
            <div className="operation-image-list">
              {project.images.map((i) => (
                <div className="image-list-item" key={i.id}>
                  <button
                    className="image-select"
                    type="button"
                    aria-pressed={i.id === imageId}
                    disabled={locked}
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
              <div className="operation-empty">
                上傳圖片後可在此預覽；執行節點會處理資料集中的全部圖片。
              </div>
            )}
          </section>
        </ResizableWorkspace>
      ) : (
        <div className="operation-fields">
          {usesGolden && referencePicker}
          {['patchcore', 'detector', 'classifier'].includes(kind) &&
            modelMessage && <p className="muted">{modelMessage}</p>}
          {['detector', 'classifier'].includes(kind) && (
            <StudioButton
              type="button"
              className="secondary"
              onClick={() => {
                close();
                onModelSettings();
              }}
            >
              開啟模型與設定
            </StudioButton>
          )}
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
              />
              <small>逗號分隔，須與模型輸出的類別名稱一致。</small>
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
                disabled={locked}
                onChange={(e) =>
                  setData({ ...data, expected_count: Number(e.target.value) })
                }
              />
              <small>
                -1：找到任一瑕疵即 NG；其他數值：數量符合才判為 OK。
              </small>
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
        {['input', 'train_input'].includes(kind) && (
          <p>圖片上傳與刪除立即生效；選取清單於套用後保存。</p>
        )}
        <div className="operation-buttons">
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
        </div>
      </footer>
    </form>
  );
}
