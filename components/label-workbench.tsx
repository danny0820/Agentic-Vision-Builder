'use client';

import {
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type Dispatch,
  type RefObject,
  type SetStateAction,
} from 'react';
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
  Sparkles,
  SquareDashed,
  Tag,
  Trash2,
  X,
} from 'lucide-react';
import { api } from '@/lib/inspection';
import {
  parseSuggestedBoxes,
  type LabelBox,
  type LabelDataset,
  type LabelDatasetSummary,
  type LabelImage,
  type LabelMode,
  type LabelUploadResult,
} from '@/lib/labeling';
import {
  notifyAgentHandoff,
  registerAgentCommands,
  registerAgentViewProvider,
  registerHandoffPreparer,
  resolveAgentAnchor,
  type AgentCommandContext,
  type AgentCommandResult,
} from '@/lib/agent-bridge';
import type { RunView } from '@/lib/agent-run';
import { useAgentUi } from '@/lib/agent-ui-store';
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

// ---------------------------------------------------------------------------
// Agent bridge. Agent commands only change the draft or the view; saving,
// uploading and creating stay with your own clicks (handoffs).

// An unsaved Agent proposal for one image. Suggested boxes are tracked by
// object identity, so editing or saving a box turns it into your own box.
type Suggestion =
  | {
      imageId: string;
      kind: 'boxes';
      before: Annotation;
      boxes: Map<LabelBox, string>;
    }
  | { imageId: string; kind: 'empty'; before: Annotation }
  | { imageId: string; kind: 'class'; classId: number }
  | { imageId: string; kind: 'label'; label: 'normal' | 'anomaly' };

// Stable state setters the bridge may use (drafts and view state only).
type LabelAgentSetters = {
  setDraft: Dispatch<SetStateAction<Annotation>>;
  setSuggestion: Dispatch<SetStateAction<Suggestion | null>>;
  setSelectedBox: Dispatch<SetStateAction<number | null>>;
  setNotice: Dispatch<SetStateAction<string>>;
  setError: Dispatch<SetStateAction<string>>;
  setAgentFlash: Dispatch<SetStateAction<string>>;
  setNewName: Dispatch<SetStateAction<string>>;
  setNewMode: Dispatch<SetStateAction<LabelMode>>;
  setCreateOpen: Dispatch<SetStateAction<boolean>>;
};

// Fresh workbench state and actions, refreshed after every render.
type LabelAgentApi = LabelAgentSetters & {
  loading: boolean;
  dataset: LabelDataset | null;
  imageId: string;
  current: LabelImage | null;
  draft: Annotation;
  dirty: boolean;
  filter: boolean;
  suggestion: Suggestion | null;
  isBusy: () => boolean;
  lock: () => boolean;
  unlock: () => void;
  applyDataset: (next: LabelDataset) => void;
  selectImage: (image: LabelImage | undefined) => void;
};

const DIRTY_REFUSAL =
  '目前圖片有尚未保存的標註，J.A.R.V.I.S. 不會代為保存或捨棄。請先用 ui.handoff(label.save) 請你保存，再切換圖片。';
const BUSY_REFUSAL = '標註工作台正在處理其他操作，請稍候再試。';

const wait = (ms: number) =>
  new Promise<void>((resolve) => setTimeout(resolve, ms));

// Polls with timers (not animation frames) so hidden tabs still settle.
async function until(check: () => boolean, timeout = 3000) {
  const deadline = Date.now() + timeout;
  while (!check()) {
    if (Date.now() > deadline) return false;
    await wait(30);
  }
  return true;
}

function prefersReducedMotion() {
  return (
    typeof window !== 'undefined' &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches
  );
}

// Scrolls a freshly rendered anchor (image list, inspector) into view.
async function revealAnchor(anchor: string) {
  await until(() => resolveAgentAnchor(anchor) !== null, 1200);
  resolveAgentAnchor(anchor)?.scrollIntoView({
    block: 'nearest',
    inline: 'nearest',
    behavior: prefersReducedMotion() ? 'auto' : 'smooth',
  });
}

function textArg(value: unknown) {
  return typeof value === 'string' ? value.trim() : '';
}

function sameBoxes(a: LabelBox[], b: LabelBox[]) {
  return a.length === b.length && a.every((item, i) => item === b[i]);
}

function imageFacts(dataset: LabelDataset, image: LabelImage) {
  return {
    image_id: image.id,
    image: image.name,
    index: dataset.images.findIndex((item) => item.id === image.id) + 1,
    total: dataset.images.length,
    status: imageStatus(image, dataset.classes),
  };
}

function suggestionFact(
  suggestion: Suggestion | null,
  draft: Annotation,
  classes: string[],
) {
  if (!suggestion) return null;
  if (suggestion.kind === 'boxes') {
    const pending = draft.boxes.filter((item) => suggestion.boxes.has(item));
    return pending.length ? `${pending.length} 個建議框未保存` : null;
  }
  if (suggestion.kind === 'empty')
    return draft.boxes.length ? null : '建議無物件';
  if (suggestion.kind === 'class')
    return `建議類別 ${classes[suggestion.classId] ?? suggestion.classId}`;
  return `建議${suggestion.label === 'normal' ? '正常' : '異常'}`;
}

function useLabelAgent(
  agent: RefObject<LabelAgentApi | null>,
  root: RefObject<HTMLElement | null>,
) {
  // The image the Agent last opened or annotated; when you move on (for
  // example with 保存並下一張), label.next continues from your image.
  const agentImage = useRef('');
  const round = useRef(0);

  useEffect(() => {
    const ready = () => until(() => agent.current?.loading === false, 8000);

    function scrollToCurrentImage() {
      root.current
        ?.querySelector('.label-image-item[aria-current="true"]')
        ?.scrollIntoView({
          block: 'nearest',
          behavior: prefersReducedMotion() ? 'auto' : 'smooth',
        });
    }

    async function showImage(dataset: LabelDataset, image: LabelImage) {
      await until(
        () =>
          agent.current?.dataset?.id === dataset.id &&
          agent.current.imageId === image.id,
        2000,
      );
      agentImage.current = image.id;
      agent.current?.setAgentFlash(image.id);
      scrollToCurrentImage();
    }

    async function open(
      args: Record<string, unknown>,
    ): Promise<AgentCommandResult> {
      const datasetId = textArg(args.dataset_id);
      const requested = textArg(args.image_id);
      if (!datasetId) return { ok: false, error: '缺少要開啟的標註資料集' };
      await ready();
      const state = agent.current;
      if (!state) return { ok: false, error: '標註工作台尚未就緒' };
      if (state.isBusy()) return { ok: false, error: BUSY_REFUSAL };
      const switching = state.dataset?.id !== datasetId;
      if (
        state.dirty &&
        (switching || (requested && requested !== state.imageId))
      )
        return { ok: false, error: DIRTY_REFUSAL };
      let dataset = state.dataset;
      if (switching || !dataset) {
        if (!state.lock()) return { ok: false, error: BUSY_REFUSAL };
        try {
          dataset = await api<LabelDataset>(`/labels/datasets/${datasetId}`);
          state.applyDataset(dataset);
          state.setNotice('');
        } catch (reason) {
          return {
            ok: false,
            error:
              reason instanceof Error ? reason.message : '無法開啟標註資料集',
          };
        } finally {
          state.unlock();
        }
      }
      const target = requested
        ? dataset.images.find((image) => image.id === requested)
        : switching
          ? (dataset.images.find((image) => !image.reviewed) ??
            dataset.images[0])
          : (state.current ?? dataset.images[0]);
      if (requested && !target)
        return {
          ok: false,
          error: `已開啟「${dataset.name}」，但找不到指定的圖片`,
        };
      if (target && (switching || target.id !== state.imageId)) {
        agent.current?.selectImage(target);
        agent.current?.setNotice('');
      }
      if (target) await showImage(dataset, target);
      const labeled = dataset.images.filter((image) => image.reviewed).length;
      const facts = target ? imageFacts(dataset, target) : null;
      return {
        ok: true,
        summary: facts
          ? `開啟「${dataset.name}」第 ${facts.index}/${facts.total} 張`
          : `開啟「${dataset.name}」，目前沒有圖片`,
        data: {
          dataset_id: dataset.id,
          dataset: dataset.name,
          mode: dataset.mode,
          classes: dataset.classes.slice(0, 20),
          labeled,
          ...(facts ?? { total: 0 }),
        },
        anchor: facts ? 'label.canvas' : 'label.upload-images',
      };
    }

    async function next(
      args: Record<string, unknown>,
    ): Promise<AgentCommandResult> {
      const unreviewedOnly = args.unreviewed_only !== false;
      await ready();
      const state = agent.current;
      if (!state?.dataset)
        return {
          ok: false,
          error: '尚未開啟標註資料集；請先用 label.open 開啟',
        };
      if (state.isBusy()) return { ok: false, error: BUSY_REFUSAL };
      if (state.dirty) return { ok: false, error: DIRTY_REFUSAL };
      const { dataset, current } = state;
      const wanted = (image: LabelImage) => !unreviewedOnly || !image.reviewed;
      const remaining = dataset.images.filter(
        (image) => !image.reviewed,
      ).length;
      if (
        current &&
        agentImage.current &&
        agentImage.current !== current.id &&
        wanted(current)
      ) {
        agentImage.current = current.id;
        state.setAgentFlash(current.id);
        scrollToCurrentImage();
        return {
          ok: true,
          summary: `你已前往下一張「${current.name}」，從這張繼續`,
          data: { ...imageFacts(dataset, current), remaining, moved: false },
          anchor: 'label.canvas',
        };
      }
      const position = dataset.images.findIndex(
        (image) => image.id === current?.id,
      );
      const target =
        dataset.images.slice(position + 1).find(wanted) ??
        (unreviewedOnly
          ? dataset.images.slice(0, Math.max(0, position)).find(wanted)
          : undefined);
      if (!target)
        return {
          ok: true,
          summary: unreviewedOnly ? '已沒有未標註的圖片' : '已經是最後一張',
          data: {
            done: true,
            labeled: dataset.images.length - remaining,
            total: dataset.images.length,
          },
        };
      state.selectImage(target);
      state.setNotice('');
      await showImage(dataset, target);
      const facts = imageFacts(dataset, target);
      return {
        ok: true,
        summary: `前往第 ${facts.index}/${facts.total} 張「${target.name}」`,
        data: { ...facts, remaining },
        anchor: 'label.canvas',
      };
    }

    async function pointAt(
      ctx: AgentCommandContext,
      anchor: string,
      label: string,
    ) {
      await revealAnchor(anchor);
      await ctx.focus(anchor, label);
    }

    async function suggest(
      args: Record<string, unknown>,
      ctx: AgentCommandContext,
    ): Promise<AgentCommandResult> {
      await ready();
      const state = agent.current;
      if (!state?.dataset || !state.current)
        return {
          ok: false,
          error: '目前沒有開啟要標註的圖片；請先用 label.open 開啟',
        };
      if (state.isBusy()) return { ok: false, error: BUSY_REFUSAL };
      const { dataset, current } = state;
      // Suggestions belong to the image the model looked at; you may have
      // moved to another one while it was thinking.
      const wanted = textArg(args.image_id);
      if (wanted && wanted !== current.id)
        return {
          ok: false,
          error:
            '目前開啟的是另一張圖片；請先開啟該圖片（label.open）再建議標註。',
        };
      const imageId = current.id;
      const classes = dataset.classes;
      const hasBoxes = Array.isArray(args.boxes) && args.boxes.length > 0;
      agentImage.current = imageId;

      if (dataset.mode === 'classification') {
        const classId = args.class_id;
        if (hasBoxes || args.label != null)
          return {
            ok: false,
            error: '這是影像分類資料集，請只提供 class_id',
          };
        if (
          typeof classId !== 'number' ||
          !Number.isInteger(classId) ||
          classId < 0 ||
          classId >= classes.length
        )
          return {
            ok: false,
            error: classes.length
              ? `class_id 必須是 0 到 ${classes.length - 1} 的整數`
              : '這個資料集還沒有類別；新增類別需要你操作',
          };
        state.setSuggestion({ imageId, kind: 'class', classId });
        const anchor = `label.class-option:${classId}`;
        await pointAt(ctx, anchor, `建議：${classes[classId]}`);
        return {
          ok: true,
          summary: `建議「${current.name}」分類為「${classes[classId]}」`,
          data: {
            image_id: imageId,
            class_id: classId,
            class: classes[classId],
          },
          anchor,
        };
      }

      if (dataset.mode === 'binary') {
        const label = args.label;
        if (hasBoxes || args.class_id != null)
          return {
            ok: false,
            error: '這是正常／異常資料集，請只提供 label',
          };
        if (label !== 'normal' && label !== 'anomaly')
          return { ok: false, error: 'label 必須是 normal 或 anomaly' };
        const name = label === 'normal' ? '正常' : '異常';
        state.setSuggestion({ imageId, kind: 'label', label });
        const anchor = `label.binary-${label}`;
        await pointAt(ctx, anchor, `建議：${name}`);
        return {
          ok: true,
          summary: `建議「${current.name}」標為「${name}」`,
          data: { image_id: imageId, label },
          anchor,
        };
      }

      if (args.label != null || args.class_id != null)
        return {
          ok: false,
          error:
            '這是物件偵測資料集，請用 boxes 建議框選（空陣列代表沒有物件）',
        };
      if (!classes.length)
        return {
          ok: false,
          error: '這個資料集還沒有物件類別；新增類別需要你操作',
        };
      const parsed = parseSuggestedBoxes(args.boxes ?? [], classes.length);
      if (!parsed.ok) return { ok: false, error: parsed.error };
      const prior =
        state.suggestion?.kind === 'boxes' || state.suggestion?.kind === 'empty'
          ? state.suggestion
          : null;
      const before = prior ? prior.before : state.draft;
      const previous = prior?.kind === 'boxes' ? prior.boxes : null;
      // A new round replaces earlier untouched suggestions; your boxes stay.
      const kept = state.draft.boxes.filter((item) => !previous?.has(item));
      state.setSelectedBox(null);
      state.setNotice('');

      if (!parsed.boxes.length) {
        state.setDraft(
          sameBoxes(kept, before.boxes)
            ? before
            : {
                boxes: kept,
                label: null,
                class_id: null,
                reviewed: kept.length > 0,
              },
        );
        state.setSuggestion(
          kept.length ? null : { imageId, kind: 'empty', before },
        );
        if (kept.length)
          return {
            ok: true,
            summary: `移除先前的建議框，保留你的 ${kept.length} 個框`,
            data: { image_id: imageId, suggested: 0, kept: kept.length },
            anchor: 'label.canvas',
          };
        await pointAt(ctx, 'label.mark-empty', '建議：沒有物件');
        return {
          ok: true,
          summary: `建議「${current.name}」沒有物件`,
          data: { image_id: imageId, suggested: 0, kept: 0 },
          anchor: 'label.mark-empty',
        };
      }

      // Reveal progressively: the first boxes are pointed out one by one, the
      // rest arrive in small groups so long lists still finish quickly.
      const roundId = (round.current += 1);
      const reduced = prefersReducedMotion();
      const boxes = parsed.boxes;
      const pointed = reduced ? 0 : Math.min(4, boxes.length);
      const group = reduced
        ? boxes.length
        : Math.max(1, Math.ceil((boxes.length - pointed) / 4));
      const keys = new Map<LabelBox, string>();
      let shown = 0;
      state.setDraft((draft) => ({
        boxes: draft.boxes.filter((item) => !previous?.has(item)),
        label: null,
        class_id: null,
        reviewed: draft.boxes.some((item) => !previous?.has(item)),
      }));
      // Stop if you take over: another image, a save in progress or a pause.
      const stillHere = () =>
        !ctx.signal.aborted &&
        agent.current?.imageId === imageId &&
        !agent.current.isBusy();
      while (shown < boxes.length && stillHere()) {
        const chunk = boxes.slice(shown, shown + (shown < pointed ? 1 : group));
        chunk.forEach((item, offset) =>
          keys.set(item, `s${roundId}-${shown + offset}`),
        );
        shown += chunk.length;
        state.setDraft((draft) => ({
          boxes: [...draft.boxes, ...chunk],
          label: null,
          class_id: null,
          reviewed: true,
        }));
        state.setSuggestion({
          imageId,
          kind: 'boxes',
          before,
          boxes: new Map(keys),
        });
        await until(
          () => !!agent.current?.draft.boxes.includes(chunk[0]),
          1000,
        );
        for (const item of chunk) {
          const index = agent.current?.draft.boxes.indexOf(item) ?? -1;
          if (index >= 0)
            ctx.markChange({
              scope: 'label',
              id: `box:${index}`,
              kind: 'added',
              label: classes[item.class_id],
            });
        }
        if (chunk.length === 1 && shown <= pointed) {
          const index = agent.current?.draft.boxes.indexOf(chunk[0]) ?? -1;
          const anchor = `label.suggestion:${index}`;
          if (
            index >= 0 &&
            (await until(() => resolveAgentAnchor(anchor) !== null, 600))
          )
            await ctx.focus(anchor, `框選「${classes[chunk[0].class_id]}」`);
        } else if (shown < boxes.length) await ctx.settle(140);
      }
      const counts = new Map<string, number>();
      for (const item of boxes.slice(0, shown)) {
        const name = classes[item.class_id];
        counts.set(name, (counts.get(name) ?? 0) + 1);
      }
      const breakdown = [...counts]
        .map(([name, count]) => `${name}×${count}`)
        .join('、');
      if (shown < boxes.length)
        return {
          ok: false,
          error: `你已接手畫面，建議框選停在 ${shown}/${boxes.length} 個`,
        };
      return {
        ok: true,
        summary: `在「${current.name}」建議 ${shown} 個框（${breakdown}）`,
        data: {
          image_id: imageId,
          suggested: shown,
          kept: kept.length,
          by_class: Object.fromEntries(counts),
        },
        anchor: 'label.canvas',
      };
    }

    function view(): Partial<RunView> {
      const state = agent.current;
      if (!state?.dataset) return {};
      // Hidden workbenches only report unsaved work, to keep requests small.
      const visible = !!root.current && root.current.offsetParent !== null;
      if (!visible && !state.dirty) return {};
      const { dataset, current } = state;
      const classes =
        dataset.classes.length > 12
          ? [
              ...dataset.classes.slice(0, 12),
              `…共 ${dataset.classes.length} 類`,
            ]
          : dataset.classes;
      const suggestion = suggestionFact(
        state.suggestion,
        state.draft,
        dataset.classes,
      );
      const facts = current ? imageFacts(dataset, current) : null;
      return {
        label: {
          dataset: dataset.name,
          dataset_id: dataset.id,
          mode: dataset.mode,
          classes,
          labeled: dataset.images.filter((image) => image.reviewed).length,
          total: dataset.images.length,
          ...(facts
            ? {
                image: facts.image,
                image_id: facts.image_id,
                index: facts.index,
                status: facts.status,
              }
            : {}),
          ...(state.dirty ? { dirty: true } : {}),
          ...(suggestion ? { suggestion } : {}),
          ...(state.filter ? { unreviewed_only: true } : {}),
          ...(visible ? {} : { hidden: true }),
        },
      };
    }

    async function prepareSave() {
      await ready();
      const state = agent.current;
      if (!state?.dataset || !state.current) return null;
      const { dataset, draft, suggestion, current } = state;
      let anchor: string;
      if (dataset.mode === 'classification') {
        const classId =
          suggestion?.kind === 'class'
            ? suggestion.classId
            : (current.class_id ?? null);
        anchor =
          classId === null
            ? 'label.class-option'
            : `label.class-option:${classId}`;
      } else if (dataset.mode === 'binary') {
        const value =
          suggestion?.kind === 'label' ? suggestion.label : current.label;
        anchor = value ? `label.binary-${value}` : 'label.binary';
      } else
        anchor =
          draft.boxes.length || draft.reviewed
            ? 'label.save-next'
            : 'label.mark-empty';
      await revealAnchor(anchor);
      return anchor;
    }

    async function prepareUpload() {
      await ready();
      const anchor = agent.current?.dataset
        ? 'label.upload-images'
        : 'label.create-dataset';
      await revealAnchor(anchor);
      return anchor;
    }

    async function prepareCreate(prefill: Record<string, string>) {
      await ready();
      const state = agent.current;
      if (!state) return null;
      const name = (prefill.name ?? '').trim().slice(0, 100);
      if (name) state.setNewName(name);
      const mode = prefill.mode;
      if (
        mode === 'detection' ||
        mode === 'classification' ||
        mode === 'binary'
      )
        state.setNewMode(mode);
      // Opening the dialog saves nothing. With an unsaved draft, your own
      // click on 新增資料集 saves it first, so spotlight that button instead.
      if (state.dirty || state.isBusy()) return 'label.create-dataset';
      state.setError('');
      state.setCreateOpen(true);
      const opened = await until(
        () => resolveAgentAnchor('label.create-dataset.submit') !== null,
        1500,
      );
      return opened ? 'label.create-dataset.submit' : 'label.create-dataset';
    }

    const disposers = [
      registerAgentCommands('label', {
        'label.open': (args) => open(args),
        'label.next': (args) => next(args),
        'label.suggest': (args, ctx) => suggest(args, ctx),
      }),
      registerAgentViewProvider('label', view),
      registerHandoffPreparer('label.save', prepareSave),
      registerHandoffPreparer('label.upload', prepareUpload),
      registerHandoffPreparer('label.create_dataset', prepareCreate),
    ];
    return () => disposers.forEach((dispose) => dispose());
  }, [agent, root]);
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
  const [suggestion, setSuggestion] = useState<Suggestion | null>(null);
  // Image the Agent just navigated to; its list item glows briefly.
  const [agentFlash, setAgentFlash] = useState('');
  const imageInput = useRef<HTMLInputElement>(null);
  const folderInput = useRef<HTMLInputElement>(null);
  const zipInput = useRef<HTMLInputElement>(null);
  const rootRef = useRef<HTMLElement>(null);
  const agentRef = useRef<LabelAgentApi | null>(null);
  const current = dataset?.images.find((image) => image.id === imageId) ?? null;
  const dirty =
    !!current && JSON.stringify(draft) !== JSON.stringify(annotation(current));
  const images =
    dataset?.images.filter(
      (image) => !filter || !image.reviewed || image.id === imageId,
    ) ?? [];
  const index = images.findIndex((image) => image.id === imageId);
  const box = selectedBox === null ? null : draft.boxes[selectedBox];
  const activeSuggestion =
    suggestion && suggestion.imageId === imageId ? suggestion : null;
  const suggestedBoxes =
    activeSuggestion?.kind === 'boxes' ? activeSuggestion.boxes : null;
  const suggestionKeys = draft.boxes.map(
    (item) => suggestedBoxes?.get(item) ?? null,
  );
  const pendingBoxes = suggestionKeys.filter((key) => key !== null).length;
  const suggestedClass =
    activeSuggestion?.kind === 'class' ? activeSuggestion.classId : null;
  const suggestedLabel =
    activeSuggestion?.kind === 'label' ? activeSuggestion.label : null;
  const suggestedEmpty =
    activeSuggestion?.kind === 'empty' && !draft.boxes.length;
  // From label.view_image until Gemini's next step, show it examining.
  const agentViewing = useAgentUi((state) => {
    const run = state.activeRun;
    const step = run?.steps[run.steps.length - 1];
    return (
      step?.tool === 'label.view_image' &&
      (step.status === 'running' || !!run?.thinking)
    );
  });
  const suggestionText = !dataset
    ? ''
    : pendingBoxes > 0
      ? `J.A.R.V.I.S. 建議了 ${pendingBoxes} 個框（虛線）。調整位置後按「保存並下一張」確認。`
      : suggestedEmpty
        ? 'J.A.R.V.I.S. 判斷這張沒有物件，確認後按「標記無物件」。'
        : suggestedClass !== null
          ? `J.A.R.V.I.S. 建議分類為「${dataset.classes[suggestedClass] ?? suggestedClass}」，點選該類別即保存。`
          : suggestedLabel
            ? `J.A.R.V.I.S. 判斷為「${suggestedLabel === 'normal' ? '正常' : '異常'}」，點選該按鈕即保存。`
            : '';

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
  useEffect(() => {
    if (!agentFlash) return;
    const timer = setTimeout(() => setAgentFlash(''), 1800);
    return () => clearTimeout(timer);
  }, [agentFlash]);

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
    setSuggestion(null);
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
      setSuggestion(null);
      setNotice('標註已保存');
      let next: LabelImage | undefined;
      if (advance) {
        const remaining = nextImages.filter(
          (image) => !filter || !image.reviewed || image.id === saved.id,
        );
        const position = remaining.findIndex((image) => image.id === saved.id);
        next =
          remaining[position + 1] ??
          remaining.find((image) => !image.reviewed && image.id !== saved.id);
        if (next) selectImage(next);
        else setNotice('標註已保存，已到最後一張');
      }
      // Clearing a label (改為未標註) does not complete a save handoff.
      if (value.reviewed)
        notifyAgentHandoff('label.save', {
          dataset_id: dataset.id,
          image_id: saved.id,
          ...(next ? { next_image_id: next.id } : {}),
        });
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
      notifyAgentHandoff('label.create_dataset', { dataset_id: next.id });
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
      notifyAgentHandoff('label.upload', {
        dataset_id: dataset.id,
        count: next.imported,
      });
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
    // Same key order as annotation(), so reverting an edit clears `dirty`.
    setDraft({
      boxes,
      label: null,
      class_id: null,
      reviewed: boxes.length > 0,
    });
    setNotice('');
  }
  // Removes the Agent's untouched proposals; your own edits stay.
  function discardSuggestion() {
    if (activeSuggestion?.kind === 'boxes') {
      const remaining = draft.boxes.filter(
        (item) => !activeSuggestion.boxes.has(item),
      );
      const { before } = activeSuggestion;
      if (sameBoxes(remaining, before.boxes)) setDraft(before);
      else updateBoxes(remaining);
      setSelectedBox(null);
    }
    setSuggestion(null);
    setNotice('已捨棄 J.A.R.V.I.S. 的建議');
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

  // State setters never change; capture them once for the bridge.
  const [setters] = useState<LabelAgentSetters>(() => ({
    setDraft,
    setSuggestion,
    setSelectedBox,
    setNotice,
    setError,
    setAgentFlash,
    setNewName,
    setNewMode,
    setCreateOpen,
  }));
  useLayoutEffect(() => {
    agentRef.current = {
      ...setters,
      loading,
      dataset,
      imageId,
      current,
      draft,
      dirty,
      filter,
      suggestion: activeSuggestion,
      isBusy: () => busyRef.current,
      lock,
      unlock,
      applyDataset,
      selectImage,
    };
  });
  useLabelAgent(agentRef, rootRef);

  return (
    <section
      ref={rootRef}
      className="label-workbench"
      aria-label="Label 標註工作台"
    >
      <header className="label-heading">
        <div>
          <h1>
            <Tag size={22} />
            Label 資料標註
          </h1>
        </div>
        <Button
          variant="outline"
          data-agent-anchor="label.create-dataset"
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
                  anchor="label.dataset-select"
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
                  data-agent-anchor="label.upload-images"
                  disabled={busy}
                  onClick={() => imageInput.current?.click()}
                >
                  <ImagePlus />
                  圖片
                </Button>
                <Button
                  variant="outline"
                  data-agent-anchor="label.upload-folder"
                  disabled={busy}
                  onClick={() => folderInput.current?.click()}
                >
                  <FolderUp />
                  資料夾
                </Button>
                <Button
                  variant="outline"
                  data-agent-anchor="label.upload-zip"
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
              <label className="label-filter" data-agent-anchor="label.filter">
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
                  data-image-id={image.id}
                  data-agent-state={
                    image.id === agentFlash ? 'targeted' : undefined
                  }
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
                data-agent-anchor="label.export"
                disabled={busy || (!dataset.labeled_count && !draft.reviewed)}
                onClick={() => void download()}
                title={
                  dataset.mode === 'detection'
                    ? 'YOLO TXT 與類別資訊，不含圖片'
                    : dataset.mode === 'classification'
                      ? 'CSV：原圖片路徑與分類類別，不含圖片'
                      : 'CSV：原圖片路徑與正常／異常標籤'
                }
              >
                <Download />
                下載標註檔案
              </Button>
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
                  <output data-suggested={suggestionText ? 'true' : undefined}>
                    {busy
                      ? '處理中…'
                      : suggestionText
                        ? 'J.A.R.V.I.S. 建議 · 尚未保存'
                        : dirty
                          ? '尚未保存'
                          : imageStatus(current, dataset.classes)}
                  </output>
                </div>
                <LabelBoxEditor
                  key={current.id}
                  image={current}
                  boxes={draft.boxes}
                  suggestions={suggestionKeys}
                  scanning={agentViewing}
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
                    data-agent-anchor="label.prev"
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
                    data-agent-anchor="label.next"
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
            {suggestionText && (
              <div className="label-agent-suggestion">
                <Sparkles size={16} aria-hidden="true" />
                <output>{suggestionText}</output>
                <Button
                  variant="ghost"
                  data-agent-anchor="label.discard-suggestion"
                  disabled={busy}
                  onClick={discardSuggestion}
                >
                  捨棄建議
                </Button>
              </div>
            )}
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
                      data-agent-anchor="label.add-class"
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
                        key={suggestionKeys[i] ?? i}
                        data-agent-anchor={`label.box:${i}`}
                        className={`label-box-row${
                          selectedBox === i ? ' selected' : ''
                        }${suggestionKeys[i] ? ' suggested' : ''}`}
                      >
                        <button
                          disabled={busy}
                          onClick={() => setSelectedBox(i)}
                        >
                          {i + 1} · {dataset.classes[item.class_id]}
                          {suggestionKeys[i] && (
                            <span className="label-suggest-tag">建議</span>
                          )}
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
                    data-agent-anchor="label.save-next"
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
                    data-agent-anchor="label.save"
                    disabled={busy || !current || !dirty}
                    onClick={() => void save()}
                  >
                    <Save />
                    保存
                  </Button>
                  <Button
                    variant="outline"
                    data-agent-anchor="label.mark-empty"
                    data-agent-suggested={suggestedEmpty ? 'true' : undefined}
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
                    {suggestedEmpty && (
                      <span className="label-suggest-tag">建議</span>
                    )}
                  </Button>
                </div>
              </>
            ) : dataset.mode === 'classification' ? (
              <div className="label-control-section label-classification-controls">
                <h2>
                  圖片類別 <span>{dataset.classes.length} 類</span>
                </h2>
                <fieldset
                  className="label-class-buttons"
                  aria-label="快速分類"
                  data-agent-anchor="label.class-option"
                >
                  {dataset.classes.map((name, classId) => (
                    <Button
                      key={classId}
                      variant="outline"
                      aria-pressed={draft.class_id === classId}
                      data-agent-anchor={`label.class-option:${classId}`}
                      data-class-id={classId}
                      data-agent-suggested={
                        suggestedClass === classId ? 'true' : undefined
                      }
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
                      {suggestedClass === classId && (
                        <span className="label-suggest-tag">建議</span>
                      )}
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
                    data-agent-anchor="label.add-class"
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
              <div
                className="label-control-section label-binary-controls"
                data-agent-anchor="label.binary"
              >
                <h2>這張圖片是？</h2>
                <Button
                  className="label-normal"
                  data-agent-anchor="label.binary-normal"
                  data-agent-suggested={
                    suggestedLabel === 'normal' ? 'true' : undefined
                  }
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
                  {suggestedLabel === 'normal' && (
                    <span className="label-suggest-tag">建議</span>
                  )}
                </Button>
                <Button
                  className="label-anomaly"
                  variant="outline"
                  data-agent-anchor="label.binary-anomaly"
                  data-agent-suggested={
                    suggestedLabel === 'anomaly' ? 'true' : undefined
                  }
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
                  {suggestedLabel === 'anomaly' && (
                    <span className="label-suggest-tag">建議</span>
                  )}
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
                data-agent-anchor="label.create-dataset.submit"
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
