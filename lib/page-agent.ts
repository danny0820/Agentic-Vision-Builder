// Agent commands for the studio page (app/page.tsx) on the browser command
// bus (lib/agent-bridge).
//
// The Agent drives the same page state as the buttons. Commands change only
// the unsaved draft or the view: they never call persist, save,
// switchWorkspace, loadPreset, runInference, runUntil or upload, which all PUT
// the project. Persistent steps are handed off: a preparer reveals the real
// button, and the page reports the user's completed action.

import type { Dispatch, SetStateAction } from 'react';
import {
  getViewportForBounds,
  type Edge,
  type ReactFlowInstance,
  type Viewport,
} from '@xyflow/react';
import { inferenceSelection } from '@/lib/inference-selection';
import { nodeCollections, nodeImages } from '@/lib/node-images';
import {
  collectAgentView,
  notifyAgentHandoff,
  resolveAgentAnchor,
  type AgentCommandContext,
  type AgentCommandHandler,
  type AgentCommandResult,
} from '@/lib/agent-bridge';
import type { AgentPage, HandoffTarget, RunView } from '@/lib/agent-run';
import { useAgentUi } from '@/lib/agent-ui-store';
import {
  insertWorkflowNode,
  removeWorkflowNode,
  nodeInsertionIssue,
} from '@/lib/node-library';
import type { RealtimeTaskSelection } from '@/components/realtime-workbench';
import type {
  TrainingPanelHandle,
  TrainingPanelState,
} from '@/components/training-panel';
import {
  trainingNodeAction,
  type TrainingNodeAction,
} from '@/lib/training-flow';
import {
  api,
  labels,
  defaultTraining,
  emptyImageSets,
  methods,
  type Project,
  type Method,
  type WorkspaceMode,
  type Workspace,
  type Flow,
  type Kind,
  type InspectNode,
  type ImageSets,
  type ImageSource,
  type Job,
  type Rect,
  type TrainingConfig,
} from '@/lib/inspection';

type NodeParamKey = Exclude<keyof InspectNode['data'], 'kind' | 'label'>;
type NodeParams = Partial<Pick<InspectNode['data'], NodeParamKey>>;
type RuleKey = 'threshold' | 'pixel_threshold' | 'min_area' | 'confidence';
type RulesPatch = Partial<Record<RuleKey, number>>;
type TrainingKey =
  | 'epochs'
  | 'batch'
  | 'size'
  | 'learning_rate'
  | 'patience'
  | 'train_ratio'
  | 'coreset_ratio'
  | 'max_vectors'
  | 'seed';
type TrainingPatch = Partial<Pick<TrainingConfig, TrainingKey>>;
type ImageSplit = keyof ImageSets;
type HandoffPreparer = (
  prefill: Record<string, string>,
) => Promise<string | null>;
// Buttons of the training panel stages that handoffs point at.
type StageAnchor =
  | 'training.start'
  | 'calibration.run'
  | 'calibration.save'
  | 'publish.save';

// Draft-only TrainingPanel methods for the Agent. They are optional so the page
// degrades to an explicit refusal when the panel does not provide them.
export type AgentTrainingHandle = TrainingPanelHandle & {
  reveal?: (section: TrainingNodeAction) => void;
  setConfig?: (patch: Partial<TrainingConfig>) => {
    ok: boolean;
    error?: string;
  };
  setRules?: (patch: RulesPatch) => { ok: boolean; error?: string };
  setVersionName?: (name: string) => void;
  getState?: () => unknown;
};

type Setter<T> = Dispatch<SetStateAction<T>>;

// The latest committed page state, refreshed in a layout effect after every
// render, so multi-step commands never act on a stale closure.
export type AgentPageState = {
  project: Project | null;
  flow: Flow;
  tab: string;
  flowEditor: string;
  dirty: boolean;
  busy: boolean;
  running: boolean;
  selected: string | null;
  history: Record<string, Flow[]>;
  workspaceKey: string;
  job: Job | null;
  inferenceSources: ImageSource[];
  resultsOpen: boolean;
  operationDialog: string | null;
  // True while the open node dialog is one an Agent handoff opened; a dialog
  // you opened yourself holds unapplied edits and is never closed for you.
  operationByAgent: boolean;
  flowView: ReactFlowInstance<InspectNode, Edge>;
  openProject: (pid: string) => Promise<void>;
};

export type AgentPageEnv = {
  read: () => AgentPageState;
  set: {
    setTab: Setter<string>;
    setFlowEditor: Setter<string>;
    setLabelVisited: Setter<boolean>;
    setRealtimeVisited: Setter<boolean>;
    setPipelineVisited: Setter<boolean>;
    setProject: Setter<Project | null>;
    setFlow: Setter<Flow>;
    setDirty: Setter<boolean>;
    setHistory: Setter<Record<string, Flow[]>>;
    setViewports: Setter<Record<string, Viewport>>;
    setSelected: Setter<string | null>;
    setShown: Setter<string | null>;
    setJob: Setter<Job | null>;
    setResultsOpen: Setter<boolean>;
    // Results opened by the Agent stay non-modal beside the run.
    setResultsByAgent: Setter<boolean>;
    setResultFilter: Setter<string>;
    setResultImage: Setter<string>;
    setResultView: Setter<string>;
    setPipelineSelection: Setter<{ projectId: string; id: string } | null>;
    setRealtimeTaskSelection: Setter<RealtimeTaskSelection | null>;
    setCreateOpen: Setter<boolean>;
    setNewName: Setter<string>;
    setOperationDialog: Setter<string | null>;
    setOperationByAgent: Setter<boolean>;
    setMessage: Setter<string>;
    setError: Setter<string>;
  };
  training: () => AgentTrainingHandle | null;
  rememberJob: (job: Job) => void;
  // Same lock and notices as action(), but failures reach the caller.
  withLock: <T>(fn: () => Promise<T>) => Promise<T>;
  // Frames the canvas while the Agent edits the draft.
  editing: (active: boolean) => void;
};

const AGENT_REVEAL_MS = 140;
const AGENT_LEAVE_MS = 340;
const AGENT_NODE_SIZE = { width: 220, height: 112 };
const NO_PROJECT = '目前沒有開啟專案；請先選擇或建立專案。';
const EDITING_DIALOG = '你正在編輯節點設定，請先套用或關閉視窗後再繼續。';
const MODE_NAMES: Record<WorkspaceMode, string> = {
  train: '訓練',
  inference: '檢測',
};
const JOB_NAMES: Record<NonNullable<Job['kind']>, string> = {
  training: '訓練',
  inference: '檢測',
  calibration: '校準',
};
const PAGE_NAMES: Record<Exclude<AgentPage, 'any'>, string> = {
  agent: 'J.A.R.V.I.S.',
  label: '資料標註',
  realtime: '影片與即時檢測',
  'flow.models': '進階流程・模型流程',
  'flow.application': '進階流程・應用流程',
};
const SPLIT_NAMES: Record<ImageSplit, string> = {
  train: '訓練圖片',
  calibration: '校準圖片',
  test: '檢測圖片',
};
const SPLIT_NODES: Record<ImageSplit, Kind> = {
  train: 'train_input',
  calibration: 'validation',
  test: 'input',
};
const RESULT_FILTERS: Record<string, string> = {
  all: 'all',
  ok: 'OK',
  ng: 'NG',
  error: 'error',
  OK: 'OK',
  NG: 'NG',
};
const RESULT_VIEWS = new Set(['overlay', 'heat', 'crop', 'original']);
const MODEL_TRAINING_KINDS: Kind[] = [
  'train_patchcore',
  'train_classifier',
  'train_detector',
];
const NODE_PARAMS: Partial<Record<Kind, NodeParamKey[]>> = {
  align: ['match_threshold'],
  image_adjust: ['brightness', 'contrast'],
  denoise: ['blur_kernel'],
  clahe: ['clip_limit', 'tile_grid_size'],
  preprocess: ['size'],
  augment_flip: ['augment_probability', 'flip_axis'],
  augment_rotate: ['augment_probability', 'rotation_angle'],
  augment_color: [
    'augment_probability',
    'augment_brightness',
    'augment_contrast',
  ],
  augment_mosaic: ['augment_probability'],
  augment_mixup: ['augment_probability'],
  augment_cutmix: ['augment_probability'],
  augment_hsv: ['augment_probability', 'hsv_h', 'hsv_s', 'hsv_v'],
  detection_filter: ['confidence', 'class_names'],
  detection_decision: ['expected_count', 'decision_enabled'],
  classification_decision: ['confidence', 'normal_classes', 'decision_enabled'],
};
const PARAM_NAMES: Record<NodeParamKey, string> = {
  size: '尺寸',
  flip_axis: '翻轉',
  rotation_angle: '角度',
  augment_probability: '機率',
  hsv_h: '色相',
  hsv_s: '飽和度',
  hsv_v: '明度',
  augment_brightness: '亮度範圍',
  augment_contrast: '對比範圍',
  brightness: '亮度',
  contrast: '對比',
  blur_kernel: '模糊',
  clip_limit: '對比限制',
  tile_grid_size: '分區',
  match_threshold: '定位門檻',
  confidence: '信心',
  class_names: '類別',
  normal_classes: '合格類別',
  expected_count: '數量',
  decision_enabled: '品質判定',
};
const PARAM_DEFAULTS: Partial<Record<NodeParamKey, unknown>> = {
  size: 256,
  flip_axis: 'horizontal',
  rotation_angle: 90,
  augment_probability: 0.15,
  hsv_h: 0.015,
  hsv_s: 0.4,
  hsv_v: 0.2,
  augment_brightness: 20,
  augment_contrast: 0.2,
  brightness: 0,
  contrast: 1,
  blur_kernel: 3,
  clip_limit: 2,
  tile_grid_size: 8,
  match_threshold: 0.7,
  confidence: 0.25,
  class_names: [],
  normal_classes: ['OK', 'normal'],
  expected_count: -1,
  decision_enabled: true,
};
const AXIS_NAMES: Record<string, string> = {
  horizontal: '水平',
  vertical: '垂直',
  both: '雙向',
};
const TRAINING_NAMES: Record<TrainingKey, string> = {
  epochs: '訓練輪數',
  batch: '批次',
  size: '尺寸',
  learning_rate: '學習率',
  patience: '提前停止',
  train_ratio: '訓練比例',
  coreset_ratio: 'Coreset 比例',
  max_vectors: '特徵上限',
  seed: '隨機種子',
};
const TRAINING_FACTS: Record<Method, TrainingKey[]> = {
  patchcore: ['size', 'coreset_ratio', 'max_vectors', 'seed'],
  classifier: [
    'size',
    'epochs',
    'batch',
    'learning_rate',
    'patience',
    'train_ratio',
    'seed',
  ],
  detector: [
    'size',
    'epochs',
    'batch',
    'learning_rate',
    'patience',
    'train_ratio',
    'seed',
  ],
};
// Settings a method's trainer ignores; refusing them lets the Agent explain why.
const IGNORED_TRAINING: Record<Method, TrainingKey[]> = {
  patchcore: ['epochs', 'learning_rate', 'patience', 'train_ratio'],
  classifier: ['coreset_ratio', 'max_vectors'],
  detector: ['coreset_ratio', 'max_vectors'],
};
const RULE_NAMES: Record<RuleKey, string> = {
  threshold: '整圖門檻',
  pixel_threshold: '區域門檻',
  min_area: '最小面積',
  confidence: '信心',
};

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value);
const text = (value: unknown) =>
  typeof value === 'string' ? value.trim() : '';
const finite = (value: unknown) =>
  typeof value === 'number' && Number.isFinite(value) ? value : null;
const textList = (value: unknown) =>
  Array.isArray(value)
    ? [
        ...new Set(
          value
            .filter((item): item is string => typeof item === 'string')
            .map((item) => item.trim())
            .filter(Boolean),
        ),
      ]
    : [];
const isKind = (value: unknown): value is Kind =>
  typeof value === 'string' && value in labels;
const round = (value: number, digits = 3) => Number(value.toFixed(digits));
const percent = (value: number) => `${Math.round(value * 100)}%`;
const methodName = (method: string) =>
  methods.find((item) => item.value === method)?.label ?? method;
const errorText = (error: unknown) =>
  error instanceof Error ? error.message : String(error);
const failed = (error: string): AgentCommandResult => ({
  ok: false,
  error: error.slice(0, 380),
});
const reducedMotion = () =>
  typeof window !== 'undefined' &&
  !!window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;

function pause(ms: number, signal?: AbortSignal) {
  return new Promise<void>((resolve) => {
    if (ms <= 0 || signal?.aborted) {
      resolve();
      return;
    }
    const finish = () => {
      clearTimeout(timer);
      signal?.removeEventListener('abort', finish);
      resolve();
    };
    const timer = setTimeout(finish, ms);
    signal?.addEventListener('abort', finish, { once: true });
  });
}

// Resolves after the next paint, or by timer in a background tab.
function nextFrame() {
  return new Promise<void>((resolve) => {
    let done = false;
    const finish = () => {
      if (done) return;
      done = true;
      resolve();
    };
    requestAnimationFrame(finish);
    setTimeout(finish, 120);
  });
}

async function frames(count = 2) {
  for (let index = 0; index < count; index += 1) await nextFrame();
}

// Waits until a committed render satisfies `test`; bail-out updates never
// commit, so the wait is bounded.
async function settled(test: () => boolean, timeout = 900) {
  const started = Date.now();
  while (!test()) {
    if (Date.now() - started > timeout) return false;
    await pause(16);
  }
  return true;
}

// Topological order from the image entry; cycles and loose nodes keep their
// draft order at the end.
function flowOrder(flow: Flow) {
  const byId = new Map(flow.nodes.map((node) => [node.id, node]));
  const pending = new Map(flow.nodes.map((node) => [node.id, 0]));
  for (const edge of flow.edges)
    if (byId.has(edge.source) && pending.has(edge.target))
      pending.set(edge.target, (pending.get(edge.target) ?? 0) + 1);
  const queue = flow.nodes.filter((node) => !pending.get(node.id));
  const order: InspectNode[] = [];
  const seen = new Set<string>();
  for (let node = queue.shift(); node; node = queue.shift()) {
    if (seen.has(node.id)) continue;
    seen.add(node.id);
    order.push(node);
    for (const edge of flow.edges) {
      if (edge.source !== node.id) continue;
      const left = (pending.get(edge.target) ?? 0) - 1;
      pending.set(edge.target, left);
      const target = byId.get(edge.target);
      if (left <= 0 && target && !seen.has(target.id)) queue.push(target);
    }
  }
  return [...order, ...flow.nodes.filter((node) => !seen.has(node.id))];
}

const findKind = (flow: Flow, kind: Kind) =>
  flow.nodes.find((node) => node.data.kind === kind);
const kindAt = (flow: Flow, id: string | null | undefined) =>
  id ? flow.nodes.find((node) => node.id === id)?.data.kind : undefined;
const chainText = (flow: Flow) =>
  flowOrder(flow)
    .map((node) => node.data.kind)
    .join('→');
const roundRect = (rect: Rect) => ({
  x: round(rect.x),
  y: round(rect.y),
  w: round(rect.w),
  h: round(rect.h),
});

function paramValue(data: InspectNode['data'], key: NodeParamKey): unknown {
  return data[key] ?? PARAM_DEFAULTS[key];
}

function formatParam(key: NodeParamKey, value: unknown) {
  if (value === undefined || value === null) return '—';
  if (typeof value === 'number')
    return key === 'augment_probability'
      ? `${round(value * 100, 1)}%`
      : key === 'rotation_angle'
        ? `${value}°`
        : String(round(value));
  if (typeof value === 'string') return AXIS_NAMES[value] ?? value;
  if (typeof value === 'boolean') return value ? '開' : '關';
  if (Array.isArray(value))
    return value.length
      ? value.join('、')
      : key === 'class_names'
        ? '全部'
        : '無';
  return JSON.stringify(value);
}

// Short "name old→new" labels for the diff badge and the timeline.
function paramChanges(
  before: InspectNode['data'],
  after: InspectNode['data'],
  keys: NodeParamKey[],
) {
  return keys.flatMap((key) => {
    const previous = paramValue(before, key);
    const next = paramValue(after, key);
    return JSON.stringify(previous) === JSON.stringify(next)
      ? []
      : [
          `${PARAM_NAMES[key]} ${formatParam(key, previous)}→${formatParam(key, next)}`,
        ];
  });
}

function cleanParam(key: NodeParamKey, value: unknown): unknown {
  switch (key) {
    case 'class_names':
    case 'normal_classes':
      return typeof value === 'string'
        ? textList(value.split(/[,，、]/))
        : Array.isArray(value)
          ? textList(value)
          : undefined;
    case 'decision_enabled':
      return typeof value === 'boolean' ? value : undefined;
    case 'flip_axis':
      return value === 'horizontal' || value === 'vertical' || value === 'both'
        ? value
        : undefined;
    case 'rotation_angle':
      return value === 90 || value === 180 || value === 270 ? value : undefined;
    default:
      return finite(value) ?? undefined;
  }
}

// Keeps only the parameters this node kind exposes in its own dialog.
function sanitizeParams(kind: Kind, raw: unknown) {
  const allowed = NODE_PARAMS[kind] ?? [];
  const patch: Record<string, unknown> = {};
  const ignored: string[] = [];
  for (const [key, value] of Object.entries(isRecord(raw) ? raw : {})) {
    const param = allowed.find((item) => item === key);
    const clean = param ? cleanParam(param, value) : undefined;
    if (param && clean !== undefined) patch[param] = clean;
    else ignored.push(key);
  }
  return { patch: patch as NodeParams, ignored };
}

function sizeIssue(kind: Kind, params: NodeParams) {
  const size = params.size;
  if (kind !== 'preprocess' || size === undefined) return null;
  return size % 32 !== 0 || size < 64 || size > 1024
    ? '模型輸入尺寸需為 64–1024 之間的 32 倍數。'
    : null;
}

function regionOf(raw: Record<string, unknown>): Rect | null {
  const [x, y, w, h] = [raw.x, raw.y, raw.w, raw.h].map(finite);
  if (x === null || y === null || w === null || h === null) return null;
  const left = Math.min(Math.max(x, 0), 0.99);
  const top = Math.min(Math.max(y, 0), 0.99);
  const width = Math.min(w, 1 - left);
  const height = Math.min(h, 1 - top);
  if (width <= 0 || height <= 0) return null;
  return {
    x: round(left, 4),
    y: round(top, 4),
    w: round(width, 4),
    h: round(height, 4),
  };
}

// The editable workspace snapshot of a project; app/page.tsx saves it too.
export function workspaceOf(p: Project, workflow = p.workflow): Workspace {
  return {
    workflow,
    roi: p.roi,
    template_roi: p.template_roi,
    golden_id: p.golden_id,
    threshold: p.threshold,
    pixel_threshold: p.pixel_threshold ?? p.threshold,
    min_area: p.min_area,
    training: { ...defaultTraining, ...p.training },
    image_sets: { ...emptyImageSets(), ...p.image_sets },
    image_collections: nodeCollections(p),
  };
}

// Converts a server workflow (contracts.Workflow dump) into a canvas Flow.
function recipeFlow(raw: unknown): Flow | null {
  if (!isRecord(raw) || !Array.isArray(raw.nodes) || !Array.isArray(raw.edges))
    return null;
  const nodes: InspectNode[] = [];
  for (const item of raw.nodes) {
    if (!isRecord(item) || !isRecord(item.data)) return null;
    const id = text(item.id);
    const kind = item.data.kind;
    if (!id || !isKind(kind)) return null;
    const position = isRecord(item.position) ? item.position : {};
    nodes.push({
      id,
      type: 'inspection',
      position: { x: finite(position.x) ?? 0, y: finite(position.y) ?? 0 },
      data: {
        ...item.data,
        kind,
        label: text(item.data.label) || labels[kind],
      } as InspectNode['data'],
    });
  }
  const ids = new Set(nodes.map((node) => node.id));
  if (!nodes.length || ids.size !== nodes.length) return null;
  const edges: Edge[] = [];
  for (const item of raw.edges) {
    if (!isRecord(item)) return null;
    const source = text(item.source);
    const target = text(item.target);
    if (!ids.has(source) || !ids.has(target)) return null;
    const sourceHandle = text(item.sourceHandle);
    const targetHandle = text(item.targetHandle);
    edges.push({
      id: text(item.id) || `${source}-${target}`,
      source,
      target,
      ...(sourceHandle ? { sourceHandle } : {}),
      ...(targetHandle ? { targetHandle } : {}),
    });
  }
  return { nodes, edges };
}

// Client-side twin of POST /agent/plans/{id}/apply: both workspaces of the
// method get the recipe flows and the train workspace input size, as an
// unsaved draft opened in train mode.
function recipeDraft(
  project: Project,
  current: Flow,
  method: Method,
  train: Flow,
  inference: Flow,
) {
  const live = `${project.method}:${project.mode}`;
  const stored = (key: string): Workspace | undefined =>
    key === live ? workspaceOf(project, current) : project.workspaces[key];
  const trainKey = `${method}:train`;
  const inferenceKey = `${method}:inference`;
  const previous = stored(trainKey);
  const size =
    previous?.training?.size ??
    (method === 'classifier' ? 224 : method === 'detector' ? 640 : 256);
  const build = (old: Workspace | undefined, workflow: Flow): Workspace => {
    const base: Workspace = old
      ? structuredClone(old)
      : {
          ...workspaceOf(project),
          golden_id: null,
          template_roi: null,
          threshold: 1,
          pixel_threshold: 1,
        };
    return {
      ...base,
      training: { ...defaultTraining, ...base.training, size },
      workflow: {
        ...workflow,
        nodes: workflow.nodes.map((node) =>
          node.data.kind === 'preprocess'
            ? { ...node, data: { ...node.data, size } }
            : node,
        ),
      },
    };
  };
  const trainWorkspace = build(previous, train);
  const inferenceWorkspace = build(stored(inferenceKey), inference);
  const next: Project = {
    ...project,
    ...trainWorkspace,
    method,
    mode: 'train',
    workspaces: {
      ...project.workspaces,
      [trainKey]: trainWorkspace,
      [inferenceKey]: inferenceWorkspace,
    },
  };
  return {
    project: next,
    flow: trainWorkspace.workflow,
    previous: previous?.workflow ?? null,
    job:
      project.jobs.find(
        (item) =>
          item.method === method &&
          ['training', 'calibration'].includes(item.kind || ''),
      ) ?? null,
  };
}

// Viewport framing a layout before its nodes are rendered or measured.
function viewportFor(flow: Flow, width: number, height: number) {
  if (!flow.nodes.length || width < 40 || height < 40) return null;
  const xs = flow.nodes.map((node) => node.position.x);
  const ys = flow.nodes.map((node) => node.position.y);
  const left = Math.min(...xs);
  const top = Math.min(...ys);
  return getViewportForBounds(
    {
      x: left,
      y: top,
      width: Math.max(...xs) - left + AGENT_NODE_SIZE.width,
      height: Math.max(...ys) - top + AGENT_NODE_SIZE.height,
    },
    width,
    height,
    0.15,
    1,
    0.2,
  );
}

function nodeFact(node: InspectNode): string | Record<string, unknown> {
  const keys = NODE_PARAMS[node.data.kind] ?? [];
  if (!keys.length) return node.data.kind;
  return {
    kind: node.data.kind,
    ...Object.fromEntries(
      keys.map((key) => {
        const value = paramValue(node.data, key);
        return [
          key,
          typeof value === 'number'
            ? round(value, 4)
            : Array.isArray(value)
              ? value.slice(0, 12)
              : value,
        ];
      }),
    ),
  };
}

function trainingPatch(raw: Record<string, unknown>) {
  const patch: TrainingPatch = {};
  for (const key of Object.keys(TRAINING_NAMES) as TrainingKey[]) {
    const value = finite(raw[key]);
    if (value !== null) patch[key] = value;
  }
  return patch;
}

function trainingChanges(
  before: TrainingConfig,
  after: TrainingConfig,
  keys: TrainingKey[],
) {
  const show = (key: TrainingKey, value: number) =>
    key === 'train_ratio' || key === 'coreset_ratio'
      ? percent(value)
      : String(round(value, 6));
  return keys.flatMap((key) =>
    before[key] === after[key]
      ? []
      : [
          `${TRAINING_NAMES[key]} ${show(key, before[key])}→${show(key, after[key])}`,
        ],
  );
}

function rulesPatch(raw: Record<string, unknown>) {
  const patch: RulesPatch = {};
  for (const key of Object.keys(RULE_NAMES) as RuleKey[]) {
    const value = finite(raw[key]);
    if (value !== null) patch[key] = value;
  }
  return patch;
}

// Current rules from the panel state when it reports them, else the project.
function rulesFrom(state: unknown, project: Project): Record<RuleKey, number> {
  const source =
    isRecord(state) && isRecord(state.rules)
      ? state.rules
      : isRecord(state)
        ? state
        : {};
  return {
    threshold: finite(source.threshold) ?? project.threshold,
    pixel_threshold:
      finite(source.pixel_threshold) ??
      project.pixel_threshold ??
      project.threshold,
    min_area: finite(source.min_area) ?? project.min_area,
    confidence:
      finite(source.confidence) ??
      project.calibration?.rules?.confidence ??
      0.25,
  };
}

function ruleChanges(
  before: Record<RuleKey, number>,
  patch: RulesPatch,
  keys: RuleKey[],
) {
  return keys.flatMap((key) => {
    const next = patch[key];
    return next === undefined || round(before[key], 6) === round(next, 6)
      ? []
      : [`${RULE_NAMES[key]} ${round(before[key], 4)}→${round(next, 4)}`];
  });
}

const projectFacts = (project: Project) => ({
  name: project.name,
  method: project.method,
  mode: project.mode,
  images: project.images.length,
});

const STAGE_ACTIONS: Record<StageAnchor, TrainingNodeAction> = {
  'training.start': 'train',
  'calibration.run': 'calibrate',
  'calibration.save': 'calibrate',
  'publish.save': 'publish',
};

// Training images (PatchCore) or an imported dataset (supervised methods).
const trainingDataMissing = (project: Project, config: TrainingConfig) =>
  project.method === 'patchcore'
    ? !project.image_sets.train.length
    : !config.dataset_path.trim() &&
      !(project.method === 'classifier' && config.dataset_id);

// The panel keeps a stage button disabled until its prerequisites are met, so
// a handoff points at the first step you can actually press ('data': import
// or upload training data). While a job runs every stage waits; the button
// you need once it finishes keeps the spotlight.
function readyStage(
  anchor: StageAnchor,
  panel: TrainingPanelState,
  project: Project,
): StageAnchor | 'data' {
  if (panel.locked)
    return anchor === 'publish.save' && !panel.canPublish
      ? 'calibration.save'
      : anchor;
  switch (anchor) {
    case 'publish.save':
      if (panel.canPublish) return anchor;
      return panel.calibrationCompleted
        ? 'calibration.save'
        : readyStage('calibration.run', panel, project);
    case 'calibration.save':
      return panel.calibrationCompleted
        ? anchor
        : readyStage('calibration.run', panel, project);
    case 'calibration.run':
      return panel.artifactReady
        ? anchor
        : readyStage('training.start', panel, project);
    case 'training.start':
      return panel.trainingIssue && trainingDataMissing(project, panel.config)
        ? 'data'
        : anchor;
  }
}

// Errors become failed results; summaries stay within the backend limit.
function guarded(handler: AgentCommandHandler): AgentCommandHandler {
  return async (args, ctx) => {
    try {
      const result = await handler(isRecord(args) ? args : {}, ctx);
      return result.summary
        ? { ...result, summary: result.summary.slice(0, 280) }
        : result;
    } catch (error) {
      return failed(ctx.signal.aborted ? '這一步已中止。' : errorText(error));
    }
  };
}

export function createPageAgent(env: AgentPageEnv) {
  const { read, set } = env;

  const surfaceBox = () =>
    document
      .querySelector('.lifecycle-flow-surface')
      ?.getBoundingClientRect() ?? null;
  // The models canvas stays mounted while hidden; animate only what is seen.
  const canvasVisible = () => {
    const state = read();
    if (state.tab !== 'flow' || state.flowEditor === 'application')
      return false;
    const box = surfaceBox();
    return !!box && box.width > 0 && box.height > 0;
  };
  const animated = () =>
    canvasVisible() &&
    !reducedMotion() &&
    document.visibilityState === 'visible';
  const anchorVisible = (anchor: string) => {
    const element = resolveAgentAnchor(anchor);
    return !!element && element.getClientRects().length > 0;
  };

  async function waitForAnchor(anchor: string, timeout = 900) {
    const started = Date.now();
    while (!anchorVisible(anchor)) {
      if (Date.now() - started > timeout) return false;
      await pause(50);
    }
    return true;
  }

  // A node dialog you opened keeps your unapplied edits in its own state, and
  // it unmounts when the selection changes; only one an Agent handoff opened
  // may be closed for you.
  const userDialog = (state: AgentPageState) =>
    !!state.operationDialog && !state.operationByAgent;

  // While you edit a node, a handoff points at your dialog (its save button)
  // instead of changing the selection under your edits.
  function holdForDialog(anchor: string) {
    if (anchorVisible(anchor)) return anchor;
    return anchorVisible('node-dialog.save') ? 'node-dialog.save' : anchor;
  }

  // Unsaved application work that a project switch would discard: the
  // pipeline draft and the custom-node editor live only in component state.
  function unsavedApplication() {
    const pipeline = collectAgentView().pipeline;
    if (!isRecord(pipeline)) return null;
    if (
      isRecord(pipeline.custom_editor) &&
      pipeline.custom_editor.unsaved === true
    )
      return {
        anchor: 'custom.save',
        error:
          '自訂節點編輯器有未保存的內容，切換專案會遺失；請先交棒「保存自訂節點」（custom_node.save），或請你關閉編輯器。',
      };
    if (pipeline.dirty === true)
      return {
        anchor: 'pipeline.save',
        error:
          '應用畫布有未保存的修改，切換專案會遺失；請先交棒「保存應用版本」（pipeline.save）。',
      };
    return null;
  }

  // Modal dialogs would hide the canvas the Agent is about to change.
  function closeOverlays() {
    const state = read();
    if (state.resultsOpen) set.setResultsOpen(false);
    if (state.operationDialog && state.operationByAgent)
      set.setOperationDialog(null);
  }

  function editableProject(state: AgentPageState, needsTrain = true) {
    const project = state.project;
    if (!project) return NO_PROJECT;
    if (state.running) return '目前有工作正在執行，完成或取消後才能修改流程。';
    if (state.busy) return '工作站正在處理其他操作，請稍候再試。';
    if (userDialog(state)) return EDITING_DIALOG;
    if (needsTrain && project.mode !== 'train')
      return '目前在檢測流程，節點已鎖定為保存的版本；需要修改請先交棒切換到訓練流程（flow.mode_train）。';
    return project;
  }

  async function select(id: string | null) {
    set.setSelected(id);
    set.setShown(null);
    await settled(() => read().selected === id, 600);
  }

  async function selectWhere(test: (kind: Kind) => boolean) {
    const node = read().flow.nodes.find((item) => test(item.data.kind));
    if (node) await select(node.id);
    return node ?? null;
  }

  // Same transition as changeFlow: one undo entry, then mark the draft dirty.
  async function commitFlow(next: Flow) {
    const state = read();
    const key = state.workspaceKey;
    const previous = structuredClone(state.flow);
    set.setHistory((items) => ({
      ...items,
      [key]: [...(items[key] || []).slice(-19), previous],
    }));
    set.setFlow(next);
    set.setDirty(true);
    await settled(() => read().flow === next);
  }

  function syncTrainingSize(size: number) {
    set.setProject((current) =>
      current
        ? { ...current, training: { ...current.training, size } }
        : current,
    );
  }

  // Pans (never zooms) so the node the Agent works on is on screen.
  async function ensureVisible(id: string) {
    const state = read();
    const node = state.flowView.getNode(id);
    const box = surfaceBox();
    if (!node || !box?.width || !box.height) return;
    const { x, y, zoom } = state.flowView.getViewport();
    const width = node.measured?.width ?? AGENT_NODE_SIZE.width;
    const height = node.measured?.height ?? AGENT_NODE_SIZE.height;
    const left = node.position.x * zoom + x;
    const top = node.position.y * zoom + y;
    const margin = 32;
    if (
      left >= margin &&
      top >= margin &&
      left + width * zoom <= box.width - margin &&
      top + height * zoom <= box.height - margin
    )
      return;
    await state.flowView.setCenter(
      node.position.x + width / 2,
      node.position.y + height / 2,
      { zoom, duration: reducedMotion() ? 0 : 320 },
    );
  }

  async function focusNode(
    ctx: AgentCommandContext,
    id: string,
    label?: string,
  ) {
    if (!canvasVisible()) return;
    await frames(2);
    await ensureVisible(id);
    if (anchorVisible(`node:${id}`)) await ctx.focus(`node:${id}`, label);
  }

  // Short debounce in env.editing keeps the frame steady between steps.
  async function editing(run: () => Promise<AgentCommandResult>) {
    env.editing(true);
    try {
      return await run();
    } finally {
      env.editing(false);
    }
  }

  // Mirrors TrainingPanel onConfig when the panel has no Agent setter.
  function applyTraining(patch: TrainingPatch) {
    const state = read();
    if (!state.project) return { ok: false, error: NO_PROJECT };
    const training = {
      ...defaultTraining,
      ...state.project.training,
      ...patch,
    };
    set.setProject({ ...state.project, training });
    set.setFlow({
      ...state.flow,
      nodes: state.flow.nodes.map((node) =>
        node.data.kind === 'preprocess'
          ? { ...node, data: { ...node.data, size: training.size } }
          : node,
      ),
    });
    set.setDirty(true);
    return { ok: true };
  }

  async function navigate(page: AgentPage) {
    if (page === 'any') return;
    const state = read();
    const canvasWasHidden = !canvasVisible();
    if (state.operationDialog && state.operationByAgent)
      set.setOperationDialog(null);
    if (state.resultsOpen && page !== 'flow.models') set.setResultsOpen(false);
    switch (page) {
      case 'agent':
        set.setTab('agent');
        break;
      case 'label':
        set.setLabelVisited(true);
        set.setTab('label');
        break;
      case 'realtime':
        set.setRealtimeVisited(true);
        set.setTab('realtime');
        break;
      case 'flow.models':
        set.setFlowEditor('models');
        set.setTab('flow');
        break;
      case 'flow.application':
        // The application editor needs a project; the flow tab explains why.
        if (state.project) {
          set.setFlowEditor('application');
          set.setPipelineVisited(true);
        }
        set.setTab('flow');
        break;
    }
    const tab = page.startsWith('flow.') ? 'flow' : page;
    await settled(() => read().tab === tab, 600);
    await frames(2);
    // A canvas mounted while hidden was fitted to a zero-size box, which
    // leaves the nodes unreadably small; refit once it is laid out.
    if (page === 'flow.models' && canvasWasHidden && canvasVisible()) {
      const flowView = read().flowView;
      if (flowView.getNodes().length && flowView.getViewport().zoom < 0.35)
        await flowView.fitView({ padding: 0.2, maxZoom: 1, duration: 0 });
    }
  }

  function view(): Partial<RunView> {
    const state = read();
    const page: RunView['page'] =
      state.tab === 'label' || state.tab === 'flow' || state.tab === 'realtime'
        ? state.tab
        : 'agent';
    return {
      page,
      flow_editor:
        page === 'flow'
          ? state.flowEditor === 'application'
            ? 'application'
            : 'models'
          : null,
      method: state.project?.method ?? null,
      mode: state.project?.mode ?? null,
      dirty: state.dirty,
      selected_node: kindAt(state.flow, state.selected) ?? null,
      flow_chain: state.project
        ? flowOrder(state.flow)
            .slice(0, 40)
            .map((node) => node.data.kind)
        : [],
      results_open: state.resultsOpen,
    };
  }

  // Everything the model needs to plan the next edit, in one compact read.
  function readView(): Record<string, unknown> {
    const state = read();
    const facts = collectAgentView();
    const project = state.project;
    const base = {
      page: facts.page,
      flow_editor: facts.flow_editor,
      results_open: facts.results_open,
      ...(facts.pipeline ? { pipeline: facts.pipeline } : {}),
      ...(facts.label ? { label: facts.label } : {}),
      ...(facts.realtime ? { realtime: facts.realtime } : {}),
    };
    if (!project) return { ...base, project: null };
    const kinds = new Set(state.flow.nodes.map((node) => node.data.kind));
    const sets = project.image_sets;
    const training = { ...defaultTraining, ...project.training };
    const job = state.running ? state.job : null;
    return {
      ...base,
      project: project.name,
      method: project.method,
      mode: project.mode,
      dirty: state.dirty,
      locked: state.busy || state.running,
      ...(job
        ? {
            job: {
              kind: job.kind ?? job.split,
              status: job.status,
              progress: `${job.progress}/${job.total}`,
            },
          }
        : {}),
      selected_node: facts.selected_node,
      nodes: flowOrder(state.flow).map(nodeFact),
      links: state.flow.edges.map(
        (edge) =>
          `${kindAt(state.flow, edge.source) ?? '?'}→${kindAt(state.flow, edge.target) ?? '?'}`,
      ),
      ...(kinds.has('crop') ? { roi: roundRect(project.roi) } : {}),
      ...(kinds.has('align')
        ? {
            template_roi: project.template_roi
              ? roundRect(project.template_roi)
              : null,
          }
        : {}),
      images: {
        total: project.images.length,
        train: sets.train.length,
        calibration: sets.calibration.length,
        test: sets.test.length,
      },
      ...(project.mode === 'train'
        ? {
            training: Object.fromEntries(
              TRAINING_FACTS[project.method].map((key) => [key, training[key]]),
            ),
          }
        : {}),
      undo: state.history[state.workspaceKey]?.length ?? 0,
    };
  }

  async function applyRecipe(
    args: Record<string, unknown>,
    ctx: AgentCommandContext,
  ): Promise<AgentCommandResult> {
    const start = read();
    const project = editableProject(start, false);
    if (typeof project === 'string') return failed(project);
    const method = args.method;
    if (
      method !== 'patchcore' &&
      method !== 'classifier' &&
      method !== 'detector'
    )
      return failed('配方的檢測方法不正確。');
    const train = recipeFlow(args.train_workflow);
    const inference = recipeFlow(args.inference_workflow);
    if (!train || !inference)
      return failed('流程配方格式不正確，請重新產生配方。');
    if (
      start.dirty &&
      `${project.method}:${project.mode}` !== `${method}:train`
    )
      return failed(
        `目前「${methodName(project.method)}・${MODE_NAMES[project.mode]}」有未儲存的變更，套用配方會切換工作區；請先交棒「儲存草稿」（project.save）。`,
      );
    const targetKey = `${project.id}:${method}:train`;
    const sameCanvas = targetKey === start.workspaceKey;
    const motion = animated();
    closeOverlays();
    // The draft being replaced fades out before the canvas is rebuilt.
    const fading = motion && sameCanvas && start.flow.nodes.length > 0;
    if (fading) {
      for (const node of start.flow.nodes)
        ctx.markChange({ scope: 'flow', id: node.id, kind: 'removed' });
      await pause(AGENT_LEAVE_MS, ctx.signal);
    }
    // Stopped or taken over before anything changed: the draft stays.
    if (ctx.signal.aborted) {
      if (fading) {
        const ui = useAgentUi.getState();
        for (const node of start.flow.nodes) ui.clearChange('flow', node.id);
      }
      return failed('這一步已中止。');
    }
    const live = read();
    if (live.project?.id !== project.id)
      return failed('專案已切換，請重新規劃流程。');
    const draft = recipeDraft(
      live.project,
      live.flow,
      method,
      train,
      inference,
    );
    const order = flowOrder(draft.flow);
    const box = surfaceBox();
    const viewport =
      motion && box ? viewportFor(draft.flow, box.width, box.height) : null;
    const previous = draft.previous;
    if (previous)
      set.setHistory((items) => ({
        ...items,
        [targetKey]: [
          ...(items[targetKey] || []).slice(-19),
          structuredClone(previous),
        ],
      }));
    // A remounted canvas starts on the final framing instead of fitting its
    // first node; a hidden canvas drops its saved framing and fits the new
    // flow when it is shown.
    if (!sameCanvas || !canvasVisible())
      set.setViewports((items) => {
        const next = { ...items };
        if (viewport && !sameCanvas) next[targetKey] = viewport;
        else delete next[targetKey];
        return next;
      });
    const initial: Flow = motion ? { nodes: [], edges: [] } : draft.flow;
    set.setProject(draft.project);
    set.setFlow(initial);
    set.setDirty(true);
    set.setSelected(null);
    set.setShown(null);
    set.setJob(draft.job);
    set.setError('');
    await settled(
      () => read().flow === initial && read().workspaceKey === targetKey,
    );
    if (motion) {
      await frames(2);
      if (sameCanvas && viewport && !ctx.signal.aborted)
        await read().flowView.setViewport(viewport, { duration: 320 });
      // Nodes arrive one by one in execution order, each with its link. Each
      // step extends the current state so nodes React Flow has already
      // measured keep their size instead of being measured (hidden) again.
      const reveal = (current: Flow, ids: Set<string>): Flow => {
        const present = new Map(current.nodes.map((node) => [node.id, node]));
        return {
          nodes: draft.flow.nodes.flatMap((node) =>
            ids.has(node.id) ? [present.get(node.id) ?? node] : [],
          ),
          edges: draft.flow.edges.filter(
            (edge) => ids.has(edge.source) && ids.has(edge.target),
          ),
        };
      };
      const shown = new Set<string>();
      for (const node of order) {
        if (ctx.signal.aborted) break;
        shown.add(node.id);
        ctx.markChange({ scope: 'flow', id: node.id, kind: 'added' });
        const ids = new Set(shown);
        set.setFlow((current) => reveal(current, ids));
        await pause(AGENT_REVEAL_MS, ctx.signal);
      }
      // The rest of the draft lands at once even after you take over or
      // stop: a half-built flow would not match the project it belongs to.
      const all = new Set(draft.flow.nodes.map((node) => node.id));
      set.setFlow((current) => reveal(current, all));
      if (!ctx.signal.aborted)
        await settled(
          () =>
            read().flow.nodes.length === draft.flow.nodes.length &&
            read().flow.edges.length === draft.flow.edges.length,
        );
    } else
      for (const node of order)
        ctx.markChange({ scope: 'flow', id: node.id, kind: 'added' });
    const summary = `已套用${methodName(method)}流程配方：訓練流程 ${order.length} 個節點`;
    const data = {
      method,
      mode: 'train',
      train: chainText(draft.flow),
      inference_nodes: inference.nodes.length,
      saved: false,
    };
    // Interrupted: the whole draft is in place, but the view stays where you
    // are working and no save prompt appears.
    if (ctx.signal.aborted)
      return { ok: true, summary, data: { ...data, interrupted: true } };
    if (canvasVisible()) {
      await frames(2);
      await read().flowView.fitView({
        padding: 0.2,
        maxZoom: 1,
        duration: motion ? 360 : 0,
      });
    }
    set.setMessage('J.A.R.V.I.S. 已在畫布建立流程草稿；確認後請按「儲存草稿」。');
    return {
      ok: true,
      summary,
      data,
      anchor: canvasVisible() ? 'flow.canvas' : null,
    };
  }

  const commands: Record<string, AgentCommandHandler> = {
    'ui.navigate': async (args) => {
      const page = text(args.page);
      const editor = text(args.editor) || read().flowEditor;
      const target: Exclude<AgentPage, 'any'> | null =
        page === 'flow'
          ? editor === 'application'
            ? 'flow.application'
            : 'flow.models'
          : page === 'agent' || page === 'label' || page === 'realtime'
            ? page
            : null;
      if (!target)
        return failed('只能切換到 J.A.R.V.I.S.、標註、影片或進階流程頁面。');
      if (target === 'flow.application' && !read().project)
        return failed('應用流程需要先開啟專案。');
      await navigate(target);
      return {
        ok: true,
        summary: `已切換到「${PAGE_NAMES[target]}」`,
        data: { page: target },
        anchor: `nav.${page}`,
      };
    },

    'ui.read_view': () => ({
      ok: true,
      summary: '已讀取目前畫面與流程草稿',
      data: readView(),
    }),

    'ui.open_results': async (args, ctx) => {
      const state = read();
      if (!state.project) return failed(NO_PROJECT);
      if (userDialog(state)) return failed(EDITING_DIALOG);
      const jobId = text(args.job_id) || text(args.job);
      if (!jobId) return failed('缺少工作參照。');
      const job = await api<Job>(
        `/jobs/${encodeURIComponent(jobId)}`,
        'GET',
        undefined,
        ctx.signal,
      );
      const live = read();
      if (job.project_id !== live.project?.id)
        return failed('這個工作屬於其他專案。');
      // Same lock as 歷史工作: the page keeps tracking (and polling) the job
      // that is running until it ends.
      if (live.running && live.job?.id !== job.id)
        return failed(
          '目前有工作正在執行，完成前無法切換到其他工作的結果；可先用結果分析（results.analyze）或工作狀態（jobs.status）查看。',
        );
      const filter = RESULT_FILTERS[text(args.filter)] ?? 'all';
      const imageId = text(args.image_id);
      const viewName = text(args.view);
      if (live.operationDialog && live.operationByAgent)
        set.setOperationDialog(null);
      env.rememberJob(job);
      set.setResultFilter(filter);
      set.setResultImage(imageId);
      set.setResultView(RESULT_VIEWS.has(viewName) ? viewName : 'overlay');
      // Opened by Gemini, the dialog is non-modal so the run's controls and
      // its explanation stay usable; one you opened keeps its own mode.
      if (!live.resultsOpen) set.setResultsByAgent(true);
      set.setResultsOpen(true);
      await settled(() => read().resultsOpen && read().job?.id === job.id);
      await frames(2);
      const results = job.results ?? [];
      // Same rule as the dialog: OK/NG filters apply to PatchCore only.
      const effective =
        job.method !== 'patchcore' && filter !== 'error' ? 'all' : filter;
      const visible = results.filter(
        (item) =>
          effective === 'all' ||
          item.decision === effective ||
          (effective === 'error' && !!item.error),
      );
      const thumb =
        imageId && visible.some((item) => item.image_id === imageId)
          ? `results.thumb:${imageId}`
          : null;
      return {
        ok: true,
        summary: `已開啟${JOB_NAMES[job.kind ?? 'inference']}結果：顯示 ${visible.length}／${results.length} 張`,
        data: {
          status: job.status,
          shown: visible.length,
          total: results.length,
          filter: effective,
          ...(imageId && !thumb ? { image_hidden: true } : {}),
        },
        anchor: thumb ?? 'results.dialog',
      };
    },

    'ui.watch_session': async (args) => {
      const state = read();
      if (!state.project) return failed(NO_PROJECT);
      const sessionId = text(args.session_id) || text(args.session);
      if (!sessionId) return failed('缺少影片工作參照。');
      closeOverlays();
      set.setPipelineSelection(null);
      set.setRealtimeTaskSelection({
        projectId: state.project.id,
        sessionId,
        requestId: crypto.randomUUID(),
      });
      await navigate('realtime');
      return {
        ok: true,
        summary: '已在影片檢測畫面載入這個影片工作',
        anchor: 'nav.realtime',
      };
    },

    'project.open': async (args, ctx) => {
      const state = read();
      const projectId = text(args.project_id) || text(args.project);
      if (!projectId) return failed('缺少專案參照。');
      if (state.project?.id === projectId)
        return {
          ok: true,
          summary: `目前已在「${state.project.name}」`,
          data: projectFacts(state.project),
        };
      if (state.running || state.busy)
        return failed('目前有工作或操作進行中，完成後才能切換專案。');
      if (userDialog(state)) return failed(EDITING_DIALOG);
      // openProject saves a dirty draft first, which the Agent may not do.
      if (state.dirty)
        return failed(
          '目前專案有未儲存的變更，切換專案會自動儲存；請先交棒「儲存草稿」（project.save）。',
        );
      const unsaved = unsavedApplication();
      if (unsaved) return failed(unsaved.error);
      closeOverlays();
      if (anchorVisible('project.select'))
        await ctx.focus('project.select', '切換專案');
      await env.withLock(() => read().openProject(projectId));
      await settled(() => read().project?.id === projectId);
      const opened = read().project;
      if (opened?.id !== projectId) return failed('無法開啟這個專案。');
      return {
        ok: true,
        summary: `已開啟專案「${opened.name}」`,
        data: projectFacts(opened),
        anchor: 'project.select',
      };
    },

    'flow.apply_recipe': (args, ctx) => editing(() => applyRecipe(args, ctx)),

    'flow.add_node': (args, ctx) =>
      editing(async () => {
        const state = read();
        const project = editableProject(state);
        if (typeof project === 'string') return failed(project);
        const kind = args.kind;
        if (!isKind(kind)) return failed('不支援的節點類型。');
        if (findKind(state.flow, kind))
          return failed(
            `流程已有「${labels[kind]}」，同類節點只能有一個；要調整請用 flow.set_params。`,
          );
        const issue = nodeInsertionIssue(
          kind,
          project.method,
          project.mode,
          state.flow,
        );
        if (issue) return failed(issue);
        const { patch, ignored } = sanitizeParams(kind, args.params);
        const invalid = sizeIssue(kind, patch);
        if (invalid) return failed(invalid);
        closeOverlays();
        const live = read();
        const id = crypto.randomUUID();
        const inserted = insertWorkflowNode(live.flow, kind, id, live.selected);
        if (inserted === live.flow)
          return failed(`無法在目前流程加入「${labels[kind]}」。`);
        const next: Flow = {
          ...inserted,
          nodes: inserted.nodes.map((node) =>
            node.id === id
              ? { ...node, data: { ...node.data, ...patch } }
              : node,
          ),
        };
        ctx.markChange({ scope: 'flow', id, kind: 'added' });
        await commitFlow(next);
        if (kind === 'preprocess' && typeof patch.size === 'number')
          syncTrainingSize(patch.size);
        await select(id);
        const after = kindAt(
          next,
          next.edges.find((edge) => edge.target === id)?.source,
        );
        const before = kindAt(
          next,
          next.edges.find((edge) => edge.source === id)?.target,
        );
        await focusNode(ctx, id, `新增「${labels[kind]}」`);
        return {
          ok: true,
          summary:
            after || before
              ? `已加入「${labels[kind]}」${after ? `，接在「${labels[after]}」之後` : ''}`
              : `已加入「${labels[kind]}」（尚未接線）`,
          data: {
            kind,
            after: after ?? null,
            before: before ?? null,
            ...(ignored.length ? { ignored } : {}),
          },
          anchor: `node:${id}`,
        };
      }),

    'flow.remove_node': (args, ctx) =>
      editing(async () => {
        const state = read();
        const project = editableProject(state);
        if (typeof project === 'string') return failed(project);
        const kind = args.kind;
        if (!isKind(kind)) return failed('不支援的節點類型。');
        const node = findKind(state.flow, kind);
        if (!node) return failed(`流程中沒有「${labels[kind]}」節點。`);
        closeOverlays();
        await focusNode(ctx, node.id, `移除「${labels[kind]}」`);
        ctx.markChange({ scope: 'flow', id: node.id, kind: 'removed' });
        if (animated()) await pause(AGENT_LEAVE_MS + 80, ctx.signal);
        const live = read();
        const upstream = live.flow.edges.find(
          (edge) => edge.target === node.id,
        )?.source;
        const downstream = live.flow.edges.find(
          (edge) => edge.source === node.id,
        )?.target;
        const next = removeWorkflowNode(live.flow, node.id);
        const rejoined =
          !!upstream &&
          !!downstream &&
          next.edges.some(
            (edge) => edge.source === upstream && edge.target === downstream,
          );
        await commitFlow(next);
        if (read().selected === node.id) await select(null);
        const upstreamKind = kindAt(next, upstream);
        if (rejoined && downstream && upstreamKind)
          ctx.markChange({
            scope: 'flow',
            id: downstream,
            kind: 'changed',
            label: `← ${labels[upstreamKind]}`,
          });
        return {
          ok: true,
          summary: `已移除「${labels[kind]}」${rejoined ? '，前後節點已重新接上' : upstream && downstream ? '，前後節點需要重新接線' : ''}`,
          data: { kind, rejoined },
          anchor: rejoined && downstream ? `node:${downstream}` : null,
        };
      }),

    'flow.set_params': (args, ctx) =>
      editing(async () => {
        const state = read();
        const project = editableProject(state);
        if (typeof project === 'string') return failed(project);
        const kind = args.kind;
        if (!isKind(kind)) return failed('不支援的節點類型。');
        const node = findKind(state.flow, kind);
        if (!node) return failed(`流程中沒有「${labels[kind]}」節點。`);
        const { patch, ignored } = sanitizeParams(kind, args.params);
        const keys = Object.keys(patch) as NodeParamKey[];
        const allowed = NODE_PARAMS[kind] ?? [];
        if (!keys.length)
          return failed(
            allowed.length
              ? `「${labels[kind]}」可調整的參數：${allowed.join('、')}。`
              : `「${labels[kind]}」沒有可調整的參數。`,
          );
        const invalid = sizeIssue(kind, patch);
        if (invalid) return failed(invalid);
        const changes = paramChanges(
          node.data,
          { ...node.data, ...patch },
          keys,
        );
        if (!changes.length)
          return {
            ok: true,
            summary: `「${labels[kind]}」參數已是指定值`,
            data: { kind, unchanged: true },
            anchor: `node:${node.id}`,
          };
        closeOverlays();
        await select(node.id);
        await focusNode(ctx, node.id, changes[0]);
        const live = read();
        await commitFlow({
          ...live.flow,
          nodes: live.flow.nodes.map((item) =>
            item.id === node.id
              ? { ...item, data: { ...item.data, ...patch } }
              : item,
          ),
        });
        if (kind === 'preprocess' && typeof patch.size === 'number')
          syncTrainingSize(patch.size);
        ctx.markChange({
          scope: 'flow',
          id: node.id,
          kind: 'changed',
          label: changes.join(' · '),
        });
        return {
          ok: true,
          summary: `「${labels[kind]}」${changes.join('、')}`,
          data: {
            kind,
            changed: keys,
            ...(ignored.length ? { ignored } : {}),
          },
          anchor: `node:${node.id}`,
        };
      }),

    'flow.set_region': (args, ctx) =>
      editing(async () => {
        const state = read();
        const project = editableProject(state);
        if (typeof project === 'string') return failed(project);
        const target =
          args.target === 'roi' || args.target === 'template_roi'
            ? args.target
            : null;
        if (!target)
          return failed(
            '區域只能是 roi（檢查 ROI）或 template_roi（定位模板）。',
          );
        const rect = regionOf(isRecord(args.rect) ? args.rect : args);
        if (!rect) return failed('區域需為 0–1 的比例座標，且寬高大於 0。');
        const kind: Kind = target === 'roi' ? 'crop' : 'align';
        const node = findKind(state.flow, kind);
        const name = target === 'roi' ? '檢查 ROI' : '定位模板';
        const label = `${target === 'roi' ? 'ROI' : '模板'} ${percent(rect.w)}×${percent(rect.h)}`;
        closeOverlays();
        if (node) {
          await select(node.id);
          await focusNode(ctx, node.id, label);
        }
        set.setProject((current) =>
          current
            ? target === 'roi'
              ? { ...current, roi: rect }
              : { ...current, template_roi: rect }
            : current,
        );
        set.setDirty(true);
        await settled(() => read().project?.[target] === rect);
        if (node)
          ctx.markChange({
            scope: 'flow',
            id: node.id,
            kind: 'changed',
            label,
          });
        return {
          ok: true,
          summary: `${name}設為 x ${percent(rect.x)}、y ${percent(rect.y)}、寬 ${percent(rect.w)}、高 ${percent(rect.h)}${node ? '' : `；流程沒有「${labels[kind]}」節點，加入後才會生效`}`,
          data: { target, rect, ...(node ? {} : { node_missing: kind }) },
          anchor: node ? `node:${node.id}` : null,
        };
      }),

    'flow.connect': (args, ctx) =>
      editing(async () => {
        const state = read();
        const project = editableProject(state);
        if (typeof project === 'string') return failed(project);
        const { source, target } = args;
        if (!isKind(source) || !isKind(target))
          return failed('請用節點類型指定連線的兩端。');
        const from = findKind(state.flow, source);
        const to = findKind(state.flow, target);
        if (!from || !to)
          return failed(
            `流程中沒有「${labels[from ? target : source]}」節點。`,
          );
        if (from.id === to.id) return failed('節點不能連到自己。');
        if (
          state.flow.edges.some(
            (edge) => edge.source === from.id && edge.target === to.id,
          )
        )
          return {
            ok: true,
            summary: `「${labels[source]}」已連到「${labels[target]}」`,
            data: { source, target, existing: true },
            anchor: `node:${to.id}`,
          };
        // Image flows are a single chain: each node has one input and output.
        const outgoing = kindAt(
          state.flow,
          state.flow.edges.find((edge) => edge.source === from.id)?.target,
        );
        if (outgoing)
          return failed(
            `「${labels[source]}」已連到「${labels[outgoing]}」，圖片流程不支援分支；請先用 flow.disconnect 拆開。`,
          );
        const incoming = kindAt(
          state.flow,
          state.flow.edges.find((edge) => edge.target === to.id)?.source,
        );
        if (incoming)
          return failed(
            `「${labels[target]}」已有輸入「${labels[incoming]}」；請先用 flow.disconnect 拆開。`,
          );
        closeOverlays();
        await focusNode(
          ctx,
          to.id,
          `連接 ${labels[source]} → ${labels[target]}`,
        );
        const live = read();
        const base = `agent-${from.id}-${to.id}`;
        let id = base;
        for (
          let index = 1;
          live.flow.edges.some((edge) => edge.id === id);
          index += 1
        )
          id = `${base}-${index}`;
        await commitFlow({
          ...live.flow,
          edges: [...live.flow.edges, { id, source: from.id, target: to.id }],
        });
        ctx.markChange({
          scope: 'flow',
          id: to.id,
          kind: 'changed',
          label: `← ${labels[source]}`,
        });
        return {
          ok: true,
          summary: `已連接「${labels[source]}」→「${labels[target]}」`,
          data: { source, target },
          anchor: `node:${to.id}`,
        };
      }),

    'flow.disconnect': (args, ctx) =>
      editing(async () => {
        const state = read();
        const project = editableProject(state);
        if (typeof project === 'string') return failed(project);
        const { source, target } = args;
        if (!isKind(source) || !isKind(target))
          return failed('請用節點類型指定連線的兩端。');
        const from = findKind(state.flow, source);
        const to = findKind(state.flow, target);
        if (!from || !to)
          return failed(
            `流程中沒有「${labels[from ? target : source]}」節點。`,
          );
        const links = new Set(
          state.flow.edges
            .filter((edge) => edge.source === from.id && edge.target === to.id)
            .map((edge) => edge.id),
        );
        if (!links.size)
          return failed(
            `「${labels[source]}」與「${labels[target]}」之間沒有連線。`,
          );
        closeOverlays();
        await focusNode(
          ctx,
          to.id,
          `中斷 ${labels[source]} → ${labels[target]}`,
        );
        const live = read();
        await commitFlow({
          ...live.flow,
          edges: live.flow.edges.filter((edge) => !links.has(edge.id)),
        });
        ctx.markChange({
          scope: 'flow',
          id: to.id,
          kind: 'changed',
          label: `✕ ${labels[source]}`,
        });
        return {
          ok: true,
          summary: `已中斷「${labels[source]}」→「${labels[target]}」`,
          data: { source, target },
          anchor: `node:${to.id}`,
        };
      }),

    'flow.validate': async (_args, ctx) => {
      const state = read();
      if (!state.project) return failed(NO_PROJECT);
      const flow = state.flow;
      if (!flow.nodes.length) return failed('流程沒有節點。');
      // A reading beam sweeps the chain while the server checks the wiring.
      const sweep = animated()
        ? (async () => {
            for (const node of flowOrder(flow)) {
              if (ctx.signal.aborted) return;
              ctx.markChange({ scope: 'flow', id: node.id, kind: 'targeted' });
              await pause(70, ctx.signal);
            }
          })()
        : Promise.resolve();
      try {
        const result = await api<{ order?: string[] }>(
          '/validate',
          'POST',
          { workflow: flow },
          ctx.signal,
        );
        await sweep;
        const order = (result.order ?? [])
          .map((id) => kindAt(flow, id))
          .filter((kind): kind is Kind => !!kind);
        set.setError('');
        set.setMessage('流程節點與接線通過驗證');
        return {
          ok: true,
          summary: `流程接線通過驗證（${order.length} 個節點）`,
          data: { valid: true, chain: order.join('→') },
          anchor: anchorVisible('flow.validate') ? 'flow.validate' : null,
        };
      } catch (error) {
        await sweep;
        if (ctx.signal.aborted) throw error;
        // Reported as a failed step, so the fix that follows reads as a
        // visible self-correction in the timeline.
        const message = errorText(error);
        set.setMessage('');
        set.setError(message);
        return {
          ok: false,
          error: `流程檢查未通過：${message}`,
          data: { valid: false },
        };
      }
    },

    'flow.undo': (_args, ctx) =>
      editing(async () => {
        const state = read();
        const project = editableProject(state);
        if (typeof project === 'string') return failed(project);
        const key = state.workspaceKey;
        const stack = state.history[key];
        if (!stack?.length) return failed('沒有可復原的流程變更。');
        const restored = stack[stack.length - 1];
        const before = new Map(state.flow.nodes.map((node) => [node.id, node]));
        const kept = new Set(restored.nodes.map((node) => node.id));
        const dropped = state.flow.nodes.filter((node) => !kept.has(node.id));
        closeOverlays();
        if (dropped.length && animated()) {
          for (const node of dropped)
            ctx.markChange({ scope: 'flow', id: node.id, kind: 'removed' });
          await pause(AGENT_LEAVE_MS, ctx.signal);
        }
        set.setFlow(restored);
        set.setHistory((items) => ({
          ...items,
          [key]: (items[key] || []).slice(0, -1),
        }));
        set.setDirty(true);
        await settled(() => read().flow === restored);
        const notes = dropped.map(
          (node) => `移除「${labels[node.data.kind]}」`,
        );
        for (const node of restored.nodes) {
          const previous = before.get(node.id);
          if (!previous) {
            ctx.markChange({
              scope: 'flow',
              id: node.id,
              kind: 'added',
              label: '復原',
            });
            notes.push(`恢復「${labels[node.data.kind]}」`);
          } else if (
            JSON.stringify(previous.data) !== JSON.stringify(node.data)
          ) {
            ctx.markChange({
              scope: 'flow',
              id: node.id,
              kind: 'changed',
              label: '已復原',
            });
            notes.push(`還原「${labels[node.data.kind]}」設定`);
          }
        }
        const selected = read().selected;
        if (selected && !kept.has(selected)) await select(null);
        return {
          ok: true,
          summary: `已復原上一步${notes.length ? `：${notes.slice(0, 3).join('、')}` : '的連線或位置'}`,
          data: { chain: chainText(restored), undo_left: stack.length - 1 },
          anchor: anchorVisible('flow.undo') ? 'flow.undo' : null,
        };
      }),

    'flow.select_node': async (args, ctx) => {
      const state = read();
      if (!state.project) return failed(NO_PROJECT);
      // Selecting another node would unmount your open dialog.
      if (userDialog(state)) return failed(EDITING_DIALOG);
      const kind = args.kind;
      if (!isKind(kind)) return failed('不支援的節點類型。');
      const node = findKind(state.flow, kind);
      if (!node) return failed(`流程中沒有「${labels[kind]}」節點。`);
      closeOverlays();
      await select(node.id);
      await focusNode(ctx, node.id, `查看「${labels[kind]}」`);
      return {
        ok: true,
        summary: `已選取「${labels[kind]}」並開啟節點操作`,
        data: { kind },
        anchor: canvasVisible() ? 'flow.inspector' : null,
      };
    },

    'flow.set_images': (args, ctx) =>
      editing(async () => {
        const state = read();
        const project = editableProject(state, false);
        if (typeof project === 'string') return failed(project);
        const split: ImageSplit | null =
          args.split === 'train' ||
          args.split === 'calibration' ||
          args.split === 'test'
            ? args.split
            : null;
        if (!split)
          return failed('圖片集合只能是 train、calibration 或 test。');
        // Each workspace keeps its own image sets; test belongs to inference.
        if (split === 'test' && project.mode !== 'inference')
          return failed(
            '檢測圖片屬於檢測流程；請先交棒切換到檢測流程（flow.mode_inference）。',
          );
        if (split !== 'test' && project.mode !== 'train')
          return failed(
            '訓練與校準圖片屬於訓練流程；請先交棒切換到訓練流程（flow.mode_train）。',
          );
        const requested = textList(args.image_ids ?? args.images);
        const available = new Set(project.images.map((image) => image.id));
        const ids = requested.filter((id) => available.has(id));
        if (!ids.length)
          return failed('找不到指定的圖片；請先查詢可用的圖片參照。');
        // Training and calibration of one workspace must stay disjoint. The
        // unsaved draft is what training saves, so check it here; the leak
        // would otherwise only surface at calibration, after training.
        const other: ImageSplit | null =
          split === 'train'
            ? 'calibration'
            : split === 'calibration'
              ? 'train'
              : null;
        if (other) {
          const taken = new Set(project.image_sets[other]);
          const overlap = project.images.filter(
            (image) => taken.has(image.id) && ids.includes(image.id),
          );
          if (overlap.length) {
            const names = overlap
              .slice(0, 3)
              .map((image) => image.name)
              .join('、');
            const more = overlap.length > 3 ? `等 ${overlap.length} 張` : '';
            return failed(
              `「${names}」${more}已是${SPLIT_NAMES[other]}；同一張圖片不能同時用於訓練與校準，請改選其他圖片，或先調整${SPLIT_NAMES[other]}。`,
            );
          }
        }
        const node = findKind(state.flow, SPLIT_NODES[split]);
        const label = `${SPLIT_NAMES[split]} ${project.image_sets[split].length}→${ids.length} 張`;
        closeOverlays();
        if (node) {
          await select(node.id);
          await focusNode(ctx, node.id, label);
        }
        const live = read().project;
        if (live?.id !== project.id) return failed('專案已切換。');
        // Training uses its whole collection; other splits select within it.
        const collections = nodeCollections(live);
        collections[split] =
          split === 'train'
            ? ids
            : [...new Set([...collections[split], ...ids])];
        const sets: ImageSets = { ...live.image_sets };
        sets[split] = ids;
        const next: Project = {
          ...live,
          image_collections: collections,
          image_sets: sets,
        };
        set.setProject(next);
        set.setDirty(true);
        await settled(() => read().project === next);
        if (node)
          ctx.markChange({
            scope: 'flow',
            id: node.id,
            kind: 'changed',
            label,
          });
        const eligible =
          split === 'test'
            ? inferenceSelection(
                nodeImages(next, 'test'),
                read().inferenceSources,
                '',
                ids,
                next.golden_id,
              ).imageIds.length
            : ids.length;
        const missing = requested.length - ids.length;
        const excluded = ids.length - eligible;
        return {
          ok: true,
          summary: `${SPLIT_NAMES[split]}設為 ${ids.length} 張${excluded ? `（其中 ${excluded} 張已用於訓練或校準，檢測時會排除）` : ''}`,
          data: {
            split,
            selected: ids.length,
            ...(missing ? { missing } : {}),
            ...(excluded ? { excluded } : {}),
          },
          anchor: node ? `node:${node.id}` : null,
        };
      }),

    'training.set_config': (args, ctx) =>
      editing(async () => {
        const state = read();
        const project = editableProject(state);
        if (typeof project === 'string') return failed(project);
        const patch = trainingPatch(isRecord(args.patch) ? args.patch : args);
        const keys = Object.keys(patch) as TrainingKey[];
        if (!keys.length) return failed('沒有可套用的訓練設定。');
        const ignored = keys.filter((key) =>
          IGNORED_TRAINING[project.method]?.includes(key),
        );
        if (ignored.length)
          return failed(
            `${methodName(project.method)}不使用${ignored
              .map((key) => TRAINING_NAMES[key])
              .join('、')}，設定了也不會影響訓練。`,
          );
        if (
          patch.size !== undefined &&
          (patch.size % 32 !== 0 || patch.size < 64 || patch.size > 1024)
        )
          return failed('模型輸入尺寸需為 64–1024 之間的 32 倍數。');
        const before: TrainingConfig = {
          ...defaultTraining,
          ...project.training,
        };
        const planned = trainingChanges(before, { ...before, ...patch }, keys);
        if (!planned.length)
          return {
            ok: true,
            summary: '訓練設定已是指定值',
            data: { unchanged: true },
          };
        closeOverlays();
        const node =
          state.flow.nodes.find((item) =>
            MODEL_TRAINING_KINDS.includes(item.data.kind),
          ) ??
          state.flow.nodes.find(
            (item) => trainingNodeAction(item.data.kind) === 'train',
          );
        if (node) await select(node.id);
        await frames(1);
        env.training()?.reveal?.('train');
        await frames(2);
        const field = `training.field.${keys[0]}`;
        if (canvasVisible() && anchorVisible(field))
          await ctx.focus(field, planned[0]);
        else if (node) await focusNode(ctx, node.id, planned[0]);
        const panel = env.training();
        const outcome: unknown = panel?.setConfig
          ? panel.setConfig(patch)
          : applyTraining(patch);
        if (isRecord(outcome) && outcome.ok === false)
          return failed(text(outcome.error) || '目前無法修改訓練設定。');
        await settled(() => read().project?.training !== project.training, 600);
        const after: TrainingConfig = {
          ...defaultTraining,
          ...read().project?.training,
        };
        const changes = trainingChanges(before, after, keys);
        if (node && changes.length)
          ctx.markChange({
            scope: 'flow',
            id: node.id,
            kind: 'changed',
            label: changes.join(' · '),
          });
        const preprocess = findKind(read().flow, 'preprocess');
        if (preprocess && after.size !== before.size)
          ctx.markChange({
            scope: 'flow',
            id: preprocess.id,
            kind: 'changed',
            label: `尺寸 ${before.size}→${after.size}`,
          });
        return {
          ok: true,
          summary: changes.length
            ? `訓練設定：${changes.join('、')}`
            : '訓練設定未變更',
          data: {
            training: Object.fromEntries(keys.map((key) => [key, after[key]])),
          },
          anchor: anchorVisible(field)
            ? field
            : node
              ? `node:${node.id}`
              : null,
        };
      }),

    'calibration.set_rules': (args, ctx) =>
      editing(async () => {
        const state = read();
        const project = editableProject(state);
        if (typeof project === 'string') return failed(project);
        const patch = rulesPatch(isRecord(args.patch) ? args.patch : args);
        const keys = Object.keys(patch) as RuleKey[];
        if (!keys.length) return failed('沒有可套用的判定規則。');
        const node = findKind(state.flow, 'validation');
        if (!node) return failed('流程沒有「驗證與校準」節點。');
        closeOverlays();
        await select(node.id);
        await frames(1);
        env.training()?.reveal?.('calibrate');
        await frames(2);
        const panel = env.training();
        if (!panel?.setRules) return failed('校準面板尚未就緒，請稍候再試。');
        const before = rulesFrom(panel.getState?.(), project);
        const changes = ruleChanges(before, patch, keys);
        const anchor = keys.every((key) => key === 'confidence')
          ? 'calibration.confidence'
          : 'calibration.threshold';
        const label =
          changes[0] ?? `${RULE_NAMES[keys[0]]} ${String(patch[keys[0]])}`;
        if (canvasVisible() && anchorVisible(anchor))
          await ctx.focus(anchor, label);
        else await focusNode(ctx, node.id, label);
        const outcome: unknown = env.training()?.setRules?.(patch);
        if (isRecord(outcome) && outcome.ok === false)
          return failed(text(outcome.error) || '目前無法調整判定規則。');
        ctx.markChange({
          scope: 'flow',
          id: node.id,
          kind: 'changed',
          label: changes.join(' · ') || label,
        });
        return {
          ok: true,
          summary: changes.length
            ? `判定規則：${changes.join('、')}`
            : '判定規則已是指定值',
          data: { rules: patch },
          anchor: anchorVisible(anchor) ? anchor : `node:${node.id}`,
        };
      }),
  };

  // Handoff preparers reveal the real control for a persistent action and
  // return the anchor to spotlight; the user's own click completes it.
  async function revealStage(requested: StageAnchor) {
    if (userDialog(read())) return holdForDialog(requested);
    closeOverlays();
    const project = read().project;
    if (!project) return null;
    if (project.mode !== 'train') return 'flow.mode.train';
    const panel = env.training()?.getState?.();
    const anchor = panel ? readyStage(requested, panel, project) : requested;
    if (anchor === 'data') return uploadHandoff('train');
    const action = STAGE_ACTIONS[anchor];
    const node =
      (await selectWhere((kind) =>
        action === 'train'
          ? MODEL_TRAINING_KINDS.includes(kind)
          : trainingNodeAction(kind) === action,
      )) ?? (await selectWhere((kind) => trainingNodeAction(kind) === action));
    await frames(1);
    env.training()?.reveal?.(action);
    if (node)
      useAgentUi
        .getState()
        .markChange({ scope: 'flow', id: node.id, kind: 'targeted' });
    await waitForAnchor(anchor);
    return anchor;
  }

  function modeHandoff(mode: WorkspaceMode) {
    closeOverlays();
    const project = read().project;
    if (project?.mode === mode) {
      // Already there: report it once the handoff is shown instead of waiting
      // for a click on the active tab, which would change nothing.
      const target =
        mode === 'train' ? 'flow.mode_train' : 'flow.mode_inference';
      setTimeout(
        () => notifyAgentHandoff(target, { project_id: project.id }),
        900,
      );
    }
    return `flow.mode.${mode}`;
  }

  async function uploadHandoff(requested: string | undefined) {
    if (userDialog(read())) return holdForDialog('images.upload');
    closeOverlays();
    const project = read().project;
    if (!project) return null;
    const split: ImageSplit =
      requested === 'train' ||
      requested === 'calibration' ||
      requested === 'test'
        ? requested
        : project.mode === 'train'
          ? 'train'
          : 'test';
    if (split === 'test' && project.mode !== 'inference')
      return 'flow.mode.inference';
    if (split !== 'test' && project.mode !== 'train') return 'flow.mode.train';
    if (split === 'calibration') {
      const node = await selectWhere((kind) => kind === 'validation');
      await frames(1);
      env.training()?.reveal?.('calibrate');
      if (await waitForAnchor('calibration.upload', 700))
        return 'calibration.upload';
      return node ? `node:${node.id}` : null;
    }
    const node = await selectWhere((kind) => kind === SPLIT_NODES[split]);
    if (!node) return null;
    // Supervised datasets are imported in the training panel instead.
    if (split === 'train' && project.method !== 'patchcore')
      return 'flow.inspector';
    set.setOperationByAgent(true);
    set.setOperationDialog(`${read().workspaceKey}:${node.id}`);
    return (await waitForAnchor('images.upload', 1500))
      ? 'images.upload'
      : 'node-dialog.open';
  }

  const preparers: [HandoffTarget, HandoffPreparer][] = [
    [
      'project.save',
      async () => {
        closeOverlays();
        return 'project.save';
      },
    ],
    [
      'project.create',
      async (prefill) => {
        // The create dialog would stack on yours and close it on a click.
        const state = read();
        if (userDialog(state)) return holdForDialog('project.create');
        // A new project opens at once and drops this project's unsaved
        // drafts, so their save button comes first.
        if (state.project && state.dirty) {
          await navigate('flow.models');
          return 'project.save';
        }
        const unsaved = unsavedApplication();
        if (unsaved) {
          await navigate('flow.application');
          return unsaved.anchor;
        }
        closeOverlays();
        const name = (prefill.name ?? '').trim().slice(0, 100);
        set.setNewName(name);
        set.setCreateOpen(true);
        const anchor = name ? 'project.create.submit' : 'project.create.name';
        await waitForAnchor(anchor, 1200);
        return anchor;
      },
    ],
    ['flow.mode_train', async () => modeHandoff('train')],
    ['flow.mode_inference', async () => modeHandoff('inference')],
    ['training.start', () => revealStage('training.start')],
    ['calibration.run', () => revealStage('calibration.run')],
    ['calibration.save', () => revealStage('calibration.save')],
    [
      'version.publish',
      async (prefill) => {
        const anchor = await revealStage('publish.save');
        if (anchor !== 'publish.save') return anchor;
        const panel = env.training();
        const name = (prefill.name ?? '').trim().slice(0, 100);
        if (name) panel?.setVersionName?.(name);
        // Saving needs a version name; without one, start at the field.
        return name || panel?.getState?.().versionName.trim()
          ? anchor
          : 'publish.version-name';
      },
    ],
    [
      'version.activate',
      async () => {
        closeOverlays();
        if (read().project?.mode !== 'inference') return 'flow.mode.inference';
        await waitForAnchor('flow.version-select');
        return 'flow.version-select';
      },
    ],
    ['images.upload', (prefill) => uploadHandoff(prefill.split)],
  ];

  return {
    commands: Object.fromEntries(
      Object.entries(commands).map(([name, handler]) => [
        name,
        guarded(handler),
      ]),
    ),
    navigate,
    view,
    preparers,
  };
}
