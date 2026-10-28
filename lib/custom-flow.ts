import type { Edge, Node } from '@xyflow/react';
import type { Rect } from '@/lib/inspection';

export type JsonObject = Record<string, unknown>;
export type ParameterSchema = {
  type?: string;
  title?: string;
  description?: string;
  format?: string;
  default?: unknown;
  enum?: (string | number | boolean)[];
  minimum?: number;
  maximum?: number;
  properties?: Record<string, ParameterSchema>;
  items?: ParameterSchema;
  required?: string[];
  [key: string]: unknown;
};
export type CustomDefinition = {
  id?: string;
  version?: number;
  provenance?: { kind: 'bundled' | 'user'; library?: string };
  name: string;
  description: string;
  code: string;
  code_hash?: string;
  params_schema: ParameterSchema;
  input_schema?: ParameterSchema;
  output_schema: ParameterSchema;
  initial_state: JsonObject;
  tests: { payload: JsonObject; expected?: JsonObject }[];
  origin?: string;
};
const bundledDefinitionIds = new Set([
  'application-line-crossing',
  'application-product-count',
  'application-classification-decision',
  'application-line-contact-count',
]);

export function isBundledDefinition(
  definition: Pick<CustomDefinition, 'id' | 'provenance'> | undefined,
): boolean {
  return (
    definition?.provenance?.kind === 'bundled' ||
    (definition?.id !== undefined && bundledDefinitionIds.has(definition.id))
  );
}
export type CustomTestResult = {
  passed: boolean;
  results: unknown[];
  error?: string | null;
  elapsed_ms?: number;
};
export type AgentRequiredCheck = 'crossing' | 'count' | 'classification';
export type AgentClarifyingQuestion = {
  id: string;
  question: string;
  options: string[];
};
// Gemini tokens spent by one generator request (summed over its attempts).
export type AgentNodeUsage = {
  prompt: number;
  cached: number;
  output: number;
  thoughts: number;
};

export type AgentNodeReply = {
  usage?: AgentNodeUsage;
  drafts?: JsonObject[];
  diagnostics?: JsonObject[];
  attempts?: JsonObject[];
  definitions: CustomDefinition[];
  questions?: AgentClarifyingQuestion[];
  explanation: string;
  tests: CustomTestResult[];
  passed: boolean;
  provider: string;
  model: string;
  error?: string | null;
  required_checks?: AgentRequiredCheck[];
  guidance_version?: string;
};
export type PipelineKind =
  | 'input'
  | 'detection_roi'
  | 'detector'
  | 'tracker'
  | 'object_crop'
  | 'preprocess'
  | 'classifier'
  | 'custom_logic'
  | 'result';
export type PipelineNode = Node<
  {
    kind: PipelineKind;
    label?: string;
    artifact_id?: string;
    version_id?: string;
    definition_id?: string;
    definition_version?: number;
    params: JsonObject;
  },
  'pipeline'
>;
export type Pipeline = {
  id: string;
  project_id: string;
  name: string;
  version: number;
  nodes: PipelineNode[];
  edges: Edge[];
};
export type FramePayload = {
  frame: {
    session_id: string;
    run_epoch: string;
    frame_id: number;
    timestamp: number;
    width: number;
    height: number;
    source: unknown;
  };
  objects: {
    object_id: string;
    track_id?: string | number;
    observed: boolean;
    bbox: number[];
    confidence: number;
    label: string;
    decision_label?: string;
    route?: string;
    reason?: string;
    classification?: {
      label: string;
      confidence: number;
      classes: { name: string; confidence: number }[];
      decision?: 'OK' | 'NG' | 'UNKNOWN' | 'UNSCORED';
      confidence_passed?: boolean;
    };
  }[];
  outputs: JsonObject;
  events: JsonObject[];
  metrics: JsonObject;
  node_timings_ms?: Record<string, number>;
};
export type RealtimeSession = {
  id: string;
  project_id: string;
  pipeline_id: string;
  source: {
    kind: 'camera' | 'video';
    index?: number;
    driver?: 'usb' | 'flir';
    video_id?: string;
  };
  status: string;
  error?: string | null;
  run_epoch: string;
  frame_id: number;
  processed_frames: number;
  dropped_frames: number;
  elapsed_ms: number;
  last_result: FramePayload | null;
  last_frame_at?: number;
  preview_url?: string | null;
  event_history?: JsonObject[];
  events_omitted?: number;
};
export type LineParameter = { x1: number; y1: number; x2: number; y2: number };
export const pipelineLabels: Record<PipelineKind, string> = {
  input: '影像輸入',
  detection_roi: '檢測 ROI',
  detector: '物件偵測',
  tracker: '物件追蹤',
  object_crop: '逐件裁切',
  preprocess: '模型前處理',
  classifier: '分類模型',
  custom_logic: '自訂功能節點',
  result: '結果輸出',
};
export const pipelineDescriptions: Record<PipelineKind, string> = {
  input: '接收單張圖片或相機影格。',
  detection_roi: '物件偵測使用整張影像，只保留完整位於 ROI 內的偵測框。',
  detector: '使用既有偵測模型，輸出原圖座標中的產品框。',
  tracker: '追蹤同一件產品，讓碰線或跨線計數避免重複累加。',
  object_crop: '依每個產品框裁切，保留原圖座標與 track_id。',
  preprocess: '調整影像／產品裁切尺寸；模型沿用自己的訓練設定。',
  classifier: '分類整張影像或逐件裁切的產品，保留各件產品身分。',
  custom_logic: '依需求判斷、計數或整理結果，可請 Agent 建立與修改。',
  result: '呈現上游物件、事件及各節點的指標快照。',
};

export function errorText(error: unknown): string {
  return error instanceof Error ? error.message : '操作失敗，請重試';
}

export function schemaDefaults(schema: ParameterSchema): JsonObject {
  return Object.fromEntries(
    Object.entries(schema.properties ?? {})
      .filter(([, property]) => property.default !== undefined)
      .map(([key, property]) => [key, property.default]),
  );
}

export function isLine(value: unknown): value is LineParameter {
  if (!value || typeof value !== 'object') return false;
  return ['x1', 'y1', 'x2', 'y2'].every(
    (key) => typeof (value as JsonObject)[key] === 'number',
  );
}

export function isDetectionRoi(value: unknown): value is Rect {
  if (!value || typeof value !== 'object') return false;
  const roi = value as Rect;
  return (
    [roi.x, roi.y, roi.w, roi.h].every(Number.isFinite) &&
    roi.x >= 0 &&
    roi.y >= 0 &&
    roi.w > 0 &&
    roi.h > 0 &&
    roi.x + roi.w <= 1 + 1e-9 &&
    roi.y + roi.h <= 1 + 1e-9
  );
}

export function upstreamDetectionRoi(
  nodes: PipelineNode[],
  edges: { source: string; target: string }[],
  nodeId: string,
): Rect | undefined {
  const visited = new Set<string>();
  let current = nodeId;
  while (!visited.has(current)) {
    visited.add(current);
    const incoming = edges.filter((edge) => edge.target === current);
    if (incoming.length !== 1) return undefined;
    const source = nodes.find((node) => node.id === incoming[0].source);
    if (!source) return undefined;
    if (source.data.kind === 'detection_roi') {
      const roi =
        source.data.params.roi === undefined
          ? { x: 0, y: 0, w: 1, h: 1 }
          : source.data.params.roi;
      return isDetectionRoi(roi) ? roi : undefined;
    }
    current = source.id;
  }
  return undefined;
}

export function reconcileParams(
  schema: ParameterSchema,
  previous: JsonObject,
): JsonObject {
  const preserved =
    schema.additionalProperties === false
      ? Object.fromEntries(
          Object.entries(previous).filter(
            ([key]) => key in (schema.properties ?? {}),
          ),
        )
      : previous;
  return { ...schemaDefaults(schema), ...preserved };
}

export function upstreamClassifierId(
  nodes: PipelineNode[],
  edges: { source: string; target: string }[],
  nodeId: string,
): string | undefined {
  const visited = new Set<string>();
  let current = nodeId;
  while (!visited.has(current)) {
    visited.add(current);
    const incoming = edges.filter((edge) => edge.target === current);
    if (incoming.length !== 1) return undefined;
    const source = nodes.find((node) => node.id === incoming[0].source);
    if (!source || source.data.kind === 'detector') return undefined;
    if (source.data.kind === 'classifier') return source.data.artifact_id;
    current = source.id;
  }
  return undefined;
}

export function validatePipeline(
  nodes: PipelineNode[],
  edges: Edge[],
): string[] {
  const errors: string[] = [];
  const input = nodes.filter((node) => node.data.kind === 'input');
  const result = nodes.filter((node) => node.data.kind === 'result');
  if (input.length !== 1) errors.push('請加入且只保留一個影像輸入節點。');
  if (result.length !== 1) errors.push('請加入且只保留一個結果輸出節點。');
  const ids = new Set(nodes.map((node) => node.id));
  for (const edge of edges) {
    if (!ids.has(edge.source) || !ids.has(edge.target))
      errors.push('連線指向不存在的節點。');
  }
  for (const node of nodes) {
    const incoming = edges.filter((edge) => edge.target === node.id).length;
    const outgoing = edges.filter((edge) => edge.source === node.id).length;
    if (
      incoming !== (node.data.kind === 'input' ? 0 : 1) ||
      outgoing !== (node.data.kind === 'result' ? 0 : 1)
    )
      errors.push(
        `${node.data.label ?? pipelineLabels[node.data.kind]}：請連成單一路徑，每個接點只能有一條線。`,
      );
    if (
      ['detector', 'classifier'].includes(node.data.kind) &&
      !node.data.artifact_id &&
      !node.data.version_id
    )
      errors.push(`${pipelineLabels[node.data.kind]}：請指定模型。`);
    if (
      node.data.kind === 'custom_logic' &&
      (!node.data.definition_id || !node.data.definition_version)
    )
      errors.push('自訂節點尚未綁定已保存的程式版本。');
  }
  const visited = new Set<string>();
  let current = input[0];
  let detected = false;
  let imageChanged = false;
  let roiCount = 0;
  while (current && !visited.has(current.id)) {
    visited.add(current.id);
    if (current.data.kind === 'detection_roi') {
      roiCount++;
      if (imageChanged)
        errors.push('檢測 ROI 請放在物件偵測、模型前處理及分類模型之前。');
      if (
        !isDetectionRoi(
          current.data.params.roi === undefined
            ? { x: 0, y: 0, w: 1, h: 1 }
            : current.data.params.roi,
        )
      )
        errors.push('檢測 ROI 請框選畫面內有寬度與高度的區域。');
    }
    if (current.data.kind === 'classifier' && roiCount && !detected)
      errors.push('檢測 ROI 後請先物件偵測，再逐件裁切及分類。');
    if (['detector', 'preprocess', 'classifier'].includes(current.data.kind))
      imageChanged = true;
    if (['object_crop', 'tracker'].includes(current.data.kind) && !detected)
      errors.push(`${pipelineLabels[current.data.kind]}需要上游物件偵測。`);
    if (current.data.kind === 'detector') detected = true;
    const next = edges.find((edge) => edge.source === current.id)?.target;
    current = nodes.find((node) => node.id === next)!;
  }
  if (roiCount > 1) errors.push('每條流程只能放置一個檢測 ROI。');
  if (roiCount && !detected) errors.push('檢測 ROI 需要連接下游物件偵測。');
  if (visited.size !== nodes.length)
    errors.push('流程包含未連接的節點或迴圈。');
  return [...new Set(errors)];
}

// ---------------------------------------------------------------------------
// Application canvas editing helpers shared by the workbench UI and the
// Agent commands that drive it. Node references are a node id, a kind that
// occurs once, or `kind#n` (the n-th node of that kind in canvas order).

// Parameters of built-in nodes; custom nodes use their own params_schema.
// Mirrors backend/pipeline_runtime.py NATIVE_PARAMS and its value ranges.
export const pipelineBuiltinSchemas: Partial<
  Record<PipelineKind, Record<string, ParameterSchema>>
> = {
  detection_roi: {
    roi: {
      type: 'object',
      format: 'detection_roi',
      title: '檢測區域',
      default: { x: 0, y: 0, w: 1, h: 1 },
    },
  },
  detector: {
    class_agnostic_nms: {
      type: 'boolean',
      title: '跨類別合併高度重疊框（計數用）',
      default: false,
    },
    confidence: {
      type: 'number',
      title: '最低信心',
      default: 0.25,
      minimum: 0,
      maximum: 1,
    },
    iou: {
      type: 'number',
      title: '重疊框抑制 IoU',
      default: 0.7,
      minimum: 0,
      maximum: 1,
    },
  },
  tracker: {
    class_agnostic: {
      type: 'boolean',
      title: '類別變動時保留同一物件編號',
      default: false,
    },
    iou_threshold: {
      type: 'number',
      title: '配對 IoU 門檻',
      default: 0.1,
      minimum: 0,
      maximum: 1,
    },
    max_missed: {
      type: 'integer',
      title: '保留遺失影格數',
      default: 8,
      minimum: 0,
      maximum: 300,
    },
    max_distance: {
      type: 'number',
      title: '最大配對距離（原圖對角線比例）',
      default: 0.15,
      minimum: 0,
      maximum: 1,
    },
  },
  object_crop: {
    padding: {
      type: 'number',
      title: '邊界留白比例',
      default: 0,
      minimum: 0,
      maximum: 1,
    },
  },
  preprocess: {
    size: {
      type: 'integer',
      title: '前處理縮放尺寸',
      default: 224,
      minimum: 16,
      maximum: 2048,
    },
  },
};

// Kinds a linear application flow may contain only once (backend graph rules).
export const pipelineSingletonKinds: readonly PipelineKind[] = [
  'input',
  'detection_roi',
  'detector',
  'tracker',
  'object_crop',
  'result',
];

// Footprint used for layout and camera framing before React Flow measures.
export const PIPELINE_NODE_BOX = { width: 214, height: 90 };

export function isJsonObject(value: unknown): value is JsonObject {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

export function isPipelineKind(value: unknown): value is PipelineKind {
  return typeof value === 'string' && Object.hasOwn(pipelineLabels, value);
}

export function pipelineNodeTitle(node: PipelineNode): string {
  return node.data.label || pipelineLabels[node.data.kind];
}

export function pipelineNodeRef(
  nodes: PipelineNode[],
  node: PipelineNode,
): string {
  const same = nodes.filter((item) => item.data.kind === node.data.kind);
  if (same.length <= 1) return node.data.kind;
  return `${node.data.kind}#${same.findIndex((item) => item.id === node.id) + 1}`;
}

export function resolvePipelineNode(
  nodes: PipelineNode[],
  value: unknown,
): { node: PipelineNode } | { error: string } {
  const listing = () =>
    nodes.map((node) => pipelineNodeRef(nodes, node)).join('、') ||
    '（畫布沒有節點）';
  if (typeof value !== 'string' || !value.trim())
    return { error: `缺少節點參照；目前節點：${listing()}` };
  const ref = value.trim().replace(/^pnode:/, '');
  const byId = nodes.find((node) => node.id === ref);
  if (byId) return { node: byId };
  const numbered = /^([a-z_]+)\s*#\s*(\d{1,3})$/i.exec(ref);
  const kind = (numbered ? numbered[1] : ref).toLowerCase();
  if (isPipelineKind(kind)) {
    const same = nodes.filter((node) => node.data.kind === kind);
    if (numbered) {
      const node = same[Number(numbered[2]) - 1];
      if (node) return { node };
    } else if (same.length === 1) return { node: same[0] };
    else if (same.length > 1)
      return {
        error: `畫布有 ${same.length} 個 ${kind} 節點，請改用 ${same
          .map((_, index) => `${kind}#${index + 1}`)
          .join('、')}`,
      };
  }
  const byLabel = nodes.filter((node) => pipelineNodeTitle(node) === ref);
  if (byLabel.length === 1) return { node: byLabel[0] };
  return {
    error: `找不到節點「${ref.slice(0, 40)}」；目前節點：${listing()}`,
  };
}

// Nodes in data-flow order from the input node, plus anything not reached.
export function pipelineChain(
  nodes: PipelineNode[],
  edges: { source: string; target: string }[],
) {
  const order: PipelineNode[] = [];
  const seen = new Set<string>();
  let current =
    nodes.find((node) => node.data.kind === 'input') ??
    nodes.find((node) => !edges.some((edge) => edge.target === node.id));
  while (current && !seen.has(current.id)) {
    const node: PipelineNode = current;
    seen.add(node.id);
    order.push(node);
    const next = edges.find((edge) => edge.source === node.id)?.target;
    current = nodes.find((item) => item.id === next);
  }
  return { order, unlinked: nodes.filter((node) => !seen.has(node.id)) };
}

export function pipelineChainText(
  nodes: PipelineNode[],
  edges: { source: string; target: string }[],
): string {
  if (!nodes.length) return '（空白畫布）';
  const { order, unlinked } = pipelineChain(nodes, edges);
  const ref = (node: PipelineNode) => pipelineNodeRef(nodes, node);
  const chain = order.map(ref).join(' → ');
  return unlinked.length
    ? `${chain}；未連接：${unlinked.map(ref).join('、')}`
    : chain;
}

// Short, user-facing reason a node blocks saving (null when it looks fine).
export function pipelineNodeProblem(
  node: PipelineNode,
  edges: { source: string; target: string }[],
): string | null {
  const { kind } = node.data;
  if (
    (kind === 'detector' || kind === 'classifier') &&
    !node.data.artifact_id &&
    !node.data.version_id
  )
    return '缺模型';
  if (
    kind === 'custom_logic' &&
    (!node.data.definition_id || !node.data.definition_version)
  )
    return '未綁定版本';
  const incoming = edges.filter((edge) => edge.target === node.id).length;
  const outgoing = edges.filter((edge) => edge.source === node.id).length;
  if (
    incoming !== (kind === 'input' ? 0 : 1) ||
    outgoing !== (kind === 'result' ? 0 : 1)
  )
    return '待連接';
  if (
    kind === 'detection_roi' &&
    node.data.params.roi !== undefined &&
    !isDetectionRoi(node.data.params.roi)
  )
    return 'ROI 無效';
  return null;
}

type ParamValueCheck =
  | { ok: true; value: unknown }
  | { ok: false; error: string };

function lenientNumber(value: unknown) {
  return typeof value === 'string' && value.trim() !== ''
    ? Number(value)
    : value;
}

function checkParamValue(
  key: string,
  schema: ParameterSchema,
  raw: unknown,
): ParamValueCheck {
  const name = schema.title ? `${schema.title}（${key}）` : key;
  const fail = (rule: string): ParamValueCheck => ({
    ok: false,
    error: `${name}${rule}`,
  });
  if (schema.format === 'detection_roi') {
    if (!isDetectionRoi(raw))
      return fail('需為 0–1 的 {x, y, w, h}，寬高大於 0 且不可超出畫面');
    return { ok: true, value: { x: raw.x, y: raw.y, w: raw.w, h: raw.h } };
  }
  if (schema.type === 'line' || schema.format === 'line') {
    if (
      !isLine(raw) ||
      ![raw.x1, raw.y1, raw.x2, raw.y2].every(
        (value) => Number.isFinite(value) && value >= 0 && value <= 1,
      )
    )
      return fail('需為 0–1 的 {x1, y1, x2, y2} 端點');
    if (raw.x1 === raw.x2 && raw.y1 === raw.y2)
      return fail('的兩個端點不可重疊');
    return {
      ok: true,
      value: { x1: raw.x1, y1: raw.y1, x2: raw.x2, y2: raw.y2 },
    };
  }
  if (schema.enum) {
    const match = schema.enum.find(
      (item) => item === raw || String(item) === String(raw),
    );
    return match === undefined
      ? fail(`只能是：${schema.enum.join('、')}`)
      : { ok: true, value: match };
  }
  switch (schema.type) {
    case 'boolean':
      if (typeof raw === 'boolean') return { ok: true, value: raw };
      if (raw === 'true' || raw === 'false')
        return { ok: true, value: raw === 'true' };
      return fail('必須是 true 或 false');
    case 'number':
    case 'integer': {
      const value = lenientNumber(raw);
      if (typeof value !== 'number' || !Number.isFinite(value))
        return fail('必須是數字');
      if (schema.type === 'integer' && !Number.isInteger(value))
        return fail('必須是整數');
      if (
        (schema.minimum !== undefined && value < schema.minimum) ||
        (schema.maximum !== undefined && value > schema.maximum)
      )
        return fail(
          `需介於 ${schema.minimum ?? '−∞'} 到 ${schema.maximum ?? '∞'}`,
        );
      return { ok: true, value };
    }
    case 'string':
      return typeof raw === 'string' && raw.length <= 2000
        ? { ok: true, value: raw }
        : fail('必須是文字');
    case 'object':
      if (!isJsonObject(raw)) return fail('必須是物件');
      if (
        key === 'thresholds' &&
        Object.values(raw).some(
          (value) =>
            typeof value !== 'number' ||
            !Number.isFinite(value) ||
            value < 0 ||
            value > 1,
        )
      )
        return fail('的每個門檻必須是 0–1 數值');
      if (
        key === 'routes' &&
        Object.values(raw).some(
          (value) => typeof value !== 'string' || !value.trim(),
        )
      )
        return fail('的每個類別都要對應非空白的通道名稱');
      return { ok: true, value: raw };
    case 'array':
      return Array.isArray(raw) ? { ok: true, value: raw } : fail('必須是陣列');
    default:
      return { ok: true, value: raw };
  }
}

// Validates an Agent parameter patch against a node's schema. `null` values
// are kept so callers can reset that parameter to its default.
export function checkPipelineParams(
  fields: Record<string, ParameterSchema>,
  patch: JsonObject,
  owner: string,
): { ok: true; params: JsonObject } | { ok: false; error: string } {
  const keys = Object.keys(fields);
  const params: JsonObject = {};
  for (const [key, raw] of Object.entries(patch)) {
    const schema = fields[key];
    if (!schema)
      return {
        ok: false,
        error: keys.length
          ? `「${owner}」沒有參數「${key}」；可用：${keys.join('、')}`
          : `「${owner}」沒有可調整的參數`,
      };
    if (raw === null) {
      params[key] = null;
      continue;
    }
    const checked = checkParamValue(key, schema, raw);
    if (!checked.ok) return checked;
    params[key] = checked.value;
  }
  return { ok: true, params };
}

export function formatPipelineNumber(value: unknown): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—';
  return Number.isInteger(value) ? String(value) : String(+value.toFixed(3));
}

const percentText = (value: number) => `${Math.round(value * 100)}%`;

// One short diff label for a canvas badge, e.g. 「最低信心 0.25→0.4」.
export function pipelineParamDiff(
  fields: Record<string, ParameterSchema>,
  before: JsonObject,
  after: JsonObject,
  keys: string[],
): string {
  const read = (params: JsonObject, key: string) =>
    params[key] ?? fields[key]?.default;
  const changed = keys.filter(
    (key) =>
      JSON.stringify(read(before, key)) !== JSON.stringify(read(after, key)),
  );
  if (!changed.length) return '設定未變';
  const key = changed[0];
  const schema = fields[key] ?? {};
  const title = schema.title && schema.title.length <= 8 ? schema.title : key;
  const next = read(after, key);
  let text: string;
  if (schema.format === 'detection_roi' && isDetectionRoi(next))
    text = `ROI ${percentText(next.w)}×${percentText(next.h)}`;
  else if (isLine(next)) text = `${title}已移動`;
  else if (typeof next === 'number')
    text = `${title} ${formatPipelineNumber(read(before, key))}→${formatPipelineNumber(next)}`;
  else if (typeof next === 'boolean') text = `${title} ${next ? '開' : '關'}`;
  else if (typeof next === 'string') text = `${title} → ${next.slice(0, 12)}`;
  else text = `${title}已更新`;
  return changed.length > 1 ? `${text} 等 ${changed.length} 項` : text;
}

// Readable value for parameter summaries (percentages for spatial values).
export function describePipelineValue(
  schema: ParameterSchema,
  value: unknown,
): string {
  if (value === undefined || value === null) return '—';
  if (schema.format === 'detection_roi' && isDetectionRoi(value))
    return value.x === 0 && value.y === 0 && value.w === 1 && value.h === 1
      ? '全畫面'
      : `左 ${percentText(value.x)}・上 ${percentText(value.y)}・${percentText(value.w)}×${percentText(value.h)}`;
  if (isLine(value))
    return `(${percentText(value.x1)}, ${percentText(value.y1)}) → (${percentText(value.x2)}, ${percentText(value.y2)})`;
  if (typeof value === 'boolean') return value ? '是' : '否';
  if (typeof value === 'number') return formatPipelineNumber(value);
  if (typeof value === 'string') return value || '—';
  if (Array.isArray(value)) return `${value.length} 項`;
  if (isJsonObject(value)) return `${Object.keys(value).length} 項`;
  return '—';
}

// Short schema hints so the model knows which values a node accepts.
export function pipelineFieldHints(fields: Record<string, ParameterSchema>) {
  return Object.fromEntries(
    Object.entries(fields)
      .slice(0, 16)
      .map(([key, schema]) => {
        if (schema.format === 'detection_roi') return [key, 'roi{x,y,w,h} 0–1'];
        if (schema.type === 'line' || schema.format === 'line')
          return [key, 'line{x1,y1,x2,y2} 0–1'];
        if (schema.enum) return [key, `enum ${schema.enum.join('/')}`];
        if (schema.type === 'number' || schema.type === 'integer')
          return [
            key,
            schema.minimum !== undefined || schema.maximum !== undefined
              ? `${schema.type} ${schema.minimum ?? ''}..${schema.maximum ?? ''}`
              : schema.type,
          ];
        return [key, schema.type ?? 'any'];
      }),
  );
}

// Rounds numbers and truncates nesting so Agent tool results stay small.
export function compactPipelineValue(value: unknown, depth = 0): unknown {
  if (typeof value === 'number')
    return Number.isInteger(value) ? value : Number(value.toPrecision(4));
  if (typeof value === 'string')
    return value.length > 80 ? `${value.slice(0, 79)}…` : value;
  if (Array.isArray(value))
    return depth > 2
      ? `${value.length} 項`
      : value.slice(0, 8).map((item) => compactPipelineValue(item, depth + 1));
  if (isJsonObject(value))
    return depth > 2
      ? `${Object.keys(value).length} 項`
      : Object.fromEntries(
          Object.entries(value)
            .slice(0, 16)
            .map(([key, item]) => [key, compactPipelineValue(item, depth + 1)]),
        );
  return value;
}

// First free slot near the preferred points, falling back to the grid the
// palette has always used, so new nodes never land on top of existing ones.
export function freePipelinePosition(
  nodes: PipelineNode[],
  preferred: { x: number; y: number }[] = [],
): { x: number; y: number } {
  const clear = (point: { x: number; y: number }) =>
    nodes.every(
      (node) =>
        Math.abs(node.position.x - point.x) >= PIPELINE_NODE_BOX.width + 22 ||
        Math.abs(node.position.y - point.y) >= PIPELINE_NODE_BOX.height + 24,
    );
  for (const point of preferred) if (clear(point)) return point;
  for (let row = 0; row < 60; row += 1)
    for (let column = 0; column < 3; column += 1) {
      const point = { x: 100 + column * 260, y: 100 + row * 150 };
      if (clear(point)) return point;
    }
  return { x: 100, y: 100 + nodes.length * 150 };
}

export function pipelineBounds(nodes: PipelineNode[]) {
  if (!nodes.length) return null;
  let left = Infinity;
  let top = Infinity;
  let right = -Infinity;
  let bottom = -Infinity;
  for (const node of nodes) {
    const width = node.measured?.width ?? PIPELINE_NODE_BOX.width;
    const height = node.measured?.height ?? PIPELINE_NODE_BOX.height;
    left = Math.min(left, node.position.x);
    top = Math.min(top, node.position.y);
    right = Math.max(right, node.position.x + width);
    bottom = Math.max(bottom, node.position.y + height);
  }
  return { x: left, y: top, width: right - left, height: bottom - top };
}
