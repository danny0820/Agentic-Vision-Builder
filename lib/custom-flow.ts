import type { Edge, Node } from '@xyflow/react';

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
  required?: string[];
  [key: string]: unknown;
};
export type CustomDefinition = {
  id?: string;
  version?: number;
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
export type CustomTestResult = {
  passed: boolean;
  results: unknown[];
  error?: string | null;
  elapsed_ms?: number;
};
export type AgentRequiredCheck = 'crossing' | 'count' | 'classification';
export type AgentNodeReply = {
  drafts?: JsonObject[];
  diagnostics?: JsonObject[];
  attempts?: JsonObject[];
  definitions: CustomDefinition[];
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
  detector: '物件偵測',
  tracker: '物件追蹤',
  object_crop: '逐件裁切',
  preprocess: '模型前處理',
  classifier: '分類模型',
  custom_logic: '自訂 Python 邏輯',
  result: '結果輸出',
};
export const pipelineDescriptions: Record<PipelineKind, string> = {
  input: '接收單張圖片或相機影格。',
  detector: '使用既有偵測模型，輸出原圖座標中的產品框。',
  tracker: '依連續觀測維持 track_id，提供自訂跨線判斷的輸入。',
  object_crop: '依每個產品框裁切，保留原圖座標與 track_id。',
  preprocess: '調整影像／產品裁切尺寸；模型沿用自己的訓練設定。',
  classifier: '分類整張影像或逐件裁切的產品，保留各件產品身分。',
  custom_logic: '執行使用者或 Agent 撰寫的 Python；支援獨立狀態。',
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
      !node.data.artifact_id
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
  while (current && !visited.has(current.id)) {
    visited.add(current.id);
    if (['object_crop', 'tracker'].includes(current.data.kind) && !detected)
      errors.push(`${pipelineLabels[current.data.kind]}需要上游物件偵測。`);
    if (current.data.kind === 'detector') detected = true;
    const next = edges.find((edge) => edge.source === current.id)?.target;
    current = nodes.find((node) => node.id === next)!;
  }
  if (visited.size !== nodes.length)
    errors.push('流程包含未連接的節點或迴圈。');
  return [...new Set(errors)];
}
