import type { Node, Edge } from '@xyflow/react';
export type Kind =
  | 'input'
  | 'align'
  | 'crop'
  | 'preprocess'
  | 'dinov3'
  | 'pixel_compare'
  | 'threshold'
  | 'result'
  | 'detector'
  | 'classifier'
  | 'detection_filter'
  | 'detection_decision'
  | 'classification_decision';
export type InspectNode = Node<
  {
    kind: Kind;
    label: string;
    size?: number;
    match_threshold?: number;
    confidence?: number;
    class_names?: string[];
    normal_classes?: string[];
    expected_count?: number;
    decision_enabled?: boolean;
  },
  'inspection'
>;
export type Flow = { nodes: InspectNode[]; edges: Edge[] };
export type Rect = { x: number; y: number; w: number; h: number };
export type Box = Rect & { label: string };
export type Annotation = {
  label: 'OK' | 'NG' | 'unknown';
  split: 'reference' | 'train' | 'calibration' | 'test';
  group: string;
  boxes: Box[];
};
export type Asset = {
  id: string;
  name: string;
  url: string;
  width: number;
  height: number;
  annotation: Annotation;
};
export type Result = {
  predicted_class?: string;
  confidence?: number;
  classes?: { name: string; confidence: number }[];
  detections?: {
    name: string;
    confidence: number;
    bbox: number[];
    original_bbox: number[];
  }[];
  image_id: string;
  name: string;
  actual: string;
  decision: string;
  max_score?: number;
  anomaly_pixels?: number;
  error?: string;
  overlay?: string;
  heat?: string;
  crop?: string;
  ms?: number;
  regions?: { x: number; y: number; w: number; h: number; area: number }[];
  offset?: number[];
  traces?: {
    id: string;
    kind: Kind;
    ms: number;
    shape: number[];
    match_score?: number;
  }[];
};
export type Job = {
  target_id?: string | null;
  node_outputs?: NodeOutput[];
  id: string;
  status: string;
  split: string;
  method: string;
  progress: number;
  total: number;
  created: number;
  error?: string;
  cancel_requested?: boolean;
  results: Result[];
  snapshot: Project;
};
export type NodeOutput = {
  id: string;
  kind: Kind;
  image_id: string;
  url: string;
  ms: number;
  shape: number[];
  output_type: string;
  payload: Record<string, unknown>;
};
export type Project = {
  id: string;
  name: string;
  golden_id: string | null;
  roi: Rect;
  template_roi: Rect | null;
  threshold: number;
  min_area: number;
  revision: number;
  workflow: Flow;
  calibration: unknown;
  images: Asset[];
  jobs: Job[];
};
export type Report = {
  results: Result[];
  counts: {
    normal: number;
    defect: number;
    false_positive: number;
    missed: number;
    unknown: number;
    unlabeled: number;
  };
  threshold: number;
  min_area: number;
};
export type Plan = {
  mode: string;
  explanation: string;
  workflow: Flow;
  todos: string[];
  observations: string[];
  tools: string[];
};
export const labels: Record<Kind, string> = {
  input: '影像輸入',
  align: '模板定位',
  crop: 'ROI 裁切',
  dinov3: 'DINOv3 特徵比對',
  pixel_compare: '像素差異（非 AI）',
  threshold: 'DINOv3 異常門檻',
  result: '結果顯示',
  detector: '物件偵測',
  classifier: '分類模型',
  preprocess: '模型前處理',
  detection_filter: '偵測信心／類別篩選',
  detection_decision: '瑕疵／數量判定',
  classification_decision: '分類品質判定',
};
export async function api<T>(
  path: string,
  method = 'GET',
  body?: unknown,
  signal?: AbortSignal,
): Promise<T> {
  const options: RequestInit = {
    method,
    headers:
      body instanceof FormData
        ? undefined
        : { 'Content-Type': 'application/json' },
    signal,
  };
  if (body !== undefined && method !== 'GET' && method !== 'HEAD')
    options.body = body instanceof FormData ? body : JSON.stringify(body);
  const res = await fetch('/api' + path, options);
  if (!res.ok) {
    const data = (await res
      .json()
      .catch(() => ({ detail: '服務暫時無法連線' }))) as { detail?: unknown };
    throw new Error(
      typeof data.detail === 'string'
        ? data.detail
        : JSON.stringify(data.detail),
    );
  }
  return res.json();
}
