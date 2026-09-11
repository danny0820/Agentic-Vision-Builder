import type { Node, Edge } from '@xyflow/react';

export function decisionLabel(decision: string) {
  if (decision === 'OK') return '正常';
  if (decision === 'NG') return '異常';
  if (decision === 'UNKNOWN') return '無法判定';
  if (decision === 'UNSCORED') return '未評分';
  return decision;
}

export type Kind =
  | 'input'
  | 'reference'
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
  reference: '正常參考圖',
  align: '模板定位',
  crop: 'ROI 裁切',
  dinov3: 'DINOv3 異常比對',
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

export const nodeContracts: Record<
  Kind,
  { input: string; output: string; description: string }
> = {
  input: {
    input: '資料集中的待測圖片',
    output: '原始影像',
    description:
      '選擇一張圖片進行節點試跑；上傳的圖片也可到資料與標註工作區建立真值。',
  },
  reference: {
    input: '標為 OK、切分為正常參考的圖片',
    output: '正常參考 ROI',
    description:
      '提供 DINOv3 的第二個輸入。與待測圖共用 ROI、輸入尺寸與正規化；不使用測試圖建立正常參考。',
  },
  align: {
    input: '待測影像 + Golden 定位模板',
    output: '平移對齊影像',
    description:
      '在待測影像中搜尋 Golden 模板，以平移校正位置。不能校正旋轉、透視或尺寸差異。',
  },
  crop: {
    input: '原始或對齊影像',
    output: '檢查 ROI 影像',
    description:
      '只檢查框選範圍；正常參考會使用相同範圍。ROI 是檢查區域，不是瑕疵標註。',
  },
  preprocess: {
    input: '檢查 ROI 影像',
    output: '指定尺寸的模型影像',
    description:
      '將完整 ROI 縮放到指定尺寸。分類／偵測的正規化由對應模型介面處理。',
  },
  dinov3: {
    input: '待測 ROI + 正常參考 ROI',
    output: '0–1 異常差異圖',
    description:
      '對兩張影像做相同縮放與正規化，抽取 DINOv3 patch 特徵，逐位置計算餘弦差異。輸出不是瑕疵類別或機率，對位與光線差異也可能產生高分。',
  },
  pixel_compare: {
    input: '待測 ROI + Golden ROI',
    output: '像素差異圖（非 AI）',
    description: '逐像素計算色彩差異，只供影像差異檢查，不冒充 DINOv3。',
  },
  threshold: {
    input: 'DINOv3 異常差異圖',
    output: 'OK／NG + 異常區域',
    description:
      '保留分數大於門檻且連通面積足夠的區域。門檻必須用校準資料確認，再以獨立測試資料評估。',
  },
  detector: {
    input: '前處理影像',
    output: '物件框、類別與信心',
    description:
      '使用已訓練的偵測模型辨識物件。新增人工標註不會自動改變已載入模型。',
  },
  classifier: {
    input: '前處理影像',
    output: '圖片類別與信心',
    description:
      '使用已訓練的分類模型對整張 ROI 分類，接到品質判定節點才產生 OK／NG。',
  },
  detection_filter: {
    input: '偵測結果',
    output: '篩選後的物件框',
    description: '依模型信心與類別名稱篩選物件；信心值與 DINOv3 差異分數不同。',
  },
  detection_decision: {
    input: '篩選後的物件框',
    output: '數量與品質判定',
    description:
      '依指定瑕疵是否出現或預期數量判定品質；可關閉品質判定只查看辨識。',
  },
  classification_decision: {
    input: '圖片分類結果',
    output: '類別與品質判定',
    description: '根據合格類別與最低信心，輸出 OK、NG 或 UNKNOWN。',
  },
  result: {
    input: '判定或辨識結果',
    output: '結果影像與數值',
    description:
      '展示上游實際結果。點「顯示」查看影像、耗時與數值；結果不會自動當成真實標註。',
  },
};
