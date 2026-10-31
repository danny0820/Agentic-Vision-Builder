import type { Node, Edge } from '@xyflow/react';

export type Method = 'patchcore' | 'classifier' | 'detector';
export type WorkspaceMode = 'train' | 'inference';
export type TrainingConfig = {
  model_path: string;
  dataset_path: string;
  dataset_id: string;
  train_ratio: number;
  size: number;
  coreset_ratio: number;
  max_vectors: number;
  epochs: number;
  batch: number;
  learning_rate: number;
  patience: number;
  seed: number;
  device: string;
};
export const defaultTraining: TrainingConfig = {
  model_path: '',
  dataset_path: '',
  dataset_id: '',
  train_ratio: 0.8,
  size: 256,
  coreset_ratio: 0.1,
  max_vectors: 50000,
  epochs: 30,
  batch: 8,
  learning_rate: 0.001,
  patience: 10,
  seed: 0,
  device: 'cuda',
};
export const methods: { value: Method; label: string }[] = [
  { value: 'patchcore', label: 'PatchCore 異常檢測' },
  { value: 'classifier', label: '影像分類' },
  { value: 'detector', label: '物件偵測' },
];
export type QualityRules = {
  threshold: number;
  pixel_threshold: number;
  min_area: number;
  normal_classes: string[];
  confidence: number;
  class_names: string[];
  expected_count: number;
  decision_enabled: boolean;
};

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
  | 'image_adjust'
  | 'denoise'
  | 'grayscale'
  | 'clahe'
  | 'augment_flip'
  | 'augment_rotate'
  | 'augment_color'
  | 'augment_mosaic'
  | 'augment_mixup'
  | 'augment_cutmix'
  | 'augment_hsv'
  | 'preprocess'
  | 'patchcore'
  | 'train_input'
  | 'feature_extract'
  | 'train_patchcore'
  | 'coreset'
  | 'memory_bank'
  | 'train_classifier'
  | 'train_detector'
  | 'validation'
  | 'publish'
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
    flip_axis?: 'horizontal' | 'vertical' | 'both';
    rotation_angle?: 90 | 180 | 270;
    augment_probability?: number;
    hsv_h?: number;
    hsv_s?: number;
    hsv_v?: number;
    augment_brightness?: number;
    augment_contrast?: number;
    brightness?: number;
    contrast?: number;
    blur_kernel?: number;
    clip_limit?: number;
    tile_grid_size?: number;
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
export type Asset = {
  sha?: string;
  group_id?: string;
  id: string;
  name: string;
  url: string;
  width: number;
  height: number;
};
export type ImageSource = Pick<Asset, 'id' | 'sha' | 'group_id'>;
export type Result = {
  image_score?: number;
  predicted_class?: string;
  confidence?: number;
  confidence_passed?: boolean;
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
  files?: Partial<Record<'crop' | 'overlay' | 'heat' | 'score', string>>;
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
  project_id: string;
  gpu?: { index: number; uuid: string; name: string };
  calibration?: Project['calibration'];
  current_node_id?: string | null;
  current_node_kind?: Kind | null;
  current_image_id?: string;
  current_image_name?: string;
  node_states?: Record<
    string,
    'running' | 'completed' | 'failed' | 'cancelled'
  >;
  started_at?: number;
  updated_at?: number;
  finished_at?: number;
  kind?: 'training' | 'inference' | 'calibration';
  stage?: string;
  message?: string;
  epoch?: number;
  metrics?: Record<string, unknown>;
  artifact_id?: string;
  version_id?: string;
  target_id?: string | null;
  node_outputs?: NodeOutput[];
  sources?: { id: string; name: string }[];
  source_files?: Record<string, string>;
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
  url?: string;
  storage_key?: string;
  ms: number;
  shape: number[];
  output_type: string;
  payload: Record<string, unknown>;
};
export type Project = {
  image_sets: ImageSets;
  image_collections?: ImageSets | null;
  migration_required?: boolean;
  method: Method;
  mode: WorkspaceMode;
  training: TrainingConfig;
  workspaces: Record<string, Workspace>;
  active_versions: Partial<Record<Method, string>>;
  pixel_threshold: number;
  id: string;
  name: string;
  golden_id: string | null;
  roi: Rect;
  template_roi: Rect | null;
  threshold: number;
  min_area: number;
  revision: number;
  workflow: Flow;
  calibration: {
    method?: Method;
    job_id?: string;
    artifact_id?: string;
    rules?: QualityRules;
    report?: Report;
    [key: string]: unknown;
  } | null;
  images: Asset[];
  jobs: Job[];
};
export type Workspace = Pick<
  Project,
  | 'workflow'
  | 'roi'
  | 'template_roi'
  | 'golden_id'
  | 'threshold'
  | 'pixel_threshold'
  | 'min_area'
  | 'training'
  | 'image_sets'
  | 'image_collections'
>;
export type ImageSets = {
  train: string[];
  calibration: string[];
  test: string[];
};
export const emptyImageSets = (): ImageSets => ({
  train: [],
  calibration: [],
  test: [],
});
export type TrainingArtifact = {
  sources?: (ImageSource & { name: string })[];
  imported?: boolean;
  id: string;
  method: Method;
  status: 'ready' | 'invalid';
  created: number;
  metadata: Record<string, unknown>;
  reason?: string;
  recipe?: Partial<Workspace>;
};
export type InspectionVersion = {
  calibration_sources?: ImageSource[];
  id: string;
  name: string;
  method: Method;
  created: number;
  valid: boolean;
  reason?: string;
  artifact_id: string;
  config: Record<string, unknown>;
  recipe: Project;
  calibration_job_id?: string;
  recognition_only?: boolean;
  rules: QualityRules;
};
export type Report = {
  metrics?: Record<string, unknown>;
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
  reference: '定位參考圖',
  align: '模板定位',
  crop: 'ROI 裁切',
  image_adjust: '亮度／對比',
  denoise: '影像降噪',
  grayscale: '灰階轉換',
  clahe: '局部對比增強',
  augment_flip: '翻轉擴增',
  augment_rotate: '旋轉擴增',
  augment_color: '亮度／對比擴增',
  augment_mosaic: 'Mosaic 四圖拼接',
  augment_mixup: 'MixUp 影像混合',
  augment_cutmix: 'CutMix 區域混合',
  augment_hsv: 'HSV 色彩擴增',
  patchcore: 'PatchCore 最近鄰評分',
  train_input: '訓練資料',
  feature_extract: 'PatchCore 特徵提取',
  train_patchcore: 'PatchCore 建庫',
  coreset: 'Coreset 抽樣',
  memory_bank: 'Memory Bank',
  train_classifier: '分類模型訓練',
  train_detector: '偵測模型訓練',
  validation: '驗證與校準',
  publish: '保存檢測版本',
  pixel_compare: '像素差異（非 AI）',
  threshold: '異常判定與區域定位',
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
    const fallback =
      res.status === 504
        ? '請求逾時，資料上傳或處理未能及時完成，請稍後重試。'
        : res.status === 413
          ? '上傳資料過大，請減少檔案數量或大小後重試。'
          : res.status === 502 || res.status === 503
            ? '服務暫時無法連線，請稍後重試。'
            : `請求失敗（HTTP ${res.status}），請稍後重試。`;
    const data: unknown = await res.json().catch(() => null);
    const detail =
      data && typeof data === 'object' && 'detail' in data
        ? data.detail
        : undefined;
    throw new Error(
      typeof detail === 'string'
        ? detail || fallback
        : detail == null
          ? fallback
          : JSON.stringify(detail),
    );
  }
  return res.json();
}

export const nodeContracts: Record<
  Kind,
  { input: string; output: string; description: string }
> = {
  augment_mosaic: {
    input: 'YOLO 訓練集圖片與物件框',
    output: '隨機四圖拼接的訓練樣本',
    description:
      '由 YOLO 在每輪訓練依機率拼接四張訓練圖片，同步縮放與裁切物件框。只用於物件偵測，不套用驗證與檢測。',
  },
  augment_mixup: {
    input: 'YOLO 訓練集圖片與物件框',
    output: '混合影像與兩張圖片的標註',
    description:
      '由 YOLO 在每輪訓練依機率將兩張訓練圖片加權混合，保留兩者物件框。混合強度由 YOLO 隨機取樣。',
  },
  augment_cutmix: {
    input: 'YOLO 訓練集圖片與物件框',
    output: '區域混合影像與更新後的物件框',
    description:
      '由 YOLO 在每輪訓練依機率將另一張訓練圖的矩形區域貼入，並篩選與裁切物件框；若找不到合適區域，該次可跳過。',
  },
  augment_hsv: {
    input: 'YOLO 訓練集圖片',
    output: '隨機色相／飽和度／明度的訓練樣本',
    description:
      '由 YOLO 每輪隨機擾動 HSV 色相、飽和度與明度，強度分別設定為 0 到 1，物件框不變。',
  },
  augment_flip: {
    input: '訓練集圖片與類別／物件框',
    output: '翻轉後的訓練副本',
    description:
      '水平、垂直或雙向翻轉，YOLO 物件框同步轉換。只在完整訓練時套用，不影響驗證與檢測。',
  },
  augment_rotate: {
    input: '訓練集圖片與類別／物件框',
    output: '旋轉後的訓練副本',
    description:
      '順時針旋轉 90、180 或 270 度，完整保留圖片並同步轉換 YOLO 物件框。只套用訓練集。',
  },
  augment_color: {
    input: '訓練集圖片與類別／物件框',
    output: '隨機亮度／對比的訓練副本',
    description:
      '依設定範圍隨機調整亮度與對比，保留類別及框座標；只套用訓練集，使用訓練設定的隨機種子。',
  },
  train_input: {
    input: '流程選取的正常圖片或外部訓練資料集',
    output: '訓練資料快照',
    description:
      'PatchCore 使用流程選取的正常圖片。分類可上傳資料集資料夾，以直接子資料夾名稱辨識類別並依比例切分訓練／驗證集。偵測使用含物件框及 train／validation 設定的 JSON 資料集。',
  },
  feature_extract: {
    input: '經 ROI 與前處理的正常圖片',
    output: '正常 patch 特徵',
    description:
      '凍結 WideResNet50-2 ImageNet 權重，提取 layer2、layer3 局部特徵，不更新骨幹參數。',
  },
  train_patchcore: {
    input: '經 ROI 與前處理的正常圖片',
    output: '可供校準與檢測的 Memory Bank',
    description:
      '依序提取 WideResNet50-2 局部特徵、執行 Coreset 抽樣並保存記憶庫；各階段進度顯示於訓練進度條。',
  },
  coreset: {
    input: '正常 patch 特徵',
    output: '具代表性的特徵子集',
    description:
      '以固定 seed 進行 approximate greedy coreset 抽樣，控制記憶庫大小。',
  },
  memory_bank: {
    input: '已保存的檢測版本',
    output: '固定版本的正常特徵記憶庫',
    description: '載入所選檢測版本綁定的記憶庫。待測圖不會加入記憶庫。',
  },
  train_classifier: {
    input: '整圖類別 train 與 validation 圖片',
    output: '驗證後的分類 checkpoint',
    description:
      '以 EfficientNet V2-M 本機訓練分類模型，選用 validation 表現最佳的 checkpoint。品質標籤與分類類別各自保存。',
  },
  train_detector: {
    input: '完成物件框審核的 train 與 validation 圖片',
    output: '驗證後的偵測 checkpoint',
    description:
      '以 YOLO26 本機訓練偵測模型，保留類別對應與 ROI 座標轉換。空框圖片必須明確完成審核。',
  },
  validation: {
    input: '已完成訓練產物與獨立驗證／校準資料',
    output: '驗證指標與品質規則',
    description:
      '驗證集用於模型選擇，校準集用於品質門檻。測試資料保留至版本發布後獨立評估。',
  },
  publish: {
    input: '訓練產物與已保存的校準',
    output: '不可變的檢測版本',
    description:
      '保存模型、前處理、ROI、類別與品質規則；切換到 Inference 載入完整版本。',
  },
  input: {
    input: '資料集中的待測圖片',
    output: '原始影像',
    description: '直接匯入並選擇圖片，進行節點試跑或批次檢測。',
  },
  reference: {
    input: '標為 OK、切分為正常參考的圖片',
    output: '正常參考 ROI',
    description:
      '僅作為可選模板平移定位的基準，不作為 PatchCore 的正常特徵來源。',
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
      '訓練與檢測使用同一檢查範圍。異常檢測與分類只檢查 ROI 內的影像；物件偵測模型一律使用完整影像，ROI 只保留完全落在範圍內的偵測框。',
  },
  image_adjust: {
    input: '上游影像',
    output: '調整亮度與對比的影像',
    description:
      '統一調整亮度與對比，補償拍攝光線差異。訓練與檢測使用相同設定。',
  },
  denoise: {
    input: '上游影像',
    output: '平滑降噪影像',
    description: '以高斯模糊降低細小雜訊。範圍越大越平滑，也可能抹除細小瑕疵。',
  },
  grayscale: {
    input: '上游彩色影像',
    output: '保留三通道的灰階影像',
    description: '移除色彩、保留明暗與紋理，輸出仍保留模型所需的三通道格式。',
  },
  clahe: {
    input: '上游影像',
    output: '增強局部對比的影像',
    description: '以 CLAHE 改善局部明暗與紋理辨識，適合照明不均的影像。',
  },
  preprocess: {
    input: '檢查 ROI 影像',
    output: '指定尺寸的模型影像',
    description:
      '將完整 ROI 縮放到指定尺寸。分類／偵測的正規化由對應模型介面處理。',
  },
  patchcore: {
    input: '待測 ROI + 已訓練的 Memory Bank',
    output: '平方 L2 異常分數與熱圖',
    description:
      '使用凍結的 WideResNet50-2 提取局部特徵，與正常記憶庫搜尋最近鄰。整圖分數為最大 patch 平方 L2 距離，分數可超過 1，並非瑕疵機率。',
  },
  pixel_compare: {
    input: '待測 ROI + Golden ROI',
    output: '像素差異圖（非 AI）',
    description: '逐像素計算色彩差異，只供影像差異檢查，不提供 AI 品質判定。',
  },
  threshold: {
    input: 'PatchCore 整圖分數與局部異常圖',
    output: 'OK／NG + 異常區域',
    description:
      '整圖分數超過整圖門檻即 NG；區域門檻與最小面積只控制定位區域，不改變整圖判定。門檻經校準後綁定檢測版本。',
  },
  detector: {
    input: '前處理影像',
    output: '物件框、類別與信心',
    description: '使用已訓練的偵測模型辨識物件，輸出位置、類別及信心。',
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
    description: '依模型信心與類別名稱篩選物件；規則與模型一起綁定檢測版本。',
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
    description: '展示上游實際結果。點「顯示」查看影像、耗時與數值。',
  },
};
