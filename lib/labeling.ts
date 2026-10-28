export type LabelMode = 'detection' | 'classification' | 'binary';

export type LabelBox = {
  class_id: number;
  x: number;
  y: number;
  w: number;
  h: number;
};

export type LabelImage = {
  id: string;
  name: string;
  width: number;
  height: number;
  url: string;
  boxes: LabelBox[];
  label: 'normal' | 'anomaly' | null;
  class_id?: number | null;
  reviewed: boolean;
};

export type LabelDatasetSummary = {
  id: string;
  name: string;
  mode: LabelMode;
  classes: string[];
  created: number;
  image_count: number;
  labeled_count: number;
};

export type LabelDataset = LabelDatasetSummary & { images: LabelImage[] };
export type LabelUploadResult = LabelDataset & {
  imported: number;
  warnings: string[];
};

export const MAX_SUGGESTED_BOXES = 300;
// Model box estimates may overshoot an edge slightly; clip within this margin.
const EDGE_TOLERANCE = 0.02;

function finite(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

// Validates Agent box suggestions with the backend `Box` rules (normalized
// top-left x/y, width/height, existing class index) before they enter a draft.
export function parseSuggestedBoxes(
  raw: unknown,
  classCount: number,
): { ok: true; boxes: LabelBox[] } | { ok: false; error: string } {
  if (!Array.isArray(raw)) return { ok: false, error: 'boxes 必須是框的陣列' };
  if (raw.length > MAX_SUGGESTED_BOXES)
    return { ok: false, error: `一次最多建議 ${MAX_SUGGESTED_BOXES} 個框` };
  const boxes: LabelBox[] = [];
  for (const [index, item] of raw.entries()) {
    const name = `第 ${index + 1} 個框`;
    if (!item || typeof item !== 'object')
      return { ok: false, error: `${name}格式錯誤` };
    const { class_id: classId, x, y, w, h } = item as Record<string, unknown>;
    if (
      typeof classId !== 'number' ||
      !Number.isInteger(classId) ||
      classId < 0 ||
      classId >= classCount
    )
      return {
        ok: false,
        error: `${name}的 class_id 必須是 0 到 ${classCount - 1} 的整數`,
      };
    if (!finite(x) || !finite(y) || !finite(w) || !finite(h))
      return { ok: false, error: `${name}的 x、y、w、h 必須是 0 到 1 的數字` };
    // Values inside the image pass through unchanged; only a clipped edge
    // recomputes the size.
    const left = Math.max(0, x);
    const top = Math.max(0, y);
    const width = Math.min(x < 0 ? w + x : w, 1 - left);
    const height = Math.min(y < 0 ? h + y : h, 1 - top);
    if (w <= 0 || h <= 0)
      return { ok: false, error: `${name}的 w、h 必須大於 0` };
    if (
      x < -EDGE_TOLERANCE ||
      y < -EDGE_TOLERANCE ||
      x + w > 1 + EDGE_TOLERANCE ||
      y + h > 1 + EDGE_TOLERANCE ||
      width < 0.001 ||
      height < 0.001
    )
      return {
        ok: false,
        error: `${name}超出圖片範圍（x、y 為左上角，w、h 為寬高，皆為 0 到 1）`,
      };
    boxes.push({ class_id: classId, x: left, y: top, w: width, h: height });
  }
  return { ok: true, boxes };
}
