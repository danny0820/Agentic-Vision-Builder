export type DatasetFile = {
  id: string;
  path: string;
  file: File;
  error?: string;
  classIds?: string[];
};
export type DatasetIssue = {
  id: string;
  side: 'image' | 'label';
  entry: DatasetFile;
  reason: string;
  repair: 'image' | 'label';
};
export const imagePattern = /\.(png|jpe?g|webp|bmp|tiff?)$/i;
export const datasetStem = (path: string) => path.replace(/\.[^/.]+$/, '');
export const folderPath = (file: File) =>
  file.webkitRelativePath
    ? file.webkitRelativePath.split('/').slice(1).join('/')
    : file.name;

export function parseYoloLabel(text: string): {
  classIds: string[];
  error?: string;
} {
  const ids = new Set<string>();
  for (const [index, line] of text
    .replace(/^\uFEFF/, '')
    .split(/\r?\n/)
    .entries()) {
    if (!line.trim()) continue;
    const fields = line.trim().split(/\s+/);
    if (fields.length !== 5 || !/^(0|[1-9]\d*)$/.test(fields[0]))
      return {
        classIds: [],
        error: `第 ${index + 1} 行格式錯誤：須為類別編號、中心 x/y、寬/高，共 5 個欄位。`,
      };
    const numeric = /^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/;
    if (!fields.slice(1).every((value) => numeric.test(value)))
      return { classIds: [], error: `第 ${index + 1} 行座標必須是有效數字。` };
    const [cx, cy, w, h] = fields.slice(1).map(Number);
    // Rounded centers may cross either edge by a hair; the server clamps them.
    if (
      ![cx, cy, w, h].every(Number.isFinite) ||
      w <= 0 ||
      h <= 0 ||
      cx - w / 2 < -0.000001 ||
      cy - h / 2 < -0.000001 ||
      cx + w / 2 > 1.000001 ||
      cy + h / 2 > 1.000001
    )
      return {
        classIds: [],
        error: `第 ${index + 1} 行物件框座標錯誤：須為 0–1、寬高大於零且位於圖片內。`,
      };
    ids.add(fields[0]);
  }
  return { classIds: [...ids] };
}

export function datasetIssues(
  images: DatasetFile[],
  labels: DatasetFile[],
  labelsSelected: boolean,
): DatasetIssue[] {
  const issues: DatasetIssue[] = [];
  const imageCounts = new Map<string, number>();
  const labelCounts = new Map<string, number>();
  for (const entry of images)
    imageCounts.set(
      datasetStem(entry.path),
      (imageCounts.get(datasetStem(entry.path)) || 0) + 1,
    );
  for (const entry of labels)
    labelCounts.set(
      datasetStem(entry.path),
      (labelCounts.get(datasetStem(entry.path)) || 0) + 1,
    );
  for (const entry of images) {
    const key = datasetStem(entry.path);
    const reason =
      entry.error ||
      ((imageCounts.get(key) || 0) > 1
        ? '同名圖片重複，無法唯一配對。'
        : labelsSelected && !labelCounts.has(key)
          ? '缺少對應 label 標註。'
          : '');
    if (reason)
      issues.push({
        id: entry.id,
        side: 'image',
        entry,
        reason,
        repair:
          entry.error || (imageCounts.get(key) || 0) > 1 ? 'image' : 'label',
      });
  }
  for (const entry of labels) {
    const key = datasetStem(entry.path);
    const reason =
      entry.error ||
      ((labelCounts.get(key) || 0) > 1
        ? '同名標註重複，無法唯一配對。'
        : !imageCounts.has(key)
          ? '標註找不到對應圖片。'
          : '');
    if (reason)
      issues.push({
        id: entry.id,
        side: 'label',
        entry,
        reason,
        repair: !entry.error && !imageCounts.has(key) ? 'image' : 'label',
      });
  }
  return issues;
}

// Removing a sample also removes its counterpart only when no same-stem entry
// remains on that side (important when resolving duplicate filenames).
export function removeDatasetFile(
  images: DatasetFile[],
  labels: DatasetFile[],
  issue: DatasetIssue,
) {
  const key = datasetStem(issue.entry.path);
  if (issue.side === 'image') {
    const next = images.filter((entry) => entry.id !== issue.entry.id);
    return {
      images: next,
      labels: next.some((entry) => datasetStem(entry.path) === key)
        ? labels
        : labels.filter((entry) => datasetStem(entry.path) !== key),
    };
  }
  const next = labels.filter((entry) => entry.id !== issue.entry.id);
  return {
    labels: next,
    images: next.some((entry) => datasetStem(entry.path) === key)
      ? images
      : images.filter((entry) => datasetStem(entry.path) !== key),
  };
}

// Use every issue, including other pages, and remove whole matching groups.
export function removeAllDatasetIssues(
  images: DatasetFile[],
  labels: DatasetFile[],
  issues: DatasetIssue[],
) {
  const stems = new Set(issues.map((issue) => datasetStem(issue.entry.path)));
  return {
    images: images.filter((entry) => !stems.has(datasetStem(entry.path))),
    labels: labels.filter((entry) => !stems.has(datasetStem(entry.path))),
  };
}
