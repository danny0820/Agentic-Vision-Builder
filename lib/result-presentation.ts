import { decisionLabel } from './inspection';

type Recognition = {
  predicted_class?: unknown;
  confidence?: unknown;
  confidence_passed?: unknown;
  classes?: unknown;
  detections?: unknown;
  decision?: unknown;
  error?: unknown;
};

export function resultLabel(method: string, result: Recognition): string {
  if (result.error) return '執行失敗';
  if (method === 'classifier') {
    if (result.confidence_passed === false) return '低於信心門檻';
    let name = result.predicted_class;
    if (typeof name !== 'string' && Array.isArray(result.classes)) {
      const classes = result.classes.filter(
        (entry): entry is { name: string; confidence: number } =>
          entry !== null &&
          typeof entry === 'object' &&
          typeof entry.name === 'string' &&
          typeof entry.confidence === 'number' &&
          Number.isFinite(entry.confidence),
      );
      const top = classes.reduce<(typeof classes)[number] | undefined>(
        (best, entry) =>
          !best || entry.confidence > best.confidence ? entry : best,
        undefined,
      );
      name = top?.name;
    }
    if (typeof name !== 'string' || !name) return '尚無分類結果';
    return name;
  }
  if (method === 'detector') {
    return Array.isArray(result.detections)
      ? result.detections.length
        ? `偵測到 ${result.detections.length} 個物件`
        : '未偵測到物件'
      : '尚無偵測結果';
  }
  return typeof result.decision === 'string'
    ? decisionLabel(result.decision)
    : '';
}
