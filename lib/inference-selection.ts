import type { Asset, ImageSource } from './inspection';

// Use frozen source snapshots: a removed original may still have a duplicate
// upload or another image in the same group. Backend validation remains final.
export function inferenceSelection(
  images: Asset[],
  sources: ImageSource[],
  selectedId: string,
  selectedIds: string[],
  goldenId?: string | null,
) {
  const ids = new Set(sources.map((source) => source.id));
  const hashes = new Set(
    sources.flatMap((source) => (source.sha ? [source.sha] : [])),
  );
  const groups = new Set(
    sources.flatMap((source) => (source.group_id ? [source.group_id] : [])),
  );
  const eligible = images.filter(
    (image) =>
      image.id !== goldenId &&
      !ids.has(image.id) &&
      !(image.sha && hashes.has(image.sha)) &&
      !(image.group_id && groups.has(image.group_id)),
  );
  const available = new Set(eligible.map((image) => image.id));
  return {
    images: eligible,
    imageId: available.has(selectedId) ? selectedId : eligible[0]?.id || '',
    imageIds: [...new Set(selectedIds)].filter((id) => available.has(id)),
  };
}
