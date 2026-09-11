import type { Job, Kind, NodeOutput } from './inspection';

/** One latest output per active source image, scoped to this node. */
export function latestNodeOutputs(
  jobs: Job[],
  nodeId: string,
  kind: Kind,
  activeImageIds: Set<string>,
  goldenId?: string | null,
) {
  const latest = new Map<string, { output: NodeOutput; job: Job }>();
  for (const job of [...jobs].sort((a, b) => a.created - b.created)) {
    for (const output of job.node_outputs || []) {
      // Older multi-node runs label reference outputs with the query image ID.
      const sourceId =
        output.kind === 'reference'
          ? job.snapshot?.golden_id || output.image_id
          : output.image_id;
      if (
        output.id === nodeId &&
        output.kind === kind &&
        (kind === 'reference' || sourceId !== goldenId) &&
        activeImageIds.has(sourceId)
      ) {
        latest.set(sourceId, {
          output: { ...output, image_id: sourceId },
          job,
        });
      }
    }
  }
  return [...latest.values()].sort((a, b) => a.job.created - b.job.created);
}
