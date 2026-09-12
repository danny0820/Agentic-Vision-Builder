import type {
  Flow,
  Method,
  Project,
  TrainingConfig,
  Workspace,
} from './inspection';

export function applyWorkflowPreset(
  project: Project,
  template: Flow,
  method: Method,
  defaults: TrainingConfig,
) {
  const key = `${method}:train`;
  const existing =
    project.method === method && project.mode === 'train'
      ? project
      : project.workspaces[key];
  const workspace: Workspace = structuredClone({
    workflow: template,
    roi: existing?.roi ?? project.roi,
    golden_id: existing?.golden_id ?? null,
    template_roi: existing?.template_roi ?? null,
    threshold: existing?.threshold ?? 1,
    pixel_threshold: existing?.pixel_threshold ?? 1,
    min_area: existing?.min_area ?? 30,
    image_sets: existing?.image_sets ?? project.image_sets,
    image_collections:
      existing?.image_collections ?? existing?.image_sets ?? project.image_sets,
    training: existing?.training ?? {
      ...defaults,
      size: method === 'classifier' ? 224 : method === 'detector' ? 640 : 256,
    },
  });
  workspace.workflow.nodes = workspace.workflow.nodes.map((node) =>
    node.data.kind === 'preprocess'
      ? { ...node, data: { ...node.data, size: workspace.training.size } }
      : node,
  );
  return {
    project: {
      ...project,
      ...workspace,
      method,
      mode: 'train' as const,
      workspaces: { ...project.workspaces, [key]: workspace },
    },
    previousFlow: existing ? structuredClone(existing.workflow) : null,
  };
}
