import type { Project, QualityRules, TrainingArtifact } from './inspection';

export function calibrationRuleDefaults(
  project: Project,
  artifact?: TrainingArtifact,
  saved?: Partial<QualityRules>,
): QualityRules {
  const flow =
    (artifact?.method === project.method
      ? artifact.recipe?.workflow
      : undefined) ??
    project.workspaces?.[`${project.method}:inference`]?.workflow;
  const classification = flow?.nodes.find(
    (node) => node.data.kind === 'classification_decision',
  )?.data;
  const filter = flow?.nodes.find(
    (node) => node.data.kind === 'detection_filter',
  )?.data;
  return {
    threshold: saved?.threshold ?? project.threshold,
    pixel_threshold:
      saved?.pixel_threshold ?? project.pixel_threshold ?? project.threshold,
    min_area: saved?.min_area ?? project.min_area,
    normal_classes:
      project.method === 'patchcore' ? (saved?.normal_classes ?? []) : [],
    class_names:
      project.method === 'patchcore' ? (saved?.class_names ?? []) : [],
    confidence:
      saved?.confidence ??
      filter?.confidence ??
      classification?.confidence ??
      0.25,
    expected_count:
      project.method === 'patchcore' ? (saved?.expected_count ?? -1) : -1,
    // Supervised calibration only adjusts confidence, including legacy drafts.
    decision_enabled:
      project.method === 'patchcore'
        ? (saved?.decision_enabled ?? true)
        : false,
  };
}
