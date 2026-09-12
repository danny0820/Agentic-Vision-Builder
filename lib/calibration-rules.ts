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
  const detection = flow?.nodes.find(
    (node) => node.data.kind === 'detection_decision',
  )?.data;
  return {
    threshold: saved?.threshold ?? project.threshold,
    pixel_threshold:
      saved?.pixel_threshold ?? project.pixel_threshold ?? project.threshold,
    min_area: saved?.min_area ?? project.min_area,
    normal_classes: saved?.normal_classes ??
      classification?.normal_classes ?? ['OK', 'normal'],
    class_names: saved?.class_names ?? filter?.class_names ?? [],
    confidence:
      saved?.confidence ??
      filter?.confidence ??
      classification?.confidence ??
      0.25,
    expected_count: saved?.expected_count ?? detection?.expected_count ?? -1,
    // Uncalibrated artifact recipes disable decisions for scoring. The first
    // calibration enables the proposed quality rule unless a saved rule says otherwise.
    decision_enabled: saved?.decision_enabled ?? true,
  };
}
