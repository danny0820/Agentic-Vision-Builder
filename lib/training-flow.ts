import type {
  Asset,
  ImageSets,
  Kind,
  Project,
  TrainingArtifact,
  Workspace,
} from './inspection';

export function trainingNodeAction(kind: Kind) {
  if (kind === 'validation') return 'calibrate';
  if (kind === 'publish') return 'publish';
  if (
    [
      'feature_extract',
      'train_patchcore',
      'coreset',
      'memory_bank',
      'train_classifier',
      'train_detector',
    ].includes(kind)
  )
    return 'train';
  return null;
}

export type TrainingNodeAction = NonNullable<
  ReturnType<typeof trainingNodeAction>
>;

export function patchcoreTrainingIssue(selected: string[]): string | null {
  return selected.length
    ? null
    : '請在流程的「正常訓練圖片」清單選圖，再建立 Memory Bank。';
}

export function assignUploadedImages(
  sets: ImageSets,
  ids: string[],
  purpose: keyof ImageSets,
): ImageSets {
  return { ...sets, [purpose]: [...new Set([...sets[purpose], ...ids])] };
}

// Rebase an open selection dialog on uploads/removals without losing edits.
export function reconcileImageSets(
  base: ImageSets,
  edited: ImageSets,
  current: ImageSets,
  available: string[],
): ImageSets {
  const valid = new Set(available);
  const merge = (key: keyof ImageSets) => {
    const removed = new Set(
      base[key].filter((id) => !edited[key].includes(id)),
    );
    const added = edited[key].filter((id) => !base[key].includes(id));
    return [
      ...new Set([...current[key].filter((id) => !removed.has(id)), ...added]),
    ].filter((id) => valid.has(id));
  };
  return {
    train: merge('train'),
    calibration: merge('calibration'),
    test: merge('test'),
  };
}

export function latestTrainingArtifactId(
  project: Pick<Project, 'method' | 'jobs' | 'calibration'>,
) {
  return (
    [...project.jobs]
      .sort((a, b) => b.created - a.created)
      .find(
        (j) =>
          j.method === project.method &&
          (j.kind === 'training' || j.kind === 'calibration') &&
          j.artifact_id,
      )?.artifact_id ||
    project.calibration?.artifact_id ||
    ''
  );
}

export function refreshWorkspaceImages<T extends Workspace>(
  workspace: T,
  available: string[],
): T {
  const sets = workspace.image_sets || { train: [], calibration: [], test: [] };
  return {
    ...workspace,
    golden_id:
      workspace.golden_id && available.includes(workspace.golden_id)
        ? workspace.golden_id
        : null,
    image_sets: reconcileImageSets(sets, sets, sets, available),
  };
}

export function latestCalibration(
  project: Pick<Project, 'method' | 'jobs'>,
  artifactId: string,
) {
  return [...project.jobs]
    .sort((a, b) => b.created - a.created)
    .find(
      (j) =>
        j.method === project.method &&
        j.kind === 'calibration' &&
        j.artifact_id === artifactId,
    );
}

export function trainingRecipeIssue(
  project: Partial<Workspace>,
  artifact?: TrainingArtifact,
) {
  if (!artifact?.recipe) return null;
  const signature = (workspace: Partial<Workspace>) => {
    const nodes = workspace.workflow?.nodes || [];
    const align = nodes.find((n) => n.data.kind === 'align');
    return JSON.stringify({
      roi: nodes.some((n) => n.data.kind === 'crop') ? workspace.roi : null,
      align: align
        ? {
            golden: workspace.golden_id,
            template: workspace.template_roi,
            match: align.data.match_threshold ?? 0.7,
          }
        : null,
      size:
        workspace.training?.size ??
        nodes.find((n) => n.data.kind === 'preprocess')?.data.size,
    });
  };
  return signature(project) === signature(artifact.recipe)
    ? null
    : '目前 ROI、定位或輸入尺寸與此產物不同。校準及保存版本使用此產物建庫時的設定；若要套用目前流程的變更，請重新建庫。';
}

export function calibrationImageIssue(
  selected: string[],
  images: Asset[],
  artifact?: TrainingArtifact,
) {
  if (!selected.length) return '請在流程的校準圖片清單選圖。';
  const sources = artifact?.sources || [];
  for (const id of selected) {
    const image = images.find((i) => i.id === id);
    if (!image) return '校準清單包含已移除的圖片，請重新選圖。';
    if (sources.some((s) => s.id === id || (s.sha && s.sha === image.sha)))
      return `「${image.name}」已用於此產物建庫或定位，請改選獨立的校準圖片。`;
  }
  return null;
}
