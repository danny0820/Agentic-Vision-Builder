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

// Resource-only nodes have no image preview to show.
export function nodeHasVisualOutput(kind: Kind, mode: 'train' | 'inference') {
  if (kind === 'memory_bank' || kind.startsWith('augment_')) return false;
  return mode !== 'train' || !trainingNodeAction(kind) || kind === 'validation';
}

export type TrainingNodeAction = NonNullable<
  ReturnType<typeof trainingNodeAction>
>;

export function patchcoreTrainingIssue(selected: string[]): string | null {
  return selected.length
    ? null
    : '請先在訓練資料節點上傳正常圖片，再建立 Memory Bank。';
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
    ...(workspace.image_collections
      ? {
          image_collections: reconcileImageSets(
            workspace.image_collections,
            workspace.image_collections,
            workspace.image_collections,
            available,
          ),
        }
      : {}),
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
    const edges = workspace.workflow?.edges || [];
    const ordered: typeof nodes = [];
    const seen = new Set<string>();
    const visit = (node: (typeof nodes)[number]) => {
      if (seen.has(node.id)) return;
      seen.add(node.id);
      for (const edge of edges.filter((edge) => edge.target === node.id)) {
        const source = nodes.find((candidate) => candidate.id === edge.source);
        if (source) visit(source);
      }
      ordered.push(node);
    };
    nodes.forEach(visit);
    const processing = ordered.flatMap<Record<string, string | number>>(
      ({ data }) => {
        switch (data.kind) {
          case 'image_adjust':
            return [
              {
                kind: data.kind,
                brightness: data.brightness ?? 0,
                contrast: data.contrast ?? 1,
              },
            ];
          case 'denoise':
            return [{ kind: data.kind, blur_kernel: data.blur_kernel ?? 3 }];
          case 'grayscale':
            return [{ kind: data.kind }];
          case 'clahe':
            return [
              {
                kind: data.kind,
                clip_limit: data.clip_limit ?? 2,
                tile_grid_size: data.tile_grid_size ?? 8,
              },
            ];
          default:
            return [];
        }
      },
    );
    const align = nodes.find((n) => n.data.kind === 'align');
    return JSON.stringify({
      processing,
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
    : '目前影像處理、ROI、定位或輸入尺寸與此產物不同。校準及保存版本沿用產物設定；若要套用變更，請重新訓練。';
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
