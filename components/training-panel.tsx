'use client';
/* eslint-disable next/no-img-element -- Calibration previews are local generated inspection images. */
import {
  useEffect,
  useEffectEvent,
  useImperativeHandle,
  useLayoutEffect,
  useRef,
  useState,
  type Ref,
} from 'react';
import { Play, Upload, Save, CheckCircle2 } from 'lucide-react';
import { resultLabel } from '@/lib/result-presentation';
import DetectionDatasetInput from '@/components/detection-dataset-input';
import TrainingJsonInput from '@/components/training-json-input';
import ClassificationDatasetInput, {
  type ClassificationDataset,
} from '@/components/classification-dataset-input';
import NodeOutputAnchor from '@/components/node-output-anchor';
import CalibrationPreview from '@/components/calibration-preview';
import ConfidenceControl from '@/components/confidence-control';
import { Choice } from '@/components/inspection-controls';
import StudioButton from '@/components/studio-button';
import CollapsibleSection from '@/components/collapsible-section';
import FlowImagePicker from '@/components/flow-image-picker';
import { nodeImages } from '@/lib/node-images';
import { calibrationRuleDefaults } from '@/lib/calibration-rules';
import {
  patchcoreTrainingIssue,
  latestTrainingArtifactId,
  latestCalibration,
  trainingRecipeIssue,
  calibrationImageIssue,
  trainingNodeAction,
  type TrainingNodeAction,
} from '@/lib/training-flow';
import {
  api,
  defaultTraining,
  type Project,
  type Job,
  type TrainingArtifact,
  type TrainingConfig,
  type InspectionVersion,
  type Report,
  type ImageSets,
  type Kind,
  type Asset,
  type Method,
  type QualityRules,
} from '@/lib/inspection';
import { notifyAgentHandoff, resolveAgentAnchor } from '@/lib/agent-bridge';

// Draft rule values the Agent may adjust before you save the calibration.
export type TrainingRules = Pick<
  QualityRules,
  'threshold' | 'pixel_threshold' | 'min_area' | 'confidence'
>;

export type TrainingDraftChange = {
  key: string;
  label: string;
  from: number;
  to: number;
};

export type TrainingDraftResult = {
  ok: boolean;
  error?: string;
  changes?: TrainingDraftChange[];
};

export type TrainingPanelState = {
  locked: boolean;
  method: Method;
  config: TrainingConfig;
  rules: QualityRules;
  artifactId?: string;
  artifactReady: boolean;
  calibrationJobId: string;
  calibrationCompleted: boolean;
  calibrated: boolean;
  canPublish: boolean;
  versionName: string;
  trainingIssue: string | null;
  calibrationIssue: string | null;
  report: Report | null;
  // Sections rendered for the selected node.
  visibleSections: TrainingNodeAction[];
};

export type TrainingPanelHandle = {
  // Runs the persistent action of a section; only your own clicks use it.
  run: (action: TrainingNodeAction) => void;
  // Agent-safe, draft-only methods. They never save and refuse while locked.
  reveal: (section: TrainingNodeAction) => void;
  setConfig: (patch: Partial<TrainingConfig>) => TrainingDraftResult;
  setRules: (patch: Partial<TrainingRules>) => TrainingDraftResult;
  setVersionName: (name: string) => void;
  getState: () => TrainingPanelState;
};

type FieldSpec = {
  label: string;
  min: number;
  max: number;
  integer?: boolean;
  // Lower bound excluded (value must be greater than `min`).
  above?: boolean;
  multiple?: number;
};

// Ranges match backend contracts.TrainingConfig and lifecycle.Rules.
const CONFIG_FIELDS = {
  epochs: { label: 'Epochs', min: 1, max: 1000, integer: true },
  batch: { label: 'Batch size', min: 1, max: 256, integer: true },
  size: { label: '輸入尺寸', min: 64, max: 1024, integer: true, multiple: 32 },
  learning_rate: { label: 'Learning rate', min: 0, max: 1, above: true },
  patience: {
    label: 'Early stopping patience',
    min: 0,
    max: 1000,
    integer: true,
  },
  train_ratio: { label: '訓練集比例', min: 0.05, max: 0.95 },
  coreset_ratio: { label: 'Coreset 比例', min: 0, max: 1, above: true },
  max_vectors: { label: '記憶庫向量上限', min: 1, max: 50000, integer: true },
  seed: { label: '隨機種子', min: 0, max: 2147483647, integer: true },
} satisfies Record<string, FieldSpec>;
type ConfigKey = keyof typeof CONFIG_FIELDS;

const RULE_FIELDS = {
  threshold: { label: '異常判定門檻', min: 0, max: Infinity },
  pixel_threshold: { label: '像素門檻', min: 0, max: Infinity },
  min_area: { label: '最小面積', min: 1, max: 10000000, integer: true },
  confidence: { label: '最低信心', min: 0, max: 1 },
} satisfies Record<keyof TrainingRules, FieldSpec>;
type RuleKey = keyof TrainingRules;

const LOCKED_REFUSAL = '目前有工作執行中或正在處理操作，暫時無法修改設定。';

function fieldIssue(spec: FieldSpec, value: unknown, max = spec.max) {
  // Keep a space between Latin labels (Epochs, Batch size) and Chinese text.
  const name = /[A-Za-z]$/.test(spec.label) ? `${spec.label} ` : spec.label;
  if (typeof value !== 'number' || !Number.isFinite(value))
    return `${name}必須是數字`;
  if (spec.integer && !Number.isInteger(value)) return `${name}必須是整數`;
  if ((spec.above ? value <= spec.min : value < spec.min) || value > max)
    return `${name}必須${
      max === Infinity
        ? `不小於 ${spec.min}`
        : spec.above
          ? `大於 ${spec.min} 且不超過 ${max}`
          : `介於 ${spec.min} 到 ${max}`
    }`;
  if (spec.multiple && value % spec.multiple !== 0)
    return `${name}必須是 ${spec.multiple} 的倍數`;
  return null;
}

// Compact numbers for diff badges (4 significant digits).
function formatValue(value: number) {
  return String(Number(value.toPrecision(4)));
}

function isConfigKey(name: string): name is ConfigKey {
  return Object.keys(CONFIG_FIELDS).includes(name);
}

function isRuleKey(name: string): name is RuleKey {
  return Object.keys(RULE_FIELDS).includes(name);
}

// Fields the Agent just changed glow briefly with a from → to badge.
type AgentEdits = { badges: Record<string, string>; note: string };

export type TrainingPanelProps = {
  guided?: boolean;
  ref?: Ref<TrainingPanelHandle>;
  selectedKind: Kind | null;
  previewNodeId?: string | null;
  previewOpen?: boolean;
  onPreviewOpen?: () => void;
  onPreviewClose?: () => void;
  project: Project;
  artifacts: TrainingArtifact[];
  job: Job | null;
  disabled: boolean;
  prepare: () => Promise<Project>;
  onConfig: (config: TrainingConfig) => void;
  onProject: (project: Project) => void;
  onJob: (job: Job) => void;
  onRefresh: () => Promise<void>;
  onImages: (sets: ImageSets) => void;
  onUpload: () => void;
  onCalibrationUpload: () => void;
  onCalibrationFolder: () => void;
  onRemoveImages?: (images: Asset[]) => void;
  onInference: () => void;
  onBusyChange: (busy: boolean) => void;
};

export default function TrainingPanel({ ref, ...props }: TrainingPanelProps) {
  const { project, artifacts, job, selectedKind } = props;
  const selectedAction = selectedKind ? trainingNodeAction(selectedKind) : null;
  const supervisedTraining =
    selectedKind === 'train_classifier' || selectedKind === 'train_detector';
  const showDataset =
    selectedKind === 'train_input' && project.method !== 'patchcore';
  const showFeatureSettings =
    selectedKind === 'feature_extract' ||
    selectedKind === 'train_patchcore' ||
    supervisedTraining;
  const showCoresetSettings =
    selectedKind === 'coreset' || selectedKind === 'train_patchcore';
  const showTraining = showFeatureSettings || showCoresetSettings;
  const config = { ...defaultTraining, ...project.training };
  const projectCalibration =
    project.calibration &&
    (project.calibration.method === project.method ||
      project.jobs.some(
        (j) =>
          j.id === project.calibration?.job_id && j.method === project.method,
      ) ||
      artifacts.some(
        (a) =>
          a.id === project.calibration?.artifact_id &&
          a.method === project.method,
      ))
      ? project.calibration
      : null;
  const [selectedArtifact, setSelectedArtifact] = useState(() =>
    latestTrainingArtifactId(project),
  );
  const artifact = selectedArtifact
    ? artifacts.find((a) => a.id === selectedArtifact)
    : artifacts.find((a) => a.status === 'ready');
  const [calibrationSelection, setCalibrationJobId] = useState<string | null>(
    null,
  );
  const restoredCalibration = latestCalibration(
    project,
    artifact?.id || selectedArtifact,
  );
  const calibrationJobId =
    calibrationSelection ?? restoredCalibration?.id ?? '';
  const activeCalibration =
    job?.id === calibrationJobId
      ? job
      : project.jobs.find((j) => j.id === calibrationJobId) || null;
  const persisted =
    activeCalibration?.calibration ||
    (projectCalibration?.artifact_id === (artifact?.id || selectedArtifact)
      ? projectCalibration
      : null);
  const initialRules = persisted?.rules;
  const initialDefaults = calibrationRuleDefaults(
    project,
    artifact,
    initialRules,
  );
  const [busy, setBusy] = useState(false);
  const actionLock = useRef(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [feedbackAction, setFeedbackAction] =
    useState<TrainingNodeAction | null>(null);
  const errorRef = useRef<HTMLParagraphElement>(null);
  const trainSection = useRef<HTMLDetailsElement>(null);
  const advancedSection = useRef<HTMLDetailsElement>(null);
  const calibrationSection = useRef<HTMLDetailsElement>(null);
  const publishSection = useRef<HTMLDetailsElement>(null);
  const versionNameRef = useRef<HTMLInputElement>(null);
  // A reveal requested just before its node was selected applies after render.
  const pendingReveal = useRef<TrainingNodeAction | null>(null);
  // Agent edits made before the next render (consecutive commands) merge
  // here instead of overwriting each other with stale props.
  const configDraft = useRef<TrainingConfig | null>(null);
  const rulesDraft = useRef<TrainingRules | null>(null);
  const versionDraft = useRef<string | null>(null);
  const [agentEdits, setAgentEdits] = useState<AgentEdits | null>(null);
  const completedTraining = useRef<string | null>(
    job?.kind === 'training' && job.status === 'completed' ? job.id : null,
  );
  const maxSize = project.method === 'patchcore' ? 512 : 1024;
  const trainingIssue =
    !Number.isInteger(config.size) ||
    config.size % 32 !== 0 ||
    config.size < 64 ||
    config.size > maxSize
      ? `輸入尺寸必須是 64 到 ${maxSize} 的 32 倍數。`
      : project.method === 'patchcore'
        ? patchcoreTrainingIssue(project.image_sets.train)
        : !config.dataset_path.trim() &&
            !(project.method === 'classifier' && config.dataset_id)
          ? project.method === 'classifier'
            ? '請先在訓練資料節點上傳分類資料夾、Label CSV＋原圖片，或 JSON 資料集。'
            : '請先在訓練資料節點上傳圖片與 label 標註資料夾。'
          : null;
  const [threshold, setThreshold] = useState(initialDefaults.threshold);
  const [pixelThreshold, setPixelThreshold] = useState(
    initialDefaults.pixel_threshold,
  );
  const [minArea, setMinArea] = useState(initialDefaults.min_area);
  const [confidence, setConfidence] = useState(initialDefaults.confidence);
  const [versionName, setVersionName] = useState('');
  const [report, setReport] = useState<Report | null>(
    persisted?.report || null,
  );
  const [selectedImage, setSelectedImage] = useState('');
  const locked = props.disabled || busy;
  const rules = {
    threshold,
    pixel_threshold: pixelThreshold,
    min_area: minArea,
    normal_classes: initialDefaults.normal_classes,
    confidence,
    class_names: initialDefaults.class_names,
    expected_count: initialDefaults.expected_count,
    decision_enabled: initialDefaults.decision_enabled,
  };
  const rulesKey = JSON.stringify(rules);
  const loadedRuleSource = useRef({ artifactId: artifact?.id || '', rulesKey });
  const recipeIssue =
    project.method === 'patchcore'
      ? trainingRecipeIssue(project, artifact)
      : null;
  const calibrationIssue = calibrationImageIssue(
    project.image_sets.calibration,
    project.images,
    artifact,
  );
  const matchesPersistedRules =
    initialRules &&
    Object.entries(rules).every(
      ([key, value]) =>
        JSON.stringify(initialRules[key as keyof typeof initialRules]) ===
        JSON.stringify(value),
    );
  const calibrated =
    !!calibrationJobId &&
    persisted?.job_id === calibrationJobId &&
    persisted.artifact_id === artifact?.id &&
    !!matchesPersistedRules;
  const noQuality = project.method !== 'patchcore';
  const canPublish =
    artifact?.status === 'ready' &&
    (calibrated || (noQuality && !artifact.imported));
  const scoreGroups = ['OK', 'NG'].map((quality) => {
    const values = (report?.results || activeCalibration?.results || [])
      .filter((r) => r.actual === quality && !r.error)
      .map((r) => r.image_score ?? r.max_score)
      .filter((v): v is number => v !== undefined && Number.isFinite(v));
    return {
      quality,
      count: values.length,
      min: values.length ? Math.min(...values) : null,
      max: values.length ? Math.max(...values) : null,
    };
  });
  const calibrationResults =
    report?.results || activeCalibration?.results || [];
  const previewIds = new Set([
    ...project.image_sets.calibration,
    ...calibrationResults.map((result) => result.image_id),
  ]);
  const calibrationImages = nodeImages(project, 'calibration');
  const previewImages = calibrationImages
    .filter((image) => previewIds.has(image.id))
    .map((image) => ({
      image,
      result: calibrationResults.find((result) => result.image_id === image.id),
    }));
  const previewImageId = selectedImage || previewImages[0]?.image.id || '';

  async function action(
    fn: () => Promise<void>,
    scope: TrainingNodeAction | null = selectedAction,
  ) {
    if (actionLock.current || props.disabled) return;
    actionLock.current = true;
    setBusy(true);
    props.onBusyChange(true);
    setError('');
    setNotice('');
    setFeedbackAction(scope);
    try {
      await fn();
    } catch (e) {
      setNotice('');
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
      actionLock.current = false;
      props.onBusyChange(false);
    }
  }

  function importJson(form: FormData) {
    return action(async () => {
      setNotice('正在上傳訓練資料集…');
      const result = await api<{
        dataset_path: string;
        name: string;
        image_count: number;
        train_count?: number;
        validation_count?: number;
      }>(
        `/projects/${project.id}/training-datasets/${project.method}`,
        'POST',
        form,
      );
      props.onConfig({
        ...config,
        dataset_path: result.dataset_path,
        dataset_id: '',
      });
      setNotice(
        `已匯入 ${result.name}，共 ${result.image_count} 張圖片。${result.train_count !== undefined ? `訓練集 ${result.train_count} 張、驗證集 ${result.validation_count} 張。` : ''}`,
      );
      // Supervised training data is the images.upload handoff's target.
      notifyAgentHandoff('images.upload', {
        count: result.image_count,
        split: 'train',
      });
    });
  }

  function reveal(section: HTMLDetailsElement | null) {
    if (!section) return;
    section.open = true;
    section.scrollIntoView({ block: 'nearest' });
  }

  async function startTraining() {
    if (trainingIssue) throw Error(trainingIssue);
    const saved = await props.prepare();
    const next = await api<Job>(`/projects/${saved.id}/train`, 'POST', {
      method: saved.method,
      config: saved.training,
    });
    props.onJob(next);
    setNotice('訓練已啟動。');
    notifyAgentHandoff('training.start', { job_id: next.id });
  }

  async function runCalibration() {
    if (!artifact || artifact.status !== 'ready') {
      throw Error('尚無可用模型。請先完成建庫／訓練，再執行校準。');
    }
    if (calibrationIssue) throw Error(calibrationIssue);
    await props.prepare();
    const next = await api<Job>(
      `/projects/${project.id}/calibration-runs`,
      'POST',
      {
        artifact_id: artifact.id,
      },
    );
    setCalibrationJobId(next.id);
    setReport(null);
    props.onJob(next);
    setNotice('校準已啟動。');
    notifyAgentHandoff('calibration.run', { job_id: next.id });
  }

  async function publishVersion() {
    if (!artifact || artifact.status !== 'ready') {
      throw Error('尚無可用模型。請先完成建庫／訓練。');
    }
    if (!canPublish) {
      reveal(calibrationSection.current);
      throw Error('請先執行校準集，確認結果並保存設定，再保存檢測版本。');
    }
    if (!versionName.trim()) {
      setNotice('請輸入版本名稱，再按「保存檢測版本」。');
      reveal(publishSection.current);
      versionNameRef.current?.focus();
      return;
    }
    const version = await api<InspectionVersion>(
      `/projects/${project.id}/versions`,
      'POST',
      {
        artifact_id: artifact.id,
        name: versionName.trim(),
        ...(calibrated ? { calibration_job_id: calibrationJobId } : {}),
        recognition_only: noQuality,
        rules,
      },
    );
    await props.onRefresh();
    setNotice(
      `版本「${version.name}」已保存，可前往圖片測試或請 J.A.R.V.I.S. 建立應用。`,
    );
    notifyAgentHandoff('version.publish', { version_id: version.id });
  }

  function sectionElement(section: TrainingNodeAction) {
    return section === 'train'
      ? trainSection.current
      : section === 'calibrate'
        ? calibrationSection.current
        : publishSection.current;
  }

  function markAgentEdits(
    changes: { key: string; badge: string }[],
    note: string,
  ) {
    setAgentEdits((previous) => ({
      badges: {
        ...previous?.badges,
        ...Object.fromEntries(changes.map(({ key, badge }) => [key, badge])),
      },
      note,
    }));
  }

  function describeChanges(changes: TrainingDraftChange[]) {
    return changes
      .map(
        ({ label, from, to }) =>
          `${label} ${formatValue(from)} → ${formatValue(to)}`,
      )
      .join('、');
  }

  useLayoutEffect(() => {
    // Props and state now include every Agent edit made before this render.
    configDraft.current = null;
    rulesDraft.current = null;
    versionDraft.current = null;
    const element = pendingReveal.current
      ? sectionElement(pendingReveal.current)
      : null;
    if (element) {
      pendingReveal.current = null;
      reveal(element);
    }
  });

  useEffect(() => {
    if (!agentEdits) return;
    const timer = setTimeout(() => setAgentEdits(null), 6000);
    return () => clearTimeout(timer);
  }, [agentEdits]);

  useEffect(() => {
    if (error && feedbackAction === selectedAction) {
      errorRef.current?.focus();
      errorRef.current?.scrollIntoView({ block: 'nearest' });
    }
  }, [error, feedbackAction, selectedAction]);

  function restoreArtifact(value: string) {
    const restored = latestCalibration(project, value);
    const saved =
      restored?.calibration ||
      (projectCalibration?.artifact_id === value ? projectCalibration : null);
    const next = calibrationRuleDefaults(
      project,
      artifacts.find((entry) => entry.id === value),
      saved?.rules,
    );
    loadedRuleSource.current = {
      artifactId: artifacts.find((entry) => entry.id === value)?.id || '',
      rulesKey: JSON.stringify(next),
    };
    setSelectedArtifact(value);
    setCalibrationJobId(null);
    setReport(saved?.report || null);
    setSelectedImage('');
    setThreshold(next.threshold);
    setPixelThreshold(next.pixel_threshold);
    setMinArea(next.min_area);
    setConfidence(next.confidence);
  }
  const restoreLoadedArtifact = useEffectEvent((value: string) =>
    restoreArtifact(value),
  );

  useEffect(() => {
    if (!artifact || loadedRuleSource.current.artifactId === artifact.id)
      return;
    const previous = loadedRuleSource.current;
    const restore = !!previous.artifactId || previous.rulesKey === rulesKey;
    loadedRuleSource.current = { artifactId: artifact.id, rulesKey };
    // A first async load must not overwrite edits made while waiting. A new
    // training artifact has its own rules and must not inherit the old one's.
    if (restore) restoreLoadedArtifact(artifact.id);
  }, [artifact, rulesKey]);

  useEffect(() => {
    if (
      job?.kind === 'training' &&
      job.method === project.method &&
      job.status === 'completed' &&
      job.artifact_id &&
      completedTraining.current !== job.id
    ) {
      completedTraining.current = job.id;
      setSelectedArtifact(job.artifact_id);
      setCalibrationJobId('');
      setReport(null);
    }
  }, [job, project.method]);

  const completedCalibration =
    activeCalibration?.status === 'completed' &&
    activeCalibration.artifact_id === artifact?.id &&
    !activeCalibration.results.some((r) => r.error);
  useEffect(() => {
    if (!calibrationJobId || !completedCalibration) return;
    const controller = new AbortController();
    const timer = setTimeout(() => {
      void api<Report>(
        `/jobs/${calibrationJobId}/evaluate`,
        'POST',
        JSON.parse(rulesKey),
        controller.signal,
      )
        .then((value) => {
          if (!controller.signal.aborted) setReport(value);
        })
        .catch((e) => {
          if (!controller.signal.aborted) {
            setFeedbackAction('calibrate');
            setError(String(e));
          }
        });
    }, 300);
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [calibrationJobId, completedCalibration, rulesKey]);

  useImperativeHandle(ref, () => ({
    run: (stage) => {
      if (locked) return;
      reveal(sectionElement(stage));
      void action(
        stage === 'train'
          ? startTraining
          : stage === 'calibrate'
            ? runCalibration
            : publishVersion,
        stage,
      );
    },
    reveal: (section) => {
      const element = sectionElement(section);
      if (element) return reveal(element);
      pendingReveal.current = section;
      // Forget it if the node is not selected soon; a late reveal would jump.
      setTimeout(() => {
        if (pendingReveal.current === section) pendingReveal.current = null;
      }, 3000);
    },
    setConfig: (patch) => {
      if (locked) return { ok: false, error: LOCKED_REFUSAL };
      const base = configDraft.current ?? config;
      const next: TrainingConfig = { ...base };
      const changes: TrainingDraftChange[] = [];
      for (const [name, value] of Object.entries(patch)) {
        if (value === undefined) continue;
        if (!isConfigKey(name))
          return {
            ok: false,
            error: `J.A.R.V.I.S. 不能修改「${name}」這項訓練設定`,
          };
        const spec: FieldSpec = CONFIG_FIELDS[name];
        if (typeof value !== 'number')
          return { ok: false, error: fieldIssue(spec, value) ?? '' };
        const issue = fieldIssue(
          spec,
          value,
          name === 'size' ? maxSize : spec.max,
        );
        if (issue) return { ok: false, error: issue };
        if (base[name] !== value)
          changes.push({
            key: name,
            label: spec.label,
            from: base[name],
            to: value,
          });
        next[name] = value;
      }
      if (!changes.length) return { ok: true, changes };
      configDraft.current = next;
      props.onConfig(next);
      markAgentEdits(
        changes.map(({ key, from, to }) => ({
          key,
          badge: `${formatValue(from)} → ${formatValue(to)}`,
        })),
        `J.A.R.V.I.S. 已調整：${describeChanges(changes)}`,
      );
      // Show the edited fields when their node is selected.
      for (const section of [trainSection.current, advancedSection.current])
        if (section) section.open = true;
      resolveAgentAnchor(`training.field.${changes[0].key}`)?.scrollIntoView({
        block: 'nearest',
      });
      return { ok: true, changes };
    },
    setRules: (patch) => {
      if (locked) return { ok: false, error: LOCKED_REFUSAL };
      const patchcore = project.method === 'patchcore';
      const base: TrainingRules = rulesDraft.current ?? {
        threshold,
        pixel_threshold: pixelThreshold,
        min_area: minArea,
        confidence,
      };
      const next: TrainingRules = { ...base };
      const changes: TrainingDraftChange[] = [];
      for (const [name, value] of Object.entries(patch)) {
        if (value === undefined) continue;
        if (!isRuleKey(name))
          return {
            ok: false,
            error: `J.A.R.V.I.S. 不能修改「${name}」這項品質規則`,
          };
        // Same controls as the UI: PatchCore uses thresholds, the supervised
        // methods only a minimum confidence.
        if (patchcore === (name === 'confidence'))
          return {
            ok: false,
            error: patchcore
              ? 'PatchCore 以異常門檻判定，沒有最低信心可調整'
              : '這個方法只能調整最低信心（confidence）',
          };
        const spec: FieldSpec = RULE_FIELDS[name];
        const issue = fieldIssue(spec, value);
        if (issue) return { ok: false, error: issue };
        if (base[name] !== value)
          changes.push({
            key: name,
            label: spec.label,
            from: base[name],
            to: value,
          });
        next[name] = value;
      }
      if (!changes.length) return { ok: true, changes };
      rulesDraft.current = next;
      setThreshold(next.threshold);
      setPixelThreshold(next.pixel_threshold);
      setMinArea(next.min_area);
      setConfidence(next.confidence);
      markAgentEdits(
        changes.map(({ key, from, to }) => ({
          key,
          badge: `${formatValue(from)} → ${formatValue(to)}`,
        })),
        `J.A.R.V.I.S. 已調整：${describeChanges(changes)}，保存校準前不會生效`,
      );
      if (calibrationSection.current) calibrationSection.current.open = true;
      return { ok: true, changes };
    },
    setVersionName: (name) => {
      if (locked) return;
      const next = name.trim().slice(0, 100);
      const previous = versionDraft.current ?? versionName;
      if (next === previous) return;
      versionDraft.current = next;
      setVersionName(next);
      markAgentEdits(
        [{ key: 'version_name', badge: 'J.A.R.V.I.S. 填入' }],
        `J.A.R.V.I.S. 已填入版本名稱「${next}」`,
      );
      if (publishSection.current) publishSection.current.open = true;
    },
    getState: () => ({
      locked,
      method: project.method,
      config: configDraft.current ?? config,
      rules: { ...rules, ...rulesDraft.current },
      artifactId: artifact?.id,
      artifactReady: artifact?.status === 'ready',
      calibrationJobId,
      calibrationCompleted: completedCalibration,
      calibrated,
      canPublish,
      versionName: versionDraft.current ?? versionName,
      trainingIssue,
      calibrationIssue,
      report,
      visibleSections: (['train', 'calibrate', 'publish'] as const).filter(
        (section) =>
          section === 'train'
            ? showTraining
            : section === 'calibrate'
              ? selectedKind === 'validation'
              : selectedKind === 'publish',
      ),
    }),
  }));

  function update<K extends keyof TrainingConfig>(
    key: K,
    value: TrainingConfig[K],
  ) {
    props.onConfig({ ...config, [key]: value });
  }

  // Keep job state and the imperative runner alive as the node selection changes.
  if (!showDataset && !showTraining && !selectedAction) return null;

  // Ring + from → to badge on a field the Agent just changed (CSS ::after).
  const agentMark = (key: string) => {
    const badge = agentEdits?.badges[key];
    return badge
      ? { 'data-agent-edit': 'changed', 'data-agent-badge': badge }
      : {};
  };
  const ruleNote = (['threshold', 'pixel_threshold', 'min_area'] as const)
    .filter((key) => agentEdits?.badges[key])
    .map((key) => `${RULE_FIELDS[key].label} ${agentEdits?.badges[key]}`)
    .join('、');
  const agentBadges = {
    threshold: agentEdits?.badges.threshold,
    confidence: agentEdits?.badges.confidence,
  };
  const calibrationPreview = (
    <CalibrationPreview
      initialExpanded
      key={`${artifact?.id}:${calibrationJobId}`}
      images={previewImages}
      selectedId={previewImageId}
      onSelect={setSelectedImage}
      method={project.method}
      jobId={calibrationJobId}
      ready={!!completedCalibration}
      disabled={locked}
      threshold={threshold}
      pixelThreshold={pixelThreshold}
      minArea={minArea}
      confidence={confidence}
      agentBadges={agentBadges}
      onConfidence={setConfidence}
      onThreshold={setThreshold}
      onClose={() => props.onPreviewClose?.()}
    />
  );
  return (
    <section
      className="training-panel"
      aria-label={props.guided ? '引導操作' : '節點設定'}
    >
      <output className="sr-only">{agentEdits?.note ?? ''}</output>
      {props.guided &&
        selectedKind === 'validation' &&
        props.previewOpen &&
        calibrationPreview}
      {selectedKind === 'validation' &&
        !props.guided &&
        props.previewOpen &&
        props.previewNodeId && (
          <NodeOutputAnchor nodeId={props.previewNodeId} constrain>
            <CalibrationPreview
              initialExpanded
              key={`${artifact?.id}:${calibrationJobId}`}
              images={previewImages}
              selectedId={previewImageId}
              onSelect={setSelectedImage}
              method={project.method}
              jobId={calibrationJobId}
              ready={!!completedCalibration}
              disabled={locked}
              threshold={threshold}
              pixelThreshold={pixelThreshold}
              minArea={minArea}
              confidence={confidence}
              agentBadges={agentBadges}
              onConfidence={setConfidence}
              onThreshold={setThreshold}
              onClose={() => props.onPreviewClose?.()}
            />
          </NodeOutputAnchor>
        )}

      {error && feedbackAction === selectedAction && (
        <p ref={errorRef} tabIndex={-1} role="alert" className="notice error">
          {error}
        </p>
      )}
      {notice && feedbackAction === selectedAction && (
        <output className="notice">{notice}</output>
      )}
      {selectedAction && artifact?.reason && (
        <p className="notice">{artifact.reason}</p>
      )}
      {selectedAction && recipeIssue && (
        <output className="notice">{recipeIssue}</output>
      )}
      {project.method === 'classifier' && showDataset && (
        <ClassificationDatasetInput
          projectId={project.id}
          config={config}
          disabled={locked}
          onConfig={props.onConfig}
          onJsonImport={importJson}
          onImport={(files, labels) =>
            action(async () => {
              const images = files.filter(
                (file) =>
                  /\.(png|jpe?g|webp|bmp|tiff?)$/i.test(file.name) &&
                  !file.webkitRelativePath
                    .split('/')
                    .some((part) => part.startsWith('.')),
              );
              if (!images.length) throw Error('選取的資料夾沒有支援的圖片。');
              if (
                images.length > 10000 ||
                images.reduce((sum, file) => sum + file.size, 0) >
                  256 * 1024 * 1024
              )
                throw Error('單次最多上傳 10000 張圖片、256 MB。');
              const form = new FormData();
              if (labels) {
                if (labels.size > 2 * 1024 * 1024)
                  throw Error('分類 CSV 上限 2 MB。');
                form.append('format', 'classification_csv');
                form.append('labels', labels);
              }
              for (const file of images)
                form.append(
                  'files',
                  file,
                  file.webkitRelativePath || file.name,
                );
              setNotice(`正在匯入 ${images.length} 張分類圖片…`);
              const dataset = await api<ClassificationDataset>(
                `/projects/${project.id}/classification-datasets`,
                'POST',
                form,
              );
              props.onConfig({
                ...config,
                dataset_id: dataset.id,
                dataset_path: '',
              });
              setNotice(
                `已匯入 ${Object.keys(dataset.classes).length} 類、${dataset.image_count} 張圖片。${dataset.split_source === 'folders' ? `沿用原訓練／驗證切分，另保留 ${dataset.excluded_test_images ?? 0} 張測試圖片。` : ''}`,
              );
              // No dataset_id here: the server reads that key as a label
              // dataset ref.
              notifyAgentHandoff('images.upload', {
                count: dataset.image_count,
                split: 'train',
              });
            })
          }
        />
      )}
      {showDataset && project.method !== 'classifier' && (
        <CollapsibleSection title="已標註訓練資料集">
          <DetectionDatasetInput
            projectId={project.id}
            datasetPath={config.dataset_path}
            disabled={locked}
            seed={config.seed}
            onImport={importJson}
          />
          <CollapsibleSection title="使用 JSON 資料集">
            <TrainingJsonInput
              datasetPath={config.dataset_path}
              disabled={locked}
              onImport={importJson}
            />
          </CollapsibleSection>
        </CollapsibleSection>
      )}
      {showTraining && (
        <CollapsibleSection
          ref={trainSection}
          title={selectedKind === 'coreset' ? '抽樣設定' : '訓練設定'}
        >
          {trainingIssue && <p className="notice">{trainingIssue}</p>}
          <CollapsibleSection
            ref={advancedSection}
            title="進階訓練設定"
            defaultOpen={!props.guided}
          >
            {showFeatureSettings && (
              <label>
                本機初始權重路徑
                <input
                  value={config.model_path}
                  disabled={locked}
                  onChange={(e) => update('model_path', e.target.value)}
                  placeholder="留空使用本機已設定的模型"
                />
              </label>
            )}
            <div className="training-fields">
              {showFeatureSettings && (
                <>
                  <label
                    data-agent-anchor="training.field.size"
                    {...agentMark('size')}
                  >
                    輸入尺寸
                    <input
                      type="number"
                      min="64"
                      max={maxSize}
                      step="32"
                      value={config.size}
                      disabled={locked}
                      onChange={(e) => update('size', Number(e.target.value))}
                    />
                  </label>
                  <label htmlFor="training-device">
                    運算裝置
                    <Choice
                      id="training-device"
                      value={config.device}
                      disabled={locked}
                      label="訓練運算裝置"
                      onChange={(v) => update('device', v)}
                      options={[
                        {
                          value: config.device.startsWith('cuda:')
                            ? config.device
                            : 'cuda',
                          label: 'GPU（此工作站固定使用）',
                        },
                      ]}
                    />
                  </label>
                </>
              )}
              {showCoresetSettings && (
                <>
                  <label
                    data-agent-anchor="training.field.coreset_ratio"
                    {...agentMark('coreset_ratio')}
                  >
                    Coreset 比例
                    <input
                      type="number"
                      min="0.001"
                      max="1"
                      step="0.01"
                      value={config.coreset_ratio}
                      disabled={locked}
                      onChange={(e) =>
                        update('coreset_ratio', Number(e.target.value))
                      }
                    />
                  </label>
                  <label
                    data-agent-anchor="training.field.max_vectors"
                    {...agentMark('max_vectors')}
                  >
                    記憶庫向量上限
                    <input
                      type="number"
                      min="1"
                      max="50000"
                      step="100"
                      value={config.max_vectors}
                      disabled={locked}
                      onChange={(e) =>
                        update('max_vectors', Number(e.target.value))
                      }
                    />
                  </label>
                </>
              )}
              {showFeatureSettings && (
                <label
                  data-agent-anchor="training.field.batch"
                  {...agentMark('batch')}
                >
                  Batch size
                  <input
                    type="number"
                    min="1"
                    max="256"
                    value={config.batch}
                    disabled={locked}
                    onChange={(e) => update('batch', Number(e.target.value))}
                  />
                </label>
              )}
              {supervisedTraining && (
                <>
                  <label
                    data-agent-anchor="training.field.epochs"
                    {...agentMark('epochs')}
                  >
                    Epochs
                    <input
                      type="number"
                      min="1"
                      max="1000"
                      value={config.epochs}
                      disabled={locked}
                      onChange={(e) => update('epochs', Number(e.target.value))}
                    />
                  </label>
                  <label
                    data-agent-anchor="training.field.learning_rate"
                    {...agentMark('learning_rate')}
                  >
                    Learning rate
                    <input
                      type="number"
                      min="0.000001"
                      max="1"
                      step="0.0001"
                      value={config.learning_rate}
                      disabled={locked}
                      onChange={(e) =>
                        update('learning_rate', Number(e.target.value))
                      }
                    />
                  </label>
                  <label
                    data-agent-anchor="training.field.patience"
                    {...agentMark('patience')}
                  >
                    Early stopping patience
                    <input
                      type="number"
                      min="0"
                      max="1000"
                      value={config.patience}
                      disabled={locked}
                      onChange={(e) =>
                        update('patience', Number(e.target.value))
                      }
                    />
                  </label>
                </>
              )}
              {(showCoresetSettings || supervisedTraining) && (
                <label
                  data-agent-anchor="training.field.seed"
                  {...agentMark('seed')}
                >
                  隨機種子
                  <input
                    type="number"
                    min="0"
                    step="1"
                    value={config.seed}
                    disabled={locked}
                    onChange={(e) => update('seed', Number(e.target.value))}
                  />
                </label>
              )}
            </div>
          </CollapsibleSection>
          <StudioButton
            className="primary full"
            data-agent-anchor="training.start"
            disabled={locked || !!trainingIssue}
            onClick={() => void action(startTraining)}
          >
            <Play size={16} />
            {project.method === 'patchcore'
              ? '開始學習正常外觀'
              : '開始本機訓練'}
          </StudioButton>
          {supervisedTraining && !props.guided && (
            <StudioButton
              className="secondary full"
              data-agent-anchor="training.import-model"
              disabled={locked || !config.model_path.trim()}
              onClick={() =>
                void action(async () => {
                  const saved = await props.prepare();
                  const imported = await api<TrainingArtifact | Job>(
                    `/projects/${saved.id}/import-model`,
                    'POST',
                    { method: saved.method, model_path: config.model_path },
                  );
                  if ('results' in imported) props.onJob(imported);
                  else setSelectedArtifact(imported.id);
                  await props.onRefresh();
                  setNotice('模型已送入匯入驗證流程，完成後可設定校準。');
                })
              }
            >
              <Upload size={16} />
              匯入外部已訓練模型並驗證
            </StudioButton>
          )}
        </CollapsibleSection>
      )}
      {selectedKind === 'validation' && (
        <CollapsibleSection
          ref={calibrationSection}
          title={
            project.method === 'patchcore' ? '品質規則與校準' : '信心設定與預覽'
          }
        >
          <div className="toolbar">
            <StudioButton
              className="primary"
              data-agent-anchor="calibration.upload"
              disabled={locked}
              onClick={props.onCalibrationUpload}
            >
              <Upload size={16} /> 上傳校準圖片
            </StudioButton>
            <StudioButton
              className="secondary"
              data-agent-anchor="calibration.upload-folder"
              disabled={locked}
              onClick={props.onCalibrationFolder}
            >
              上傳校準資料夾
            </StudioButton>
          </div>
          {calibrationIssue && (
            <output className="muted">
              {project.image_sets.calibration.length
                ? calibrationIssue
                : '請上傳校準圖片'}
            </output>
          )}
          <FlowImagePicker
            label="校準圖片"
            images={calibrationImages.filter(
              (image) =>
                image.id !== project.golden_id &&
                !calibrationImageIssue([image.id], project.images, artifact),
            )}
            selected={project.image_sets.calibration}
            disabled={locked}
            onChange={(calibration) =>
              props.onImages({ ...project.image_sets, calibration })
            }
          />
          {props.onRemoveImages && calibrationImages.length > 0 && (
            <StudioButton
              className="danger-quiet full"
              disabled={locked}
              onClick={() => props.onRemoveImages?.(calibrationImages)}
            >
              刪除此節點全部圖片
            </StudioButton>
          )}
          {/* PatchCore thresholds live in the preview; while it is closed this
              button stands in for the threshold control. */}
          <StudioButton
            className="secondary full"
            data-agent-anchor={
              project.method === 'patchcore' && !props.previewOpen
                ? 'calibration.threshold'
                : 'calibration.preview'
            }
            {...(project.method === 'patchcore' && !props.previewOpen
              ? agentMark('threshold')
              : {})}
            disabled={!previewImages.length}
            onClick={props.onPreviewOpen}
          >
            {project.method === 'patchcore'
              ? '檢視圖片與調整門檻'
              : '檢視圖片與調整信心'}
          </StudioButton>
          {project.method !== 'patchcore' && (
            <>
              <ConfidenceControl
                value={confidence}
                disabled={locked}
                anchor={
                  props.previewOpen
                    ? 'calibration.confidence.inline'
                    : 'calibration.confidence'
                }
                agentBadge={agentBadges.confidence}
                onChange={setConfidence}
              />
            </>
          )}
          {ruleNote && (
            <output className="training-agent-note">
              J.A.R.V.I.S. 已調整：{ruleNote}（尚未保存）
            </output>
          )}
          <StudioButton
            className="secondary full"
            data-agent-anchor="calibration.run"
            disabled={locked || !artifact || artifact.status !== 'ready'}
            onClick={() => void action(runCalibration)}
          >
            <Play size={16} />
            執行校準集
          </StudioButton>
          {report && (
            <div className="calibration-readout">
              <p>已完成 {report.results.length} 張校準檢測。</p>
              {project.method === 'patchcore' &&
                scoreGroups.some((group) => group.count > 0) &&
                scoreGroups.map((group) => (
                  <p key={group.quality}>
                    {group.quality} 真值 · {group.count} 張
                    {group.min !== null && group.max !== null
                      ? ` · 分數 ${group.min.toFixed(4)} ～ ${group.max.toFixed(4)}`
                      : ''}
                  </p>
                ))}
            </div>
          )}
          {!!activeCalibration?.results.length && (
            <div className="calibration-readout">
              <div className="calibration-score-list">
                {(report?.results || activeCalibration.results).map((r) => (
                  <button
                    type="button"
                    className="secondary full"
                    key={r.image_id}
                    onClick={() => {
                      setSelectedImage(r.image_id);
                      props.onPreviewOpen?.();
                    }}
                    aria-pressed={previewImageId === r.image_id}
                  >
                    <span>{r.name}</span>
                    <span>
                      {project.method === 'patchcore' &&
                      (r.image_score ?? r.max_score) !== undefined
                        ? `${(r.image_score ?? r.max_score)?.toFixed(4)} · `
                        : ''}
                      {resultLabel(project.method, r)}
                    </span>
                  </button>
                ))}
              </div>
            </div>
          )}
          <StudioButton
            className="primary full"
            data-agent-anchor="calibration.save"
            disabled={locked || !completedCalibration || !artifact}
            onClick={() =>
              void action(async () => {
                await props.prepare();
                const updated = await api<Project>(
                  `/jobs/${calibrationJobId}/calibrate`,
                  'POST',
                  rules,
                );
                props.onProject(updated);
                const savedJob = updated.jobs.find(
                  (j) => j.id === calibrationJobId,
                );
                if (savedJob) props.onJob(savedJob);
                setNotice('校準設定已保存，可建立檢測版本。');
                notifyAgentHandoff('calibration.save', {
                  job_id: calibrationJobId,
                });
              })
            }
          >
            <Save size={16} />
            {noQuality ? '保存信心設定' : '保存校準與品質規則'}
          </StudioButton>
          {calibrated && (
            <p className="muted">
              <CheckCircle2 size={14} /> 本次規則已保存
            </p>
          )}
        </CollapsibleSection>
      )}
      {selectedKind === 'publish' && (
        <CollapsibleSection ref={publishSection} title="版本設定">
          <label
            data-agent-anchor="publish.version-name"
            {...agentMark('version_name')}
          >
            版本名稱
            <input
              ref={versionNameRef}
              value={versionName}
              disabled={locked}
              maxLength={100}
              placeholder="例如：工件 A v1"
              onChange={(e) => setVersionName(e.target.value)}
            />
          </label>
          {artifact?.imported && !calibrated && (
            <p className="muted">需先保存校準規則</p>
          )}
          <StudioButton
            className="primary full"
            data-agent-anchor="publish.save"
            disabled={locked || !canPublish || !versionName.trim()}
            onClick={() => void action(publishVersion)}
          >
            <Save size={16} />
            保存檢測版本
          </StudioButton>
          <StudioButton
            className="secondary full"
            data-agent-anchor="publish.goto-inference"
            disabled={locked}
            onClick={props.onInference}
          >
            前往圖片測試
          </StudioButton>
        </CollapsibleSection>
      )}
    </section>
  );
}
