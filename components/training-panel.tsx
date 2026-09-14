'use client';
/* eslint-disable next/no-img-element -- Calibration previews are local generated inspection images. */
import {
  useEffect,
  useEffectEvent,
  useImperativeHandle,
  useRef,
  useState,
  type Ref,
} from 'react';
import { Play, Upload, Save, CheckCircle2, Database } from 'lucide-react';
import ClassificationDatasetInput, {
  type ClassificationDataset,
} from '@/components/classification-dataset-input';
import NodeOutputAnchor from '@/components/node-output-anchor';
import CalibrationPreview from '@/components/calibration-preview';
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
  decisionLabel,
  type Project,
  type Job,
  type TrainingArtifact,
  type TrainingConfig,
  type InspectionVersion,
  type Report,
  type ImageSets,
  type Kind,
  type Asset,
} from '@/lib/inspection';

export type TrainingPanelHandle = {
  run: (action: TrainingNodeAction) => void;
};

type Props = {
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
  onArtifact: (id: string) => void;
  onRefresh: () => Promise<void>;
  onImages: (sets: ImageSets) => void;
  onUpload: () => void;
  onCalibrationUpload: () => void;
  onCalibrationFolder: () => void;
  onRemoveImages?: (images: Asset[]) => void;
  onInference: () => void;
  onBusyChange: (busy: boolean) => void;
};

export default function TrainingPanel({ ref, ...props }: Props) {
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
  const showArtifact =
    selectedKind === 'memory_bank' ||
    selectedKind === 'train_patchcore' ||
    supervisedTraining ||
    selectedKind === 'validation' ||
    selectedKind === 'publish';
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
  const calibrationSection = useRef<HTMLDetailsElement>(null);
  const publishSection = useRef<HTMLDetailsElement>(null);
  const versionNameRef = useRef<HTMLInputElement>(null);
  const completedTraining = useRef<string | null>(
    job?.kind === 'training' && job.status === 'completed' ? job.id : null,
  );
  const trainingIssue =
    project.method === 'patchcore'
      ? patchcoreTrainingIssue(project.image_sets.train)
      : !config.dataset_path.trim() &&
          !(project.method === 'classifier' && config.dataset_id)
        ? project.method === 'classifier'
          ? '請先在訓練資料節點上傳分類資料夾，或設定已標註資料集 JSON 路徑。'
          : '請先在訓練資料節點設定已標註資料集 JSON 路徑。'
        : null;
  const [threshold, setThreshold] = useState(initialDefaults.threshold);
  const [pixelThreshold, setPixelThreshold] = useState(
    initialDefaults.pixel_threshold,
  );
  const [minArea, setMinArea] = useState(initialDefaults.min_area);
  const [normalClasses, setNormalClasses] = useState(
    initialDefaults.normal_classes.join(', '),
  );
  const [classNames, setClassNames] = useState(
    initialDefaults.class_names.join(', '),
  );
  const [confidence, setConfidence] = useState(initialDefaults.confidence);
  const [expectedCount, setExpectedCount] = useState(
    initialDefaults.expected_count,
  );
  const [decisionEnabled, setDecisionEnabled] = useState(
    initialDefaults.decision_enabled,
  );
  const [versionName, setVersionName] = useState('');
  const [report, setReport] = useState<Report | null>(
    persisted?.report || null,
  );
  const [selectedImage, setSelectedImage] = useState('');
  const locked = props.disabled || busy;
  const list = (text: string) =>
    text
      .split(',')
      .map((v) => v.trim())
      .filter(Boolean);
  const rules = {
    threshold,
    pixel_threshold: pixelThreshold,
    min_area: minArea,
    normal_classes: list(normalClasses),
    confidence,
    class_names: list(classNames),
    expected_count: expectedCount,
    decision_enabled: decisionEnabled,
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
  const noQuality = project.method !== 'patchcore' && !decisionEnabled;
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
  }

  async function runCalibration() {
    if (!artifact || artifact.status !== 'ready') {
      throw Error('尚無可用訓練產物。請先完成建庫／訓練，再執行校準。');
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
  }

  async function publishVersion() {
    if (!artifact || artifact.status !== 'ready') {
      throw Error('尚無可用訓練產物。請先完成建庫／訓練。');
    }
    if (!canPublish) {
      reveal(calibrationSection.current);
      throw Error(
        '請先執行校準集，確認結果並按「保存校準與品質規則」，再保存檢測版本。',
      );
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
    setNotice(`版本「${version.name}」已保存。切換 Inference 選用此版本。`);
  }

  useImperativeHandle(ref, () => ({
    run: (stage) => {
      if (locked) return;
      reveal(
        stage === 'train'
          ? trainSection.current
          : stage === 'calibrate'
            ? calibrationSection.current
            : publishSection.current,
      );
      void action(
        stage === 'train'
          ? startTraining
          : stage === 'calibrate'
            ? runCalibration
            : publishVersion,
        stage,
      );
    },
  }));

  useEffect(() => {
    if (error && feedbackAction === selectedAction) {
      errorRef.current?.focus();
      errorRef.current?.scrollIntoView({ block: 'nearest' });
    }
  }, [error, feedbackAction, selectedAction]);

  function selectArtifact(value: string) {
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
    setNormalClasses(next.normal_classes.join(', '));
    setClassNames(next.class_names.join(', '));
    setConfidence(next.confidence);
    setExpectedCount(next.expected_count);
    setDecisionEnabled(next.decision_enabled);
  }
  const restoreLoadedArtifact = useEffectEvent((value: string) =>
    selectArtifact(value),
  );

  const onArtifact = props.onArtifact;
  useEffect(() => {
    onArtifact(artifact?.id || '');
  }, [artifact?.id, onArtifact]);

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

  function update<K extends keyof TrainingConfig>(
    key: K,
    value: TrainingConfig[K],
  ) {
    props.onConfig({ ...config, [key]: value });
  }

  // Keep job state and the imperative runner alive as the node selection changes.
  if (!showDataset && !showTraining && !showArtifact) return null;

  return (
    <section className="training-panel" aria-label="節點設定">
      {selectedKind === 'validation' &&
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
              onThreshold={setThreshold}
              onPixelThreshold={setPixelThreshold}
              onMinArea={setMinArea}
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
      {project.method === 'classifier' &&
        (showDataset || supervisedTraining) && (
          <ClassificationDatasetInput
            projectId={project.id}
            config={config}
            disabled={locked}
            onConfig={props.onConfig}
            onImport={(files) =>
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
                  `已匯入 ${Object.keys(dataset.classes).length} 類、${dataset.image_count} 張圖片。`,
                );
              })
            }
          />
        )}
      {showDataset && project.method !== 'classifier' && (
        <CollapsibleSection title="已標註訓練資料集">
          <label>
            訓練資料集 JSON 路徑
            <input
              value={config.dataset_path}
              disabled={locked}
              placeholder="例如 C:/datasets/part/training.json"
              onChange={(event) => update('dataset_path', event.target.value)}
            />
            <small>
              每張圖片須有物件框標註，並分為
              train／validation；無物件圖片使用空框清單。
            </small>
          </label>
        </CollapsibleSection>
      )}
      {showTraining && (
        <CollapsibleSection
          ref={trainSection}
          title={selectedKind === 'coreset' ? '抽樣設定' : '訓練設定'}
        >
          {trainingIssue && <p className="notice">{trainingIssue}</p>}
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
                <label>
                  輸入尺寸
                  <input
                    type="number"
                    min="64"
                    max="1024"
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
                      { value: 'cpu', label: 'CPU' },
                      { value: 'cuda', label: 'CUDA GPU' },
                    ]}
                  />
                </label>
              </>
            )}
            {showCoresetSettings && (
              <>
                <label>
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
                <label>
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
            {supervisedTraining && (
              <>
                <label>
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
                <label>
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
                <label>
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
                <label>
                  Early stopping patience
                  <input
                    type="number"
                    min="0"
                    max="1000"
                    value={config.patience}
                    disabled={locked}
                    onChange={(e) => update('patience', Number(e.target.value))}
                  />
                </label>
              </>
            )}
            {(showCoresetSettings || supervisedTraining) && (
              <label>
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
          <StudioButton
            className="primary full"
            disabled={locked || !!trainingIssue}
            onClick={() => void action(startTraining)}
          >
            <Play size={16} />
            {project.method === 'patchcore'
              ? '開始建立 Memory Bank'
              : '開始本機訓練'}
          </StudioButton>
          {supervisedTraining && (
            <StudioButton
              className="secondary full"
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
      {showArtifact && (
        <CollapsibleSection title="訓練產物">
          <label htmlFor="training-artifact">
            選擇產物
            <Choice
              id="training-artifact"
              label="訓練產物"
              value={artifact?.id || ''}
              disabled={locked}
              onChange={selectArtifact}
              options={[
                { value: '', label: '尚無可用訓練產物' },
                ...artifacts.map((a) => ({
                  value: a.id,
                  label: `${a.id.slice(0, 8)} · ${a.status === 'ready' ? '已完成' : '無效'} · ${new Date(a.created * 1000).toLocaleString()}`,
                })),
              ]}
            />
          </label>
          {artifact ? (
            <>
              {artifact.reason && <p className="notice">{artifact.reason}</p>}
              {recipeIssue && <output className="notice">{recipeIssue}</output>}
              <details>
                <summary>驗證指標與產物資訊</summary>
                <p className="muted">
                  <Database size={14} /> {artifact.id}
                </p>
                {artifact.recipe && (
                  <p className="muted">
                    輸入 {artifact.recipe.training?.size} px · ROI{' '}
                    {JSON.stringify(artifact.recipe.roi)}
                  </p>
                )}
                <pre className="metadata-json">
                  {JSON.stringify(artifact.metadata, null, 2)}
                </pre>
              </details>
              {Array.isArray(artifact.metadata.class_names) && (
                <p className="muted">
                  模型類別：
                  {artifact.metadata.class_names.map(String).join('、')}
                </p>
              )}
            </>
          ) : (
            <p className="muted">尚無產物，請先完成訓練。</p>
          )}
        </CollapsibleSection>
      )}
      {selectedKind === 'validation' && (
        <CollapsibleSection ref={calibrationSection} title="品質規則與校準">
          <div className="toolbar">
            <StudioButton
              className="primary"
              disabled={locked}
              onClick={props.onCalibrationUpload}
            >
              <Upload size={16} /> 上傳校準圖片
            </StudioButton>
            <StudioButton
              className="secondary"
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
          <StudioButton
            className="secondary full"
            disabled={!previewImages.length}
            onClick={props.onPreviewOpen}
          >
            {project.method === 'patchcore'
              ? '檢視圖片與調整門檻'
              : '檢視校準圖片'}
          </StudioButton>
          {project.method !== 'patchcore' && (
            <>
              <label className="operation-checkbox">
                <input
                  type="checkbox"
                  checked={decisionEnabled}
                  disabled={locked}
                  onChange={(e) => setDecisionEnabled(e.target.checked)}
                />
                啟用 OK／NG 品質判定
              </label>
              <label>
                最低信心
                <input
                  type="number"
                  min="0"
                  max="1"
                  step="0.01"
                  value={confidence}
                  disabled={locked}
                  onChange={(e) => setConfidence(Number(e.target.value))}
                />
              </label>
              {project.method === 'classifier' ? (
                <label>
                  合格類別（逗號分隔）
                  <input
                    value={normalClasses}
                    disabled={locked}
                    onChange={(e) => setNormalClasses(e.target.value)}
                  />
                </label>
              ) : (
                <>
                  <label>
                    保留物件類別（留空保留全部）
                    <input
                      value={classNames}
                      disabled={locked}
                      onChange={(e) => setClassNames(e.target.value)}
                    />
                  </label>
                  <label>
                    預期物件數量
                    <input
                      type="number"
                      min="-1"
                      max="10000"
                      value={expectedCount}
                      disabled={locked}
                      onChange={(e) => setExpectedCount(Number(e.target.value))}
                    />
                    <small>
                      -1：出現任一保留物件即 NG；0 以上：總數相同才 OK。
                    </small>
                  </label>
                </>
              )}
              {noQuality && (
                <p className="notice">
                  僅保存辨識版本，Inference 會顯示 UNSCORED，不進行品質判定。
                </p>
              )}
            </>
          )}
          <StudioButton
            className="secondary full"
            disabled={locked || !artifact || artifact.status !== 'ready'}
            onClick={() => void action(runCalibration)}
          >
            <Play size={16} />
            執行校準集
          </StudioButton>
          {report && (
            <div className="calibration-readout">
              <p>
                已完成 {report.results.length} 張校準檢測。
                {project.method === 'patchcore'
                  ? '請確認分數、熱圖及判定後保存規則。'
                  : '請確認辨識結果與品質判定後保存規則。'}
              </p>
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
              {report.metrics && (
                <details>
                  <summary>完整驗證指標</summary>
                  <pre className="metadata-json">
                    {JSON.stringify(report.metrics, null, 2)}
                  </pre>
                </details>
              )}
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
                      {(r.image_score ?? r.max_score)?.toFixed(4)} ·{' '}
                      {decisionLabel(r.decision)}
                    </span>
                  </button>
                ))}
              </div>
            </div>
          )}
          <StudioButton
            className="primary full"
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
                setNotice('校準與品質規則已保存，可建立檢測版本。');
              })
            }
          >
            <Save size={16} />
            保存校準與品質規則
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
          <label>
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
          <p className="muted">保存後固定模型、ROI、前處理與判定規則。</p>
          {artifact?.imported && !calibrated && (
            <p className="muted">
              外部模型需先執行校準集並保存規則，才可發布版本。
            </p>
          )}
          <StudioButton
            className="primary full"
            disabled={locked || !canPublish || !versionName.trim()}
            onClick={() => void action(publishVersion)}
          >
            <Save size={16} />
            保存檢測版本
          </StudioButton>
          <StudioButton
            className="secondary full"
            disabled={locked}
            onClick={props.onInference}
          >
            切換至 Inference 檢測
          </StudioButton>
        </CollapsibleSection>
      )}
    </section>
  );
}
