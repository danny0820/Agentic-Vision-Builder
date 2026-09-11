'use client';
/* eslint-disable next/no-img-element -- Calibration previews are local generated inspection images. */
import { useEffect, useRef, useState } from 'react';
import { Play, Upload, Save, CheckCircle2, Database } from 'lucide-react';
import { Choice } from '@/components/inspection-controls';
import StudioButton from '@/components/studio-button';
import CollapsibleSection from '@/components/collapsible-section';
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
} from '@/lib/inspection';

type Props = {
  project: Project;
  artifacts: TrainingArtifact[];
  job: Job | null;
  disabled: boolean;
  hasDrafts: boolean;
  prepare: () => Promise<Project>;
  onConfig: (config: TrainingConfig) => void;
  onProject: (project: Project) => void;
  onJob: (job: Job) => void;
  onRefresh: () => Promise<void>;
  onData: () => void;
  onInference: () => void;
  onBusyChange: (busy: boolean) => void;
};

export default function TrainingPanel(props: Props) {
  const { project, artifacts, job } = props;
  const config = { ...defaultTraining, ...project.training };
  const persisted =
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
  const initialRules = persisted?.rules;
  const [selectedArtifact, setSelectedArtifact] = useState(
    persisted?.artifact_id || '',
  );
  const artifact = selectedArtifact
    ? artifacts.find((a) => a.id === selectedArtifact)
    : artifacts.find((a) => a.status === 'ready');
  const [busy, setBusy] = useState(false);
  const actionLock = useRef(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [threshold, setThreshold] = useState(
    initialRules?.threshold ?? project.threshold,
  );
  const [pixelThreshold, setPixelThreshold] = useState(
    initialRules?.pixel_threshold ??
      project.pixel_threshold ??
      project.threshold,
  );
  const [minArea, setMinArea] = useState(
    initialRules?.min_area ?? project.min_area,
  );
  const [normalClasses, setNormalClasses] = useState(
    (initialRules?.normal_classes || ['OK', 'normal']).join(', '),
  );
  const [classNames, setClassNames] = useState(
    (initialRules?.class_names || []).join(', '),
  );
  const [confidence, setConfidence] = useState(
    initialRules?.confidence ?? 0.25,
  );
  const [expectedCount, setExpectedCount] = useState(
    initialRules?.expected_count ?? -1,
  );
  const [decisionEnabled, setDecisionEnabled] = useState(
    initialRules?.decision_enabled ?? true,
  );
  const [versionName, setVersionName] = useState('');
  const [calibrationJobId, setCalibrationJobId] = useState(
    persisted?.job_id || '',
  );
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
  const activeCalibration =
    job?.id === calibrationJobId
      ? job
      : project.jobs.find((j) => j.id === calibrationJobId) || null;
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
  const sample =
    (report?.results || activeCalibration?.results || []).find(
      (r) => r.image_id === selectedImage,
    ) || (report?.results || activeCalibration?.results || [])[0];
  const counts = ['train', 'validation', 'calibration', 'test'].map(
    (split) => ({
      split,
      count: project.images.filter((i) => i.annotation.split === split).length,
    }),
  );

  async function action(fn: () => Promise<void>) {
    if (actionLock.current || props.disabled) return;
    actionLock.current = true;
    setBusy(true);
    props.onBusyChange(true);
    setError('');
    setNotice('');
    try {
      await fn();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
      actionLock.current = false;
      props.onBusyChange(false);
    }
  }
  const completedCalibration = activeCalibration?.status === 'completed';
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
          if (!controller.signal.aborted) setError(String(e));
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

  return (
    <section className="training-panel" aria-label="訓練、校準與版本發布">
      <div className="lifecycle-steps" aria-label="版本建立階段">
        <span className="current">1 訓練</span>
        <span className={artifact ? 'current' : ''}>2 校準</span>
        <span className={canPublish ? 'current' : ''}>3 保存版本</span>
      </div>
      {error && (
        <p role="alert" className="notice error">
          {error}
        </p>
      )}
      {notice && <output className="notice">{notice}</output>}
      <CollapsibleSection title="訓練資料與設定">
        <div className="dataset-counts">
          {counts.map(({ split, count }) => (
            <span key={split}>
              <strong>{count}</strong>
              {
                {
                  train: '訓練',
                  validation: '驗證',
                  calibration: '校準',
                  test: '測試',
                }[split]
              }
              張
            </span>
          ))}
        </div>
        <p className="muted">
          {project.method === 'patchcore'
            ? '僅使用 train 中已審核 OK 的圖片建庫。WideResNet50-2 權重保持凍結。'
            : project.method === 'classifier'
              ? '訓練與驗證圖片需有整圖分類標籤；使用 validation 選擇最佳 checkpoint。'
              : '訓練與驗證圖片需完成物件框審核；無物件圖片也要確認。'}
          相同零件／群組不可跨資料切分。
        </p>
        <StudioButton
          className="secondary full"
          disabled={locked}
          onClick={props.onData}
        >
          管理資料與標註
        </StudioButton>
        {props.hasDrafts && (
          <p className="notice">尚有未保存的標註，請先儲存再訓練。</p>
        )}
        <label>
          本機初始權重路徑
          <input
            value={config.model_path}
            disabled={locked}
            onChange={(e) => update('model_path', e.target.value)}
            placeholder="留空使用本機已設定的模型"
          />
        </label>
        <div className="training-fields">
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
          {project.method === 'patchcore' ? (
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
          ) : (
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
        </div>
        <StudioButton
          className="primary full"
          disabled={locked || props.hasDrafts}
          busy={busy}
          onClick={() =>
            void action(async () => {
              const saved = await props.prepare();
              const next = await api<Job>(
                `/projects/${saved.id}/train`,
                'POST',
                { method: saved.method, config },
              );
              props.onJob(next);
              setNotice('訓練工作已建立，可在工作進度查看目前階段。');
            })
          }
        >
          <Play size={16} />
          {project.method === 'patchcore'
            ? '開始建立 Memory Bank'
            : '開始本機訓練'}
        </StudioButton>
        {project.method !== 'patchcore' && (
          <StudioButton
            className="secondary full"
            disabled={locked || !config.model_path.trim() || props.hasDrafts}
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
      <CollapsibleSection title="訓練產物與驗證">
        <label htmlFor="training-artifact">
          選擇產物
          <Choice
            id="training-artifact"
            label="訓練產物"
            value={artifact?.id || ''}
            disabled={locked}
            onChange={(value) => {
              setSelectedArtifact(value);
              setCalibrationJobId('');
              setReport(null);
            }}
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
            <p className="muted">
              <Database size={14} /> 產物 {artifact.id}
              {artifact.reason && ` · ${artifact.reason}`}
            </p>
            <details>
              <summary>驗證指標與產物資訊</summary>
              <pre className="metadata-json">
                {JSON.stringify(artifact.metadata, null, 2)}
              </pre>
            </details>
            {Array.isArray(artifact.metadata.class_names) && (
              <p className="muted">
                模型類別：{artifact.metadata.class_names.map(String).join('、')}
              </p>
            )}
          </>
        ) : (
          <p className="muted">
            先完成訓練，或匯入同方法的本機模型。失敗或取消的工作不會產生可用版本。
          </p>
        )}
      </CollapsibleSection>
      <CollapsibleSection title="品質規則與校準">
        <p className="muted">
          使用獨立 calibration
          圖片確認品質規則；調整規則只重算結果，不重跑模型。
        </p>
        {project.method === 'patchcore' ? (
          <div className="training-fields">
            <label>
              整圖異常門檻
              <input
                type="number"
                min="0"
                step="any"
                value={threshold}
                disabled={locked}
                onChange={(e) => setThreshold(Number(e.target.value))}
              />
            </label>
            <label>
              區域異常門檻
              <input
                type="number"
                min="0"
                step="any"
                value={pixelThreshold}
                disabled={locked}
                onChange={(e) => setPixelThreshold(Number(e.target.value))}
              />
            </label>
            <label>
              顯示最小面積（px）
              <input
                type="number"
                min="1"
                step="1"
                value={minArea}
                disabled={locked}
                onChange={(e) => setMinArea(Number(e.target.value))}
              />
            </label>
            <p className="muted">
              平方 L2 分數可超過 1。整圖門檻決定
              OK／NG，區域門檻與面積僅控制定位顯示。
            </p>
          </div>
        ) : (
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
          disabled={
            locked ||
            !artifact ||
            artifact.status !== 'ready' ||
            props.hasDrafts
          }
          onClick={() =>
            void action(async () => {
              await props.prepare();
              const next = await api<Job>(
                `/projects/${project.id}/calibration-runs`,
                'POST',
                { artifact_id: artifact!.id },
              );
              setCalibrationJobId(next.id);
              setReport(null);
              props.onJob(next);
            })
          }
        >
          <Play size={16} />
          執行校準集
        </StudioButton>
        {report && (
          <div className="calibration-readout">
            <p>
              正常品誤報 {report.counts.false_positive} / {report.counts.normal}{' '}
              · 瑕疵漏檢 {report.counts.missed} / {report.counts.defect} ·
              無法判定 {report.counts.unknown}
            </p>
            {project.method === 'patchcore' &&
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
                  onClick={() => setSelectedImage(r.image_id)}
                  aria-pressed={sample?.image_id === r.image_id}
                >
                  <span>{r.name}</span>
                  <span>
                    {(r.image_score ?? r.max_score)?.toFixed(4)} ·{' '}
                    {decisionLabel(r.decision)}
                  </span>
                </button>
              ))}
            </div>
            {sample && (
              <>
                <p>
                  {sample.name} · 品質答案 {sample.actual}
                  {sample.error && ` · ${sample.error}`}
                </p>
                {sample.heat && (
                  <img
                    className="calibration-preview"
                    src={sample.heat}
                    alt={`${sample.name} 固定色階異常熱圖`}
                  />
                )}
                {(sample.overlay || project.method === 'patchcore') && (
                  <img
                    className="calibration-preview"
                    src={
                      project.method === 'patchcore'
                        ? `/api/jobs/${calibrationJobId}/preview/${sample.image_id}?threshold=${threshold}&pixel_threshold=${pixelThreshold}&min_area=${minArea}`
                        : sample.overlay
                    }
                    alt={`${sample.name} 校準判定疊圖`}
                  />
                )}
              </>
            )}
          </div>
        )}
        <StudioButton
          className="primary full"
          disabled={locked || !completedCalibration || !artifact}
          onClick={() =>
            void action(async () => {
              const updated = await api<Project>(
                `/jobs/${calibrationJobId}/calibrate`,
                'POST',
                rules,
              );
              props.onProject(updated);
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
      <CollapsibleSection title="保存檢測版本">
        <label>
          版本名稱
          <input
            value={versionName}
            disabled={locked}
            maxLength={100}
            placeholder="例如：工件 A v1"
            onChange={(e) => setVersionName(e.target.value)}
          />
        </label>
        <p className="muted">
          版本固定模型、ROI、前處理與判定規則。之後修改 Train
          草稿不影響已發布版本。
        </p>
        {artifact?.imported && !calibrated && (
          <p className="muted">
            外部模型需先執行校準集並保存規則，才可發布版本。
          </p>
        )}
        <StudioButton
          className="primary full"
          disabled={locked || !canPublish || !versionName.trim()}
          onClick={() =>
            void action(async () => {
              const version = await api<InspectionVersion>(
                `/projects/${project.id}/versions`,
                'POST',
                {
                  artifact_id: artifact!.id,
                  name: versionName.trim(),
                  ...(calibrated
                    ? { calibration_job_id: calibrationJobId }
                    : {}),
                  recognition_only: noQuality,
                  rules,
                },
              );
              await props.onRefresh();
              setNotice(
                `版本「${version.name}」已保存。切換 Inference 選用此版本。`,
              );
            })
          }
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
    </section>
  );
}
