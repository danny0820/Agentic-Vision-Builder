'use client';

import { useState, type ReactNode } from 'react';
import { ArrowRight, Check, FolderUp, Sparkles } from 'lucide-react';
import TrainingPanel, {
  type TrainingPanelProps,
} from '@/components/training-panel';
import StudioButton from '@/components/studio-button';
import JobActivity from '@/components/job-activity';
import FlowImagePicker from '@/components/flow-image-picker';
import { Choice } from '@/components/inspection-controls';
import { nodeImages } from '@/lib/node-images';
import type { InspectionVersion, Kind, Method } from '@/lib/inspection';
import './guided-project.css';

type Stage = 'data' | 'train' | 'validate' | 'publish' | 'test';
const stages: { id: Stage; title: string }[] = [
  { id: 'data', title: '準備資料' },
  { id: 'train', title: '訓練模型' },
  { id: 'validate', title: '確認結果' },
  { id: 'publish', title: '保存版本' },
  { id: 'test', title: '測試與應用' },
];
const names: Record<Method, string> = {
  patchcore: '找出外觀缺陷',
  classifier: '辨識圖片類別',
  detector: '找出並計算物件',
};

export default function GuidedProject({
  training,
  versions,
  onMethod,
  onMode,
  onFolder,
  onAsk,
  onRealtime,
  onAdvanced,
  onResults,
  onCancel,
  testPanel,
}: {
  training: Omit<TrainingPanelProps, 'selectedKind'>;
  versions: InspectionVersion[];
  onMethod: (method: Method) => void;
  onMode: (mode: 'train' | 'inference') => Promise<void>;
  onFolder: () => void;
  onAsk: (prompt: string) => void;
  onRealtime: () => void;
  onAdvanced: () => void;
  onResults: () => void;
  onCancel: () => void;
  testPanel: ReactNode;
}) {
  const { project, artifacts, job, disabled } = training;
  const ready = artifacts.filter((item) => item.status === 'ready');
  const saved = versions.filter((item) => item.valid);
  const hasData =
    project.method === 'patchcore'
      ? project.image_sets.train.length > 0
      : Boolean(project.training.dataset_id || project.training.dataset_path);
  const [stage, setStage] = useState<Stage>(
    project.mode === 'inference'
      ? 'test'
      : ready.length
        ? 'publish'
        : hasData
          ? 'train'
          : 'data',
  );
  const [preview, setPreview] = useState(false);
  const activeJob = job && ['queued', 'running'].includes(job.status);
  const kind: Kind =
    stage === 'data'
      ? 'train_input'
      : stage === 'train'
        ? project.method === 'patchcore'
          ? 'train_patchcore'
          : project.method === 'classifier'
            ? 'train_classifier'
            : 'train_detector'
        : stage === 'validate'
          ? 'validation'
          : 'publish';
  const current = stages.findIndex((item) => item.id === stage);
  async function select(next: Stage) {
    setPreview(false);
    await onMode(next === 'test' ? 'inference' : 'train');
    setStage(next);
  }
  const ask =
    project.method === 'patchcore'
      ? '請根據目前專案的訓練、校準與檢測版本，協助我確認缺陷檢測的下一步，以及如何驗證新圖片。'
      : project.method === 'classifier'
        ? '請使用目前專案已保存的分類檢測版本建立整張圖片分類應用，讓我上傳短影片測試。不要加入物件裁切，請沿用版本前處理。'
        : '請使用目前專案已保存的偵測版本建立影片物件跨線計數應用。請先確認計數線與方向，沿用版本前處理，並協助避免重複計數。';
  return (
    <aside className="guided-project panel" aria-label="專案引導">
      <header className="guided-heading">
        <div>
          <small>目前專案</small>
          <h2>{project.name}</h2>
        </div>
        <span className="guided-count">{saved.length} 個可用版本</span>
      </header>
      <label htmlFor="guided-method">
        檢測目標
        <Choice
          id="guided-method"
          label="檢測目標"
          value={project.method}
          disabled={disabled}
          onChange={(value) => {
            setStage('data');
            onMethod(value as Method);
          }}
          options={Object.entries(names).map(([value, label]) => ({
            value,
            label,
          }))}
        />
      </label>
      <nav className="guided-steps" aria-label="完成專案的步驟">
        {stages.map((item, index) => (
          <button
            type="button"
            key={item.id}
            aria-current={stage === item.id ? 'step' : undefined}
            disabled={disabled}
            onClick={() => void select(item.id)}
          >
            <span>
              {(item.id === 'data' && hasData) ||
              (item.id === 'train' && ready.length > 0) ||
              (item.id === 'publish' && saved.length > 0) ? (
                <Check size={13} />
              ) : (
                index + 1
              )}
            </span>
            {item.title}
          </button>
        ))}
      </nav>
      {job && (
        <div className="guided-job" aria-live="polite">
          <JobActivity job={job} />
          {job.error && (
            <p className="notice error" role="alert">
              {job.error}
            </p>
          )}
          <div className="toolbar">
            <StudioButton className="secondary" onClick={onResults}>
              工作與結果
            </StudioButton>
            {activeJob && (
              <StudioButton
                className="danger-quiet"
                disabled={job.cancel_requested}
                onClick={onCancel}
              >
                取消工作
              </StudioButton>
            )}
          </div>
        </div>
      )}
      <div className="guided-task" aria-label={stages[current].title}>
        <h3>{stages[current].title}</h3>
        {stage === 'data' && (
          <p className="muted">
            {project.method === 'patchcore'
              ? '先上傳正常外觀圖片。不同光線與角度能幫助模型認識正常變化。校準與測試請另外準備圖片。'
              : project.method === 'classifier'
                ? '每個類別放在自己的資料夾。也支援已分成 train、val、test 的資料集；test 保留供最後測試。'
                : '上傳已標註物件框的圖片與標註檔。還沒有標註時，可到「資料標註」圈出物件。'}
          </p>
        )}
        {stage === 'data' &&
          project.method === 'patchcore' &&
          project.mode === 'train' && (
            <>
              <StudioButton
                className="primary full"
                disabled={disabled}
                onClick={onFolder}
              >
                <FolderUp size={16} />
                上傳正常圖片資料夾
              </StudioButton>
              <StudioButton
                className="secondary full"
                disabled={disabled}
                onClick={training.onUpload}
              >
                選擇正常圖片
              </StudioButton>
              <FlowImagePicker
                label="正常訓練圖片"
                images={nodeImages(project, 'train')}
                selected={project.image_sets.train}
                disabled={disabled}
                onChange={(train) =>
                  training.onImages({ ...project.image_sets, train })
                }
              />
            </>
          )}
        {stage === 'validate' && (
          <p className="muted">
            {project.method === 'patchcore'
              ? '使用獨立的正常與缺陷圖片執行校準，檢視結果並保存判定門檻。'
              : '訓練已使用驗證集選擇模型。可再上傳獨立圖片檢查信心與結果，或先保存辨識版本；最後仍應使用未參與訓練的資料測試。'}
          </p>
        )}
        {stage !== 'test' && project.mode === 'train' && (
          <TrainingPanel
            {...training}
            guided
            selectedKind={kind}
            previewOpen={preview}
            onPreviewOpen={() => setPreview(true)}
            onPreviewClose={() => setPreview(false)}
            onInference={() => void select('test')}
          />
        )}
        {stage !== 'test' && project.mode !== 'train' && (
          <StudioButton
            className="primary"
            disabled={disabled}
            onClick={() => void select(stage)}
          >
            開啟訓練草稿
          </StudioButton>
        )}
        {stage === 'test' && (
          <>
            {testPanel}
            <StudioButton
              className="primary full"
              disabled={disabled}
              onClick={() => onAsk(ask)}
            >
              <Sparkles size={16} />請 Agent 協助下一步
            </StudioButton>
            <StudioButton
              className="secondary full"
              disabled={disabled}
              onClick={onRealtime}
            >
              測試影片與執行應用
              <ArrowRight size={15} />
            </StudioButton>
          </>
        )}
        {current < stages.length - 1 && (
          <StudioButton
            className="secondary full guided-next"
            disabled={disabled}
            onClick={() => void select(stages[current + 1].id)}
          >
            下一步：{stages[current + 1].title}
            <ArrowRight size={15} />
          </StudioButton>
        )}
      </div>
      <footer className="guided-footer">
        <p>用對話描述需求，Agent 會協助規劃。資料與模型設定沿用同一份專案。</p>
        <StudioButton
          className="secondary"
          disabled={disabled}
          onClick={onAdvanced}
        >
          進階：編輯節點畫布
        </StudioButton>
      </footer>
    </aside>
  );
}
