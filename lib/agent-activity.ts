import type { Job, Method } from './inspection';
import type { RealtimeSession } from './custom-flow';

export type Activity = {
  scope: 'Agent' | '專案操作' | '模型工作' | '影片／即時檢測';
  phase: string;
  label: string;
  detail?: string;
  tone: 'idle' | 'working' | 'success' | 'warning' | 'error';
};

export type AgentPhase =
  | 'loading_config'
  | 'preparing_context'
  | 'requesting'
  | 'applying_plan'
  | 'saving_application'
  | null;

// Status labels stay short; details are reserved for real data such as errors.
const requestLabels: Record<Exclude<AgentPhase, null>, string> = {
  loading_config: '連線中',
  preparing_context: '整理專案資料',
  requesting: '思考中',
  applying_plan: '套用流程中',
  saving_application: '保存應用中',
};

export function agentActivity({
  phase,
  configured,
  error,
  awaitingInput,
  hasPlan,
  completed,
}: {
  phase: AgentPhase;
  configured: boolean;
  error?: string;
  awaitingInput?: boolean;
  hasPlan?: boolean;
  completed?: string;
}): Activity {
  if (phase)
    return {
      scope: 'Agent',
      phase,
      label: requestLabels[phase],
      tone: 'working',
    };
  if (error)
    return {
      scope: 'Agent',
      phase: 'error',
      label: '操作未完成',
      detail: error,
      tone: 'error',
    };
  if (!configured)
    return {
      scope: 'Agent',
      phase: 'unavailable',
      label: '未連線',
      tone: 'warning',
    };
  if (completed)
    return {
      scope: 'Agent',
      phase: 'completed',
      label: completed,
      tone: 'success',
    };
  if (awaitingInput)
    return {
      scope: 'Agent',
      phase: 'awaiting_input',
      label: '等你回答',
      tone: 'idle',
    };
  if (hasPlan)
    return {
      scope: 'Agent',
      phase: 'awaiting_review',
      label: '建議待確認',
      tone: 'idle',
    };
  return {
    scope: 'Agent',
    phase: 'ready',
    label: '就緒',
    tone: 'idle',
  };
}

const trainingStages: Record<string, string> = {
  prepare: '準備訓練資料',
  load_model: '載入特徵模型',
  loading_model: '載入訓練模型',
  features: '擷取正常特徵',
  projection: '投影正常特徵',
  coreset_init: '初始化抽樣距離',
  coreset: '選取代表性特徵',
  save_bank: '保存記憶庫',
  save_model: '保存模型',
  training: '訓練模型',
  train: '訓練模型',
  validation: '驗證模型',
  cleanup_required: '等待訓練程序回收',
};

export function jobActivity(job: Job): Activity {
  const kind =
    job.kind === 'training'
      ? '訓練'
      : job.kind === 'calibration'
        ? '校準'
        : '圖片檢測';
  const active = ['queued', 'running'].includes(job.status);
  const detail = [
    Number.isFinite(job.epoch) && (job.epoch ?? 0) > 0
      ? `第 ${job.epoch} 回合`
      : '',
    job.total > 0 && Number.isFinite(job.progress)
      ? `目前階段 ${job.progress} / ${job.total}`
      : '',
    job.current_image_name,
  ]
    .filter(Boolean)
    .join(' · ');
  if (active && job.cancel_requested)
    return {
      scope: '模型工作',
      phase: 'cancelling',
      label: `正在取消${kind}`,
      tone: 'working',
    };
  if (job.status === 'queued')
    return {
      scope: '模型工作',
      phase: 'queued',
      label: `${kind}排隊中`,
      tone: 'working',
    };
  if (active)
    return {
      scope: '模型工作',
      phase: job.stage || 'running',
      label:
        job.kind === 'training'
          ? trainingStages[job.stage || ''] || '模型訓練執行中'
          : `${kind}執行中`,
      detail: detail || undefined,
      tone: 'working',
    };
  if (job.status === 'completed') {
    const failedImages =
      job.results?.filter((result) => result.error).length ?? 0;
    return {
      scope: '模型工作',
      phase: 'completed',
      label: `${kind}已完成`,
      detail: failedImages ? `${failedImages} 張圖片處理失敗` : undefined,
      tone: failedImages ? 'warning' : 'success',
    };
  }
  if (job.status === 'cancelled')
    return {
      scope: '模型工作',
      phase: 'cancelled',
      label: `${kind}已取消`,
      tone: 'warning',
    };
  return {
    scope: '模型工作',
    phase: job.status,
    label: `${kind}未完成`,
    detail: job.error || undefined,
    tone: 'error',
  };
}

export function realtimeActivity(session: RealtimeSession): Activity {
  const phases: Record<string, [string, Activity['tone']]> = {
    queued: ['等待影片／即時檢測啟動', 'working'],
    starting: ['啟動檢測流程', 'working'],
    warming: ['準備檢測模型', 'working'],
    running: ['逐幀執行檢測', 'working'],
    stopping: ['正在停止檢測', 'working'],
    stopped: ['檢測已停止', 'warning'],
    completed: ['影片檢測已完成', 'success'],
    failed: ['檢測執行失敗', 'error'],
  };
  const [label, tone] = phases[session.status] ?? ['等待檢測狀態', 'idle'];
  const detail =
    session.error ||
    (Number.isFinite(session.processed_frames) && session.processed_frames > 0
      ? `已處理 ${session.processed_frames} 幀`
      : undefined);
  return {
    scope: '影片／即時檢測',
    phase: session.status,
    label,
    tone,
    detail,
  };
}

export function projectActivities({
  projectId,
  method,
  job,
  session,
}: {
  projectId?: string;
  method?: Method;
  job?: Job | null;
  session?: RealtimeSession | null;
}): Activity[] {
  const result: Activity[] = [];
  if (!projectId) return result;
  if (job?.project_id === projectId && job.method === method)
    result.push(jobActivity(job));
  if (session?.project_id === projectId) result.push(realtimeActivity(session));
  return result;
}
