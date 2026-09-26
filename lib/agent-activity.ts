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

const requestLabels: Record<Exclude<AgentPhase, null>, [string, string]> = {
  loading_config: ['讀取 Agent 設定', '確認服務與模型設定。'],
  preparing_context: ['準備專案脈絡', '保存目前設定，準備這次對話的專案資料。'],
  requesting: [
    '分析需求與規劃回覆',
    '正在等候 Agent 回覆。模型工作的進度另列於下方。',
  ],
  applying_plan: ['套用流程建議', '正在建立或更新專案流程。'],
  saving_application: ['保存應用版本', '正在驗證並保存已確認的應用流程。'],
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
  if (phase) {
    const [label, detail] = requestLabels[phase];
    return { scope: 'Agent', phase, label, detail, tone: 'working' };
  }
  if (error)
    return {
      scope: 'Agent',
      phase: 'error',
      label: '本次操作未完成',
      detail: error,
      tone: 'error',
    };
  if (!configured)
    return {
      scope: 'Agent',
      phase: 'unavailable',
      label: '服務尚未就緒',
      detail: '可先依專案引導準備資料；Agent 需要可用的服務設定。',
      tone: 'warning',
    };
  if (completed)
    return {
      scope: 'Agent',
      phase: 'completed',
      label: completed,
      detail: '可繼續對話或依引導進行下一步。',
      tone: 'success',
    };
  if (awaitingInput)
    return {
      scope: 'Agent',
      phase: 'awaiting_input',
      label: '等待你補充需求',
      detail: '請回覆對話中的問題，再繼續規劃。',
      tone: 'idle',
    };
  if (hasPlan)
    return {
      scope: 'Agent',
      phase: 'awaiting_review',
      label: '建議已備妥，等待確認',
      detail: '確認建議內容後，可套用流程或保存應用。',
      tone: 'idle',
    };
  return {
    scope: 'Agent',
    phase: 'ready',
    label: '等待下一步需求',
    detail: '可描述需求，或針對目前執行結果提問。',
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
      detail: '已送出取消要求，等待工作安全停止。',
      tone: 'working',
    };
  if (job.status === 'queued')
    return {
      scope: '模型工作',
      phase: 'queued',
      label: `${kind}工作排隊中`,
      detail: '工作已提交，等待開始執行。',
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
      detail: detail || '等待下一筆實際進度回報。',
      tone: 'working',
    };
  if (job.status === 'completed') {
    const failedImages =
      job.results?.filter((result) => result.error).length ?? 0;
    return {
      scope: '模型工作',
      phase: 'completed',
      label: `${kind}已完成`,
      detail: failedImages
        ? `${failedImages} 張圖片處理失敗，請查看工作結果。`
        : '可查看結果，再進行下一步。',
      tone: failedImages ? 'warning' : 'success',
    };
  }
  if (job.status === 'cancelled')
    return {
      scope: '模型工作',
      phase: 'cancelled',
      label: `${kind}已取消`,
      detail: '請查看工作紀錄，確認後可重新開始。',
      tone: 'warning',
    };
  return {
    scope: '模型工作',
    phase: job.status,
    label: `${kind}未完成`,
    detail: job.error || '請查看工作紀錄中的原因。',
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
    (session.status === 'stopping'
      ? '已送出停止要求，等待目前工作結束。'
      : Number.isFinite(session.processed_frames) &&
          session.processed_frames > 0
        ? `最新回報：已處理 ${session.processed_frames} 張影格。`
        : ['stopped', 'completed', 'failed'].includes(session.status)
          ? '尚未產生已完成的影格。'
          : '等待第一張已完成的影格結果。');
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
