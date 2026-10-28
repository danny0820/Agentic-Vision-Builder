import type { Job, Method } from './inspection';
import type { RealtimeSession } from './custom-flow';
// Type-only: scripts/verify_agent_activity.mjs runs this file directly in Node.
import type { RunSnapshot, RunStep, RunStatus } from './agent-run';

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

// ---------------------------------------------------------------------------
// Multi-step Agent runs. Every label is derived from real run state; nothing
// here advances on a timer.

// 'attention' marks states where Gemini waits for you (an answer or a
// handoff), so they never look like the Agent is still working.
export type RunTone = Activity['tone'] | 'attention';

export type RunActivity = {
  phase: string;
  label: string;
  detail?: string;
  tone: RunTone;
};

const activeRunStatuses: readonly RunStatus[] = [
  'running',
  'awaiting_client',
  'awaiting_user',
  'waiting_job',
  'paused',
];
const finishedSteps: readonly RunStep['status'][] = [
  'done',
  'failed',
  'skipped',
];

// Bookkeeping calls that the checklist and the final reply already show.
export function isTimelineStep(step: RunStep) {
  return (
    step.status === 'failed' ||
    (step.tool !== 'plan.set' && step.tool !== 'respond')
  );
}

export const thinkingLabels: Record<
  NonNullable<RunSnapshot['thinking']>['phase'],
  string
> = {
  planning: '規劃中',
  deciding: '思考下一步',
  summarizing: '整理回覆',
};

// The step Gemini is busy with: the pending one first, then the newest step
// that has not finished.
export function runCurrentStep(run: RunSnapshot): RunStep | null {
  const pending = run.pending?.step_id;
  if (pending) {
    const step = run.steps.find((item) => item.id === pending);
    if (step) return step;
  }
  for (let index = run.steps.length - 1; index >= 0; index -= 1) {
    const step = run.steps[index];
    if (isTimelineStep(step) && !finishedSteps.includes(step.status))
      return step;
  }
  return null;
}

export function runTodoProgress(run: RunSnapshot) {
  return {
    done: run.todos.filter((item) => item.status === 'done').length,
    total: run.todos.length,
  };
}

// One short sentence about what Gemini is doing right now.
export function runFocusText(run: RunSnapshot) {
  const pending = run.pending;
  if (run.status === 'paused')
    return run.pause?.reason === 'client_timeout'
      ? '畫面連線中斷，按「繼續」重新執行此步'
      : '已暫停，按「繼續」接著執行';
  if (pending?.kind === 'question') return `等你回答：${pending.question}`;
  if (pending?.kind === 'handoff') return `等你操作：${pending.message}`;
  if (pending?.kind === 'job') return `等待${pending.label}完成`;
  if (pending?.kind === 'client') return pending.describe;
  if (run.thinking)
    return {
      planning: '正在理解你的需求並規劃步驟',
      deciding: '正在根據結果決定下一步',
      summarizing: '正在整理回覆',
    }[run.thinking.phase];
  return runCurrentStep(run)?.describe ?? '';
}

export function isRunLive(run: RunSnapshot | null | undefined) {
  return !!run && activeRunStatuses.includes(run.status);
}

// Shown while a stop or pause you asked for waits for Gemini's current call.
export const STOPPING_TEXT = '正在停止…（等 J.A.R.V.I.S. 這一步回來）';
export const PAUSING_TEXT = '正在暫停…（等 J.A.R.V.I.S. 這一步回來）';
// Gemini has no server-side credential, so nothing can be sent.
export const MISSING_KEY_TEXT =
  '尚未設定 Gemini API 金鑰：請在 .env 設定 GEMINI_API_KEY，重新啟動服務後再開啟這個頁面（說明見 README「環境設定」）。';

// The stop or pause that is waiting for Gemini's current call to return:
// your own click in this tab, or a control the server reports as queued.
export function runControl(
  run: RunSnapshot | null | undefined,
  local: { stopping?: boolean; pausing?: boolean } = {},
): 'cancel' | 'pause' | null {
  if (!run || !isRunLive(run)) return null;
  if (local.stopping || run.control_pending === 'cancel') return 'cancel';
  if (
    (local.pausing || run.control_pending === 'pause') &&
    run.status !== 'paused'
  )
    return 'pause';
  return null;
}

// Header status for the Agent conversation, derived from the latest run.
export function runActivity({
  run,
  starting = false,
  configured,
  loadingConfig = false,
  error = '',
  control = null,
  missingKey = false,
}: {
  run: RunSnapshot | null;
  starting?: boolean;
  configured: boolean;
  loadingConfig?: boolean;
  error?: string;
  control?: 'cancel' | 'pause' | null;
  missingKey?: boolean;
}): RunActivity {
  if (starting) return { phase: 'starting', label: '啟動中', tone: 'working' };
  if (run && isRunLive(run) && control)
    return control === 'cancel'
      ? {
          phase: 'stopping',
          label: '停止中',
          detail: STOPPING_TEXT,
          tone: 'working',
        }
      : {
          phase: 'pausing',
          label: '正在暫停',
          detail: PAUSING_TEXT,
          tone: 'working',
        };
  if (run && isRunLive(run)) {
    const detail = runFocusText(run) || undefined;
    const pending = run.pending;
    switch (run.status) {
      case 'paused':
        return {
          phase: 'paused',
          label:
            run.pause?.reason === 'client_timeout' ? '畫面連線中斷' : '已暫停',
          detail,
          tone: 'warning',
        };
      case 'awaiting_user':
        return {
          phase: pending?.kind === 'handoff' ? 'handoff' : 'question',
          label: pending?.kind === 'handoff' ? '等你操作' : '等你回答',
          detail,
          tone: 'attention',
        };
      case 'waiting_job':
        return {
          phase: 'waiting_job',
          label:
            pending?.kind === 'job' ? `等待${pending.label}` : '等待工作完成',
          detail,
          tone: 'working',
        };
      case 'awaiting_client':
        return {
          phase: 'awaiting_client',
          label: '操作畫面中',
          detail,
          tone: 'working',
        };
      default:
        return {
          phase: run.thinking?.phase ?? 'running',
          label: run.thinking ? thinkingLabels[run.thinking.phase] : '執行中',
          detail,
          tone: 'working',
        };
    }
  }
  if (loadingConfig)
    return { phase: 'loading_config', label: '連線中', tone: 'working' };
  if (error)
    return {
      phase: 'error',
      label: '操作未完成',
      detail: error,
      tone: 'error',
    };
  if (!configured)
    return missingKey
      ? {
          phase: 'missing_key',
          label: '未設定金鑰',
          detail: MISSING_KEY_TEXT,
          tone: 'warning',
        }
      : {
          phase: 'unavailable',
          label: '未連線',
          detail: 'J.A.R.V.I.S. 服務暫時無法連線',
          tone: 'warning',
        };
  if (run?.status === 'completed')
    return { phase: 'completed', label: '已完成', tone: 'success' };
  if (run?.status === 'failed')
    return {
      phase: 'failed',
      label: '任務失敗',
      detail: run.error ?? undefined,
      tone: 'error',
    };
  if (run?.status === 'interrupted')
    return {
      phase: 'interrupted',
      label: '任務中斷',
      detail: run.error ?? undefined,
      tone: 'warning',
    };
  // A stopped run leaves the assistant ready for the next request.
  return { phase: 'ready', label: '就緒', tone: 'idle' };
}

// Timeline chip text for one step; questions and handoffs name who acts.
export function stepStatusLabel(step: RunStep) {
  switch (step.status) {
    case 'running':
    case 'awaiting_client':
      return '執行中';
    case 'awaiting_user':
      return step.tool === 'ask_user' ? '等你回答' : '等你操作';
    case 'waiting':
      return '等待工作';
    case 'done':
      return '完成';
    case 'failed':
      return '失敗';
    case 'skipped':
      return '略過';
  }
}

export function stepTone(step: RunStep): RunTone {
  switch (step.status) {
    case 'done':
      return 'success';
    case 'failed':
      return 'error';
    case 'skipped':
      return 'idle';
    case 'awaiting_user':
      return 'attention';
    default:
      return 'working';
  }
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

// Readable stage names for job progress reported to Agent runs.
export function jobStageLabel(stage: string | null | undefined) {
  if (!stage) return '';
  return trainingStages[stage] ?? stage;
}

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
