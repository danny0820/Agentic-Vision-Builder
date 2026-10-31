// Contract for multi-step Agent runs (backend/agent_runs.py). Keep in sync.

export type RunStatus =
  | 'running'
  | 'awaiting_client'
  | 'awaiting_user'
  | 'waiting_job'
  | 'paused'
  | 'completed'
  | 'failed'
  | 'cancelled'
  | 'interrupted';

export const ACTIVE_RUN_STATUSES: readonly RunStatus[] = [
  'running',
  'awaiting_client',
  'awaiting_user',
  'waiting_job',
  'paused',
];

export function isRunActive(status: RunStatus | undefined | null) {
  return !!status && ACTIVE_RUN_STATUSES.includes(status);
}

export type StepStatus =
  | 'running'
  | 'awaiting_client'
  | 'awaiting_user'
  | 'waiting'
  | 'done'
  | 'failed'
  | 'skipped';

export type ToolRisk = 'R0' | 'R1' | 'R2';
export type ToolExecutor = 'server' | 'client' | 'pause';
export type ToolDomain =
  | 'meta'
  | 'context'
  | 'results'
  | 'compute'
  | 'ui'
  | 'flow'
  | 'training'
  | 'pipeline'
  | 'label'
  | 'realtime';

// Where a client command must run. 'any' commands work on every page.
export type AgentPage =
  | 'any'
  | 'agent'
  | 'flow.models'
  | 'flow.application'
  | 'label'
  | 'realtime';

export type RunTodo = { text: string; status: 'pending' | 'active' | 'done' };

export type RunStep = {
  id: string;
  // Index of the model call (thought) whose decision produced this step.
  call?: number;
  call_id: string | null;
  tool: string;
  title: string;
  domain: string;
  risk: ToolRisk;
  executor: ToolExecutor;
  describe: string;
  reason: string;
  todo: number | null;
  status: StepStatus;
  summary: string;
  error: string | null;
  // True when this step succeeded right after a failed step (self-correction).
  recovery: boolean;
  started_at: number;
  ended_at: number | null;
  anchor: string | null;
  // UI-only facts, never sent to the model: client commands return them under
  // `_`-prefixed data keys, server tools as ToolResult.ui. Values may nest
  // (e.g. `follow`: work the page should show); the timeline shows scalars.
  ui: Record<string, unknown> | null;
};

export type RunUsage = {
  calls: number;
  prompt: number;
  cached: number;
  output: number;
  thoughts: number;
  // prompt - cached + output + thoughts
  effective: number;
  last_cached: number;
  budget: number;
};

export type RunInsight = {
  observations: string[];
  inference: string;
  decision: string;
};

export type RunFinal = {
  message: string;
  suggestions: string[];
  insight: RunInsight | null;
};

export type RunThought = { call: number; text: string };

// Traditional Chinese judgement written by the model in plan.set.
export type RunAnalysis = { observations: string[]; decision: string };

export type HandoffTarget =
  | 'project.save'
  | 'project.create'
  | 'flow.mode_train'
  | 'flow.mode_inference'
  | 'training.start'
  | 'calibration.run'
  | 'calibration.save'
  | 'calibration.adjust'
  | 'version.publish'
  | 'version.activate'
  | 'images.upload'
  | 'flow.region'
  | 'pipeline.configure'
  | 'pipeline.save'
  | 'realtime.start'
  | 'label.save'
  | 'label.upload'
  | 'label.create_dataset'
  | 'custom_node.test'
  | 'custom_node.save';

export type ClientPending = {
  kind: 'client';
  step_id: string;
  name: string;
  args: Record<string, unknown>;
  page: AgentPage;
  anchor: string | null;
  describe: string;
  // The run's project when the command was issued (missing on older runs).
  project_id?: string | null;
  // Seconds the server waits for the result before pausing the run.
  timeout?: number;
};

export type QuestionPending = {
  kind: 'question';
  step_id: string;
  question: string;
  options: string[];
};

export type HandoffPending = {
  kind: 'handoff';
  step_id: string;
  target: HandoffTarget;
  message: string;
  prefill: Record<string, string>;
  page: AgentPage;
  anchor: string;
  // The run's project when the handoff was issued (missing on older runs).
  project_id?: string | null;
};

export type JobPending = {
  kind: 'job';
  step_id: string;
  work_kind: 'job' | 'session';
  // Short ref for the model (j7, s2); show `name` instead.
  ref: string;
  label: string;
  // Readable name, e.g. 「圖片檢測 14:05」 (missing on older runs).
  name?: string;
};

export type RunPending =
  | ClientPending
  | QuestionPending
  | HandoffPending
  | JobPending;

export type RunPause = {
  reason: 'user' | 'client_timeout';
  resume_status: RunStatus;
  at: number;
};

export type RunProgress = {
  step_id: string;
  status: string | null;
  progress: number | null;
  total: number | null;
  stage: string | null;
};

export type RunSnapshot = {
  id: string;
  project_id: string | null;
  conversation_id: string;
  status: RunStatus;
  goal: string;
  created_at: number;
  updated_at: number;
  todos: RunTodo[];
  steps: RunStep[];
  thoughts: RunThought[];
  analysis?: RunAnalysis | null;
  usage: RunUsage;
  pending: RunPending | null;
  final: RunFinal | null;
  error: string | null;
  pause: RunPause | null;
  seq: number;
  model: string | null;
  attachments: number;
  allow_images: boolean;
  model_calls: number;
  // 停止／暫停 accepted but waiting for the current Gemini call or tool.
  control_pending?: 'cancel' | 'pause' | null;
  // Client-side only: latest progress per waiting step and the live phase.
  progress?: Record<string, RunProgress>;
  thinking?: { call: number; phase: 'planning' | 'deciding' | 'summarizing' };
};

type EventBase = { seq: number; at: number };
export type RunEvent = EventBase &
  (
    | {
        type: 'status';
        data: {
          status: RunStatus;
          pause: RunPause | null;
          error: string | null;
        };
      }
    | {
        type: 'thinking';
        data: { call: number; phase: 'planning' | 'deciding' | 'summarizing' };
      }
    | { type: 'thought'; data: RunThought }
    | { type: 'analysis'; data: RunAnalysis }
    | { type: 'todos'; data: { todos: RunTodo[] } }
    | { type: 'step'; data: RunStep }
    | { type: 'client_command'; data: ClientPending }
    | { type: 'handoff'; data: HandoffPending }
    | { type: 'question'; data: QuestionPending }
    | { type: 'job'; data: JobPending }
    | { type: 'progress'; data: RunProgress }
    | { type: 'usage'; data: RunUsage }
    | { type: 'final'; data: RunFinal }
    | { type: 'error'; data: { message: string } }
  );

export type RunEventsResponse = {
  events: RunEvent[];
  status: RunStatus;
  seq: number;
};

// Sent once when a run starts (backend RunView). Facts only.
export type RunView = {
  page: 'agent' | 'label' | 'flow' | 'realtime';
  flow_editor: 'models' | 'application' | null;
  method: string | null;
  mode: 'train' | 'inference' | null;
  dirty: boolean;
  selected_node: string | null;
  flow_chain: string[];
  pipeline: Record<string, unknown> | null;
  label: Record<string, unknown> | null;
  realtime: Record<string, unknown> | null;
  results_open: boolean;
};

export const EMPTY_RUN_VIEW: RunView = {
  page: 'agent',
  flow_editor: null,
  method: null,
  mode: null,
  dirty: false,
  selected_node: null,
  flow_chain: [],
  pipeline: null,
  label: null,
  realtime: null,
  results_open: false,
};

export type ToolInfo = {
  name: string;
  title: string;
  domain: string;
  risk: ToolRisk;
  executor: ToolExecutor;
  page: AgentPage;
};

// Pure reducer: applies one streamed event to a run snapshot.
export function reduceRun(run: RunSnapshot, event: RunEvent): RunSnapshot {
  if (event.seq <= run.seq) return run;
  // Every event carries its time, so a finished run keeps its real duration.
  const next: RunSnapshot = {
    ...run,
    seq: event.seq,
    updated_at: Math.max(run.updated_at, event.at),
  };
  switch (event.type) {
    case 'status':
      next.status = event.data.status;
      next.pause = event.data.pause;
      next.error = event.data.error;
      if (!isRunActive(event.data.status)) {
        next.pending = null;
        next.thinking = undefined;
        next.control_pending = null;
      } else if (
        event.data.status === 'paused' &&
        next.control_pending === 'pause'
      )
        next.control_pending = null;
      if (
        event.data.status === 'running' &&
        next.pending &&
        next.pending.kind !== 'client'
      )
        next.pending = null;
      return next;
    case 'thinking':
      next.thinking = event.data;
      return next;
    case 'thought':
      next.thoughts = [
        ...run.thoughts.filter((item) => item.call !== event.data.call),
        event.data,
      ];
      return next;
    case 'todos':
      next.todos = event.data.todos;
      return next;
    case 'analysis':
      next.analysis = event.data;
      return next;
    case 'step': {
      const index = run.steps.findIndex((item) => item.id === event.data.id);
      next.steps =
        index === -1
          ? [...run.steps, event.data]
          : run.steps.map((item, i) => (i === index ? event.data : item));
      next.thinking = undefined;
      if (
        next.pending?.step_id === event.data.id &&
        ['done', 'failed', 'skipped'].includes(event.data.status)
      )
        next.pending = null;
      return next;
    }
    case 'client_command':
    case 'handoff':
    case 'question':
    case 'job':
      next.pending = event.data;
      next.thinking = undefined;
      return next;
    case 'progress':
      next.progress = { ...run.progress, [event.data.step_id]: event.data };
      return next;
    case 'usage':
      next.usage = event.data;
      return next;
    case 'final':
      next.final = event.data;
      next.thinking = undefined;
      return next;
    case 'error':
      next.error = event.data.message;
      return next;
    default:
      return next;
  }
}
