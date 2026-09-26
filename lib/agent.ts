import type { Flow, Method } from '@/lib/inspection';
import type { Pipeline } from '@/lib/custom-flow';

export type ApplicationDraft = Pick<
  Pipeline,
  'project_id' | 'name' | 'nodes' | 'edges'
>;
export type AgentApplicationPlan = ApplicationDraft & {
  id: string;
  summary: string;
  warnings: string[];
  todos: string[];
  ready: boolean;
};

export type AgentProvider = 'openai' | 'gemini';
export type AgentConfig = {
  provider: 'gemini';
  model: string;
  has_api_key: boolean;
  configured: boolean;
  key_storage: 'windows' | 'session' | 'environment' | 'none';
};
export type AgentStepExplanation = {
  node_id: string;
  kind: Flow['nodes'][number]['data']['kind'];
  label: string;
  description: string;
};
export type AgentPlan = {
  id: string;
  method: Exclude<Method, 'pixel_compare'>;
  project_name: string;
  summary: string;
  flow_explanation?: string;
  augmentation_assessment?: {
    status: 'unsuitable' | 'uncertain' | 'suitable';
    reason: string;
    orientation_invariant: boolean;
    color_invariant: boolean;
    mixing_safe: boolean;
    fine_detail_sensitive: boolean;
  };
  explanations?: {
    train: AgentStepExplanation[];
    inference: AgentStepExplanation[];
  };
  questions?: { id: string; question: string; options: string[] }[];
  observations: string[];
  warnings: string[];
  todos: string[];
  train_workflow: Flow;
  inference_workflow: Flow;
  provider: AgentProvider;
  model: string;
  image_count: number;
};

export type AgentChatReply = {
  action_proposal?: AgentActionProposal | null;
  project_context?: ProjectContext | null;
  diagnostics?: AgentDiagnostic[];
  result_context?: ResultContext | null;
  result_explanation?: ResultExplanation | null;
  capabilities?: AgentCapabilities;
  id: string;
  message: string;
  questions: NonNullable<AgentPlan['questions']>;
  plan: AgentPlan | null;
  application_plan?: AgentApplicationPlan | null;
  custom_node_request?: string | null;
  provider: AgentProvider;
  model: string;
};

export type AgentViewContext = {
  project_id: string | null;
  page: 'agent' | 'label' | 'flow' | 'realtime';
  flow_editor: 'models' | 'application' | null;
  selected_node_id: string | null;
  version_id: string | null;
  pipeline_id: string | null;
  video_id: string | null;
  job_id: string | null;
  session_id?: string | null;
  has_unsaved_changes: boolean;
};
export type EvidenceRef = {
  id: string;
  kind: 'project' | 'dataset' | 'version' | 'job' | 'session' | 'evaluation';
  resource_id: string;
  field: string;
  value: unknown;
};
export type AgentDiagnostic = {
  code: string;
  severity: string;
  message: string;
  evidence_ids: string[];
  destination: 'label' | 'flow' | 'realtime' | 'results' | null;
};
export type ProjectContext = {
  project_id: string;
  project_revision: string | number;
  captured_at: number;
  method: string;
  mode: string;
  view_context: AgentViewContext | null;
  dataset_summary: Record<string, unknown>;
  valid_versions: Record<string, unknown>[];
  invalid_versions: Record<string, unknown>[];
  jobs_summary: Record<string, unknown>;
  sessions_summary: Record<string, unknown>;
  global_busy: Record<string, unknown>;
  pipelines: Record<string, unknown>[];
  videos: Record<string, unknown>[];
  evidence: EvidenceRef[];
};
export type ResultSource = {
  project_id: string;
  kind: 'job' | 'session';
  resource_id: string;
};
export type ResultContext = {
  source: ResultSource;
  status: string;
  processed: number;
  failed: number | null;
  label_coverage: Record<string, unknown>;
  metrics: Record<string, unknown>;
  counts: Record<string, unknown>;
  summary: string;
  example_result_ids: string[];
  evidence: EvidenceRef[];
  limitations: string[];
};
export type ResultExplanation = {
  explanation: { text: string; evidence_ids: string[] }[];
  hypotheses: { text: string; evidence_ids: string[] }[];
  next_steps: { text: string; evidence_ids: string[] }[];
};
export type AgentCapabilities = {
  execution_enabled: boolean;
  reason?: string;
  provider?: string;
  model?: string;
  prompt_revision?: string;
};
export type AgentActionProposal = {
  proposal_id: string;
  project_id: string;
  context_revision: string | number;
  operation: 'run_images' | 'run_video';
  args: {
    version_id?: string;
    image_ids?: string[];
    pipeline_id?: string;
    video_id?: string;
  };
  resource_fingerprints: Record<string, unknown>;
  summary: string;
  expires_at: string | number;
  execution_enabled?: boolean;
  disabled_reason?: string;
};
export type AgentTask = {
  id: string;
  project_id: string;
  proposal_id: string;
  idempotency_key: string;
  status:
    | 'pending'
    | 'running'
    | 'completed'
    | 'failed'
    | 'cancelled'
    | 'interrupted';
  operation: 'run_images' | 'run_video';
  args: AgentActionProposal['args'];
  summary?: string;
  job_id?: string | null;
  session_id?: string | null;
  error?: string | null;
  progress?: Record<string, unknown> | number;
  total?: number;
  stage?: string;
  result_source?: ResultSource | null;
  result_context?: ResultContext | null;
  created_at: number;
  updated_at: number;
  cancel_requested: boolean;
  events: Record<string, unknown>[];
};
