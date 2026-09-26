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
  id: string;
  message: string;
  questions: NonNullable<AgentPlan['questions']>;
  plan: AgentPlan | null;
  application_plan?: AgentApplicationPlan | null;
  custom_node_request?: string | null;
  provider: AgentProvider;
  model: string;
};
