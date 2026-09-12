import type { Flow, Method } from '@/lib/inspection';

export type AgentProvider = 'openai' | 'gemini';
export type AgentConfig = {
  provider: AgentProvider;
  model: string;
  has_api_key: boolean;
  configured: boolean;
  key_storage: 'windows' | 'session' | 'environment' | 'none';
};
export type AgentPlan = {
  id: string;
  method: Exclude<Method, 'pixel_compare'>;
  project_name: string;
  summary: string;
  observations: string[];
  warnings: string[];
  todos: string[];
  train_workflow: Flow;
  inference_workflow: Flow;
  provider: AgentProvider;
  model: string;
  image_count: number;
};
