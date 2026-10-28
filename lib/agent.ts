import type { Pipeline } from '@/lib/custom-flow';

export type ApplicationDraft = Pick<
  Pipeline,
  'project_id' | 'name' | 'nodes' | 'edges'
>;

// Canonical JSON of what an application draft contains, so two drafts can be
// compared cheaply (the pipeline canvas uses it for the Agent's one-click undo).
export function applicationContext(draft: ApplicationDraft) {
  return JSON.stringify({
    name: draft.name,
    nodes: draft.nodes.map(({ id, position, data }) => ({
      id,
      position,
      data: {
        kind: data.kind,
        label: data.label,
        artifact_id: data.artifact_id,
        version_id: data.version_id,
        definition_id: data.definition_id,
        definition_version: data.definition_version,
        params: data.params,
      },
    })),
    edges: draft.edges.map(({ id, source, target }) => ({
      id,
      source,
      target,
    })),
  });
}

export type AgentConfig = {
  provider: 'gemini';
  model: string;
  has_api_key: boolean;
  configured: boolean;
  key_storage: 'windows' | 'session' | 'environment' | 'none';
};
