'use client';

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useRef,
  useState,
  type Dispatch,
  type SetStateAction,
  type ReactNode,
} from 'react';
import { useAgentTasks } from '@/hooks/use-agent-tasks';
import { api, type Method, type Project } from '@/lib/inspection';
import type { AgentPhase } from '@/lib/agent-activity';
import type {
  AgentChatReply,
  AgentConfig,
  AgentPlan,
  AgentApplicationPlan,
  ApplicationDraft,
  AgentViewContext,
  ResultSource,
  AgentActionProposal,
  AgentDiagnostic,
  ResultContext,
  ResultExplanation,
  AgentCapabilities,
} from '@/lib/agent';

type Attachment = { id: string; file: File; url: string };
export type Pending = 'load' | 'generate' | 'apply' | null;
export type Target = 'new' | 'current';
export type ChatMessage = {
  id: string;
  role: 'user' | 'assistant';
  text: string;
  attachments?: { name: string; url: string }[];
  hasPlan?: boolean;
  planId?: string;
  applicationPlanId?: string;
  questions?: AgentChatReply['questions'];
  context?: AgentViewContext;
  proposal?: AgentActionProposal;
  diagnostics?: AgentDiagnostic[];
  result?: ResultContext;
  explanation?: ResultExplanation;
  capabilities?: AgentCapabilities;
};
const ProjectScope = createContext('none');
// A project created by applying a plan continues the conversation it came from:
// new scope -> scope whose state it starts from (copy on first write).
const ScopeOrigins = createContext<{ current: Record<string, string> }>({
  current: {},
});
function useScopedState<T>(initial: T): [T, Dispatch<SetStateAction<T>>] {
  const key = useContext(ProjectScope);
  const origins = useContext(ScopeOrigins);
  const [seed] = useState(initial);
  const [states, setStates] = useState<Record<string, T>>({});
  const read = useCallback(
    (current: Record<string, T>) => {
      if (Object.hasOwn(current, key)) return current[key];
      const origin = origins.current[key];
      return origin !== undefined && Object.hasOwn(current, origin)
        ? current[origin]
        : seed;
    },
    [key, origins, seed],
  );
  const value = read(states);
  const setValue: Dispatch<SetStateAction<T>> = useCallback(
    (next) => {
      setStates((current) => {
        const previous = read(current);
        return {
          ...current,
          [key]:
            typeof next === 'function'
              ? (next as (value: T) => T)(previous)
              : next,
        };
      });
    },
    [key, read],
  );
  return [value, setValue];
}
function errorMessage(reason: unknown) {
  return reason instanceof Error ? reason.message : '操作失敗，請重試';
}
type ProviderProps = {
  children: ReactNode;
  project: Project | null;
  disabled: boolean;
  applicationDraft?: ApplicationDraft | null;
  viewContext: AgentViewContext;
  /** Calls adopt(projectId) before switching to a project created by the plan. */
  onApply: (
    plan: AgentPlan,
    target: Target,
    name: string,
    adopt: (projectId: string) => void,
  ) => Promise<void>;
  onApplyApplication: (plan: AgentApplicationPlan) => Promise<void>;
};
function useController({
  project,
  disabled,
  applicationDraft,
  viewContext,
  onApply,
  onApplyApplication,
}: ProviderProps) {
  const tasks = useAgentTasks(project?.id ?? null);
  const scope = useContext(ProjectScope);
  const origins = useContext(ScopeOrigins);
  const [config, setConfig] = useState<AgentConfig | null>(null);
  const [loadingConfig, setLoadingConfig] = useState(true);
  const [configError, setConfigError] = useState('');
  const [prompt, setPrompt] = useScopedState('');
  const [method, setMethod] = useScopedState<Method | 'auto'>('auto');
  const [attachments, setAttachments] = useScopedState<Attachment[]>([]);
  const attachmentUrls = useRef(new Set<string>());
  const [plan, setPlan] = useScopedState<AgentPlan | null>(null);
  const [applicationPlan, setApplicationPlan] =
    useScopedState<AgentApplicationPlan | null>(null);
  const [applicationPreviewOpen, setApplicationPreviewOpen] =
    useScopedState(false);
  const [replaceApplication, setReplaceApplication] = useScopedState(false);
  const conversationProject = useRef(project?.id ?? null);
  const activeRequest = useRef<AbortController | null>(null);
  const [previewOpen, setPreviewOpen] = useScopedState(false);
  const [optionsOpen, setOptionsOpen] = useScopedState(false);
  const [answers, setAnswers] = useScopedState<Record<string, string>>({});
  const [turn, setTurn] = useScopedState<AgentChatReply | null>(null);
  const [messages, setMessages] = useScopedState<ChatMessage[]>([]);
  const [target, setTarget] = useScopedState<Target>('new');
  const [name, setName] = useScopedState('');
  const [error, setError] = useScopedState('');
  const [applyError, setApplyError] = useScopedState('');
  const [applied, setApplied] = useScopedState('');
  const [pending, setPending] = useScopedState<Pending>(null);
  const [generationPhase, setGenerationPhase] =
    useScopedState<AgentPhase>('preparing_context');
  const [applyPhase, setApplyPhase] =
    useScopedState<AgentPhase>('applying_plan');
  const pendingRef = useRef(false);
  const operationEpoch = useRef(0);
  const busy = pending !== null;
  const actualTarget = target === 'current' && project ? 'current' : 'new';
  const configured = !!config?.configured;
  const hasAnswers = Object.values(answers).some((answer) => answer.trim());
  const planStale = !!plan && hasAnswers;
  const contextMatches = true;
  const requestPhase = loadingConfig
    ? 'loading_config'
    : !contextMatches
      ? null
      : pending === 'generate'
        ? generationPhase
        : pending === 'apply'
          ? applyPhase
          : null;
  useEffect(() => {
    conversationProject.current = project?.id ?? null;
    return () => {
      activeRequest.current?.abort();
      activeRequest.current = null;
      pendingRef.current = false;
      operationEpoch.current += 1;
      setPending(null);
    };
    // Setters are scoped to the project whose request is being cancelled.
  }, [project?.id, setPending]);
  useEffect(() => {
    const controller = new AbortController();
    pendingRef.current = true;
    void api<AgentConfig>('/agent/config', 'GET', undefined, controller.signal)
      .then((next) => {
        if (controller.signal.aborted) return;
        setConfig(next);
      })
      .catch((reason: unknown) => {
        if (!controller.signal.aborted) {
          setConfigError(errorMessage(reason));
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          pendingRef.current = false;
          setLoadingConfig(false);
        }
      });
    return () => controller.abort();
  }, []);

  useEffect(() => {
    const urls = attachmentUrls.current;
    return () => {
      for (const url of urls) URL.revokeObjectURL(url);
      urls.clear();
    };
  }, []);

  function lock(next: Exclude<Pending, null>) {
    if (pendingRef.current) return false;
    pendingRef.current = true;
    operationEpoch.current += 1;
    setPending(next);
    return true;
  }
  function unlock(epoch = operationEpoch.current) {
    if (operationEpoch.current !== epoch) return;
    pendingRef.current = false;
    setPending(null);
  }
  function uploadReferences(files: FileList | null) {
    if (!files || busy) return;
    const incoming = Array.from(files);
    const next = [...attachments];
    const problems: string[] = [];
    for (const file of incoming) {
      if (!['image/png', 'image/jpeg', 'image/webp'].includes(file.type)) {
        problems.push(`${file.name}：請使用 PNG、JPG 或 WebP`);
        continue;
      }
      if (file.size > 8 * 1024 * 1024) {
        problems.push(`${file.name}：圖片不得超過 8 MB`);
        continue;
      }
      if (next.length >= 4) {
        problems.push('最多可加入 4 張參考圖片');
        break;
      }
      const url = URL.createObjectURL(file);
      attachmentUrls.current.add(url);
      next.push({ id: crypto.randomUUID(), file, url });
    }
    setAttachments(next);
    setError(problems.join('；'));
  }
  function removeReference(id: string) {
    const image = attachments.find((item) => item.id === id);
    if (image) {
      URL.revokeObjectURL(image.url);
      attachmentUrls.current.delete(image.url);
    }
    setAttachments(attachments.filter((item) => item.id !== id));
  }
  async function generate(
    event?: React.SyntheticEvent<HTMLFormElement>,
    message = prompt,
    resultSource?: ResultSource,
  ) {
    event?.preventDefault();
    if (
      (!message.trim() && !attachments.length && !hasAnswers) ||
      !configured ||
      !lock('generate')
    )
      return;
    setError('');
    setApplyError('');
    setApplied('');
    const answerText = (turn?.questions ?? [])
      .filter((question) => answers[question.id]?.trim())
      .map((question) => `${question.question}\n${answers[question.id].trim()}`)
      .join('\n\n');
    const sentText =
      [message.trim(), answerText].filter(Boolean).join('\n\n') ||
      '請參考這些圖片。';
    const sentId = crypto.randomUUID();
    // Move the submitted snapshot into the conversation before awaiting the API.
    // Keep its files and answers available until the request succeeds or fails.
    setMessages((current) => [
      ...current,
      {
        id: sentId,
        role: 'user',
        text: sentText,
        context: { ...viewContext },
        attachments: attachments.map((item) => ({
          name: item.file.name,
          url: item.url,
        })),
      },
    ]);
    setPrompt('');
    setAttachments([]);
    setAnswers({});
    const controller = new AbortController();
    activeRequest.current = controller;
    setGenerationPhase('preparing_context');
    try {
      if (controller.signal.aborted) return;
      setGenerationPhase('requesting');
      const body = new FormData();
      body.append('prompt', message.trim());
      body.append('method', method);
      // The page the user is looking at, so usage questions get page-specific steps.
      body.append('ui_page', viewContext.page);
      if (viewContext.flow_editor)
        body.append('ui_flow_editor', viewContext.flow_editor);
      if (project) body.append('view_context', JSON.stringify(viewContext));
      if (resultSource)
        body.append('result_source', JSON.stringify(resultSource));
      if (project) {
        body.append('project_id', project.id);
        if (applicationDraft?.project_id === project.id)
          body.append(
            'application_context',
            JSON.stringify({
              name: applicationDraft.name,
              nodes: applicationDraft.nodes.map(({ id, position, data }) => ({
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
              edges: applicationDraft.edges.map(({ id, source, target }) => ({
                id,
                source,
                target,
              })),
            }),
          );
      }
      body.append('expected_provider', 'gemini');
      if (config) body.append('expected_model', config.model);
      if (turn) body.append('previous_turn_id', turn.id);
      body.append(
        'answers',
        JSON.stringify(
          Object.entries(answers)
            .filter(([, answer]) => answer.trim())
            .map(([question_id, answer]) => ({
              question_id,
              answer: answer.trim(),
            })),
        ),
      );
      for (const item of attachments)
        body.append('files', item.file, item.file.name);
      const next = await api<AgentChatReply>(
        '/agent/chat',
        'POST',
        body,
        controller.signal,
      );
      if (
        controller.signal.aborted ||
        conversationProject.current !== (project?.id ?? null)
      )
        return;

      setTurn(next);
      if (next.capabilities) tasks.setCapabilities(next.capabilities);
      setMessages((current) => [
        ...current,
        {
          id: next.id,
          role: 'assistant',
          text: next.message,
          hasPlan: !!next.plan,
          planId: next.plan?.id,
          applicationPlanId: next.application_plan?.id,
          questions: next.questions,
          proposal: next.action_proposal ?? undefined,
          diagnostics: next.diagnostics,
          result: next.result_context ?? undefined,
          explanation: next.result_explanation ?? undefined,
          capabilities: next.capabilities,
        },
      ]);
      if (next.questions.length) {
        setPlan(null);
        setApplicationPlan(null);
        setPreviewOpen(false);
        setApplicationPreviewOpen(false);
      } else if (next.custom_node_request) {
        setPlan(null);
        setApplicationPlan(null);
        setPreviewOpen(false);
        setApplicationPreviewOpen(false);
      } else if (next.plan) {
        setPlan(next.plan);
        setName(next.plan.project_name);
      }
      if (!next.questions.length && next.application_plan) {
        setApplicationPlan(next.application_plan);
        setReplaceApplication(false);
      }
    } catch (reason) {
      if (
        controller.signal.aborted ||
        conversationProject.current !== (project?.id ?? null)
      )
        return;
      setMessages((current) => current.filter((item) => item.id !== sentId));
      setPrompt(message);
      setAttachments(attachments);
      setAnswers(answers);
      setError(errorMessage(reason));
    } finally {
      if (activeRequest.current === controller) {
        activeRequest.current = null;
        unlock();
      }
    }
  }
  // Stopping keeps the sent message and records that no reply was produced.
  function stop() {
    const controller = activeRequest.current;
    if (!controller || pending !== 'generate') return;
    controller.abort();
    activeRequest.current = null;
    unlock();
    setMessages((current) => [
      ...current,
      { id: crypto.randomUUID(), role: 'assistant', text: '已停止這次回覆。' },
    ]);
  }
  function reset() {
    if (busy) return;
    setPlan(null);
    setApplicationPlan(null);
    setApplicationPreviewOpen(false);
    setReplaceApplication(false);

    setPreviewOpen(false);
    setOptionsOpen(false);
    setAnswers({});
    setTurn(null);
    setMessages([]);
    setPrompt('');
    setMethod('auto');
    setName('');
    setTarget('new');
    setError('');
    setApplyError('');
    setApplied('');
    setApplyPhase('applying_plan');
    for (const url of [
      ...attachments.map((item) => item.url),
      ...messages.flatMap((item) =>
        (item.attachments ?? []).map((image) => image.url),
      ),
    ]) {
      URL.revokeObjectURL(url);
      attachmentUrls.current.delete(url);
    }
    setAttachments([]);
  }
  async function apply() {
    if (
      !plan ||
      planStale ||
      (actualTarget === 'current' && (disabled || !project)) ||
      (actualTarget === 'new' && !name.trim()) ||
      !lock('apply')
    )
      return;
    setApplyError('');
    setApplied('');
    setApplyPhase('applying_plan');
    const epoch = operationEpoch.current;
    try {
      await onApply(plan, actualTarget, name.trim(), (projectId) => {
        if (projectId !== scope) origins.current[projectId] = scope;
      });
      setApplied('流程已套用');
      setPreviewOpen(false);
    } catch (reason) {
      setApplyError(errorMessage(reason));
    } finally {
      unlock(epoch);
    }
  }
  async function applyApplication(confirmed = false) {
    if (
      !applicationPlan ||
      disabled ||
      hasAnswers ||
      busy ||
      applicationPlan.project_id !== project?.id
    )
      return;
    if (
      !applicationPlan.ready &&
      applicationDraft?.nodes.length &&
      !confirmed
    ) {
      setReplaceApplication(true);
      return;
    }
    if (!lock('apply')) return;
    setApplyError('');
    setApplied('');
    setApplyPhase(
      applicationPlan.ready ? 'saving_application' : 'applying_plan',
    );
    const epoch = operationEpoch.current;
    try {
      await onApplyApplication(applicationPlan);
      setApplied(applicationPlan.ready ? '應用版本已保存' : '應用草稿已載入');
      setApplicationPreviewOpen(false);
      setReplaceApplication(false);
    } catch (reason) {
      setApplyError(errorMessage(reason));
    } finally {
      unlock(epoch);
    }
  }

  return {
    tasks,
    config,
    setConfig,
    loadingConfig,
    setLoadingConfig,
    prompt,
    setPrompt,
    method,
    setMethod,
    attachments,
    setAttachments,
    plan,
    setPlan,
    applicationPlan,
    setApplicationPlan,
    applicationPreviewOpen,
    setApplicationPreviewOpen,
    replaceApplication,
    setReplaceApplication,
    previewOpen,
    setPreviewOpen,
    optionsOpen,
    setOptionsOpen,
    answers,
    setAnswers,
    turn,
    setTurn,
    messages,
    setMessages,
    target,
    setTarget,
    name,
    setName,
    error: error || configError,
    setError,
    applyError,
    setApplyError,
    applied,
    setApplied,
    pending,
    setPending,
    generationPhase,
    setGenerationPhase,
    applyPhase,
    setApplyPhase,
    busy,
    actualTarget,
    configured,
    hasAnswers,
    planStale,
    contextMatches,
    requestPhase,
    uploadReferences,
    removeReference,
    generate,
    stop,
    reset,
    apply,
    applyApplication,
    viewContext,
  };
}
const ConversationContext = createContext<ReturnType<
  typeof useController
> | null>(null);
function ConversationController(props: ProviderProps) {
  const controller = useController(props);
  return (
    <ConversationContext.Provider value={controller}>
      {props.children}
    </ConversationContext.Provider>
  );
}
export function AgentConversationProvider(props: ProviderProps) {
  const origins = useRef<Record<string, string>>({});
  return (
    <ScopeOrigins.Provider value={origins}>
      <ProjectScope.Provider value={props.project?.id ?? 'none'}>
        <ConversationController {...props} />
      </ProjectScope.Provider>
    </ScopeOrigins.Provider>
  );
}
export function useAgentConversation() {
  const value = useContext(ConversationContext);
  if (!value) throw new Error('Agent conversation requires its root provider.');
  return value;
}
