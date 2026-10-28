'use client';

import { useEffect, useId, useRef, type ReactNode } from 'react';
import {
  AlertCircle,
  ArrowDown,
  ArrowRight,
  Bot,
  Check,
  ChevronDown,
  ImagePlus,
  ListChecks,
  LoaderCircle,
  Plus,
  SlidersHorizontal,
  Send,
  Sparkles,
  Square,
  Workflow,
  X,
} from 'lucide-react';
import {
  labels,
  methods,
  type Flow,
  type Method,
  type Project,
  type Job,
} from '@/lib/inspection';
import type { RealtimeSession } from '@/lib/custom-flow';
import {
  agentActivity,
  projectActivities,
  type Activity,
} from '@/lib/agent-activity';
import AgentActivity from '@/components/agent-activity';
import { pipelineLabels } from '@/lib/custom-flow';
import { Choice } from '@/components/inspection-controls';
import NodeIcon from '@/components/node-icon';
import LensEmblem from '@/components/lens-emblem';
import AgentQuestions from '@/components/agent-questions';
import AgentRichText from '@/components/agent-rich-text';
import StudioButton from '@/components/studio-button';
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog';
import './agent-workbench.css';
import './agent-fullscreen.css';

import {
  useAgentConversation,
  type Pending,
  type Target,
} from '@/components/agent-conversation-provider';
import AgentTaskCard, { AgentResultFacts } from '@/components/agent-task-card';
import type { AgentTask } from '@/lib/agent';

const examples: {
  label: string;
  title: string;
  prompt: string;
}[] = [
  {
    label: '查',
    title: '檢查目前專案',
    prompt:
      '請根據目前專案已保存的資料、版本與工作狀態，說明是否能開始測試，以及還缺少哪些條件。',
  },
  {
    label: '讀',
    title: '解讀最近結果',
    prompt:
      '請解讀目前專案最近完成的檢測結果，說明實際處理數、失敗數、可用指標與限制；若有多個可能的結果，請先確認。',
  },
  {
    label: '增',
    title: '偵測物件並計算通過數量',
    prompt:
      '我想偵測影片中的物件，計算通過一條線的數量。請先確認物件類別、移動方向和計數線，協助準備資料並建立應用。',
  },
  {
    label: '建',
    title: '協助我建立一個檢測流程',
    prompt: '請協助我建立一個檢測流程，先問我需要提供哪些需求與資料。',
  },
  {
    label: '用',
    title: '建立產品分類與跨線計數應用',
    prompt:
      '請使用目前專案的模型與節點庫，建立產品分類與跨線計數的 Application 應用流程。沿用目前畫布中適合的節點；缺少模型或條件時請清楚說明。',
  },
];

type Example = (typeof examples)[number];
const ask = (label: string, title: string, prompt = title): Example => ({
  label,
  title,
  prompt,
});
// The floating window offers help for the page the user is working on.
const pageExamples: Record<string, Example[]> = {
  models: [
    ask('問', '怎麼在畫布加入、連接和設定節點？'),
    ask('問', '物件偵測要怎麼上傳訓練資料並開始訓練？'),
    ask(
      '建',
      '幫我建立物件偵測訓練流程',
      '請幫我建立一個物件偵測的訓練與檢測流程，依目前專案的狀況選擇合適設定。',
    ),
  ],
  application: [
    ask('問', '怎麼設定檢測 ROI 和計數線？'),
    ask('問', '怎麼建立並測試自訂 Python 節點？'),
    ask(
      '建',
      '幫我建立計數良品與不良品的應用流程',
      '請用目前專案的檢測版本建立應用流程：偵測產品、追蹤，並在產品碰到計數線時累計良品與不良品數量。缺少的條件請先告訴我。',
    ),
  ],
  realtime: [
    ask('問', '怎麼用影片或相機開始檢測？'),
    ask('問', '右側的節點指標和產品清單代表什麼？'),
  ],
  label: [
    ask('問', '怎麼建立資料集並框選物件？'),
    ask('問', '標註完要怎麼拿去訓練模型？'),
  ],
};

function nodeSettings(
  data: Flow['nodes'][number]['data'],
  preserveSettings: boolean,
) {
  if (data.kind.startsWith('augment_')) {
    const probability = `隨機套用 ${Math.round((data.augment_probability ?? 0.15) * 100)}% · 僅訓練`;
    if (data.kind === 'augment_flip') {
      const axes = { horizontal: '水平', vertical: '垂直', both: '水平與垂直' };
      return `${probability} · ${axes[data.flip_axis ?? 'horizontal']}翻轉`;
    }
    if (data.kind === 'augment_rotate')
      return `${probability} · ${data.rotation_angle ?? 90}°`;
    if (data.kind === 'augment_color')
      return `${probability} · 亮度幅度 ${data.augment_brightness ?? 20} · 對比幅度 ${data.augment_contrast ?? 0.2}`;
    if (data.kind === 'augment_hsv')
      return `${probability} · H ${data.hsv_h ?? 0.015} / S ${data.hsv_s ?? 0.4} / V ${data.hsv_v ?? 0.2}`;
    return probability;
  }
  switch (data.kind) {
    case 'preprocess':
      return preserveSettings
        ? '沿用專案輸入尺寸'
        : data.size === undefined
          ? ''
          : `輸入尺寸 ${data.size} px`;
    case 'align':
      return data.match_threshold === undefined
        ? ''
        : `定位門檻 ${data.match_threshold}`;
    case 'image_adjust':
      return `亮度 ${data.brightness ?? 0} · 對比 ${data.contrast ?? 1}`;
    case 'denoise':
      return `核心 ${data.blur_kernel ?? 3}`;
    case 'clahe':
      return `對比限制 ${data.clip_limit ?? 2} · 網格 ${data.tile_grid_size ?? 8}`;
    case 'detection_filter':
      return `信心門檻 ${Math.round((data.confidence ?? 0.25) * 100)}%${data.class_names?.length ? ` · ${data.class_names.join('、')}` : ' · 全部類別'}`;
    case 'classification_decision':
      return data.decision_enabled === false
        ? '僅辨識類別'
        : `正常類別 ${(data.normal_classes ?? []).join('、') || '待設定'}`;
    case 'detection_decision':
      if (data.decision_enabled === false) return '僅辨識物件';
      return data.expected_count !== undefined && data.expected_count >= 0
        ? `預期數量 ${data.expected_count}`
        : '依偵測物件判定異常';
    default:
      return '';
  }
}

// A compact summary of an Agent suggestion, attached to the reply that made it.
function PlanCard({
  icon,
  title,
  facts,
  attention,
  action,
  onOpen,
}: {
  icon: ReactNode;
  title: string;
  facts: string[];
  attention: number;
  action: string;
  onOpen: () => void;
}) {
  return (
    <button type="button" className="agent-plan-card" onClick={onOpen}>
      <span className="agent-plan-card-icon">{icon}</span>
      <span className="agent-plan-card-body">
        <strong>{title}</strong>
        <span className="agent-plan-card-facts">
          {facts.map((fact) => (
            <span key={fact}>{fact}</span>
          ))}
          {attention > 0 && (
            <span className="agent-plan-card-attention">
              <AlertCircle size={12} />
              {attention} 項需確認
            </span>
          )}
        </span>
      </span>
      <span className="agent-plan-card-action">
        {action}
        <ArrowRight size={15} />
      </span>
    </button>
  );
}

function FlowPreview({
  title,
  flow,
  preserveSettings,
}: {
  title: string;
  flow: Flow;
  preserveSettings: boolean;
}) {
  const chainNodes = flow.nodes.filter(
    (node) => node.data.kind !== 'memory_bank',
  );
  const levels = new Map(chainNodes.map((node) => [node.id, 0]));
  for (let pass = 0; pass < flow.nodes.length; pass++) {
    let changed = false;
    for (const edge of flow.edges) {
      if (!levels.has(edge.source) || !levels.has(edge.target)) continue;
      const next = (levels.get(edge.source) ?? 0) + 1;
      if (next > (levels.get(edge.target) ?? 0)) {
        levels.set(edge.target, next);
        changed = true;
      }
    }
    if (!changed) break;
  }
  const stages = [...new Set(levels.values())].sort((a, b) => a - b);
  return (
    <section className="agent-flow-preview" aria-label={`${title}流程預覽`}>
      <h3>
        {title}
        <span>{flow.nodes.length} 個節點</span>
      </h3>
      <div className="agent-flow-chain">
        {stages.map((level, index) => (
          <div className="agent-flow-stage" key={level}>
            {index > 0 && (
              <ArrowDown className="agent-flow-arrow" size={15} aria-hidden />
            )}
            <div>
              {chainNodes
                .filter((node) => levels.get(node.id) === level)
                .map((node) => (
                  <span className="agent-flow-node" key={node.id}>
                    <NodeIcon kind={node.data.kind} size={16} />
                    <span>
                      {labels[node.data.kind] || node.data.label}
                      {flow.edges
                        .filter((edge) => edge.target === node.id)
                        .map((edge) => {
                          const source = flow.nodes.find(
                            (item) =>
                              item.id === edge.source &&
                              item.data.kind === 'memory_bank',
                          );
                          return source ? (
                            <small
                              className="agent-model-resource"
                              key={source.id}
                            >
                              <NodeIcon kind="memory_bank" size={12} />
                              模型：Memory Bank
                            </small>
                          ) : null;
                        })}
                    </span>
                  </span>
                ))}
            </div>
          </div>
        ))}
      </div>
      {flow.nodes.some((node) => nodeSettings(node.data, preserveSettings)) && (
        <details className="agent-node-settings">
          <summary>
            節點參數 <ChevronDown size={13} />
          </summary>
          <dl>
            {flow.nodes.map((node) => {
              const value = nodeSettings(node.data, preserveSettings);
              return value ? (
                <div key={node.id}>
                  <dt>{labels[node.data.kind]}</dt>
                  <dd>{value}</dd>
                </div>
              ) : null;
            })}
          </dl>
        </details>
      )}
    </section>
  );
}

export default function AgentWorkbench({
  project,
  variant = 'full',
  onOpenWorkspace,
  disabled,
  onCreateCustomNode,
  job,
  realtimeSession,
  workspaceActivity,
  panels,
  activePanel = null,
  onPanelChange,
}: {
  project: Project | null;
  variant?: 'full' | 'compact';
  onOpenWorkspace: (task: AgentTask) => void;
  disabled: boolean;
  onCreateCustomNode: (request: string) => void;
  job?: Job | null;
  realtimeSession?: RealtimeSession | null;
  workspaceActivity?: Activity | null;
  panels?: {
    id: string;
    label: string;
    icon?: ReactNode;
    content: ReactNode;
    keepMounted?: boolean;
  }[];
  activePanel?: string | null;
  onPanelChange?: (id: string | null) => void;
}) {
  const {
    tasks,
    loadingConfig,
    prompt,
    setPrompt,
    method,
    setMethod,
    attachments,
    plan,
    applicationPlan,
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
    messages,
    setTarget,
    name,
    setName,
    error,
    applyError,
    applied,
    pending,
    busy,
    actualTarget,
    configured,
    hasAnswers,
    planStale,
    contextMatches,
    requestPhase,
    uploadReferences,
    removeReference,
    stop,
    reset,
    apply,
    applyApplication,
    generate: send,
    viewContext,
  } = useAgentConversation();
  const compactExamples = [
    ...(pageExamples[
      viewContext.page === 'flow'
        ? (viewContext.flow_editor ?? 'models')
        : viewContext.page
    ] ?? []),
    examples[0],
  ];
  const composer = useRef<HTMLTextAreaElement>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  const chatLog = useRef<HTMLDivElement>(null);
  const panelHeaders = useRef(new Map<string, HTMLElement>());
  const toolsId = useId();
  const previousPanel = useRef<string | null>(null);
  const previousScroll = useRef<{ count: number; pending: Pending }>({
    count: messages.length,
    pending,
  });
  function generate(
    event?: React.SyntheticEvent<HTMLFormElement>,
    message = prompt,
  ) {
    if (variant === 'full') onPanelChange?.(null);
    return send(event, message);
  }
  const requestActivity = agentActivity({
    phase: requestPhase,
    configured,
    error: contextMatches ? applyError || error : '',
    awaitingInput: contextMatches && !!turn?.questions.length,
    hasPlan: contextMatches && !!(plan || applicationPlan),
    completed: contextMatches ? applied : '',
  });
  const workActivities = projectActivities({
    projectId: project?.id,
    method: project?.method,
    job,
    session: realtimeSession,
  });

  useEffect(() => {
    const previous = previousScroll.current;
    previousScroll.current = { count: messages.length, pending };
    const newMessage = previous.count !== messages.length;
    const requestBoundary =
      previous.pending !== pending &&
      (pending === 'generate' ||
        pending === 'apply' ||
        previous.pending === 'generate' ||
        previous.pending === 'apply');
    // Live job progress and panel prop refreshes must not move the conversation.
    // An open tool owns the scroll position until the user closes it.
    if ((!newMessage && !requestBoundary) || activePanel) return;
    const log = chatLog.current;
    if (!log) return;
    if (!messages.length && pending !== 'generate') {
      log.scrollTop = 0;
      return;
    }
    const latestReply = log.querySelector(
      '.agent-chat-message.assistant:last-of-type',
    );
    if (log.querySelector('.agent-questions') && latestReply) {
      log.scrollTop +=
        latestReply.getBoundingClientRect().top -
        log.getBoundingClientRect().top -
        16;
    } else {
      log.scrollTop = log.scrollHeight;
    }
  }, [messages.length, pending, activePanel]);

  useEffect(() => {
    if (!activePanel) {
      if (previousPanel.current) {
        composer.current?.focus({ preventScroll: true });
      }
      previousPanel.current = null;
      return;
    }
    previousPanel.current = activePanel;
    const frame = requestAnimationFrame(() => {
      const log = chatLog.current;
      const heading = panelHeaders.current.get(activePanel);
      if (!log || !heading) return;
      // Scroll only this conversation, never the document or its parent panes.
      log.scrollTo({
        top:
          log.scrollTop +
          heading.getBoundingClientRect().top -
          log.getBoundingClientRect().top -
          20,
        behavior: window.matchMedia('(prefers-reduced-motion: reduce)').matches
          ? 'instant'
          : 'smooth',
      });
    });
    return () => cancelAnimationFrame(frame);
  }, [activePanel]);

  return (
    <section
      className={`agent-workbench agent-chat-shell${variant === 'compact' ? ' agent-compact' : panels ? ' agent-fullscreen' : ''}`}
      aria-label="Agent 聊天助理"
    >
      <header className="agent-heading">
        <div className="agent-identity">
          <span className="agent-avatar">
            <Bot size={25} aria-hidden />
          </span>
          <h1>AI 檢測助理</h1>
          <output
            className="agent-status"
            data-tone={requestActivity.tone}
            title={requestActivity.detail}
            aria-live="polite"
          >
            {requestActivity.tone === 'working' ? (
              <LoaderCircle
                size={13}
                className="agent-activity-spinner"
                aria-hidden
              />
            ) : (
              <i aria-hidden />
            )}
            {requestActivity.label}
          </output>
        </div>
        <div className="agent-header-actions">
          {applicationPlan && (
            <StudioButton
              type="button"
              className="secondary agent-preview-toggle"
              onClick={() => setApplicationPreviewOpen(true)}
            >
              <Workflow size={15} />
              應用建議
            </StudioButton>
          )}
          {plan && (
            <StudioButton
              type="button"
              className="secondary agent-preview-toggle"
              onClick={() => setPreviewOpen(true)}
            >
              <ListChecks size={15} />
              流程建議
            </StudioButton>
          )}
          <StudioButton
            className="secondary"
            type="button"
            disabled={busy || (!messages.length && !prompt)}
            onClick={reset}
          >
            <Plus size={18} />
            新的對話
          </StudioButton>
        </div>
      </header>
      {(workActivities.length > 0 || (workspaceActivity && !requestPhase)) && (
        <div className="agent-work-activities" aria-label="專案執行狀態">
          {workspaceActivity && !requestPhase && (
            <div className="agent-work-status" title={workspaceActivity.detail}>
              <AgentActivity activity={workspaceActivity} />
            </div>
          )}
          {workActivities.map((activity) => (
            <div
              className="agent-work-status"
              key={activity.scope}
              title={activity.detail}
            >
              <AgentActivity activity={activity} />
            </div>
          ))}
        </div>
      )}
      <div className="agent-chat-window">
        <div className="agent-chat-log" ref={chatLog}>
          <div
            className="agent-message-stream"
            role="log"
            aria-label="對話紀錄"
            aria-live="polite"
          >
            {(!panels || !messages.length) && (
              <article className="agent-chat-message assistant agent-welcome">
                <span className="agent-chat-speaker">AI 檢測助理</span>
                {panels ? (
                  <>
                    <LensEmblem />
                    <h2>想建立什麼視覺應用？</h2>
                  </>
                ) : (
                  <p>嗨！我是你的 AI 檢測助理。</p>
                )}
              </article>
            )}
            {!messages.length && (
              <section className="agent-suggestions" aria-label="從這裡開始">
                <div className="agent-suggestions-heading">
                  <h2>
                    <Sparkles size={18} />
                    從這裡開始
                  </h2>
                </div>
                <div className="agent-suggestion-grid">
                  {(panels ? examples.slice(0, 3) : compactExamples).map(
                    (example) => (
                      <button
                        key={example.title}
                        className="agent-suggestion"
                        type="button"
                        disabled={busy || !configured}
                        onClick={() => void generate(undefined, example.prompt)}
                      >
                        <span className="agent-suggestion-badge">
                          {example.label}
                        </span>
                        <span>{example.title}</span>
                        <ArrowRight size={19} aria-hidden />
                      </button>
                    ),
                  )}
                </div>
                {panels && (
                  <details className="agent-more-examples">
                    <summary>
                      更多開始方式 <ChevronDown size={14} />
                    </summary>
                    <div className="agent-suggestion-grid">
                      {examples.slice(3).map((example) => (
                        <button
                          key={example.label}
                          className="agent-suggestion"
                          type="button"
                          disabled={busy || !configured}
                          onClick={() =>
                            void generate(undefined, example.prompt)
                          }
                        >
                          <span>{example.title}</span>
                          <ArrowRight size={18} aria-hidden />
                        </button>
                      ))}
                    </div>
                  </details>
                )}
              </section>
            )}
            {messages.map((message) => (
              <article
                key={message.id}
                className={`agent-chat-message ${message.role}`}
              >
                <span className="agent-chat-speaker">
                  {message.role === 'user' ? '你' : 'AI 檢測助理'}
                </span>
                {message.context && (
                  <small className="agent-context-label">
                    {
                      {
                        agent: 'Agent',
                        label: '資料標註',
                        flow: '流程畫布',
                        realtime: '即時檢測',
                      }[message.context.page]
                    }
                    {message.context.has_unsaved_changes
                      ? ' · 含未儲存設定（執行使用保存版本）'
                      : ''}
                  </small>
                )}
                {message.role === 'assistant' ? (
                  <AgentRichText text={message.text} />
                ) : (
                  <p>{message.text}</p>
                )}
                {message.id !== turn?.id && !!message.questions?.length && (
                  <ul>
                    {message.questions.map((question) => (
                      <li key={question.id}>{question.question}</li>
                    ))}
                  </ul>
                )}
                {!!message.attachments?.length && (
                  <div className="agent-message-images">
                    {message.attachments.map((image) => (
                      <figure key={image.url}>
                        {/* eslint-disable-next-line next/no-img-element -- Local attachment previews use object URLs. */}
                        <img src={image.url} alt={`參考圖片：${image.name}`} />
                        <figcaption>{image.name}</figcaption>
                      </figure>
                    ))}
                  </div>
                )}
                {message.proposal && (
                  <AgentTaskCard
                    proposal={message.proposal}
                    task={tasks.tasks.find(
                      (task) =>
                        task.proposal_id === message.proposal?.proposal_id,
                    )}
                    submitting={
                      tasks.submitting === message.proposal.proposal_id
                    }
                    error={tasks.errors[message.proposal.proposal_id]}
                    onSubmit={() => void tasks.submit(message.proposal!)}
                    onCancel={(task) => void tasks.cancel(task)}
                    onOpenWorkspace={onOpenWorkspace}
                    capabilities={tasks.capabilities}
                    onExplain={(source) =>
                      void send(undefined, '請解讀此結果', source)
                    }
                  />
                )}
                {!!message.diagnostics?.length && (
                  <details className="agent-task-note">
                    <summary>系統診斷（{message.diagnostics.length}）</summary>
                    <ul>
                      {message.diagnostics.map((item) => (
                        <li key={item.code}>{item.message}</li>
                      ))}
                    </ul>
                  </details>
                )}
                {message.result && (
                  <AgentResultFacts
                    result={message.result}
                    explanation={message.explanation}
                  />
                )}
                {plan && message.hasPlan && message.planId === plan.id && (
                  <PlanCard
                    icon={<ListChecks size={18} />}
                    title={plan.project_name}
                    facts={[
                      methods.find((item) => item.value === plan.method)
                        ?.label ?? plan.method,
                      `訓練 ${plan.train_workflow.nodes.length} 步`,
                      `檢測 ${plan.inference_workflow.nodes.length} 步`,
                    ]}
                    attention={plan.warnings.length + plan.todos.length}
                    action="查看並套用"
                    onOpen={() => setPreviewOpen(true)}
                  />
                )}
                {applicationPlan &&
                  message.applicationPlanId === applicationPlan.id && (
                    <PlanCard
                      icon={<Workflow size={18} />}
                      title={applicationPlan.name}
                      facts={[
                        `${applicationPlan.nodes.length} 個節點`,
                        applicationPlan.ready ? '可直接保存' : '需補齊設定',
                      ]}
                      attention={
                        applicationPlan.warnings.length +
                        applicationPlan.todos.length
                      }
                      action={applicationPlan.ready ? '查看並保存' : '查看草稿'}
                      onOpen={() => setApplicationPreviewOpen(true)}
                    />
                  )}
              </article>
            ))}
            {tasks.tasks
              .filter(
                (task) =>
                  !messages.some(
                    (message) =>
                      message.proposal?.proposal_id === task.proposal_id,
                  ),
              )
              .map((task) => (
                <AgentTaskCard
                  key={task.id}
                  task={task}
                  onCancel={(item) => void tasks.cancel(item)}
                  onOpenWorkspace={onOpenWorkspace}
                  capabilities={tasks.capabilities}
                  onExplain={(source) =>
                    void send(undefined, '請解讀此結果', source)
                  }
                />
              ))}
            {tasks.error && (
              <p className="agent-error" role="alert">
                {tasks.error}
                <button type="button" onClick={() => void tasks.reload()}>
                  重新讀取任務
                </button>
              </p>
            )}
            {pending === 'generate' ? (
              <output className="agent-chat-typing">
                {requestActivity.label}…
              </output>
            ) : (
              <>
                {!!turn?.questions.length && (
                  <AgentQuestions
                    turnId={turn.id}
                    questions={turn.questions}
                    answers={answers}
                    onAnswer={(questionId, answer) =>
                      setAnswers((current) => ({
                        ...current,
                        [questionId]: answer,
                      }))
                    }
                    onSubmit={() => void generate()}
                    disabled={busy}
                    canSubmit={configured}
                    error={
                      error && (
                        <p className="agent-error" role="alert">
                          {error}
                        </p>
                      )
                    }
                  />
                )}
                {turn?.custom_node_request && !turn.questions.length && (
                  <StudioButton
                    type="button"
                    className="secondary agent-message-plan"
                    disabled={busy || disabled || !project}
                    onClick={() =>
                      onCreateCustomNode(turn.custom_node_request!)
                    }
                  >
                    讓 Agent 建立所需自訂節點 <ArrowRight size={15} />
                  </StudioButton>
                )}
              </>
            )}
          </div>
          {panels && (
            <section className="agent-tool-panels" aria-label="工作區工具">
              {panels.map((panel) =>
                activePanel === panel.id || panel.keepMounted ? (
                  <section
                    key={panel.id}
                    id={`${toolsId}-${encodeURIComponent(panel.id)}`}
                    className="agent-tool-card"
                    aria-label={`${panel.label}工作區`}
                    hidden={activePanel !== panel.id}
                  >
                    <header
                      className="agent-tool-header"
                      ref={(element) => {
                        if (element)
                          panelHeaders.current.set(panel.id, element);
                        else panelHeaders.current.delete(panel.id);
                      }}
                    >
                      <h2>
                        {panel.icon}
                        {panel.label}
                      </h2>
                      <StudioButton
                        type="button"
                        className="secondary"
                        aria-label={`收合${panel.label}`}
                        onClick={() => onPanelChange?.(null)}
                      >
                        <ChevronDown size={16} />
                        收合
                      </StudioButton>
                    </header>
                    <div className="agent-tool-content">{panel.content}</div>
                  </section>
                ) : null,
              )}
            </section>
          )}
        </div>

        {panels && (
          <nav className="agent-tool-toolbar" aria-label="工作區工具切換">
            {panels.map((panel) => (
              <StudioButton
                key={panel.id}
                type="button"
                className="secondary"
                aria-expanded={activePanel === panel.id}
                aria-controls={`${toolsId}-${encodeURIComponent(panel.id)}`}
                onClick={() =>
                  onPanelChange?.(activePanel === panel.id ? null : panel.id)
                }
              >
                {panel.icon}
                {panel.label}
              </StudioButton>
            ))}
          </nav>
        )}

        <form
          className="agent-request"
          onSubmit={(event) => void generate(event)}
        >
          <input
            ref={fileInput}
            type="file"
            accept="image/png,image/jpeg,image/webp"
            multiple
            hidden
            aria-label="上傳 Agent 參考圖片"
            onChange={(event) => {
              uploadReferences(event.target.files);
              event.target.value = '';
            }}
          />
          {optionsOpen && (
            <div className="agent-composer-options" id="agent-composer-options">
              <label htmlFor="agent-method">
                檢測方式
                <Choice
                  id="agent-method"
                  label="Agent 檢測方式"
                  value={method}
                  onChange={(value) => setMethod(value as Method | 'auto')}
                  options={[
                    { value: 'auto', label: '由 Agent 建議' },
                    ...methods,
                  ]}
                  disabled={busy}
                />
              </label>
            </div>
          )}
          {!!attachments.length && (
            <div className="agent-attachment-chips">
              {attachments.map((item) => (
                <span key={item.id} className="agent-attachment-chip">
                  <ImagePlus size={14} />
                  <span title={item.file.name}>{item.file.name}</span>
                  <button
                    type="button"
                    aria-label={`移除參考圖片 ${item.file.name}`}
                    disabled={busy}
                    onClick={() => removeReference(item.id)}
                  >
                    <X size={14} />
                  </button>
                </span>
              ))}
            </div>
          )}
          {error && !turn?.questions.length && (
            <p className="agent-error" role="alert">
              <AlertCircle size={16} />
              {error}
            </p>
          )}
          <div className="agent-composer-row">
            <div className="agent-composer-tools">
              <StudioButton
                type="button"
                className="text-button"
                aria-label="加入參考圖片"
                title="加入圖片（最多 4 張，每張 8 MB）"
                disabled={busy || attachments.length >= 4}
                onClick={() => fileInput.current?.click()}
              >
                <ImagePlus size={19} />
              </StudioButton>
              <StudioButton
                type="button"
                className="text-button"
                aria-label="流程偏好設定"
                title="流程偏好設定"
                aria-expanded={optionsOpen}
                aria-controls="agent-composer-options"
                disabled={busy}
                onClick={() => setOptionsOpen((open) => !open)}
              >
                <SlidersHorizontal size={18} />
              </StudioButton>
            </div>
            <div
              className="agent-composer-field"
              data-thinking={pending === 'generate'}
              aria-busy={pending === 'generate'}
            >
              <textarea
                ref={composer}
                id="agent-prompt"
                aria-label="聊天訊息"
                value={prompt}
                onChange={(event) => setPrompt(event.target.value)}
                placeholder={
                  pending === 'generate'
                    ? `${requestActivity.label}…`
                    : loadingConfig
                      ? '連線中…'
                      : !configured
                        ? 'Agent 未連線'
                        : turn?.questions.length
                          ? '回答上方問題，或直接輸入…'
                          : messages.length
                            ? '繼續對話…'
                            : panels
                              ? '描述你想檢測什麼…'
                              : '問這一頁怎麼操作，或請我幫你建立…'
                }
                rows={2}
                maxLength={4000}
                disabled={busy}
                onKeyDown={(event) => {
                  if (
                    event.key === 'Enter' &&
                    !event.shiftKey &&
                    !event.nativeEvent.isComposing
                  ) {
                    event.preventDefault();
                    event.currentTarget.form?.requestSubmit();
                  }
                }}
              />
            </div>
            {pending === 'generate' ? (
              <StudioButton
                type="button"
                className="primary agent-generate is-loading"
                aria-label="停止回覆"
                title="停止回覆"
                onClick={stop}
              >
                <Square size={16} fill="currentColor" />
              </StudioButton>
            ) : (
              <StudioButton
                type="submit"
                className="primary agent-generate"
                aria-label="送出訊息"
                title="送出訊息"
                disabled={
                  busy ||
                  !configured ||
                  (!prompt.trim() && !attachments.length && !hasAnswers)
                }
              >
                <Send size={22} />
              </StudioButton>
            )}
          </div>
        </form>
      </div>
      <Dialog
        open={applicationPreviewOpen && !!applicationPlan}
        onOpenChange={(open) => {
          setApplicationPreviewOpen(open);
          if (!open) setReplaceApplication(false);
        }}
      >
        <DialogContent
          className="agent-workbench agent-plan-dialog"
          showCloseButton={false}
        >
          <DialogHeader className="agent-preview-header">
            <DialogTitle>應用流程建議</DialogTitle>
            <StudioButton
              type="button"
              className="secondary"
              aria-label="關閉應用流程建議"
              onClick={() => {
                setApplicationPreviewOpen(false);
                setReplaceApplication(false);
              }}
            >
              <X size={18} />
            </StudioButton>
          </DialogHeader>
          {applicationPlan && (
            <div className="agent-result-column">
              <div className="agent-plan-summary">
                <h2>{applicationPlan.name}</h2>
                <p>{applicationPlan.summary}</p>
              </div>
              <section
                className="agent-flow-preview"
                aria-label="Application 應用流程預覽"
              >
                <h3>
                  Application · 應用{' '}
                  <span>{applicationPlan.nodes.length} 個節點</span>
                </h3>
                <div className="agent-flow-chain">
                  {applicationPlan.nodes.map((node, index) => (
                    <div className="agent-flow-stage" key={node.id}>
                      {index > 0 && (
                        <ArrowDown
                          className="agent-flow-arrow"
                          size={15}
                          aria-hidden
                        />
                      )}
                      <span className="agent-flow-node agent-application-node">
                        <span>
                          <strong>
                            {node.data.label || pipelineLabels[node.data.kind]}
                          </strong>
                          {node.data.artifact_id && <small>已綁定模型</small>}
                          {['classifier', 'detector'].includes(
                            node.data.kind,
                          ) &&
                            !node.data.artifact_id &&
                            !node.data.version_id && (
                              <small>尚需綁定模型</small>
                            )}
                          {node.data.definition_id && (
                            <small>
                              自訂節點 v{node.data.definition_version}
                            </small>
                          )}
                          {!!Object.keys(node.data.params).length && (
                            <details>
                              <summary>參數</summary>
                              <pre>
                                {JSON.stringify(node.data.params, null, 2)}
                              </pre>
                            </details>
                          )}
                        </span>
                      </span>
                    </div>
                  ))}
                </div>
              </section>
              {(applicationPlan.warnings.length > 0 ||
                applicationPlan.todos.length > 0 ||
                !applicationPlan.ready) && (
                <section className="agent-plan-details agent-followups">
                  <h3>
                    <AlertCircle size={15} />
                    執行前需確認
                  </h3>
                  <ul>
                    {[
                      ...applicationPlan.warnings,
                      ...applicationPlan.todos,
                    ].map((item, index) => (
                      <li key={index}>{item}</li>
                    ))}
                  </ul>
                </section>
              )}
              <div className="agent-apply">
                {applicationPlan.project_id !== project?.id && (
                  <p className="agent-error" role="alert">
                    這份建議屬於另一個專案
                  </p>
                )}
                {applyError && (
                  <p className="agent-error" role="alert">
                    {applyError}
                  </p>
                )}
                {replaceApplication ? (
                  <>
                    <p className="agent-replace-note">
                      將取代目前畫布上的草稿，已保存的版本不受影響。
                    </p>
                    <StudioButton
                      type="button"
                      className="secondary"
                      disabled={busy}
                      onClick={() => setReplaceApplication(false)}
                    >
                      保留目前草稿
                    </StudioButton>
                    <StudioButton
                      type="button"
                      className="primary"
                      disabled={
                        busy ||
                        disabled ||
                        hasAnswers ||
                        applicationPlan.project_id !== project?.id
                      }
                      busy={pending === 'apply'}
                      onClick={() => void applyApplication(true)}
                    >
                      取代草稿並載入
                    </StudioButton>
                  </>
                ) : (
                  <StudioButton
                    type="button"
                    className="primary"
                    disabled={
                      busy ||
                      disabled ||
                      hasAnswers ||
                      applicationPlan.project_id !== project?.id
                    }
                    busy={pending === 'apply'}
                    onClick={() => void applyApplication()}
                  >
                    {hasAnswers
                      ? '請先送出回答'
                      : applicationPlan.ready
                        ? '保存並測試影片'
                        : '載入草稿補齊設定'}
                  </StudioButton>
                )}
              </div>
            </div>
          )}
        </DialogContent>
      </Dialog>
      <Dialog open={previewOpen && !!plan} onOpenChange={setPreviewOpen}>
        <DialogContent
          className="agent-workbench agent-plan-dialog"
          showCloseButton={false}
        >
          <DialogHeader className="agent-preview-header">
            <DialogTitle>流程建議</DialogTitle>
            <StudioButton
              type="button"
              className="secondary"
              aria-label="關閉流程建議"
              onClick={() => setPreviewOpen(false)}
            >
              <X size={18} />
            </StudioButton>
          </DialogHeader>
          <div
            className="agent-result-column"
            aria-busy={pending === 'generate'}
          >
            {plan && (
              <>
                <div className="agent-plan-summary">
                  <div className="agent-section-heading">
                    <h2>{plan.project_name}</h2>
                    <span>
                      {
                        methods.find((item) => item.value === plan.method)
                          ?.label
                      }
                    </span>
                  </div>
                  <AgentRichText text={plan.summary} />
                </div>
                <div className="agent-flow-pair">
                  <FlowPreview
                    title="訓練"
                    flow={plan.train_workflow}
                    preserveSettings={actualTarget === 'current'}
                  />
                  <FlowPreview
                    title="檢測"
                    flow={plan.inference_workflow}
                    preserveSettings={actualTarget === 'current'}
                  />
                </div>
                {(plan.observations.length > 0 ||
                  plan.flow_explanation ||
                  plan.augmentation_assessment) && (
                  <details className="agent-plan-details agent-reasoning">
                    <summary>
                      判斷依據
                      <ChevronDown size={15} />
                    </summary>
                    <div className="agent-reasoning-body">
                      {plan.observations.length > 0 && (
                        <ul>
                          {plan.observations.map((item, index) => (
                            <li key={index}>{item}</li>
                          ))}
                        </ul>
                      )}
                      {plan.flow_explanation && (
                        <AgentRichText text={plan.flow_explanation} />
                      )}
                      {plan.augmentation_assessment && (
                        <p>
                          <strong>
                            資料擴增：
                            {
                              {
                                suitable: '可評估採用',
                                unsuitable: '不建議使用',
                                uncertain: '先不使用',
                              }[plan.augmentation_assessment.status]
                            }
                          </strong>{' '}
                          {plan.augmentation_assessment.reason}
                        </p>
                      )}
                    </div>
                  </details>
                )}
                {(plan.warnings.length > 0 || plan.todos.length > 0) && (
                  <details className="agent-plan-details agent-followups" open>
                    <summary>
                      需確認與準備{' '}
                      <span>{plan.warnings.length + plan.todos.length}</span>
                      <ChevronDown size={15} />
                    </summary>
                    {plan.warnings.length > 0 && (
                      <ul className="agent-warnings">
                        {plan.warnings.map((item, index) => (
                          <li key={index}>
                            <AlertCircle size={14} />
                            <span>{item}</span>
                          </li>
                        ))}
                      </ul>
                    )}
                    {plan.todos.length > 0 && (
                      <ul>
                        {plan.todos.map((item, index) => (
                          <li key={index}>{item}</li>
                        ))}
                      </ul>
                    )}
                  </details>
                )}
                <div className="agent-apply">
                  <h3>套用流程</h3>
                  <label htmlFor="agent-apply-target">
                    套用至
                    <Choice
                      id="agent-apply-target"
                      label="套用流程至"
                      value={actualTarget}
                      onChange={(value) => setTarget(value as Target)}
                      options={[
                        { value: 'new', label: '建立新專案' },
                        ...(project
                          ? [
                              {
                                value: 'current',
                                label: `目前專案：${project.name}`,
                              },
                            ]
                          : []),
                      ]}
                      disabled={busy}
                    />
                  </label>
                  {actualTarget === 'new' ? (
                    <label htmlFor="agent-project-name">
                      專案名稱
                      <input
                        id="agent-project-name"
                        value={name}
                        onChange={(event) => setName(event.target.value)}
                        maxLength={100}
                        placeholder="輸入專案名稱"
                        disabled={busy}
                      />
                    </label>
                  ) : (
                    <p className="agent-replace-note">
                      將替換此方法的流程，並清除原有校準與啟用版本。
                    </p>
                  )}
                  {applyError && (
                    <p className="agent-error" role="alert">
                      {applyError}
                    </p>
                  )}
                  {applied && (
                    <output className="agent-apply-notice">
                      <Check size={14} />
                      {applied}
                    </output>
                  )}
                  <StudioButton
                    className="primary"
                    type="button"
                    disabled={
                      busy ||
                      planStale ||
                      (actualTarget === 'current' && disabled) ||
                      (actualTarget === 'new' && !name.trim())
                    }
                    busy={pending === 'apply'}
                    onClick={() => void apply()}
                  >
                    <Check size={16} />
                    {planStale
                      ? '請先送出回答'
                      : actualTarget === 'current' && disabled
                        ? '專案處理中…'
                        : actualTarget === 'new'
                          ? '建立專案並套用'
                          : '替換並套用流程'}
                  </StudioButton>
                </div>
              </>
            )}
          </div>
        </DialogContent>
      </Dialog>
    </section>
  );
}
