'use client';

import { useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  ArrowDown,
  ArrowRight,
  Bot,
  Check,
  ChevronDown,
  ImagePlus,
  Plus,
  SlidersHorizontal,
  Send,
  Sparkles,
  X,
} from 'lucide-react';
import {
  api,
  labels,
  methods,
  type Flow,
  type Method,
  type Project,
} from '@/lib/inspection';
import type {
  AgentChatReply,
  AgentConfig,
  AgentPlan,
  AgentProvider,
  AgentStepExplanation,
  AgentApplicationPlan,
  ApplicationDraft,
} from '@/lib/agent';
import { pipelineLabels } from '@/lib/custom-flow';
import { Choice } from '@/components/inspection-controls';
import NodeIcon from '@/components/node-icon';
import StudioButton from '@/components/studio-button';
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
  DialogDescription,
} from '@/components/ui/dialog';
import './agent-workbench.css';

type Attachment = { id: string; file: File; url: string };
type Pending = 'load' | 'generate' | 'apply' | null;
type Target = 'new' | 'current';
type ChatMessage = {
  id: string;
  role: 'user' | 'assistant';
  text: string;
  attachments?: { name: string; url: string }[];
  hasPlan?: boolean;
  planId?: string;
  applicationPlanId?: string;
  questions?: AgentChatReply['questions'];
};

const providerNames: Record<AgentProvider, string> = {
  openai: 'OpenAI',
  gemini: 'Google Gemini',
};
const examples: {
  label: string;
  title: string;
  prompt: string;
}[] = [
  {
    label: '辨',
    title: '分類與物件偵測有什麼不同？',
    prompt: '分類跟物件偵測有什麼不同？我的情況該怎麼選？',
  },
  {
    label: '標',
    title: '標註完成後，怎麼匯入訓練？',
    prompt: 'Label 標註完成後，下載的檔案要怎麼匯入分類或物件偵測的訓練流程？',
  },
  {
    label: '增',
    title: '我的圖片適合做資料擴增嗎？',
    prompt:
      '我的圖片適合做資料擴增嗎？請先問我需要確認的檢測條件，再一起判斷。',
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

function errorMessage(reason: unknown) {
  return reason instanceof Error ? reason.message : '操作失敗，請重試';
}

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

function FlowPreview({
  title,
  flow,
  preserveSettings,
  explanations = [],
}: {
  title: string;
  flow: Flow;
  preserveSettings: boolean;
  explanations?: AgentStepExplanation[];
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
                      {explanations.find((step) => step.node_id === node.id)
                        ?.description && (
                        <small className="agent-step-explanation">
                          {
                            explanations.find(
                              (step) => step.node_id === node.id,
                            )?.description
                          }
                        </small>
                      )}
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
  disabled,
  onApply,
  applicationDraft,
  onApplyApplication,
  onCreateCustomNode,
}: {
  project: Project | null;
  disabled: boolean;
  onApply: (plan: AgentPlan, target: Target, name: string) => Promise<void>;
  applicationDraft?: ApplicationDraft | null;
  onApplyApplication: (plan: AgentApplicationPlan) => Promise<void>;
  onCreateCustomNode: (request: string) => void;
}) {
  const [config, setConfig] = useState<AgentConfig | null>(null);
  const [prompt, setPrompt] = useState('');
  const [method, setMethod] = useState<Method | 'auto'>('auto');
  const [attachments, setAttachments] = useState<Attachment[]>([]);
  const attachmentUrls = useRef(new Set<string>());
  const fileInput = useRef<HTMLInputElement>(null);
  const [plan, setPlan] = useState<AgentPlan | null>(null);
  const [applicationPlan, setApplicationPlan] =
    useState<AgentApplicationPlan | null>(null);
  const [applicationPreviewOpen, setApplicationPreviewOpen] = useState(false);
  const [replaceApplication, setReplaceApplication] = useState(false);
  const turnProject = useRef<string | null>(null);
  const conversationProject = useRef(project?.id ?? null);
  const activeRequest = useRef<AbortController | null>(null);
  const [contextNotice, setContextNotice] = useState('');
  const [previewOpen, setPreviewOpen] = useState(false);
  const [optionsOpen, setOptionsOpen] = useState(false);
  const [answers, setAnswers] = useState<Record<string, string>>({});
  const [turn, setTurn] = useState<AgentChatReply | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const chatLog = useRef<HTMLDivElement>(null);
  const [target, setTarget] = useState<Target>('new');
  const [name, setName] = useState('');
  const [error, setError] = useState('');
  const [applyError, setApplyError] = useState('');
  const [applied, setApplied] = useState('');
  const [pending, setPending] = useState<Pending>('load');
  const pendingRef = useRef(false);
  const busy = pending !== null;
  const actualTarget = target === 'current' && project ? 'current' : 'new';
  const configured = !!config?.configured;
  const hasAnswers = Object.values(answers).some((answer) => answer.trim());
  const planStale = !!plan && hasAnswers;

  useEffect(() => {
    const projectId = project?.id ?? null;
    if (conversationProject.current === projectId) return;
    conversationProject.current = projectId;
    activeRequest.current?.abort();
    activeRequest.current = null;
    pendingRef.current = false;
    setPending(null);
    turnProject.current = null;
    setTurn(null);
    setAnswers({});
    setMessages([]);
    setPlan(null);
    setApplicationPlan(null);
    setPreviewOpen(false);
    setApplicationPreviewOpen(false);
    setReplaceApplication(false);
    setPrompt('');
    setAttachments([]);
    setError('');
    setApplyError('');
    setApplied('');
    setContextNotice(
      '已切換專案，請開始新的對話；先前專案的問題與建議不會套用到此專案。',
    );
    for (const url of attachmentUrls.current) URL.revokeObjectURL(url);
    attachmentUrls.current.clear();
  }, [project?.id]);

  useEffect(() => {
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
  }, [messages.length, pending]);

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
          setError(errorMessage(reason));
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          pendingRef.current = false;
          setPending(null);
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
    setPending(next);
    return true;
  }
  function unlock() {
    pendingRef.current = false;
    setPending(null);
  }
  function uploadReferences(files: FileList | null) {
    if (!files || busy) return;
    const incoming = Array.from(files);
    if (fileInput.current) fileInput.current.value = '';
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
    try {
      const body = new FormData();
      body.append('prompt', message.trim());
      body.append('method', method);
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
      if (turn && turnProject.current === (project?.id ?? null))
        body.append('previous_turn_id', turn.id);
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
      turnProject.current = project?.id ?? null;
      setTurn(next);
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
  function reset() {
    if (busy) return;
    setPlan(null);
    setApplicationPlan(null);
    setApplicationPreviewOpen(false);
    setReplaceApplication(false);
    turnProject.current = null;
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
    setContextNotice('');
    for (const url of attachmentUrls.current) URL.revokeObjectURL(url);
    attachmentUrls.current.clear();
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
    try {
      await onApply(plan, actualTarget, name.trim());
      setApplied('流程已套用');
      setPreviewOpen(false);
    } catch (reason) {
      setApplyError(errorMessage(reason));
    } finally {
      unlock();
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
    if (applicationDraft?.nodes.length && !confirmed) {
      setReplaceApplication(true);
      return;
    }
    if (!lock('apply')) return;
    setApplyError('');
    try {
      await onApplyApplication(applicationPlan);
      setApplicationPreviewOpen(false);
      setReplaceApplication(false);
    } catch (reason) {
      setApplyError(errorMessage(reason));
    } finally {
      unlock();
    }
  }

  return (
    <section
      className="agent-workbench agent-chat-shell"
      aria-label="Agent 聊天助理"
    >
      <header className="agent-heading">
        <div className="agent-identity">
          <span className="agent-avatar">
            <Bot size={25} aria-hidden />
          </span>
          <div>
            <h1>AI 檢測助理</h1>
            <p className="agent-presence">
              <span data-ready={configured} />
              {pending === 'load'
                ? '正在連線'
                : configured
                  ? '隨時為你解答'
                  : '服務尚未就緒'}
            </p>
          </div>
        </div>
        <div className="agent-header-actions">
          {applicationPlan && (
            <StudioButton
              type="button"
              className="secondary agent-preview-toggle"
              onClick={() => setApplicationPreviewOpen(true)}
            >
              應用流程建議
            </StudioButton>
          )}
          {plan && (
            <StudioButton
              type="button"
              className="secondary agent-preview-toggle"
              onClick={() => setPreviewOpen(true)}
            >
              流程建議
            </StudioButton>
          )}
          <StudioButton
            className="secondary"
            type="button"
            disabled={busy}
            onClick={reset}
          >
            <Plus size={18} />
            新的對話
          </StudioButton>
        </div>
      </header>
      {contextNotice && (
        <output className="agent-muted">{contextNotice}</output>
      )}
      <div className="agent-chat-window">
        <div
          className="agent-chat-log"
          role="log"
          aria-label="對話紀錄"
          aria-live="polite"
          ref={chatLog}
        >
          <article className="agent-chat-message assistant agent-welcome">
            <span className="agent-chat-speaker">AI 檢測助理</span>
            <p>嗨！我是你的 AI 檢測助理。</p>
            <p>
              從準備圖片、標註到訓練、檢測與應用，都可以在這裡問我。我也能利用目前專案的模型與自訂節點，組合產品分類、計數等應用流程。
            </p>
          </article>
          {!messages.length && (
            <section className="agent-suggestions" aria-label="常見問題">
              <div className="agent-suggestions-heading">
                <h2>
                  <Sparkles size={18} />
                  常見問題
                </h2>
                <span>點選問題，開始對話</span>
              </div>
              <div className="agent-suggestion-grid">
                {examples.map((example) => (
                  <button
                    key={example.label}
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
                ))}
              </div>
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
              <p>{message.text}</p>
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
              {message.hasPlan &&
                (message.planId === plan?.id ? (
                  <StudioButton
                    className="secondary agent-message-plan"
                    type="button"
                    onClick={() => setPreviewOpen(true)}
                  >
                    查看流程建議 <ArrowRight size={15} />
                  </StudioButton>
                ) : (
                  <small>這份流程建議已更新。</small>
                ))}
              {message.applicationPlanId &&
                (message.applicationPlanId === applicationPlan?.id ? (
                  <StudioButton
                    className="secondary agent-message-plan"
                    type="button"
                    onClick={() => setApplicationPreviewOpen(true)}
                  >
                    查看應用流程建議 <ArrowRight size={15} />
                  </StudioButton>
                ) : (
                  <small>這份應用流程建議已更新。</small>
                ))}
            </article>
          ))}
          {pending === 'generate' ? (
            <output className="agent-chat-typing">AI 正在思考，請稍候…</output>
          ) : (
            <>
              {!!turn?.questions.length && (
                <form
                  className="agent-plan-details agent-questions"
                  onSubmit={(event) => void generate(event)}
                >
                  <h3>請你補充確認</h3>
                  <p>你可以點選答案、補充文字，或直接在下方回覆。</p>
                  {turn.questions.map((question) => (
                    <fieldset key={`${turn.id}-${question.id}`} disabled={busy}>
                      <legend>{question.question}</legend>
                      {question.options.map((option, index) => (
                        <label className="agent-question-option" key={index}>
                          <input
                            type="radio"
                            name={`question-${question.id}`}
                            checked={answers[question.id] === option}
                            onChange={() =>
                              setAnswers((current) => ({
                                ...current,
                                [question.id]: option,
                              }))
                            }
                          />
                          <span>{option}</span>
                        </label>
                      ))}
                      <details className="agent-answer-extra">
                        <summary>補充說明</summary>
                        <label className="agent-question-custom">
                          你的回答或補充
                          <textarea
                            value={answers[question.id] ?? ''}
                            maxLength={600}
                            rows={2}
                            placeholder="也可以直接描述你的檢測情境"
                            onChange={(event) =>
                              setAnswers((current) => ({
                                ...current,
                                [question.id]: event.target.value,
                              }))
                            }
                          />
                        </label>
                      </details>
                    </fieldset>
                  ))}
                  {error && (
                    <p className="agent-error" role="alert">
                      {error}
                    </p>
                  )}
                  <StudioButton
                    type="submit"
                    className="primary"
                    disabled={busy || !configured || !hasAnswers}
                  >
                    <Send size={15} /> 送出回答
                  </StudioButton>
                </form>
              )}
              {turn?.custom_node_request && !turn.questions.length && (
                <StudioButton
                  type="button"
                  className="secondary agent-message-plan"
                  disabled={busy || disabled || !project}
                  onClick={() => onCreateCustomNode(turn.custom_node_request!)}
                >
                  讓 Agent 建立所需自訂節點 <ArrowRight size={15} />
                </StudioButton>
              )}
            </>
          )}
        </div>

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
            onChange={(event) => uploadReferences(event.target.files)}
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
              <small>只有建立流程時才使用此設定。</small>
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
          {error && (
            <p className="agent-error" role="alert">
              <AlertCircle size={16} />
              {error}
            </p>
          )}
          {!configured && !busy && (
            <p className="agent-muted">服務尚未就緒，請聯絡系統管理員。</p>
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
                id="agent-prompt"
                aria-label="聊天訊息"
                value={prompt}
                onChange={(event) => setPrompt(event.target.value)}
                placeholder={
                  pending === 'generate'
                    ? 'AI 正在思考，請稍候…'
                    : '輸入你的問題…'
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
              busy={pending === 'generate'}
            >
              {pending !== 'generate' && <Send size={22} />}
            </StudioButton>
          </div>
          <small className="agent-composer-hint">
            Enter 送出 · Shift + Enter 換行
          </small>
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
            <div>
              <DialogTitle>應用流程建議</DialogTitle>
              <DialogDescription>
                載入後可在 Application 畫布調整節點與參數，保存版本後到
                Real-time 執行。
              </DialogDescription>
            </div>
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
                          {node.data.artifact_id && (
                            <small>模型：{node.data.artifact_id}</small>
                          )}
                          {['classifier', 'detector'].includes(
                            node.data.kind,
                          ) &&
                            !node.data.artifact_id && (
                              <small>尚需綁定模型</small>
                            )}
                          {node.data.definition_id && (
                            <small>
                              自訂節點：{node.data.definition_id} · v
                              {node.data.definition_version}
                            </small>
                          )}
                          {!!Object.keys(node.data.params).length && (
                            <details>
                              <summary>詳細參數（進階）</summary>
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
                <section className="agent-plan-details">
                  <h3>執行前需確認</h3>
                  {!applicationPlan.ready && (
                    <p>
                      這是待補齊設定的草稿，可先載入畫布，再完成模型或參數設定。
                    </p>
                  )}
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
                  <p role="alert">
                    這份建議屬於另一個專案，請切回該專案或重新請 Agent 建立。
                  </p>
                )}
                {hasAnswers && <p>請先送出尚未確認的回答，再載入應用畫布。</p>}
                {applyError && (
                  <p className="agent-error" role="alert">
                    {applyError}
                  </p>
                )}
                {replaceApplication ? (
                  <>
                    <p className="agent-replace-note">
                      目前應用畫布已有節點。載入將取代畫布中的草稿；已保存的流程版本仍會保留。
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
                    載入應用畫布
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
            <div>
              <DialogTitle>流程建議</DialogTitle>
              <DialogDescription>
                確認訓練與檢測步驟後，再套用到專案。
              </DialogDescription>
            </div>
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
                  <p>{plan.summary}</p>
                  <small>
                    {providerNames[plan.provider]}
                    {plan.image_count
                      ? ` · ${plan.image_count} 張參考圖片`
                      : ''}
                  </small>
                </div>
                {plan.observations.length > 0 && (
                  <details className="agent-plan-details">
                    <summary>
                      需求與圖片觀察 <span>{plan.observations.length}</span>
                      <ChevronDown size={15} />
                    </summary>
                    <ul>
                      {plan.observations.map((item, index) => (
                        <li key={index}>{item}</li>
                      ))}
                    </ul>
                  </details>
                )}
                {plan.flow_explanation && (
                  <section
                    className="agent-plan-details agent-reasoning"
                    aria-label="流程設計說明"
                  >
                    <h3>流程設計說明</h3>
                    <p>{plan.flow_explanation}</p>
                  </section>
                )}
                {plan.augmentation_assessment && (
                  <section
                    className="agent-plan-details agent-reasoning"
                    aria-label="資料擴增評估"
                  >
                    <h3>
                      資料擴增評估 ·{' '}
                      {
                        {
                          suitable: '可評估採用',
                          unsuitable: '不建議使用',
                          uncertain: '還需確認，先不使用',
                        }[plan.augmentation_assessment.status]
                      }
                    </h3>
                    <p>{plan.augmentation_assessment.reason}</p>
                    <p className="muted">
                      先建立不擴增的基準，再逐項比較漏檢、誤檢及各類別表現；驗證、校準與檢測圖片不擴增。
                    </p>
                  </section>
                )}
                <div className="agent-flow-pair">
                  <FlowPreview
                    title="Train · 訓練"
                    flow={plan.train_workflow}
                    explanations={plan.explanations?.train}
                    preserveSettings={actualTarget === 'current'}
                  />
                  <FlowPreview
                    title="Inference · 檢測"
                    flow={plan.inference_workflow}
                    explanations={plan.explanations?.inference}
                    preserveSettings={actualTarget === 'current'}
                  />
                </div>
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
                  {planStale && (
                    <output className="agent-replace-note">
                      你有尚未送出的回答，請先送出確認後再套用流程。
                    </output>
                  )}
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
                      沿用此專案的圖片、ROI
                      與訓練設定；替換此方法的兩套流程並清除原校準與啟用版本。
                    </p>
                  )}
                  {actualTarget === 'current' && disabled && (
                    <p className="agent-muted">
                      目前專案處理中，完成後即可套用。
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
                    {actualTarget === 'new'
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
