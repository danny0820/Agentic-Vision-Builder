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
  RefreshCw,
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
  AgentConfig,
  AgentPlan,
  AgentProvider,
  AgentStepExplanation,
} from '@/lib/agent';
import { Choice } from '@/components/inspection-controls';
import NodeIcon from '@/components/node-icon';
import StudioButton from '@/components/studio-button';
import './agent-workbench.css';

type Attachment = { id: string; file: File; url: string };
type Pending = 'load' | 'generate' | 'apply' | null;
type Target = 'new' | 'current';

const providerNames: Record<AgentProvider, string> = {
  openai: 'OpenAI',
  gemini: 'Google Gemini',
};
const examples: { method: Method; label: string; prompt: string }[] = [
  {
    method: 'patchcore',
    label: '表面異常',
    prompt:
      '我只有正常工件圖片，想檢查表面的刮傷與污漬。請建立正常樣本訓練、驗證校準與異常檢測流程。',
  },
  {
    method: 'classifier',
    label: '影像分類',
    prompt:
      '我有正常、刮傷、污漬三種類別的標註圖片，想判斷每張圖片屬於哪一類。刮傷可能很細微，請先以不擴增資料的流程建立基準並說明原因。',
  },
  {
    method: 'detector',
    label: '物件偵測',
    prompt:
      '我要框出圖片中的螺絲，檢查每張圖片是否剛好有四顆，並直接顯示檢測框。請評估擴增是否會改變數量或位置關係，不適合就不要加入。',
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
}: {
  project: Project | null;
  disabled: boolean;
  onApply: (plan: AgentPlan, target: Target, name: string) => Promise<void>;
}) {
  const [config, setConfig] = useState<AgentConfig | null>(null);
  const [prompt, setPrompt] = useState('');
  const [method, setMethod] = useState<Method | 'auto'>('auto');
  const [attachments, setAttachments] = useState<Attachment[]>([]);
  const attachmentsRef = useRef<Attachment[]>([]);
  const fileInput = useRef<HTMLInputElement>(null);
  const [plan, setPlan] = useState<AgentPlan | null>(null);
  const [answers, setAnswers] = useState<Record<string, string>>({});
  const [planInput, setPlanInput] = useState<string | null>(null);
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
  const inputSignature = JSON.stringify([
    prompt.trim(),
    method,
    attachments.map((item) => item.id),
  ]);
  const hasAnswers = Object.values(answers).some((answer) => answer.trim());
  const planStale = !!plan && (planInput !== inputSignature || hasAnswers);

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
    attachmentsRef.current = attachments;
  }, [attachments]);
  useEffect(
    () => () => {
      for (const item of attachmentsRef.current) URL.revokeObjectURL(item.url);
    },
    [],
  );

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
      next.push({
        id: crypto.randomUUID(),
        file,
        url: URL.createObjectURL(file),
      });
    }
    setAttachments(next);
    setError(problems.join('；'));
  }
  function removeReference(id: string) {
    const image = attachments.find((item) => item.id === id);
    if (image) URL.revokeObjectURL(image.url);
    setAttachments(attachments.filter((item) => item.id !== id));
  }
  async function generate(event: React.SyntheticEvent<HTMLFormElement>) {
    event.preventDefault();
    if (
      (!prompt.trim() && !attachments.length && !hasAnswers) ||
      !configured ||
      !lock('generate')
    )
      return;
    setError('');
    setApplyError('');
    setApplied('');
    try {
      const body = new FormData();
      body.append('prompt', prompt.trim());
      body.append('method', method);
      body.append('expected_provider', 'gemini');
      if (config) body.append('expected_model', config.model);
      if (plan) body.append('previous_plan_id', plan.id);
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
      const next = await api<AgentPlan>('/agent/plans', 'POST', body);
      setPlan(next);
      setAnswers({});
      setPlanInput(inputSignature);
      setName(next.project_name);
    } catch (reason) {
      setError(errorMessage(reason));
    } finally {
      unlock();
    }
  }
  function reset() {
    if (busy) return;
    setPlan(null);
    setAnswers({});
    setPlanInput(null);
    setPrompt('');
    setMethod('auto');
    setName('');
    setTarget('new');
    setError('');
    setApplyError('');
    setApplied('');
    for (const item of attachments) URL.revokeObjectURL(item.url);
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
    } catch (reason) {
      setApplyError(errorMessage(reason));
    } finally {
      unlock();
    }
  }

  return (
    <section className="agent-workbench" aria-label="Agent 流程助理">
      <header className="agent-heading">
        <div>
          <h1>
            <Bot size={23} />
            Agent
          </h1>
        </div>
        <StudioButton
          className="secondary"
          type="button"
          disabled={busy}
          onClick={reset}
        >
          <RefreshCw size={15} />
          新的需求
        </StudioButton>
      </header>
      <div className="agent-layout">
        <div className="agent-input-column">
          <form
            className="agent-request"
            onSubmit={(event) => void generate(event)}
          >
            <div className="agent-section-heading">
              <h2>{plan ? '調整需求' : '你想檢查什麼？'}</h2>
              {plan && <span>延續目前建議</span>}
            </div>
            <label className="agent-prompt-label" htmlFor="agent-prompt">
              <span className="sr-only">檢測需求</span>
              <textarea
                id="agent-prompt"
                value={prompt}
                onChange={(event) => setPrompt(event.target.value)}
                placeholder={
                  plan
                    ? '描述想調整的節點、前處理或判定方式…'
                    : '例如：我只有正常圖片，想檢查金屬表面的刮傷與污漬…'
                }
                rows={6}
                maxLength={4000}
                disabled={busy}
              />
            </label>
            {!plan && (
              <div className="agent-examples" aria-label="需求範例">
                {examples.map((example) => (
                  <StudioButton
                    key={example.method}
                    className="secondary"
                    type="button"
                    disabled={busy}
                    onClick={() => {
                      setPrompt(example.prompt);
                      setMethod(example.method);
                    }}
                  >
                    <Sparkles size={13} />
                    {example.label}
                  </StudioButton>
                ))}
              </div>
            )}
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
            <div className="agent-reference-heading">
              <span>
                參考圖片 <small>{attachments.length} / 4</small>
              </span>
              <StudioButton
                className="text-button"
                type="button"
                disabled={busy || attachments.length >= 4}
                title="PNG、JPEG、WebP，每張最多 8 MB"
                onClick={() => fileInput.current?.click()}
              >
                <ImagePlus size={16} />
                加入圖片
              </StudioButton>
            </div>
            <input
              ref={fileInput}
              type="file"
              accept="image/png,image/jpeg,image/webp"
              multiple
              hidden
              aria-label="上傳 Agent 參考圖片"
              onChange={(event) => uploadReferences(event.target.files)}
            />
            {attachments.length > 0 && (
              <div className="agent-references">
                {attachments.map((item) => (
                  <figure key={item.id}>
                    {/* eslint-disable-next-line next/no-img-element -- Local reference object URLs do not use an image optimizer. */}
                    <img src={item.url} alt={`參考圖片：${item.file.name}`} />
                    <figcaption title={item.file.name}>
                      {item.file.name}
                    </figcaption>
                    <StudioButton
                      className="secondary"
                      type="button"
                      aria-label={`移除參考圖片 ${item.file.name}`}
                      disabled={busy}
                      onClick={() => removeReference(item.id)}
                    >
                      <X size={14} />
                    </StudioButton>
                  </figure>
                ))}
              </div>
            )}
            {error && (
              <div className="agent-error" role="alert">
                <AlertCircle size={16} />
                <span>{error}</span>
              </div>
            )}
            {!configured && !busy && (
              <p className="agent-muted">服務尚未就緒，請聯絡系統管理員。</p>
            )}
            <StudioButton
              className="primary agent-generate"
              type="submit"
              disabled={
                busy ||
                !configured ||
                (!prompt.trim() && !attachments.length && !hasAnswers)
              }
              busy={pending === 'generate'}
            >
              <Send size={16} />
              {plan ? '更新建議流程' : '產生流程建議'}
            </StudioButton>
          </form>
        </div>
        <div className="agent-result-column" aria-busy={pending === 'generate'}>
          {pending === 'generate' && (
            <output className="agent-generating">
              <div className="agent-loading-bar" />
              <span>正在分析需求並建立流程…</span>
            </output>
          )}
          {!plan ? (
            <div className="agent-empty">
              <Bot size={38} />
              <h2>從需求到流程</h2>
              <p>加入描述或參考圖片，預覽訓練與檢測所需的節點。</p>
              <div>
                <span>分析需求</span>
                <ArrowRight size={15} />
                <span>預覽流程</span>
                <ArrowRight size={15} />
                <span>套用專案</span>
              </div>
            </div>
          ) : (
            <>
              <div className="agent-plan-summary">
                <div className="agent-section-heading">
                  <h2>{plan.project_name}</h2>
                  <span>
                    {methods.find((item) => item.value === plan.method)?.label}
                  </span>
                </div>
                <p>{plan.summary}</p>
                <small>
                  {providerNames[plan.provider]}
                  {plan.image_count ? ` · ${plan.image_count} 張參考圖片` : ''}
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
              {!!plan.questions?.length && (
                <form
                  className="agent-plan-details agent-questions"
                  onSubmit={(event) => void generate(event)}
                >
                  <h3>先確認幾個檢測條件</h3>
                  <p>
                    請選擇符合實際情況的答案，或補充說明。回答後，我會重新評估流程與資料擴增；你也可以先套用目前不含擴增的流程。
                  </p>
                  {plan.questions.map((question) => (
                    <fieldset key={`${plan.id}-${question.id}`} disabled={busy}>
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
                    busy={pending === 'generate'}
                  >
                    <Send size={15} /> 送出回答並更新流程
                  </StudioButton>
                </form>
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
                    需求、參考圖片或回答已變更，請更新建議流程後再套用。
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
                  {actualTarget === 'new' ? '建立專案並套用' : '替換並套用流程'}
                </StudioButton>
              </div>
            </>
          )}
        </div>
      </div>
    </section>
  );
}
