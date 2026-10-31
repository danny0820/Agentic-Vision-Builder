'use client';

import {
  useEffect,
  useId,
  useLayoutEffect,
  useRef,
  useState,
  type CSSProperties,
  type ReactNode,
  type RefObject,
} from 'react';
import {
  ArrowRight,
  ChartColumn,
  Check,
  ChevronDown,
  CircleAlert,
  CircleCheck,
  CircleStop,
  CornerDownRight,
  Cpu,
  Crosshair,
  Eye,
  GraduationCap,
  Hand,
  Hourglass,
  Lightbulb,
  ListChecks,
  LoaderCircle,
  LocateFixed,
  MessageCircleQuestionMark,
  MessageSquareText,
  MousePointerClick,
  Network,
  Pause,
  Play,
  RotateCcw,
  ScanSearch,
  Send,
  SkipForward,
  Sparkles,
  Tags,
  TriangleAlert,
  Video,
  Workflow,
  Wrench,
  X,
  type LucideIcon,
} from 'lucide-react';
import AgentRichText from '@/components/agent-rich-text';
import StudioButton from '@/components/studio-button';
import { HANDOFF_TARGETS } from '@/lib/agent-bridge';
import { useAgentUi } from '@/lib/agent-ui-store';
import {
  PAUSING_TEXT,
  STOPPING_TEXT,
  isTimelineStep,
  isRunLive,
  jobStageLabel,
  runActivity,
  stepStatusLabel,
  stepTone,
  type RunTone,
} from '@/lib/agent-activity';
import type {
  HandoffPending,
  JobPending,
  QuestionPending,
  RunAnalysis,
  RunFinal,
  RunInsight,
  RunProgress,
  RunSnapshot,
  RunStep,
  RunThought,
  RunTodo,
  RunUsage,
} from '@/lib/agent-run';
import './agent-run-timeline.css';

// One Agent run rendered as a live timeline: plan checklist, every operation
// Gemini performed, its reasoning, what it is waiting for and its answer.

type Variant = 'full' | 'compact';

const domainIcons: Record<string, LucideIcon> = {
  meta: ListChecks,
  context: ScanSearch,
  results: ChartColumn,
  compute: Cpu,
  ui: MousePointerClick,
  flow: Workflow,
  training: GraduationCap,
  pipeline: Network,
  label: Tags,
  realtime: Video,
};
const toolIcons: Record<string, LucideIcon> = {
  ask_user: MessageCircleQuestionMark,
  respond: MessageSquareText,
  'ui.handoff': Hand,
  'ui.focus': Crosshair,
  'jobs.wait': Hourglass,
  'results.view_image': Eye,
};
const domainLabels: Record<string, string> = {
  meta: '對話',
  context: '專案狀態',
  results: '結果分析',
  compute: '運算',
  ui: '畫面',
  flow: '模型流程',
  training: '訓練與校準',
  pipeline: '應用流程',
  label: '資料標註',
  realtime: '即時檢測',
};
const executorLabels: Record<RunStep['executor'], string> = {
  server: '後端讀取或運算',
  client: '在畫面上操作',
  pause: '等待後續',
};
const riskLabels: Record<RunStep['risk'], string> = {
  R0: '只讀取',
  R1: '只改未保存的草稿或畫面',
  R2: '啟動運算，不保存設定',
};
const thinkingSentences: Record<
  NonNullable<RunSnapshot['thinking']>['phase'],
  string
> = {
  planning: '正在理解你的需求並規劃步驟…',
  deciding: '正在根據結果決定下一步…',
  summarizing: '正在整理回覆…',
};
const finished: readonly RunStep['status'][] = ['done', 'failed', 'skipped'];

function formatSeconds(value: number) {
  const seconds = Math.max(0, value);
  if (seconds < 10) return `${seconds.toFixed(1)} 秒`;
  if (seconds < 60) return `${Math.floor(seconds)} 秒`;
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60)
    return `${minutes} 分 ${String(Math.floor(seconds % 60)).padStart(2, '0')} 秒`;
  return `${Math.floor(minutes / 60)} 時 ${minutes % 60} 分`;
}

function formatTokens(value: number) {
  if (!Number.isFinite(value) || value <= 0) return '0';
  if (value < 1000) return String(Math.round(value));
  if (value < 1e6) return `${(value / 1000).toFixed(value < 1e4 ? 1 : 0)}k`;
  return `${(value / 1e6).toFixed(1)}M`;
}

// Gemini thought summaries usually open with a bold heading line.
function splitThought(text: string) {
  const value = text.trim();
  const heading = /^\*\*([^*\n]{1,120})\*\*[ \t]*(?:\n+|$)/.exec(value);
  if (heading)
    return {
      title: heading[1].trim(),
      body: value.slice(heading[0].length).trim(),
    };
  return { title: '', body: value };
}

// Scalar UI facts become chips; nested values (e.g. ui.follow) are page
// instructions and stay hidden.
function uiFacts(ui: RunStep['ui']) {
  if (!ui) return [];
  return Object.entries(ui)
    .filter(
      ([, value]) =>
        typeof value === 'string' ||
        typeof value === 'boolean' ||
        (typeof value === 'number' && Number.isFinite(value)),
    )
    .slice(0, 6)
    .map(([key, value]) => [key, String(value)] as const);
}

// A clock that only ticks while something is still running.
function useNow(active: boolean) {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!active) return;
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, [active]);
  return now;
}

function Elapsed({
  from,
  to,
  live,
  className = 'agent-run-duration',
}: {
  from: number;
  to: number | null;
  live: boolean;
  className?: string;
}) {
  const ticking = live && to === null;
  const now = useNow(ticking);
  const end = to ?? (ticking ? now / 1000 : null);
  if (end === null || !Number.isFinite(from)) return null;
  const seconds = Math.max(0, end - from);
  return (
    <time
      className={className}
      dateTime={`PT${seconds.toFixed(1)}S`}
      // A ticking clock would be re-read every second by screen readers.
      aria-hidden={ticking || undefined}
    >
      {formatSeconds(seconds)}
    </time>
  );
}

type RunControl = 'cancel' | 'pause' | null;

function runChip(
  run: RunSnapshot,
  control: RunControl,
): { label: string; tone: RunTone } {
  if (isRunLive(run)) {
    // A stop or pause waiting for Gemini's current call reads as such.
    const activity = runActivity({ run, configured: true, control });
    return { label: activity.label, tone: activity.tone };
  }
  switch (run.status) {
    case 'completed':
      return { label: '已完成', tone: 'success' };
    case 'failed':
      return { label: '失敗', tone: 'error' };
    case 'cancelled':
      return { label: '已停止', tone: 'idle' };
    default:
      return { label: '已中斷', tone: 'warning' };
  }
}

function RunHead({
  run,
  live,
  control,
}: {
  run: RunSnapshot;
  live: boolean;
  control: RunControl;
}) {
  const chip = runChip(run, control);
  return (
    <header className="agent-run-head">
      <span className="agent-run-speaker">
        <span className="agent-run-orb" data-tone={chip.tone} aria-hidden />
        J.A.R.V.I.S.
      </span>
      <span
        className="agent-run-state"
        data-tone={chip.tone}
        title={
          control === 'cancel'
            ? STOPPING_TEXT
            : control === 'pause'
              ? PAUSING_TEXT
              : undefined
        }
      >
        {live && chip.tone === 'working' && (
          <LoaderCircle
            size={12}
            className="agent-activity-spinner"
            aria-hidden
          />
        )}
        {chip.label}
      </span>
      <Elapsed
        className="agent-run-clock"
        from={run.created_at}
        to={live ? null : run.updated_at}
        live={live}
      />
    </header>
  );
}

// Plan item state as shown: the item Gemini was on stays unfinished, not in
// progress, once the run ends without completing it (stopped, failed or
// interrupted), and holds still while the run is paused.
function todoState(todo: RunTodo, run: RunSnapshot, live: boolean) {
  if (todo.status !== 'active')
    return todo.status === 'done'
      ? { status: 'done', text: '，已完成' }
      : { status: 'pending', text: '，尚未開始' };
  if (!live) return { status: 'stopped', text: '，未完成' };
  if (run.status === 'paused') return { status: 'paused', text: '，已暫停' };
  return { status: 'active', text: '，進行中' };
}

function PlanChecklist({
  todos,
  run,
  live,
}: {
  todos: RunTodo[];
  run: RunSnapshot;
  live: boolean;
}) {
  const done = todos.filter((todo) => todo.status === 'done').length;
  return (
    <section
      className="agent-run-plan"
      aria-label="J.A.R.V.I.S. 的計畫"
      data-complete={(todos.length > 0 && done === todos.length) || undefined}
    >
      <header>
        <ListChecks size={14} aria-hidden />
        <span className="agent-run-plan-title">計畫</span>
        <span className="agent-run-plan-count">
          {done} / {todos.length}
          <span className="sr-only"> 項已完成</span>
        </span>
        <span className="agent-run-plan-bar" aria-hidden>
          <span
            style={{
              transform: `scaleX(${todos.length ? done / todos.length : 0})`,
            }}
          />
        </span>
      </header>
      <ol className="agent-run-todos">
        {todos.map((todo, index) => {
          const state = todoState(todo, run, live);
          return (
            <li key={`${index}:${todo.text}`} data-status={state.status}>
              <span className="agent-run-todo-mark" aria-hidden>
                {todo.status === 'done' && (
                  <svg viewBox="0 0 16 16">
                    <path d="M4.3 8.4l2.4 2.4 5-5.3" pathLength={1} />
                  </svg>
                )}
              </span>
              <span className="agent-run-todo-text">{todo.text}</span>
              <span className="sr-only">{state.text}</span>
            </li>
          );
        })}
      </ol>
    </section>
  );
}

function StepBadge({ status }: { status: string }) {
  if (status === 'done') return <Check size={9} strokeWidth={3.4} />;
  if (status === 'failed') return <X size={9} strokeWidth={3.4} />;
  if (status === 'skipped' || status === 'stopped')
    return <SkipForward size={8} strokeWidth={3} />;
  return null;
}

function WaitProgress({
  progress,
  job,
}: {
  progress?: RunProgress;
  job: JobPending | null;
}) {
  const total = progress?.total ?? 0;
  const value = progress?.progress ?? 0;
  const ratio =
    total > 0 && Number.isFinite(value)
      ? Math.min(1, Math.max(0, value / total))
      : null;
  const text = [
    job ? job.name || job.label : '',
    total > 0 ? `${value} / ${total}` : '',
    jobStageLabel(progress?.stage),
  ]
    .filter(Boolean)
    .join(' · ');
  return (
    <div className="agent-run-wait">
      <progress
        className="sr-only"
        aria-label={job ? `${job.label}進度` : '工作進度'}
        max={total > 0 ? total : undefined}
        value={total > 0 ? Math.min(value, total) : undefined}
      >
        {text}
      </progress>
      <span className="agent-run-wait-track" aria-hidden>
        <span
          className="agent-run-wait-fill"
          data-indeterminate={ratio === null || undefined}
          style={ratio === null ? undefined : { transform: `scaleX(${ratio})` }}
        />
      </span>
      <span className="agent-run-wait-text" aria-hidden>
        {text || '等待工作開始…'}
      </span>
    </div>
  );
}

function StepRow({
  step,
  run,
  live,
  compact,
  cascade,
  executing,
  onRefocus,
}: {
  step: RunStep;
  run: RunSnapshot;
  live: boolean;
  compact: boolean;
  cascade: number;
  executing: boolean;
  onRefocus: (anchor: string | null, label?: string) => void;
}) {
  const [open, setOpen] = useState(false);
  const detailsId = useId();
  const Icon = toolIcons[step.tool] ?? domainIcons[step.domain] ?? Sparkles;
  const done = finished.includes(step.status);
  // A run that ended mid-step leaves the step unfinished, not running; a
  // paused run holds the step it was working on.
  const stalled = !done && !live;
  const halted =
    run.status === 'paused' &&
    ['running', 'awaiting_client', 'waiting'].includes(step.status);
  // Your stop closes the step that was pending; it was not skipped by choice.
  const stopped =
    step.status === 'skipped' &&
    (run.status === 'cancelled' || step.summary === '已停止');
  const status =
    stalled || stopped ? 'stopped' : halted ? 'paused' : step.status;
  const label = stalled
    ? '未完成'
    : stopped
      ? '已停止'
      : halted
        ? '已暫停'
        : stepStatusLabel(step);
  const tone: RunTone =
    stalled || stopped ? 'idle' : halted ? 'warning' : stepTone(step);
  const job =
    run.pending?.kind === 'job' && run.pending.step_id === step.id
      ? run.pending
      : null;
  const waiting = live && !halted && step.status === 'waiting';
  // The chip already says 已停止; do not repeat it as the result line.
  const result = step.error || (step.summary === label ? '' : step.summary);
  const facts = uiFacts(step.ui);
  return (
    <li
      className="agent-run-step"
      data-status={status}
      data-tone={tone}
      data-recovery={step.recovery || undefined}
      style={cascade ? ({ '--i': cascade } as CSSProperties) : undefined}
    >
      <span className="agent-run-step-icon" aria-hidden>
        <Icon size={compact ? 13 : 15} />
        <span className="agent-run-step-badge">
          <StepBadge status={status} />
        </span>
      </span>
      <button
        type="button"
        className="agent-run-step-main"
        aria-expanded={open}
        aria-controls={detailsId}
        onClick={() => setOpen((value) => !value)}
      >
        <span className="agent-run-step-title">
          <span className="agent-run-step-describe">
            {step.describe || step.title}
          </span>
          {step.recovery && (
            <span
              className="agent-run-fix"
              title="上一步沒有成功，J.A.R.V.I.S. 依錯誤自行調整後完成"
            >
              <Wrench size={10} aria-hidden />
              修正
            </span>
          )}
        </span>
        {step.reason && !compact && (
          <span className="agent-run-step-reason">{step.reason}</span>
        )}
        {result && (
          <span
            className="agent-run-step-result"
            data-error={!!step.error || undefined}
          >
            <CornerDownRight size={12} aria-hidden />
            <span>{result}</span>
          </span>
        )}
      </button>
      <span className="agent-run-step-meta">
        <span className="agent-run-chip" data-tone={tone}>
          {live && tone === 'working' && <i aria-hidden />}
          {label}
        </span>
        <Elapsed
          from={step.started_at}
          to={step.ended_at}
          live={live && !halted}
        />
        {step.anchor && (
          <button
            type="button"
            className="agent-run-locate"
            aria-label={`在畫面上定位：${step.describe || step.title}`}
            title={
              executing
                ? 'J.A.R.V.I.S. 正在操作畫面，完成後即可定位'
                : '在畫面上指出位置'
            }
            disabled={executing}
            // The overlay opens the page that owns the element when needed.
            onClick={() => onRefocus(step.anchor, step.describe || step.title)}
          >
            <LocateFixed size={13} aria-hidden />
            <span>定位</span>
          </button>
        )}
      </span>
      {waiting && <WaitProgress progress={run.progress?.[step.id]} job={job} />}
      <div id={detailsId} className="agent-run-step-details" hidden={!open}>
        <dl>
          {step.reason && (
            <div>
              <dt>理由</dt>
              <dd>{step.reason}</dd>
            </div>
          )}
          {step.summary && (
            <div>
              <dt>結果</dt>
              <dd>{step.summary}</dd>
            </div>
          )}
          {step.error && (
            <div data-error>
              <dt>錯誤</dt>
              <dd>{step.error}</dd>
            </div>
          )}
          <div>
            <dt>操作</dt>
            <dd>
              {step.title}
              <span className="agent-run-step-tags">
                <span>{domainLabels[step.domain] ?? step.domain}</span>
                <span>{executorLabels[step.executor]}</span>
                <span>{riskLabels[step.risk]}</span>
              </span>
            </dd>
          </div>
          {facts.length > 0 && (
            <div>
              <dt>畫面回報</dt>
              <dd className="agent-run-step-facts">
                {facts.map(([key, value]) => (
                  <span key={key}>
                    <code>{key}</code> {value}
                  </span>
                ))}
              </dd>
            </div>
          )}
        </dl>
      </div>
    </li>
  );
}

function ThoughtBody({
  thought,
  stale,
  compact,
}: {
  thought: RunThought;
  stale: boolean;
  compact: boolean;
}) {
  const [expanded, setExpanded] = useState(false);
  const { title, body } = splitThought(thought.text);
  const long = body.length > (compact ? 90 : 220);
  return (
    <div
      className="agent-run-thought-body"
      data-stale={stale || undefined}
      data-expanded={expanded || !long || undefined}
    >
      {title && <strong className="agent-run-thought-title">{title}</strong>}
      {body && (
        <div className="agent-run-thought-text">
          <AgentRichText text={body} />
        </div>
      )}
      {long && (
        <button
          type="button"
          className="agent-run-thought-toggle"
          aria-expanded={expanded}
          onClick={() => setExpanded((value) => !value)}
        >
          {expanded ? '收合' : '展開全文'}
          <ChevronDown size={12} aria-hidden />
        </button>
      )}
    </div>
  );
}

function AnalysisBody({
  analysis,
  stale,
}: {
  analysis: RunAnalysis;
  stale: boolean;
}) {
  const observations = analysis.observations.filter((item) => item.trim());
  return (
    <div className="agent-run-analysis" data-stale={stale || undefined}>
      {observations.length > 0 && (
        <ul className="agent-run-analysis-observations" aria-label="觀察">
          {observations.map((item, index) => (
            <li key={index} style={{ '--i': index } as CSSProperties}>
              {item}
            </li>
          ))}
        </ul>
      )}
      {analysis.decision.trim() && (
        <p className="agent-run-analysis-decision">
          <span>決定</span>
          {analysis.decision}
        </p>
      )}
    </div>
  );
}

function ThoughtPanel({
  run,
  live,
  compact,
}: {
  run: RunSnapshot;
  live: boolean;
  compact: boolean;
}) {
  const thoughts = [...run.thoughts].sort((a, b) => a.call - b.call);
  const thinking = live ? run.thinking : undefined;
  const analysis =
    run.analysis &&
    (run.analysis.observations.some((item) => item.trim()) ||
      run.analysis.decision.trim())
      ? run.analysis
      : null;
  if (!analysis && !thoughts.length && !thinking) return null;
  const latest = thoughts.at(-1);
  return (
    <section
      className="agent-run-thought"
      data-thinking={!!thinking || undefined}
      aria-label="我的判斷"
    >
      <header>
        <span className="agent-run-thought-icon" aria-hidden>
          <Sparkles size={13} />
        </span>
        <span className="agent-run-thought-label">我的判斷</span>
        {thinking ? (
          <span className="agent-run-thinking">
            {thinkingSentences[thinking.phase]}
          </span>
        ) : (
          thoughts.length > 0 && (
            <span className="agent-run-thought-count">
              {`判斷 ${thoughts.length} 次`}
            </span>
          )
        )}
      </header>
      {analysis && <AnalysisBody analysis={analysis} stale={!!thinking} />}
      {!analysis && latest && !compact && (
        <ThoughtBody
          key={latest.call}
          thought={latest}
          stale={!!thinking}
          compact={compact}
        />
      )}
      {thoughts.length > (analysis || compact ? 0 : 1) && (
        <details className="agent-run-thought-history">
          <summary>
            Gemini 思考摘要（{thoughts.length}）
            <ChevronDown size={12} aria-hidden />
          </summary>
          <ol>
            {thoughts.map((thought) => {
              const { title, body } = splitThought(thought.text);
              return (
                <li key={thought.call}>
                  <strong>{title || `第 ${thought.call + 1} 次判斷`}</strong>
                  {body && <AgentRichText text={body} />}
                </li>
              );
            })}
          </ol>
        </details>
      )}
    </section>
  );
}

function errorText(reason: unknown, fallback: string) {
  return reason instanceof Error && reason.message ? reason.message : fallback;
}

// The workbench composer (agent-workbench.tsx).
const COMPOSER_ID = 'agent-prompt';

// Keeps keyboard focus in the conversation around a card (a question, a
// handoff, the paused note). When the card goes away (answered, skipped,
// resumed) while it had focus, focus moves to the composer instead of
// falling to <body>. A card's controls are disabled while its own request
// runs, which already drops focus: hold() remembers the control you used,
// and release() gives focus back to it when the card stays (the request
// failed).
function useCardFocus(card: RefObject<HTMLElement | null>) {
  const used = useRef<HTMLElement | null>(null);
  // Layout cleanup runs while the card is still in the document.
  useLayoutEffect(() => {
    const node = card.current;
    return () => {
      const active = document.activeElement;
      const dropped = !active || active === document.body;
      if (node?.contains(active) || (used.current && dropped))
        document.getElementById(COMPOSER_ID)?.focus({ preventScroll: true });
    };
  }, [card]);
  function hold() {
    const active = document.activeElement;
    used.current =
      active instanceof HTMLElement && card.current?.contains(active)
        ? active
        : null;
  }
  function release() {
    const element = used.current;
    if (!element) return;
    // After the controls are enabled again; a removed card is skipped.
    requestAnimationFrame(() => {
      const active = document.activeElement;
      if (element.isConnected && (!active || active === document.body))
        element.focus({ preventScroll: true });
    });
  }
  return { hold, release };
}

function QuestionCard({
  pending,
  onAnswer,
}: {
  pending: QuestionPending;
  onAnswer: (stepId: string, answer: string) => Promise<void>;
}) {
  const [text, setText] = useState('');
  const [sending, setSending] = useState<string | null>(null);
  const [failure, setFailure] = useState('');
  const card = useRef<HTMLElement>(null);
  const field = useRef<HTMLInputElement>(null);
  const focus = useCardFocus(card);
  // When you are already in the conversation (e.g. the composer after
  // sending), the answer field takes focus; focus on the page stays put.
  useEffect(() => {
    const input = field.current;
    const active = document.activeElement;
    if (!input || !(active instanceof HTMLElement) || active === input) return;
    if (input.closest('[data-agent-ui]')?.contains(active))
      input.focus({ preventScroll: true });
  }, []);
  // An accepted answer resolves the question and removes this card; when it
  // stays, the request failed and the card unlocks for another try.
  const locked = !!sending;
  async function submit(answer: string) {
    const value = answer.trim();
    if (!value || locked) return;
    focus.hold();
    setSending(value);
    setFailure('');
    try {
      await onAnswer(pending.step_id, value);
    } catch (reason) {
      setFailure(errorText(reason, '回答沒有送出，請再試一次'));
    } finally {
      setSending(null);
      focus.release();
    }
  }
  return (
    <section
      ref={card}
      className="agent-run-card agent-run-ask"
      aria-label="J.A.R.V.I.S. 的問題"
    >
      <header>
        <span className="agent-run-card-icon" aria-hidden>
          <MessageCircleQuestionMark size={15} />
        </span>
        <span className="agent-run-card-kicker">J.A.R.V.I.S. 想先確認</span>
      </header>
      <p className="agent-run-ask-question">{pending.question}</p>
      {pending.options.length > 0 && (
        <fieldset className="agent-run-options">
          <legend className="sr-only">選擇回答</legend>
          {pending.options.map((option, index) => (
            <button
              key={option}
              type="button"
              className="agent-run-option"
              style={{ '--i': index } as CSSProperties}
              aria-pressed={sending === option}
              disabled={locked}
              onClick={() => void submit(option)}
            >
              {sending === option && (
                <LoaderCircle
                  size={13}
                  className="agent-activity-spinner"
                  aria-hidden
                />
              )}
              {option}
            </button>
          ))}
        </fieldset>
      )}
      <form
        className="agent-run-ask-other"
        onSubmit={(event) => {
          event.preventDefault();
          void submit(text);
        }}
      >
        <input
          ref={field}
          value={text}
          maxLength={600}
          placeholder={
            pending.options.length ? '或輸入你的回答…' : '輸入你的回答…'
          }
          aria-label={`回答：${pending.question}`}
          disabled={locked}
          onChange={(event) => setText(event.target.value)}
        />
        <button
          type="submit"
          className="agent-run-send"
          aria-label="送出回答"
          title="送出回答"
          disabled={locked || !text.trim()}
        >
          {sending && sending === text.trim() ? (
            <LoaderCircle
              size={14}
              className="agent-activity-spinner"
              aria-hidden
            />
          ) : (
            <Send size={14} aria-hidden />
          )}
        </button>
      </form>
      {failure && (
        <p className="agent-run-card-error" role="alert">
          {failure}
        </p>
      )}
    </section>
  );
}

function HandoffCard({
  pending,
  onSkip,
  onRefocus,
}: {
  pending: HandoffPending;
  onSkip: (stepId: string) => Promise<void>;
  onRefocus: (anchor: string | null, label?: string) => void;
}) {
  const [skipping, setSkipping] = useState(false);
  const [failure, setFailure] = useState('');
  const card = useRef<HTMLElement>(null);
  const focus = useCardFocus(card);
  // Targets come from the server; an unknown one still renders a usable card.
  const spec: { label: string } | undefined = HANDOFF_TARGETS[pending.target];
  const label = spec?.label ?? '完成這個操作';
  // Skipping resolves the handoff and removes this card.
  async function skip() {
    if (skipping) return;
    focus.hold();
    setSkipping(true);
    setFailure('');
    try {
      await onSkip(pending.step_id);
    } catch (reason) {
      setFailure(errorText(reason, '沒有略過成功，請再試一次'));
    } finally {
      setSkipping(false);
      focus.release();
    }
  }
  return (
    <section
      ref={card}
      className="agent-run-card agent-run-handoff"
      aria-label={`等你：${label}`}
    >
      <header>
        <span className="agent-run-card-icon" aria-hidden>
          <Hand size={15} />
        </span>
        <span className="agent-run-card-kicker">換你操作</span>
      </header>
      <p className="agent-run-handoff-title">等你：{label}</p>
      <p className="agent-run-handoff-message">{pending.message}</p>
      {/* Same sentence as the callout beside the spotlighted button. */}
      <p className="agent-run-handoff-hint">
        這一步會保存資料或啟動工作，所以由你親自按下；你按下後，J.A.R.V.I.S.
        會自動接著做。
      </p>
      <div className="agent-run-card-actions">
        <StudioButton
          type="button"
          className="primary"
          title={`帶你到「${label}」`}
          disabled={skipping}
          // Re-prepares the target (page, section, prefill) and spotlights it.
          onClick={() => onRefocus(pending.anchor, label)}
        >
          <LocateFixed size={15} aria-hidden />
          前往
        </StudioButton>
        <StudioButton
          type="button"
          className="text-button"
          busy={skipping}
          onClick={() => void skip()}
        >
          <SkipForward size={15} aria-hidden />
          略過
        </StudioButton>
      </div>
      {failure && (
        <p className="agent-run-card-error" role="alert">
          {failure}
        </p>
      )}
    </section>
  );
}

function PausedNote({
  run,
  onResume,
  onCancel,
}: {
  run: RunSnapshot;
  onResume?: () => void;
  onCancel?: () => void;
}) {
  const timeout = run.pause?.reason === 'client_timeout';
  const note = useRef<HTMLDivElement>(null);
  useCardFocus(note);
  return (
    <div ref={note} className="agent-run-paused">
      <Pause size={15} aria-hidden />
      <output>
        {timeout
          ? '畫面連線中斷，按「繼續」重新執行這一步。'
          : '已暫停。你可以先操作畫面，準備好再按「繼續」。'}
      </output>
      <span className="agent-run-paused-actions">
        {onResume && (
          <StudioButton type="button" className="secondary" onClick={onResume}>
            <Play size={14} aria-hidden />
            繼續
          </StudioButton>
        )}
        {onCancel && (
          <StudioButton
            type="button"
            className="text-button"
            onClick={onCancel}
          >
            停止
          </StudioButton>
        )}
      </span>
    </div>
  );
}

function InsightCard({ insight }: { insight: RunInsight }) {
  const stages: {
    key: string;
    label: string;
    icon: LucideIcon;
    content: ReactNode;
  }[] = [];
  const observations = insight.observations.filter((item) => item.trim());
  if (observations.length)
    stages.push({
      key: 'observe',
      label: '觀察',
      icon: Eye,
      content: (
        <ul>
          {observations.map((item, index) => (
            <li key={index}>{item}</li>
          ))}
        </ul>
      ),
    });
  if (insight.inference.trim())
    stages.push({
      key: 'infer',
      label: '推論',
      icon: Lightbulb,
      content: <p>{insight.inference}</p>,
    });
  if (insight.decision.trim())
    stages.push({
      key: 'decide',
      label: '決定',
      icon: CircleCheck,
      content: <p>{insight.decision}</p>,
    });
  if (!stages.length) return null;
  return (
    <section className="agent-run-insight" aria-label="判斷依據">
      <header>
        <Lightbulb size={14} aria-hidden />
        判斷依據
        <span>觀察 → 推論 → 決定</span>
      </header>
      <ol className="agent-run-insight-chain" data-count={stages.length}>
        {stages.map(({ key, label, icon: Icon, content }, index) => (
          <li
            key={key}
            data-stage={key}
            style={{ '--i': index } as CSSProperties}
          >
            <span className="agent-run-insight-label">
              <Icon size={12} aria-hidden />
              {label}
            </span>
            {content}
          </li>
        ))}
      </ol>
    </section>
  );
}

function FinalBlock({
  final,
  latest,
  locked,
  onSuggest,
}: {
  final: RunFinal;
  latest: boolean;
  locked: boolean;
  onSuggest: (text: string) => void;
}) {
  const suggestions = final.suggestions.filter((item) => item.trim());
  return (
    <div className="agent-run-final">
      <AgentRichText text={final.message} />
      {final.insight && <InsightCard insight={final.insight} />}
      {latest && suggestions.length > 0 && (
        <fieldset className="agent-run-suggestions">
          <legend className="sr-only">建議的下一步</legend>
          {suggestions.map((text, index) => (
            <button
              key={text}
              type="button"
              className="agent-run-suggestion"
              style={{ '--i': index } as CSSProperties}
              disabled={locked}
              title={locked ? '請等目前的任務結束' : `請 J.A.R.V.I.S.：${text}`}
              onClick={() => onSuggest(text)}
            >
              <Sparkles size={12} aria-hidden />
              <span>{text}</span>
              <ArrowRight size={13} aria-hidden />
            </button>
          ))}
        </fieldset>
      )}
    </div>
  );
}

// Client steps that only move the view or the selection, not a draft.
const viewOnlyTools = new Set([
  'flow.select_node',
  'pipeline.select_node',
  'label.open',
  'label.next',
]);

// Whether Gemini changed something on screen that you have not saved yet.
function changedDrafts(run: RunSnapshot) {
  return run.steps.some(
    (step) =>
      step.status === 'done' &&
      step.executor === 'client' &&
      step.risk === 'R1' &&
      step.domain !== 'ui' &&
      !viewOnlyTools.has(step.tool),
  );
}

function Outcome({
  run,
  latest,
  locked,
  canRetry,
  onRetry,
}: {
  run: RunSnapshot;
  latest: boolean;
  locked: boolean;
  // False when the request had reference images this browser no longer has.
  canRetry: boolean;
  onRetry: () => void;
}) {
  if (!['failed', 'cancelled', 'interrupted'].includes(run.status)) return null;
  const completed = run.steps.filter(
    (step) => isTimelineStep(step) && step.status === 'done',
  ).length;
  const retryable = latest && (!!run.goal.trim() || run.attachments > 0);
  const content =
    run.status === 'failed'
      ? {
          tone: 'error',
          icon: CircleAlert,
          title: '這次任務沒有完成',
          text: run.error || 'J.A.R.V.I.S. 執行時發生問題，任務已停止。',
        }
      : run.status === 'interrupted'
        ? {
            tone: 'warning',
            icon: TriangleAlert,
            title: '任務中斷',
            text: run.error || '服務重新啟動，這次任務已中止。',
          }
        : {
            tone: 'idle',
            icon: CircleStop,
            title: '你已停止這次任務',
            text: !completed
              ? '停止前尚未完成任何步驟。'
              : changedDrafts(run)
                ? `停止前已完成 ${completed} 個步驟，未保存的草稿仍保留在畫面上。`
                : `停止前已完成 ${completed} 個步驟。`,
          };
  const Icon = content.icon;
  return (
    <div
      className="agent-run-outcome"
      data-tone={content.tone}
      role={run.status === 'failed' ? 'alert' : undefined}
    >
      <Icon size={16} aria-hidden />
      <div>
        <strong>{content.title}</strong>
        <p>{content.text}</p>
        {retryable && !canRetry && (
          <p className="agent-run-outcome-note">
            {`這次附有 ${run.attachments} 張參考圖片，這個畫面已沒有原檔；請重新附上後再送出。`}
          </p>
        )}
      </div>
      {retryable && (
        <button
          type="button"
          className="agent-run-suggestion agent-run-retry"
          disabled={locked || !canRetry}
          title={canRetry ? undefined : '請重新附上參考圖片後再送出'}
          onClick={onRetry}
        >
          <RotateCcw size={12} aria-hidden />
          重新執行
        </button>
      )}
    </div>
  );
}

function UsageLine({
  usage,
  model,
}: {
  usage: RunUsage;
  model: string | null;
}) {
  const ratio =
    usage.budget > 0 ? Math.min(1, usage.effective / usage.budget) : 0;
  const title = [
    `輸入 ${formatTokens(usage.prompt)}（快取 ${formatTokens(usage.cached)}）`,
    `輸出 ${formatTokens(usage.output)}`,
    `思考 ${formatTokens(usage.thoughts)}`,
    `計入預算 ${formatTokens(usage.effective)} / ${formatTokens(usage.budget)}`,
    model ?? '',
  ]
    .filter(Boolean)
    .join(' · ');
  return (
    <p className="agent-run-usage" title={title}>
      <span>
        Gemini · {usage.calls} 次呼叫 · {formatTokens(usage.effective)} tokens
        {usage.cached > 0 && `（另有 ${formatTokens(usage.cached)} 命中快取）`}
      </span>
      <span
        className="agent-run-usage-meter"
        data-level={ratio > 0.9 ? 'high' : ratio > 0.75 ? 'mid' : undefined}
        aria-hidden
      >
        <span style={{ transform: `scaleX(${ratio})` }} />
      </span>
    </p>
  );
}

// Polite announcement of how the run ended; the timeline itself is not a
// live region because its clocks tick every second. While the run is live
// the operating bar announces each step, so this region stays empty (but
// mounted, so the final text is read). A failure is read by the outcome's
// alert instead.
function Announcer({ run }: { run: RunSnapshot }) {
  const text = isRunLive(run)
    ? ''
    : run.status === 'completed'
      ? 'J.A.R.V.I.S. 已完成這次任務'
      : run.status === 'cancelled'
        ? '已停止這次任務'
        : run.status === 'interrupted'
          ? '任務中斷'
          : '';
  return (
    <p className="sr-only" aria-live="polite" aria-atomic="true">
      {text}
    </p>
  );
}

export type AgentRunTimelineProps = {
  run: RunSnapshot;
  variant?: Variant;
  // Only the latest run offers answers, handoffs and suggestion chips.
  latest?: boolean;
  // Another run is starting or active, so new requests have to wait.
  locked?: boolean;
  // A stop or pause you asked for that waits for Gemini's current call.
  control?: 'cancel' | 'pause' | null;
  onAnswer: (stepId: string, answer: string) => Promise<void>;
  onSkipHandoff: (stepId: string) => Promise<void>;
  onRefocus: (anchor: string | null, label?: string) => void;
  onSuggest: (text: string) => void;
  // 重新執行 sends the request again with its reference images; without it
  // only the text is sent again.
  onRetry?: () => void;
  // False when the request's reference images are no longer available.
  canRetry?: boolean;
  onResume?: () => void;
  onCancel?: () => void;
};

export default function AgentRunTimeline({
  run,
  variant = 'full',
  latest = false,
  locked = false,
  control = null,
  onAnswer,
  onSkipHandoff,
  onRefocus,
  onSuggest,
  onRetry,
  canRetry = true,
  onResume,
  onCancel,
}: AgentRunTimelineProps) {
  const compact = variant === 'compact';
  const live = isRunLive(run);
  // Runs that were already finished when they appeared render calmly; a run
  // watched live keeps its entrance and check animations until it ends.
  const [animate] = useState(live);
  const executing = useAgentUi((state) => !!state.executing);
  const steps = run.steps.filter(isTimelineStep);
  const pending = latest && live ? run.pending : null;
  // Calls Gemini issued together arrive together; cascade them so a burst of
  // parallel work still reads as a sequence.
  const cascades = steps.map((step, index) => {
    let depth = 0;
    for (let previous = index - 1; previous >= 0 && depth < 5; previous -= 1) {
      if (step.started_at - steps[previous].started_at > 1.5) break;
      depth += 1;
    }
    return depth;
  });
  return (
    <section
      className="agent-run"
      data-variant={variant}
      data-status={run.status}
      data-animate={animate || undefined}
      aria-label={`J.A.R.V.I.S. 任務：${run.goal || '參考圖片'}`}
    >
      <RunHead run={run} live={live} control={live ? control : null} />
      {run.todos.length > 0 && (
        <PlanChecklist todos={run.todos} run={run} live={live} />
      )}
      {steps.length > 0 && (
        <ol className="agent-run-steps" aria-label="J.A.R.V.I.S. 的操作步驟">
          {steps.map((step, index) => (
            <StepRow
              key={step.id}
              step={step}
              run={run}
              live={live}
              compact={compact}
              cascade={cascades[index]}
              executing={executing}
              onRefocus={onRefocus}
            />
          ))}
        </ol>
      )}
      <ThoughtPanel run={run} live={live} compact={compact} />
      {pending?.kind === 'question' && (
        <QuestionCard
          key={pending.step_id}
          pending={pending}
          onAnswer={onAnswer}
        />
      )}
      {pending?.kind === 'handoff' && (
        <HandoffCard
          key={pending.step_id}
          pending={pending}
          onSkip={onSkipHandoff}
          onRefocus={onRefocus}
        />
      )}
      {latest && run.status === 'paused' && (
        <PausedNote run={run} onResume={onResume} onCancel={onCancel} />
      )}
      {run.final && (
        <FinalBlock
          final={run.final}
          latest={latest}
          locked={locked}
          onSuggest={onSuggest}
        />
      )}
      <Outcome
        run={run}
        latest={latest}
        locked={locked}
        canRetry={onRetry ? canRetry : run.attachments === 0}
        onRetry={onRetry ?? (() => onSuggest(run.goal))}
      />
      {run.usage.calls > 0 && <UsageLine usage={run.usage} model={run.model} />}
      {latest && <Announcer run={run} />}
    </section>
  );
}

// Shown between sending a request and the run snapshot arriving.
export function AgentRunPlaceholder({
  variant = 'full',
}: {
  variant?: Variant;
}) {
  return (
    <section
      className="agent-run"
      data-variant={variant}
      data-status="starting"
      data-animate
    >
      <header className="agent-run-head">
        <span className="agent-run-speaker">
          <span className="agent-run-orb" data-tone="working" aria-hidden />
          J.A.R.V.I.S.
        </span>
        <span className="agent-run-state" data-tone="working">
          <LoaderCircle
            size={12}
            className="agent-activity-spinner"
            aria-hidden
          />
          啟動中
        </span>
      </header>
      <section
        className="agent-run-thought"
        data-thinking
        aria-label="我的判斷"
      >
        <header>
          <span className="agent-run-thought-icon" aria-hidden>
            <Sparkles size={13} />
          </span>
          <span className="agent-run-thought-label">我的判斷</span>
          <span className="agent-run-thinking">
            正在把你的需求和目前畫面交給 J.A.R.V.I.S.…
          </span>
        </header>
      </section>
    </section>
  );
}
