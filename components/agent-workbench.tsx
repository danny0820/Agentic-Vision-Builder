'use client';

import {
  useEffect,
  useId,
  useLayoutEffect,
  useRef,
  useState,
  type ReactNode,
  type SyntheticEvent,
} from 'react';
import {
  ArrowDown,
  ArrowRight,
  Bot,
  ChevronDown,
  CircleAlert,
  Eye,
  EyeOff,
  ImagePlus,
  KeyRound,
  LoaderCircle,
  Plus,
  Send,
  Sparkles,
  Square,
  X,
} from 'lucide-react';
import type { Job, Project } from '@/lib/inspection';
import type { RealtimeSession } from '@/lib/custom-flow';
import type { RunSnapshot } from '@/lib/agent-run';
import { HANDOFF_TARGETS } from '@/lib/agent-bridge';
import {
  MISSING_KEY_TEXT,
  PAUSING_TEXT,
  STOPPING_TEXT,
  projectActivities,
  runActivity,
  runControl,
  type Activity,
} from '@/lib/agent-activity';
import AgentActivity from '@/components/agent-activity';
import AgentRunTimeline, {
  AgentRunPlaceholder,
} from '@/components/agent-run-timeline';
import LensEmblem from '@/components/lens-emblem';
import StudioButton from '@/components/studio-button';
import {
  useAgentConversation,
  type SentImage,
} from '@/components/agent-conversation-provider';
import './agent-workbench.css';
import './agent-fullscreen.css';

type Example = { label: string; title: string; prompt: string };
const ask = (label: string, title: string, prompt = title): Example => ({
  label,
  title,
  prompt,
});

// Starters show what Gemini can operate, not only what it can explain.
const examples: Example[] = [
  ask(
    '建',
    '幫我建立 PatchCore 外觀檢測流程並說明每個節點',
    '幫我建立 PatchCore 外觀檢測的訓練與檢測流程，逐一放上節點並說明每個節點的作用；需要保存或開始訓練時，請指給我看要按哪裡。',
  ),
  ask(
    '測',
    '用最新版本檢測測試集並解讀誤判',
    '用最新的檢測版本檢測測試集，完成後分析結果，找出誤判的圖片並說明可能原因與改善方式。',
  ),
  ask(
    '用',
    '幫我在應用流程加入計數與越線判定',
    '幫我在應用流程加入物件追蹤、計數與越線判定節點並完成連線，設定好參數後檢查流程是否有問題。',
  ),
  ask(
    '查',
    '檢查目前專案還缺哪些步驟',
    '檢查目前專案的資料、版本與工作狀態，告訴我距離可以開始檢測還缺哪些步驟，並帶我到需要操作的地方。',
  ),
  ask(
    '調',
    '依資料量建議並填好訓練參數',
    '依照目前的訓練資料量建議合適的訓練參數並幫我填好，說明每個參數的影響，最後指出開始訓練的按鈕。',
  ),
  ask(
    '標',
    '帶我開始標註資料',
    '帶我到資料標註頁，開啟第一張還沒標註的圖片，並說明怎麼框選物件與保存。',
  ),
];
// The floating window offers help for the page you are working on.
const pageExamples: Record<string, Example[]> = {
  models: [
    ask(
      '建',
      '在訓練流程加入 CLAHE 對比增強',
      '幫我在目前的訓練流程加入 CLAHE 局部對比增強，設定合適參數並驗證流程。',
    ),
    ask(
      '調',
      '幫我設定訓練參數',
      '依目前的資料量幫我填好訓練參數，並指出開始訓練的按鈕。',
    ),
    ask(
      '問',
      '這個流程每個節點在做什麼？',
      '說明目前流程中每個節點的作用，並在畫面上逐一指給我看。',
    ),
  ],
  application: [
    ask(
      '建',
      '加入計數與越線判定',
      '幫我在應用流程加入物件追蹤、計數與越線判定節點並完成連線，最後檢查流程。',
    ),
    ask(
      '查',
      '檢查目前的應用流程',
      '檢查目前應用流程的接線與參數有沒有問題，有問題請直接修正草稿。',
    ),
    ask('問', '怎麼建立並測試自訂 Python 節點？'),
  ],
  realtime: [
    ask(
      '測',
      '用影片測試應用流程並解讀',
      '用目前專案的應用流程和影片做一次測試，完成後解讀計數與判定結果。',
    ),
    ask('問', '右側的節點指標和產品清單代表什麼？'),
  ],
  label: [
    ask(
      '標',
      '開啟下一張待標註圖片',
      '幫我開啟下一張還沒標註的圖片，並說明接下來怎麼標註。',
    ),
    ask('問', '標註完要怎麼拿去訓練模型？'),
  ],
};

function RequestBubble({
  message,
  images,
  attachments = 0,
  allowImages = false,
}: {
  message: string;
  images?: SentImage[];
  attachments?: number;
  allowImages?: boolean;
}) {
  const hiddenImages = images?.length ? 0 : attachments;
  return (
    <article className="agent-chat-message user">
      <span className="agent-chat-speaker">你</span>
      <p>{message || '請參考這些圖片。'}</p>
      {!!images?.length && (
        <div className="agent-message-images">
          {images.map((image) => (
            <figure key={image.url}>
              {/* eslint-disable-next-line next/no-img-element -- Local attachment previews use object URLs. */}
              <img src={image.url} alt={`參考圖片：${image.name}`} />
              <figcaption>{image.name}</figcaption>
            </figure>
          ))}
        </div>
      )}
      {(hiddenImages > 0 || allowImages) && (
        <span className="agent-request-meta">
          {hiddenImages > 0 && (
            <span>
              <ImagePlus size={12} aria-hidden />
              附上 {hiddenImages} 張參考圖片
            </span>
          )}
          {allowImages && (
            <span>
              <Eye size={12} aria-hidden />
              允許查看圖片
            </span>
          )}
        </span>
      )}
    </article>
  );
}

// Placeholder while the conversation's history loads, so a reload does not
// flash the welcome screen and starters before the history replaces them.
function HistorySkeleton() {
  return (
    <output className="agent-history-skeleton">
      <span className="sr-only">正在載入先前的對話…</span>
      <span className="agent-skeleton-bubble" aria-hidden />
      <span className="agent-skeleton-card" aria-hidden>
        <span />
        <span />
        <span />
      </span>
    </output>
  );
}

// What the composer says while a run owns the conversation.
function composerHint(
  run: RunSnapshot | null,
  control: 'cancel' | 'pause' | null,
) {
  if (!run) return '';
  if (control === 'cancel') return STOPPING_TEXT;
  if (control === 'pause') return PAUSING_TEXT;
  if (run.status === 'paused') return '任務已暫停，可按「繼續」或「停止」';
  const pending = run.pending;
  if (pending?.kind === 'question') return '請在上方回答 J.A.R.V.I.S. 的問題';
  if (pending?.kind === 'handoff') {
    const spec: { label: string } | undefined = HANDOFF_TARGETS[pending.target];
    return `等你完成「${spec?.label ?? '交棒的操作'}」，或按略過`;
  }
  if (pending?.kind === 'job')
    return `J.A.R.V.I.S. 正在等待${pending.label}完成…`;
  return 'J.A.R.V.I.S. 正在操作，可隨時按停止';
}

type AgentWorkbenchProps = {
  project: Project | null;
  variant?: 'full' | 'compact';
  // The page you are working on ('models', 'application', 'realtime',
  // 'label', ...); picks the compact window's starter suggestions.
  page?: string;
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
};

export default function AgentWorkbench({
  project,
  variant = 'full',
  page,
  job,
  realtimeSession,
  workspaceActivity,
  panels,
  activePanel = null,
  onPanelChange,
}: AgentWorkbenchProps) {
  const {
    agentRun,
    loadingConfig,
    configured,
    missingKey,
    configError,
    retryConfig,
    prompt,
    setPrompt,
    attachments,
    allowImages,
    setAllowImages,
    error,
    busy,
    live,
    outgoing,
    imagesFor,
    uploadReferences,
    removeReference,
    generate: send,
    retry,
    canRetry,
    markRunSeen,
    stop,
    reset,
  } = useAgentConversation();
  const compact = variant === 'compact';
  const runs = agentRun.runs;
  const latest = agentRun.run;
  // A stop or pause you asked for, still waiting for Gemini's current call.
  const control = runControl(latest, {
    stopping: agentRun.stopping,
    pausing: agentRun.pausing,
  });
  const stopping = control === 'cancel';
  const hint = live ? composerHint(latest, control) : '';
  const composerError = error || agentRun.error;
  const compactExamples = [...(pageExamples[page ?? ''] ?? []), examples[3]];
  const shell = useRef<HTMLElement>(null);
  const composer = useRef<HTMLTextAreaElement>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  const chatLog = useRef<HTMLDivElement>(null);
  const panelHeaders = useRef(new Map<string, HTMLElement>());
  const previousPanel = useRef<string | null>(null);
  // Follow new steps only while you stay at the bottom of the conversation.
  const pinned = useRef(true);
  const scrolled = useRef(false);
  // The stop button was pressed from the keyboard or a screen reader.
  const refocusOnEnd = useRef(false);
  const [behind, setBehind] = useState(false);
  const toolsId = useId();
  const status = runActivity({
    run: latest,
    starting: agentRun.starting,
    configured,
    loadingConfig,
    error: agentRun.error,
    control,
    missingKey,
  });
  const workActivities = projectActivities({
    projectId: project?.id,
    method: project?.method,
    job,
    session: realtimeSession,
  });
  const empty = !runs.length && !outgoing;
  // The conversation's history is still on its way: no welcome screen yet.
  const loadingHistory = empty && agentRun.loading;
  // The latest run has ended while this conversation is on screen.
  const settledRunId = latest && !live ? latest.id : null;
  // Changes that add visible content to the latest run.
  const progressKey = [
    runs.length,
    agentRun.starting ? 'starting' : '',
    latest?.id,
    latest?.status,
    latest?.steps.length,
    latest?.steps.at(-1)?.status,
    latest?.pending?.step_id,
    latest?.thoughts.length,
    latest?.thinking?.call,
    latest?.final ? 'final' : '',
  ].join('|');
  const thinking =
    agentRun.starting ||
    (live && latest?.status !== 'awaiting_user' && latest?.status !== 'paused');

  // The control you pressed (a starter, a suggestion, the send button) is
  // disabled or removed while Gemini works, so keyboard focus moves to the
  // composer instead of falling to <body>. Pointer clicks leave focus alone,
  // so touch keyboards do not pop up.
  function keepKeyboardFocus() {
    const active = document.activeElement;
    const field = composer.current;
    if (!field || active === field || !(active instanceof HTMLElement)) return;
    if (!shell.current?.contains(active) || !active.matches(':focus-visible'))
      return;
    field.focus({ preventScroll: true });
  }

  function beforeSend() {
    if (variant === 'full') onPanelChange?.(null);
    pinned.current = true;
    setBehind(false);
    keepKeyboardFocus();
  }

  function generate(event?: SyntheticEvent<HTMLFormElement>, message?: string) {
    beforeSend();
    return send(event, message);
  }

  function retryRun(run: RunSnapshot) {
    beforeSend();
    return retry(run);
  }

  function scrollToLatest(instant = false) {
    const log = chatLog.current;
    if (!log) return;
    log.scrollTo({
      top: log.scrollHeight,
      behavior:
        instant || window.matchMedia('(prefers-reduced-motion: reduce)').matches
          ? 'instant'
          : 'smooth',
    });
  }

  useEffect(() => {
    const log = chatLog.current;
    if (!log) return;
    // Scrolling up to read stops the follow; returning to the bottom resumes.
    const release = () => {
      pinned.current = false;
    };
    const onScroll = () => {
      const near = log.scrollHeight - log.scrollTop - log.clientHeight < 96;
      if (near) pinned.current = true;
      setBehind(!near && !pinned.current);
    };
    const onWheel = (event: WheelEvent) => {
      if (event.deltaY < 0) release();
    };
    // Only the scrollbar itself; clicks on content keep following.
    const onPointerDown = (event: PointerEvent) => {
      if (event.target === log) release();
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (['ArrowUp', 'PageUp', 'Home'].includes(event.key)) release();
    };
    log.addEventListener('scroll', onScroll, { passive: true });
    log.addEventListener('wheel', onWheel, { passive: true });
    log.addEventListener('touchmove', release, { passive: true });
    log.addEventListener('pointerdown', onPointerDown);
    log.addEventListener('keydown', onKeyDown);
    return () => {
      log.removeEventListener('scroll', onScroll);
      log.removeEventListener('wheel', onWheel);
      log.removeEventListener('touchmove', release);
      log.removeEventListener('pointerdown', onPointerDown);
      log.removeEventListener('keydown', onKeyDown);
    };
  }, []);

  useEffect(() => {
    // An open tool owns the scroll position until you close it.
    if (activePanel) return;
    const log = chatLog.current;
    if (!log) return;
    if (empty) {
      // Whatever conversation appears next (a reload's history, another
      // project's) opens at its end without scrolling through it.
      scrolled.current = false;
      log.scrollTop = 0;
      return;
    }
    const first = !scrolled.current;
    scrolled.current = true;
    if (first) pinned.current = true;
    if (pinned.current) scrollToLatest(first);
  }, [progressKey, empty, activePanel]);

  // The outcome is on screen now, so the minimized launcher does not
  // announce it again.
  useEffect(() => {
    if (settledRunId) markRunSeen(settledRunId);
  }, [settledRunId, markRunSeen]);

  // A stopped run turns the stop button into the (usually disabled) send
  // button; keep keyboard focus in the composer instead of losing it.
  useLayoutEffect(() => {
    if (live || !refocusOnEnd.current) return;
    refocusOnEnd.current = false;
    const active = document.activeElement;
    if (active && active !== document.body && !shell.current?.contains(active))
      return;
    composer.current?.focus({ preventScroll: true });
  }, [live]);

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

  const placeholder = agentRun.starting
    ? '正在啟動 J.A.R.V.I.S.…'
    : hint
      ? hint
      : loadingConfig
        ? '連線中…'
        : !configured
          ? missingKey
            ? '尚未設定 Gemini API 金鑰，暫時無法對話'
            : 'J.A.R.V.I.S. 尚未連線'
          : runs.length
            ? '繼續交代下一件事…'
            : panels
              ? '描述你想檢測什麼，或請我直接幫你操作…'
              : '問這一頁怎麼操作，或請我幫你完成…';

  return (
    <section
      ref={shell}
      className={`agent-workbench agent-chat-shell${compact ? ' agent-compact' : panels ? ' agent-fullscreen' : ''}`}
      aria-label="JARVIS對話"
      data-agent-ui=""
    >
      <header className="agent-heading">
        <div className="agent-identity">
          <span className="agent-avatar">
            <Bot size={25} aria-hidden />
          </span>
          <h1>J.A.R.V.I.S.</h1>
          <span
            className="agent-status"
            data-tone={status.tone}
            title={status.detail}
          >
            {status.tone === 'working' ? (
              <LoaderCircle
                size={13}
                className="agent-activity-spinner"
                aria-hidden
              />
            ) : (
              <i aria-hidden />
            )}
            {status.label}
          </span>
        </div>
        <div className="agent-header-actions">
          <StudioButton
            className="secondary"
            type="button"
            disabled={busy || (!runs.length && !prompt)}
            title={busy ? '請等目前的任務結束，或先按停止' : '開始新的對話'}
            onClick={() => {
              reset();
              // This button disables itself; continue in the composer.
              composer.current?.focus({ preventScroll: true });
            }}
          >
            <Plus size={18} />
            新的對話
          </StudioButton>
        </div>
      </header>
      {(workActivities.length > 0 || workspaceActivity) && (
        <div className="agent-work-activities" aria-label="專案執行狀態">
          {workspaceActivity && (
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
          <div className="agent-message-stream">
            {(!panels || (empty && !loadingHistory)) && (
              <article className="agent-chat-message assistant agent-welcome">
                <span className="agent-chat-speaker">J.A.R.V.I.S.</span>
                {panels ? (
                  <>
                    <LensEmblem />
                    <h2>想建立什麼視覺應用？</h2>
                    <p>
                      我會直接在畫面上幫你操作；需要保存或啟動工作時，再請你親手按下。
                    </p>
                  </>
                ) : (
                  <p>
                    嗨！我可以直接幫你操作這個工作站：建立流程、調整參數、執行檢測並解讀結果。
                  </p>
                )}
              </article>
            )}
            {loadingHistory && <HistorySkeleton />}
            {empty && !loadingHistory && (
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
                          key={example.title}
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
            {runs.map((run) => (
              <div className="agent-run-turn" key={run.id}>
                <RequestBubble
                  message={run.goal}
                  images={imagesFor(run)}
                  attachments={run.attachments}
                  allowImages={run.allow_images}
                />
                <article className="agent-chat-message assistant agent-run-message">
                  <AgentRunTimeline
                    run={run}
                    variant={variant}
                    latest={run.id === latest?.id}
                    locked={busy}
                    control={run.id === latest?.id ? control : null}
                    onAnswer={(stepId, answer) =>
                      agentRun.answer(stepId, answer)
                    }
                    onSkipHandoff={(stepId) => agentRun.skipHandoff(stepId)}
                    onRefocus={(anchor, label) =>
                      agentRun.refocus(anchor, label)
                    }
                    onSuggest={(text) => void generate(undefined, text)}
                    onRetry={() => void retryRun(run)}
                    canRetry={canRetry(run)}
                    onResume={() => void agentRun.resume()}
                    onCancel={stop}
                  />
                </article>
              </div>
            ))}
            {outgoing && (
              <div className="agent-run-turn">
                <RequestBubble
                  message={outgoing.message}
                  images={outgoing.images}
                  allowImages={allowImages}
                />
                <article className="agent-chat-message assistant agent-run-message">
                  <AgentRunPlaceholder variant={variant} />
                </article>
              </div>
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
          {/* Stays when the run ends while you read above: the reply lands
              below, out of view. */}
          {behind && !empty && !activePanel && (
            <button
              type="button"
              className="agent-jump-latest"
              onClick={() => {
                pinned.current = true;
                setBehind(false);
                scrollToLatest();
              }}
            >
              <ArrowDown size={14} aria-hidden />
              {live ? '查看最新進度' : latest?.final ? '查看回覆' : '回到最新'}
            </button>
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
            aria-label="上傳給 J.A.R.V.I.S. 的參考圖片"
            onChange={(event) => {
              uploadReferences(event.target.files);
              event.target.value = '';
            }}
          />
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
          {missingKey && (
            <output className="agent-error" data-tone="warning">
              <KeyRound size={16} aria-hidden />
              <span>{MISSING_KEY_TEXT}</span>
            </output>
          )}
          {composerError && (
            <p className="agent-error" role="alert">
              <CircleAlert size={16} />
              <span>{composerError}</span>
              {composerError === configError && (
                <button
                  type="button"
                  className="agent-error-action"
                  onClick={retryConfig}
                >
                  重試
                </button>
              )}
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
              <button
                type="button"
                role="switch"
                aria-checked={allowImages}
                aria-label="允許查看圖片"
                className="agent-image-permission"
                title={
                  allowImages
                    ? 'J.A.R.V.I.S. 可以查看結果圖與標註圖（縮小後傳送，會多用一些 token）'
                    : '允許 J.A.R.V.I.S. 查看結果圖與標註圖，以便解讀誤判或建議標註'
                }
                disabled={busy}
                onClick={() => setAllowImages(!allowImages)}
              >
                {allowImages ? (
                  <Eye size={16} aria-hidden />
                ) : (
                  <EyeOff size={16} aria-hidden />
                )}
                <span className="agent-image-permission-label" aria-hidden>
                  看圖
                </span>
              </button>
            </div>
            <div
              className="agent-composer-field"
              data-thinking={thinking}
              aria-busy={thinking}
            >
              <textarea
                ref={composer}
                id="agent-prompt"
                aria-label="聊天訊息"
                value={prompt}
                onChange={(event) => setPrompt(event.target.value)}
                placeholder={placeholder}
                rows={2}
                maxLength={4000}
                // Read-only rather than disabled, so sending keeps keyboard
                // focus here while Gemini works.
                readOnly={busy}
                aria-disabled={busy || undefined}
                onKeyDown={(event) => {
                  if (
                    event.key === 'Enter' &&
                    !event.shiftKey &&
                    !event.nativeEvent.isComposing
                  ) {
                    event.preventDefault();
                    if (!busy) event.currentTarget.form?.requestSubmit();
                  }
                }}
              />
            </div>
            {live ? (
              <StudioButton
                type="button"
                className="primary agent-generate agent-stop"
                aria-label={stopping ? '正在停止這次任務' : '停止這次任務'}
                // Busy, but still focusable so a keyboard user keeps focus.
                aria-disabled={stopping || undefined}
                title={
                  stopping
                    ? STOPPING_TEXT
                    : '停止這次任務（已完成的草稿變更會保留）'
                }
                onClick={(event) => {
                  if (stopping) return;
                  // Keyboard and screen-reader clicks report no click count.
                  refocusOnEnd.current = event.detail === 0;
                  stop();
                }}
              >
                {stopping ? (
                  <LoaderCircle
                    size={18}
                    className="button-spinner"
                    aria-hidden
                  />
                ) : (
                  <Square size={15} fill="currentColor" />
                )}
              </StudioButton>
            ) : (
              <StudioButton
                type="submit"
                className="primary agent-generate"
                aria-label="送出訊息"
                title="送出訊息"
                busy={agentRun.starting}
                disabled={
                  busy || !configured || (!prompt.trim() && !attachments.length)
                }
              >
                <Send size={22} />
              </StudioButton>
            )}
          </div>
        </form>
      </div>
    </section>
  );
}
