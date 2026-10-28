'use client';

// Operating overlays shown while a Gemini run drives the workstation:
// the operating bar (what it is doing, progress, tokens, controls), the ghost
// cursor, the spotlight with its handoff callout, and take-over detection.
// Everything is portaled to <body> and only the bar, callout and toast take
// pointer input; rings, dimming and the cursor are click-through.

import {
  useEffect,
  useRef,
  useState,
  useSyncExternalStore,
  type RefObject,
} from 'react';
import { createPortal } from 'react-dom';
import {
  ChevronDown,
  ChevronUp,
  Coins,
  Hand,
  ListChecks,
  LoaderCircle,
  LocateFixed,
  Pause,
  Play,
  Square,
  WifiOff,
} from 'lucide-react';
import { HANDOFF_TARGETS } from '@/lib/agent-bridge';
import type {
  RunProgress,
  RunSnapshot,
  RunStep,
  RunUsage,
} from '@/lib/agent-run';
import { useAgentUi } from '@/lib/agent-ui-store';
import {
  agentAnchorFrame,
  agentVisibility,
  useAgentRunSignals,
  useAgentTopInset,
  visibleAgentAnchor,
  type AgentBox,
} from '@/hooks/use-agent-run';
import { AgentOpCursor } from '@/components/agent-op-cursor';
import { AgentOpSpotlight } from '@/components/agent-op-spotlight';
import './agent-operator.css';

const subscribeNothing = () => () => undefined;

export function AgentOperatingLayer() {
  const client = useSyncExternalStore(
    subscribeNothing,
    () => true,
    () => false,
  );
  if (!client) return null;
  return createPortal(
    <div className="agent-op-layer">
      <OperatingBar />
      <AgentOpSpotlight />
      <AgentOpCursor />
      <TakeoverNotice />
    </div>,
    document.body,
  );
}

export default AgentOperatingLayer;

// ---------------------------------------------------------------------------
// Operating bar

type Tone =
  | 'working'
  | 'attention'
  | 'paused'
  | 'warning'
  | 'success'
  | 'error'
  | 'idle';

type BarView = {
  tone: Tone;
  title: string;
  detail: string;
  // Determinate progress (job waits); null shows the scanning beam.
  progress: number | null;
  // What screen readers hear; job waits leave out the counts, which change
  // every couple of seconds.
  announce: string;
};

// Live facts that only matter while the run is still going.
type LiveFacts = {
  offline: boolean;
  stopping: boolean;
  pausing: boolean;
  // Another tab operates this run.
  remote: boolean;
  // Why the waiting handoff cannot be shown (another project is open).
  blocked: string;
};

const PHASES = {
  planning: ['J.A.R.V.I.S. 正在規劃', '理解你的需求並擬定步驟'],
  deciding: ['J.A.R.V.I.S. 正在判斷', '決定下一步'],
  summarizing: ['J.A.R.V.I.S. 正在整理', '整理結果與下一步建議'],
} as const;

function firstLine(text: string | null | undefined) {
  for (const line of (text ?? '').split('\n')) {
    const clean = line
      .replace(/^[\s>#*-]+/, '')
      .replace(/[*`]/g, '')
      .trim();
    if (clean) return clean;
  }
  return '';
}

function lastRunning(steps: RunStep[]) {
  for (let index = steps.length - 1; index >= 0; index -= 1)
    if (steps[index].status === 'running') return steps[index];
  return null;
}

function jobProgress(progress: RunProgress | undefined) {
  const stage = progress?.stage ? `${progress.stage} · ` : '';
  const done = progress?.progress;
  const total = progress?.total;
  if (typeof done === 'number' && typeof total === 'number' && total > 0)
    return {
      text: `${stage}${Math.round(done)}/${Math.round(total)}`,
      ratio: Math.min(1, Math.max(0, done / total)),
    };
  if (typeof done === 'number' && done >= 0 && done <= 1)
    return { text: `${stage}${Math.round(done * 100)}%`, ratio: done };
  return { text: progress?.stage || '工作進行中', ratio: null };
}

function describeRun(run: RunSnapshot, live: LiveFacts | null): BarView {
  const steps = run.steps;
  const last = steps.length ? steps[steps.length - 1] : null;
  const pending = run.pending;
  const view = (tone: Tone, title: string, detail: string): BarView => ({
    tone,
    title,
    detail,
    progress: null,
    announce: `${title}：${detail}`,
  });
  switch (run.status) {
    case 'completed':
      return view(
        'success',
        '任務完成',
        firstLine(run.final?.message) || `完成 ${steps.length} 個步驟`,
      );
    case 'failed':
      return view('error', '任務失敗', run.error || '執行時發生錯誤');
    case 'cancelled':
      return view('idle', '已停止', '你停止了這次任務');
    case 'interrupted':
      return view('error', '任務中斷', run.error || '服務重新啟動，任務已中止');
    default:
      break;
  }
  // The server applies 停止/暫停 once Gemini's current call returns.
  if (live?.stopping)
    return view('paused', '正在停止…', '等 J.A.R.V.I.S. 這一步回來');
  if (live?.offline)
    return view('warning', '連線中斷', '正在重新連線，J.A.R.V.I.S. 的進度不會遺失');
  if (run.status === 'paused')
    return run.pause?.reason === 'client_timeout'
      ? view('warning', '畫面連線中斷', '畫面連線中斷，按繼續重新執行此步')
      : view('paused', '已暫停', '按「繼續」讓 J.A.R.V.I.S. 從這一步接著做');
  if (live?.pausing) return view('paused', '正在暫停…', '等 J.A.R.V.I.S. 這一步回來');
  if (pending?.kind === 'handoff') {
    if (live?.blocked) return view('attention', '先切回原專案', live.blocked);
    const label = HANDOFF_TARGETS[pending.target]?.label;
    return view(
      'attention',
      '換你操作',
      pending.message ||
        (label ? `請按「${label}」` : '請完成畫面上標示的操作'),
    );
  }
  if (pending?.kind === 'question')
    return view('attention', '等你回答', pending.question);
  if (pending?.kind === 'job' || run.status === 'waiting_job') {
    const job = pending?.kind === 'job' ? pending : null;
    const state = jobProgress(job ? run.progress?.[job.step_id] : undefined);
    const title = `等待${job?.label || '工作'}完成`;
    return {
      tone: 'working',
      title,
      detail: state.text,
      progress: state.ratio,
      announce: title,
    };
  }
  if (pending?.kind === 'client')
    return view(
      'working',
      live?.remote ? 'J.A.R.V.I.S. 正在另一個分頁操作' : 'J.A.R.V.I.S. 正在操作',
      pending.describe,
    );
  if (run.thinking) {
    const phase = run.thinking.phase;
    // A failed step followed by more thinking is visible self-correction.
    if (phase === 'deciding' && last?.status === 'failed')
      return view(
        'working',
        'J.A.R.V.I.S. 正在修正',
        `「${last.describe}」沒有成功，正在換個做法`,
      );
    const [title, fallback] = PHASES[phase];
    return view(
      'working',
      title,
      phase === 'deciding' && last ? `剛完成：${last.describe}` : fallback,
    );
  }
  const running = lastRunning(steps);
  if (running) return view('working', 'J.A.R.V.I.S. 正在操作', running.describe);
  // Between steps: say what just happened, not what was asked.
  if (last?.status === 'failed')
    return view('working', 'J.A.R.V.I.S. 正在修正', `「${last.describe}」沒有成功`);
  if (last)
    return view(
      'working',
      'J.A.R.V.I.S. 正在操作',
      last.summary || `剛完成：${last.describe}`,
    );
  return view('working', 'J.A.R.V.I.S. 正在操作', '準備開始');
}

// Collapsing the bar is a per-viewer preference that survives reloads.
const COLLAPSED_KEY = 'inspectflow:agent-op-collapsed';
const collapsedListeners = new Set<() => void>();

function readCollapsed() {
  try {
    return localStorage.getItem(COLLAPSED_KEY) === 'true';
  } catch {
    return false;
  }
}

function writeCollapsed(collapsed: boolean) {
  try {
    localStorage.setItem(COLLAPSED_KEY, collapsed ? 'true' : 'false');
  } catch {
    // Storage is optional; the toggle still works for this page.
  }
  collapsedListeners.forEach((listener) => listener());
}

function subscribeCollapsed(listener: () => void) {
  collapsedListeners.add(listener);
  return () => {
    collapsedListeners.delete(listener);
  };
}

function formatTokens(value: number) {
  const count = Math.max(0, Math.round(value || 0));
  if (count < 1000) return String(count);
  if (count < 10000) return `${(count / 1000).toFixed(1)}k`;
  return `${Math.round(count / 1000)}k`;
}

// Open dialogs; the bar rises above them (see agent-operator.css).
const DIALOGS =
  '[data-slot="dialog-content"], [data-slot="alert-dialog-content"], [data-slot="sheet-content"]';

const overlaps = (a: AgentBox, b: AgentBox) =>
  a.left < b.right && a.right > b.left && a.top < b.bottom && a.bottom > b.top;

// The bar moves to the bottom edge while the spotlighted element sits
// underneath its top position, so it never hides what Gemini points at. An
// open dialog sends it down too, so it does not cover the dialog's title.
function useBarDock(barRef: RefObject<HTMLElement | null>, top: number) {
  const [dock, setDock] = useState<'top' | 'bottom'>('top');
  useEffect(() => {
    let anchorHit = Number.NEGATIVE_INFINITY;
    const check = () => {
      const bar = barRef.current;
      if (!bar) return;
      const width = bar.offsetWidth;
      const height = bar.offsetHeight;
      const left = (window.innerWidth - width) / 2 - 12;
      const right = left + width + 24;
      const upper = { left, right, top, bottom: top + height + 24 };
      const lower = {
        left,
        right,
        top: window.innerHeight - height - 44,
        bottom: window.innerHeight,
      };
      const anchor = useAgentUi.getState().spotlight?.anchor || null;
      const element = anchor ? visibleAgentAnchor(anchor) : null;
      const target = element
        ? agentVisibility(element, agentAnchorFrame(element), top).box
        : null;
      const now = performance.now();
      const anchorAbove = !!target && overlaps(target, upper);
      if (anchorAbove) anchorHit = now;
      // Linger briefly once the target is gone: the next step often
      // targets the same area.
      const lingering = !anchor && now - anchorHit < 1200;
      const dialogAbove = [...document.querySelectorAll(DIALOGS)].some((item) =>
        overlaps(item.getBoundingClientRect(), upper),
      );
      const anchorBelow = !!target && overlaps(target, lower);
      setDock(
        anchorAbove || lingering || (dialogAbove && !anchorBelow)
          ? 'bottom'
          : 'top',
      );
    };
    let frame = requestAnimationFrame(check);
    const timer = setInterval(check, 300);
    // React to a new target right away instead of on the next tick.
    const unsubscribe = useAgentUi.subscribe((state, previous) => {
      if (state.spotlight?.anchor === previous.spotlight?.anchor) return;
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(check);
    });
    return () => {
      cancelAnimationFrame(frame);
      clearInterval(timer);
      unsubscribe();
    };
  }, [top, barRef]);
  return dock;
}

function OperatingBar() {
  const run = useAgentUi((state) => state.activeRun);
  const controls = useAgentUi((state) => state.controls);
  const follow = useAgentUi((state) => state.follow);
  const setFollow = useAgentUi((state) => state.setFollow);
  const blocked = useAgentUi((state) =>
    state.spotlight?.mode === 'handoff' && state.spotlight.blocked
      ? (state.spotlight.label ?? '')
      : '',
  );
  const { offline, finished, stopping, pausing, remote } = useAgentRunSignals();
  const top = useAgentTopInset();
  const barRef = useRef<HTMLElement>(null);
  const dock = useBarDock(barRef, top);
  const collapsed = useSyncExternalStore(
    subscribeCollapsed,
    readCollapsed,
    () => false,
  );
  // 暫停/停止 show their pending state from the engine until the run has
  // obeyed; resuming has nothing to wait for beyond its request.
  const [resuming, setResuming] = useState(false);

  const shown = run ?? finished;
  if (!shown) return null;
  const live = run !== null;
  const view = describeRun(
    shown,
    live ? { offline, stopping, pausing, remote, blocked } : null,
  );
  const todos = shown.todos;
  const done = todos.filter((item) => item.status === 'done').length;
  const paused = shown.status === 'paused';
  const steps = shown.steps.length;

  async function resume() {
    if (!controls || resuming) return;
    setResuming(true);
    try {
      await controls.resume();
    } finally {
      setResuming(false);
    }
  }

  return (
    <section
      ref={barRef}
      className="agent-op-bar"
      data-tone={view.tone}
      data-dock={dock}
      data-live={live ? 'true' : undefined}
      data-collapsed={collapsed ? 'true' : undefined}
      style={dock === 'top' ? { top: top + 8 } : undefined}
      aria-label="J.A.R.V.I.S. 操作狀態"
    >
      <span className="agent-op-bar-beam" aria-hidden="true">
        {view.progress !== null && (
          <span
            className="agent-op-bar-progress"
            style={{ transform: `scaleX(${view.progress})` }}
          />
        )}
      </span>
      <div className="agent-op-bar-status">
        <span className="agent-op-dot" aria-hidden="true" />
        <div className="agent-op-bar-copy">
          <span className="agent-op-bar-title">
            <strong>
              {live && offline && <WifiOff size={12} aria-hidden="true" />}
              {view.title}
            </strong>
            {steps > 0 && <small>第 {steps} 步</small>}
          </span>
          <span className="agent-op-bar-detail">{view.detail}</span>
        </div>
      </div>
      {!collapsed && (
        <div className="agent-op-bar-meters">
          {todos.length > 0 && (
            <span className="agent-op-meter" data-kind="todo">
              <ListChecks size={13} aria-hidden="true" />
              <span className="agent-op-meter-value">
                <span className="sr-only">待辦進度 </span>
                {done}/{todos.length}
              </span>
              <span className="agent-op-track" aria-hidden="true">
                <span style={{ transform: `scaleX(${done / todos.length})` }} />
              </span>
            </span>
          )}
          <TokenMeter usage={shown.usage} />
        </div>
      )}
      {live && (
        <div className="agent-op-bar-actions">
          {!collapsed && (
            <button
              type="button"
              className="agent-op-button"
              data-variant="toggle"
              aria-pressed={follow}
              aria-label="跟隨畫面"
              title={
                follow
                  ? '跟隨中：J.A.R.V.I.S. 操作時會帶你到對應畫面'
                  : '未跟隨：J.A.R.V.I.S. 在背景操作，不切換你的畫面'
              }
              onClick={() => setFollow(!follow)}
            >
              <LocateFixed size={14} aria-hidden="true" />
              <span>跟隨畫面</span>
            </button>
          )}
          {paused ? (
            <button
              type="button"
              className="agent-op-button"
              data-variant="primary"
              aria-label="繼續"
              disabled={!controls || resuming || stopping}
              aria-busy={resuming || undefined}
              onClick={() => void resume()}
            >
              {resuming ? (
                <LoaderCircle
                  className="agent-op-spin"
                  size={14}
                  aria-hidden="true"
                />
              ) : (
                <Play size={14} aria-hidden="true" />
              )}
              <span>繼續</span>
            </button>
          ) : (
            <button
              type="button"
              className="agent-op-button"
              aria-label={pausing ? '正在暫停' : '暫停'}
              title="暫停：J.A.R.V.I.S. 會立刻停下手邊的畫面操作"
              disabled={!controls || pausing || stopping}
              aria-busy={pausing || undefined}
              onClick={() => void controls?.pause()}
            >
              {pausing ? (
                <LoaderCircle
                  className="agent-op-spin"
                  size={14}
                  aria-hidden="true"
                />
              ) : (
                <Pause size={14} aria-hidden="true" />
              )}
              <span>暫停</span>
            </button>
          )}
          <button
            type="button"
            className="agent-op-button"
            data-variant="danger"
            aria-label={stopping ? '正在停止' : '停止'}
            title="停止這次任務；已完成的草稿變更會保留"
            disabled={!controls || stopping}
            aria-busy={stopping || undefined}
            onClick={() => void controls?.cancel()}
          >
            {stopping ? (
              <LoaderCircle
                className="agent-op-spin"
                size={14}
                aria-hidden="true"
              />
            ) : (
              <Square size={13} aria-hidden="true" />
            )}
            <span>停止</span>
          </button>
          <button
            type="button"
            className="agent-op-button"
            data-variant="icon"
            aria-label={collapsed ? '展開操作列' : '收合操作列'}
            aria-expanded={!collapsed}
            onClick={() => writeCollapsed(!collapsed)}
          >
            {collapsed ? (
              <ChevronDown size={15} aria-hidden="true" />
            ) : (
              <ChevronUp size={15} aria-hidden="true" />
            )}
          </button>
        </div>
      )}
      {/* The one announcer while a run is live (the timeline's stays quiet
          then); job counts are read from the progress bar on demand. */}
      <span className="sr-only" aria-live="polite">
        {view.announce}
      </span>
      {view.progress !== null && (
        <progress
          className="sr-only"
          aria-label={view.title}
          aria-valuetext={view.detail}
          max={100}
          value={Math.round(view.progress * 100)}
        />
      )}
    </section>
  );
}

function TokenMeter({ usage }: { usage: RunUsage }) {
  const budget = Math.max(1, usage.budget || 0);
  const ratio = Math.min(1, Math.max(0, usage.effective / budget));
  const level = ratio >= 0.9 ? 'critical' : ratio >= 0.75 ? 'high' : 'normal';
  return (
    <span className="agent-op-meter" data-kind="tokens" data-level={level}>
      <Coins size={13} aria-hidden="true" />
      <span className="agent-op-meter-value">
        <span className="sr-only">Token 用量 </span>
        {formatTokens(usage.effective)}
        <small>/{formatTokens(budget)}</small>
      </span>
      <span className="agent-op-track" aria-hidden="true">
        <span style={{ transform: `scaleX(${ratio})` }} />
      </span>
      {usage.cached > 0 && (
        <span className="agent-op-cached">
          快取 {formatTokens(usage.cached)}
        </span>
      )}
    </span>
  );
}

// ---------------------------------------------------------------------------
// Take-over: your own input during an Agent step pauses the run.

// Agent surfaces where input is a conversation with the Agent, not a take-over.
const AGENT_UI =
  '.agent-op-layer, .agent-floating-window, .agent-launcher, .agent-workbench, .agent-workspace, [data-agent-ui]';
const PASSIVE_KEYS = new Set([
  'Shift',
  'Control',
  'Alt',
  'Meta',
  'CapsLock',
  'Fn',
  'Tab',
  'ContextMenu',
]);
const SCROLL_KEYS = new Set([
  ' ',
  'PageUp',
  'PageDown',
  'Home',
  'End',
  'ArrowUp',
  'ArrowDown',
  'ArrowLeft',
  'ArrowRight',
]);

function TakeoverNotice() {
  const executing = useAgentUi((state) => state.executing);
  const controls = useAgentUi((state) => state.controls);
  const paused = useAgentUi((state) => state.activeRun?.status === 'paused');
  const [notice, setNotice] = useState(0);

  useEffect(() => {
    if (!executing || !controls) return;
    let fired = false;
    const handle = (event: PointerEvent | KeyboardEvent) => {
      if (fired || !event.isTrusted) return;
      const target = event.target instanceof Element ? event.target : null;
      if (target?.closest(AGENT_UI)) return;
      // Scrollbar drags and scrolling keys on the page itself only look.
      const page =
        !target ||
        target === document.body ||
        target === document.documentElement;
      if (event instanceof KeyboardEvent) {
        if (PASSIVE_KEYS.has(event.key) || event.repeat) return;
        if (page && SCROLL_KEYS.has(event.key)) return;
      } else if (page) return;
      fired = true;
      setNotice((value) => value + 1);
      void controls.pause();
    };
    window.addEventListener('pointerdown', handle, true);
    window.addEventListener('keydown', handle, true);
    return () => {
      window.removeEventListener('pointerdown', handle, true);
      window.removeEventListener('keydown', handle, true);
    };
  }, [executing, controls]);

  useEffect(() => {
    if (!notice) return;
    const timer = setTimeout(() => setNotice(0), 4200);
    return () => clearTimeout(timer);
  }, [notice]);

  return (
    <div className="agent-op-toast-region" aria-live="polite">
      {notice > 0 && (
        <div key={notice} className="agent-op-toast">
          <Hand size={15} aria-hidden="true" />
          <span>
            {paused ? '你已接手，J.A.R.V.I.S. 已暫停' : '你已接手，正在暫停 J.A.R.V.I.S.…'}
          </span>
          {paused && controls && (
            <button
              type="button"
              onClick={() => {
                setNotice(0);
                void controls.resume();
              }}
            >
              繼續
            </button>
          )}
        </div>
      )}
    </div>
  );
}
