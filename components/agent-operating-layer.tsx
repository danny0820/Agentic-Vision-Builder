'use client';

// Operating overlays shown while a Gemini run drives the workstation:
// the operating bar (what it is doing, progress, tokens, controls), the ghost
// cursor, the spotlight with its handoff callout, and take-over detection.
// Everything is portaled to <body> and only the bar, callout and toast take
// pointer input; rings, dimming and the cursor are click-through. While the
// run waits (paused, your turn, a job) or has ended, the page is yours: only
// the bar's buttons take clicks and the bar moves off the page's controls,
// into the top bar's status strip when the page leaves it no room.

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
    return view(
      'warning',
      '連線中斷',
      '正在重新連線，J.A.R.V.I.S. 的進度不會遺失',
    );
  if (run.status === 'paused')
    return run.pause?.reason === 'client_timeout'
      ? view('warning', '畫面連線中斷', '畫面連線中斷，按繼續重新執行此步')
      : view('paused', '已暫停', '按「繼續」讓 J.A.R.V.I.S. 從這一步接著做');
  if (live?.pausing)
    return view('paused', '正在暫停…', '等 J.A.R.V.I.S. 這一步回來');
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
      live?.remote
        ? 'J.A.R.V.I.S. 正在另一個分頁操作'
        : 'J.A.R.V.I.S. 正在操作',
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
  if (running)
    return view('working', 'J.A.R.V.I.S. 正在操作', running.describe);
  // Between steps: say what just happened, not what was asked.
  if (last?.status === 'failed')
    return view(
      'working',
      'J.A.R.V.I.S. 正在修正',
      `「${last.describe}」沒有成功`,
    );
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

// Page controls a waiting bar keeps clear of. J.A.R.V.I.S.'s own floating
// surfaces do not count: they make room for the bar themselves.
const PAGE_CONTROLS = [
  'button',
  'a[href]',
  'input',
  'select',
  'textarea',
  'label',
  'summary',
  '[role="button"]',
  '[role="tab"]',
  '[role="combobox"]',
  '[role="checkbox"]',
  '[role="radio"]',
  '[role="switch"]',
  '[role="slider"]',
  '[role="option"]',
  '[role="menuitem"]',
  '[contenteditable="true"]',
  '.react-flow__node',
  '.react-flow__handle',
  '.react-flow__controls',
  '.react-flow__minimap',
].join(', ');
const OWN_SURFACES =
  '.agent-op-layer, .agent-op-bar, .agent-floating-window, .agent-launcher';
// The waiting bar's home when no spot beside the page's controls is free:
// the top bar's status strip, where the minimized launcher rests too (see
// agent-floating-window.tsx). No page control sits there, so the bar joins
// the strip's row instead of covering anything.
const HOME_SLOT = '.topbar .top-status';
const homeSlot = () => document.querySelector<HTMLElement>(HOME_SLOT);
// A modal dialog's backdrop: the page under it, the top bar included, takes
// no clicks, so only the dialog's own controls count.
const MODAL_BACKDROPS =
  '[data-slot="dialog-overlay"], [data-slot="alert-dialog-overlay"], [data-slot="sheet-overlay"]';
// Room kept between a waiting bar and the controls beside it.
const CONTROL_GAP = 8;
// Distance from the window edges (agent-operator.css: top inset + 8px,
// bottom 20px; 12px on phone widths, where the bar spans the window).
const BAR_EDGE = 16;
const BOTTOM_GAP = 20;
const NARROW_BOTTOM_GAP = 12;
const NARROW_BAR = '(max-width: 760px)';
// Extra room a squeezed bar needs before it grows back, so it does not flip
// between sizes at the edge.
const REGROW = 48;

const overlaps = (a: AgentBox, b: AgentBox) =>
  a.left < b.right && a.right > b.left && a.top < b.bottom && a.bottom > b.top;

type Span = [start: number, end: number];

// Horizontal spans of the page controls you can see inside a band of the
// window (cut by scrolling lists, canvases and the top bar); only those
// inside `scope` when it is set.
function controlSpans(
  top: number,
  bottom: number,
  inset: number,
  scope: string | null,
) {
  const spans: Span[] = [];
  for (const element of document.querySelectorAll<HTMLElement>(PAGE_CONTROLS)) {
    const rect = element.getBoundingClientRect();
    if (
      !rect.width ||
      !rect.height ||
      rect.top >= bottom ||
      rect.bottom <= top ||
      element.closest(OWN_SURFACES) ||
      (scope && !element.closest(scope)) ||
      (typeof element.checkVisibility === 'function' &&
        !element.checkVisibility({ checkVisibilityCSS: true }))
    )
      continue;
    const box = agentVisibility(element, agentAnchorFrame(element), inset).box;
    if (box && box.top < bottom && box.bottom > top)
      spans.push([box.left - CONTROL_GAP, box.right + CONTROL_GAP]);
  }
  return spans;
}

// The left edge that keeps a bar of `width` off every span, nearest the
// middle of the window; with no free room, the one covering the least.
// `left` is null when that is the middle (the CSS default) or the bar spans
// the window (phone widths).
function clearLeft(spans: Span[], width: number, fixed: boolean) {
  const covered = (left: number) =>
    spans.reduce(
      (sum, [start, end]) =>
        sum + Math.max(0, Math.min(end, left + width) - Math.max(start, left)),
      0,
    );
  if (fixed) return { left: null, covered: covered(8) };
  const middle = (window.innerWidth - width) / 2;
  const min = BAR_EDGE;
  const max = Math.max(min, window.innerWidth - BAR_EDGE - width);
  let best = { left: middle, covered: covered(middle) };
  // A free stretch starts at a control's right edge (or the window edge)
  // and ends at the next one's left edge.
  const edges = spans.flatMap(([start, end]) => [end, start - width]);
  for (const raw of [min, max, ...edges]) {
    const left = Math.min(max, Math.max(min, raw));
    const amount = covered(left);
    if (
      amount < best.covered ||
      (amount === best.covered &&
        Math.abs(left - middle) < Math.abs(best.left - middle))
    )
      best = { left, covered: amount };
  }
  return {
    left: Math.abs(best.left - middle) < 1 ? null : Math.round(best.left),
    covered: best.covered,
  };
}

// Where the bar sits: docked to the top or bottom edge, centered unless
// `left` slides it aside, and `squeezed` to its collapsed size when it waits
// and nothing larger fits beside the page's controls; 'home' when it waits
// and not even that fits, in the top bar's status strip.
type BarPlace = {
  dock: 'top' | 'bottom' | 'home';
  left: number | null;
  squeezed: boolean;
};
const START_PLACE: BarPlace = { dock: 'top', left: null, squeezed: false };
const HOME_PLACE: BarPlace = { dock: 'home', left: null, squeezed: true };
const samePlace = (a: BarPlace, b: BarPlace) =>
  a.dock === b.dock && a.left === b.left && a.squeezed === b.squeezed;

// While Gemini works ('active') the bar moves to the bottom edge when the
// spotlighted element sits underneath its top position, so it never hides
// what Gemini points at; an open dialog sends it down too, so it does not
// cover the dialog's title. While the run waits for you or a job
// ('waiting') the bar takes the first spot, top then bottom, where it covers
// none of the page's controls, squeezed if it must; with none free it rests
// in the top bar's status strip, so its buttons never sit on a control you
// need. A finished run's outcome ('ended') stays where the run left the bar.
function useBarPlace(
  barRef: RefObject<HTMLElement | null>,
  top: number,
  runId: string | null,
  mode: 'active' | 'waiting' | 'ended',
) {
  const [place, setPlace] = useState(START_PLACE);
  // Every run starts centered at the top.
  const [placedRun, setPlacedRun] = useState(runId);
  if (runId !== placedRun) {
    setPlacedRun(runId);
    setPlace(START_PLACE);
  }
  // The bar's size on the page, with nothing hidden and squeezed; kept
  // while it is squeezed or rests in the top bar.
  const fullWidth = useRef(0);
  const squeezedWidth = useRef(0);
  const pageHeight = useRef(0);
  useEffect(() => {
    if (mode === 'ended') return;
    let anchorHit = Number.NEGATIVE_INFINITY;
    let frame = 0;
    const settle = (next: BarPlace) => {
      // Moving between the page and the top bar rebuilds the bar, which
      // would drop the keyboard focus on its buttons: that waits until you
      // move on.
      const bar = barRef.current;
      if (
        bar &&
        (bar.dataset.dock === 'home') !== (next.dock === 'home') &&
        bar.querySelector(':focus-visible')
      )
        return;
      setPlace((current) => (samePlace(current, next) ? current : next));
    };
    const check = () => {
      const bar = barRef.current;
      if (!bar) return;
      const homed = bar.dataset.dock === 'home';
      const squeezed = bar.dataset.squeezed === 'true';
      if (!homed) {
        pageHeight.current = bar.offsetHeight;
        if (squeezed) squeezedWidth.current = bar.offsetWidth;
        else fullWidth.current = bar.offsetWidth;
      }
      const width = homed ? fullWidth.current : bar.offsetWidth;
      const height = pageHeight.current || bar.offsetHeight;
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
      const dialogs = [...document.querySelectorAll(DIALOGS)].map((item) =>
        item.getBoundingClientRect(),
      );
      const dialogAbove = dialogs.some((box) => overlaps(box, upper));
      const anchorBelow = !!target && overlaps(target, lower);
      if (mode === 'waiting') {
        // Never move away from under the pointer: you may be reaching for
        // 繼續 or 停止 (only the buttons take the pointer while waiting).
        if (bar.matches(':hover')) return;
        const fixed = window.matchMedia(NARROW_BAR).matches;
        const bottomGap = fixed ? NARROW_BOTTOM_GAP : BOTTOM_GAP;
        const modal = !!document.querySelector(MODAL_BACKDROPS);
        const bands: Record<'top' | 'bottom', Span> = {
          top: [top + 8, top + 8 + height],
          bottom: [
            window.innerHeight - bottomGap - height,
            window.innerHeight - bottomGap,
          ],
        };
        const found: Partial<Record<'top' | 'bottom', Span[]>> = {};
        const spansIn = (dock: 'top' | 'bottom') => {
          const cached = found[dock];
          if (cached) return cached;
          const [from, to] = bands[dock];
          const spans = controlSpans(from, to, top, modal ? DIALOGS : null);
          // The handoff's target, even where it is not a plain control.
          if (target && target.top < to && target.bottom > from)
            spans.push([target.left - CONTROL_GAP, target.right + CONTROL_GAP]);
          found[dock] = spans;
          return spans;
        };
        // An open dialog takes the top first, so the bottom goes first.
        const docks =
          dialogAbove && !anchorBelow
            ? (['bottom', 'top'] as const)
            : (['top', 'bottom'] as const);
        // The first spot where a bar of `size` covers no control; with
        // none, the one covering the least.
        const choose = (size: number) => {
          const first = {
            dock: docks[0],
            ...clearLeft(spansIn(docks[0]), size, fixed),
          };
          if (first.covered === 0) return first;
          const second = {
            dock: docks[1],
            ...clearLeft(spansIn(docks[1]), size, fixed),
          };
          return second.covered < first.covered ? second : first;
        };
        const settleAt = (size: number, small: boolean) => {
          const spot = choose(size);
          settle({ dock: spot.dock, left: spot.left, squeezed: small });
        };
        // The whole bar; once squeezed or home, it grows back only with
        // room to spare.
        const full = fullWidth.current;
        if (choose(full + (squeezed ? REGROW : 0)).covered === 0) {
          settleAt(full, false);
          return;
        }
        // Squeezed to its collapsed size (phone widths have none: the bar
        // spans the window). The first time, squeeze it where it is and
        // place it at its new size right after.
        const small = squeezedWidth.current;
        if (!fixed && !squeezed && !small) {
          setPlace((current) =>
            current.squeezed ? current : { ...current, squeezed: true },
          );
          cancelAnimationFrame(frame);
          frame = requestAnimationFrame(() => {
            frame = requestAnimationFrame(check);
          });
          return;
        }
        if (
          !fixed &&
          small &&
          choose(small + (homed ? REGROW : 0)).covered === 0
        ) {
          settleAt(small, true);
          return;
        }
        // Nothing beside the page's controls is free: rest in the top bar's
        // status strip, unless a dialog lies over it. Phone widths keep the
        // spot covering the least: their top bar has no room for the bar.
        const slotBox = fixed ? null : homeSlot()?.getBoundingClientRect();
        if (
          slotBox?.width &&
          !modal &&
          !dialogs.some((box) => overlaps(box, slotBox))
        ) {
          settle(HOME_PLACE);
          return;
        }
        settleAt(fixed ? full : small, !fixed);
        return;
      }
      const now = performance.now();
      const anchorAbove = !!target && overlaps(target, upper);
      if (anchorAbove) anchorHit = now;
      // Linger briefly once the target is gone: the next step often
      // targets the same area.
      const lingering = !anchor && now - anchorHit < 1200;
      settle({
        dock:
          anchorAbove || lingering || (dialogAbove && !anchorBelow)
            ? 'bottom'
            : 'top',
        left: null,
        squeezed: false,
      });
    };
    frame = requestAnimationFrame(check);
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
  }, [top, barRef, mode]);
  return place;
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
  const shown = run ?? finished;
  const live = run !== null;
  // The run waits for you (paused, your turn) or for a job, or a pause or
  // stop you asked for is on its way: the page is yours.
  const waiting =
    !!run &&
    (pausing ||
      stopping ||
      run.status === 'paused' ||
      run.status === 'awaiting_user' ||
      run.status === 'waiting_job');
  const place = useBarPlace(
    barRef,
    top,
    shown?.id ?? null,
    !live ? 'ended' : waiting ? 'waiting' : 'active',
  );
  const collapsed = useSyncExternalStore(
    subscribeCollapsed,
    readCollapsed,
    () => false,
  );
  const slot = useSyncExternalStore(subscribeNothing, homeSlot, () => null);
  // 暫停/停止 show their pending state from the engine until the run has
  // obeyed; resuming has nothing to wait for beyond its request.
  const [resuming, setResuming] = useState(false);

  if (!shown) return null;
  const view = describeRun(
    shown,
    live ? { offline, stopping, pausing, remote, blocked } : null,
  );
  const todos = shown.todos;
  const done = todos.filter((item) => item.status === 'done').length;
  const paused = shown.status === 'paused';
  const steps = shown.steps.length;
  // Squeezed to make room for the page, the bar looks collapsed.
  const compact = collapsed || place.squeezed;
  const dock = place.dock === 'home' && !slot ? 'top' : place.dock;

  async function resume() {
    if (!controls || resuming) return;
    setResuming(true);
    try {
      await controls.resume();
    } finally {
      setResuming(false);
    }
  }

  const bar = (
    <section
      ref={barRef}
      className="agent-op-bar"
      data-tone={view.tone}
      data-dock={dock}
      data-live={live ? 'true' : undefined}
      data-waiting={waiting ? 'true' : undefined}
      data-collapsed={compact ? 'true' : undefined}
      data-squeezed={place.squeezed ? 'true' : undefined}
      style={{
        ...(dock === 'top' ? { top: top + 8 } : null),
        ...(dock !== 'home' && place.left !== null
          ? { left: place.left, translate: 'none' }
          : null),
      }}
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
      {!compact && (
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
          {!compact && (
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
          {/* A squeezed bar has nothing to expand into. */}
          {!place.squeezed && (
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
          )}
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
  // At home the bar joins the top bar's status strip as one of its chips.
  return dock === 'home' && slot ? createPortal(bar, slot) : bar;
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

// Agent surfaces where input is a conversation with the Agent, not a take-over
// (the bar also when it rests in the top bar, outside the layer).
const AGENT_UI =
  '.agent-op-layer, .agent-op-bar, .agent-floating-window, .agent-launcher, .agent-workbench, .agent-workspace, [data-agent-ui]';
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

// Reloading is not a take-over: the reloaded page reports the reload itself
// (reloadedRun in hooks/use-agent-run.ts), which a pause would hide.
function isReloadKey(event: KeyboardEvent) {
  return (
    event.key === 'F5' ||
    event.key === 'BrowserRefresh' ||
    ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'r')
  );
}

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
        if (PASSIVE_KEYS.has(event.key) || event.repeat || isReloadKey(event))
          return;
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
            {paused
              ? '你已接手，J.A.R.V.I.S. 已暫停'
              : '你已接手，正在暫停 J.A.R.V.I.S.…'}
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
